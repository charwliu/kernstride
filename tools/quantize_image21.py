"""Build a calibrated mixed BF16 / affine Q4 image checkpoint from official BF16 shards."""
import argparse
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file


def statistics(files):
    sums, counts = {}, {}
    for filename in files:
        for line in filename.read_text().splitlines():
            key, count, values = line.split(" ", 2)
            v = torch.from_numpy(np.fromstring(values, sep=" ", dtype=np.float32))
            if not torch.isfinite(v).all() or (v < 0).any() or int(count) <= 0:
                raise ValueError(f"Invalid calibration for {key}")
            sums[key] = sums.get(key, 0) + v
            counts[key] = counts.get(key, 0) + int(count)
    # Regularize channels underrepresented in a short calibration run.
    return {key: (v / counts[key]).sqrt().clamp_min(1e-6) for key, v in sums.items()}


def fit(x, importance):
    """Refine each group's affine coefficients by weighted least squares."""
    x = x.float().reshape(len(x), -1, 64)
    w = importance.reshape(1, -1, 64)
    w = w / w.sum(-1, keepdim=True)
    mean = (w * x).sum(-1, keepdim=True)
    lo, hi = x.amin(-1, keepdim=True), x.amax(-1, keepdim=True)
    scale, bias = (hi - lo) / 15, lo
    for iteration in range(3):
        scale = scale.clamp_min(1e-30).bfloat16().float()
        bias = bias.bfloat16().float()
        q = ((x - bias) / scale).round_().clamp_(0, 15)
        err = ((q * scale + bias - x).square_() * w).sum(-1, keepdim=True)
        if iteration == 0:
            initial = err
            best, s, b = err, scale, bias
        else:
            improve = err < best
            best, s, b = err.minimum(best), torch.where(improve, scale, s), torch.where(improve, bias, b)
        if iteration == 2:
            break
        center = (q * w).sum(-1, keepdim=True)
        q.sub_(center)
        var = (q.square() * w).sum(-1, keepdim=True)
        scale = (q * (x - mean) * w).sum(-1, keepdim=True) / var.clamp_min(1e-12)
        bias = mean - center * scale
    codes = ((x - b) / s).round_().clamp_(0, 15).to(torch.uint8).flatten(1)
    packed = (codes[:, ::2] | (codes[:, 1::2] << 4)).contiguous().view(torch.uint32)
    return packed, s.squeeze(-1).bfloat16(), b.squeeze(-1).bfloat16(), initial.sum().item(), best.sum().item()


def rename(key):
    return (key.replace("model.language_model.", "language_model.model.")
            .replace("model.visual.", "vision_tower.").replace("time_text_embed.timestep_embedder.", "time_text_embed.")
            .replace("modulation.1.", "modulation.0.").replace("lm_head.weight", "language_model.lm_head.weight"))


def component(source, dest, name, stats):
    src, dst = source / name, dest / name
    dst.mkdir()
    config = json.loads((src / "config.json").read_text())
    if config.get("mlx_format") or "quantization" in config:
        raise ValueError("Expected unquantized Diffusers weights")
    config["mlx_format"] = True
    vae = name == "vae"
    if vae:
        shards = [src / "diffusion_pytorch_model.safetensors"]
    else:
        index = json.loads(next(src.glob("*.safetensors.index.json")).read_text())
        shards = [src / f for f in sorted(set(index["weight_map"].values()))]
        config["quantization"] = {"bits": 4, "group_size": 64, "mode": "affine"}

    # Rank linear layers by sampled, activation-weighted relative error.
    ranked, sizes = [], {}
    for shard in shards:
        with safe_open(shard, framework="pt") as f:
            for key in f.keys():
                shape = f.get_slice(key).get_shape()
                if vae or len(shape) != 2 or shape[1] % 64 or not key.endswith(".weight"):
                    continue
                sizes[key] = shape[0] * shape[1]
                if key.endswith(("embed_tokens.weight", "pos_embed.weight", "lm_head.weight")):
                    continue
                imp = stats[key[:-7]]
                if imp.numel() != shape[1]:
                    raise ValueError(f"Wrong calibration width for {key}")
                x = f.get_tensor(key)[::max(1, shape[0] // 64)].float().reshape(-1, shape[1] // 64, 64)
                lo = x.amin(-1, keepdim=True)
                step = ((x.amax(-1, keepdim=True) - lo) / 15).clamp_min(1e-30)
                delta = ((x - lo) / step).round() * step + lo - x
                w = imp.reshape(1, -1, 64)
                score = (delta.square() * w).sum() / (x.square() * w).sum().clamp_min(1e-30)
                ranked.append((score.item(), key))
    budget = sum(sizes.values()) // 100
    keep = []
    for _, key in sorted(ranked, reverse=True):
        if sizes[key] <= budget:
            budget -= sizes[key]
            keep.append(key)
            config["quantization"][rename(key)[:-7]] = False

    mapping, total, initial, refined = {}, 0, 0., 0.
    for i, shard in enumerate(shards):
        tensors = {}
        with safe_open(shard, framework="pt") as f:
            for key in f.keys():
                x = f.get_tensor(key)
                out = rename(key)
                if vae:
                    if key.endswith(".gamma"):
                        x = x.flatten()
                    elif x.ndim == 4:
                        x = x.permute(0, 2, 3, 1).contiguous()
                if key not in sizes or key in keep:
                    tensors[out] = x
                    continue
                if x.dtype != torch.bfloat16:
                    raise ValueError(f"Expected BF16: {key}")
                imp = stats.get(key[:-7], torch.ones(x.shape[1]))
                blocks = [fit(block, imp) for block in x.split(max(1, 2097152 // x.shape[1]))]
                for j, suffix in enumerate(("weight", "scales", "biases")):
                    tensors[out[:-6] + suffix] = torch.cat([b[j] for b in blocks])
                initial += sum(b[3] for b in blocks)
                refined += sum(b[4] for b in blocks)
            filename = f"model-{i + 1:05d}-of-{len(shards):05d}.safetensors"
            save_file(tensors, dst / filename)
            total += sum(t.nbytes for t in tensors.values())
            mapping.update(dict.fromkeys(tensors, filename))
            print(name, filename, total, flush=True)
    (dst / "config.json").write_text(json.dumps(config, indent=2))
    (dst / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": total}, "weight_map": mapping}, indent=2))
    return dict(bytes=total, retained_bf16=keep, packed=len(sizes) - len(keep),
                group_mse_before=initial, group_mse_after=refined)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("moments", type=Path, nargs="+")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output must be a new directory")
    torch.set_num_threads(8)
    stats = statistics(args.moments)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        dest = Path(tmp) / "model"
        dest.mkdir()
        for name in ("processor", "scheduler"):
            shutil.copytree(args.source / name, dest / name)
        for name in ("model_index.json", "LICENSE"):
            if (args.source / name).exists():
                shutil.copyfile(args.source / name, dest / name)
        report = {name: component(args.source, dest, name, stats) for name in ("text_encoder", "transformer", "vae")}
        (dest / "quantization_report.json").write_text(json.dumps(report, indent=2))
        dest.rename(args.output)


if __name__ == "__main__":
    main()
