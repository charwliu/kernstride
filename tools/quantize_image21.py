"""Build a calibrated mixed BF16 / affine Q4 image checkpoint from official BF16 shards."""
import argparse
import hashlib
import json
import math
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file


def statistics(files, snapshot_id):
    if not re.fullmatch("[0-9a-f]{64}", snapshot_id):
        raise ValueError("Invalid source snapshot identity")
    sums, counts = {}, {}
    number = re.compile(r"[0-9]+(?:[.][0-9]+)?(?:[eE][+-]?[0-9]+)?")
    for filename in files:
        with filename.open("rb") as f:
            header = f.readline().decode("ascii").rstrip("\n").split(" ")
            if len(header) != 5 or header[:3] != ["#", "kernstride-image-moments-v2", snapshot_id]:
                raise ValueError(f"Missing or mismatched calibration snapshot: {filename}")
            digest = hashlib.sha256()
            records = 0
            for raw in f:
                digest.update(raw)
                records += 1
                line = raw.decode("utf-8")
                key, count, *values = line.split()
                if (not re.fullmatch(r"[1-9][0-9]*", count) or not values
                        or not all(map(number.fullmatch, values))):
                    raise ValueError(f"Invalid calibration for {key}")
                v = torch.from_numpy(np.asarray(values, dtype=np.float32))
                if key in sums:
                    if v.shape != sums[key].shape:
                        raise ValueError(f"Inconsistent calibration width for {key}")
                    v += sums[key]
                rows = counts.get(key, 0) + int(count)
                if rows >= 2**64 or not torch.isfinite(v).all():
                    raise ValueError(f"Calibration overflow for {key}")
                sums[key], counts[key] = v, rows
            if not records or header[3:] != [str(records), digest.hexdigest()]:
                raise ValueError(f"Incomplete or corrupt calibration: {filename}")
    if not sums:
        raise ValueError("Empty calibration")
    # Regularize channels underrepresented in a short calibration run.
    return {key: (v / counts[key]).sqrt().clamp_min(1e-6) for key, v in sums.items()}


def fit(x, importance):
    """Refine each group's affine coefficients by weighted least squares."""
    if importance.shape != (x.shape[1],) or not torch.isfinite(importance).all() or (importance <= 0).any():
        raise ValueError("Invalid channel weights")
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
    before, after = initial.sum().item(), best.sum().item()
    if not math.isfinite(before) or not math.isfinite(after):
        raise ValueError("Non-finite quantization error")
    codes = ((x - b) / s).round_().clamp_(0, 15).to(torch.uint8).flatten(1)
    packed = (codes[:, ::2] | (codes[:, 1::2] << 4)).contiguous().view(torch.uint32)
    return packed, s.squeeze(-1).bfloat16(), b.squeeze(-1).bfloat16(), before, after


PREFIXES = {
    "text_encoder": (("model.language_model.", "language_model.model."),
                     ("model.visual.", "vision_tower."), ("lm_head.", "language_model.lm_head.")),
    "transformer": (("time_text_embed.timestep_embedder.", "time_text_embed."),
                    ("modulation.1.", "modulation.0.")),
}


def rename(name, key):
    for src, dst in PREFIXES.get(name, ()):
        if key.startswith(src):
            return dst + key[len(src):]
    return key


def source_shards(src, name):
    if name == "vae":
        return [src / "diffusion_pytorch_model.safetensors"]
    prefix = "model" if name == "text_encoder" else "diffusion_pytorch_model"
    index = json.loads((src / f"{prefix}.safetensors.index.json").read_text())
    expected = {}
    for key, shard in index["weight_map"].items():
        if Path(shard).name != shard or not shard.endswith(".safetensors"):
            raise ValueError(f"Invalid shard name: {shard}")
        expected.setdefault(shard, set()).add(key)
    if not expected:
        raise ValueError("Empty shard index")
    for shard, keys in expected.items():
        with safe_open(src / shard, framework="pt") as f:
            if set(f.keys()) != keys:
                raise ValueError(f"Shard/index disagreement: {shard}")
    return [src / shard for shard in sorted(expected)]


def component(source, dest, name, stats, plan):
    src, dst = source / name, dest / name
    dst.mkdir()
    config = json.loads((src / "config.json").read_text())
    if config.get("mlx_format", False) is not False or any(
            k in config for k in ("quantization", "kernstride_dit_layout", "kernstride_mlp_layout")):
        raise ValueError("Expected unquantized Diffusers weights")
    config["mlx_format"] = True
    vae = name == "vae"
    shards = source_shards(src, name)
    if not vae:
        config["quantization"] = {"bits": 4, "group_size": 64, "mode": "affine"}

    # Rank linear layers by sampled, activation-weighted relative error.
    ranked, sizes, outputs = [], {}, set()
    for shard in shards:
        with safe_open(shard, framework="pt") as f:
            for key in f.keys():
                view = f.get_slice(key)
                if view.get_dtype() != ("F32" if vae else "BF16"):
                    raise ValueError(f"Unexpected source dtype: {key}")
                out = rename(name, key)
                if out in outputs:
                    raise ValueError(f"Duplicate output tensor: {out}")
                outputs.add(out)
                shape = view.get_shape()
                # The native checkpoint schema identifies executed projections.
                # Do not infer membership from shape, suffix or supplied moments.
                if key not in plan or len(shape) != 2 or shape[1] % 64:
                    continue
                sizes[key] = shape[0] * shape[1]
                if plan[key]:
                    continue
                imp = stats.get(key[:-7])
                if imp is None or imp.shape != (shape[1],):
                    raise ValueError(f"Wrong calibration width for {key}")
                x = f.get_tensor(key)[::max(1, shape[0] // 64)].float().reshape(-1, shape[1] // 64, 64)
                lo = x.amin(-1, keepdim=True)
                step = ((x.amax(-1, keepdim=True) - lo) / 15).clamp_min(1e-30)
                delta = ((x - lo) / step).round() * step + lo - x
                w = imp.reshape(1, -1, 64)
                energy = (x.square() * w).sum().item()
                score = (delta.square() * w).sum().item() / max(energy, 1e-30)
                if not math.isfinite(energy) or not math.isfinite(score):
                    raise ValueError(f"Non-finite calibration score: {key}")
                ranked.append((score, key))
    budget = sum(sizes.values()) // 100
    keep = []
    for _, key in sorted(ranked, reverse=True):
        if sizes[key] <= budget:
            budget -= sizes[key]
            keep.append(key)
            config["quantization"][rename(name, key)[:-7]] = False

    for key in sizes.keys() - set(keep):
        for suffix in ("scales", "biases"):
            out = rename(name, key)[:-6] + suffix
            if out in outputs:
                raise ValueError(f"Duplicate output tensor: {out}")
            outputs.add(out)

    mapping, total, initial, refined = {}, 0, 0., 0.
    for i, shard in enumerate(shards):
        tensors = {}
        with safe_open(shard, framework="pt") as f:
            for key in f.keys():
                x = f.get_tensor(key)
                out = rename(name, key)
                if not torch.isfinite(x).all():
                    raise ValueError(f"Non-finite source tensor: {key}")
                if vae:
                    if key.endswith(".gamma"):
                        x = x.flatten()
                    elif x.ndim == 4:
                        x = x.permute(0, 2, 3, 1).contiguous()
                if key not in sizes or key in keep:
                    tensors[out] = x
                    continue
                imp = torch.ones(x.shape[1]) if plan[key] else stats[key[:-7]]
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
    (dst / "config.json").write_text(json.dumps(config, indent=2, allow_nan=False))
    (dst / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": total}, "weight_map": mapping}, indent=2))
    return dict(bytes=total, retained_bf16=keep, packed=len(sizes) - len(keep),
                group_mse_before=initial, group_mse_after=refined)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("moments", type=Path, nargs="+")
    parser.add_argument("--validator", type=Path, help="Path to the native ks_pack_image21 executable")
    args = parser.parse_args()
    if not args.validator:
        repo = Path(__file__).resolve().parents[1]
        args.validator = next((repo / build / "ks_pack_image21" for build in ("build", "cmake-build-release")
                               if (repo / build / "ks_pack_image21").is_file()), shutil.which("ks_pack_image21"))
    if not args.validator:
        parser.error("Build ks_pack_image21 and specify --validator PATH")
    args.validator = Path(args.validator).resolve()
    if args.output.exists() or args.output.is_symlink():
        parser.error("Output must be a new directory")
    source = subprocess.run([args.validator, "--check-bf16", args.source, "--quantization-plan"], check=True, stdout=subprocess.PIPE,
                            text=True)
    torch.set_num_threads(8)
    identity, matrices = source.stdout.splitlines()
    snapshot_id, stamp = identity.split()
    plan = json.loads(matrices)
    stats = statistics(args.moments, snapshot_id)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        dest = Path(tmp) / "model"
        dest.mkdir()
        for name in ("processor", "scheduler"):
            shutil.copytree(args.source / name, dest / name)
        shutil.copyfile(args.source / "model_index.json", dest / "model_index.json")
        if (args.source / "LICENSE").exists():
            shutil.copyfile(args.source / "LICENSE", dest / "LICENSE")
        report = {name: component(args.source, dest, name, stats, plan[name] if name != "vae" else {})
                  for name in ("text_encoder", "transformer", "vae")}
        (dest / "quantization_report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        subprocess.run([args.validator, "--publish-mlx", dest, args.output, args.source, snapshot_id, stamp],
                       check=True)


if __name__ == "__main__":
    main()
