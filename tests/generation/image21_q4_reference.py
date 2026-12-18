"""Compare official Diffusers (A), decoded KS-Q4 Diffusers (B) and native Metal (C)."""
import argparse
from contextlib import ExitStack, contextmanager
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

import diffusers
import numpy as np
from PIL import Image
from safetensors import safe_open
import torch
import transformers

from image21_checks import paired_run, png_bytes, read_raw, reference_records
from image21_layers import keys
from image21_mlp import replay_block, trace_attention_mlp
from image21_reference import capture, metrics, PROMPT


def packed_name(name):
    for src, dst in (("model.language_model.", "language_model.model."),
                     ("model.visual.", "vision_tower."), ("lm_head.", "language_model.lm_head."),
                     ("time_text_embed.timestep_embedder.", "time_text_embed."),
                     ("modulation.1.", "modulation.0.")):
        if name.startswith(src):
            return dst + name[len(src):]
    return name


def decode(words, scales, biases):
    """Decode low nibble first, affine in FP32, then round once to BF16."""
    if (words.ndim != 2 or words.dtype != torch.uint32 or words.size(1) % 8
            or scales.shape != (words.size(0), words.size(1) // 8)
            or biases.shape != scales.shape or scales.dtype != torch.bfloat16
            or biases.dtype != torch.bfloat16):
        raise ValueError("Expected U32 Q4 with BF16 G64 coefficients")
    result = torch.empty((len(words), words.size(1) * 8), dtype=torch.bfloat16)
    rows = max(1, 4194304 // result.size(1))
    for i in range(0, len(words), rows):
        part = slice(i, i + rows)
        raw = words[part].view(torch.uint8)
        q = torch.stack((raw & 15, raw >> 4), -1).reshape(len(raw), -1, 64)
        x = torch.addcmul(biases[part].float()[..., None], scales[part].float()[..., None], q.float())
        result[part].copy_(x.flatten(1))
    return result


def digest(x):
    return hashlib.sha256(x.contiguous().view(torch.uint8).numpy()).hexdigest()


@contextmanager
def indexed_tensors(folder):
    files = json.loads((folder / "model.safetensors.index.json").read_text())["weight_map"]
    with ExitStack() as stack:
        tensors = {}
        for file in sorted(set(files.values())):
            if Path(file).name != file or not file.endswith(".safetensors"):
                raise ValueError(f"Invalid shard name {file}")
            shard = stack.enter_context(safe_open(folder / file, framework="pt"))
            keys = set(shard.keys())
            if keys != {k for k, v in files.items() if v == file}:
                raise ValueError(f"Inconsistent tensor index in {file}")
            tensors.update(dict.fromkeys(keys, shard))
        yield tensors


def restore_unquantized(part, key, value, source):
    if value.dtype != source.dtype:
        raise ValueError(f"Wrong unquantized dtype: {part}/{key}")
    if part == "vae" and key.endswith(".gamma"):
        if value.shape != (source.numel(),):
            raise ValueError(f"Expected flattened VAE parameter: {key}")
        value = value.reshape_as(source)
    elif part == "vae" and source.ndim == 4:
        if value.shape != source.permute(0, 2, 3, 1).shape:
            raise ValueError(f"Expected OHWI kernel: {key}")
        # Preserve the CPU convolution order even for 1x1 kernels.
        value = torch.empty_strided(source.shape, source.stride(), dtype=source.dtype).copy_(
            value.permute(0, 3, 1, 2))
    if value.shape != source.shape or not torch.equal(value.contiguous().view(torch.uint8),
                                                       source.contiguous().view(torch.uint8)):
        raise ValueError(f"Unquantized tensor differs: {part}/{key}")
    return value


def load_q4(pipe, root, hashes):
    matrices = {}
    for part, expected in (("text_encoder", 334), ("transformer", 225), ("vae", 0)):
        folder = root / part
        module = getattr(pipe, part)
        original = module.state_dict()
        names = {packed_name(k): k for k in original}
        state = {}
        config = json.loads((folder / "config.json").read_text()).get("quantization", {})
        if expected and (config["bits"], config["group_size"], config["mode"]) != (4, 64, "affine"):
            raise ValueError(f"Unsupported format in {part}")
        count = 0
        with indexed_tensors(folder) as tensors:
            unused = set(tensors)
            for key in sorted(unused & names.keys()):
                name = names[key]
                source = original[name]
                value = tensors[key].get_tensor(key)
                unused.remove(key)
                if value.dtype == torch.uint32:
                    stem = key.removesuffix(".weight")
                    if not key.endswith(".weight") or config.get(stem) is False:
                        raise ValueError(key)
                    scale, bias = stem + ".scales", stem + ".biases"
                    if scale not in unused or bias not in unused:
                        raise ValueError(f"Missing coefficients for {key}")
                    value = decode(value, tensors[scale].get_tensor(scale), tensors[bias].get_tensor(bias))
                    unused.remove(scale)
                    unused.remove(bias)
                    path = part + "/" + key
                    sha = digest(value)
                    if sha != hashes.get(path):
                        raise ValueError(f"Metal / Python dequantization mismatch at {path}: {sha}")
                    # Limit scratch for the 151936-row embedding and output head.
                    error = energy = 0.
                    peak = 0.
                    for x, y in zip(source.split(256), value.split(256)):
                        delta = x.float() - y.float()
                        peak = max(peak, delta.abs().max().item())
                        error += delta.square_().sum(dtype=torch.float64).item()
                        energy += x.float().square_().sum(dtype=torch.float64).item()
                    matrices[path] = dict(shape=list(value.shape), sha256=sha, maximum=peak,
                                          rmse=(error / value.numel()) ** .5,
                                          relative_l2=(error / max(energy, 1e-30)) ** .5)
                    count += 1
                else:
                    value = restore_unquantized(part, key, value, source)
                if value.shape != source.shape or value.dtype != source.dtype:
                    raise ValueError(f"Shape or dtype mismatch: {part}/{key}")
                state[name] = value
            if unused:
                raise ValueError(f"Unused tensors: {unused}")
        if count != expected:
            raise ValueError(f"{part}: decoded {count}, expected {expected}")
        module.load_state_dict(state, strict=True, assign=True)
        print(part, "verified", count, flush=True)
    if matrices.keys() != hashes.keys():
        raise ValueError("Metal and Python tensor sets differ")
    return matrices


def native_values(folder, reference):
    values = {}
    structural = ("ids", "causal_ends", "prefix_ends", "target_ends")
    for key in structural:
        x = read_raw(folder / (key + ".raw"), "<u4")
        np.testing.assert_array_equal(x, reference[key], err_msg=key)
    for key, raw in reference_records(folder, q4=True):
        if key not in reference:
            continue
        x = (np.frombuffer(raw, "<f4") if key == "vae.pixels" else
             (np.frombuffer(raw, "<u2").astype("<u4") << 16).view("<f4"))
        values[key] = x.reshape(reference[key].shape)
    missing = reference.keys() - values.keys() - set(structural) - {"vae.clamped"}
    if missing or set(keys(None)) - values.keys():
        raise ValueError(f"Missing native checkpoints {missing}")
    np.testing.assert_array_equal(values["noise"], reference["noise"])
    return values


def compare(x, y):
    if x.shape != y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Invalid checkpoint")
    result = metrics(x, y)
    if result["first"]:
        result["first"]["actual"] = result["first"].pop("native")
    result["bit_differences"] = int(np.count_nonzero(x.view(np.uint32) != y.view(np.uint32)))
    return result


def stages(actual, reference, order):
    data = {k: compare(actual[k], reference[k]) for k in order}
    rgb = lambda v: np.clip(v["vae.pixels"][..., :3], -1, 1)
    return dict(first=next((k for k, v in data.items() if v["bit_differences"]), None),
                rgb=compare(rgb(actual), rgb(reference)), stages=data)


@torch.inference_mode()
def replay(pipe, native, folder):
    """Feed Metal operands to Diffusers modules, bypassing upstream drift."""
    result = {}

    def check(dst, src, op):
        x = torch.from_numpy(native[src]).bfloat16()[None]
        y = op(x)[0].float().numpy()
        result[dst] = compare(native[dst], y)

    text = pipe.text_encoder.model.language_model
    for i, layer in enumerate(text.layers):
        base = f"text.layer.{i}"
        def local(dst, src, op):
            check(base + "." + dst, base + "." + src, op)
        check(base + ".input_norm", f"text.layer.{i-1}" if i else "text.embedding", layer.input_layernorm)
        for name in ("q_proj", "k_proj", "v_proj"):
            local(name, "input_norm", getattr(layer.self_attn, name))
        # Reuse all three native operands after rotary embedding. The text
        # fixture has no padding, so the SDPA mask is strictly causal.
        def heads(op):
            x = torch.from_numpy(read_raw(folder / f"{base}.{op}.raw", "<u2")).view(torch.bfloat16)
            return x.reshape(1, len(native[base + ".attention"]), -1, 128).transpose(1, 2)

        q, k, v = map(heads, ("q_rope", "k_rope", "v_proj"))
        groups = layer.self_attn.num_key_value_groups
        y = torch.nn.functional.scaled_dot_product_attention(
            q, k.repeat_interleave(groups, 1), v.repeat_interleave(groups, 1),
            is_causal=True, scale=layer.self_attn.scaling)
        result[base + ".attention"] = compare(native[base + ".attention"], y.transpose(1, 2).flatten(2)[0].float().numpy())
        local("o_proj", "attention", layer.self_attn.o_proj)
        local("post_norm", "attention_residual", layer.post_attention_layernorm)
        local("gate", "post_norm", layer.mlp.gate_proj)
        local("up", "post_norm", layer.mlp.up_proj)
        local("down", "swiglu", layer.mlp.down_proj)
    dit = pipe.transformer
    attn = dit.transformer_blocks[0].attn
    mlp = dit.transformer_blocks[5].img_mlp
    for dst, src, op in (("in_proj", "text_norm", dit.txt_in.in_layer),
                         ("input", "gelu", dit.txt_in.out_layer),
                         ("q_proj", "modulated", attn.to_q), ("k_proj", "modulated", attn.to_k),
                         ("v_proj", "modulated", attn.to_v), ("out_proj", "sdpa", attn.to_out[0]),
                         ("mlp5.gate", "mlp5.input", mlp.gate_layer),
                         ("mlp5.up", "mlp5.input", mlp.proj), ("mlp5.down", "mlp5.swiglu", mlp.out)):
        check("prefix." + dst, "prefix." + src, op)
    # Replay the first target block on the actual Metal operands. In particular,
    # the output projection must not inherit differences from the reference SDPA.
    for step in (1, 2):
        def target(name):
            raw = read_raw(folder / f"step.{step}.{name}.raw", "<u2")
            return torch.from_numpy(raw).view(torch.bfloat16).reshape(1, 64, 4096)

        x = target("modulated")
        for name, operand, op in (("q_proj", x, attn.to_q), ("k_proj", x, attn.to_k),
                                  ("v_proj", x, attn.to_v), ("out_proj", target("sdpa"), attn.to_out[0])):
            result[f"step.{step}.{name}"] = compare(target(name)[0].float().numpy(), op(operand)[0].float().numpy())
    return result


def run(args, tmp):
    noise = torch.randn(1, 64, 64, generator=torch.Generator().manual_seed(42)).bfloat16()
    initial = tmp / "noise.f32"
    noise.float().numpy().tofile(initial)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("KS_IMAGE_", "KS_VISION_"))}
    hashes = subprocess.check_output([args.build / "ks_image_tensor_tests", "--q4-hashes", args.q4],
                                     text=True, env=env).splitlines()
    if len(hashes) != 559:
        raise ValueError("Expected exactly 559 Metal weight hashes")
    # The native hash probe owns the lock until it exits.
    from model_lock import hold_for_process
    hold_for_process()
    folders = {}
    manifests = {}
    exact_modes = ["default", "ordered"]
    if args.mma:
        exact_modes.append("mma")
    for mode in [*exact_modes, "mpp"]:
        out = tmp / mode
        flags = dict(KS_IMAGE_LAYER_AUDIT="reference")
        if mode == "mma":
            flags["KS_IMAGE_ORDERED_MMA"] = "1"
        if mode == "mpp":
            flags["KS_IMAGE_FAST_MPP"] = "1"
        if mode == "ordered":
            flags.update(KS_IMAGE_DOT32="dit_reduce", KS_IMAGE_BF16_EXP="1", KS_IMAGE_VAE_AUDIT="metal")
        subprocess.run([args.build / "kernstride", "image", "generate", args.q4, "--prompt", PROMPT,
                        "--steps", "2", "--width", "128", "--height", "128", "--noise-f32", initial,
                        "--output", out], check=True, env=env | flags, timeout=600)
        info = json.loads((out / "manifest.json").read_text())
        if info["dit_ordered_mma"] is not (mode == "mma"):
            raise ValueError(f"Unexpected MMA selection for {mode}")
        plain = tmp / (mode + "-plain")
        plain_flags = {k: v for k, v in flags.items() if not k.endswith("_AUDIT")}
        subprocess.run([args.build / "kernstride", "image", "generate", args.q4, "--prompt", PROMPT,
                        "--steps", "2", "--width", "128", "--height", "128", "--noise-f32", initial,
                        "--output", plain], check=True, env=env | plain_flags, timeout=600)
        production = json.loads((plain / "manifest.json").read_text())
        identity = paired_run(info, production, q4=True)
        if info["dit_short_q4"] != (mode in ("default", "mma")) or info["dit_ordered"] != (mode != "mpp"):
            raise ValueError(f"Unexpected Q4 dispatch for {mode}")
        png_bytes(out, 128, 128)
        png_bytes(plain, 128, 128)
        if mode == "default":
            baseline = identity
        elif identity != baseline:
            raise ValueError("Q4 snapshot or condition changed across modes")
        np.testing.assert_array_equal(np.asarray(Image.open(plain / "image.png")),
                                      np.asarray(Image.open(out / "image.png")))
        folders[mode], manifests[mode] = out, info
    pipe = diffusers.QwenImage21Pipeline.from_pretrained(
        args.official, dtype={"default": torch.bfloat16, "vae": torch.float32}, local_files_only=True)
    if (pipe.text_encoder.dtype, pipe.transformer.dtype, pipe.vae.dtype) != (
            torch.bfloat16, torch.bfloat16, torch.float32):
        raise ValueError("Unexpected reference dtype")

    def forward(checks=None):
        values, prediction = capture(pipe, noise, folders["ordered"], False, range(1, 36), 36, checks,
                                     forward_only=True)
        for info in manifests.values():
            np.testing.assert_array_equal(pipe.scheduler.sigmas.numpy(), np.float32(info["sigmas"]))
        return values, prediction

    official, _ = forward()
    matrices = load_q4(pipe, args.q4, dict(line.split() for line in hashes))
    vae = {}
    decoded, prediction = forward(vae)
    png = np.asarray(Image.open(folders["ordered"] / "image.png").convert("RGB"))
    expected = np.rint(prediction[:, :, :3] * 255).astype(np.uint8)
    np.testing.assert_equal(png.shape, expected.shape)
    result = dict(official=str(args.official), q4=str(args.q4), torch=torch.__version__,
                  transformers=transformers.__version__, diffusers=diffusers.__version__, matrices=matrices,
                  noise_sha256=digest(noise.float()), prompt=PROMPT, manifests=manifests,
                  ordered_png_differences=int(np.count_nonzero(png != expected)), vae_checks=vae)
    for mode, folder in folders.items():
        native = native_values(folder, decoded)
        if mode == "default":
            native_values(folder, official)
            result["quantization"] = stages(decoded, official, native)
        result[mode] = dict(implementation=stages(native, decoded, native),
                            combined=stages(native, official, native), same_input=replay(pipe, native, folder))
        print(mode, "first implementation difference", result[mode]["implementation"]["first"])
    for mode in exact_modes:
        pixels = np.asarray(Image.open(folders[mode] / "image.png").convert("RGB"))
        result[mode + "_png_differences"] = int(np.count_nonzero(pixels != expected))
    result["attention_mlp"] = trace_attention_mlp(pipe.transformer.transformer_blocks[0],
                                                   folders["mpp"], folders["ordered"])
    ordered = result["ordered"]["implementation"]
    for mode, folder in folders.items():
        target = folders["ordered"] if mode == "mpp" else None
        result[mode]["mlp"] = {
            f"step.{step}.transformer_blocks.{index}": replay_block(block, folder, step, index, target)
            for index, block in enumerate(pipe.transformer.transformer_blocks)
            for step in (1, 2)
        }
    vae["pixels"] = dict(fp32_bit_differences=ordered["stages"]["vae.pixels"]["bit_differences"])
    args.report.write_text(json.dumps(result, indent=2, allow_nan=False))
    for mode in exact_modes:
        measured = result[mode]["implementation"]
        if (not manifests[mode]["dit_ordered"] or len(measured["stages"]) != 693
                or measured["first"] or result[mode + "_png_differences"]):
            raise ValueError(f"{mode} checkpoints or RGB mismatch at {measured['first'] or 'PNG/count'}")
        for key, item in result[mode]["same_input"].items():
            if not key.endswith("_norm") and item["bit_differences"]:
                raise ValueError(f"{mode} same-input projection or attention differs at {key}")
    for key, item in result["mpp"]["implementation"]["stages"].items():
        if key.startswith(("text.", "prefix.")) and item["bit_differences"]:
            raise ValueError(f"MPP conditioning differs from decoded Diffusers at {key}")
    if len(vae) != 107 or any(v["fp32_bit_differences"] for v in vae.values()):
        raise ValueError("Ordered VAE differs from decoded Diffusers")
    for mode in folders:
        for key, item in result[mode]["mlp"].items():
            for op, diff in item["local"].items():
                if (mode != "mpp" or op in ("input", "swiglu", "residual")) and diff["different"]:
                    raise ValueError(f"{mode} same-input MLP differs at {key}.{op}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mma", action="store_true", help="Also require the expanded ordered MMA plan")
    for name in ("build", "official", "q4", "report"):
        parser.add_argument(name, type=Path)
    params = parser.parse_args()
    torch.set_num_threads(8)
    with tempfile.TemporaryDirectory() as directory:
        run(params, Path(directory))
