"""Independent checks for fixed, text-only Qwen-Image-2.1 test runs."""
import hashlib
import math
import re
import struct


def f32(x):
    return struct.unpack("f", struct.pack("f", x))[0]


def schedule(size, steps):
    # FlowMatch rounds the grid, shift and terminal stretch in float32.
    shift = f32(math.exp(0.5 + 0.4 * (size * size // 256 - 256) / 7936))
    values = []
    for i in range(steps):
        t = f32((steps - i) / steps)
        delta = f32(f32(1 / t) - 1)
        values.append(f32(shift / f32(shift + delta)))
    if steps > 1:
        scale = f32(f32(1 - values[-1]) / f32(0.98))
        values = [f32(1 - f32(f32(1 - x) / scale)) for x in values]
    return values + [0.0]


def manifest(info, *, q4, size=128, steps=2, seed=0, noise="f32", cpu_vae=False):
    expected = dict(model="Qwen-Image-2.1", backend="Metal", precision="bf16", vae="fp32",
                    vae_backend="CPU-Accelerate-audit" if cpu_vae else "Metal-ordered",
                    width=size, height=size, seed=seed, noise=noise, condition_kv="per-branch",
                    color="sRGB", alpha="none", references=[])
    if q4:
        expected.update(weight_format="mlx-affine", bits=4, group_size=64)
    elif any(k in info for k in ("weight_format", "bits", "group_size")):
        raise ValueError("Unexpected quantization metadata")
    for key, value in expected.items():
        if type(info.get(key)) is not type(value) or info[key] != value:
            raise ValueError(f"Unexpected {key}")
    if type(info["guidance"]) not in (int, float) or info["guidance"] != 1:
        raise ValueError("Expected guidance 1")
    snapshot = info["snapshot_id"]
    if not isinstance(snapshot, str) or not re.fullmatch("[0-9a-f]{64}", snapshot):
        raise ValueError("Invalid snapshot_id")
    for key in ("condition_tokens", "prefix_tokens"):
        tokens = info[key]
        if (not isinstance(tokens, list) or len(tokens) != 1 or type(tokens[0]) is not int
                or not 0 < tokens[0] <= 8192 or tokens != info["condition_tokens"]):
            raise ValueError(f"Unexpected {key}")
    sigmas = info["sigmas"]
    if (not isinstance(sigmas, list) or len(sigmas) != steps + 1
            or any(type(x) not in (int, float) or not 0 <= x <= 1 for x in sigmas)
            or sigmas[0] != 1 or sigmas[-1] != 0
            or list(map(f32, sigmas)) != schedule(size, steps)):
        raise ValueError("Unexpected FlowMatch schedule")
    return snapshot, tokens[0]


def paired_run(audit, production, *, q4):
    identity = manifest(audit, q4=q4)
    if manifest(production, q4=q4) != identity:
        raise ValueError("Production and audit runs differ")
    for field in ("dit_ordered", "dit_short_q4", "dit_ordered_mma"):
        if type(audit[field]) is not bool or audit[field] is not production[field]:
            raise ValueError(f"Production and audit disagree on {field}")
    return identity


def reference_keys(*, q4, dot32="off"):
    """Full reference trace for the short 128px two-step fixture."""
    full = q4 or dot32 == "all" or dot32.startswith("dit")
    yield "text.embedding"
    for i in range(36):
        base = f"text.layer.{i}"
        attention = full or i < 16
        mlp = full or dot32 == "mlp" or i in (0, 16, 34)
        for op in ("input_norm", "q_proj", "q_norm", "q_rope", "k_proj", "k_norm", "k_rope", "v_proj",
                   "alternative", "attention", "o_proj", "attention_residual", "post_norm", "gate", "up",
                   "swiglu", "down"):
            if not attention and op in ("input_norm", "q_proj", "q_norm", "k_proj", "k_norm", "o_proj"):
                continue
            if not mlp and op in ("gate", "up", "down"):
                continue
            yield f"{base}.{op}"
        yield base
    yield "text.condition"
    for op in ("text_norm", "in_proj", "gelu", "time", "time_fc1", "time_act1", "time_fc2", "time_act2"):
        yield "prefix." + op
    for stage in ("prefix", "step.1", "step.2"):
        if stage == "step.1":
            yield "noise"
        for op in ("input", "modulation", "modulated", "k_proj", "k_norm", "k_rope", "v_proj",
                   "q_proj", "q_norm", "q_rope", "sdpa", "out_proj"):
            if op in ("q_norm", "k_norm") and not (q4 or dot32 == "dit_reduce"):
                continue
            yield f"{stage}.{op}"
        prefix = stage == "prefix"
        for i in range(31 if prefix else 32):
            block = f"{stage}.transformer_blocks.{i}"
            yield block + ".attention"
            if (prefix and i == 5) or (not prefix and q4):
                mlp_name = "prefix.mlp5" if prefix else block + ".mlp"
                for op in ("input", "gate", "up", "swiglu", "down"):
                    yield f"{mlp_name}.{op}"
            yield block + ".mlp"
        if not prefix:
            yield stage + ".positive"
            yield stage + ".latent"
    yield "vae.pixels"


def reference_records(folder, **mode):
    lines = (folder / "layers.sha256").read_text().splitlines()
    for expected, line in zip(reference_keys(**mode), lines, strict=True):
        key, count, digest = line.split()
        if key != expected:
            raise ValueError(f"Unexpected checkpoint {key}, expected {expected}")
        raw = (folder / (key + ".raw")).read_bytes()
        if not raw or str(len(raw)) != count or hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"Invalid native checkpoint {key}")
        yield key, raw
