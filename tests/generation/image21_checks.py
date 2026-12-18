"""Independent checks for fixed Qwen-Image-2.1 generation and editing runs."""
import hashlib
import math
import re
import struct
import zlib


SYSTEM_TOKENS = 14  # Counted by the encoder, dropped before conditioning.


def unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return obj


def f32(x):
    return struct.unpack("f", struct.pack("f", x))[0]


def schedule(size, steps, height=None):
    # FlowMatch rounds the grid, shift and terminal stretch in float32.
    shift = f32(math.exp(0.5 + 0.4 * (size * (height or size) // 256 - 256) / 7936))
    values = []
    for i in range(steps):
        t = f32((steps - i) / steps)
        delta = f32(f32(1 / t) - 1)
        values.append(f32(shift / f32(shift + delta)))
    if steps > 1:
        scale = f32(f32(1 - values[-1]) / f32(0.98))
        values = [f32(1 - f32(f32(1 - x) / scale)) for x in values]
    return values + [0.0]


def manifest(info, *, q4, size=128, steps=2, seed=0, noise="f32", cpu_vae=False,
             height=None, guidance=1, rgba=False, references=None, direct=False, prefetch=True,
             explicit_sigmas=None):
    height = height or size
    references = references or []
    expected = dict(model="Qwen-Image-2.1", backend="Metal", precision="bf16", vae="fp32",
                    vae_backend="CPU-Accelerate-audit" if cpu_vae else "Metal-ordered",
                    width=size, height=height, seed=seed, noise=noise, condition_kv="per-branch",
                    color="sRGB", alpha="straight" if rgba else "none", references=references)
    if q4:
        expected.update(weight_format="mlx-affine", bits=4, group_size=64)
    elif any(k in info for k in ("weight_format", "bits", "group_size")):
        raise ValueError("Unexpected quantization metadata")
    for key, value in expected.items():
        if type(info.get(key)) is not type(value) or info[key] != value:
            raise ValueError(f"Unexpected {key}")
    if any(type(x) is not int for pair in info["references"] for x in pair):
        raise ValueError("Invalid reference dimensions")
    if type(info["guidance"]) not in (int, float) or info["guidance"] != guidance:
        raise ValueError("Unexpected guidance")
    snapshot = info["snapshot_id"]
    if not isinstance(snapshot, str) or not re.fullmatch("[0-9a-f]{64}", snapshot):
        raise ValueError("Invalid snapshot_id")
    slots = sum(w * h // 1024 for w, h in references)
    for key in ("condition_tokens", "prefix_tokens"):
        tokens = info[key]
        if (not isinstance(tokens, list) or len(tokens) != (2 if guidance > 1 else 1)
                or any(type(n) is not int or n <= slots for n in tokens)):
            raise ValueError(f"Unexpected {key}")
    if (max(info["condition_tokens"]) + SYSTEM_TOKENS > 8192
            or info["prefix_tokens"] != [n + 3 * slots for n in info["condition_tokens"]]):
        raise ValueError("Inconsistent condition and prefix lengths")
    expected_sigmas = schedule(size, steps, height) if explicit_sigmas is None else list(map(f32, explicit_sigmas))
    sigmas = info["sigmas"]
    if (not isinstance(sigmas, list) or len(sigmas) != steps + 1
            or any(type(x) not in (int, float) or not 0 <= x <= 1 for x in sigmas)
            or sigmas[-1] != 0 or any(x <= y for x, y in zip(sigmas, sigmas[1:]))
            or list(map(f32, sigmas)) != expected_sigmas):
        raise ValueError("Unexpected FlowMatch schedule")
    check_execution(info, steps, q4=q4, direct=direct, prefetch=prefetch and not cpu_vae)
    tiles = ((size + 511) // 512) * ((height + 511) // 512) if size * height > 512**2 else 0
    if type(info["vae_tiles"]) is not int or info["vae_tiles"] != tiles:
        raise ValueError("Unexpected VAE tile count")
    check_measurements(info, steps, cpu_vae=cpu_vae)
    return snapshot, info["condition_tokens"][0]


def check_execution(info, steps, *, q4, direct=False, prefetch=True):
    # These fixtures launch a fresh CLI process. A resident model may have a plan hit.
    replays = info["dit_replays"]
    if (info["dit_plan_hit"] is not False or type(replays) is not int
            or replays != (0 if direct else steps - 1)):
        raise ValueError("Unexpected DiT plan reuse or replay count")
    ordered, short, mma = (info[k] for k in ("dit_ordered", "dit_short_q4", "dit_ordered_mma"))
    packed, panels = "dit_layout" in info, "mlp_layout" in info
    if ((packed and (info["dit_layout"] != "dot32-mma-v1" or panels or q4 or not mma))
            or (panels and (info["mlp_layout"] != "panel32-v1" or ordered))):
        raise ValueError("Invalid weight layout")
    target = info["width"] * info["height"] // 256
    prefix = max(info["prefix_tokens"])
    single = len(info["prefix_tokens"]) == 1
    medium = info["width"] == info["height"] == 256 and prefix + SYSTEM_TOKENS <= 64
    if (any(type(x) is not bool for x in (ordered, short, mma))
            or (short and (not q4 or not ordered or max(target, prefix) > 64))
            or (ordered and not short and (not single or max(target, prefix) > 4096))
            or (mma and (not ordered or info["references"] or prefix > 64))
            or (mma and q4 and (not short or target != 64))
            or (mma and not q4 and not packed and target != 64 and not medium)):
        raise ValueError("Inconsistent DiT dispatch")
    count = info["vae_prefetched_weights"]
    vae, prepare = info["vae_prepare_seconds"], info["mma_prepare_seconds"]
    if (type(count) is not int or count < 0 or (count and not (prefetch and mma))
            or any(type(t) not in (int, float) or not math.isfinite(t) or t < 0 for t in (vae, prepare))
            or (count == 0 and vae != 0) or ((packed or not mma) and prepare != 0)):
        raise ValueError("Inconsistent MMA or VAE preparation")


def paired_run(audit, production, *, q4):
    identity = manifest(audit, q4=q4)
    if manifest(production, q4=q4) != identity:
        raise ValueError("Production and audit runs differ")
    for field in ("dit_ordered", "dit_short_q4", "dit_ordered_mma", "dit_layout", "mlp_layout"):
        if audit.get(field) != production.get(field):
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


def check_measurements(info, count, *, cpu_vae=False):
    stages = {key: info["seconds"][key] for key in ("load", "condition", "denoise", "vae", "png")}
    steps = info["step_seconds"]
    if not isinstance(steps, list) or len(steps) != count:
        raise ValueError("Unexpected number of step timings")
    preparation = [info[k] for k in ("mma_prepare_seconds", "vae_prepare_seconds") if k in info]
    for x in [*stages.values(), *steps, *preparation]:
        if type(x) not in (int, float) or not math.isfinite(x) or x < 0:
            raise ValueError("Invalid duration")
    if type(info["estimated_peak_bytes"]) is not int or info["estimated_peak_bytes"] <= 0:
        raise ValueError("Invalid estimated peak")
    peak = info["metal_sampled_peak_bytes"]
    if type(peak) is not int or peak <= 0:
        raise ValueError("Invalid Metal peak")
    for key in ("denoise_metal_sampled_peak_bytes", "vae_metal_sampled_peak_bytes"):
        cpu = cpu_vae and key.startswith("vae_")
        if type(info[key]) is not int or not (info[key] == 0 if cpu else 0 < info[key] <= peak):
            raise ValueError(f"Invalid {key}")
    for key in ("process_footprint_peak_bytes", "process_resident_peak_bytes"):
        if info[key] is not None and (type(info[key]) is not int or info[key] <= 0):
            raise ValueError(f"Invalid {key}")

    # Timers are printed with nine significant digits. VAE prefetch is
    # nested in MMA preparation, or in conditioning with prepacked weights.
    mma = info.get("mma_prepare_seconds", 0)
    vae = info.get("vae_prepare_seconds", 0)
    packed = info.get("dit_layout") == "dot32-mma-v1"
    if (math.fsum(steps) + mma > stages["denoise"] * (1 + 1e-8)
            or vae > (stages["condition"] if packed else mma) * (1 + 1e-8)
            or (packed and mma != 0)):
        raise ValueError("Inconsistent stage timings")
    return stages, steps, peak


def png_bytes(folder, width, height, channels=3):
    """Validate the native encoder's 8-bit, non-interlaced sRGB output."""
    return validate_png((folder / "image.png").read_bytes(), width, height, channels)


def validate_png(data, width, height, channels=3):
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("Invalid PNG signature")
    offset = 8

    def chunk(expected):
        nonlocal offset
        if offset + 12 > len(data):
            raise ValueError("Truncated PNG")
        size, kind = struct.unpack_from(">I4s", data, offset)
        end = offset + 8 + size
        if (kind != expected or end + 4 > len(data)
                or zlib.crc32(data[offset + 4:end]) != struct.unpack_from(">I", data, end)[0]):
            raise ValueError(f"Invalid PNG chunk {expected}")
        payload = data[offset + 8:end]
        offset = end + 4
        return payload

    header = struct.pack(">IIBBBBB", width, height, 8, 6 if channels == 4 else 2, 0, 0, 0)
    if chunk(b"IHDR") != header or chunk(b"sRGB") != b"\0":
        raise ValueError("Unexpected PNG header or color space")
    compressed = bytearray(chunk(b"IDAT"))
    while data[offset + 4:offset + 8] == b"IDAT":
        compressed.extend(chunk(b"IDAT"))
    if chunk(b"IEND") or offset != len(data):
        raise ValueError("Unexpected PNG trailer")
    stride = 1 + width * channels
    decoder = zlib.decompressobj()
    try:
        pixels = decoder.decompress(compressed, height * stride + 1)
    except zlib.error as error:
        raise ValueError("Invalid PNG compression") from error
    if (not decoder.eof or decoder.unused_data or len(pixels) != height * stride
            or any(x > 4 for x in pixels[::stride])):
        raise ValueError("Invalid PNG scanlines")
    return data


def read_raw(path, dtype):
    import numpy as np
    # fromfile silently discards partial elements. Keep writable storage for torch.
    return np.frombuffer(bytearray(path.read_bytes()), dtype)
