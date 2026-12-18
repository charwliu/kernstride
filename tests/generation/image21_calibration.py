"""Exercise native calibration and publication with local unpacked BF16 and MLX snapshots."""
import argparse
import filecmp
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile

from image21_checks import SYSTEM_TOKENS, manifest, png_bytes, reference_records, unique_object
from image21_layers import checkpoints


def expected_moments(prefix, q4):
    # orange cat, 128 x 128, two steps. The text encoder retains 14 system rows.
    target = 2 * 64
    text = "language_model.model" if q4 else "model.language_model"
    time = "time_text_embed" if q4 else "time_text_embed.timestep_embedder"
    rows = {"img_in": (target, 64), "proj_out": (target, 4096), "norm_out.linear": (2, 4096),
            "txt_in.in_layer": (prefix, 4096), "txt_in.out_layer": (prefix, 4096),
            f"{time}.linear_1": (3, 256), f"{time}.linear_2": (3, 4096),
            "modulation.0" if q4 else "modulation.1": (3, 4096)}
    for layer in range(36):
        for part in ("self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o", "mlp.gate", "mlp.up", "mlp.down"):
            rows[f"{text}.layers.{layer}.{part}_proj"] = (prefix + SYSTEM_TOKENS, 12288 if part == "mlp.down" else 4096)
    for layer in range(32):
        for part in ("attn.to_k", "attn.to_v", "attn.to_q", "attn.to_out.0",
                     "img_mlp.gate_layer", "img_mlp.proj", "img_mlp.out"):
            # The last block only needs K/V for the prefix.
            n = target + (prefix if layer < 31 or part in ("attn.to_k", "attn.to_v") else 0)
            rows[f"transformer_blocks.{layer}.{part}"] = (n, 12288 if part == "img_mlp.out" else 4096)
    return rows


def check_moments(path, snapshot, expected):
    number = re.compile(rb"[0-9]+(?:[.][0-9]+)?(?:[eE][+-]?[0-9]+)?")
    # Halfway between the largest finite float32 and 2**128.
    overflow = float.fromhex("0x1.ffffffp127")
    pending = expected.copy()
    digest = hashlib.sha256()
    with path.open("rb") as f:
        header = f.readline()
        for line in f:
            digest.update(line)
            key, count, *values = line.split()
            key = key.decode("ascii")
            if not line.endswith(b"\n") or key not in pending:
                raise ValueError(f"Unexpected calibration record {key}")
            rows, width = pending.pop(key)
            if count != str(rows).encode() or len(values) != width:
                raise ValueError(f"Invalid calibration shape for {key}")
            for value in values:
                if not number.fullmatch(value) or float(value) >= overflow:
                    raise ValueError(f"Invalid calibration sum for {key}")
    stamp = f"# kernstride-image-moments-v2 {snapshot} {len(expected)} {digest.hexdigest()}\n"
    if pending or header != stamp.encode():
        raise ValueError("Incomplete or corrupt calibration")


def check_rows(folder, q4):
    info = json.loads((folder / "manifest.json").read_text())
    snapshot, prefix = manifest(info, q4=q4, noise="mt19937_64", direct=True)
    png_bytes(folder, 128, 128)
    check_moments(folder / "moments.tsv", snapshot, expected_moments(prefix, q4))
    return info


def expected_plan(text_keys, vae_shapes):
    # All text and DiT projections sampled by the fixed text-only fixture.
    text, dit = {}, {}
    for name in expected_moments(1, False):
        target = text if name.startswith("model.") else dit
        target[name + ".weight"] = False
    for key in ("model.language_model.embed_tokens.weight", "model.visual.pos_embed.weight"):
        text[key] = True
    if "lm_head.weight" in text_keys:
        text["lm_head.weight"] = True
    # Vision linear_fc2 has 4304 input columns, incompatible with G64.
    for layer in range(27):
        for op in ("attn.qkv", "attn.proj", "mlp.linear_fc1"):
            text[f"model.visual.blocks.{layer}.{op}.weight"] = False
    for block in ("merger", *(f"deepstack_merger_list.{i}" for i in range(3))):
        for op in ("linear_fc1", "linear_fc2"):
            text[f"model.visual.{block}.{op}.weight"] = False

    vae = {"quant_conv.weight": "ohwi", "post_quant_conv.weight": "ohwi"}

    def residual(base, shortcut=False):
        for i in (1, 2):
            vae[f"{base}.norm{i}.gamma"] = "flatten"
            vae[f"{base}.conv{i}.weight"] = "ohwi"
        if shortcut:
            vae[base + ".conv_shortcut.weight"] = "ohwi"

    for side, direction, repeats, transitions in (("encoder", "down", 2, (1, 2, 3)),
                                                  ("decoder", "up", 3, (2, 3, 4))):
        for op in ("conv_in", "conv_out", "mid_block.attentions.0.to_qkv", "mid_block.attentions.0.proj"):
            vae[f"{side}.{op}.weight"] = "ohwi"
        for op in ("norm_out", "mid_block.attentions.0.norm"):
            vae[f"{side}.{op}.gamma"] = "flatten"
        for i in range(2):
            residual(f"{side}.mid_block.resnets.{i}")
        for i in range(5):
            block = f"{side}.{direction}_blocks.{i}"
            for j in range(repeats):
                residual(f"{block}.resnets.{j}", j == 0 and i in transitions)
            if i < 4:
                sampler = f"{block}.{direction}sampler"
                vae[sampler + ".resample.1.weight"] = "ohwi"
                time = sampler + ".time_conv.weight"
                if (i < 3 if side == "decoder" else i > 0) and len(vae_shapes.get(time, ())) == 4:
                    vae[time] = "ohwi"
    return {"text_encoder": text, "transformer": dit, "vae": vae}


def check_plan(result, stamped, snapshot, expected):
    identity, matrices = result.splitlines()
    if identity != stamped.strip() or not re.fullmatch(snapshot + r" [0-9a-f]{64}", identity):
        raise ValueError("Quantization plan identity or inventory stamp mismatch")
    plan = json.loads(matrices, object_pairs_hook=unique_object)
    if plan != expected or any(type(v) is not bool for part in ("text_encoder", "transformer")
                               for v in plan[part].values()):
        raise ValueError("Wrong quantization plan")


def check_source_plan(packer, model, snapshot):
    command = [packer, "--check-bf16", model]
    stamped = subprocess.check_output([*command, "--with-stamp"], text=True)
    result = subprocess.check_output([*command, "--quantization-plan"], text=True)
    text_keys = json.loads((model / "text_encoder/model.safetensors.index.json").read_text())["weight_map"]
    with (model / "vae/diffusion_pytorch_model.safetensors").open("rb") as stream:
        length = int.from_bytes(stream.read(8), "little")
        header = json.loads(stream.read(length))
    shapes = {k: v["shape"] for k, v in header.items() if k != "__metadata__"}
    check_plan(result, stamped, snapshot, expected_plan(text_keys, shapes))


def calibration(build, bf16, mlx, root):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("KS_IMAGE_", "KS_VISION_"))}
    env["KS_IMAGE_CALIBRATE"] = "1"
    snapshots = {}
    for name, model, flags in [
        ("baseline", bf16, {}),
        ("reference", bf16, {"KS_IMAGE_LAYER_AUDIT": "reference"}),
        ("ordered", bf16, {"KS_IMAGE_DOT32": "dit_reduce"}),
        ("q4", mlx, {}),
        ("mixed", mlx, {"KS_IMAGE_FAST_MPP": "1"}),
    ]:
        folder = root / name
        subprocess.run([build / "kernstride", "image", "generate", model, "--prompt", "orange cat",
                        "--width", "128", "--height", "128", "--steps", "2", "--output", folder],
                       env=env | flags, check=True, timeout=600)
        q4 = name in ("q4", "mixed")
        info = check_rows(folder, q4)
        if snapshots.setdefault(q4, info["snapshot_id"]) != info["snapshot_id"]:
            raise ValueError("Calibration snapshot changed")
        if q4:
            assert info["dit_short_q4"] == (name == "q4")
        if name == "ordered":
            assert info["dit_ordered"]
        if name == "baseline":
            identity = subprocess.check_output([build / "ks_pack_image21", "--check-bf16", bf16], text=True)
            assert identity.strip() == info["snapshot_id"]
            check_source_plan(build / "ks_pack_image21", bf16, info["snapshot_id"])
    for filename in ("image.png", "moments.tsv"):
        assert filecmp.cmp(root / "baseline" / filename, root / "reference" / filename, shallow=False), filename


def q4_run(folder, size=128, *, direct=False, prefetch=True):
    info = json.loads((folder / "manifest.json").read_text())
    identity = manifest(info, q4=True, size=size, noise="mt19937_64", direct=direct, prefetch=prefetch)
    short = size == 128
    if info["dit_short_q4"] != short or info["dit_ordered"] != short:
        raise ValueError(f"Unexpected Q4 path in {folder}")
    return (identity, info["dit_ordered_mma"], png_bytes(folder, size, size)), info["vae_prefetched_weights"]


def switches(build, mlx, root):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("KS_IMAGE_", "KS_VISION_"))}
    for value in (None, "0", "1", "10"):
        folder = root / f"switch-{value}"
        flags = {} if value is None else {"KS_IMAGE_CALIBRATE": "0", "KS_IMAGE_DIRECT": value}
        subprocess.run([build / "kernstride", "image", "generate", mlx, "--prompt", "orange cat",
                        "--width", "128", "--height", "128", "--steps", "2", "--output", folder],
                       env=env | flags, check=True, timeout=600)
        assert not (folder / "moments.tsv").exists()
        result, _ = q4_run(folder, direct=value == "1")
        if result[1]:
            raise ValueError("Unexpected automatic MMA for two steps")
        if value is None:
            baseline = result
        elif result != baseline:
            raise ValueError(f"Direct switch changed the fixture in {folder}")


def invalid_selectors(build, mlx, root):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("KS_IMAGE_", "KS_VISION_"))}
    for key, value in (("KS_IMAGE_DOT32", "junk"), ("KS_IMAGE_BF16_EXP", "10"), ("KS_IMAGE_ORDERED_MMA", "10")):
        folder = root / key
        result = subprocess.run([build / "kernstride", "image", "generate", mlx, "--prompt", "orange cat",
                                 "--width", "128", "--height", "128", "--steps", "1", "--output", folder],
                                env=env | {key: value}, capture_output=True, timeout=600)
        assert result.returncode == 1 and key.encode() in result.stderr, (key, result.stderr)
        assert not folder.exists()


def dispatch(build, mlx, root):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("KS_IMAGE_", "KS_VISION_"))}
    env["KS_IMAGE_ORDERED_MMA"] = "1"

    def run(name, flags, size=128):
        folder = root / name
        subprocess.run([build / "kernstride", "image", "generate", mlx, "--prompt", "orange cat",
                        "--width", str(size), "--height", str(size), "--steps", "2", "--output", folder],
                       env=env | flags, check=True, timeout=600)
        allowed = flags.get("KS_IMAGE_COPY_WEIGHTS") != "1" and flags.get("KS_IMAGE_VAE_PREFETCH") != "0"
        result, count = q4_run(folder, size, prefetch=allowed)
        return result, count if allowed else None

    baseline, prefetched = run("auto", {})
    for name, flags in (("vae-only", {"KS_IMAGE_VAE_AUDIT": "ordered"}),
                        *((mode, {"KS_IMAGE_DOT32": mode}) for mode in
                          ("all", "dit", "dit_input", "dit_proj", "dit_mlp")),
                        ("copy", {"KS_IMAGE_COPY_WEIGHTS": "0"}),
                        ("fast", {"KS_IMAGE_FAST_MPP": "0"}),
                        ("no-prefetch", {"KS_IMAGE_VAE_PREFETCH": "0"}),
                        ("force-copy", {"KS_IMAGE_COPY_WEIGHTS": "1"}),
                        ("copy-no-prefetch", {"KS_IMAGE_COPY_WEIGHTS": "1", "KS_IMAGE_VAE_PREFETCH": "0"})):
        result, count = run(name, flags)
        if result != baseline or (count is not None and count != prefetched):
            raise ValueError(f"Q4 dispatch, identity or PNG changed for {name}")
    dense, _ = run("dense", {}, 256)
    experimental, _ = run("mma", {"KS_IMAGE_MMA": "10"}, 256)
    if dense[0] != baseline[0] or experimental != dense:
        raise ValueError("Unexpected dense attention result")


def cpu_vae(build, bf16, root):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("KS_IMAGE_", "KS_VISION_"))}
    env.update(KS_IMAGE_LAYER_AUDIT="reference", KS_IMAGE_VAE_AUDIT="ordered",
               KS_IMAGE_DOT32="dit_reduce", KS_IMAGE_BF16_EXP="1")
    for name, flags in (("cpu-vae", {}), ("cpu-no-prefetch", {"KS_IMAGE_VAE_PREFETCH": "0"})):
        folder = root / name
        subprocess.run([build / "kernstride", "image", "generate", bf16, "--prompt", "orange cat",
                        "--width", "128", "--height", "128", "--steps", "2", "--output", folder],
                       env=env | flags, check=True, timeout=600)
        info = json.loads((folder / "manifest.json").read_text())
        identity = manifest(info, q4=False, noise="mt19937_64", cpu_vae=True)
        if not info["dit_ordered"]:
            raise ValueError("CPU VAE audit requires ordered DiT")
        result = identity, info["dit_ordered_mma"], png_bytes(folder, 128, 128)
        if name == "cpu-vae":
            baseline = result
        elif result != baseline:
            raise ValueError("VAE prefetch changed CPU audit")


def check_metal_reference(folder):
    info = json.loads((folder / "manifest.json").read_text(), object_pairs_hook=unique_object)
    manifest(info, q4=True, noise="mt19937_64")
    if not info["dit_ordered"] or info["dit_short_q4"] or info["dit_ordered_mma"] or "mlp_layout" in info:
        raise ValueError("Expected explicit Q4 ordered reference")
    png_bytes(folder, 128, 128)
    raw = (folder / "vae.input.raw").read_bytes()
    if len(raw) != 8 * 8 * 64 * 4 or not all(math.isfinite(x) for x, in struct.iter_unpack("<f", raw)):
        raise ValueError("Invalid VAE input")
    for _ in reference_records(folder, q4=True):
        pass


def layer_audits(build, mlx, root):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("KS_IMAGE_", "KS_VISION_"))}

    def run(name, flags, *options, error=None, size=128):
        folder = root / name
        cmd = [build / "kernstride", "image", "generate", mlx, "--prompt", "orange cat", "--width", str(size),
               "--height", str(size), "--steps", "2", "--output", folder, *options]
        result = subprocess.run(cmd, env=env | flags, capture_output=True, timeout=600)
        if error:
            assert result.returncode == 1 and error in result.stderr, (name, result.stderr)
            assert not folder.exists()
            if error == b"KS_IMAGE_VAE_AUDIT":
                assert b"Denoising" not in result.stderr
            return
        assert result.returncode == 0, (name, result.stderr)
        return folder

    for mode, dot in (("unknown", "dit_reduce"), ("ordered", "dit_reduce"), ("metal", "off")):
        run("invalid-" + mode, dict(KS_IMAGE_LAYER_AUDIT="reference", KS_IMAGE_VAE_AUDIT=mode,
                                    KS_IMAGE_DOT32=dot), error=b"KS_IMAGE_VAE_AUDIT")
    metal = run("metal-reference", dict(KS_IMAGE_LAYER_AUDIT="reference", KS_IMAGE_VAE_AUDIT="metal",
                                        KS_IMAGE_DOT32="dit_reduce", KS_IMAGE_BF16_EXP="1"))
    check_metal_reference(metal)

    for direct in ("0", "1"):
        folder = run("cfg-" + direct, dict(KS_IMAGE_LAYER_AUDIT="1", KS_IMAGE_DIRECT=direct),
                     "--guidance", "4", "--negative-prompt", "dog")
        info = json.loads((folder / "manifest.json").read_text())
        identity = manifest(info, q4=True, noise="mt19937_64", guidance=4, direct=direct == "1")
        if direct == "0":
            cfg_snapshot = identity[0]
        elif identity[0] != cfg_snapshot:
            raise ValueError("CFG snapshot changed")
        checkpoints(folder, 128, info["prefix_tokens"])
        png_bytes(folder, 128, 128)
        if direct == "1":
            for file in ("image.png", "layers.sha256"):
                assert filecmp.cmp(root / "cfg-0" / file, folder / file, shallow=False)

    # 64 snapshots of 1024 x 4096 BF16 values fill the entire 512 MiB budget.
    full = run("limit", dict(KS_IMAGE_LAYER_AUDIT="1"), size=512)
    shard = run("sharded", dict(KS_IMAGE_LAYER_AUDIT="shard0"), size=512)
    for folder, index in ((full, None), (shard, 0)):
        info = json.loads((folder / "manifest.json").read_text())
        identity = manifest(info, q4=True, size=512, noise="mt19937_64")
        png_bytes(folder, 512, 512)
        current = checkpoints(folder, 512, info["prefix_tokens"], index)
        if index is None:
            baseline, records = identity, current
        elif identity != baseline or any(records[key] != line for key, line in current.items()):
            raise ValueError("Sharded audit differs from full audit")
    assert filecmp.cmp(full / "image.png", shard / "image.png", shallow=False)
    run("over-limit", dict(KS_IMAGE_LAYER_AUDIT="1"), size=544, error=b"Image audit workspace exceeded")


def conversion_race(build, bf16, moments, root, restore=False):
    # Wait for the first completed shard, then change a later component
    # without touching the original HF snapshot or any mapped weights.
    source = root / "source"
    (source / "vae").mkdir(parents=True)
    for part in ("processor", "text_encoder", "transformer", "scheduler", "model_index.json"):
        (source / part).symlink_to(bf16 / part)
    for path in (bf16 / "vae").iterdir():
        if path.name != "config.json":
            (source / "vae" / path.name).symlink_to(path)
    config = source / "vae/config.json"
    config.write_bytes((bf16 / "vae/config.json").read_bytes())
    dest = root / "stale"
    tool = Path(__file__).resolve().parents[2] / "tools/quantize_image21.py"
    with subprocess.Popen([sys.executable, tool, "--validator", build / "ks_pack_image21", source, dest, moments],
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as proc:
        first = proc.stdout.readline()
        if first.startswith("text_encoder "):
            obj = json.loads(config.read_bytes())
            obj["latents_mean"][0] += 0.25
            config.write_text(json.dumps(obj))
            if restore:
                # VAE config was already read before this shard was written.
                assert any(line.startswith("vae ") for line in proc.stdout)
                config.write_bytes((bf16 / "vae/config.json").read_bytes())
        _, error = proc.communicate(timeout=1200)
    assert proc.returncode and "source snapshot changed during quantization" in error, (first, error)
    assert not dest.exists()


def publication(packer, mlx, root):
    def stage(name):
        folder = root / name
        folder.mkdir()
        for part in ("model_index.json", "text_encoder", "transformer", "processor", "scheduler", "vae"):
            (folder / part).symlink_to(mlx / part)
        return folder

    missing = stage("missing-vocab")
    processor = missing / "processor"
    processor.unlink()
    processor.mkdir()
    for name in ("preprocessor_config.json", "added_tokens.json"):
        (processor / name).symlink_to(mlx / "processor" / name)
    for expected in (b"vocab.json", b"Expected Qwen3-VL byte vocabulary"):
        dest = root / "invalid-pack"
        result = subprocess.run([packer, missing, dest], capture_output=True, timeout=30)
        assert result.returncode == 1 and expected in result.stderr, result.stderr
        assert not dest.exists()
        (processor / "vocab.json").write_text("{}")

    # An empty directory created after Python's initial check must survive.
    dest = root / "existing"
    dest.mkdir()
    inode = dest.stat().st_ino
    candidate = stage("candidate")
    result = subprocess.run([packer, "--publish-mlx", candidate, dest], capture_output=True)
    assert result.returncode == 1 and b"Cannot publish" in result.stderr, result.stderr
    assert dest.stat().st_ino == inode and not list(dest.iterdir()) and candidate.exists()

    # A link into a sibling directory would be reinterpreted after the move.
    external = root / "external"
    external.symlink_to(mlx / "processor")
    processor = candidate / "processor"
    processor.unlink()
    processor.symlink_to("../external")
    nested = root / "nested"
    nested.mkdir()
    result = subprocess.run([packer, "--publish-mlx", candidate, nested / "broken"], capture_output=True)
    assert result.returncode == 1 and b"non-relocatable link" in result.stderr, result.stderr
    assert candidate.exists() and not (nested / "broken").exists()

    # A path can leave the tree and come back via the old directory name.
    # Even a canonical target outside the tree can depend on that name.
    for kind in ("reentry", "alias", "nested-alias"):
        folder = stage(kind)
        (folder / "processor").unlink()
        (folder / "real").symlink_to(mlx / "processor")
        if kind == "reentry":
            (folder / "processor").symlink_to("../reentry/real")
        elif kind == "alias":
            alias = root / "indirect"
            alias.symlink_to(folder / "real")
            (folder / "processor").symlink_to(alias)
        else:
            external_dir = root / "linked-processor"
            external_dir.mkdir()
            for path in (mlx / "processor").iterdir():
                (external_dir / path.name).symlink_to(folder / "real" / path.name)
            (folder / "processor").symlink_to(external_dir)
        moved = root / (kind + "-published")
        subprocess.run([packer, "--check-mlx", folder], check=True)
        result = subprocess.run([packer, "--publish-mlx", folder, moved], capture_output=True)
        assert result.returncode == 1 and b"non-relocatable link" in result.stderr, (kind, result)
        assert folder.exists() and not moved.exists()

    internal = stage("internal")
    (internal / "processor").rename(internal / "original")
    (internal / "processor").symlink_to("original")
    subprocess.run([packer, "--publish-mlx", internal, nested / "internal"], check=True)
    subprocess.run([packer, "--check-mlx", nested / "internal"], check=True)

    # Renaming within the same parent preserves that link.
    subprocess.run([packer, "--publish-mlx", candidate, root / "sibling"], check=True)
    subprocess.run([packer, "--check-mlx", root / "sibling"], check=True)

    dest = root / "winner"
    candidates = [stage("first"), stage("second")]
    processes = [subprocess.Popen([packer, "--publish-mlx", src, dest], stderr=subprocess.PIPE)
                 for src in candidates]
    for proc in processes:
        proc.communicate(timeout=120)
    assert sorted(proc.returncode for proc in processes) == [0, 1]
    assert sum(src.exists() for src in candidates) == 1
    subprocess.run([packer, "--check-mlx", dest], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("build", "bf16", "mlx"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--race-moments", type=Path, help="Complete BF16 edit calibration for a full CPU conversion race")
    args = parser.parse_args()
    from model_lock import hold_for_process
    hold_for_process()
    with tempfile.TemporaryDirectory() as tmp:
        publication(args.build / "ks_pack_image21", args.mlx.resolve(), Path(tmp))
        switches(args.build, args.mlx, Path(tmp))
        invalid_selectors(args.build, args.mlx, Path(tmp))
        dispatch(args.build, args.mlx, Path(tmp))
        cpu_vae(args.build, args.bf16, Path(tmp))
        layer_audits(args.build, args.mlx, Path(tmp))
        calibration(args.build, args.bf16, args.mlx, Path(tmp))
        if args.race_moments:
            for restore in (False, True):
                with tempfile.TemporaryDirectory(dir=tmp) as race:
                    conversion_race(args.build, args.bf16.resolve(), args.race_moments, Path(race), restore)
