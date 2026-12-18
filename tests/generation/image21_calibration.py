"""Exercise native calibration and publication with local unpacked BF16 and MLX snapshots."""
import argparse
import filecmp
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def check_rows(folder):
    manifest = json.loads((folder / "manifest.json").read_text())
    with (folder / "moments.tsv").open("rb") as f:
        header = f.readline().decode().strip().split()
        assert header[:3] == ["#", "kernstride-image-moments-v2", manifest["snapshot_id"]]
        digest = hashlib.sha256()
        rows = {}
        for line in f:
            digest.update(line)
            key, count, _ = line.decode().split(" ", 2)
            assert key not in rows, key
            rows[key] = int(count)
    assert header[3:] == [str(len(rows)), digest.hexdigest()]
    target = manifest["width"] * manifest["height"] // 256 * len(manifest["step_seconds"])
    prefix, = manifest["prefix_tokens"]
    for layer in range(32):
        # The last block only needs K/V for the prefix.
        for part in ("attn.to_k", "attn.to_v", "attn.to_q", "attn.to_out.0",
                     "img_mlp.gate_layer", "img_mlp.proj", "img_mlp.out"):
            key = f"transformer_blocks.{layer}.{part}"
            expected = target + (prefix if layer < 31 or part in ("attn.to_k", "attn.to_v") else 0)
            assert rows[key] == expected, (folder.name, key, rows[key], expected)
    return manifest


def calibration(build, bf16, mlx, root):
    env = {k: v for k, v in os.environ.items() if not k.startswith("KS_IMAGE_")}
    env["KS_IMAGE_CALIBRATE"] = "1"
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
        info = check_rows(folder)
        if name in ("q4", "mixed"):
            assert info["dit_short_q4"] == (name == "q4")
        if name == "ordered":
            assert info["dit_ordered"]
        if name == "baseline":
            identity = subprocess.check_output([build / "ks_pack_image21", "--check-bf16", bf16], text=True)
            assert identity.strip() == info["snapshot_id"]
            result = subprocess.check_output([build / "ks_pack_image21", "--check-bf16", bf16,
                                              "--quantization-plan"], text=True)
            stamp, matrices = result.splitlines()
            assert stamp.split()[0] == info["snapshot_id"]
            plan = json.loads(matrices)
            uniform = {key for key, flag in plan["text_encoder"].items() if flag}
            expected = {"model.language_model.embed_tokens.weight", "model.visual.pos_embed.weight"}
            if "lm_head.weight" in plan["text_encoder"]:
                expected.add("lm_head.weight")
            assert uniform == expected
            assert not any(plan["transformer"].values())
            assert plan["vae"]["encoder.norm_out.gamma"] == "flatten"
            assert plan["vae"]["decoder.conv_out.weight"] == "ohwi"
            assert len(plan["transformer"]) == 232 and len(plan["text_encoder"]) == 341 + len(expected)
    for filename in ("image.png", "moments.tsv"):
        assert filecmp.cmp(root / "baseline" / filename, root / "reference" / filename, shallow=False), filename


def switches(build, mlx, root):
    env = {k: v for k, v in os.environ.items() if not k.startswith("KS_IMAGE_")}
    for value in (None, "0", "1", "10"):
        folder = root / f"switch-{value}"
        flags = {} if value is None else {"KS_IMAGE_CALIBRATE": "0", "KS_IMAGE_DIRECT": value}
        subprocess.run([build / "kernstride", "image", "generate", mlx, "--prompt", "orange cat",
                        "--width", "128", "--height", "128", "--steps", "2", "--output", folder],
                       env=env | flags, check=True, timeout=600)
        assert not (folder / "moments.tsv").exists()
        info = json.loads((folder / "manifest.json").read_text())
        assert info["dit_replays"] == (0 if value == "1" else 1), (value, info)


def invalid_selectors(build, mlx, root):
    env = {k: v for k, v in os.environ.items() if not k.startswith("KS_IMAGE_")}
    for key, value in (("KS_IMAGE_DOT32", "junk"), ("KS_IMAGE_BF16_EXP", "10"), ("KS_IMAGE_ORDERED_MMA", "10")):
        folder = root / key
        result = subprocess.run([build / "kernstride", "image", "generate", mlx, "--prompt", "orange cat",
                                 "--width", "128", "--height", "128", "--steps", "1", "--output", folder],
                                env=env | {key: value}, capture_output=True, timeout=600)
        assert result.returncode == 1 and key.encode() in result.stderr, (key, result.stderr)
        assert not folder.exists()


def dispatch(build, mlx, root):
    env = {k: v for k, v in os.environ.items() if not k.startswith("KS_IMAGE_")}
    env["KS_IMAGE_ORDERED_MMA"] = "1"
    for name, flags in (("auto", {}), ("vae-only", {"KS_IMAGE_VAE_AUDIT": "ordered"}),
                        *((mode, {"KS_IMAGE_DOT32": mode}) for mode in
                          ("all", "dit", "dit_input", "dit_proj", "dit_mlp")),
                        ("copy", {"KS_IMAGE_COPY_WEIGHTS": "0"}),
                        ("fast", {"KS_IMAGE_FAST_MPP": "0"}), ("mma", {"KS_IMAGE_MMA": "10"})):
        size = "256" if name == "mma" else "128"
        folder = root / name
        subprocess.run([build / "kernstride", "image", "generate", mlx, "--prompt", "orange cat",
                        "--width", size, "--height", size, "--steps", "2", "--output", folder],
                       env=env | flags, check=True, timeout=600)
        info = json.loads((folder / "manifest.json").read_text())
        if name == "auto":
            baseline = info
        elif name == "mma":
            # 256 rows use dense attention, where the experimental kernel
            # changes reduction order. Compare to the default at the same size.
            reference = root / "dense"
            subprocess.run([build / "kernstride", "image", "generate", mlx, "--prompt", "orange cat",
                            "--width", size, "--height", size, "--steps", "2", "--output", reference],
                           env=env, check=True, timeout=600)
            assert filecmp.cmp(reference / "image.png", folder / "image.png", shallow=False)
        else:
            assert filecmp.cmp(root / "auto/image.png", folder / "image.png", shallow=False), name
            for key in ("dit_ordered_mma", "dit_short_q4", "vae_prefetched_weights"):
                assert info[key] == baseline[key], (name, key, info[key], baseline[key])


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
    assert (metal / "vae.input.raw").is_file()
    assert json.loads((metal / "manifest.json").read_text())["dit_ordered"]

    for direct in ("0", "1"):
        folder = run("cfg-" + direct, dict(KS_IMAGE_LAYER_AUDIT="1", KS_IMAGE_DIRECT=direct),
                     "--guidance", "4", "--negative-prompt", "dog")
        lines = (folder / "layers.sha256").read_text().splitlines()
        names = {line.split()[0] for line in lines}
        assert len(names) == len(lines) == 464
        for branch in ("positive", "negative"):
            assert f"text.{branch}.condition" in names
            assert f"prefix.{branch}.transformer_blocks.30.mlp" in names
            for step in (1, 2):
                assert f"step.{step}.{branch}.transformer_blocks.31.attention" in names
                assert f"step.{step}.{branch}" in names
        if direct == "1":
            for file in ("image.png", "layers.sha256"):
                assert filecmp.cmp(root / "cfg-0" / file, folder / file, shallow=False)

    # 64 snapshots of 1024 x 4096 BF16 values fill the entire 512 MiB budget.
    full = run("limit", dict(KS_IMAGE_LAYER_AUDIT="1"), size=512)
    shard = run("sharded", dict(KS_IMAGE_LAYER_AUDIT="shard0"), size=512)
    lines = (full / "layers.sha256").read_text().splitlines()
    assert len(lines) == 234
    assert sum(int(v.split()[1]) for v in lines if v.startswith("step.1.transformer")) == 512 << 20
    assert set((shard / "layers.sha256").read_text().splitlines()) <= set(lines)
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
    with tempfile.TemporaryDirectory() as tmp:
        publication(args.build / "ks_pack_image21", args.mlx.resolve(), Path(tmp))
        switches(args.build, args.mlx, Path(tmp))
        invalid_selectors(args.build, args.mlx, Path(tmp))
        dispatch(args.build, args.mlx, Path(tmp))
        layer_audits(args.build, args.mlx, Path(tmp))
        calibration(args.build, args.bf16, args.mlx, Path(tmp))
        if args.race_moments:
            for restore in (False, True):
                with tempfile.TemporaryDirectory(dir=tmp) as race:
                    conversion_race(args.build, args.bf16.resolve(), args.race_moments, Path(race), restore)
