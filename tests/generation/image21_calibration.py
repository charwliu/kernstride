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
        calibration(args.build, args.bf16, args.mlx, Path(tmp))
        if args.race_moments:
            for restore in (False, True):
                with tempfile.TemporaryDirectory(dir=tmp) as race:
                    conversion_race(args.build, args.bf16.resolve(), args.race_moments, Path(race), restore)
