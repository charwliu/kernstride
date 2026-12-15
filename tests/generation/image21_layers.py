"""Compare all 234 ordered image checkpoints, including sharded DiT traces."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess


def keys(shard):
    yield "text.embedding"
    for block in range(36):
        yield f"text.layer.{block}"
    yield "text.condition"
    for block in range(31):
        for op in ("attention", "mlp"):
            yield f"prefix.transformer_blocks.{block}.{op}"
    yield "noise"
    for step in (1, 2):
        for block in range(32):
            if shard is None or block % 5 == shard:
                for op in ("attention", "mlp"):
                    yield f"step.{step}.transformer_blocks.{block}.{op}"
        yield f"step.{step}.positive"
        yield f"step.{step}.latent"
    yield "vae.pixels"


def compare(root, size, snapshots=None):
    merged = {}
    png = None
    if snapshots is None:
        snapshots = {}
    common = None
    for shard in ([None] if size == 128 else range(5)):
        tag = "" if shard is None else f"{size}-shard{shard}-"
        for mode in ("direct", "plan", "packed"):
            path = root / (tag + mode)
            report = json.loads((path / "manifest.json").read_text())
            layout = "packed" if mode == "packed" else "original"
            snapshot = report["snapshot_id"]
            if len(bytes.fromhex(snapshot)) != 32 or snapshots.setdefault(layout, snapshot) != snapshot:
                raise ValueError(f"Snapshot changed in {path}")
            if layout == "packed" and snapshot == snapshots["original"]:
                raise ValueError(f"Packed checkpoint has original identity in {path}")
            identity = [report.get(k) for k in ("seed", "guidance", "noise", "sigmas", "prefix_tokens",
                                                "condition_tokens", "precision", "weight_format", "bits", "group_size")]
            if common is None:
                common = identity
            sigmas = report["sigmas"]
            if (common != identity or identity[:3] != [0, 1, "mt19937_64"]
                    or len(sigmas) != 3 or not all(map(math.isfinite, sigmas))
                    or not sigmas[0] == 1 > sigmas[1] > sigmas[2] == 0
                    or report["condition_tokens"] != report["prefix_tokens"] or report["references"]
                    or report["precision"] != "bf16" or report["condition_kv"] != "per-branch"):
                raise ValueError(f"Different run parameters in {path}")
            prefix, = report["prefix_tokens"]
            if (report["width"] != size or report["height"] != size or report["dit_replays"] != int(mode != "direct")
                    or report.get("mlp_layout") != ("panel32-v1" if mode == "packed" else None)):
                raise ValueError(f"Unexpected execution path in {path}")
            lines = (path / "layers.sha256").read_text().splitlines()
            for expected, line in zip(keys(shard), lines, strict=True):
                name, count, digest = line.split()
                if name != expected or int(count) <= 0 or len(bytes.fromhex(digest)) != 32:
                    raise ValueError(f"{path}: malformed checkpoint at {expected}")
                if name.startswith("text.") and name != "text.condition":
                    expected_bytes = (prefix + 14) * 4096 * 2  # fixed system prompt
                elif name.startswith("prefix.") or name == "text.condition":
                    expected_bytes = prefix * 4096 * 2
                elif name == "vae.pixels":
                    expected_bytes = size * size * 4 * 4
                elif "transformer_blocks" in name:
                    expected_bytes = (size // 16) ** 2 * 4096 * 2
                else:
                    expected_bytes = (size // 16) ** 2 * 64 * 2
                if int(count) != expected_bytes:
                    raise ValueError(f"{path}: unexpected activation size at {name}")
                if merged.setdefault(name, line) != line:
                    raise ValueError(f"{path}: {merged[name]} != {line}")
            image = hashlib.sha256((path / "image.png").read_bytes()).hexdigest()
            if png is not None and png != image:
                raise ValueError(f"{path}: PNG mismatch")
            png = image
    ordered = [merged[name] for name in keys(None)]
    (root / f"{size}.sha256").write_text("\n".join(ordered) + "\n")
    print(f"{size} matched {len(ordered)} checkpoints, PNG SHA256 {png}", flush=True)


def run(args):
    root = args.output.resolve()
    root.mkdir(mode=0o700)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("KS_IMAGE_", "KS_VISION_"))}
    packed = root / "panels"
    subprocess.run([args.build / "ks_pack_image21", args.model, packed], check=True)
    snapshots = {}
    for size in args.sizes:
        for shard in ([None] if size == 128 else range(5)):
            tag = "" if shard is None else f"{size}-shard{shard}-"
            for mode in ("direct", "plan", "packed"):
                options = dict(env, KS_IMAGE_LAYER_AUDIT="1" if shard is None else f"shard{shard}")
                if mode == "direct":
                    options["KS_IMAGE_DIRECT"] = "1"
                subprocess.run([args.build / "kernstride", "image", "generate",
                                packed if mode == "packed" else args.model, "--prompt", "一朵花",
                                "--width", str(size), "--height", str(size), "--seed", "0",
                                "--guidance", "1", "--steps", "2", "--output", root / (tag + mode)],
                               env=options, check=True)
        compare(root, size, snapshots)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sizes", type=int, choices=(128, 512, 1024), nargs="+", default=[128])
    args = parser.parse_args()
    if len(set(args.sizes)) != len(args.sizes):
        parser.error("Duplicate image size")
    run(args)
