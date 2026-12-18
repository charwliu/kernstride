"""Compare all 234 ordered image checkpoints, including sharded DiT traces."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

from image21_checks import SYSTEM_TOKENS, manifest, png_bytes


def keys(shard, cfg=False):
    branches = ("positive.", "negative.") if cfg else ("",)
    for branch in branches:
        yield f"text.{branch}embedding"
        for block in range(36):
            yield f"text.{branch}layer.{block}"
        yield f"text.{branch}condition"
    for branch in branches:
        for block in range(31):
            for op in ("attention", "mlp"):
                yield f"prefix.{branch}transformer_blocks.{block}.{op}"
    yield "noise"
    for step in (1, 2):
        for branch in branches:
            for block in range(32):
                if shard is None or block % 5 == shard:
                    for op in ("attention", "mlp"):
                        yield f"step.{step}.{branch}transformer_blocks.{block}.{op}"
            yield f"step.{step}." + (branch.rstrip(".") or "positive")
        yield f"step.{step}.latent"
    yield "vae.pixels"


def checkpoints(path, size, tokens, shard=None):
    lines = (path / "layers.sha256").read_text().splitlines()
    records = {}
    for expected, line in zip(keys(shard, len(tokens) == 2), lines, strict=True):
        name, count, digest = line.split()
        prefix = tokens[1] if ".negative." in expected else tokens[0]
        if expected.startswith("text.") and not expected.endswith(".condition"):
            expected_bytes = (prefix + SYSTEM_TOKENS) * 4096 * 2  # fixed system prompt
        elif expected.startswith(("prefix.", "text.")):
            expected_bytes = prefix * 4096 * 2
        elif expected == "vae.pixels":
            expected_bytes = size * size * 4 * 4
        elif "transformer_blocks" in expected:
            expected_bytes = (size // 16) ** 2 * 4096 * 2
        else:
            expected_bytes = (size // 16) ** 2 * 64 * 2
        if name != expected or count != str(expected_bytes) or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError(f"{path}: malformed checkpoint at {expected}")
        records[name] = line
    return records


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
            q4 = "weight_format" in report
            snapshot, prefix = manifest(report, q4=q4, size=size, noise="mt19937_64")
            if snapshots.setdefault(layout, snapshot) != snapshot:
                raise ValueError(f"Snapshot changed in {path}")
            if layout == "packed" and snapshot == snapshots["original"]:
                raise ValueError(f"Packed checkpoint has original identity in {path}")
            identity = (prefix, q4)
            if common is None:
                common = identity
            if common != identity:
                raise ValueError(f"Different run parameters in {path}")
            if (any(report[k] is not False for k in ("dit_ordered", "dit_ordered_mma", "dit_short_q4"))
                    or type(report["dit_replays"]) is not int or report["dit_replays"] != int(mode != "direct")
                    or report.get("mlp_layout") != ("panel32-v1" if mode == "packed" else None)):
                raise ValueError(f"Unexpected execution path in {path}")
            for name, line in checkpoints(path, size, [prefix], shard).items():
                if merged.setdefault(name, line) != line:
                    raise ValueError(f"{path}: {merged[name]} != {line}")
            image = hashlib.sha256(png_bytes(path, size, size)).hexdigest()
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
    # Panel32 does not implement the short ordered Q4 path. Hold dispatch
    # constant while comparing layout and replay. BF16 is unordered here too.
    env["KS_IMAGE_DOT32"] = "off"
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
