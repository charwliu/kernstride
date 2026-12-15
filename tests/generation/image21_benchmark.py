"""Run Qwen-Image-2.1 variants serially in fresh macOS processes."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import time


def snapshot(path):
    ref = path / "refs/main"
    return path / "snapshots" / ref.read_text().strip() if ref.is_file() else path


def benchmark(args):
    args.output.mkdir(parents=True)
    if args.ks_baseline:
        ks = snapshot(args.ks).resolve()
        models = [("before", args.ks_baseline, ks), ("after", args.executable, ks)]
    else:
        models = [("bf16", args.executable, args.bf16), ("mlx-4bit", args.executable, args.mlx),
                  ("ks-q4", args.executable, args.ks)]
    options = ["--prompt", args.prompt, "--width", "1024", "--height", "1024",
               "--steps", str(args.steps), "--seed", "2026", "--guidance", "1"]
    env = {k: v for k, v in os.environ.items() if not k.startswith(("KS_IMAGE_", "KS_VISION_"))}
    common = None
    for name, executable, model in models:
        dest = args.output / name
        cmd = [str(executable.resolve()), "image", "generate", str(snapshot(model).resolve()),
               *options, "--output", str(dest.resolve())]
        (args.output / f"{name}.json").write_text(json.dumps(cmd, ensure_ascii=False, indent=2))
        print(f"Running {name}", flush=True)
        start = time.perf_counter()
        with (args.output / f"{name}.log").open("w") as log:
            subprocess.run(["/usr/bin/time", "-l", *cmd], check=True, env=env, stderr=log)
        wall = time.perf_counter() - start
        result = json.loads((dest / "manifest.json").read_text())
        steps = result["step_seconds"]
        identity = [result[k] for k in ("width", "height", "seed", "noise", "guidance", "sigmas",
                                         "condition_tokens", "prefix_tokens", "references")]
        if args.ks_baseline:
            identity.append(result["snapshot_id"])
        if common is None:
            common = identity
        sigmas = result["sigmas"]
        if (common != identity or len(steps) != args.steps or identity[:5] != [1024, 1024, 2026, "mt19937_64", 1]
                or len(sigmas) != args.steps + 1 or sigmas[0] != 1 or sigmas[-1] != 0
                or not all(a > b for a, b in zip(sigmas, sigmas[1:]))):
            raise ValueError(f"Unexpected run parameters for {name}")
        expected = (None, None, None) if name == "bf16" else ("mlx-affine", 4, 64)
        if (result.get("weight_format"), result.get("bits"), result.get("group_size")) != expected:
            raise ValueError(f"Unexpected weights for {name}")
        row = dict(model=name, steps=args.steps, wall_seconds=wall, **result["seconds"], median_step=statistics.median(steps),
                   process_footprint_peak_bytes=result["process_footprint_peak_bytes"],
                   process_resident_peak_bytes=result["process_resident_peak_bytes"],
                   metal_sampled_peak_bytes=result["metal_sampled_peak_bytes"],
                   denoise_metal_sampled_peak_bytes=result.get("denoise_metal_sampled_peak_bytes"),
                   sha256=hashlib.sha256((dest / "image.png").read_bytes()).hexdigest())
        with (args.output / "results.csv").open("a", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=row)
            if stream.tell() == 0:
                writer.writeheader()
            writer.writerow(row)
        print(row, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("bf16", type=Path, nargs="?")
    parser.add_argument("mlx", type=Path, nargs="?")
    parser.add_argument("ks", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ks-baseline", type=Path, help="Compare two executables on KS-Q4 only. Omit bf16 and mlx.")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--prompt", default="A close-up photograph of a red apple with one green leaf "
                        "on a wooden table, warm natural window light.")
    args = parser.parse_args()
    if not 1 <= args.steps <= 1000 or (args.ks_baseline and (args.bf16 or args.mlx)) or (
            not args.ks_baseline and not (args.bf16 and args.mlx)):
        parser.error("Use 1–1000 steps and provide either bf16 and mlx or --ks-baseline")
    benchmark(args)
