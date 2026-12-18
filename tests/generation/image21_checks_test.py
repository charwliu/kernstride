"""Offline regression tests for image21 benchmark and reference checks."""
import csv
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from image21_benchmark import benchmark, measurements
from image21_checks import manifest, paired_run, reference_keys, reference_records, schedule
from image21_layers import keys, run


def fixture():
    return dict(model="Qwen-Image-2.1", backend="Metal", precision="bf16", vae="fp32",
                vae_backend="Metal-ordered", width=128, height=128, seed=0, noise="f32",
                guidance=1, condition_kv="per-branch", color="sRGB", alpha="none", references=[],
                snapshot_id="a" * 64, sigmas=[1, 0.0199999809, 0], prefix_tokens=[10],
                condition_tokens=[10], dit_ordered=True, dit_short_q4=False, dit_ordered_mma=False)


class ImageChecks(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(schedule(1024, 1), [1, 0])
        self.assertAlmostEqual(schedule(512, 2)[1], 0.0199999213, places=9)
        expected = [1, 0.608047247, 0.0200000405, 0]
        for actual, value in zip(schedule(1024, 3), expected, strict=True):
            self.assertAlmostEqual(actual, value, places=9)
        for steps in (20, 40, 1000):
            values = schedule(1024, steps)
            self.assertEqual(len(values), steps + 1)
            self.assertTrue(all(a > b for a, b in zip(values, values[1:])))

    def test_invalid_even_when_identical(self):
        for key, invalid in dict(snapshot_id=["", "z" * 64, "a" * 63, None], sigmas=[[1, .5, 0], [True, .02, 0]],
                                 references=[[[128, 128]]], backend=["CPU"], precision=["fp32"], vae=["bf16"],
                                 vae_backend=["CPU-Accelerate-audit"], guidance=[True], noise=["mt19937_64"],
                                 seed=[False], weight_format=[None], condition_kv=["shared"]).items():
            for value in invalid:
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    manifest(dict(fixture(), **{key: value}), q4=False)
        for tokens in ([], [1, 1], [0], [True], [8193], [1.5]):
            with self.subTest(tokens=tokens), self.assertRaises(ValueError):
                manifest(dict(fixture(), condition_tokens=tokens, prefix_tokens=tokens), q4=False)
        with self.assertRaises(ValueError):
            manifest(dict(fixture(), prefix_tokens=[11]), q4=False)
        manifest(dict(fixture(), vae_backend="CPU-Accelerate-audit"), q4=False, cpu_vae=True)

    def test_paired_native_runs(self):
        for q4 in (True, False):
            audit = fixture()
            if q4:
                audit.update(weight_format="mlx-affine", bits=4, group_size=64)
            paired_run(audit, audit.copy(), q4=q4)
            for change in (dict(snapshot_id="b" * 64), dict(sigmas=[1, .3, 0]), dict(dit_ordered_mma=True),
                           dict(condition_tokens=[11], prefix_tokens=[11]), dict(bits=8)):
                with self.subTest(q4=q4, change=change), self.assertRaises(ValueError):
                    paired_run(audit, dict(audit, **change), q4=q4)

    def test_first_and_subsequent_steps(self):
        info = dict(seconds=dict(load=0, condition=1, denoise=15, vae=1, png=0), step_seconds=[12, 1, 2],
                    metal_sampled_peak_bytes=100, process_footprint_peak_bytes=None, process_resident_peak_bytes=50)
        result = measurements(info, 3)
        self.assertEqual(result["first_step"], 12)
        self.assertEqual(result["median_step"], 1.5)
        self.assertIsNone(measurements(dict(info, step_seconds=[12]), 1)["median_step"])
        for x in (-1, float("nan"), float("inf"), True, "1"):
            for change in (dict(step_seconds=[12, x, 2]), dict(seconds=dict(info["seconds"], load=x)),
                           dict(mma_prepare_seconds=x), dict(vae_prepare_seconds=x)):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    measurements(dict(info, **change), 3)
        for key in ("estimated_peak_bytes", "metal_sampled_peak_bytes", "process_footprint_peak_bytes", "process_resident_peak_bytes",
                    "denoise_metal_sampled_peak_bytes", "vae_metal_sampled_peak_bytes"):
            for x in (-1, 0, True, 1.5):
                with self.subTest(key=key, x=x), self.assertRaises(ValueError):
                    measurements(dict(info, **{key: x}), 3)
        with self.assertRaises(ValueError):
            measurements(dict(info, denoise_metal_sampled_peak_bytes=101), 3)

    def test_benchmark_boundaries(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = SimpleNamespace(ks_baseline=root, executable=root, ks=root, bf16=root, mlx=root,
                                   output=root / "paired", steps=1, prompt="flower")

            def generate(cmd, **kwargs):
                dest = Path(cmd[-1])
                dest.mkdir()
                info = dict(fixture(), width=1024, height=1024, seed=2026, noise="mt19937_64", sigmas=[1, 0],
                            snapshot_id=("b" if dest.name in ("after", "ks-q4") else "a") * 64,
                            seconds=dict(load=1, condition=1, denoise=2, vae=1, png=0), step_seconds=[2],
                            metal_sampled_peak_bytes=100, process_footprint_peak_bytes=None,
                            process_resident_peak_bytes=None)
                if dest.name != "bf16":
                    info.update(weight_format="mlx-affine", bits=4, group_size=64)
                (dest / "manifest.json").write_text(json.dumps(info))
                (dest / "image.png").write_bytes(b"fixture")

            with patch("image21_benchmark.subprocess.run", generate), patch("builtins.print"):
                with self.assertRaisesRegex(ValueError, "after"):
                    benchmark(args)
                args.ks_baseline = None
                args.output = root / "variants"
                benchmark(args)
            with (args.output / "results.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([(r["first_step"], r["median_step"]) for r in rows], [("2", "")] * 3)

    def test_panel_comparison_holds_dispatch_constant(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = SimpleNamespace(build=root, model=root, output=root / "layers", sizes=[128, 512])
            with patch("image21_layers.subprocess.run") as launch, patch("image21_layers.compare"):
                run(args)
            generations = launch.call_args_list[1:]
            self.assertEqual(len(generations), 18)
            for call in generations:
                self.assertEqual(call.kwargs["env"]["KS_IMAGE_DOT32"], "off")

    def test_reference_trace(self):
        standard = list(keys(None))
        for q4, dot, count in ((True, "off", 1215), (False, "dit_reduce", 895), (False, "off", 670)):
            names = list(reference_keys(q4=q4, dot32=dot))
            self.assertEqual(len(names), count)
            self.assertEqual(len(set(names)), count)
            self.assertEqual([k for k in names if k in standard], standard)
        names = list(reference_keys(q4=True))
        index = names.index("step.1.transformer_blocks.0.mlp.gate")
        digest = hashlib.sha256(b"x").hexdigest()
        with tempfile.TemporaryDirectory() as tmp, patch.object(Path, "read_bytes", return_value=b"x"):
            def read(order):
                (Path(tmp) / "layers.sha256").write_text("".join(f"{k} 1 {digest}\n" for k in order))
                return list(reference_records(Path(tmp), q4=True))

            self.assertEqual(len(read(names)), 1215)
            for order in (names[::-1], names[:index] + names[index + 1:], names[:index + 1] + names[index:],
                          names[:-1], names + ["extra"]):
                with self.assertRaises(ValueError):
                    read(order)


if __name__ == "__main__":
    unittest.main()
