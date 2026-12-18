"""Offline regression tests for image21 benchmark and reference checks."""
import base64
import csv
import hashlib
import json
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zlib

from image21 import replay
from image21_benchmark import benchmark, measurements
from image21_calibration import (check_metal_reference, check_moments, check_plan, dispatch, expected_moments,
                                 expected_plan, switches)
from image21_checks import manifest, paired_run, png_bytes, reference_keys, reference_records, schedule
from image21_stream import check_image, check_stream
from image21_layers import checkpoints, keys, run


def png(width, height, pixels=None):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    raw = pixels if pixels is not None else bytes(height * (1 + width * 3))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"sRGB", b"\0")
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def fixture():
    return dict(model="Qwen-Image-2.1", backend="Metal", precision="bf16", vae="fp32",
                vae_backend="Metal-ordered", width=128, height=128, seed=0, noise="f32",
                guidance=1, condition_kv="per-branch", color="sRGB", alpha="none", references=[],
                snapshot_id="a" * 64, sigmas=[1, 0.0199999809, 0], prefix_tokens=[10],
                condition_tokens=[10], dit_ordered=False, dit_short_q4=False, dit_ordered_mma=False,
                dit_plan_hit=False, dit_replays=1, vae_prefetched_weights=0, vae_prepare_seconds=0,
                mma_prepare_seconds=0, vae_tiles=0, step_seconds=[1, 1],
                seconds=dict(load=1, condition=1, denoise=3, vae=1, png=0),
                estimated_peak_bytes=200, metal_sampled_peak_bytes=100,
                denoise_metal_sampled_peak_bytes=40, vae_metal_sampled_peak_bytes=20,
                process_footprint_peak_bytes=None, process_resident_peak_bytes=None)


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
        for tokens in ([], [1, 1], [0], [True], [8179], [8193], [1.5]):
            with self.subTest(tokens=tokens), self.assertRaises(ValueError):
                manifest(dict(fixture(), condition_tokens=tokens, prefix_tokens=tokens), q4=False)
        with self.assertRaises(ValueError):
            manifest(dict(fixture(), prefix_tokens=[11]), q4=False)
        manifest(dict(fixture(), condition_tokens=[8178], prefix_tokens=[8178]), q4=False)
        manifest(dict(fixture(), vae_metal_sampled_peak_bytes=0, vae_backend="CPU-Accelerate-audit"), q4=False, cpu_vae=True)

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

    def test_schedule_override(self):
        custom = [1, .5, 0]
        manifest(dict(fixture(), sigmas=custom), q4=False, explicit_sigmas=custom)
        with self.assertRaises(ValueError):
            manifest(fixture(), q4=False, explicit_sigmas=custom)

    def test_execution_limits(self):
        q4 = dict(fixture(), weight_format="mlx-affine", bits=4, group_size=64,
                  dit_ordered=True, dit_short_q4=True)
        for size, tiles in ((128, 0), (512, 0), (1024, 4)):
            info = dict(q4, width=size, height=size, sigmas=schedule(size, 2), vae_tiles=tiles,
                        dit_short_q4=size == 128, dit_ordered=size == 128)
            manifest(info, q4=True, size=size)
            with self.assertRaises(ValueError):
                manifest(dict(info, vae_tiles=tiles + 1), q4=True, size=size)
            if size > 128:
                with self.assertRaises(ValueError):
                    manifest(dict(info, dit_short_q4=True, dit_ordered=True), q4=True, size=size)
        for change in (dict(prefix_tokens=[65], condition_tokens=[65]), dict(mlp_layout="panel32-v1"),
                       dict(dit_layout="dot32-mma-v1", dit_ordered_mma=True)):
            with self.assertRaises(ValueError):
                manifest(dict(q4, **change), q4=True)
        manifest(dict(fixture(), mlp_layout="panel32-v1"), q4=False)
        for change in (dict(mlp_layout=None), dict(dit_layout="unknown"), dict(mlp_layout="unknown"),
                       dict(dit_ordered=True, dit_ordered_mma=True, dit_layout="dot32-mma-v1",
                            mlp_layout="panel32-v1"), dict(step_seconds=[1]), dict(estimated_peak_bytes=False),
                       dict(denoise_metal_sampled_peak_bytes=101), dict(vae_metal_sampled_peak_bytes=0)):
            bad = dict(fixture(), **change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                paired_run(bad, bad, q4=False)

    def test_plan_mutations(self):
        head = "lm_head.weight"
        time = "decoder.up_blocks.0.upsampler.time_conv.weight"
        plan = expected_plan({head}, {time: [1]*4})
        self.assertTrue(plan["text_encoder"][head])
        self.assertEqual(plan["vae"][time], "ohwi")
        minimal = expected_plan(set(), {})
        self.assertNotIn(head, minimal["text_encoder"])
        self.assertNotIn(time, minimal["vae"])
        snapshot = "a"*64
        identity = snapshot + " " + "b"*64

        def check(value, stamp=identity):
            check_plan(stamp + "\n" + json.dumps(value), identity, snapshot, plan)

        check(plan)
        duplicate = json.dumps(plan).replace('"lm_head.weight":', '"lm_head.weight": false, "lm_head.weight":')
        with self.assertRaises(ValueError):
            check_plan(identity + "\n" + duplicate, identity, snapshot, plan)
        for stamp in (snapshot, identity[:-1] + "0"):
            with self.assertRaises(ValueError):
                check(plan, stamp)
        for part, key, replacement in (("text_encoder", head, 1), ("vae", time, "flatten"),
                                       ("transformer", "img_in.weight", 0), ("vae", time, None),
                                       ("transformer", "proj_out.weight", None)):
            changed = plan[part].copy()
            if replacement is None:
                changed["unexpected"] = changed.pop(key)
            else:
                changed[key] = replacement
            with self.assertRaises(ValueError):
                check(dict(plan, **{part: changed}))

    def test_http_edit(self):
        raw = png(128, 128)
        def response(data):
            return dict(created=1, data=[dict(b64_json=base64.b64encode(data).decode())])
        check_image(response(raw), 128)
        extra_padding = response(raw)
        extra_padding["data"][0]["b64_json"] += "===="
        with self.assertRaises(ValueError):
            check_image(extra_padding, 128)
        for data in (raw[:24], raw[:-1], raw + b"x", png(64, 128)):
            with self.assertRaises(ValueError):
                check_image(response(data), 128)
        with self.assertRaises(ValueError):
            check_image(dict(response(raw), data=response(raw)["data"] * 2), 128)

    @patch("image21_calibration.reference_records", return_value=())
    def test_metal_reference(self, records):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            info = dict(fixture(), noise="mt19937_64", weight_format="mlx-affine", bits=4,
                        group_size=64, dit_ordered=True)
            (folder / "image.png").write_bytes(png(128, 128))
            def check(data, **change):
                (folder / "manifest.json").write_text(json.dumps(dict(info, **change)))
                (folder / "vae.input.raw").write_bytes(data)
                check_metal_reference(folder)
            raw = bytes(8 * 8 * 64 * 4)
            check(raw)
            records.assert_called_once_with(folder, q4=True)
            for data in (b"", raw[:-4], raw + b"x", struct.pack("<f", float("inf")) + raw[4:]):
                with self.assertRaises(ValueError):
                    check(data)
            for change in (dict(dit_ordered="false"), dict(dit_ordered=False), dict(dit_short_q4=True),
                           dict(vae_tiles=1), dict(dit_replays=0)):
                with self.assertRaises(ValueError):
                    check(raw, **change)

    def test_http_events(self):
        image = base64.b64encode(png(128, 128)).decode()
        progress = 'event: image.progress\ndata: {"type":"image.progress","completed":1,"total":1}\n\n'
        end = "event: image.completed\ndata: " + json.dumps(
            dict(type="image.completed", created=1, data=[dict(b64_json=image)])) + "\n\n"
        valid = progress + end
        check_stream(valid)
        for bad in (end + progress, end, valid[:-1], valid + end, valid.replace("1,", "true,", 1),
                    valid.replace('"total":1', '"total":2,"total":1'), valid.replace("progress", "error", 1),
                    valid.replace(image, "!"), valid.replace(image, base64.b64encode(png(2, 2)).decode())):
            with self.assertRaises(ValueError):
                check_stream(bad)

    def test_cli_plan_boundaries(self):
        manifest(dict(fixture(), dit_replays=0), q4=False, direct=True)
        for change in (dict(dit_plan_hit=True), dict(dit_plan_hit=0), dict(dit_replays=True),
                       dict(dit_replays=1.0), dict(dit_replays=500), dict(dit_replays=0)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                manifest(dict(fixture(), **change), q4=False)
        with self.assertRaises(ValueError):
            manifest(fixture(), q4=False, direct=True)

    def test_prefetch_and_dispatch(self):
        info = dict(fixture(), dit_ordered=True, vae_prefetched_weights=37, vae_prepare_seconds=.1,
                    mma_prepare_seconds=.3, dit_ordered_mma=True)
        manifest(info, q4=False)
        manifest(dict(info, dit_layout="dot32-mma-v1", mma_prepare_seconds=0, seconds=dict(info["seconds"], condition=.2)), q4=False)
        for change in (dict(vae_prefetched_weights=-1), dict(vae_prefetched_weights=0),
                       dict(vae_prefetched_weights=True), dict(vae_prefetched_weights=1.5),
                       dict(dit_ordered_mma=False), dict(dit_ordered=False), dict(vae_prepare_seconds=.4)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                manifest(dict(info, **change), q4=False)
        with self.assertRaises(ValueError):
            manifest(info, q4=False, prefetch=False)
        with self.assertRaises(ValueError):
            manifest(dict(info, vae_backend="CPU-Accelerate-audit"), q4=False, cpu_vae=True)
        q4 = dict(info, bits=4, group_size=64, weight_format="mlx-affine", dit_short_q4=True)
        paired_run(q4, q4, q4=True)
        with self.assertRaises(ValueError):
            malformed = dict(q4, dit_short_q4=False)
            paired_run(malformed, malformed, q4=True)

    def test_switch_and_dispatch_mutations(self):
        def generate(cmd, *, env, **kwargs):
            folder = cmd[cmd.index("--output") + 1]
            folder.mkdir()
            size = int(cmd[cmd.index("--width") + 1])
            short = size == 128
            mma = short and env.get("KS_IMAGE_ORDERED_MMA") == "1"
            prefetch = mma and env.get("KS_IMAGE_COPY_WEIGHTS") != "1" and env.get("KS_IMAGE_VAE_PREFETCH") != "0"
            info = dict(fixture(), width=size, height=size, sigmas=schedule(size, 2), noise="mt19937_64",
                        weight_format="mlx-affine", bits=4, group_size=64, dit_ordered=short,
                        dit_short_q4=short, dit_ordered_mma=mma, vae_prefetched_weights=int(prefetch),
                        dit_replays=int(env.get("KS_IMAGE_DIRECT") != "1"), step_seconds=[1, 1],
                        seconds=dict(load=1, condition=1, denoise=3, vae=1, png=0),
                        metal_sampled_peak_bytes=50, process_footprint_peak_bytes=None,
                        process_resident_peak_bytes=None)
            if folder.name == target:
                info.update(change)
            (folder / "manifest.json").write_text(json.dumps(info))
            (folder / "image.png").write_bytes(b"" if target == "empty" else png(size, size))

        with patch("image21_calibration.subprocess.run", generate):
            for run in (switches, dispatch):
                target = None
                with tempfile.TemporaryDirectory() as tmp:
                    run(Path(tmp), Path(tmp), Path(tmp))
            for target, change in (("switch-1", dict(dit_replays=False)), ("switch-0", dict(dit_plan_hit=True)),
                                   ("switch-10", dict(snapshot_id="b"*64)), ("empty", {}),
                                   ("auto", dict(dit_short_q4=False)), ("dense", dict(seed=2)),
                                   ("mma", dict(snapshot_id="b"*64)), ("copy", dict(vae_prefetched_weights=0)),
                                   *((name, dict(vae_prefetched_weights=1))
                                     for name in ("force-copy", "no-prefetch", "copy-no-prefetch"))):
                run = switches if target.startswith("switch") else dispatch
                with self.subTest(target=target), tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
                    run(Path(tmp), Path(tmp), Path(tmp))

    def test_first_and_subsequent_steps(self):
        info = dict(fixture(), seconds=dict(load=0, condition=1, denoise=15, vae=1, png=0), step_seconds=[12, 1, 2],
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

    def test_nested_timers(self):
        info = dict(fixture(), seconds=dict(load=0, condition=1, denoise=3, vae=1, png=0), step_seconds=[1, 1],
                    metal_sampled_peak_bytes=100, process_footprint_peak_bytes=None, process_resident_peak_bytes=50,
                    mma_prepare_seconds=1, vae_prepare_seconds=.5)
        measurements(info, 2)
        measurements(dict(info, step_seconds=[1.00000001, 1]), 2)
        packed = dict(info, dit_layout="dot32-mma-v1", mma_prepare_seconds=0)
        measurements(packed, 2)
        for bad in (dict(info, step_seconds=[3, 1]), dict(info, mma_prepare_seconds=1.1),
                    dict(info, vae_prepare_seconds=1.2), dict(packed, vae_prepare_seconds=1.2),
                    dict(packed, mma_prepare_seconds=.1)):
            with self.assertRaises(ValueError):
                measurements(bad, 2)

    def test_png_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = folder / "image.png"
            data = png(3, 2)
            path.write_bytes(data)
            self.assertEqual(png_bytes(folder, 3, 2), data)
            for invalid in (b"", data[:-1], data + b"x", data[:30] + b"x" + data[31:], png(2, 3),
                            png(3, 2, bytes(19)), png(3, 2, b"\x05" + bytes(19))):
                path.write_bytes(invalid)
                with self.assertRaises(ValueError):
                    png_bytes(folder, 3, 2)

    def test_calibration(self):
        for q4 in (True, False):
            rows = expected_moments(10, q4)
            self.assertEqual(len(rows), 484)
            self.assertEqual(rows["transformer_blocks.31.img_mlp.out"], (128, 12288))
            self.assertEqual(rows["transformer_blocks.31.attn.to_k"], (138, 4096))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "moments.tsv"
            def check(body):
                digest = hashlib.sha256(body).hexdigest()
                header = f"# kernstride-image-moments-v2 {'a'*64} {len(body.splitlines())} {digest}\n"
                path.write_bytes(header.encode() + body)
                check_moments(path, "a" * 64, {"x": (2, 2), "y": (1, 1)})
            good = b"x 2 0 1e-4\ny 1 0\n"
            check(good)
            for bad in (good[:-1], good.splitlines(True)[0], good + b"y 1 0\n", good.replace(b"x", b"z"),
                        good.replace(b"2 ", b"3 "), good.replace(b"0 ", b""),
                        *(good.replace(b"1e-4", x) for x in (b"-1", b"nan", b"inf", b"1e39", b"1_2"))):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    check(bad)

    def test_cfg_and_shard_mutations(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = folder / "layers.sha256"
            for cfg, shard in [(True, None), *((False, i) for i in range(5))]:
                tokens = [10, 9] if cfg else [10]
                lines = []
                for name in keys(shard, cfg):
                    n = 9 if ".negative." in name else 10
                    if name.startswith(("text.", "prefix.")):
                        n += 14 if name.startswith("text.") and not name.endswith(".condition") else 0
                        size = n * 8192
                    elif name == "vae.pixels":
                        size = 262144
                    else:
                        size = 524288 if "transformer_blocks" in name else 8192
                    lines.append(f"{name} {size} {'a'*64}")
                self.assertEqual(len(lines), 464 if cfg else (134 if shard < 2 else 130))
                path.write_text("\n".join(lines))
                checkpoints(folder, 128, tokens, shard)
                if not cfg:
                    for name in keys(shard):
                        if name.startswith("step.") and "transformer_blocks" in name:
                            self.assertEqual(int(name.split(".")[3]) % 5, shard)
                for bad in ([], lines[1:], lines[::-1], lines + lines[:1], [lines[1]] + lines[1:],
                            ["other 1 x"] + lines[1:], [lines[0][:-1] + "z"] + lines[1:],
                            [lines[0].replace("196608", "1")] + lines[1:]):
                    path.write_text("\n".join(bad))
                    with self.assertRaises(ValueError):
                        checkpoints(folder, 128, tokens, shard)

    @patch.dict("os.environ", KS_IMAGE_DIRECT="0", KS_IMAGE_CALIBRATE="0")
    def test_replay_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "image.png").write_bytes(png(128, 160))
            original = dict(fixture(), height=160, sigmas=schedule(128, 2, 160), vae_tiles=0,
                            step_seconds=[1, 1], seconds=dict(load=1, condition=1, denoise=2, vae=1, png=0),
                            metal_sampled_peak_bytes=50, process_footprint_peak_bytes=None,
                            process_resident_peak_bytes=None, denoise_metal_sampled_peak_bytes=50,
                            vae_metal_sampled_peak_bytes=20)
            def check(**changes):
                info = dict(original, seed=92)
                info.update(changes)
                (folder / "manifest.json").write_text(json.dumps(info))
                replay(original, folder, False)
            check()
            for flag in ("KS_IMAGE_CALIBRATE", "KS_IMAGE_DIRECT"):
                with patch.dict("os.environ", {flag: "1"}):
                    check(dit_replays=0)
                    with self.assertRaises(ValueError):
                        check()
            for change in (dict(seed=0), dict(noise="mt19937_64"), dict(sigmas=[1, .5, 0]),
                           dict(snapshot_id="b"*64), dict(condition_tokens=[11], prefix_tokens=[11]),
                           dict(step_seconds=[-1, 1]), dict(vae_tiles=True)):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    check(**change)

    def test_edit_and_cfg(self):
        refs = [[256, 320], [320, 256]]
        info = dict(fixture(), references=refs, condition_tokens=[170], prefix_tokens=[650], alpha="straight")
        manifest(info, q4=False, references=refs, rgba=True)
        for change in (dict(references=refs[::-1]), dict(prefix_tokens=[170]), dict(condition_tokens=[0])):
            with self.assertRaises(ValueError):
                manifest(dict(info, **change), q4=False, references=refs, rgba=True)
        with self.assertRaises(ValueError):
            manifest(dict(fixture(), guidance=2), q4=False, guidance=2)

    def test_benchmark_boundaries(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = SimpleNamespace(ks_baseline=root, executable=root, ks=root, bf16=root, mlx=root,
                                   output=root / "paired", steps=1, prompt="flower")

            def generate(cmd, **kwargs):
                dest = Path(cmd[-1])
                dest.mkdir()
                info = dict(fixture(), width=1024, height=1024, vae_tiles=4, seed=2026, dit_replays=0, noise="mt19937_64", sigmas=[1, 0],
                            snapshot_id=("b" if dest.name in ("after", "ks-q4") else "a") * 64,
                            seconds=dict(load=1, condition=1, denoise=2, vae=1, png=0), step_seconds=[2],
                            metal_sampled_peak_bytes=100, process_footprint_peak_bytes=None,
                            process_resident_peak_bytes=None)
                if dest.name != "bf16":
                    info.update(weight_format="mlx-affine", bits=4, group_size=64)
                (dest / "manifest.json").write_text(json.dumps(info))
                (dest / "image.png").write_bytes(png(1024, 1024))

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
