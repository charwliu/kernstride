"""Offline mutation tests for the Qwen4 video and reference contracts."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import visual_reference as audit


class VisualReferenceTests(unittest.TestCase):
    def setUp(self):
        self.base = {key: np.array([1]) for key in audit.DISCRETE}
        self.base.update({key: np.array([1., 2.]) for key in audit.STAGES})
        self.limits = {key: dict(max_abs=0., rmse=0.) for key in audit.STAGES}

    def test_compound_order_errors(self):
        for answer, reversed_order in (("KS2 KS1", True), ("KS2 KS1 KS3 KS3", True),
                                       ("KS1 KS2 KS1 KS3", False), ("KS1 KS3", False)):
            result = audit.score(answer, ["KS1", "KS2", "KS3"])
            self.assertFalse(result["passed"])
            self.assertEqual(result["reordered"], reversed_order)
        self.assertTrue(audit.score("KS1 KS2 KS1", ["KS1", "KS1", "KS2"])["reordered"])

    def test_presentation_sampling(self):
        from visual_sampling import sample
        self.assertEqual(sample([0, 600000, 1500000], 2000000, False),
                         ([0, 1, 1, 2, 2], [0, 600000, 600000, 1500000, 1500000]))
        self.assertEqual(sample([0, 500000, 1500000], 2000000, False)[0], [0, 1, 2])
        self.assertEqual(sample(list(range(8)), 2500000, True)[0], [0, 2, 4, 5, 7])
        with self.assertRaises(ValueError):
            sample([0, 0, 10], 100, True)

    def test_interval_clock(self):
        from visual_sampling import interval
        pts = [100000, 800000, 1700000, 3000000]
        self.assertEqual(interval(pts, 4000000, False, 800000, 3000000),
                         ([1, 2, 2], [800000, 1700000, 1700000]))
        for start, end in ((0, 100000), (5, 5), (0, 5000000)):
            with self.assertRaises(ValueError):
                interval(pts, 4000000, True, start, end)

    def test_discrete(self):
        audit.compare(self.base, self.base, self.limits)
        for key in audit.DISCRETE:
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit.compare(self.base, self.base | {key: np.array([0])}, self.limits)

    def test_discrete_types(self):
        for key in set(audit.DISCRETE) - {"stop"}:
            for wrong in (True, 1.0):
                with self.subTest(key=key), self.assertRaises(ValueError):
                    audit.compare(self.base, self.base | {key: np.array([wrong])}, self.limits)

    def test_stage_contract(self):
        for stage in audit.STAGES:
            for field in ("max_abs", "rmse"):
                for bad in (-1., True, float("nan"), float("inf"), "1", None):
                    limits = self.limits[stage].copy()
                    if bad is None:
                        del limits[field]
                    else:
                        limits[field] = bad
                    with self.subTest(stage=stage, field=field, bad=bad), self.assertRaises((ValueError, KeyError)):
                        audit.compare(self.base, self.base, self.limits | {stage: limits})
                limits = dict(max_abs=10., rmse=10.)
                limits[field] = .1
                with self.assertRaises(ValueError):
                    audit.compare(self.base, self.base | {stage: self.base[stage]+1}, self.limits | {stage: limits})
            for data in (np.ones((2, 1)), np.array([1., np.nan]), np.array([1., np.inf])):
                with self.assertRaises(ValueError):
                    audit.compare(self.base | {stage: data}, self.base, self.limits)

    def test_teacher_history(self):
        self.assertEqual(audit.teacher_tokens({"tokens": [0, 248319]}), [0, 248319])
        for tokens in ([], [1]*33, [True], [-1], [1.0], [248320], "1", None):
            with self.subTest(tokens=tokens), self.assertRaises(ValueError):
                audit.teacher_tokens({"tokens": tokens})

    def test_ocr_targets(self):
        from unittest.mock import Mock
        fixture = Mock()
        fixture.read_text.return_value = '["KS1", "KS1", "KS2", "KS2", "KS3", "KS3"]'
        self.assertEqual(audit.expected_codes(fixture, "image"), ["KS1"])
        self.assertEqual(audit.expected_codes(fixture, "frames"), ["KS1", "KS2", "KS3"])
        for case in ("video", "paired"):
            self.assertEqual(audit.expected_codes(fixture, case), ["KS1", "KS1", "KS2", "KS2", "KS3", "KS3"])

    def test_presentation_duration(self):
        from visual_sampling import probe
        import json
        frames = [dict(pts_time=str(t), duration_time="0.1") for t in (0, 0.1, 0.2, 0.5)]
        data = dict(frames=frames, streams=[dict(duration="0.4")])
        with patch("subprocess.check_output", return_value=json.dumps(data)):
            self.assertEqual(probe("test", True, 100000), ([1, 2, 3], [100000, 200000, 500000]))
            self.assertEqual(probe("test", True, 100000, 500000), ([1, 2], [100000, 200000]))

    def test_checkpoint(self):
        rows = [["base.safetensors", 123, "a"*64], ["dflash2/draft.safetensors", 10, "b"*64]]
        audit.check_weights(rows, {"base.safetensors": "a"*64})
        for wrong in ({}, {"base.safetensors": "b"*64}, {"draft.safetensors": "a"*64}):
            with self.assertRaises(ValueError):
                audit.check_weights(rows, wrong)

    def test_duplicate_manifest(self):
        with self.assertRaises(ValueError):
            json.loads('{"weights":{"x":1,"x":2}}', object_pairs_hook=audit.unique_fields)
        valid = ["m.safetensors", 100, "a"*64]
        ref = {valid[0]: valid[2]}
        for bad in (valid, [valid[0], 99, "b"*64], ["./m.safetensors", 100, valid[2]],
                    ["other.safetensors", True, valid[2]]):
            with self.assertRaises(ValueError):
                audit.check_weights([bad, valid], ref)

    def test_codes_only(self):
        for answer in ("KS1, KS2", "KS1\nKS2", "KS1、KS2"):
            self.assertTrue(audit.score(answer, ["KS1", "KS2"])["codes_only"])
        for answer in ("KS1 KS2 plus text", "KS1 KS2 12", "答案 KS1 KS2"):
            result = audit.score(answer, ["KS1", "KS2"])
            self.assertTrue(result["passed"])
            self.assertFalse(result["codes_only"])

    def test_output_and_chat_stop(self):
        pieces = {1: b"KS", 2: b"1", 3: b"\xe3", 4: b"\x80\x81"}
        for eos in (248044, 248046):
            info = dict(tokens=[1, 2, 3, 4, eos], output="KS1、", stop="stop")
            self.assertEqual(audit.answer(info, pieces), "KS1、")
            for change in (dict(output="KS1"), dict(stop="length"), dict(tokens=[1, eos, 2, eos]),
                           dict(tokens=[1, 2, 3, 4], stop="length"), dict(tokens=[248056, eos])):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    audit.answer(info | change, pieces)
        full = dict(tokens=[2]*32, output="1"*32, stop="length")
        self.assertEqual(audit.answer(full, pieces), full["output"])
        at_limit = dict(tokens=[2]*31+[248046], output="1"*31, stop="stop")
        self.assertEqual(audit.answer(at_limit, pieces), at_limit["output"])
        with self.assertRaises(ValueError):
            audit.answer(full | {"stop": "stop"}, pieces)

    def image_export(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name) / "image"
        root.mkdir()
        info = dict(case="image", input=4, tokens=[42, 248046], stop="stop", output="KS1",
                    frames=0, videos=[], grid=[[1, 1, 1]], delta=0, visual_tokens=1, prefill_ends=[2, 3])
        np.array([1, 248056, 248068, 248069], "<u4").tofile(root / "prompt.u32")
        rows = np.zeros((2, 248320), "<f4")
        rows[[0, 1], info["tokens"]] = 1
        rows.tofile(root / "output.f32")
        np.zeros(4*2*16*16*3, "<u2").tofile(root / "0.bf16")
        np.zeros(2048, "<f4").tofile(root / "0.f32")
        return root, info

    def test_ocr_audit_binds_answer_to_logits(self):
        root, info = self.image_export()
        expected = root.parent / "expected.json"
        expected.write_text(json.dumps(["KS1", "KS2", "KS3"]))
        (root / "manifest.json").write_text(json.dumps(info))
        with patch.object(audit, "vocabulary", return_value={42: b"KS2"}):
            with self.assertRaisesRegex(ValueError, "answer differs"):
                audit.audit(root.parent, expected)

    def test_pinned_vocabulary(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tiktoken.model"
            path.write_bytes(b"S1M= 39111\nMQ== 16\n")
            with patch.object(audit, "VOCAB_SHA256", hashlib.sha256(path.read_bytes()).hexdigest()):
                self.assertEqual(audit.vocabulary(path), {39111: b"KS", 16: b"1"})
                path.write_bytes(b"S1M= 39112\nMQ== 16\n")
                with self.assertRaises(ValueError):
                    audit.vocabulary(path)

    def test_export_file_extents(self):
        root, info = self.image_export()
        audit.arrays(root, info)
        for path in root.iterdir():
            original = path.read_bytes()
            for length in (-1, 1, 2, 3, 4):
                with self.subTest(file=path.name, length=length), self.assertRaises(ValueError):
                    path.write_bytes(original[:-1] if length < 0 else original+bytes(length))
                    audit.arrays(root, info)
            path.write_bytes(original)

    def test_export_integer_types_and_partition(self):
        info = dict(case="video", input=20, frames=1, visual_tokens=1, delta=0,
                    grid=[[1, 1, 1]], videos=[dict(slots=[0], times_us=[0])])
        audit.check_metadata(info)  # legacy contiguous P-1
        audit.check_metadata(info | dict(prefill_ends=[18, 19]))
        for ends in ([], None, "19", [0, 19], [19, 19], [18, 17, 19], [20], [18], [True, 19], [19.0]):
            with self.subTest(ends=ends), self.assertRaises(ValueError):
                audit.check_metadata(info | dict(prefill_ends=ends))
        for value in (True, 1.0):
            for key in ("input", "frames", "visual_tokens", "delta"):
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    audit.check_metadata(info | {key: value})
            for index in range(3):
                grid = [1, 1, 1]
                grid[index] = value
                with self.assertRaises(ValueError):
                    audit.check_metadata(info | {"grid": [grid]})
            for key in ("slots", "times_us"):
                with self.assertRaises(ValueError):
                    audit.check_metadata(info | {"videos": [info["videos"][0] | {key: [value]}]})

    def test_duplicate_archive_members(self):
        import io
        import warnings
        import zipfile
        for key in audit.DISCRETE + audit.STAGES:
            data = io.BytesIO()
            np.savez(data, **{key: np.array([1])})
            data.seek(0)
            with np.load(data, allow_pickle=False) as ref:
                audit.check_archive(ref)
            with zipfile.ZipFile(data, "a") as archive, warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                archive.writestr(key+".npy", archive.read(key+".npy"))
            data.seek(0)
            with self.subTest(key=key), np.load(data, allow_pickle=False) as ref, self.assertRaises(ValueError):
                audit.check_archive(ref)

    def test_ocr(self):
        target = ["KS1", "KS1", "KS2", "KS2", "KS3", "KS3"]
        self.assertTrue(audit.score(" ".join(target), target)["passed"])
        self.assertTrue(audit.score(" ".join(target[::-1]), target)["reordered"])
        self.assertEqual(audit.score("KS1 KS2 KS3", target)["missing"], target[::2])
        self.assertEqual(audit.score(" ".join(target)+" KS2", target)["extra"], ["KS2"])

    def test_slot_and_tail(self):
        from PIL import Image
        a = dict(grid=[[0, 1, 1]], patches=np.zeros((4, 2, 16, 16, 3)))
        a["patches"][:, 0] = -1
        a["patches"][:, 1] = 1
        def source(path):
            return Image.new("RGB", (32, 32), "black" if path.stem == "1" else "white")
        with patch("PIL.Image.open", source):
            audit.verify_pixels(a, audit.Path("."), iter([0, 1]))
            for mutation in ([1, 0], [0, 0], [1, 1]):
                with self.assertRaises(ValueError):
                    audit.verify_pixels(a, audit.Path("."), iter(mutation))

    def test_down_projection_rounding(self):
        # (step, output channel, affine dot, decoded-half dot, MLX and native low)
        cases = [
            (62, 7, -6.79854288, -6.79641880, -.26171875, -.263671875),
            (62, 55, -19.81125369, -19.81313502, -.03515625, -.034423828125),
            (92, 163, -10.21902430, -10.21817330, -.18359375, -.1845703125),
            (92, 186, -17.56223798, -17.56373945, -.054443359375, -.05322265625),
            (93, 12, -26.06394795, -26.06164829, -.009521484375, -.009765625),
            (93, 135, -17.56187670, -17.56318796, -.054443359375, -.05322265625),
        ]
        def bf16(x):
            u = int(np.float32(x).view(np.uint32))
            return np.uint32((u + 32767 + ((u >> 16) & 1)) & 0xffff0000).view(np.float32)
        def low(x):
            z = bf16(x) / 4
            return bf16(z / (1 + np.exp(-z)))
        for step, channel, affine, half, mlx, native in cases:
            with self.subTest(step=step, channel=channel):
                self.assertEqual(low(affine), mlx)
                self.assertEqual(low(half), native)


if __name__ == "__main__":
    unittest.main()
