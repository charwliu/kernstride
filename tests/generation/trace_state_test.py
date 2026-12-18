"""Offline checks for committed state, worker log binding and selection history."""
import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

from audit_logits import check_rows
from trace_state import CAPACITY, LIMIT, PROMPT, VOCABULARY, layout, read_state, validate, valid_values


class TraceTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.raw = bytes(VOCABULARY * 4)
        self.path = self.root / "logits.f32"
        self.path.write_bytes(self.raw)

    def test_state(self):
        blocks = []
        offset = 0
        for label, (dtype, size) in layout(8, False).items():
            blocks.append(dict(name=label, dtype=dtype, offset=offset, bytes=size))
            offset += size
        with (self.root / "state.bin").open("wb") as f:
            f.truncate(offset)

        def read(arrays, token=0):
            (self.root / "state.json").write_text(json.dumps(dict(position=8, arrays=arrays)))
            return read_state(self.root, 8, False, token)

        self.assertEqual(len(read(blocks)), 82)
        with self.assertRaises(ValueError):
            read(blocks, 1)
        for field, value in dict(dtype="u8", offset=False, name="blk.99.GDN recurrent state", bytes=4).items():
            with self.subTest(field=field), self.assertRaises(ValueError):
                read([{**blocks[0], field: value}, *blocks[1:]])
        with self.assertRaises(ValueError):
            read([b for b in blocks if not b["name"].endswith("QSA value cache")])
        with self.assertRaises(ValueError):
            read([*blocks, dict(blocks[0], name="extra", offset=offset)])
        with (self.root / "state.bin").open("r+b") as f:
            f.write(struct.pack("<f", float("nan")))
        with self.assertRaises(ValueError):
            read(blocks)

    def test_types(self):
        for raw, dtype in [(b"\x80\x7f", "bf16"), (b"\xc0\xff", "bf16"),
                           (struct.pack("<I", 2), "u32"), (struct.pack("<f", float("inf")), "f32")]:
            self.assertFalse(valid_values(raw, dtype))
        for mtp, n in [(False, 82), (True, 114)]:
            blocks = layout(8, mtp)
            self.assertEqual(len(blocks), n)
            self.assertEqual(blocks["blk.1.PLE ring"], ("f32", 294912))
            self.assertEqual(blocks["blk.39.QSA value cache"], ("bf16", 8192))
            self.assertEqual("blk.40.QSA key cache" in blocks, mtp)

    def test_history(self):
        manifest = dict(model="model", profile="qwen4-safetensors-affine-metal-tensor-cpu-dispatch-v1",
                        input_mode="raw", formatted_prompt=PROMPT, kv_format="bf16", capacity=CAPACITY,
                        max_tokens=LIMIT, selected_count=LIMIT, consumed_count=LIMIT, prompt_ids=[1],
                        selected_ids=[2]*LIMIT, emitted_ids=[2]*LIMIT, eog_ids=[9], stop_reason="max_tokens",
                        math_profile="qwen4-affine-bf16-v1", gdn_state_dtype="f32", diagnostic_export=True)
        for i in range(LIMIT):
            (self.root / f"step-{i}").mkdir()

        def run(**changes):
            (self.root / "manifest.json").write_text(json.dumps({**manifest, **changes}))
            with patch("trace_state.read_state", return_value={}):
                return validate(self.root, "model")

        self.assertNotEqual(run(), run(prompt_ids=[3]))
        for field, value in dict(selected_count=0, stop_reason="eos", kv_format="int8", consumed_count=0).items():
            with self.subTest(field=field), self.assertRaises(ValueError):
                run(**{field: value})
        (self.root / "step-6").mkdir()
        with self.assertRaises(ValueError):
            run()

    def test_worker(self):
        log = f"fp32 {hashlib.sha256(self.raw).hexdigest()} top1=0\naudit token=0 cursor=1 rope=1\n"
        check_rows(log, [self.path], 1)
        check_rows(log * 2, [self.path, self.path], 1)
        check_rows(log.replace("token=0", "token=1"), [self.path], 1, sampled=True)
        for bad in (log.replace("top1=0", "top1=1"), log.replace("token=0", "token=1"), "", log * 2):
            with self.assertRaises(ValueError):
                check_rows(bad, [self.path], 1)
        for bad in (self.raw + b"x", self.raw[:-1], struct.pack("<f", -1) + self.raw[4:],
                    self.raw[:-4] + struct.pack("<f", float("nan"))):
            self.path.write_bytes(bad)
            with self.assertRaises(ValueError):
                check_rows(log, [self.path], 1)


if __name__ == "__main__":
    unittest.main()
