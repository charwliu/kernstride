"""Offline mutations. Pass the directory containing ks_tts_audit."""
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

from recovery_events import check_stream
from tts_instrument import instrument


class AuditChecks(unittest.TestCase):
    def test_baselines_and_operands(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save = root / "save"
            save.mkdir()
            (root / "alias").symlink_to(save)
            env = {k: v for k, v in os.environ.items() if not k.startswith("KS_TTS_")}

            def run(ok, **flags):
                result = subprocess.run([audit, "--check-fixture"], cwd=root, env=env | flags, capture_output=True)
                self.assertEqual(result.returncode, 0 if ok else 2, result.stderr)

            code = struct.pack("<f", 1)
            valid = dict(window=code*384, encode=code*400, input=code*20480, cp=code*4096)
            for key, value in valid.items():
                (root / key).write_bytes(value)
            run(True, KS_TTS_SAVE=save)
            run(False, KS_TTS_SAVE=root)
            run(False, KS_TTS_SAVE=save, KS_TTS_COMPARE=root / "alias")
            for key, data in (("window", code*368), ("window", bytes(384*4)), ("input", code*18432),
                              ("cp", code*6144), ("cp", bytes(4096*4)), ("encode", code*399),
                              ("encode", code*384 + struct.pack("<f", float("nan"))*16)):
                (root / key).write_bytes(data)
                with self.subTest(key=key):
                    run(False)
                (root / key).write_bytes(valid[key])
            for value in (1.5, -1, 2048):
                for key in ("window", "encode"):
                    (root / key).write_bytes(struct.pack("<f", value) * 384)
                run(False)

    def test_instrumentation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            talker = root / "Talker.swift"
            for count in (0, 2):
                talker.write_text("hiddenStates = output\n" * count)
                with self.assertRaises(ValueError):
                    instrument(root, True)
            talker.write_text("hiddenStates = output\n")
            (root / "CodePredictor.swift").write_text("// missing capture site\n")
            with self.assertRaisesRegex(ValueError, "CodePredictor"):
                instrument(root, True)
            self.assertEqual(talker.read_text(), "hiddenStates = output\n")

    def test_interrupted_sse(self):
        common = dict(id="r", model="m", created_at=1)
        start = dict(common, status="in_progress", output=[])
        item = dict(id="i", status="incomplete", content=[dict(text="a")])
        end = dict(common, status="failed", output=[item],
                   error=dict(code="worker_exit", type="server_error", message="exit"))
        events = [("created", dict(response=start)), ("in_progress", dict(response=start)),
                  ("output_item.added", dict(item=dict(id="i"))), ("content_part.added", dict(item_id="i")),
                  ("output_text.delta", dict(item_id="i", delta="a")), ("failed", dict(response=end))]

        def encode(rows):
            return "".join(f"event: response.{name}\ndata: " + json.dumps(
                dict(data, type="response."+name, sequence_number=i)) + "\n\n" for i, (name, data) in enumerate(rows))

        good = encode(events)
        check_stream(good)
        for bad in (good[:-1], encode(events[:1] + events[2:]), encode(events + events[-1:]),
                    good.replace("event: response.failed", "event: response.completed"),
                    good.replace('"sequence_number": 0', '"sequence_number": false'),
                    good.replace('"delta": "a"', '"delta": "b"')):
            with self.assertRaises(ValueError):
                check_stream(bad)


if __name__ == "__main__":
    audit = Path(sys.argv.pop(1)).resolve() / "ks_tts_audit"
    unittest.main()
