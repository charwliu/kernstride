"""Run with the directory containing ks_compare. No model or GPU required."""
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

from compare_qwen4_oq4e import VOCABULARY

EXE = Path(sys.argv[1]).resolve() / "ks_compare" if __name__ == "__main__" else None


class Verification(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.doc = dict(schema="engine-comparison-fixture-v1", architecture="qwen4exp", execution_profile="test",
                        coverage="declared_checkpoints", input_mode="token_ids", input_ids=[7, 8], capacity=2,
                        reference=dict(kind="backend_consistency", implementation="test", numerics="synthetic",
                                       revision=dict(kind="git", value="0" * 40), execution="chunked_prefill"),
                        model_artifact=dict(files=[dict(filename="a.gguf", bytes=1, sha256="0" * 64)]),
                        chunk_ends=[2], required_checks=[], checkpoints=[])

    def add(self, name, kind, pos, shape, axes, metadata=None, peaks=(), layer=None):
        raw = bytearray(4 * math.prod(shape))
        for i, token in enumerate(peaks):
            struct.pack_into("<f", raw, 4 * (i * VOCABULARY + token), 1.0)
        (self.root / name).write_bytes(raw)
        self.doc["required_checks"].append(name)
        self.doc["checkpoints"].append(dict(
            id=name, kind=kind, position=pos, layer=layer, stage=None, dtype="F32LE", shape=shape, axes=axes,
            metadata=metadata, threshold=dict(mode="bitwise"), infinity="reject",
            source=dict(file=name, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())))

    def sample(self, child=8, last=3, layer=1):
        self.add("tree", "verification", 1, [3, VOCABULARY], ["candidate", "vocabulary"],
                 dict(anchor=7, tokens=[7, 9, 8], parents=[None, 0, 0], valid_rows=3, accepted=[0, 2]),
                 (child, 6, 3))
        self.add("end", "logits", 2, [VOCABULARY], ["vocabulary"], peaks=(last,))
        self.add("ring", "ple", 2, [9, 8192], ["ring_slot", "residual"],
                 dict(cursor=2, previous_ids=[7, 8]), layer=layer)

    def compare(self, expected, reference=None):
        ref, actual = self.root / "ref.json", self.root / "actual.json"
        ref.write_text(reference or json.dumps(self.doc))
        actual.write_text(json.dumps(self.doc))
        proc = subprocess.run([EXE, ref, actual], capture_output=True, text=True)
        self.assertEqual(proc.returncode, expected, proc.stderr or proc.stdout[:200])
        if expected == 1:
            report = json.loads(proc.stdout)
            if reference is not None:
                self.assertEqual(report["status"], "unverified")
                self.assertEqual(report["checks"][-1]["reason"], "missing_reference")
            else:
                self.assertNotEqual(report["status"], "passed")

    def test_parity_arguments(self):
        audit = EXE.with_name("ks_qwen4_prefix_audit")
        if not audit.exists():
            self.skipTest("ks_qwen4_prefix_audit not built")
        for args in [("--reference", "prompt", ""), ("--reference", "prompt", "ref", "3"),
                     ("--dflash-parity", "prompt", "08"), ("--dflash-parity", "prompt", "4", "extra")]:
            proc = subprocess.run([audit, self.root, *args], capture_output=True, text=True)
            self.assertNotEqual(proc.returncode, 0)
            self.assertRegex(proc.stderr, "Expected --reference|Invalid verification width")

    def test_stop_without_budget_metadata(self):
        # The next teacher-forced position is outside the verification call.
        self.add("tree", "verification", 1, [2, VOCABULARY], ["candidate", "vocabulary"],
                 dict(anchor=7, tokens=[7, 8], parents=[None, 0], valid_rows=2, accepted=[0]), (8, 6))
        self.add("end", "logits", 1, [VOCABULARY], ["vocabulary"], peaks=(8,))
        self.add("ring", "ple", 1, [9, 8192], ["ring_slot", "residual"],
                 dict(cursor=1, previous_ids=[7]), layer=1)
        self.add("tail", "logits", 2, [VOCABULARY], ["vocabulary"], peaks=(6,))
        self.add("final", "ple", 2, [9, 8192], ["ring_slot", "residual"],
                 dict(cursor=2, previous_ids=[7, 8]), layer=1)
        self.compare(0)

    def test_duplicate_sibling(self):
        self.sample()
        self.doc["checkpoints"][0]["metadata"]["tokens"][1] = 8
        self.compare(2)

    def test_masks(self):
        self.add("end", "logits", 2, [VOCABULARY], ["vocabulary"], peaks=(3,))
        point = self.doc["checkpoints"][0]
        for mask, expected in [(-math.inf, 0), (math.inf, 1)]:
            raw = bytearray((self.root / "end").read_bytes())
            struct.pack_into("<f", raw, 0, mask)
            (self.root / "end").write_bytes(raw)
            point["source"]["sha256"] = hashlib.sha256(raw).hexdigest()
            point["infinity"] = "reject"
            self.compare(1)
            point["infinity"] = "matching_masks"
            self.compare(expected)
        raw = struct.pack("<f", -math.inf) * VOCABULARY
        (self.root / "end").write_bytes(raw)
        point["source"]["sha256"] = hashlib.sha256(raw).hexdigest()
        self.compare(1)

    def test_second_sibling(self):
        self.sample()
        self.compare(0)

    def test_unselected_child(self):
        self.sample(child=9)
        self.compare(2)

    def test_wrong_commit(self):
        self.sample(last=4)
        self.compare(2)

    def test_ple_layer(self):
        self.sample(layer=39)
        self.compare(2)

    def test_overlap(self):
        self.sample()
        self.add("second", "verification", 2, [1, VOCABULARY], ["candidate", "vocabulary"],
                 dict(anchor=8, tokens=[8], parents=[None], valid_rows=1, accepted=[0]), (3,))
        self.compare(2)

    def test_extra_required(self):
        self.sample()
        ref = json.dumps(self.doc)
        self.add("extra", "ple", 1, [9, 8192], ["ring_slot", "residual"],
                 dict(cursor=1, previous_ids=[7]), layer=1)
        self.compare(1, ref)
        (self.root / "extra").unlink()
        self.compare(1, ref)


if __name__ == "__main__":
    unittest.main(argv=sys.argv[:1])
