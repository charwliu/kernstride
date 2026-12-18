"""Offline Qwen4 comparison mutations. Requires NumPy, no model or device."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from compare_qwen4_oq4e import VOCABULARY, check_trace, read_logits
from compare_qwen4_prefix import REGRESSION, fixed_top1, read_json, summarize


class Qwen4Comparison(unittest.TestCase):
    def test_row_extent(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "logits.f32"
            size = VOCABULARY * 4
            path.write_bytes(bytes(size))
            self.assertEqual(read_logits(path).shape, (VOCABULARY,))
            for extra in (-4, -1, 1, 2, 3, 4):
                path.write_bytes(bytes(size + extra))
                with self.subTest(extra=extra), self.assertRaises(ValueError):
                    read_logits(path)

    def test_reference_top1(self):
        row = np.zeros(VOCABULARY, dtype=np.float32)
        row[5] = 1
        self.assertEqual(fixed_top1(np, row).item(), 5)
        for bad in (row[:-1], row[None, :]):
            with self.assertRaises(ValueError):
                fixed_top1(np, bad)
        for value in (np.nan, np.inf, -np.inf):
            row[-1] = value
            self.assertEqual(fixed_top1(np, row).item(), -1)

    def test_trace(self):
        trace = dict(profile="qwen4-safetensors-affine-metal-tensor-cpu-dispatch-v1", model="model",
                     input_mode="raw", formatted_prompt="Hello", kv_format="bf16", capacity=4096,
                     max_tokens=2, diagnostic_export=True, selected_count=2, consumed_count=2,
                     prompt_ids=[1], eog_ids=[9], selected_ids=[2, 3], emitted_ids=[2, 3], stop_reason="max_tokens")

        def check(**changes):
            check_trace({**trace, **changes}, Path("model"), "Hello", 4096, 2)

        check()
        check(selected_ids=[2, 9], emitted_ids=[2], stop_reason="eos")
        check(selected_ids=[9], emitted_ids=[], stop_reason="eos", selected_count=1, consumed_count=1)
        for key, value in dict(kv_format="int8", mtp={}, dflash2={}, capacity=2048, max_tokens=3,
                               formatted_prompt="other", input_mode="chat", model="other", diagnostic_export=1,
                               prompt_ids=[True], selected_ids=[9, 3], emitted_ids=[2], stop_reason="context_limit",
                               selected_count=1, consumed_count=1, eog_ids=[VOCABULARY]).items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                check(**{key: value})

    def test_prefix_results(self):
        case = read_json(REGRESSION)
        ids = case["continuation_ids"]
        case.update(omlx_fixed=ids, omlx_free=[1])
        results = dict(fixed=ids, fixed_mtp=ids, free=[1], free_mtp=[1], free_mtp_batches=[1])

        def check(limit=4, **changes):
            return summarize([case], {case["id"]: {**results, **changes}}, limit)["step69_regression"]

        self.assertTrue(check()["compatible_with_fixture"])
        # A serial/MTP match cannot excuse a new cross-engine divergence.
        known = ids.copy()
        known[case["first_difference"] - 1] = case["known_native_top1"]
        self.assertTrue(check(fixed=known, fixed_mtp=known)["compatible_with_fixture"])
        for position in (11, 62, 71, 74, 89, 92, 93, 126):
            changed = known.copy()
            changed[position - 1] += 1
            report = check(fixed=changed, fixed_mtp=changed)
            self.assertFalse(report["compatible_with_fixture"])
            self.assertIsNone(report["mtp_fixed_first_difference"])
        check(free=[], free_mtp=[], free_mtp_batches=[0])
        check(limit=1, free_mtp_batches=[0])
        for batches in ([], [-1], [1, 2], [0], [2], [True]):
            with self.subTest(batches=batches), self.assertRaises(ValueError):
                check(free_mtp_batches=batches)
        for key in ("fixed", "fixed_mtp", "free", "free_mtp"):
            for bad in (-1, VOCABULARY, True):
                with self.subTest(key=key, bad=bad), self.assertRaises(ValueError):
                    check(**{key: [bad, *results[key][1:]]})
            with self.assertRaises(ValueError):
                check(**{key: [1] * 5})


if __name__ == "__main__":
    unittest.main()
