"""Small negative tests using the same Python environment as the CPU reference."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from safetensors.torch import save_file
import torch

from image21_checks import read_raw, reference_keys
from image21_q4_reference import decode, indexed_tensors, restore_unquantized
from image21_reference import check_bf16_dispatch, comparison_order, metrics, read_prefix_phase, reference_options


class ReferenceChecks(unittest.TestCase):
    def test_dispatch_matches_requested_mode(self):
        for mode in ("off", "all", "dit", "dit_input", "dit_proj", "dit_mlp", "dit_reduce"):
            ordered = mode == "dit_reduce"
            info = dict(dit_ordered=ordered, dit_ordered_mma=False)
            check_bf16_dispatch(info, mode, None, None)
            for change in (dict(dit_ordered=not ordered), dict(mlp_layout="panel32-v1"),
                           dict(dit_layout="dot32-mma-v1")):
                with self.assertRaises(ValueError):
                    check_bf16_dispatch(dict(info, **change), mode, None, None)
        with self.assertRaises(ValueError):
            check_bf16_dispatch(info, "dit_reduce", True, None)
        with self.assertRaises(ValueError):
            check_bf16_dispatch(info, "dit_reduce", False, Path("packed"))

    def test_ordered_phase(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = folder / "prefix.phase.raw"
            self.assertIsNone(read_prefix_phase(folder, 2, False))
            with self.assertRaises(FileNotFoundError):
                read_prefix_phase(folder, 2, True)
            data = np.zeros((2, 64, 2), dtype="<f4")
            data.tofile(path)
            np.testing.assert_array_equal(read_prefix_phase(folder, 2, True), data)
            data[0, 0, 0] = np.nan
            for invalid in (data, data[1:]):
                invalid.tofile(path)
                with self.assertRaises(ValueError):
                    read_prefix_phase(folder, 2, True)

    def test_nonfinite_metrics(self):
        for value in (np.nan, np.inf, -np.inf):
            bad = np.array([value])
            good = np.zeros(1)
            for args in ((bad, good), (good, bad)):
                with self.assertRaises(ValueError):
                    metrics(*args)

    def test_comparison_order(self):
        records = list(reference_keys(q4=False, dot32="dit_reduce"))
        order = comparison_order(records, 36, 36, range(1, 36))
        self.assertEqual(len(order), 693)
        selected = set(order)
        self.assertEqual(order, [key for key in records if key in selected])
        for a, b in (("time", "input"), ("k_proj", "q_proj"), ("k_rope", "v_proj")):
            self.assertLess(order.index("prefix." + a), order.index("prefix." + b))
        records.remove("prefix.time")
        with self.assertRaises(ValueError):
            comparison_order(records, 36, 36, range(1, 36))

    def test_packed_options(self):
        self.assertEqual(reference_options(True, None, False, None), ("dit_reduce", True, True))
        self.assertEqual(reference_options(False, None, False, None), ("off", False, None))
        for mode, mma in (("off", None), ("dit", True), ("dit_reduce", False)):
            with self.assertRaises(ValueError):
                reference_options(True, mode, True, mma)

    def test_indexed_coefficients(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            tensors = {"x.weight": torch.zeros(1, 8, dtype=torch.uint32),
                       "x.scales": torch.ones(1, 1, dtype=torch.bfloat16),
                       "x.biases": torch.ones(1, 1, dtype=torch.bfloat16)}
            index = folder / "model.safetensors.index.json"
            files = {}
            for key, tensor in tensors.items():
                files[key] = key + ".safetensors"
                save_file({key: tensor}, folder / files[key])
            index.write_text(json.dumps(dict(weight_map=files)))
            with indexed_tensors(folder) as shards:
                actual = decode(*(shards[key].get_tensor(key) for key in tensors))
                self.assertTrue(torch.equal(actual, torch.ones(1, 64, dtype=torch.bfloat16)))
            files["x.scales"] = files["x.biases"]
            index.write_text(json.dumps(dict(weight_map=files)))
            with self.assertRaises(ValueError), indexed_tensors(folder):
                pass

    def test_unquantized_bits_and_layout(self):
        for dtype in (torch.bfloat16, torch.float32):
            zeros = torch.zeros(2, dtype=dtype)
            with self.assertRaises(ValueError):
                restore_unquantized("transformer", "gain", -zeros, zeros)
        source = torch.arange(12.).reshape(3, 4, 1, 1)
        ohwi = source.permute(0, 2, 3, 1).clone()
        restored = restore_unquantized("vae", "conv.weight", ohwi, source)
        self.assertEqual(restored.stride(), source.stride())
        self.assertTrue(torch.equal(source, restored))
        for bad in (ohwi.bfloat16(), ohwi[:1], ohwi.neg()):
            with self.assertRaises(ValueError):
                restore_unquantized("vae", "conv.weight", bad, source)
        gain = torch.ones(3, 1, 1, 1)
        restore_unquantized("vae", "norm.gamma", gain.flatten(), gain)
        with self.assertRaises(ValueError):
            restore_unquantized("vae", "norm.gamma", gain, gain)

    def test_no_partial_elements(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "operand.raw"
            for dtype in ("<u2", "<u4", "<f4"):
                values = np.arange(4, dtype=dtype)
                path.write_bytes(values.tobytes())
                actual = read_raw(path, dtype)
                np.testing.assert_array_equal(actual, values)
                self.assertTrue(actual.flags.writeable)
                for tail in range(1, values.itemsize):
                    path.write_bytes(values.tobytes() + bytes(tail))
                    with self.subTest(dtype=dtype, tail=tail), self.assertRaises(ValueError):
                        read_raw(path, dtype)

    def test_no_broadcast(self):
        image = np.zeros((128, 128, 3), dtype=np.uint8)
        self.assertEqual(metrics(image, image)["different"], 0)
        for operand in (image[:1], image[0], image[:, :, :1]):
            with self.subTest(shape=operand.shape), self.assertRaises(ValueError):
                metrics(operand, image)


if __name__ == "__main__":
    unittest.main()
