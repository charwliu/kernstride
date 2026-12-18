"""Small negative tests using the same Python environment as the CPU reference."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from image21_checks import read_raw
from image21_reference import metrics


class ReferenceChecks(unittest.TestCase):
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
