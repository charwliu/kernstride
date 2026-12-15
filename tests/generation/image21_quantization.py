"""CPU regression for the offline Qwen-Image-2.1 quantizer."""
from pathlib import Path
import sys
import tempfile
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from quantize_image21 import fit, statistics


class ImageQuantization(unittest.TestCase):
    def test_packing_and_constant_groups(self):
        x = torch.arange(16).repeat(4).reshape(1, 64)
        x = torch.cat((x, torch.full_like(x, -3)), dim=1).bfloat16()
        codes, scales, biases, _, error = fit(x, torch.ones(128))
        self.assertEqual(codes.dtype, torch.uint32)
        self.assertEqual(codes.tolist(), [[0x76543210, 0xFEDCBA98] * 4 + [0] * 8])
        self.assertEqual(scales[0, 0].item(), 1)
        self.assertEqual(biases.tolist(), [[0., -3.]])
        self.assertEqual(error, 0)

    def test_weighted_error(self):
        rng = torch.Generator().manual_seed(19)
        x = torch.randn(16, 128, generator=rng).bfloat16()
        importance = torch.rand(128, generator=rng)
        codes, scales, biases, initial, refined = fit(x, importance)
        self.assertLess(refined, initial)
        shifts = torch.arange(8) * 4
        values = ((codes.long().unsqueeze(-1) >> shifts) & 15).reshape(16, 2, 64)
        decoded = values * scales.float().unsqueeze(-1) + biases.float().unsqueeze(-1)
        weights = importance.reshape(2, 64)
        weights /= weights.sum(1, keepdim=True)
        error = ((decoded - x.float().reshape_as(decoded)).square() * weights).sum()
        self.assertAlmostEqual(error.item(), refined, places=5)

    def test_moments(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "moments.tsv"
            path.write_text("proj 1 1 4\nproj 3 15 32\n")
            self.assertEqual(statistics([path])["proj"].tolist(), [2., 3.])
            path.write_text("proj 3 nan 0\n")
            with self.assertRaises(ValueError):
                statistics([path])


if __name__ == "__main__":
    unittest.main()
