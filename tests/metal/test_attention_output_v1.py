#!/usr/bin/env python3
"""对实际GPU完整输出作正负检查；在临时副本中变异，不改变原采集。"""
import argparse
from pathlib import Path
import struct
import tempfile
import unittest

from verify_attention_output_v1 import audit

ROOT = FIXTURE = None


class OutputTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='metal-attention-audit-')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for path in ROOT.iterdir():
            (self.root / path.name).symlink_to(path)
        self.first = min(int(p.name.split('-')[1]) for p in ROOT.glob('case-*-scores.f32'))

    def path(self, kind):
        return self.root / f'case-{self.first}-{kind}.f32'

    def change(self, kind, data):
        path = self.path(kind)
        path.unlink()
        path.write_bytes(data)

    def rejected(self):
        with self.assertRaises((ValueError, FileNotFoundError)):
            audit(self.root, FIXTURE)

    def test_actual(self):
        self.assertEqual(audit(self.root, FIXTURE)['cases'], 105)

    def test_qk_bit(self):
        data = bytearray(self.path('scores').read_bytes()); data[0] ^= 1
        self.change('scores', data); self.rejected()

    def test_probability_nan(self):
        data = self.path('probabilities').read_bytes()
        self.change('probabilities', struct.pack('<I', 0x7fc00000) + data[4:]); self.rejected()

    def test_probability_incomplete_mass(self):
        data = self.path('probabilities').read_bytes()
        self.change('probabilities', bytes(4) + data[4:]); self.rejected()

    def test_pv_finite_corruption(self):
        data = self.path('values').read_bytes()
        self.change('values', struct.pack('<I', 0x7f7fffff) + data[4:]); self.rejected()

    def test_truncated(self):
        self.change('values', self.path('values').read_bytes()[:-1]); self.rejected()

    def test_appended(self):
        self.change('values', self.path('values').read_bytes() + b'\0'); self.rejected()

    def test_missing(self):
        self.path('values').unlink(); self.rejected()

    def test_extra(self):
        (self.root / 'unexpected.f32').write_bytes(b'')
        self.rejected()

    def test_original_identity(self):
        path = self.root / 'wrong-reference.bin'; path.write_bytes(b'ATTF3201')
        with self.assertRaisesRegex(ValueError, 'fixture SHA differs'):
            audit(self.root, path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('fixture', type=Path)
    args = parser.parse_args()
    ROOT, FIXTURE = args.root.resolve(), args.fixture.resolve()
    unittest.main(argv=['test_attention_output_v1'], verbosity=2)
