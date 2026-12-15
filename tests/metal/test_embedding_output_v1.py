#!/usr/bin/env python3
"""用实际GPU导出验证独立审计器拒绝零符号、次正规数、截断及行重排。"""
import argparse
from pathlib import Path
import shutil
import tempfile
import unittest

from verify_embedding_output_v1 import audit_output

ROOT = None


class OutputTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='embedding-output-audit-')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for source in ROOT.iterdir(): shutil.copyfile(source, self.root / source.name)

    def reject(self):
        with self.assertRaises(ValueError): audit_output(self.root)

    def flip(self, name, index, mask):
        path = self.root / name
        data = bytearray(path.read_bytes())
        data[index] ^= mask
        path.write_bytes(data)
        self.reject()

    def test_positive(self):
        self.assertEqual(audit_output(self.root), {'finite_bf16_values': 65280,
            'f32_edge_values': 28048, 'all_output_bits_equal': True})

    def test_bf16_signed_zero(self):
        offset = (21760 + 32640) * 4
        self.assertEqual((self.root / 'bf16.f32').read_bytes()[offset:offset+4], b'\0\0\0\x80')
        self.flip('bf16.f32', offset + 3, 128)
    def test_bf16_subnormal(self): self.flip('bf16.f32', 21760 * 4 + 6, 1)
    def test_f32_subnormal(self):
        self.assertEqual((self.root / 'f32.f32').read_bytes()[48:52], b'\x01\0\0\0')
        self.flip('f32.f32', 48, 1)
    def test_f32_tail(self): self.flip('f32.f32', -1, 1)

    def test_missing(self):
        (self.root / 'bf16.f32').unlink()
        self.reject()

    def test_extra(self):
        (self.root / 'extra.f32').write_bytes(b'')
        self.reject()

    def test_truncated(self):
        path = self.root / 'f32.f32'
        path.write_bytes(path.read_bytes()[:-1])
        self.reject()

    def test_appended(self):
        path = self.root / 'f32.f32'
        path.write_bytes(path.read_bytes() + b'\0\0\0\0')
        self.reject()

    def test_reordered_bf16_rows(self):
        path = self.root / 'bf16.f32'
        a = path.read_bytes()
        n = 21760 * 4
        path.write_bytes(a[n:2*n] + a[:n] + a[2*n:])
        self.reject()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('capture', type=Path)
    ROOT = p.parse_args().capture.resolve()
    unittest.main(argv=['test_embedding_output_v1'], verbosity=2)
