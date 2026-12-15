#!/usr/bin/env python3
"""用实际GPU采集验证任意精度FMA审计器的融合、零符号、次正规数和完整文件拒绝。"""
import argparse
from pathlib import Path
import shutil
import struct
import tempfile
import unittest

from verify_fma_output_v1 import audit, reference

ROOT = None


class OutputTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='fma-output-audit-')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        for p in ROOT.iterdir(): shutil.copyfile(p, self.root / p.name)

    def replace(self, name, index, bits):
        path = self.root / name
        data = bytearray(path.read_bytes())
        data[index*4:index*4+4] = struct.pack('<I', bits)
        path.write_bytes(data)
        with self.assertRaises(ValueError): audit(self.root)

    def test_actual_positive(self): self.assertTrue(audit(self.root)['all_output_bits_equal'])
    def test_known_exact_rounding(self):
        for a,b,c,result in [(0x7f7fffff,0x40000000,0xff7fffff,0x7f7fffff),
                             (0x3f800001,0x3f7ffffe,0xbf800000,0xa8800000),
                             (1,0x3f000000,1,2),(0x80000001,0x3f000000,0x80000001,0x80000002),
                             (0x80000000,0x3f800000,0x80000000,0x80000000),
                             (0x3f800000,0x3f800000,0x33800000,0x3f800000),
                             (0x3f800001,0x3f800000,0x33800000,0x3f800002)]:
            self.assertEqual(reference(a,b,c),result)
    def test_intermediate_overflow(self): self.replace('output.f32',0,0x7f800000)
    def test_subnormal(self): self.replace('output.f32',2,0)
    def test_fusion(self): self.replace('output.f32',4,0)
    def test_negative_zero(self):
        values = struct.unpack('<32I',(self.root/'output.f32').read_bytes()[:128])
        self.replace('output.f32',values.index(0x80000000),0)
    def test_input_changed(self): self.replace('b.f32',0,0x3f800000)
    def test_nonfinite_input(self): self.replace('a.f32',0,0x7f800000)
    def test_tail(self): self.replace('output.f32',999999,0x7fc00000)
    def test_missing(self):
        (self.root/'a.f32').unlink()
        with self.assertRaises(ValueError): audit(self.root)
    def test_extra(self):
        (self.root/'extra.f32').write_bytes(b'')
        with self.assertRaises(ValueError): audit(self.root)
    def test_truncation(self):
        p=self.root/'c.f32';p.write_bytes(p.read_bytes()[:-1])
        with self.assertRaises(ValueError): audit(self.root)
    def test_append(self):
        p=self.root/'a.f32';p.write_bytes(p.read_bytes()+b'\0\0\0\0')
        with self.assertRaises(ValueError): audit(self.root)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('capture',type=Path)
    ROOT=p.parse_args().capture.resolve()
    unittest.main(argv=['test_fma_output_v1'],verbosity=2)
