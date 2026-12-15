#!/usr/bin/env python3
"""变异真实RoPE原始输出，确认完整数据、参考身份、宽度和文件尾均被审计器拒绝。"""
import argparse
from pathlib import Path
import struct
import tempfile
import unittest

from verify_rope_output_v1 import audit

REFERENCE = OUTPUT = None


class RopeOutputAuditTests(unittest.TestCase):
    def reject(self, transform, expected):
        with tempfile.TemporaryDirectory(prefix='metal-rope-audit-') as folder:
            output = Path(folder) / 'output.bin'
            data = bytearray(OUTPUT.read_bytes())
            output.write_bytes(transform(data))
            with self.assertRaisesRegex(ValueError, expected):
                audit(REFERENCE, output)

    def test_actual_positive(self):
        self.assertEqual(audit(REFERENCE, OUTPUT)['values'], 668704)

    def test_magic(self):
        self.reject(lambda b: b'BADMAGIC' + b[8:], 'identity or magic')

    def test_missing_case(self):
        def change(b):
            struct.pack_into('<I', b, 8, 4271)
            return b
        self.reject(change, 'case inventory')

    def test_wrong_width(self):
        def change(b):
            struct.pack_into('<I', b, 12, 127)
            return b
        self.reject(change, 'output width differs')

    def test_last_output_byte(self):
        def change(b):
            b[-1] ^= 1
            return b
        self.reject(change, 'bits differ at case4271')

    def test_truncated_last_output(self):
        self.reject(lambda b: b[:-1], 'bits differ at case4271')

    def test_extra_output_tail(self):
        self.reject(lambda b: b + b'\0', 'file tail differs')

    def test_reference_changed(self):
        with tempfile.TemporaryDirectory(prefix='metal-rope-reference-audit-') as folder:
            reference = Path(folder) / 'reference.bin'
            data = bytearray(REFERENCE.read_bytes())
            data[-1] ^= 1
            reference.write_bytes(data)
            with self.assertRaisesRegex(ValueError, 'identity or magic'):
                audit(reference, OUTPUT)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    REFERENCE, OUTPUT = args.reference.resolve(), args.output.resolve()
    unittest.main(argv=['test_rope_output_audit_v1'], verbosity=2)
