#!/usr/bin/env python3
"""变异真实元数据和完整逐项夹具，验证新GPU审计不会接受错误配置或同错参考。"""
import argparse
import json
from pathlib import Path
import struct
import tempfile
import unittest

from pointwise_reference_v1 import audit as audit_values

FIXTURE = OUTPUT = None


class PointwiseFixtureTests(unittest.TestCase):
    """测试全部输入/输出解析与独立重算，不修改成功保留件。"""

    def change(self, left=None, right=None):
        a, b = bytearray(FIXTURE.read_bytes()), bytearray(OUTPUT.read_bytes())
        if left:
            left(a)
        if right:
            right(b)
        with tempfile.TemporaryDirectory(prefix='pointwise-audit-') as name:
            x, y = Path(name) / 'reference', Path(name) / 'output'
            x.write_bytes(a)
            y.write_bytes(b)
            with self.assertRaises((ValueError, struct.error)):
                audit_values(x, y)

    def test_complete(self):
        self.assertEqual(audit_values(FIXTURE, OUTPUT), {'status': 'PASS', 'cases': 34, 'values': 437870, 'all_bits_equal': True})

    def test_magic(self):
        self.change(left=lambda a: a.__setitem__(0, 0))

    def test_inventory(self):
        self.change(right=lambda a: struct.pack_into('<I', a, 8, 33))

    def test_operation(self):
        self.change(left=lambda a: struct.pack_into('<I', a, 12, 3))

    def test_width(self):
        self.change(right=lambda a: struct.pack_into('<I', a, 12, 0))

    def test_trailing_reference(self):
        self.change(left=lambda a: a.extend(b'x'))

    def test_truncated_output(self):
        self.change(right=lambda a: a.pop())

    def test_actual_output(self):
        self.change(right=lambda a: a.__setitem__(16, a[16] ^ 1))

    def test_correlated_wrong_golden_and_output(self):
        # 首例宽1：header12+record12+left4+right4，期望位起点32；GPU输出首项起点16。
        self.change(left=lambda a: a.__setitem__(32, a[32] ^ 1), right=lambda a: a.__setitem__(16, a[16] ^ 1))


def main():
    global FIXTURE, OUTPUT
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('reference', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    FIXTURE, OUTPUT = args.reference.resolve(), args.output.resolve()
    unittest.main(argv=['test_text_pointwise_audits_v1'], verbosity=2)


if __name__ == '__main__':
    main()
