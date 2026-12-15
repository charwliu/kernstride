#!/usr/bin/env python3
"""以Python任意精度整数精确求值融合乘加并一次舍入，独立检查全部GPU原始位。"""
import argparse
from array import array
from pathlib import Path
import sys


def decode(bits):
    """直接表达为有符号整数乘以二次幂，不使用宿主浮点。"""
    exponent, fraction = (bits >> 23) & 255, bits & 0x7fffff
    if exponent == 255: raise ValueError('FMA input must be finite')
    magnitude = fraction if exponent == 0 else fraction | 0x800000
    return (-magnitude if bits >> 31 else magnitude), (-149 if exponent == 0 else exponent - 150)


def reference(a, b, c):
    x, ex = decode(a); y, ey = decode(b); z, ez = decode(c)
    product_exponent = ex + ey
    common = min(product_exponent, ez)
    total = ((x * y) << (product_exponent - common)) + (z << (ez - common))
    if not total:
        return ((a ^ b) & c & 0x80000000) if not x * y and not z else 0
    sign, magnitude = (0x80000000 if total < 0 else 0), abs(total)
    target = max(common + magnitude.bit_length() - 24, -149)
    if target > common:
        denominator = 1 << (target - common)
        rounded, remainder = divmod(magnitude, denominator)
        rounded += remainder * 2 > denominator or (remainder * 2 == denominator and rounded & 1)
    else:
        rounded = magnitude << (common - target)
    if rounded >= 1 << 24:
        rounded >>= 1
        target += 1
    if rounded < 1 << 23: return sign | rounded
    biased = target + 150
    return sign | 0x7f800000 if biased >= 255 else sign | (biased << 23) | (rounded & 0x7fffff)


def audit(folder):
    folder = Path(folder)
    if sys.byteorder != 'little': raise ValueError('Expected little endian capture reader')
    names = ('a.f32', 'b.f32', 'c.f32', 'output.f32')
    if {p.name for p in folder.iterdir()} != set(names): raise ValueError('FMA complete file inventory differs')
    arrays = []
    for name in names:
        data = (folder / name).read_bytes()
        if len(data) != 4000000: raise ValueError('FMA complete array length differs: ' + name)
        values = array('I'); values.frombytes(data); arrays.append(values)
    for index, (a, b, c, own) in enumerate(zip(*arrays, strict=True)):
        expected = reference(a, b, c)
        if own != expected: raise ValueError(f'FMA exact integer mismatch {index}: {own:08x} != {expected:08x}')
    return {'values': 1000000, 'all_output_bits_equal': True,
            'reference': 'unbounded signed integer exact product-plus-addend, one nearest-even F32 rounding'}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('capture', type=Path)
    import json
    print(json.dumps(audit(p.parse_args().capture), indent=2))
