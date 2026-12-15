#!/usr/bin/env python3
"""独立Python二进制浮点参考与完整GPU输出审计；不调用MSL整数算术实现。"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import struct

MAGIC = b'PWREF001'
OUTPUT_MAGIC = b'PWOUT001'
EDGES = [0, 0x80000000, 1, 0x80000001, 2, 0x80000002, 0x007fffff, 0x807fffff,
         0x00800000, 0x80800000, 0x00800001, 0x80800001, 0x3f000000, 0xbf000000,
         0x3f7fffff, 0xbf7fffff, 0x3f800000, 0xbf800000, 0x3f800001, 0xbf800001,
         0x40000000, 0xc0000000, 0x7f7fffff, 0xff7fffff, 0x33800000, 0xb3800000]


def f32(bits):
    return struct.unpack('<f', struct.pack('<I', bits))[0]


def expected(a, b, operation):
    """有限F32的加/乘经binary64运算后舍入为F32；乘积最多48有效位。

    加法在可能改变F32舍入时所需有效位也落在binary64精度内；远小项不会改变F32结果。
    binary64覆盖F32输入乘积的全部指数范围。本函数不实现或复用GPU的移位/粘滞位逻辑。
    """
    x, y = f32(a), f32(b)
    if not math.isfinite(x) or not math.isfinite(y):
        return None
    try:
        return struct.unpack('<I', struct.pack('<f', x + y if operation == 0 else x * y))[0]
    except OverflowError:
        return None


def create(path):
    """生成全指数随机、边界和掩码尾部案例，不覆盖既有夹具。"""
    cases = []
    widths = [1, 3, 31, 32, 33, 63, 64, 65, 127, 1280, 2048, 4099, 131077]
    for operation in (0, 1):
        for count in widths:
            candidates = [(x, y) for x in EDGES for y in EDGES]
            rng = random.Random(0x9e3779b9 + count + operation * 17)
            rng.shuffle(candidates)
            left, right, output = [], [], []
            while len(left) < count:
                a, b = candidates.pop(0) if candidates else (rng.getrandbits(32), rng.getrandbits(32))
                result = expected(a, b, operation)
                if result is not None and result & 0x7f800000 != 0x7f800000:
                    left.append(a)
                    right.append(b)
                    output.append(result)
            cases.append((operation, 0, left, right, output))
    for factor in (0, 0x80000000, 0x3f800000, 0xbf800000, 0x3f000000, 0xbfc00000, 1, 0x00800000):
        rng = random.Random(0x243f6a88 ^ factor)
        pending = list(EDGES)
        left, right, output = [], [], []
        while len(left) < 20003:
            a = pending.pop(0) if pending else rng.getrandbits(32)
            result = expected(a, factor, 1)
            if result is not None and result & 0x7f800000 != 0x7f800000:
                left.append(a)
                right.append(factor)
                output.append(result)
        cases.append((2, factor, left, right, output))
    with Path(path).open('xb') as out:
        out.write(MAGIC + struct.pack('<I', len(cases)))
        for operation, factor, left, right, output in cases:
            out.write(struct.pack('<III', operation, len(left), factor))
            for values in (left, right, output):
                out.write(struct.pack(f'<{len(values)}I', *values))
    return {'cases': len(cases), 'values': sum(len(c[2]) for c in cases), 'widths': widths,
            'sha256': hashlib.sha256(Path(path).read_bytes()).hexdigest(), 'rounding': 'binary32 nearest even'}


def audit(reference, output):
    """重算每一个参考值，同时比较全部GPU原始位和文件尾。"""
    a, b = Path(reference).read_bytes(), Path(output).read_bytes()
    if a[:8] != MAGIC or b[:8] != OUTPUT_MAGIC:
        raise ValueError('pointwise reference/output magic')
    cases = struct.unpack_from('<I', a, 8)[0]
    if cases != 34 or struct.unpack_from('<I', b, 8)[0] != cases:
        raise ValueError('pointwise complete case inventory')
    i = j = 12
    values = 0
    for _ in range(cases):
        operation, count, factor = struct.unpack_from('<III', a, i)
        i += 12
        if operation not in (0, 1, 2) or not 0 < count <= 200000:
            raise ValueError('pointwise reference operation/width')
        if struct.unpack_from('<I', b, j)[0] != count:
            raise ValueError('pointwise GPU output width')
        j += 4
        arrays = []
        for _ in range(3):
            arrays.append(struct.unpack_from(f'<{count}I', a, i))
            i += count * 4
        actual = struct.unpack_from(f'<{count}I', b, j)
        j += count * 4
        for x, y, golden, own in zip(*arrays, actual):
            if (operation == 2 and y != factor) or expected(x, y, 0 if operation == 0 else 1) != golden or golden != own:
                raise ValueError('pointwise full reference/GPU value differs')
        values += count
    if i != len(a) or j != len(b):
        raise ValueError('pointwise reference/output trailing bytes')
    return {'status': 'PASS', 'cases': cases, 'values': values, 'all_bits_equal': True}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('reference', type=Path)
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    print(json.dumps(audit(args.reference, args.output) if args.output else create(args.reference), indent=2))


if __name__ == '__main__':
    main()
