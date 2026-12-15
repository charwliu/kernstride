#!/usr/bin/env python3
"""按完整外部相位表和独立Python分步舍入重算每个RoPE输出，检查GPU全部位和文件尾。"""
import argparse
import hashlib
import math
from pathlib import Path
import struct

REFERENCE_SHA = '043cc953c80394dfe7542f463507b26e2f03d299eac81ab57629388898fc0ac3'


def rounded(value):
    """两个F32的乘积在binary64内精确表示，再舍入一次为F32。"""
    return struct.unpack('<f', struct.pack('<f', value))[0]


def audit(reference, output):
    a, b = Path(reference).read_bytes(), Path(output).read_bytes()
    if hashlib.sha256(a).hexdigest() != REFERENCE_SHA or a[:8] != b'RPF32V01' or b[:8] != b'RPROUT01':
        raise ValueError('RoPE reference/output complete identity or magic')
    if struct.unpack_from('<III', a, 8) != (64, 4096, 4272) or struct.unpack_from('<I', b, 8)[0] != 4272:
        raise ValueError('RoPE complete reference/output case inventory')
    i, j = 20 + 64 * 4, 12
    table = []
    for position in range(4096):
        phases = struct.unpack_from('<192f', a, i)
        i += 192 * 4
        if any(not math.isfinite(x) for x in phases):
            raise ValueError('RoPE nonfinite reference phase')
        table.append((phases[64:128], phases[128:192]))
    values, used = 0, set()
    for case in range(4272):
        heads, dim, rotary, position, theta = struct.unpack_from('<IIIIf', a, i)
        i += 20
        if heads not in (1, 10) or dim not in (128, 144) or rotary != 128 or position >= 4096 or theta != 10000:
            raise ValueError('RoPE reference shape differs')
        count = heads * dim
        if struct.unpack_from('<I', b, j)[0] != count:
            raise ValueError('RoPE complete GPU output width differs')
        j += 4
        inputs = struct.unpack_from(f'<{count}f', a, i)
        i += count * 4
        golden = a[i:i + count * 4]
        i += count * 4
        actual = b[j:j + count * 4]
        j += count * 4
        expected = list(inputs)
        cosine, sine = table[position]
        for h in range(heads):
            for pair in range(64):
                x, y = h * dim + pair, h * dim + pair + 64
                expected[x] = rounded(rounded(inputs[x] * cosine[pair]) + rounded((-inputs[y]) * sine[pair]))
                expected[y] = rounded(rounded(inputs[y] * cosine[pair]) + rounded(inputs[x] * sine[pair]))
        packed = struct.pack(f'<{count}f', *expected)
        if packed != golden or actual != golden:
            raise ValueError(f'RoPE full Python/reference/GPU bits differ at case{case}')
        values += count
        used.add(position)
    if i != len(a) or j != len(b) or values != 668704 or len(used) != 4096:
        raise ValueError('RoPE complete values/positions or file tail differs')
    return {'status': 'PASS', 'cases': 4272, 'values': values, 'phase_positions_used': len(used),
            'all_python_reference_gpu_bits_equal': True, 'reference_sha256': REFERENCE_SHA,
            'gpu_output_sha256': hashlib.sha256(b).hexdigest()}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('reference', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    import json
    print(json.dumps(audit(args.reference, args.output), indent=2))
