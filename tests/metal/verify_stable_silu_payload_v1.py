#!/usr/bin/env python3
"""独立F64稳定公式检查GPU SiLU全部输出，保留原误差界与GPU明确定义的精确区域。"""
import argparse
import json
import math
from pathlib import Path
import struct

import sys
from array import array


def floats(data):
    """检查完整F32有限数组。"""
    if len(data) % 4:
        raise ValueError('F32 byte alignment')
    values = array('f'); values.frombytes(data)
    if sys.byteorder != 'little':
        values.byteswap()
    if any(not math.isfinite(x) for x in values):
        raise ValueError('nonfinite saved array')
    return values


def bits(value):
    """提取F32原始位，保留有符号零。"""
    return struct.unpack('<I', struct.pack('<f', value))[0]


def audit(root):
    root = Path(root)
    input_bytes, output_bytes = [(root / name).read_bytes() for name in ('input.f32', 'output.f32')]
    x, y = floats(input_bytes), floats(output_bytes)
    if len(x) != 1000000 or len(y) != len(x):
        raise ValueError('SiLU full million-value input/output shape differs')
    expected_bf16 = b''.join(struct.pack('<I', i << 16) for i in range(65536) if i & 0x7f80 != 0x7f80)
    expected_f16 = b''.join(struct.pack('<f', value) for i in range(65536)
                          if math.isfinite(value := struct.unpack('<e', struct.pack('<H', i))[0]))
    if not input_bytes.startswith(expected_bf16 + expected_f16):
        raise ValueError('SiLU complete ordered finite BF16/F16 domains differ')
    eps, tiny, maximum = 2**-23, 2**-149, 0.0
    exact_regions = signed_zeros = 0
    for source, actual in zip(x, y, strict=True):
        e = math.exp(-abs(float(source)))
        gate = 1 / (1 + e) if source >= 0 else e / (1 + e)
        ideal = float(source) * gate
        error = abs(float(actual) - ideal)
        if error > 16 * eps * abs(ideal) + 16 * tiny * (abs(float(source)) + 1):
            raise ValueError('SiLU independent F64 original exponential/rounding bound differs')
        maximum = max(maximum, error)
        if abs(source) < 2**-25:
            if bits(actual) != bits(float(source) * .5):
                raise ValueError('SiLU GPU-defined exact half differs')
            exact_regions += 1
        elif abs(source) >= 104:
            expected = bits(source) if source >= 0 else 0x80000000
            if bits(actual) != expected:
                raise ValueError('SiLU exact saturation differs')
            exact_regions += 1
        if actual == 0:
            if bits(actual) >> 31 != bits(source) >> 31:
                raise ValueError('SiLU signed zero differs')
            signed_zeros += 1
    return {'status': 'STABLE_SILU_FULL_MILLION_VALUES_F64_ORIGINAL_BOUND_VERIFIED', 'values': len(x),
            'complete_finite_bf16_values': 65280, 'complete_finite_f16_values': 63488,
            'exact_region_values': exact_regions, 'signed_zero_outputs': signed_zeros,
            'maximum_absolute_error_to_f64_ideal': maximum, 'bound_relative': 16 * eps,
            'bound_absolute_definition': '16*min_f32_subnormal*(abs(input)+1)',
            'math_profile': 'msl400-range-exp-stable-silu-f32-v1',
            'model_silu_integration_verified': False, 'whole_model_acceptance': False,
            'performance_acceptance': False}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture', type=Path)
    print(json.dumps(audit(parser.parse_args().capture), indent=2))
