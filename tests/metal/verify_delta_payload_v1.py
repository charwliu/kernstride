#!/usr/bin/env python3
"""独立读取完整GPU递推结果，与固定合成外部夹具逐位比较；CPU expf仅验证输入准备。"""
import argparse
import ctypes
import hashlib
import json
import math
from pathlib import Path
import struct

FIXTURE_SHA = '628b46d6767f72627b6fac2bf0d79e873fd759ff288d39df5e989d0fbe22c1cb'
PROFILE = 'msl400-decay-input-fma16-delta128-f32-v1'
TOKENS = (1, 7, 129)
MANIFEST = {'schema': 'metal-delta-capture-v1', 'profile': PROFILE, 'fixture_sha256': FIXTURE_SHA,
            'tokens': list(TOKENS), 'key_heads': 16, 'value_heads': 32, 'head_dim': 128,
            'dtype': 'F32LE', 'output_source': 'gpu-download', 'decay_source': 'cpu-std-exp-float',
            'qwen_model_integration': False, 'whole_model_acceptance': False}


def unique(pairs):
    """拒绝JSON重复键，避免身份字段被覆盖。"""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Delta duplicate manifest key')
        result[key] = value
    return result


def fixture_cases(fixture):
    """解析完整且固定身份的GDNREF01；不依赖原生程序输出的成功标记。"""
    raw = Path(fixture).read_bytes()
    if len(raw) != 19351868 or hashlib.sha256(raw).hexdigest() != FIXTURE_SHA:
        raise ValueError('Delta fixed synthetic fixture identity differs')
    if raw[:12] != b'GDNREF01\x03\0\0\0':
        raise ValueError('Delta fixture magic/count differs')
    position, result = 12, {}
    for tokens in TOKENS:
        if struct.unpack_from('<4I', raw, position) != (tokens, 16, 32, 128):
            raise ValueError('Delta fixture shape differs')
        position += 16
        def take(count):
            nonlocal position
            part = raw[position:position + count * 4]
            position += count * 4
            if len(part) != count * 4:
                raise ValueError('Delta truncated fixture')
            return part
        take(tokens * 2048)  # 原Q/K/V仅跳过；参考文件整体SHA已核验。
        take(tokens * 2048)
        take(tokens * 4096)
        log_decay = take(tokens * 32)
        take(tokens * 32)
        take(32 * 128 * 128)
        result[tokens] = {'log_decay': log_decay, 'values': take(tokens * 4096), 'state': take(32 * 128 * 128)}
    if position != len(raw):
        raise ValueError('Delta fixture trailing bytes')
    return result


def audit(root, fixture):
    root = Path(root)
    names = {'manifest.json'} | {f'{part}-{n}.f32' for part in ('decay', 'values', 'state') for n in TOKENS}
    if root.is_symlink() or any(p.is_symlink() for p in root.rglob('*')):
        raise ValueError('Delta capture symlink rejected')
    if {str(p.relative_to(root)) for p in root.rglob('*')} != names:
        raise ValueError('Delta exact complete raw output inventory differs')
    manifest = json.loads((root / 'manifest.json').read_text(), object_pairs_hook=unique)
    # JSON bool与整数在Python中相等；通过规范化编码同时检查类型。
    if json.dumps(manifest, sort_keys=True) != json.dumps(MANIFEST, sort_keys=True):
        raise ValueError('Delta capture exact schema/profile/dimensions/scope differs')
    cases = fixture_cases(fixture)
    expf = ctypes.CDLL(None).expf
    expf.argtypes, expf.restype = [ctypes.c_float], ctypes.c_float
    count, decays = 0, 0
    for tokens, case in cases.items():
        for part in ('values', 'state'):
            own = (root / f'{part}-{tokens}.f32').read_bytes()
            if own != case[part]:
                raise ValueError(f'Delta complete GPU {part} bits differ tokens={tokens}')
            if not all(math.isfinite(x) for x, in struct.iter_unpack('<f', own)):
                raise ValueError('Delta nonfinite GPU output')
            count += len(own) // 4
        expected = b''.join(struct.pack('<f', expf(x)) for x, in struct.iter_unpack('<f', case['log_decay']))
        own = (root / f'decay-{tokens}.f32').read_bytes()
        if own != expected or not all(math.isfinite(x) and 0 <= x <= 1 for x, in struct.iter_unpack('<f', own)):
            raise ValueError('Delta prepared CPU expf decay differs')
        decays += len(own) // 4
    return {'status': 'METAL_DELTA_COMPLETE_GPU_RAW_BITS_VERIFIED', 'cases': 3,
            'gpu_output_and_state_values_bitwise_equal': count, 'prepared_cpu_decay_values_bitwise_equal': decays,
            'fixture_sha256': FIXTURE_SHA, 'fixture_is_deterministic_synthetic': True,
            'gpu_exp_verified': False, 'qwen_model_integration': False, 'whole_model_acceptance': False}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('fixture', type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.root, args.fixture), indent=2))
