#!/usr/bin/env python3
"""用整数IEEE F32、逐次53位平方和和精确开方复核全部广播增益RMS输出。"""
import argparse
import json
from pathlib import Path
import struct
from verify_conv_payload_v1 import bits, value, integer, rounded, multiply, add, unique
from verify_gdn_norm_payload_v1 import sqrt_bits, ratio, sum53

EPS = bits(1e-6)
CASES = ((1,1,EPS,0),(1,1,EPS,1),(7,3,EPS,0),(7,3,EPS,1),
         (129,32,EPS,0),(129,32,EPS,1),(4,5,bits(.125),1),
         (1,1,EPS,1),(1,1,0x7f7fffff,0),(4096,1,EPS,1),(1,2,1,0),(1,2,1,1))
PROFILES = ('msl400-head-rms128-broadcast-gain-sequential-f32-v1',
            'msl400-head-rms128-broadcast-gain-software-f64-v1')
MANIFEST = {'schema':'metal-head-norm-capture-v1','profiles':list(PROFILES),
            'cases':[list(c) for c in CASES],'dtype':'F32LE','output_source':'gpu-download',
            'qwen_model_integration':False}


def normal(row, gain, eps, mode):
    """RMS分母为mean(x²)+原始epsilon，无Q/K的epsilon缩放与末端L2缩放。"""
    total = 0
    for x in row:
        square = multiply(x,x)
        total = sum53(total,square) if mode else add(total,square)
    mean = rounded(total if mode else integer(total), -156)
    root = sqrt_bits(add(mean,eps))
    inverse = ratio(1 << 149, integer(root))
    if inverse & 0x7f800000 == 0x7f800000: raise ValueError('Head RMS nonfinite inverse')
    return [multiply(multiply(x,inverse),w) for x,w in zip(row,gain,strict=True)]


def expected_inputs(case_id):
    t,h,eps,mode = CASES[case_id]
    seed = (case_id+1)*7919
    x = []
    for _ in range(t*h*128):
        seed = (seed*1664525+1013904223) & 0xffffffff
        x.append(bits(value(0x3f000000 | (seed & 0x7fffff))-.75))
    gain = [bits(((i*11+case_id*3)%23-11)*.125) for i in range(128)]
    gain[:2] = [0x80000000,0]
    if case_id < 2 or case_id >= 10: x = [((0,0x80000000,1,0x80000001)[i%4]) for i in range(len(x))]
    if case_id == 7: x = [bits(-1e19 if i%2 else 1e19) for i in range(len(x))]
    if case_id >= 10: gain[:2] = [0x7f7fffff,0xff7fffff]
    return x,gain


def audit(root):
    root = Path(root)
    parts = ('input','gain','output')
    names = {'manifest.json'} | {f'case{i}-{p}.f32' for i in range(len(CASES)) for p in parts}
    if root.is_symlink() or any(p.is_symlink() for p in root.rglob('*')): raise ValueError('Head RMS symlink')
    if {str(p.relative_to(root)) for p in root.rglob('*')} != names: raise ValueError('Head RMS complete inventory')
    manifest = json.loads((root/'manifest.json').read_text(),object_pairs_hook=unique)
    if json.dumps(manifest,sort_keys=True) != json.dumps(MANIFEST,sort_keys=True): raise ValueError('Head RMS exact manifest/types/scope')
    count = 0
    for case_id,(t,h,eps,mode) in enumerate(CASES):
        data = {p:[x for x, in struct.iter_unpack('<I',(root/f'case{case_id}-{p}.f32').read_bytes())] for p in parts}
        if (data['input'],data['gain']) != expected_inputs(case_id): raise ValueError('Head RMS complete input identity')
        if len(data['output']) != t*h*128: raise ValueError('Head RMS complete output shape')
        for start in range(0,t*h*128,128):
            expected = normal(data['input'][start:start+128],data['gain'],eps,mode)
            if data['output'][start:start+128] != expected: raise ValueError(f'Head RMS complete bits differ case{case_id} row{start//128}')
        count += t*h*128
    return {'status':'METAL_HEAD_NORM_COMPLETE_INTEGER_BITS_VERIFIED','cases':len(CASES),
            'complete_values_bitwise_equal':count,'broadcast_gain_entries':128,
            'oracle':'exact integer F32 multiply/add/divide/sqrt and stepwise 53-bit positive sum',
            'original_epsilon_min_subnormal_both_modes_verified':True,
            'native_gpu_fp64':False,'fixture_is_deterministic_synthetic':True,
            'external_framework_reference':False,'qwen_model_integration':False,'performance_acceptance':False}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path)
    print(json.dumps(audit(p.parse_args().root),indent=2))
