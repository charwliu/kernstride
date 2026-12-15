#!/usr/bin/env python3
"""以独立Python整数IEEE F32运算复核全部卷积输出/历史，以既定F64界复核GPU SiLU。"""
import argparse
import json
import math
from pathlib import Path
import struct

CASES = ((1,1),(1,2),(1,3),(1,4),(2,2),(3,65),(4,63),(7,128),(129,8192),(4096,3))
MANIFEST = {'schema':'metal-conv-capture-v1','profile':'msl400-conv4-separate-f32-v1',
            'silu_profile':'msl400-range-exp-stable-silu-f32-v1',
            'cases':[list(s) for s in CASES],'dtype':'F32LE','output_source':'gpu-download',
            'qwen_model_integration':False}


def bits(value):
    return struct.unpack('<I',struct.pack('<f',value))[0]


def value(word):
    return struct.unpack('<f',struct.pack('<I',word))[0]


def integer(word):
    """有限F32的精确有符号整数，以2^-149为单位。"""
    exponent, fraction = (word >> 23) & 255, word & 0x7fffff
    if exponent == 255: raise ValueError('Conv nonfinite input')
    n = fraction if exponent == 0 else (fraction | 0x800000) << (exponent - 1)
    return -n if word >> 31 else n


def rounded(n, exponent, negative_zero=False):
    """将精确n*2^exponent最近偶数舍入为IEEE F32，保留符号零/次正规。"""
    if not n: return 0x80000000 if negative_zero else 0
    sign, magnitude = (0x80000000 if n < 0 else 0), abs(n)
    unit = max(-149, magnitude.bit_length() - 1 + exponent - 23)
    shift = unit - exponent
    if shift > 0:
        quotient, remainder = divmod(magnitude, 1 << shift)
        halfway = 1 << (shift - 1)
        q = quotient + (remainder > halfway or (remainder == halfway and quotient & 1))
    else: q = magnitude << -shift
    if not q: return sign
    if q >= 0x1000000:
        q >>= 1; unit += 1
    if unit == -149 and q < 0x800000: return sign | q
    field = unit + 150
    if field >= 255: return sign | 0x7f800000
    return sign | (field << 23) | (q & 0x7fffff)


def multiply(a,b):
    return rounded(integer(a)*integer(b),-298,bool((a^b) & 0x80000000))


def add(a,b):
    return rounded(integer(a)+integer(b),-149,bool(a & b & 0x80000000))


def generated(n,seed):
    result=[]
    for _ in range(n):
        seed=(seed*1664525+1013904223) & 0xffffffff
        result.append(bits(value(0x3f000000 | (seed & 0x7fffff))-.75))
    return result


def expected_inputs(tokens,channels):
    """独立重建每个确定性输入，防止将错误输入与输出一同替换。"""
    if (tokens,channels)==(1,1):
        return [[bits(2.)],list(map(bits,[1.,2.,3.,4.])),list(map(bits,[-3.,-2.,-1.]))]
    if (tokens,channels)==(1,2):
        return [list(map(bits,[0.,0.])),list(map(bits,[1.,1-2**-23,0.,0.,1.,1.,1.,1.])),
                list(map(bits,[-1.,1+2**-23,0.,-0.,0.,-0.]))]
    if (tokens,channels)==(1,3):
        return [[1,0x80000001,0x80000000],list(map(bits,[0.,0.,0.,1.]*3)),
                list(map(bits,[-0.,0.,-0.]*3))]
    if (tokens,channels)==(1,4):
        maximum=value(0x7f7fffff)
        return [list(map(bits,[maximum]*4)),list(map(bits,[.5,-.5,0.,.25]*4)),
                list(map(bits,[maximum,maximum,0.]*4))]
    return [generated(tokens*channels,17),generated(channels*4,31),generated(channels*3,97)]


def unique(pairs):
    result={}
    for k,v in pairs:
        if k in result: raise ValueError('Conv duplicate manifest key')
        result[k]=v
    return result


def audit(root):
    root=Path(root)
    parts=('input','kernel','initial','raw','history','silu')
    names={'manifest.json'} | {f'{t}-{c}-{p}.f32' for t,c in CASES for p in parts}
    if root.is_symlink() or any(p.is_symlink() for p in root.rglob('*')):
        raise ValueError('Conv symlink rejected')
    if {str(p.relative_to(root)) for p in root.rglob('*')} != names:
        raise ValueError('Conv complete raw inventory differs')
    manifest=json.loads((root/'manifest.json').read_text(),object_pairs_hook=unique)
    if json.dumps(manifest,sort_keys=True)!=json.dumps(MANIFEST,sort_keys=True):
        raise ValueError('Conv exact manifest/types/profile/scope differs')
    count=history_count=0; maximum=0.
    for tokens,channels in CASES:
        arrays={p:[x for x, in struct.iter_unpack('<I',(root/f'{tokens}-{channels}-{p}.f32').read_bytes())] for p in parts}
        if [arrays[p] for p in parts[:3]] != expected_inputs(tokens,channels):
            raise ValueError('Conv complete input identity differs')
        if (len(arrays['raw'])!=tokens*channels or len(arrays['silu'])!=tokens*channels
                or len(arrays['history'])!=channels*3):
            raise ValueError('Conv complete output shape differs')
        history=arrays['initial'].copy(); weights=arrays['kernel']
        for t in range(tokens):
            for c in range(channels):
                i=t*channels+c; h=c*3; w=c*4
                result=0
                for j in range(3): result=add(result,multiply(history[h+j],weights[w+j]))
                result=add(result,multiply(arrays['input'][i],weights[w+3]))
                if result!=arrays['raw'][i]: raise ValueError(f'Conv exact integer F32 raw differs {tokens}/{channels}/{i}')
                history[h:h+3]=[history[h+1],history[h+2],arrays['input'][i]]
                x,y=value(result),value(arrays['silu'][i])
                e=math.exp(-abs(x)); ideal=x*(1/(1+e) if x>=0 else e/(1+e)); error=abs(y-ideal)
                if not math.isfinite(y) or error>16*2**-23*abs(ideal)+16*2**-149*(abs(x)+1):
                    raise ValueError('Conv -> GPU SiLU original F64 bound exceeded')
                maximum=max(maximum,error)
        if history!=arrays['history']: raise ValueError('Conv complete final history bits differ')
        count+=tokens*channels; history_count+=channels*3
    return {'status':'METAL_CONV_COMPLETE_INTEGER_F32_BITS_AND_SILU_BOUND_VERIFIED','cases':len(CASES),
            'complete_raw_values_bitwise_equal':count,'complete_history_values_bitwise_equal':history_count,
            'gpu_silu_values_checked':count,'gpu_silu_maximum_absolute_f64_error':maximum,
            'oracle':'independent exact integer IEEE F32 nearest-even multiply then add',
            'fixture_is_deterministic_synthetic':True,'external_framework_reference':False,
            'qwen_model_integration':False,'performance_acceptance':False}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path)
    print(json.dumps(audit(p.parse_args().root),indent=2))
