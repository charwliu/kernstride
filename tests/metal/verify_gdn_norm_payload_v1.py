#!/usr/bin/env python3
"""用独立整数IEEE F32/53位正平方和与精确整数开方复核完整GDN Q/K/V。"""
import argparse
import json
import math
from pathlib import Path
import struct
from verify_conv_payload_v1 import bits,value,integer,rounded,multiply,add,unique

EPS=bits(1e-6)
CASES=((1,1,1,EPS,0),(1,1,1,EPS,1),(7,2,4,EPS,0),(7,2,4,EPS,1),
       (129,16,32,EPS,0),(129,16,32,EPS,1),(4,3,6,bits(.125),1),
       (1,1,1,EPS,1),(1,1,1,0x7f7fffff,0),(4096,1,1,EPS,1),(1,1,1,1,0),(1,1,1,65,1))
PROFILES=('msl400-gdn-qkv-norm128-sequential-f32-v1','msl400-gdn-qkv-norm128-software-f64-rms-f32-v1')
MANIFEST={'schema':'metal-gdn-norm-capture-v1','profiles':list(PROFILES),'cases':[list(c) for c in CASES],
          'dtype':'F32LE','output_source':'gpu-download','native_gpu_fp64':False,'qwen_model_integration':False}


def ratio(n,d):
    """将精确正有理数n/d最近偶数舍入为F32，不使用主机浮点除法。"""
    if not d: return 0x7f800000
    if not n: return 0
    exponent=n.bit_length()-d.bit_length()
    if (n < d << exponent) if exponent>=0 else (n << -exponent < d):exponent-=1
    unit=max(-149,exponent-23)
    left,right=(n << -unit,d) if unit<0 else (n,d << unit)
    q,r=divmod(left,right)
    q+=2*r>right or (2*r==right and q&1)
    return rounded(q,unit)


def sqrt_bits(word):
    """有限非负F32开方；以整数平方比较确定半途舍入，无主机sqrt。"""
    n=integer(word)
    if n<0: raise ValueError('GDN norm negative denominator')
    if not n:return 0
    exponent=(n.bit_length()-1-149)//2
    unit=exponent-23
    shift=-149-2*unit
    left,right=(n << shift,1) if shift>=0 else (n,1 << -shift)
    q=math.isqrt(left//right)
    boundary=right*(2*q+1)**2
    q+=4*left>boundary or (4*left==boundary and q&1)
    return rounded(q,unit)


def sum53(total,term):
    """以2^-149为单位，模拟一次正数F64加法的53位最近偶数舍入。"""
    total+=integer(term)
    shift=max(0,total.bit_length()-53)
    if not shift:return total
    q,r=divmod(total,1<<shift);half=1<<(shift-1)
    return (q+(r>half or (r==half and q&1))) << shift


def expected_input(case_id):
    t,h,v,eps,mode=CASES[case_id]
    seed=(case_id+1)*7919;x=[]
    for _ in range(t*(2*h+v)*128):
        seed=(seed*1664525+1013904223)&0xffffffff
        x.append(bits(value(0x3f000000|(seed&0x7fffff))-.75))
    if case_id<2 or case_id>=10:
        words=(0,0x80000000,1,0x80000001,0x7f7fffff,0xff7fffff)
        for i in range(128):
            x[i]=0x80000000 if i%2 else 0;x[128+i]=0x80000001 if i%2 else 1;x[256+i]=words[i%6]
    if case_id==7:
        for i in range(256):x[i]=bits(-1e19 if i%2 else 1e19)
    return x


def normal(row,eps,mode):
    if mode:
        if rounded(integer(eps),-156)==0:raise ValueError("GDN norm epsilon/128 precondition")
        total=0
        for x in row:total=sum53(total,multiply(x,x))
        mean=rounded(total,-156) # 除128为F64精确二进制缩放，再窄化为F32。
        denominator=add(mean,rounded(integer(eps),-156))
    else:
        total=0
        for x in row:total=add(total,multiply(x,x))
        denominator=add(total,eps)
    root=sqrt_bits(denominator)
    inverse=ratio(1<<149,integer(root))
    if inverse & 0x7f800000==0x7f800000:raise ValueError('GDN norm nonfinite reciprocal')
    return [multiply(multiply(x,inverse),0x3db504f3) if mode else multiply(x,inverse) for x in row]


def audit(root):
    root=Path(root);parts=('input','query','key','value')
    names={'manifest.json'}|{f'case{i}-{p}.f32' for i in range(len(CASES)) for p in parts}
    if root.is_symlink() or any(p.is_symlink() for p in root.rglob('*')):raise ValueError('GDN norm symlink')
    if {str(p.relative_to(root)) for p in root.rglob('*')}!=names:raise ValueError('GDN norm complete array inventory')
    manifest=json.loads((root/'manifest.json').read_text(),object_pairs_hook=unique)
    if json.dumps(manifest,sort_keys=True)!=json.dumps(MANIFEST,sort_keys=True):raise ValueError('GDN norm exact profile/shape/types/scope')
    qk_count=v_count=0
    for case_id,(t,h,v,eps,mode) in enumerate(CASES):
        data={p:[x for x, in struct.iter_unpack('<I',(root/f'case{case_id}-{p}.f32').read_bytes())] for p in parts}
        if data['input']!=expected_input(case_id):raise ValueError('GDN norm complete input identity')
        if len(data['query'])!=t*h*128 or len(data['key'])!=t*h*128 or len(data['value'])!=t*v*128:
            raise ValueError('GDN norm exact output shape')
        width=(2*h+v)*128
        for token in range(t):
            for part,first in (('query',0),('key',h)):
                for head in range(h):
                    start=token*width+(first+head)*128
                    expected=normal(data['input'][start:start+128],eps,mode)
                    offset=(token*h+head)*128
                    if data[part][offset:offset+128]!=expected:
                        raise ValueError(f'GDN norm complete {part} integer bits differ case{case_id} token{token} head{head}')
            expected=data['input'][token*width+2*h*128:(token+1)*width]
            if data['value'][token*v*128:(token+1)*v*128]!=expected:raise ValueError('GDN norm V copy bits')
        qk_count+=2*t*h*128;v_count+=t*v*128
    return {'status':'METAL_GDN_NORM_COMPLETE_INTEGER_QKV_BITS_VERIFIED','cases':len(CASES),
            'complete_query_key_values_bitwise_equal':qk_count,'complete_value_copy_values_bitwise_equal':v_count,
            'oracle':'exact integer F32 multiply/add/divide/sqrt and stepwise 53-bit positive sum',
            'native_gpu_fp64':False,'fixture_is_deterministic_synthetic':True,'external_framework_reference':False,
            'qwen_model_integration':False,'performance_acceptance':False}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path)
    print(json.dumps(audit(p.parse_args().root),indent=2))
