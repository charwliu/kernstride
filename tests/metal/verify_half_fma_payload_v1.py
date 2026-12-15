#!/usr/bin/env python3
"""独立整数IEEE审计F16转换与融合，不调用CPU浮点乘加或GPU软件F64助手。"""
import argparse
import array
import json
from pathlib import Path
import struct
import sys


def unique(pairs):
    out={}
    for k,v in pairs:
        if k in out:raise ValueError('Half FMA duplicate JSON key')
        out[k]=v
    return out


def rounded(value,shift):
    """整数最近偶数右移，负移位为精确左移。"""
    if shift<=0:return value<<-shift
    q,r=divmod(value,1<<shift);half=1<<(shift-1)
    return q+int(r>half or (r==half and q&1))


def pack16(sign,magnitude,unit):
    """整数乘二进制幂直接舍入binary16，包括次正规、符号零和溢出。"""
    if not magnitude:return sign<<15
    high=magnitude.bit_length()-1;exponent=high+unit
    if exponent < -14:return (sign<<15)|rounded(magnitude,-24-unit)
    q=rounded(magnitude,high-10)
    if q==2048:q=1024;exponent+=1
    if exponent>15:return (sign<<15)|0x7c00
    return (sign<<15)|((exponent+15)<<10)|(q-1024)


def half32(bits):
    """有限F32原始位直接转换到F16，拒绝原始NaN/Inf。"""
    e=(bits>>23)&255;f=bits&0x7fffff
    if e==255:raise ValueError('Half FMA original nonfinite input')
    return pack16(bits>>31,f|(0x800000 if e else 0),e-150 if e else -149)


def expand(h):
    """F16向F32原始位精确扩展。"""
    sign=(h&0x8000)<<16;e=(h>>10)&31;f=h&1023
    if e==31:return sign|0x7f800000|(f<<13)
    if e:return sign|((e+112)<<23)|(f<<13)
    if not f:return sign
    high=f.bit_length()-1
    return sign|((high+103)<<23)|((f<<(23-high))&0x7fffff)


def coefficient(h):
    """有限F16分解为有符号整数乘二进制幂。"""
    e=(h>>10)&31;f=h&1023
    if e==31:raise ValueError('Half FMA F16 conversion overflow')
    return (-1 if h&0x8000 else 1)*(f|(1024 if e else 0)),e-25 if e else -24


def fused(a,b,c):
    """精确整数乘积与加数先合并，再唯一一次舍入F16。"""
    x,ex=coefficient(a);y,ey=coefficient(b);z,ez=coefficient(c)
    unit=min(ex+ey,ez);n=(x*y<<(ex+ey-unit))+(z<<(ez-unit))
    sign=int(n<0) if n else int(not x*y and not z and bool((a^b)&c&0x8000))
    return pack16(sign,abs(n),unit),sign,abs(n),unit


def pack32(sign,magnitude,unit):
    """本审计F16乘加范围内的正常F32或符号零精确舍入。"""
    if not magnitude:return sign<<31
    high=magnitude.bit_length()-1;exponent=high+unit;q=rounded(magnitude,high-23)
    if q==0x1000000:q>>=1;exponent+=1
    if not -126<=exponent<=127:raise ValueError('Half FMA unexpected F32 reference domain')
    return (sign<<31)|((exponent+127)<<23)|(q&0x7fffff)


def generated_inputs():
    """独立重建固定边界、三位置全有限F16和LCG拒绝采样的原始F32位。"""
    bits=lambda x:struct.unpack('<I',struct.pack('<f',x))[0]
    tiny=2.0**-24
    fixed=[(1.0009765625,1.5,-tiny),(1.0029296875,1.5,tiny),(65504,2,-65504),(-65504,2,65504),
           (tiny,.5,tiny),(-tiny,.5,-tiny)]
    fixed += [(x,y,z) for x in (0.0,-0.0) for y in (1.0,-1.0) for z in (0.0,-0.0)]
    for row in fixed:yield tuple(map(bits,row))
    for h in range(65536):
        if h&0x7c00==0x7c00:continue
        x=expand(h)
        yield x,bits(.25),bits(.5)
        yield bits(.25),x,bits(.5)
        yield 0,bits(1),x
    seed=7919
    while True:
        row=[]
        for _ in range(3):
            seed=(seed*1664525+1013904223)&0xffffffff
            row.append(expand((seed>>8)&0xffff) if seed&1 else seed)
        try:
            a,b,c=map(half32,row);h,*_=fused(a,b,c)
            if h&0x7c00!=0x7c00:yield tuple(row)
        except ValueError:pass


def audit(root):
    root=Path(root)
    if sys.byteorder!='little' or array.array('I').itemsize!=4:raise ValueError('Half FMA little endian U32 host')
    names={'manifest.json','a.f32','b.f32','c.f32','cpu.f32','gpu.f32'}
    if root.is_symlink() or any(p.is_symlink() for p in root.rglob('*')) or {p.name for p in root.iterdir()}!=names:raise ValueError('Half FMA exact capture inventory')
    m=json.loads((root/'manifest.json').read_text(),object_pairs_hook=unique)
    expected={'profile':'msl400-f16-inputs-single-round-fma-software-bits-v1','values':1000000,
              'all_finite_f16_in_each_input':True,'double_rounding_traps':8,'whole_model_acceptance':False}
    if json.dumps(m,sort_keys=True)!=json.dumps(expected,sort_keys=True):raise ValueError('Half FMA exact manifest/types')
    arrays=[]
    for name in ('a','b','c','cpu','gpu'):
        raw=(root/(name+'.f32')).read_bytes()
        if len(raw)!=4000000:raise ValueError('Half FMA full F32 geometry')
        a=array.array('I');a.frombytes(raw);arrays.append(a)
    traps=0;generator=generated_inputs()
    for i in range(1000000):
        row=tuple(a[i] for a in arrays[:3])
        if row!=next(generator):raise ValueError('Half FMA generated input identity: '+str(i))
        a,b,c=map(half32,row);h,sign,n,unit=fused(a,b,c);bits=expand(h)
        if h&0x7c00==0x7c00 or arrays[3][i]!=bits or arrays[4][i]!=bits:raise ValueError('Half FMA integer exact words: '+str(i))
        wrong=expand(half32(pack32(sign,n,unit)));traps+=wrong!=bits
    if traps!=8:raise ValueError('Half FMA F32 double-rounding counterexamples')
    return {'status':'HALF_FMA_MILLION_VALUES_INTEGER_EXACT_VERIFIED','values':1000000,
            'finite_f16_words_per_input':63488,'generated_input_words':3000000,'double_rounding_traps':traps,
            'cpu_and_gpu_words_exact':True,'whole_model_acceptance':False,'complete_f16_attention':False}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);a=p.parse_args()
    print(json.dumps(audit(a.root),indent=2))
