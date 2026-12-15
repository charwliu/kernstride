#!/usr/bin/env python3
"""独立整数重建输入及F16/32/64各级舍入，检查行点积全部原始位。"""
import argparse
import array
import json
from pathlib import Path
import sys
from verify_half_fma_payload_v1 import unique,half32,expand,fused,pack32,rounded

WIDTHS=(1,2,3,15,31,32,33,63,64,65,127,128,129,255,256,257,383,511,512,1023,1024,2048,4095,4096)
PROFILE='msl400-arm-f16-dot32-f32-tree-f64-tail-v1'


def parts32(bits):
    """有限F32分解成有符号整数乘二进制幂。"""
    e=(bits>>23)&255;f=bits&0x7fffff
    if e==255:raise ValueError('Half dot nonfinite F32 stage')
    return (-1 if bits>>31 else 1)*(f|(0x800000 if e else 0)),e-150 if e else -149,bits>>31


def combine(a,b,precision):
    """精确相加后按指定有效位舍入，正常范围涵盖本算子所有中间值。"""
    x,ex,sx=a;y,ey,sy=b;unit=min(ex,ey);n=(x<<(ex-unit))+(y<<(ey-unit))
    sign=int(n<0) if n else int(not x and not y and sx and sy)
    shift=max(0,abs(n).bit_length()-precision);m=rounded(abs(n),shift)
    return (-m if sign else m),unit+shift,sign


def add32(a,b):
    """独立F32加法。"""
    n,e,s=combine(parts32(a),parts32(b),24)
    return pack32(s,abs(n),e)


def dot(a,b):
    """固定32路半精度FMA、半精度归约、F32树及逐项F64尾部。"""
    a=list(map(half32,a));b=list(map(half32,b));lanes=[0]*32;full=len(a)-len(a)%32
    for i in range(0,full,32):
        for j in range(32):lanes[j]=fused(a[i+j],b[i+j],lanes[j])[0]
    for j in range(8):
        lanes[j]=fused(lanes[j],0x3c00,lanes[j+16])[0]
        lanes[j+8]=fused(lanes[j+8],0x3c00,lanes[j+24])[0]
        lanes[j]=fused(lanes[j],0x3c00,lanes[j+8])[0]
    sums=[add32(expand(lanes[j]),expand(lanes[j+4])) for j in range(4)]
    total=parts32(add32(add32(sums[0],sums[1]),add32(sums[2],sums[3])))
    for i in range(full,len(a)):
        x,ex,sx=parts32(expand(a[i]));y,ey,sy=parts32(expand(b[i]))
        product=pack32(sx^sy,abs(x*y),ex+ey)
        total=combine(total,parts32(product),53)
    n,e,s=total
    return pack32(s,abs(n),e)


def words(path,count):
    """读取完整小端U32位数组。"""
    data=path.read_bytes()
    if len(data)!=count*4:raise ValueError('Half dot capture size '+str(path))
    a=array.array('I');a.frombytes(data);return list(a)


def audit(root):
    root=Path(root)
    if sys.byteorder!='little' or array.array('I').itemsize!=4:raise ValueError('Half dot little endian U32 required')
    manifest=json.loads((root/'manifest.json').read_text(),object_pairs_hook=unique)
    expected={'profile':PROFILE,'cases':24,'rows':67,'whole_model_acceptance':False}
    if manifest!=expected or type(manifest['cases']) is not int or type(manifest['rows']) is not int or manifest['whole_model_acceptance'] is not False:raise ValueError('Half dot exact scope/types')
    if {p.name for p in root.iterdir()}!={'manifest.json',*map(str,range(24))}:raise ValueError('Half dot capture inventory')
    seed=104729
    def next_word():
        nonlocal seed
        seed=(seed*1664525+1013904223)&0xffffffff
        return (seed&0x807fffff)|((110+((seed>>24)%16))<<23)
    for index,width in enumerate(WIDTHS):
        folder=root/str(index)
        if {p.name for p in folder.iterdir()}!={'matrix.f32','vector.f32','cpu.f32','gpu.f32'}:raise ValueError('Half dot case inventory')
        a=words(folder/'matrix.f32',67*width);b=words(folder/'vector.f32',width)
        expected_a=[next_word() for _ in a];expected_b=[next_word() for _ in b]
        expected_a[0]=0x80000000;expected_b[0]=0x33800000
        if width>1:expected_a[1]=0xb3800000;expected_b[1]=0x3f000000
        if a!=expected_a or b!=expected_b:raise ValueError('Half dot regenerated complete inputs')
        reference=[dot(a[r*width:(r+1)*width],b) for r in range(67)]
        if reference!=words(folder/'cpu.f32',67) or reference!=words(folder/'gpu.f32',67):raise ValueError('Half dot complete integer output bits at width '+str(width))
    return {'status':'HALF_DOT_ALL_INPUTS_AND_OUTPUTS_INTEGER_EXACT_VERIFIED','cases':24,'complete_output_words':1608,
            'qwen_head_dim256_included':True,'context4096_included':True,'whole_model_acceptance':False,'complete_f16_attention':False}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);a=p.parse_args()
    print(json.dumps(audit(a.root),indent=2))
