#!/usr/bin/env python3
"""以独立整数IEEE算法重建输入、F16 QK/PV、ARM向量exp和F64 softmax，核对完整输出。"""
import argparse
import array
import json
from pathlib import Path
import sys
from verify_half_fma_payload_v1 import unique,half32,expand,fused,pack32
from verify_half_dot_payload_v1 import parts32,combine
from verify_conv_payload_v1 import bits,integer,add,multiply
from verify_gdn_cache_payload_v1 import fma

LENGTHS=(1,2,3,4,13,31,32,33,127,128,129,255,256,257,383,511,512,513,1023,1024,2047,2048,4095,4096)
PROFILE='msl400-arm-f16-d256-vector-exp-f64-softmax-v1'
FILES={'query.f32','keys.f32','values.f32','cpu-output.f32','cpu-probabilities.f32','cpu-scores.f32',
       'gpu-output.f32','gpu-probabilities.f32','gpu-scores.f32','keys.f16','values.f16'}
C=lambda s:bits(float.fromhex(s))


def dot_half(a,b):
    """仅使用整数F16融合与固定归约，调用方传等长整32倍数的F16位。"""
    if len(a)!=len(b) or len(a)%32:raise ValueError('F16 attention dot geometry')
    lanes=[0]*32
    for i in range(0,len(a),32):
        for j in range(32):lanes[j]=fused(a[i+j],b[i+j],lanes[j])[0]
    for j in range(8):
        lanes[j]=fused(lanes[j],0x3c00,lanes[j+16])[0]
        lanes[j+8]=fused(lanes[j+8],0x3c00,lanes[j+24])[0]
        lanes[j]=fused(lanes[j],0x3c00,lanes[j+8])[0]
    sums=[add(expand(lanes[j]),expand(lanes[j+4])) for j in range(4)]
    return add(add(sums[0],sums[1]),add(sums[2],sums[3]))


def vector_exp(x):
    """整数复现固定ARM向量exp；常数取自公开的固定二进制系数身份。"""
    if integer(x)>integer(bits(256)):return 0x7f800000
    if integer(x)<integer(bits(-256)):return 0
    rounded=fma(x,C('0x1.715476p+0'),C('0x1.8p23'))
    n=add(rounded,C('-0x1.8p23'))
    r=fma(n^0x80000000,C('0x1.7f7d1cp-20'),fma(n^0x80000000,C('0x1.62e4p-1'),x))
    square=multiply(r,r)
    high=fma(C('0x1.0e4020p-7'),r,C('0x1.573e2ep-5'))
    low=fma(C('0x1.555e66p-3'),r,C('0x1.fffdb6p-2'))
    polynomial=fma(fma(high,square,low),square,multiply(C('0x1.ffffecp-1'),r))
    exponent=(rounded<<23)&0xffffffff
    if integer(n&0x7fffffff)<=integer(bits(126)):
        scale=(exponent+0x3f800000)&0xffffffff
        return fma(polynomial,scale,scale)
    correction=0x82000000 if integer(n)<=0 else 0
    outer=(correction+0x7f000000)&0xffffffff
    if integer(n&0x7fffffff)>integer(bits(192)):return multiply(outer,outer)
    inner=(exponent-correction)&0xffffffff
    return multiply(fma(inner,polynomial,inner),outer)


def ratio53(n,d):
    """正有理数直接向正常binary64最近偶数舍入，不使用宿主浮点除法。"""
    e=n.bit_length()-d.bit_length()
    if (n < (d<<e)) if e>=0 else ((n<<-e)<d):e-=1
    shift=52-e
    numerator,denominator=(n<<shift,d) if shift>=0 else (n,d<<-shift)
    q,r=divmod(numerator,denominator);q+=int(2*r>denominator or (2*r==denominator and q&1))
    return q,e-52,0


def softmax(scores):
    """固定四项F32分组总和、逐组F64舍入、F64倒数后F32概率。"""
    maximum=max(scores,key=integer);exps=[vector_exp(add(x,maximum^0x80000000)) for x in scores]
    padded=(len(scores)+255)//256*256;total=(0,0,0)
    for i in range(0,padded,4):
        g=[exps[t] if t<len(scores) else 0 for t in range(i,i+4)]
        word=add(add(g[0],g[1]),add(g[2],g[3]));total=combine(total,parts32(word),53)
    m,e,_=total
    if m<=0:raise ValueError('F16 attention positive softmax denominator')
    inv=ratio53(1,m<<e) if e>=0 else ratio53(1<<-e,m)
    n,u,s=inv;inverse=pack32(s,n,u)
    return [multiply(x,inverse) for x in exps]


def words(path,count,code='I'):
    """读取完整小端原始位，拒绝截断及额外字节。"""
    data=path.read_bytes();a=array.array(code)
    if len(data)!=count*a.itemsize:raise ValueError('F16 attention size '+str(path))
    a.frombytes(data);return list(a)


def audit(root):
    root=Path(root)
    if sys.byteorder!='little' or array.array('I').itemsize!=4 or array.array('H').itemsize!=2:raise ValueError('F16 attention little endian host required')
    m=json.loads((root/'manifest.json').read_text(),object_pairs_hook=unique)
    expected={'profile':PROFILE,'cases':24,'query_heads':4,'kv_heads':2,'whole_model_acceptance':False}
    if m!=expected or any(type(m[k]) is not int for k in ('cases','query_heads','kv_heads')) or m['whole_model_acceptance'] is not False:raise ValueError('F16 attention manifest types/scope')
    if root.is_symlink() or any(p.is_symlink() for p in root.rglob('*')):raise ValueError('F16 attention symlink rejected')
    if {p.name for p in root.iterdir()}!={'manifest.json',*map(str,range(24))}:raise ValueError('F16 attention root inventory')
    all_scores=all_probabilities=all_outputs=all_kv=0
    for index,count in enumerate(LENGTHS):
        folder=root/str(index)
        if {p.name for p in folder.iterdir()}!=FILES:raise ValueError('F16 attention case inventory')
        q=words(folder/'query.f32',1024);k=words(folder/'keys.f32',count*512);v=words(folder/'values.f32',count*512)
        seed=7919+count*17
        def generated(n):
            nonlocal seed
            out=[]
            for _ in range(n):
                seed=(seed*1664525+1013904223)&0xffffffff
                out.append((seed&0x807fffff)|((120+((seed>>24)%7))<<23))
            return out
        eq=generated(1024);ek=generated(count*512);ev=generated(count*512);eq[0]=0x80000000;ek[0]=0xb3800000;ev[0]=0x33800000
        if q!=eq or k!=ek or v!=ev:raise ValueError('F16 attention complete generated inputs')
        q=list(map(half32,q));k=list(map(half32,k));v=list(map(half32,v));scores=[];probabilities=[];output=[]
        if words(folder/'keys.f16',count*512,'H')!=k or words(folder/'values.f16',count*512,'H')!=v:raise ValueError('F16 attention raw complete KV bits')
        padded=(count+255)//256*256
        for h in range(4):
            head=q[h*256:(h+1)*256];kv=h//2
            score=[multiply(dot_half(head,k[(t*2+kv)*256:(t*2+kv+1)*256]),0x3d800000) for t in range(count)]
            probability=softmax(score);p=list(map(half32,probability))+[0]*(padded-count)
            values=[dot_half(p,[v[(t*2+kv)*256+d] for t in range(count)]+[0]*(padded-count)) for d in range(256)]
            scores.extend(score);probabilities.extend(probability);output.extend(values)
        for suffix,reference in (('scores',scores),('probabilities',probabilities),('output',output)):
            for prefix in ('cpu','gpu'):
                if words(folder/f'{prefix}-{suffix}.f32',len(reference))!=reference:raise ValueError(f'F16 attention integer {prefix} {suffix} at count{count}')
        all_scores+=len(scores);all_probabilities+=len(probabilities);all_outputs+=len(output);all_kv+=2*len(k)
    return {'status':'F16_ATTENTION_ALL_STAGES_INTEGER_IEEE_EXACT_VERIFIED','cases':24,'complete_scores':all_scores,
            'complete_probabilities':all_probabilities,'complete_outputs':all_outputs,'complete_kv_f16_values':all_kv,
            'whole_model_acceptance':False,'qwen_model_integration':False,'performance_acceptance':False}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);a=p.parse_args();print(json.dumps(audit(a.root),indent=2))
