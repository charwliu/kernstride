#!/usr/bin/env python3
"""独立重建Qwen输入，以80位十进制softmax界、整数舍入和独立LLVM23排序核验采集。"""
import argparse
from decimal import Decimal, localcontext
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
import tempfile

PROFILE='msl400-qwen-arm-vector-llvm23-argsort-v1'

def need(ok,text):
    if not ok: raise ValueError(text)

def unique(pairs):
    out={}
    for key,value in pairs:
        need(key not in out,'duplicate JSON key '+key);out[key]=value
    return out

def load(path): return json.loads(Path(path).read_text(),object_pairs_hook=unique)
def bits(x): return struct.unpack('<I',struct.pack('<f',x))[0]
def value(w): return struct.unpack('<f',struct.pack('<I',w))[0]
def words(raw):
    need(len(raw)%4==0,'partial F32 word');return list(struct.unpack('<'+'I'*(len(raw)//4),raw))
def pack(v): return struct.pack('<'+'I'*len(v),*v)

def planned():
    """计划只来自固定协议，不使用待审计输出构造输入。"""
    rows=[]
    def add(label,vals):
        w=[bits(x) for x in vals];n=len(w)
        for k in sorted({1,min(8,n),n}): rows.append((label,w,k))
    for n in range(1,257):add(f'all-width-{n}',[((i*137+n*29)%521-260)/16 for i in range(n)])
    for n in (1,2,3,4,5,7,8,9,22,23,24,25,26,63,64,65,126,127,128,129,130,254,255,256):
        even=n-n%4;killer=[]
        for i in range(1,even//2+1,2):killer.extend((i,even//2+i))
        killer.extend(range(2,even+1,2));killer.extend(range(even+1,n+1))
        for pattern in range(9):
            v=[]
            for i in range(n):
                v.append((0,(i%3)-1,i/16,-float(i)/16,min(i,n-1-i)/16,killer[i]/16,
                          -0.0 if i%2 else 0.0,value((1,0x80000001,0x007fffff,0x807fffff)[i%4]),((i*17)%5)/8)[pattern])
            add(f'boundary-{n}-pattern-{pattern}',v)
        edge=(0,-0.0,-80,-87.33654475,-103,-103.972076416015625,-104,-value(0x7f7fffff),value(0x7f7fffff),2.0**-149,-2.0**-149,-16)
        for shift in range(4):add(f'edge-{n}-shift-{shift}',[edge[(i+shift)%len(edge)] for i in range(n)])
        tail=(0,-80,-87.33654475,-103,-103.972076416015625,-104,-16,-0.0)
        add(f'exp-tail-{n}',[tail[i%len(tail)] for i in range(n)])
    state=0x971d2ba3
    for iteration in range(96):
        v=[];n=1+iteration*73%256
        while len(v)<n:
            state=(state*1664525+1013904223)&0xffffffff;x=value(state)
            if math.isfinite(x):v.append(x)
        add(f'random-{iteration}',v)
    return rows

def rational(word,p=24,ebits=8):
    fraction_bits=p-1;exponent=(word>>fraction_bits)&((1<<ebits)-1);fraction=word&((1<<fraction_bits)-1)
    need(exponent!=(1<<ebits)-1,'nonfinite IEEE word')
    mantissa=fraction if exponent==0 else fraction|(1<<fraction_bits)
    power=1-((1<<(ebits-1))-1)-fraction_bits if exponent==0 else exponent-((1<<(ebits-1))-1)-fraction_bits
    v=Fraction(mantissa<<power,1) if power>=0 else Fraction(mantissa,1<<-power)
    return -v if word>>(fraction_bits+ebits) else v

def rounded(v,p=24,ebits=8,negative_zero=False):
    """任意精度有理数到IEEE最近偶数，支持F32/F64及次正规。"""
    v=Fraction(v);sign=int(v<0 or (not v and negative_zero))<<(p+ebits-1);v=abs(v)
    if not v:return sign
    numerator,denominator=v.numerator,v.denominator
    e=numerator.bit_length()-denominator.bit_length()
    if (numerator<(denominator<<e) if e>=0 else (numerator<<-e)<denominator):e-=1
    bias=(1<<(ebits-1))-1;quantum=max(e-(p-1),1-bias-(p-1))
    num,den=(numerator,denominator<<quantum) if quantum>=0 else (numerator<<-quantum,denominator)
    q,r=divmod(num,den);q+=r*2>den or (r*2==den and q%2)
    if q>=1<<p:q>>=1;quantum+=1
    if q<1<<(p-1):return sign|q
    exponent=quantum+(p-1)+bias
    if exponent>=(1<<ebits)-1:return sign|(((1<<ebits)-1)<<(p-1))
    return sign|(exponent<<(p-1))|(q&((1<<(p-1))-1))

def weights_exact(probabilities,ids):
    total=Fraction(0)
    for i in ids:total=rational(rounded(total+rational(probabilities[i]),53,11),53,11)
    denominator=rational(rounded(total))
    need(denominator>0,'selected denominator zero')
    return [rounded(rational(probabilities[i])/denominator) for i in ids]


def bounds(logits,probabilities):
    """与engine无链接的80位十进制数学softmax；固定保守组件界而非逐位exp oracle。"""
    with localcontext() as ctx:
        ctx.prec=80
        need(all(math.isfinite(value(w)) for w in probabilities),'nonfinite probability')
        x=[Decimal.from_float(value(w)) for w in logits];m=max(x);d=[v-m for v in x]
        exponent=[v.exp() if v>=-1000 else Decimal(0) for v in d]
        total=sum(exponent);eps=Decimal(2)**-23;u=eps/2;tiny=Decimal(2)**-149
        errors=[32*eps*(1+abs(v))*e+16*tiny for v,e in zip(d,exponent)]
        # 界覆盖F32四项配对归约，并保守容纳全部顺序F32加法，F64累加不扩大此界。
        steps=Decimal(len(x)-1);gamma=steps*u/(1-steps*u)
        err=sum(errors)+gamma*(total+sum(errors))+steps*tiny
        need(total>err,'independent softmax bound denominator')
        largest=Decimal(0);limits=[];actual_sum=Decimal(0)
        for word,e,delta in zip(probabilities,exponent,errors):
            actual=Decimal.from_float(value(word));ideal=e/total
            limit=(1+u)*(delta+ideal*err)/(total-err)+u*ideal+tiny
            need(0<=actual<=1 and word>>31==0,'probability range/sign')
            difference=abs(actual-ideal);need(difference<=limit,'independent high precision softmax bound')
            largest=max(largest,difference);limits.append(limit);actual_sum+=actual
        need(abs(actual_sum-1)<=sum(limits)+Decimal(2)**-72,'independent probability sum bound')
        return float(largest)

SCALE=[bits(x) for x in (0,-0.0,2.0**-149,-2.0**-149,2.0**-126,-2.0**-126,1,-1,2,-2,.25,-.25,128,-128,.125,.5,4)]

def audit(root,sort_oracle):
    """完整输入/输出清单、独立排序、数值界及权重/缩放精确位。"""
    root=Path(root);oracle=Path(sort_oracle).resolve()
    need({p.name for p in root.iterdir()}=={'cases.bin','manifest.json'},'exact capture file inventory')
    manifest=load(root/'manifest.json');plan=planned();tie=manifest.get('tie_discriminators')
    need(type(tie) is int and tie>0,'missing arithmetic/tie discriminator')
    expected={'schema':'qwen-routing-capture-v1','profile':PROFILE,'cases':len(plan),'tie_discriminators':tie,'whole_model_acceptance':False,'performance_acceptance':False}
    need(json.dumps(manifest,sort_keys=True)==json.dumps(expected,sort_keys=True),'manifest schema/types/scope')
    raw=(root/'cases.bin').read_bytes();need(raw[:8]==b'QWROUT01','capture magic');offset=8;rows=[];maximum=0
    def read(n):
        nonlocal offset
        chunk=raw[offset:offset+n];need(len(chunk)==n,'truncated capture');offset+=n;return chunk
    for index,(label,logits,k) in enumerate(plan):
        n=len(logits);header=struct.unpack('<4I',read(16));need(header==(n,k,k-1,17),f'case header {index}')
        need(read(4*n)==pack(logits),f'complete independent input plan {index} {label}')
        p=words(read(4*n));w=words(read(4*k));ids=words(read(4*k));scale_in=words(read(68));scale_out=words(read(68))
        need(len(set(ids))==k and all(i<n for i in ids),'invalid/duplicate expert ID')
        try:
            maximum=max(maximum,bounds(logits,p));need(w==weights_exact(p,ids),'selected F64/F32 exact weight bits')
            need(scale_in==SCALE,'scale input bits')
            expected_scale=[rounded(rational(x)*rational(w[k-1]),negative_zero=bool((x^w[k-1])>>31)) for x in SCALE]
            need(scale_out==expected_scale,'resident weight integer product/signed zero')
        except ValueError as e:raise ValueError(f'case {index} {label} n={n} k={k}: {e}') from e
        rows.append((p,ids,k))
    need(offset==len(raw),'trailing capture bytes')
    with tempfile.TemporaryDirectory(prefix='muser-qwen-routing-sort-') as temporary:
        request=Path(temporary)/'request.bin';response=Path(temporary)/'response.bin'
        request.write_bytes(b'QWSORT01'+struct.pack('<I',len(rows))+b''.join(struct.pack('<I',len(p))+pack(p) for p,_,_ in rows))
        run=subprocess.run([str(oracle),str(request),str(response)],capture_output=True,text=True)
        need(run.returncode==0,'standalone sort oracle failed: '+run.stderr)
        need(run.stderr.count('sort-oracle runtime=')==3 and '/opt/llvm/23.1.5/' in run.stderr,'sort oracle runtime binding')
        data=response.read_bytes();need(data[:12]==b'QWSORT01'+struct.pack('<I',len(rows)),'sort oracle response protocol');cursor=12;discriminators=0
        for index,(p,ids,k) in enumerate(rows):
            n=struct.unpack_from('<I',data,cursor)[0];cursor+=4;need(n==len(p),'sort oracle width')
            order=words(data[cursor:cursor+n*4]);cursor+=n*4
            need(len(order)==n and set(order)==set(range(n)),'sort oracle complete permutation')
            need(all(p[order[i]]>=p[order[i+1]] for i in range(n-1)),'sort oracle descending invariant')
            need(ids==order[:k],f'LLVM23 full-sort tie order case {index}')
            discriminators+=ids!=sorted(range(n),key=lambda i:(-p[i],i))[:k]
        need(cursor==len(data),'sort oracle trailing bytes');need(discriminators==tie,'exact ID tie discriminator count')
    return {'status':'QWEN_ROUTING_INDEPENDENT_NUMERICAL_AND_LLVM23_SORT_VERIFIED','profile':PROFILE,'cases':len(plan),
            'probability_values':sum(len(p) for p,_,_ in rows),'selected_weights':sum(k for _,_,k in rows),'scale_values':17*len(rows),
            'tie_discriminators':tie,'maximum_high_precision_softmax_absolute_error':maximum,
            'independent_probability_bit_oracle':False,'independent_probability_numerical_bound':True,'exact_integer_weight_scale_oracle':True,
            'sort_oracle_sha256':hashlib.sha256(oracle.read_bytes()).hexdigest(),'capture_sha256':hashlib.sha256(raw).hexdigest(),
            'whole_model_acceptance':False,'performance_acceptance':False,'full_gpu_tensor_graph':False}

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('capture',type=Path);parser.add_argument('--sort-oracle',required=True,type=Path)
    args=parser.parse_args();print(json.dumps(audit(args.capture,args.sort_oracle),indent=2))
