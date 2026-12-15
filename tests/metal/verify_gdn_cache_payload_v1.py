#!/usr/bin/env python3
"""独立整数重建两词元GDN全部状态、输出和reset重放，精确区域不借用GPU中间值。"""
import argparse
import json
from pathlib import Path
import struct
from functools import lru_cache
from verify_conv_payload_v1 import bits, integer, rounded, multiply, add, unique
from verify_gdn_norm_payload_v1 import normal as l2_normal
from verify_head_norm_payload_v1 import normal as rms_normal, EPS

SNAPSHOTS = ('initial0','prepared0','committed1','committed2','reset0','replayed1')
MANIFEST = {'schema':'metal-gdn-cache-capture-v1','key_heads':1,'value_heads':2,'capacity':2,
            'positions':[0,0,1,2,0,1],'dtype':'F32LE','output_source':'gpu-download',
            'protocol':'prepare-commit-new-identity-reset-v1','qwen_model_integration':False}


def fma(a,b,c):
    """一次精确乘加再舍入；零结果按nearest-even和零操作数符号处理。"""
    product = integer(a)*integer(b)
    total = product+(integer(c) << 149)
    negzero = not product and not integer(c) and bool((a^b) & c & 0x80000000)
    return rounded(total,-298,negzero)


def dot(a,b):
    lanes = [0]*16
    for i,(x,y) in enumerate(zip(a,b,strict=True)): lanes[i%16] = fma(x,y,lanes[i%16])
    partial = [add(add(lanes[j],lanes[j+8]),add(lanes[j+4],lanes[j+12])) for j in range(4)]
    return add(add(partial[0],partial[1]),add(partial[2],partial[3]))


def step(token,history,state):
    """独立方程；alpha=-104使decay=1，beta_logits=0使beta=.5，SiLU正尾部为恒等。"""
    x = [bits(32+16*((i+token)%3)) for i in range(512)]
    activated = [add(history[i*3+2],x[i]) for i in range(512)]
    new_history = [y for i in range(512) for y in (history[i*3+1],history[i*3+2],x[i])]
    q = l2_normal(activated[:128],EPS,1)
    k = l2_normal(activated[128:256],EPS,1)
    new_state,values = [],[]
    for row in range(256):
        old = [multiply(s,bits(1)) for s in state[row*128:(row+1)*128]]
        residual = add(activated[256+row], dot(old,k)^0x80000000)
        update = multiply(residual,bits(.5))
        current = [fma(ki,update,si) for ki,si in zip(k,old,strict=True)]
        new_state.extend(current)
        values.append(multiply(dot(current,q),0x3db504f3))
    gain = [bits((i%7+1)*.125) for i in range(128)]
    normalized = rms_normal(values[:128],gain,EPS,1)+rms_normal(values[128:],gain,EPS,1)
    output = [multiply(v,bits(32+16*(i%3))) for i,v in enumerate(normalized)]
    return new_history,new_state,output


@lru_cache(maxsize=1)
def expected():
    """缓存固定独立参考，多个故障注入无需重复构造；返回值只读使用。"""
    h0,s0 = [0]*1536,[0]*32768
    h1,s1,o0 = step(0,h0,s0)
    h2,s2,o1 = step(1,h1,s1)
    data = {}
    for name,(h,s) in zip(SNAPSHOTS,((h0,s0),(h0,s0),(h1,s1),(h2,s2),(h0,s0),(h1,s1)),strict=True):
        data[name+'-conv.f32'] = h
        data[name+'-state.f32'] = s
    data.update({'output0.f32':o0,'output1.f32':o1,'output-replay.f32':o0,'projection0.f32':[o0[0],o0[-1]]})
    return data


def audit(root):
    root = Path(root);want = expected()
    if root.is_symlink() or any(p.is_symlink() for p in root.rglob('*')): raise ValueError('GDN cache symlink')
    if {str(p.relative_to(root)) for p in root.rglob('*')} != set(want)|{'manifest.json'}: raise ValueError('GDN cache exact inventory')
    manifest = json.loads((root/'manifest.json').read_text(),object_pairs_hook=unique)
    if json.dumps(manifest,sort_keys=True) != json.dumps(MANIFEST,sort_keys=True): raise ValueError('GDN cache exact manifest/types/scope')
    for name,words in want.items():
        actual = [x for x, in struct.iter_unpack('<I',(root/name).read_bytes())]
        if actual != words: raise ValueError('GDN cache complete integer bits: '+name)
    return {'status':'METAL_GDN_CACHE_COMPLETE_INTEGER_BITS_VERIFIED','complete_snapshots':6,
            'complete_convolution_values_bitwise_equal':6*1536,'complete_recurrent_values_bitwise_equal':6*32768,
            'complete_output_values_bitwise_equal':3*256,'projection_values_bitwise_equal':2,
            'oracle':'integer F32 separate conv, ARM16 FMA recurrence, QK L2, head RMS and Z gate',
            'transcendental_region':'exact synthetic tails: SiLU x>=32; alpha=-104 decay=1; beta_logits=0 beta=.5',
            'fixture_is_deterministic_synthetic':True,'external_framework_reference':False,
            'qwen_model_integration':False,'whole_model_acceptance':False,'performance_acceptance':False}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path)
    print(json.dumps(audit(p.parse_args().root),indent=2))
