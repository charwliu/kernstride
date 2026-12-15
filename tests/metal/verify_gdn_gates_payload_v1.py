#!/usr/bin/env python3
"""完整输入重建、既定F64稳定公式局部界/传播区间及精确尾部检查；不要求CPU expf逐位相同。"""
import argparse
import json
import math
from pathlib import Path
import struct
from verify_conv_payload_v1 import bits,value,add,multiply,unique

EPS,TINY=2**-23,2**-149
LOG_SCALE,BETA_SCALE,EXP_SCALE=64,32,16  # 执行前固定，不从采集结果推导。
CASES=((1,1),(7,3),(129,32),(4096,2),(4096,16),(4096,16),(1,8),(4096,32))
PROFILE='msl400-range-exp-atanh19-gdn-gates-f32-v1'
MANIFEST={'schema':'metal-gdn-gates-capture-v1','profile':PROFILE,'cases':[list(c) for c in CASES],
          'dtype':'F32LE','output_source':'gpu-download','bounds_ulpscale':[64,32,16],
          'native_gpu_fp64':False,'qwen_model_integration':False}
TAIL=list(map(bits,(-104.,-103.,-100.,-80.,-32.,-20.,-16.635532,-0.,0.,16.635532,20.,32.,104.)))


def expected_input(case_id):
    t,h=CASES[case_id];n=t*h;seed=(case_id+1)*7919;alpha=[];logits=[]
    for _ in range(n):
        seed=(seed*1664525+1013904223)&0xffffffff;alpha.append(bits(((seed>>16)-32768)*2**-8))
        seed=(seed*1664525+1013904223)&0xffffffff;logits.append(bits(((seed>>16)-32768)*2**-8))
    bias=[bits((i%7-3)*.25) for i in range(h)];a=[bits(-(i%4+1)*.25) for i in range(h)]
    if case_id==0:alpha=[0];logits=[0];bias=[0];a=[bits(-1.)]
    if case_id in (4,5):
        if case_id==4:domain=[w<<16 for w in range(65536) if w&0x7f80!=0x7f80]
        else:domain=[bits(struct.unpack('<e',struct.pack('<H',w))[0]) for w in range(65536) if w&0x7c00!=0x7c00]
        m=len(domain);alpha=[domain[i] if i<m else TAIL[(i-m)%len(TAIL)] for i in range(n)]
        logits=[domain[m-1-i] if i<m else TAIL[(i-m+3)%len(TAIL)] for i in range(n)]
        bias=[0]*h;a=[bits(-1. if case_id==4 else -.5)]*h
    if case_id==6:
        alpha=list(map(bits,(-104.,-103.,-100.,-80.,-20.,0.,-0.,-16.5)))
        logits=[0x7f7fffff,0xff7fffff,0,0x80000000,*map(bits,(-104.,-103.,20.,-20.))]
        bias=[0]*h;a=[0xff7fffff]*h;a[5]=0x80000001;a[6]=bits(-1.)
    if case_id==7:
        for i in range(n):
            while True:
                seed=(seed*1664525+1013904223)&0xffffffff
                if seed&0x7f800000!=0x7f800000:break
            alpha[i]=seed
            while True:
                seed=(seed*1664525+1013904223)&0xffffffff
                if seed&0x7f800000!=0x7f800000:break
            logits[i]=seed
        bias=[0]*h;a=[bits(-.125)]*h
    return {'alpha':alpha,'logits':logits,'bias':bias,'a':a}


def audit(root):
    root=Path(root);parts=('alpha','logits','bias','a','log','beta','decay')
    names={'manifest.json'}|{f'case{i}-{p}.f32' for i in range(len(CASES)) for p in parts}
    if root.is_symlink() or any(p.is_symlink() for p in root.rglob('*')):raise ValueError('Gates symlink')
    if {str(p.relative_to(root)) for p in root.rglob('*')}!=names:raise ValueError('Gates exact complete array inventory')
    m=json.loads((root/'manifest.json').read_text(),object_pairs_hook=unique)
    if json.dumps(m,sort_keys=True)!=json.dumps(MANIFEST,sort_keys=True):raise ValueError('Gates profile/shape/types/fixed bounds/scope')
    count=0;max_log=max_beta=max_decay=max_log_ratio=max_beta_ratio=max_exp_ratio=max_full_decay=0.;exact_regions=0
    for case_id,(tokens,heads) in enumerate(CASES):
        data={p:[x for x, in struct.iter_unpack('<I',(root/f'case{case_id}-{p}.f32').read_bytes())] for p in parts}
        expected=expected_input(case_id)
        if any(data[p]!=v for p,v in expected.items()):raise ValueError('Gates full input identity differs')
        if any(len(data[p])!=tokens*heads for p in ('log','beta','decay')):raise ValueError('Gates full output shape')
        for i in range(tokens*heads):
            head=i%heads;x=value(add(data['alpha'][i],data['bias'][head]));a=value(data['a'][head]);b=value(data['logits'][i])
            log,beta,decay=[value(data[p][i]) for p in ('log','beta','decay')]
            if not all(map(math.isfinite,(x,a,b,log,beta,decay))) or a>=0 or log>0 or not 0<=beta<=1 or not 0<=decay<=1:
                raise ValueError('Gates finite/domain')
            e=math.exp(-abs(x));sp=max(x,0.)+math.log1p(e);ideal_log=a*sp
            be=math.exp(-abs(b));ideal_beta=1/(1+be) if b>=0 else be/(1+be)
            log_bound=LOG_SCALE*EPS*abs(ideal_log)+LOG_SCALE*TINY*(abs(a)+abs(ideal_log)+1)
            beta_bound=BETA_SCALE*EPS*ideal_beta+BETA_SCALE*TINY
            ideal_exp=math.exp(log);exp_bound=EXP_SCALE*EPS*ideal_exp+EXP_SCALE*TINY*(abs(log)+1)
            le,be,de=abs(log-ideal_log),abs(beta-ideal_beta),abs(decay-ideal_exp)
            if le>log_bound or be>beta_bound or de>exp_bound:raise ValueError(f'Gates predetermined local bound case{case_id} index{i}')
            lower=math.exp(min(0.,ideal_log-log_bound));upper=math.exp(min(0.,ideal_log+log_bound))
            if not lower-exp_bound<=decay<=upper+exp_bound:raise ValueError('Gates propagated decay interval')
            if x>=32:
                if data['log'][i]!=multiply(data['a'][head],add(data['alpha'][i],data['bias'][head])):raise ValueError('Gates exact positive softplus tail')
                exact_regions+=1
            if x<=-104:
                if data['log'][i]!=0x80000000:raise ValueError('Gates exact negative softplus tail')
                exact_regions+=1
            if b==0 and data['beta'][i]!=0x3f000000:raise ValueError('Gates exact zero sigmoid')
            if b>=104 and data['beta'][i]!=0x3f800000:raise ValueError('Gates exact positive sigmoid tail')
            if b<=-104 and data['beta'][i]!=0:raise ValueError('Gates exact negative sigmoid tail')
            if log==0 and data['decay'][i]!=0x3f800000:raise ValueError('Gates exact exp zero')
            if log<=-104 and data['decay'][i]!=0:raise ValueError('Gates exact exp tail')
            max_log=max(max_log,le);max_beta=max(max_beta,be);max_decay=max(max_decay,de)
            max_log_ratio=max(max_log_ratio,le/log_bound);max_beta_ratio=max(max_beta_ratio,be/beta_bound);max_exp_ratio=max(max_exp_ratio,de/exp_bound)
            max_full_decay=max(max_full_decay,abs(decay-math.exp(ideal_log)))
        count+=tokens*heads
    return {'status':'METAL_GDN_GATES_COMPLETE_F64_FIXED_LOCAL_BOUNDS_VERIFIED','cases':len(CASES),
            'complete_log_beta_decay_values_checked':count*3,'gate_rows_checked':count,
            'ordered_finite_bf16_domain':65280,'ordered_finite_f16_domain':63488,'exact_softplus_tail_checks':exact_regions,
            'fixed_bounds_ulpscale':[LOG_SCALE,BETA_SCALE,EXP_SCALE],
            'maximum_log_absolute_error':max_log,'maximum_beta_absolute_error':max_beta,'maximum_exp_of_actual_log_absolute_error':max_decay,
            'maximum_log_error_over_bound':max_log_ratio,'maximum_beta_error_over_bound':max_beta_ratio,'maximum_exp_error_over_bound':max_exp_ratio,
            'maximum_decay_error_vs_ideal_full_log_diagnostic':max_full_decay,
            'cpu_stable_or_arm_vector_bitwise_compatibility':False,'native_gpu_fp64':False,
            'fixture_is_deterministic_synthetic':True,'external_framework_reference':False,
            'qwen_model_integration':False,'performance_acceptance':False}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path)
    print(json.dumps(audit(p.parse_args().root),indent=2))
