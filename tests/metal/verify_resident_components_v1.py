#!/usr/bin/env python3
"""独立验证Q8全有限F16×I8原始位，以及argmax完整固定输入/IEEE顺序/最小并列编号。"""
import argparse,hashlib,json,struct,sys
from pathlib import Path
from functools import cache

def need(c,m):
    if not c:raise ValueError(m)
def unique(pairs):
    out={}
    for k,v in pairs:need(k not in out,'duplicate JSON key');out[k]=v
    return out

def q8_word(h,code):
    signed=code-256 if code>=128 else code;exponent=(h>>10)&31;mantissa=(h&1023)|(1024 if exponent else 0);need(exponent!=31,'nonfinite half input');sign=((h>>15)^(signed<0))<<31;mag=mantissa*abs(signed)
    if not mag:return sign
    power=exponent-25 if exponent else -24;top=mag.bit_length()-1;return sign|((top+power+127)<<23)|((mag<<(23-top))&0x7fffff)
@cache
def half_expected(h):return struct.pack('<256I',*(q8_word(h,c) for c in range(256)))
@cache
def half_raw(h):return b''.join(struct.pack('<H',h)+bytes(range(b*32,(b+1)*32)) for b in range(8))

def q8_audit(root,model=None):
    root=Path(root);m=json.loads((root/'manifest.json').read_text(),object_pairs_hook=unique);rows=m.get('model_rows');expected_rows=[0,124160,248319,248045] if model else []
    need(isinstance(rows,list) and len(rows)==len(expected_rows),'Q8 real row inventory')
    base=None
    for item,row in zip(rows,expected_rows):
        need(set(item)=={'row','file_offset'} and type(item['row']) is int and item['row']==row and type(item['file_offset']) is int,'Q8 row descriptor type/value')
        offset=item['file_offset']-row*2176
        if base is None:base=offset
        need(offset==base and offset>0,'Q8 real tensor offset plan')
    expected={'schema':'embedding-q8-full-domain-v1','finite_half_scales':63488,'i8_codes':256,'output_values':16252928,'model_rows':rows,'gpu_nonfinite_status_injection':False,'whole_model_acceptance':False}
    need(json.dumps(m,sort_keys=True)==json.dumps(expected,sort_keys=True),'Q8 manifest schema/types/scope')
    names={'manifest.json','full-domain.q8_0','full-domain.f32'}|{f'model-row-{i}.{ext}' for i in expected_rows for ext in ('q8_0','f32')};need({p.name for p in root.iterdir()}==names,'Q8 exact file inventory')
    raw=(root/'full-domain.q8_0').read_bytes();out=(root/'full-domain.f32').read_bytes();need(len(raw)==63488*272 and len(out)==16252928*4,'Q8 full Cartesian length');i=0
    for h in range(65536):
        if h&0x7c00==0x7c00:continue
        need(raw[i*272:(i+1)*272]==half_raw(h),'Q8 fixed complete half/code input '+str(h));need(out[i*1024:(i+1)*1024]==half_expected(h),'Q8 exact independent integer output '+str(h));i+=1
    for item,row in zip(rows,expected_rows):
        raw=(root/f'model-row-{row}.q8_0').read_bytes();actual=(root/f'model-row-{row}.f32').read_bytes();need(len(raw)==2176 and len(actual)==8192,'Q8 real complete array shape')
        with Path(model).open('rb') as f:f.seek(item['file_offset']);need(f.read(2176)==raw,'Q8 original model encoded row bytes')
        expected=[]
        for at in range(0,len(raw),34):
            h=struct.unpack_from('<H',raw,at)[0];expected.extend(q8_word(h,c) for c in raw[at+2:at+34])
        need(actual==struct.pack('<2048I',*expected),'Q8 real row independent integer decode')
    return {'status':'Q8_EMBEDDING_COMPLETE_DOMAIN_AND_MODEL_ROWS_INTEGER_VERIFIED','full_domain_values':16252928,'finite_half_scales':63488,'signed_i8_codes':256,'model_rows':expected_rows,'files':len(names),'whole_model_acceptance':False,'files_sha256':{n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in sorted(names)}}

def float_bits(x):return struct.unpack('<I',struct.pack('<f',x))[0]
@cache
def argmax_plan():
    result=[];state=0x67193f25
    for n in (1,2,3,31,32,63,64,65,127,128,129,255,256,257,511,512,513,1023,1024,1025,248319,248320,248321):
        for pattern in range(7):
            words=[]
            for i in range(n):
                if pattern==0:w=float_bits(((i*137+n*29)%521-260)/16)
                elif pattern==1:w=0x80000000 if i%2 else 0
                elif pattern==2:w=0x80000001+i%127
                elif pattern==3:
                    while True:
                        state=(state*1664525+1013904223)&0xffffffff
                        if state&0x7f800000!=0x7f800000:break
                    w=state
                elif pattern==4:w=0xbf800000
                elif pattern==5:w=0x80800000 if i%2 else 0x80000001
                else:w=0x3f800000
                words.append(w)
            if pattern==4:words[0]=words[n//2]=words[-1]=0x007fffff
            if pattern==5:words[-1]=1
            best=0;rank=None
            for i,w in enumerate(words):
                key=0x80000000 if not w&0x7fffffff else (~w)&0xffffffff if w>>31 else w|0x80000000
                if rank is None or key>rank:rank=key;best=i
            result.append((struct.pack('<'+'I'*n,*words),best))
    return tuple(result)

def argmax_audit(root):
    root=Path(root);m=json.loads((root/'manifest.json').read_text(),object_pairs_hook=unique);plan=argmax_plan();old=m.get('missing_entry_libraries');need(type(old) is int and old==3,'Argmax missing both/tiles/final fixture coverage')
    rows=[{'index':i,'size':len(raw)//4,'id':id} for i,(raw,id) in enumerate(plan)];expected={'schema':'argmax-f32-bits-v1','cases':rows,'missing_entry_libraries':3,'nonfinite_gpu_status_injection':False,'whole_model_acceptance':False};need(json.dumps(m,sort_keys=True)==json.dumps(expected,sort_keys=True),'Argmax exact manifest/results/types')
    names={'manifest.json'}|{f'case-{i}.f32' for i in range(len(plan))};need({p.name for p in root.iterdir()}==names,'Argmax complete inventory')
    for i,(raw,_) in enumerate(plan):need((root/f'case-{i}.f32').read_bytes()==raw,'Argmax independently reconstructed raw input '+str(i))
    return {'status':'ARGMAX_COMPLETE_INPUTS_IEEE_BITS_AND_FIRST_TIE_ID_VERIFIED','cases':len(plan),'input_values':sum(len(r)//4 for r,_ in plan),'missing_entry_libraries':3,'whole_model_acceptance':False,'files_sha256':{n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in sorted(names)}}
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['q8','argmax']);p.add_argument('capture',type=Path);p.add_argument('--model',type=Path);a=p.parse_args();print(json.dumps(q8_audit(a.capture,a.model) if a.mode=='q8' else argmax_audit(a.capture),indent=2))
