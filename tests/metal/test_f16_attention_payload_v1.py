#!/usr/bin/env python3
"""固定舍入/向量exp边界及完整采集篡改，防止CPU与GPU共同错误自证。"""
import argparse
import json
from pathlib import Path
import shutil
import tempfile
from verify_f16_attention_payload_v1 import audit,dot_half,softmax,vector_exp,ratio53


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);a=p.parse_args()
    assert dot_half([0x3c00]*256,[0x3c00]*256)==0x43800000
    assert dot_half([0x8000]*256,[0x3c00]*256)==0
    assert softmax([0])==[0x3f800000]
    assert softmax([0]*2)==[0x3f000000]*2
    assert softmax([0]*4)==[0x3e800000]*4
    assert softmax([0]*4096)==[0x39800000]*4096
    assert vector_exp(0)==0x3f800000 and vector_exp(0x80000000)==0x3f800000
    assert vector_exp(0xc3800000)==0 and vector_exp(0xc3808000)==0
    assert ratio53(1,1)==(1<<52,-52,0)
    assert ratio53(1,4096)==(1<<52,-64,0)
    positive=audit(a.root)
    cases=('together-output','together-probability','input','kv','last-gpu','scope','type','extra','missing','truncated','duplicate-key')
    with tempfile.TemporaryDirectory(prefix='f16-attention-payload-') as tmp:
        root=Path(tmp)/'copy';shutil.copytree(a.root,root)
        for case in cases:
            restore={}
            def write(path,raw):
                path=root/path;restore[path]=path.read_bytes() if path.exists() else None
                if raw is None:path.unlink()
                else:path.write_bytes(raw)
            def flip(path,last=False):
                raw=bytearray((root/path).read_bytes());raw[-1 if last else 0]^=1;write(path,raw)
            if case=='together-output':flip('0/cpu-output.f32');flip('0/gpu-output.f32')
            elif case=='together-probability':flip('0/cpu-probabilities.f32');flip('0/gpu-probabilities.f32')
            elif case=='input':flip('0/query.f32')
            elif case=='kv':flip('0/keys.f16')
            elif case=='last-gpu':flip('23/gpu-output.f32',True)
            elif case in ('scope','type'):
                m=json.loads((root/'manifest.json').read_text())
                if case=='scope':m['whole_model_acceptance']=True
                else:m['query_heads']=4.0
                write('manifest.json',json.dumps(m).encode())
            elif case=='extra':write('extra',b'')
            elif case=='missing':write('0/values.f16',None)
            elif case=='truncated':write('0/gpu-output.f32',b'')
            else:write('manifest.json',(root/'manifest.json').read_bytes().rstrip()[:-1]+b',"cases":24}')
            try:audit(root)
            except (ValueError,FileNotFoundError):pass
            else:raise ValueError('F16 attention mutation accepted: '+case)
            for path,raw in restore.items():
                if raw is None:path.unlink()
                else:path.write_bytes(raw)
    print(json.dumps({'fixed_integer_checks':12,'all_eleven_negative_rejected':True,'positive':positive},indent=2))


if __name__=='__main__':main()
