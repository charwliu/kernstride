#!/usr/bin/env python3
"""保留Qwen原采集；独立副本篡改输入/输出/并列顺序/清单必须拒绝。"""
import argparse
import json
from pathlib import Path
import shutil
import struct
import tempfile
from verify_qwen_routing_payload_v1 import audit, planned

def verify(root,oracle):
    root=Path(root);positive=audit(root,oracle);rejected=[]
    with tempfile.TemporaryDirectory(prefix='muser-qwen-routing-negative-') as temporary:
        folder=Path(temporary)/'capture';shutil.copytree(root,folder)
        def reject(label,name,data):
            p=folder/name;original=p.read_bytes() if p.exists() else None
            try:
                if data is None:p.unlink()
                else:p.write_bytes(data)
                try:audit(folder,oracle)
                except (ValueError,TypeError,KeyError,OSError,struct.error):rejected.append(label)
                else:raise AssertionError('Qwen routing mutation accepted: '+label)
            finally:
                if original is None:p.unlink(missing_ok=True)
                else:p.write_bytes(original)
        raw=(folder/'cases.bin').read_bytes()
        def mutate(label,offset,data):reject(label,'cases.bin',raw[:offset]+data+raw[offset+len(data):])
        mutate('input-bit',24,bytes([raw[24]^1]))
        mutate('probability-math-error',28,struct.pack('<I',0x3f000000))
        mutate('probability-nan',28,struct.pack('<I',0x7fc00000))
        mutate('weight-bit',32,bytes([raw[32]^1]))
        mutate('invalid-id',36,struct.pack('<I',1))
        mutate('scale-input-bit',40,bytes([raw[40]^1]))
        mutate('scale-output-bit',108,bytes([raw[108]^1]))
        mutate('boolean-sized-header',8,struct.pack('<I',0))
        reject('truncated-array','cases.bin',raw[:-1]);reject('trailing-array','cases.bin',raw+b'\0\0\0\0')
        reject('missing-payload','cases.bin',None);reject('extra-file','extra.bin',b'')
        # 全相等24项完整topk：交换两个不同且合法ID，保持数值/权重不变，仅排序oracle能拒绝。
        offset=8
        for label,w,k in planned():
            n=len(w);ids_offset=offset+16+8*n+4*k
            if label=='boundary-24-pattern-0' and k==n:
                a,b=raw[ids_offset:ids_offset+4],raw[ids_offset+4:ids_offset+8]
                mutate('full-equal-tie-order',ids_offset,b+a);break
            offset+=16+8*n+8*k+136
        else:raise AssertionError('missing tie-order negative input')
        original=(folder/'manifest.json').read_text()
        for label,change in (
            ('wrong-profile',lambda m:m.update(profile='msl400-range-exp-sequential-f32-topk-id-v1')),
            ('boolean-case-count',lambda m:m.update(cases=True)),
            ('floating-case-count',lambda m:m.update(cases=float(m['cases']))),
            ('inflated-model-scope',lambda m:m.update(whole_model_acceptance=True)),
            ('false-tie-count',lambda m:m.update(tie_discriminators=m['tie_discriminators']-1))):
            m=json.loads(original);change(m);reject(label,'manifest.json',json.dumps(m).encode())
        reject('duplicate-json-key','manifest.json',(original.rstrip()[:-1]+',"cases":1941}').encode())
    return {'status':'QWEN_ROUTING_CAPTURE_MUTATIONS_REJECTED','positive_cases':positive['cases'],'negative_cases':len(rejected),'rejected':rejected}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('capture',type=Path);p.add_argument('--sort-oracle',required=True,type=Path)
    a=p.parse_args();print(json.dumps(verify(a.capture,a.sort_oracle),indent=2))
