#!/usr/bin/env python3
"""篡改Q8/argmax采集副本，拒绝输入、结果、并列、范围或清单伪装。"""
import argparse,json,shutil,tempfile
from pathlib import Path
from verify_resident_components_v1 import q8_audit,argmax_audit

def verify(mode,root,model=None):
    root=Path(root);audit=(lambda p:q8_audit(p,model)) if mode=='q8' else argmax_audit;positive=audit(root);rejected=[]
    with tempfile.TemporaryDirectory(prefix='resident-components-negative-') as tmp:
        folder=Path(tmp)/'capture';shutil.copytree(root,folder)
        def reject(label,name,data):
            p=folder/name;old=p.read_bytes() if p.exists() else None
            try:
                if data is None:p.unlink()
                else:p.write_bytes(data)
                try:audit(folder)
                except (ValueError,TypeError,KeyError,OSError):rejected.append(label)
                else:raise AssertionError('Component mutation accepted: '+label)
            finally:
                if old is None:p.unlink(missing_ok=True)
                else:p.write_bytes(old)
        def flip(label,name):
            b=bytearray((folder/name).read_bytes());b[0]^=1;reject(label,name,b)
        primary='full-domain.f32' if mode=='q8' else 'case-0.f32';raw=(folder/primary).read_bytes();flip('raw-bit',primary);reject('truncated-array',primary,raw[:-1]);reject('trailing-word',primary,raw+b'\0\0\0\0');reject('missing-file',primary,None);reject('extra-file','extra.bin',b'')
        if mode=='q8':
            flip('encoded-half-scale','full-domain.q8_0')
            if model:flip('real-model-encoded-row','model-row-0.q8_0');flip('real-model-output','model-row-0.f32')
        else:flip('block-boundary-input','case-91.f32')
        original=(folder/'manifest.json').read_text();mutations=[('wrong-schema',lambda m:m.update(schema='wrong')),('inflated-model',lambda m:m.update(whole_model_acceptance=True))]
        if mode=='q8':
            mutations.extend([('boolean-half-count',lambda m:m.update(finite_half_scales=True)),('float-half-count',lambda m:m.update(finite_half_scales=63488.0))])
            if model:mutations.append(('shifted-model-offset',lambda m:m['model_rows'][0].update(file_offset=m['model_rows'][0]['file_offset']+34)))
        else:mutations.extend([('wrong-selection',lambda m:m['cases'][0].update(id=1)),('boolean-selection',lambda m:m['cases'][0].update(id=False)),('missing-one-entry-coverage',lambda m:m.update(missing_entry_libraries=1))])
        for label,change in mutations:
            m=json.loads(original);change(m);reject(label,'manifest.json',json.dumps(m).encode())
        reject('duplicate-json-key','manifest.json',(original.rstrip()[:-1]+',"whole_model_acceptance":false}').encode())
    return {'status':'RESIDENT_COMPONENT_CAPTURE_MUTATIONS_REJECTED','mode':mode,'negative_cases':len(rejected),'rejected':rejected,'positive_status':positive['status']}
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['q8','argmax']);p.add_argument('capture',type=Path);p.add_argument('--model',type=Path);a=p.parse_args();print(json.dumps(verify(a.mode,a.capture,a.model),indent=2))
