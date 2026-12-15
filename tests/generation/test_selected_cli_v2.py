#!/usr/bin/env python3
"""只篡改设备ID CLI采集副本，拒绝选择/停止/回读计数/词表/状态/文件伪装。"""
import argparse,json,shutil,tempfile
from pathlib import Path
from verify_selected_cli_v1 import audit

def verify(root):
    root=Path(root);positive=audit(root);rejected=[]
    with tempfile.TemporaryDirectory(prefix='selected-cli-negative-') as tmp:
        folder=Path(tmp)/'capture';shutil.copytree(root,folder)
        # 仅修正私有篡改副本；只读输入与原始证据不改。
        folder.chmod(0o755)
        for copied in folder.rglob('*'):
            copied.chmod(0o755 if copied.is_dir() else 0o644)
        def reject(label,name,data):
            p=folder/name;old=p.read_bytes() if p.exists() else None
            try:
                if data is None:p.unlink()
                else:p.write_bytes(data)
                try:audit(folder)
                except (ValueError,TypeError,KeyError,OSError):rejected.append(label)
                else:raise AssertionError('CLI mutation accepted '+label)
            finally:
                if old is None:p.unlink(missing_ok=True)
                else:p.write_bytes(old)
        for label,name in [('whole-vocab','gpu-single-trace/step-0/result_output.f32'),('prefix-full-state','gpu-prefix-trace/step-0/state-s-38.f32'),('prefix-f16-KV','gpu-prefix-trace/step-0/kv-k-39.f16'),('ordinary-output','gpu-single-normal/output.bytes'),('stdout','gpu-single-normal.stdout')]:
            b=bytearray((folder/name).read_bytes());b[0]^=1;reject(label,name,b)
        name='gpu-single-trace/step-0/result_output.f32';b=(folder/name).read_bytes();reject('truncated-vocab',name,b[:-1]);reject('extra-vocab-word',name,b+b'\0'*4);reject('missing-vocab',name,None)
        reject('normal-extra-logits','gpu-single-normal/logits.f32',b)
        name='gpu-single-normal/manifest.json';original=(folder/name).read_text()
        for label,change in [('wrong-selected',lambda m:m.update(selected_ids=[847])),('final-consumed',lambda m:m.update(consumed_count=2)),('wrong-priority',lambda m:m.update(stop_reason='context_limit')),('boolean-count',lambda m:m.update(resident_token_embeddings=True)),('float-count',lambda m:m.update(consumed_count=1.0)),('normal-vocab-download',lambda m:m.update(resident_token_logits_downloads=1)),('cpu-selection',lambda m:m.update(generation_cpu_argmax=True)),('inflated-acceptance',lambda m:m.update(reference_numerical_acceptance=True))]:
            m=json.loads(original);change(m);reject(label,name,json.dumps(m).encode())
        reject('duplicate-key',name,(original.rstrip()[:-1]+',"consumed_count":1}').encode())
    return {'status':'RESIDENT_SELECTED_CLI_CAPTURE_MUTATIONS_REJECTED','positive_raw_files':positive['raw_files'],'negative_cases':len(rejected),'rejected':rejected}
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('capture',type=Path);a=p.parse_args();print(json.dumps(verify(a.capture),indent=2))
