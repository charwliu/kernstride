#!/usr/bin/env python3
"""拒绝来源/范围标记伪造、源码/CAS篡改、缺失、链接、可写副本与额外输入。"""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
from verify_f16_attention_frozen_v1 import scope
from run_f16_attention_frozen_v1 import source_tree


def reject(fn):
    try:fn()
    except (ValueError,FileNotFoundError):return
    raise ValueError('F16 frozen guard accepted mutation')


def main():
    flags={'source_guard_before_compilation':True,'isolated_readonly_source_compilation':True,'auditor_bound_before_matrix':True,
           'whole_model_acceptance':False,'qwen_model_integration':False,'performance_acceptance':False,'complete_qwen_gpu_execution':False}
    scope(flags)
    for key,value in flags.items():
        for wrong in ([False,1,'true',None] if value else [True,0,'false',None]):
            data=copy.deepcopy(flags);data[key]=wrong;reject(lambda:scope(data))
    with tempfile.TemporaryDirectory(prefix='f16-frozen-guards-') as tmp:
        for case in ('modified','cas','missing','symlink','writable','extra'):
            root=Path(tmp)/case;source=root/'source';cas=root/'cas';cas.mkdir(parents=True);expected={}
            for name in ('CMakeLists.txt','.clang-format','Doxyfile','docs/api.dox','src/kernel.hpp'):
                raw=name.encode()+b'\n';p=source/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(raw);p.chmod(0o444)
                digest=hashlib.sha256(raw).hexdigest();target=cas/digest;target.write_bytes(raw)
                expected[name]={'snapshot':str(target),'bytes':len(raw),'sha256':digest}
            assert source_tree(source,expected)==5
            p=source/'src/kernel.hpp'
            if case=='modified':p.chmod(0o644);p.write_bytes(b'bad\n')
            elif case=='cas':Path(expected['src/kernel.hpp']['snapshot']).write_bytes(b'bad\n')
            elif case=='missing':p.unlink()
            elif case=='symlink':p.unlink();p.symlink_to(expected['src/kernel.hpp']['snapshot'])
            elif case=='writable':p.chmod(0o644)
            else:(source/'src/extra.hpp').write_bytes(b'extra\n')
            reject(lambda:source_tree(source,expected))
    print(json.dumps({'scope_negative_cases':28,'source_negative_cases':6,'all_negative_rejected':True}))


if __name__=='__main__':main()
