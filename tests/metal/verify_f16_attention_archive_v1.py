#!/usr/bin/env python3
"""使用执行时的只读审计代码复查历史F16结果；允许原始工作树继续开发，编译副本和数值不放宽。"""
import sys
sys.dont_write_bytecode=True
import argparse
import hashlib
import importlib
import json
from pathlib import Path


def archived_bound(path,item,origins,strict_bound):
    """只有明确列出的原始工作树源输入使用同一CAS；所有实际编译、SDK、产物和输出仍双向严格检查。"""
    key=str(Path(path).absolute())
    if key not in origins:return strict_bound(path,item)
    if item!=origins[key] or Path(item['snapshot']).name!=item['sha256']:raise ValueError('F16 archive original source identity changed')
    strict_bound(item['snapshot'],item)


def audit(root):
    root=Path(root).resolve();before=json.loads((root/'execution-before.json').read_text());source=root/'release/source'
    # 先核对整个只读源副本及CAS，再从该副本导入旧审计器，不能借当前工作树的新数值规则重新解释旧结果。
    for name,item in before['source_files'].items():
        p=source/name
        for path in (p,Path(item['snapshot'])):
            raw=path.read_bytes()
            if len(raw)!=item['bytes'] or hashlib.sha256(raw).hexdigest()!=item['sha256']:raise ValueError('F16 archive frozen auditor/source differs')
        if p.stat().st_mode&0o222:raise ValueError('F16 archive frozen source is writable')
    sys.path.insert(0,str(source/'tests/tokenizer'));sys.path.insert(0,str(source/'tests/metal'))
    module=importlib.import_module('verify_f16_attention_frozen_v1')
    if Path(module.__file__).resolve()!=source/'tests/metal/verify_f16_attention_frozen_v1.py':raise ValueError('F16 archive auditor was imported outside frozen source')
    for name in ('run_f16_attention_frozen_v1','verify_f16_attention_payload_v1','verify_half_fma_payload_v1','verify_half_dot_payload_v1',
                 'verify_conv_payload_v1','verify_gdn_cache_payload_v1'):
        path=Path(sys.modules[name].__file__).resolve()
        if path.parent!=source/'tests/metal':raise ValueError('F16 archive numeric helper outside frozen source')
    origins={str((Path(before['source_origin'])/name).absolute()):item for name,item in before['source_files'].items()}
    for closure in before['closures'].values():
        if any(str(Path(p).absolute()) in origins for p in closure['cpp']+closure['msl']):raise ValueError('F16 archive compiled from original mutable source')
    strict=module.bound
    def bound(path,item):return archived_bound(path,item,origins,strict)
    module.bound=bound
    try:report=module.audit(root)
    finally:module.bound=strict
    report.update(original_source_inputs_checked_via_identical_cas=len(origins),
                  current_original_worktree_may_advance_after_closed_execution=True,
                  actual_compiled_sources_dependencies_binaries_and_outputs_still_strict=True,
                  numeric_auditor_imported_from_readonly_frozen_source=True,
                  archive_reader_bound_before_original_execution=False,
                  archive_reader_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);a=p.parse_args();print(json.dumps(audit(a.root),indent=2))
