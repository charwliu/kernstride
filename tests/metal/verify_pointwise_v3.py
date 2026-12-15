#!/usr/bin/env python3
"""在完整夹具守卫重放上补核原参考来源与实际GPU验证层/LLVM运行库。"""
import argparse
import json
from pathlib import Path

from verify_pointwise_v2 import audit as audit_replay, bound, sha
from shader_fixture import file_images


def audit(root):
    root = Path(root).resolve()
    result = audit_replay(root)
    r = json.loads((root / 'execution.json').read_text())
    parent = json.loads((Path(r['parent_root']) / 'execution.json').read_text())
    text_root = Path(parent['parent_source']).parents[1]
    text = json.loads((text_root / 'execution.json').read_text())
    for file in r['fixture_paths'].values():
        original = text['inputs'][file]
        if r['inputs'][file]['sha256'] != original['sha256']:
            raise ValueError('pointwise inherited fixture differs from original pinned reference')
        bound(file, original)
    for profile in ('release', 'asan', 'experimental'):
        for name in ('unit.log', 'reference.log'):
            log = (root / profile / name).read_text()
            if 'Metal API Validation Enabled' not in log or 'Metal GPU Validation Enabled' not in log:
                raise ValueError('pointwise replay GPU validation missing')
            for symbol, component in [('std::generic_category', 'lib/c++/libc++.'), ('__cxa_throw', 'lib/c++/libc++abi.'), ('_Unwind_Resume', 'lib/unwind/libunwind.')]:
                if f'runtime {symbol} -> /opt/llvm/23.1.5/{component}' not in log:
                    raise ValueError('pointwise replay LLVM runtime differs')
            if not {str(p) for p in file_images(root / profile / name)} <= set(r['inputs']):
                raise ValueError('pointwise replay unbound native image')
    return {**result, 'original_reference_fixture_identity_rechecked': True,
            'actual_gpu_validation_and_runtime_rechecked': True, 'auditor_source_sha256': sha(Path(__file__))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    print(json.dumps(audit(p.parse_args().root), indent=2))


if __name__ == '__main__':
    main()
