#!/usr/bin/env python3
"""拒绝GPU路由开发记录的来源、构建覆盖和验收范围膨胀。"""
import argparse
import copy
import json
from pathlib import Path
import tempfile

from verify_routing_development_v1 import audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    original = args.root.resolve()
    audit(original)
    record = json.loads((original / 'execution.json').read_text())
    cases = []
    for key in ('formal_source_build_execution_freeze', 'full_file_runtime_bound_before_execution',
                'whole_model_acceptance', 'performance_acceptance', 'model_gpu_routing', 'auditor_bound_before_execution'):
        cases.append((key, lambda r, key=key: r.__setitem__(key, True)))
    cases.extend([
        ('omit build', lambda r: r['profiles'].pop('experimental')),
        ('before binding', lambda r: r['profiles']['release'].__setitem__('before_sha256', '0' * 64)),
        ('post guard', lambda r: r['profiles']['asan'].__setitem__('inputs_unchanged_after_execution', False)),
        ('missing source snapshot', lambda r: r['profiles']['release']['snapshots_archived_after_execution'].pop(
            next(iter(r['profiles']['release']['snapshots_archived_after_execution'])))),
        ('wrong ancestor', lambda r: r.__setitem__('parent_execution_sha256', '0' * 64)),
    ])
    negative = 0
    with tempfile.TemporaryDirectory(prefix='muser-routing-scope-') as temp:
        root = Path(temp)
        for path in original.iterdir():
            if path.name != 'execution.json':
                (root / path.name).symlink_to(path, target_is_directory=path.is_dir())
        for name, mutate in cases:
            changed = copy.deepcopy(record)
            mutate(changed)
            (root / 'execution.json').write_text(json.dumps(changed))
            try:
                audit(root)
            except (ValueError, KeyError):
                negative += 1
            else:
                raise AssertionError('negative accepted: ' + name)
    print(f'PASS routing development source/scope audit positive=1 negative={negative}')


if __name__ == '__main__':
    main()
