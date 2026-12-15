#!/usr/bin/env python3
"""复核GPU路由三配置开发包、执行身份快照、完整数值和旧模型保持范围。"""
import argparse
import hashlib
import json
from pathlib import Path

from verify_routing_payload_v1 import audit as audit_data, need
import sys
from shader_fixture import WORKSPACE, file_images
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tokenizer'))
from fixture_inventory import build_configuration


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def snapshot(item):
    path = Path(item['snapshot'])
    need(path.parent == WORKSPACE / '.reference-artifacts/sha256' and path.name == item['sha256']
         and path.stat().st_size == item['bytes'] and sha(path) == item['sha256'],
         'routing archived input identity')


def audit(root):
    root = Path(root).resolve()
    record = json.loads((root / 'execution.json').read_text())
    need(record['status'] == 'GPU_ROUTING_THREE_CONFIG_DEVELOPMENT_EXECUTION_COMPLETED', 'routing execution status')
    need(record['full_file_runtime_bound_before_execution'] is False and record['formal_source_build_execution_freeze'] is False,
         'routing development scope inflated')
    need(record['whole_model_acceptance'] is False and record['performance_acceptance'] is False
         and record['model_gpu_routing'] is False, 'routing model/performance scope inflated')
    need(record['auditor_bound_before_execution'] is False, 'development auditor timing differs')
    need(set(record['profiles']) == {'release', 'asan', 'experimental'}, 'routing build profile inventory')
    snapshot(record['auditor_source_archived_after_execution'])
    need(sha(__file__) == record['auditor_source_archived_after_execution']['sha256'], 'routing historical auditor source changed')
    results = {}
    for profile, entry in record['profiles'].items():
        base = root if profile == 'release' else root / profile
        before_path = base / 'execution-before.json'
        need(sha(before_path) == entry['before_sha256'], 'routing before record identity')
        before = json.loads(before_path.read_text())
        need(before['full_file_runtime_bound_before_execution'] is False, 'before runtime scope inflated')
        need(entry['inputs_unchanged_after_execution'] is True and entry['input_identities_after'] == before['inputs'],
             'routing before/after input guards differ')
        need(set(entry['snapshots_archived_after_execution']) == set(before['inputs']), 'routing snapshot input inventory')
        for path, identity in before['inputs'].items():
            item = entry['snapshots_archived_after_execution'][path]
            need({k: item[k] for k in ('bytes', 'sha256')} == identity, 'routing original/source snapshot differs')
            snapshot(item)
        # Sources compiled from the worktree were guarded before/after execution and copied to CAS afterward.
        # Later worktree edits are not recertified by this historical development audit.
        for path, item in entry['runtime_images_archived_after_execution'].items():
            snapshot(item)
            need(Path(path).is_file() and sha(path) == item['sha256'], 'routing current file runtime identity differs')
        for relative, item in entry['outputs'].items():
            snapshot(item)
            need(sha(base / relative) == item['sha256'], 'routing output/log differs')
        cache = (base / 'build/CMakeCache.txt').read_text()
        units = json.loads((base / 'build/compile_commands.json').read_text())
        build_configuration(cache, units, profile)
        log = (base / 'routing.log').read_text()
        for component in ('std::generic_category', '__cxa_throw', '_Unwind_Resume'):
            need(f'runtime {component} -> /opt/llvm/23.1.5/' in log, 'routing loaded system C++ runtime')
        need({str(p) for p in file_images(base / 'routing.log')} == set(entry['runtime_images_archived_after_execution']),
             'routing actual file-image inventory differs')
        need('100% tests passed out of 60' in (base / 'ctest.log').read_text(), 'routing CTest completeness')
        need((base / 'payload-regressions.log').read_text().strip() == 'PASS routing data audit positive=1 negative=16',
             'routing mutation audit completeness')
        result = audit_data(base / 'capture', root / 'real-rows.bin')
        need(result == json.loads((base / 'payload-audit-v1.json').read_text()), 'routing independent payload audit differs')
        for name in ('cases.bin', 'manifest.json'):
            need((base / 'capture' / name).read_bytes() == (root / 'capture' / name).read_bytes(),
                 'routing three-configuration complete outputs differ')
        results[profile] = result
    parent = Path(record['parent'])
    old_record = json.loads((parent / 'execution.json').read_text())
    old_audit = json.loads((parent / 'independent-audit-v1.json').read_text())
    need(old_audit['execution_sha256'] == sha(parent / 'execution.json') == record['parent_execution_sha256']
         and old_audit['status'] == 'TINY_RESIDENT_STABLE_SILU_THREE_PROFILES_GUARDS_AND_NUMERICS_VERIFIED', 'routing parent identity')
    names = {str(p.relative_to(root / 'legacy-model')) for p in (root / 'legacy-model').rglob('*') if p.is_file()}
    expected = {p.removeprefix('release/model/') for p in old_record['outputs'] if p.startswith('release/model/')}
    need(names == expected and len(names) == 919, 'routing legacy model complete inventory')
    for name in names:
        need(sha(root / 'legacy-model' / name) == old_record['outputs']['release/model/' + name]['sha256'],
             'routing legacy complete model differs')
    return {'status': 'GPU_ROUTING_THREE_CONFIG_DEVELOPMENT_GUARDS_AND_NUMERICS_VERIFIED',
            'profiles': results, 'ctest': {p: 60 for p in results}, 'legacy_model_complete_files_bitwise_equal': 919,
            'original_input_guard_counts': {p: len(e['input_identities_after']) for p, e in record['profiles'].items()},
            'cpp_dependencies': {p: json.loads(((root if p == 'release' else root / p) / 'execution-before.json').read_text())['cpp_dependencies'] for p in results},
            'msl_dependencies': {p: json.loads(((root if p == 'release' else root / p) / 'execution-before.json').read_text())['msl_dependencies'] for p in results},
            'source_and_component_binary_before_guard_verified': True,
            'full_file_runtime_bound_before_execution': False, 'formal_source_build_execution_freeze': False,
            'runtime_images_archived_after_execution': True, 'auditor_bound_before_execution': False,
            'parent_numerical_audit_rerun': False, 'model_gpu_routing': False,
            'whole_model_acceptance': False, 'performance_acceptance': False,
            'system_driver_or_shared_cache_hashed': False, 'execution_sha256': sha(root / 'execution.json')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.root), indent=2))


if __name__ == '__main__':
    main()
