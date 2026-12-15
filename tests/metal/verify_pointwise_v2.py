#!/usr/bin/env python3
"""补核继承CTest夹具的完整身份，独立审计同一冻结二进制的重新执行。"""
import argparse
import json
from pathlib import Path

from verify_pointwise_v1 import audit as audit_parent, WORKSPACE, VALIDATION, MARKERS, bound, sha
from pointwise_reference_v1 import audit as audit_values

FIXTURE_KEYS = ('ENGINE_METAL_PROJECTION_FIXTURE', 'ENGINE_PACKED_K_REFERENCE_FIXTURE', 'ENGINE_PACKED_Q8_REFERENCE_FIXTURE')


def audit(root):
    root = Path(root).resolve()
    before = json.loads((root / 'execution-before.json').read_text())
    r = json.loads((root / 'execution.json').read_text())
    if any(r.get(k) != v for k, v in before.items()) or not r['inputs_unchanged_after_execution']:
        raise ValueError('pointwise fixture-guard replay incomplete')
    if any(r[k] is not False for k in ('whole_model_acceptance', 'full_gpu_execution', 'performance_acceptance')) or r['numeric_tolerance'] != 'NOT_FROZEN':
        raise ValueError('pointwise fixture replay scope inflated')
    parent = Path(r['parent_root'])
    p = json.loads((parent / 'execution.json').read_text())
    if audit_parent(parent) != r['parent_audit']:
        raise ValueError('pointwise frozen parent proof differs')
    for path, item in r['inputs'].items():
        bound(path, item)
    for name, item in r['outputs'].items():
        bound(root / name, item)
    profiles, expected_commands = {}, set()
    for profile in ('release', 'asan', 'experimental'):
        build = parent / profile / 'build'
        cache = dict(line.split('=', 1) for line in (build / 'CMakeCache.txt').read_text().splitlines()
                     if '=' in line and not line.startswith(('//', '#')))
        for key in FIXTURE_KEYS:
            file = str(Path(cache[key + ':FILEPATH']).resolve())
            if file not in r['inputs'] or r['fixture_paths'][key] != file:
                raise ValueError('pointwise inherited CTest fixture is not guarded')
        log = (root / profile / 'unit.log').read_text()
        if any(marker not in log for marker in MARKERS):
            raise ValueError('pointwise unit/legacy/failure replay missing')
        if '100% tests passed out of 46' not in (root / profile / 'ctest.log').read_text():
            raise ValueError('pointwise actual full CTest replay missing')
        for kind in ('ctest', 'unit', 'reference'):
            expected_commands.add(profile + '/' + kind)
        unit = [*VALIDATION, str(build / 'engine-metal-pointwise-tests'), str(build / 'matvec.metallib'), p['legacy_library']]
        reference = [*VALIDATION, str(build / 'engine-metal-pointwise-tests'), str(build / 'matvec.metallib'), '--reference',
                     p['reference'], str(root / profile / 'output.bin')]
        ctest = ['ctest', '--test-dir', str(build), '--output-on-failure']
        if (r['commands'][profile + '/unit']['command'] != unit or r['commands'][profile + '/reference']['command'] != reference
                or r['commands'][profile + '/ctest']['command'] != ctest):
            raise ValueError('pointwise exact replay command differs')
        result = audit_values(p['reference'], root / profile / 'output.bin')
        if result != r['comparisons'][profile] or (root / profile / 'output.bin').read_bytes() != (parent / profile / 'output.bin').read_bytes():
            raise ValueError('pointwise complete replay output differs')
        profiles[profile] = {'ctest_passed': 46, **result}
    if set(r['commands']) != expected_commands or any(v['returncode'] for v in r['commands'].values()):
        raise ValueError('pointwise replay commands not closed')
    return {'status': 'METAL_RESIDENT_POINTWISE_COMPLETE_FIXTURE_GUARD_REPLAY_VERIFIED', 'profiles': profiles,
            'inherited_ctest_fixture_files_guarded': 3, 'whole_model_acceptance': False, 'numeric_tolerance': 'NOT_FROZEN',
            'full_gpu_execution': False, 'performance_acceptance': False, 'execution_sha256': sha(root / 'execution.json')}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    print(json.dumps(audit(p.parse_args().root), indent=2))


if __name__ == '__main__':
    main()
