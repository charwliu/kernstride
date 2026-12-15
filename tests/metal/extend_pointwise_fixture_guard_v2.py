#!/usr/bin/env python3
"""补齐v1遗漏的继承投影参考守卫，复用原冻结二进制完整重放三配置。"""
import argparse
import json
import sys
from pathlib import Path

from verify_pointwise_v2 import WORKSPACE, VALIDATION, FIXTURE_KEYS, audit_parent, bound, sha
from shader_fixture import run
from pointwise_reference_v1 import audit as audit_values

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tokenizer'))
from fixture_inventory import archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--parent', type=Path, required=True)
    args = parser.parse_args()
    root, parent = args.output.resolve(), args.parent.resolve()
    root.mkdir(parents=True, exist_ok=False)
    parent_audit = audit_parent(parent)
    p = json.loads((parent / 'execution.json').read_text())
    inputs = dict(p['inputs'])
    cas = WORKSPACE / '.reference-artifacts/sha256'
    for file in (parent / 'execution.json', Path(__file__), Path(__file__).with_name('verify_pointwise_v2.py')):
        inputs[str(file.resolve())] = archive(file, cas)
    fixture_paths = {}
    for profile in ('release', 'asan', 'experimental'):
        cache = dict(line.split('=', 1) for line in (parent / profile / 'build/CMakeCache.txt').read_text().splitlines()
                     if '=' in line and not line.startswith(('//', '#')))
        for key in FIXTURE_KEYS:
            file = Path(cache[key + ':FILEPATH']).resolve()
            if key in fixture_paths and fixture_paths[key] != str(file):
                raise ValueError('three frozen builds use different fixture paths')
            fixture_paths[key] = str(file)
            inputs[str(file)] = archive(file, cas)
    before = {'parent_root': str(parent), 'parent_audit': parent_audit, 'inputs': inputs, 'fixture_paths': fixture_paths,
              'whole_model_acceptance': False, 'numeric_tolerance': 'NOT_FROZEN', 'full_gpu_execution': False,
              'performance_acceptance': False}

    def unchanged():
        for path, item in inputs.items():
            bound(path, item)

    unchanged()
    (root / 'execution-before.json').write_text(json.dumps(before, indent=2) + '\n')
    commands, comparisons = {}, {}
    try:
        for profile in ('release', 'asan', 'experimental'):
            print('Replay full pointwise fixture guard', profile, flush=True)
            base = root / profile
            base.mkdir()
            build = parent / profile / 'build'
            commands[profile + '/ctest'] = run(['ctest', '--test-dir', build, '--output-on-failure'], base / 'ctest.log')
            binary, library = build / 'engine-metal-pointwise-tests', build / 'matvec.metallib'
            commands[profile + '/unit'] = run([*VALIDATION, binary, library, p['legacy_library']], base / 'unit.log')
            commands[profile + '/reference'] = run([*VALIDATION, binary, library, '--reference', p['reference'],
                base / 'output.bin'], base / 'reference.log')
            comparisons[profile] = audit_values(p['reference'], base / 'output.bin')
        unchanged()
        outputs = {str(file.relative_to(root)): archive(file, cas) for profile in ('release', 'asan', 'experimental')
                   for file in (root / profile).iterdir() if file.is_file()}
        (root / 'execution.json').write_text(json.dumps({**before, 'commands': commands, 'comparisons': comparisons,
            'outputs': outputs, 'inputs_unchanged_after_execution': True}, indent=2) + '\n')
    except BaseException as error:
        (root / 'failure.json').write_text(json.dumps({'error': str(error), 'commands': commands}, indent=2) + '\n')
        raise


if __name__ == '__main__':
    main()
