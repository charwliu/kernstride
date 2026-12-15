#!/usr/bin/env python3
"""独立核验常驻逐项组件的冻结源码、三配置、完整外部输出和故障语义。"""
import argparse
import json
from pathlib import Path
import sys

from pointwise_reference_v1 import audit as audit_values
from shader_fixture import WORKSPACE, VALIDATION
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tokenizer'))
from fixture_inventory import bound, build_configuration, sha

OVERLAYS = {'include/engine/metal_matvec.hpp', 'src/metal/matvec.cpp', 'src/metal/matvec.metal',
            'src/metal/pointwise.metal', 'tests/metal/pointwise.cpp', 'cmake/metal-matvec.cmake'}
MARKERS = ['PASS pointwise add/multiply100003 each /scale8x20003 /nine dispatch widths /full IEEE bits /inputs unchanged',
           'PASS resident RMS->projection->residual->scale->multiply->RMS; only final F32 download; all charges returned',
           'PASS pointwise ownership/moves/aliases/rounding/budget/invalid factor; add/multiply/scale overflow isolation',
           'PASS pointwise legacy capability refusal preserves context and inputs']


def audit(root):
    root = Path(root).resolve()
    before = json.loads((root / 'execution-before.json').read_text())
    r = json.loads((root / 'execution.json').read_text())
    if (any(r.get(k) != v for k, v in before.items()) or not r['inputs_unchanged_after_execution']
            or r['whole_model_acceptance'] is not False or r['full_gpu_execution'] is not False
            or r['performance_acceptance'] is not False or r['numeric_tolerance'] != 'NOT_FROZEN'):
        raise ValueError('pointwise execution incomplete or scope inflated')
    for path, item in r['inputs'].items():
        bound(path if Path(path).is_relative_to(root) else item['snapshot'], item)
    for name, item in r['outputs'].items():
        bound(root / name, item)
    if set(r['overlays']) != OVERLAYS:
        raise ValueError('pointwise source overlay scope differs')
    base = Path(r['parent_source'])
    base_names = {str(p.relative_to(base)) for p in base.rglob('*') if p.is_file()}
    result = {}
    expected_commands = set()
    for profile in ('release', 'asan', 'experimental'):
        p = root / profile
        source = p / 'source'
        own_names = {str(v.relative_to(source)) for v in source.rglob('*') if v.is_file()}
        if own_names != base_names | OVERLAYS:
            raise ValueError('pointwise frozen source inventory differs')
        for name in own_names:
            expected = r['overlays'][name]['sha256'] if name in OVERLAYS else sha(base / name)
            if sha(source / name) != expected:
                raise ValueError('pointwise source differs outside explicit overlay')
        build_configuration((p / 'build/CMakeCache.txt').read_text(),
                            json.loads((p / 'build/compile_commands.json').read_text()), profile)
        if not r['closures'][profile]['cpp'] or not r['closures'][profile]['msl']:
            raise ValueError('pointwise actual dependency closure not verified')
        tests = {v['name'] for v in json.loads((p / 'ctest-inventory.json').read_text())['tests']}
        if 'metal-pointwise-unit' not in tests or len(tests) != 46 or '100% tests passed out of 46' not in (p / 'ctest.log').read_text():
            raise ValueError('pointwise complete component CTest missing')
        log = (p / 'unit.log').read_text()
        if any(marker not in log for marker in MARKERS) or 'Metal API Validation Enabled' not in log or 'Metal GPU Validation Enabled' not in log:
            raise ValueError('pointwise actual unit/chain/failure/legacy checks missing')
        for symbol, component in [('std::generic_category', 'lib/c++/libc++.'), ('__cxa_throw', 'lib/c++/libc++abi.'), ('_Unwind_Resume', 'lib/unwind/libunwind.')]:
            if f'runtime {symbol} -> /opt/llvm/23.1.5/{component}' not in log:
                raise ValueError('pointwise uses unexpected C++ runtime')
        for mode in ('ctest', 'unit', 'reference'):
            expected_commands.add(profile + '/' + mode)
        binary, library = p / 'build/engine-metal-pointwise-tests', p / 'build/matvec.metallib'
        unit = [*VALIDATION, str(binary), str(library), r['legacy_library']]
        reference = [*VALIDATION, str(binary), str(library), '--reference', r['reference'], str(p / 'output.bin')]
        if (r['commands'][profile + '/unit']['command'] != unit
                or r['commands'][profile + '/reference']['command'] != reference):
            raise ValueError('pointwise actual GPU commands differ')
        values = audit_values(r['reference'], p / 'output.bin')
        if values != r['comparisons'][profile] or values['values'] != 437870:
            raise ValueError('pointwise complete external reference scope differs')
        result[profile] = {'ctest_passed': 46, **values}
    if set(r['commands']) != expected_commands or any(v['returncode'] for v in r['commands'].values()):
        raise ValueError('pointwise execution command closure differs')
    return {'status': 'METAL_RESIDENT_POINTWISE_THREE_PROFILES_VERIFIED', 'profiles': result,
            'whole_model_acceptance': False, 'numeric_tolerance': 'NOT_FROZEN', 'full_gpu_execution': False,
            'performance_acceptance': False, 'execution_sha256': sha(root / 'execution.json')}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    print(json.dumps(audit(p.parse_args().root), indent=2))


if __name__ == '__main__':
    main()
