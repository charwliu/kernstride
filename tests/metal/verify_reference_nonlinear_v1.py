#!/usr/bin/env python3
"""逐字重读固定CPU基线，避免CPU/GPU同时改写导致自证；Q112仅保留诊断。"""
import argparse
import json
from pathlib import Path
import struct

from verify_conv_payload_v1 import unique
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tokenizer'))
from fixture_inventory import bound


def read_json(path):
    return json.loads(Path(path).read_text(), object_pairs_hook=unique)


def inventory(root, names):
    root = Path(root)
    if root.is_symlink() or any(p.is_symlink() for p in root.rglob('*')):
        raise ValueError('Nonlinear symlink rejected')
    if {str(p.relative_to(root)) for p in root.rglob('*')} != names:
        raise ValueError('Nonlinear exact capture inventory')


def audit(root, baseline):
    root = Path(root)
    b = read_json(baseline)
    if b['schema'] != 'reference-nonlinear-baseline-v1' or b['whole_model_acceptance'] is not False:
        raise ValueError('Nonlinear fixed baseline schema/scope')
    for path, record in b['inputs'].items():
        bound(Path(path), record)

    def prior(group, name):
        path = Path(b['roots'][group]) / name
        if str(path) not in b['inputs']:
            raise ValueError('Nonlinear missing fixed input')
        return path.read_bytes()

    def same(path, expected):
        raw = path.read_bytes()
        if raw != expected:
            raise ValueError('Nonlinear fixed complete words differ: ' + str(path))
        return raw

    math_root = root / 'math-capture'
    inventory(math_root, {'manifest.json'} | {f'op{i}-{part}.f32' for i in range(7)
                                            for part in ('input', 'cpu', 'gpu')})
    counts = (564135, 311952, 652172, 652172, 652172, 564135, 311952)
    differences = (0, 0, 0, 0, 0, 1819, 6)
    expected = {'profile': 'msl400-scalar-table-software-f64-arm-vector-silu-v1',
                'whole_model_acceptance': False,
                'cases': [{'operation': i, 'values': n, 'different_words': differences[i]}
                          for i, n in enumerate(counts)]}
    if json.dumps(read_json(math_root / 'manifest.json'), sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise ValueError('Nonlinear math exact manifest/types')
    for i, n in enumerate(counts):
        old = i if i < 5 else i - 5
        raw = same(math_root / f'op{i}-input.f32', prior('math', f'op{old}-input.f32'))
        cpu = same(math_root / f'op{i}-cpu.f32', prior('math', f'op{old}-cpu.f32'))
        gpu = same(math_root / f'op{i}-gpu.f32', cpu if i < 5 else prior('math', f'op{old}-gpu.f32'))
        if len(raw) != n * 4 or len(cpu) != n * 4 or len(gpu) != n * 4:
            raise ValueError('Nonlinear complete F32 geometry')
        diff = sum(x != y for x, y in zip(struct.iter_unpack('<I', cpu), struct.iter_unpack('<I', gpu)))
        if diff != differences[i]:
            raise ValueError('Nonlinear actual differing words')

    gates_root = root / 'gates-capture'
    shapes = [[2040, 32], [1984, 32], [4096, 32], [7, 5], [1, 1]]
    names = {f'case{i}-input{j}.f32' for i in range(5) for j in range(4)}
    names |= {f'case{i}-{prefix}{part}.f32' for i in range(5) for prefix in ('', 'cpu-')
              for part in ('log', 'beta', 'decay')}
    inventory(gates_root, {'manifest.json'} | names)
    expected = {'profile': 'msl400-arm-formula-table-software-f64-gdn-gates-v1',
                'cases': shapes, 'whole_model_acceptance': False}
    if json.dumps(read_json(gates_root / 'manifest.json'), sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise ValueError('Nonlinear gates exact manifest/types')
    for i, (tokens, heads) in enumerate(shapes):
        for j in range(4):
            name = f'case{i}-input{j}.f32'
            raw = same(gates_root / name, prior('gates', name))
            if len(raw) != 4 * heads * (tokens if j < 2 else 1):
                raise ValueError('Nonlinear gates complete input shape')
        for part in ('log', 'beta', 'decay'):
            raw = prior('gates', f'case{i}-cpu-{part}.f32')
            if len(raw) != 4 * tokens * heads:
                raise ValueError('Nonlinear gates complete output shape')
            same(gates_root / f'case{i}-cpu-{part}.f32', raw)
            same(gates_root / f'case{i}-{part}.f32', raw)
    return {'status': 'REFERENCE_NONLINEAR_FIXED_CPU_WORDS_VERIFIED',
            'sdk_math_result_values': sum(counts[:5]), 'gates_result_values': 3 * sum(t * h for t, h in shapes),
            'q112_diagnostic_values': sum(counts[5:]), 'q112_sdk_differing_words': list(differences[5:]),
            'math_files': 22, 'gates_files': 51, 'whole_model_acceptance': False}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('baseline', type=Path)
    a = p.parse_args()
    print(json.dumps(audit(a.root, a.baseline), indent=2))
