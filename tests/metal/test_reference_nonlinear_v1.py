#!/usr/bin/env python3
"""在私有副本验证固定CPU基线守卫，包含同时篡改CPU/GPU的反例。"""
import argparse
import json
from pathlib import Path
import shutil
import tempfile
from verify_reference_nonlinear_v1 import audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('baseline', type=Path)
    args = parser.parse_args()
    positive = audit(args.root, args.baseline)
    cases = ('math-cpu-gpu', 'math-input', 'math-tail', 'q112', 'gate-cpu-gpu',
             'gate-bias', 'gate-tail', 'math-scope', 'gate-shape-type', 'extra', 'missing', 'duplicate-key')
    with tempfile.TemporaryDirectory(prefix='nonlinear-fixed-baseline-') as tmp:
        root = Path(tmp) / 'copy'
        shutil.copytree(args.root / 'math-capture', root / 'math-capture')
        shutil.copytree(args.root / 'gates-capture', root / 'gates-capture')
        for case in cases:
            restore = {}

            def write(name, raw):
                path = root / name
                restore[path] = path.read_bytes() if path.exists() else None
                if raw is None:
                    path.unlink()
                else:
                    path.write_bytes(raw)

            def flip(name, last=False):
                raw = bytearray((root / name).read_bytes())
                raw[-1 if last else 0] ^= 1
                write(name, raw)

            if case == 'math-cpu-gpu':
                for part in ('cpu', 'gpu'): flip('math-capture/op2-' + part + '.f32')
            elif case == 'math-input': flip('math-capture/op0-input.f32')
            elif case == 'math-tail': flip('math-capture/op4-gpu.f32', True)
            elif case == 'q112': flip('math-capture/op6-gpu.f32')
            elif case == 'gate-cpu-gpu':
                for prefix in ('', 'cpu-'): flip('gates-capture/case4-' + prefix + 'decay.f32')
            elif case == 'gate-bias': flip('gates-capture/case3-input2.f32')
            elif case == 'gate-tail': flip('gates-capture/case2-beta.f32', True)
            elif case in ('math-scope', 'gate-shape-type'):
                name = ('math' if case == 'math-scope' else 'gates') + '-capture/manifest.json'
                m = json.loads((root / name).read_bytes())
                if case == 'math-scope': m['whole_model_acceptance'] = True
                else: m['cases'][-1][0] = True
                write(name, json.dumps(m).encode())
            elif case == 'extra': write('gates-capture/extra', b'')
            elif case == 'missing': write('math-capture/op0-input.f32', None)
            else:
                name = 'math-capture/manifest.json'
                write(name, (root / name).read_bytes().rstrip()[:-1] + b',"whole_model_acceptance":false}')
            try:
                audit(root, args.baseline)
            except (ValueError, FileNotFoundError):
                pass
            else:
                raise ValueError('Nonlinear mutation accepted: ' + case)
            for path, raw in restore.items():
                if raw is None: path.unlink()
                else: path.write_bytes(raw)
    print(json.dumps({'cases': len(cases) + 1, 'all_twelve_negative_rejected': True, 'positive': positive}, indent=2))


if __name__ == '__main__': main()
