#!/usr/bin/env python3
"""用真实GPU采集验证RMS独立审计器拒绝缺失、额外、截断和舍入阶段错误。"""
import argparse
import json
from pathlib import Path
import sys
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture', type=Path)
    parser.add_argument('--auditors', type=Path, help='Directory containing the original audit modules')
    parser.add_argument('--fixtures', type=Path, default=Path(__file__).resolve().parents[3] / '.reference-artifacts/sha256')
    args = parser.parse_args()
    if args.auditors:
        sys.path.insert(0, str(args.auditors.resolve()))
    from verify_metal_rms_v1 import outputs, F32_SHA, F64_SHA
    fixture = args.fixtures / F32_SHA
    precise = args.fixtures / F64_SHA
    rejected = []
    with tempfile.TemporaryDirectory(prefix='metal-rms-auditor-') as temporary:
        root = Path(temporary)
        capture = root / 'rms'
        capture.mkdir()
        for path in args.capture.resolve().iterdir():
            (capture / path.name).symlink_to(path)
        positive = outputs(root, fixture, precise)

        def reject(label):
            try:
                outputs(root, fixture, precise)
            except (ValueError, OSError):
                rejected.append(label)
            else:
                raise ValueError('RMS auditor accepted mutation: ' + label)

        for label, name, offset in [
                ('cascade-last-output', 'reference-gpu.f32', -1),
                ('f64-last-output', 'reference-f64-gpu.f32', -1),
                ('epsilon-domain', 'epsilon.f32', 0),
                ('gpu-sqrt', 'diagnostic-gpu.bin', 8),
                ('cpu-inverse', 'diagnostic-cpu.bin', 12),
                ('wide-input-domain', 'wide-f64-4096-input.f32', -1),
                ('wide-f64-raw-sum', 'wide-f64-4096-diagnostic.bin', 16),
                ('wide-f64-mean', 'wide-f64-4096-diagnostic.bin', 4),
                ('wide-last-output', 'wide-f64-4096-gpu.f32', -1)]:
            path = capture / name
            target = path.resolve()
            raw = bytearray(path.read_bytes())
            raw[offset] ^= 1
            path.unlink()
            path.write_bytes(raw)
            reject(label)
            path.unlink()
            path.symlink_to(target)
        path = capture / 'reference-f64-gpu.f32'
        target = path.resolve()
        raw = path.read_bytes()
        path.unlink()
        reject('missing-f64-output')
        path.write_bytes(raw[:-4])
        reject('truncated-f64-output')
        path.unlink()
        path.symlink_to(target)
        extra = capture / 'unexpected.bin'
        extra.write_bytes(b'')
        reject('unexpected-output')
        extra.unlink()
        if outputs(root, fixture, precise) != positive or len(rejected) != 12:
            raise ValueError('RMS auditor mutation coverage incomplete')
    print(json.dumps({'status': 'PASS', 'positive': positive, 'rejected': rejected}, indent=2))


if __name__ == '__main__':
    main()
