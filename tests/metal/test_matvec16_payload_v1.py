#!/usr/bin/env python3
"""在独立副本中篡改完整ARM16采集，要求整数审计器逐项拒绝。"""
import argparse
from array import array
import json
from pathlib import Path
import shutil
import tempfile

from verify_matvec16_payload_v1 import audit, dot, inputs


def verify(capture):
    """保留原采集，仅在临时副本中修改，并在每个反例后恢复。"""
    capture = Path(capture)
    positive = audit(capture)
    rejected = []
    with tempfile.TemporaryDirectory(prefix='muser-matvec16-negative-') as temporary:
        folder = Path(temporary) / 'capture'
        shutil.copytree(capture, folder)

        def reject(label, name, data):
            path = folder / name
            original = path.read_bytes() if path.exists() else None
            try:
                if data is None:
                    path.unlink()
                else:
                    path.write_bytes(data)
                try:
                    audit(folder)
                except (ValueError, KeyError, TypeError, OSError):
                    rejected.append(label)
                else:
                    raise AssertionError('ARM16 mutation accepted: ' + label)
            finally:
                if original is None:
                    path.unlink(missing_ok=True)
                else:
                    path.write_bytes(original)

        for suffix in ('input', 'weights', 'host', 'resident', 'slice', 'slice-resident'):
            name = f'case-0-{suffix}.f32'
            data = bytearray((folder / name).read_bytes()); data[0] ^= 1
            reject(suffix + '-bit', name, data)
        reject('truncated-array', 'case-0-host.f32', b'')
        name = 'case-0-input.f32'
        reject('trailing-array', name, (folder / name).read_bytes() + b'\0\0\0\0')
        reject('missing-file', name, None)
        reject('extra-file', 'unexpected.f32', b'')
        original = (folder / 'manifest.json').read_text()
        for label, change in (
            ('boolean-row', lambda m: m['cases'][0].update(rows=True)),
            ('floating-row', lambda m: m['cases'][0].update(rows=7.0)),
            ('wrong-profile', lambda m: m.update(schema='matvec64')),
            ('boolean-discriminator', lambda m: m.update(different_from64=True)),
            ('false-discriminator', lambda m: m.update(different_from64=0)),
        ):
            manifest = json.loads(original); change(manifest)
            reject(label, 'manifest.json', json.dumps(manifest).encode())
        found = False
        for i, (_, rows, x, w) in enumerate(inputs()):
            alternative = [dot(x, w[r * len(x):(r + 1) * len(x)], False) for r in range(rows)]
            expected = [dot(x, w[r * len(x):(r + 1) * len(x)]) for r in range(rows)]
            if alternative != expected:
                reject('64-lane-substitution', f'case-{i}-host.f32', array('I', alternative).tobytes())
                found = True
                break
        if not found:
            raise AssertionError('ARM16 negative case does not distinguish64-lane arithmetic')
    return {'status': 'ARM16_CAPTURE_MUTATIONS_REJECTED', 'positive_cases': positive['cases'],
            'negative_cases': len(rejected), 'rejected': rejected}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture', type=Path)
    print(json.dumps(verify(parser.parse_args().capture), indent=2))
