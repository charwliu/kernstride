#!/usr/bin/env python3
"""GPU路由完整数据审计的正例与篡改/遗漏/平局/符号反例。"""
import argparse
import json
from pathlib import Path
import shutil
import struct
import tempfile

from verify_routing_payload_v1 import audit, planned


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture', type=Path)
    parser.add_argument('--real-rows', type=Path)
    args = parser.parse_args()
    audit(args.capture, args.real_rows)
    source = (args.capture / 'cases.bin').read_bytes()
    offsets, offset = [], 8
    for n, k, _, _, _ in planned(args.real_rows):
        offsets.append({'header': offset, 'input': offset + 28, 'probabilities': offset + 28 + n * 4,
                        'weights': offset + 28 + n * 8, 'ids': offset + 28 + n * 8 + k * 4,
                        'scale_in': offset + 28 + n * 8 + k * 8, 'scale_out': offset + 28 + n * 8 + k * 8 + 68})
        offset += 28 + n * 8 + k * 8 + 136
    assert offset == len(source)
    negative = 0
    with tempfile.TemporaryDirectory(prefix='muser-routing-audit-') as temp:
        root = Path(temp)

        def reject(label, mutate):
            nonlocal negative
            for name in ('cases.bin', 'manifest.json'):
                shutil.copyfile(args.capture / name, root / name)
            mutate(root)
            try:
                audit(root, args.real_rows)
            except (ValueError, KeyError, struct.error):
                negative += 1
            else:
                raise AssertionError('negative accepted: ' + label)

        def patch(root, position, value):
            raw = bytearray((root / 'cases.bin').read_bytes())
            raw[position:position + len(value)] = value
            (root / 'cases.bin').write_bytes(raw)

        def manifest(root, key, value):
            path = root / 'manifest.json'
            raw = json.loads(path.read_text()); raw[key] = value
            path.write_text(json.dumps(raw))

        reject('profile', lambda r: manifest(r, 'profile', 'cpu-stable'))
        reject('case omission', lambda r: manifest(r, 'cases', len(offsets) - 1))
        reject('scope inflation', lambda r: manifest(r, 'whole_model_acceptance', True))
        reject('truncated', lambda r: (r / 'cases.bin').write_bytes(source[:-1]))
        reject('trailing', lambda r: (r / 'cases.bin').write_bytes(source + b'\0'))
        first = offsets[0]
        reject('shape', lambda r: patch(r, first['header'], struct.pack('<I', 2)))
        reject('policy', lambda r: patch(r, first['header'] + 8, struct.pack('<I', 1)))
        reject('input binding', lambda r: patch(r, first['input'], struct.pack('<f', 0)))
        reject('nonfinite probability', lambda r: patch(r, first['probabilities'], struct.pack('<I', 0x7fc00000)))
        reject('finite probability outside bound', lambda r: patch(r, first['probabilities'], struct.pack('<f', .99)))
        reject('out of range expert', lambda r: patch(r, first['ids'], struct.pack('<I', 256)))
        reject('wrong F32 weight', lambda r: patch(r, first['weights'], struct.pack('<I', 0x3f7fffff)))
        reject('scale input inventory', lambda r: patch(r, first['scale_in'], struct.pack('<f', 1)))
        reject('scale signed zero', lambda r: patch(r, first['scale_out'], struct.pack('<I', 0x80000000)))
        tie = next(i for i, (n, k, policy, _, raw) in enumerate(planned(args.real_rows))
                   if n == k == 4 and policy == 0 and all(v == 0 for v in struct.unpack('<4f', raw)))
        reject('equal-probability expert order', lambda r: patch(r, offsets[tie]['ids'], struct.pack('<2I', 1, 0)))
        reject('uninitialized reserved ABI', lambda r: patch(r, first['header'] + 24, struct.pack('<I', 1)))
    print(f'PASS routing data audit positive=1 negative={negative}')


if __name__ == '__main__':
    main()
