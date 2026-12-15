#!/usr/bin/env python3
"""变异真实SiLU采集副本，验证数值界、完整有限域、精确区域及有符号零的拒绝。"""
import argparse
import json
from pathlib import Path
import shutil
import struct
import tempfile

from verify_stable_silu_payload_v1 import audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture', type=Path)
    source = parser.parse_args().capture.resolve()
    positive = audit(source)
    words = [x[0] for x in struct.iter_unpack('<I', (source / 'input.f32').read_bytes())]
    index = {value: words.index(value) for value in (0x3f800000, 0xb2ffffff, 0x42d00000, 0xc2d00000)}
    changes = [('finite-output', 'output.f32', index[0x3f800000], 0x41200000),
               ('nonfinite-output', 'output.f32', 999999, 0x7fc00000),
               ('input-domain', 'input.f32', 0, 1),
               ('wrong-sdk-small-result', 'output.f32', index[0xb2ffffff], 0xb27ffffe),
               ('wrong-zero-sign', 'output.f32', 0, 0x80000000),
               ('positive-saturation', 'output.f32', index[0x42d00000], 0x42cfffff),
               ('negative-saturation', 'output.f32', index[0xc2d00000], 0x80000001),
               ('truncated-output', 'output.f32', None, None)]
    with tempfile.TemporaryDirectory(prefix='stable-silu-payload-') as temporary:
        for name, file, offset, value in changes:
            root = Path(temporary) / name
            shutil.copytree(source, root)
            path = root / file; raw = bytearray(path.read_bytes())
            if offset is None: raw = raw[:-4]
            else: struct.pack_into('<I', raw, offset * 4, value)
            path.write_bytes(raw)
            try:
                audit(root)
            except ValueError:
                pass
            else:
                raise ValueError('SiLU payload mutation was accepted: ' + name)
            shutil.rmtree(root)
    print(json.dumps({'cases': 9, 'positive': positive, 'all_eight_negative_rejected': True}, indent=2))


if __name__ == '__main__':
    main()
