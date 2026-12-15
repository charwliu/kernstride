#!/usr/bin/env python3
"""对GPU原始归档独立审计实施真实文件篡改、元数据、范围和夹具身份反例。"""
import argparse
import json
from pathlib import Path
import shutil
import struct
import tempfile

from verify_delta_payload_v1 import audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('fixture', type=Path)
    args = parser.parse_args()
    positive = audit(args.root, args.fixture)
    cases = ('missing', 'extra', 'truncated', 'values-ulp', 'state-ulp', 'state-nan', 'decay-ulp',
             'profile', 'tokens', 'heads', 'dtype', 'source', 'scope', 'scope-type', 'fixture-sha',
             'extra-key', 'duplicate-key', 'symlink', 'wrong-fixture')
    with tempfile.TemporaryDirectory(prefix='delta-payload-') as folder:
        for case in cases:
            root = Path(folder) / case
            shutil.copytree(args.root, root)
            manifest_path = root / 'manifest.json'
            manifest = json.loads(manifest_path.read_text())
            fixture = args.fixture
            if case == 'missing': (root / 'state-129.f32').unlink()
            elif case == 'extra': (root / 'unlisted').write_bytes(b'')
            elif case == 'truncated':
                p = root / 'values-7.f32'; p.write_bytes(p.read_bytes()[:-4])
            elif case in ('values-ulp', 'state-ulp', 'state-nan', 'decay-ulp'):
                part = case.split('-')[0]; p = root / f'{part}-129.f32'
                raw = bytearray(p.read_bytes())
                struct.pack_into('<I', raw, len(raw) - 4, 0x7fc00000 if case == 'state-nan'
                                 else struct.unpack_from('<I', raw, len(raw) - 4)[0] ^ 1)
                p.write_bytes(raw)
            elif case == 'duplicate-key':
                manifest_path.write_text('{"schema":"invalid",' + manifest_path.read_text()[1:])
            elif case == 'symlink':
                p = root / 'values-1.f32'; p.unlink(); p.symlink_to((args.root / p.name).resolve())
            elif case == 'wrong-fixture':
                fixture = Path(folder) / 'bad-fixture'; raw = bytearray(args.fixture.read_bytes())
                raw[-1] ^= 1; fixture.write_bytes(raw)
            else:
                field, value = {'profile': ('profile', 'unknown'), 'tokens': ('tokens', [1, 7]),
                    'heads': ('key_heads', 32), 'dtype': ('dtype', 'BF16'), 'source': ('output_source', 'reference'),
                    'scope': ('whole_model_acceptance', True), 'scope-type': ('whole_model_acceptance', 0),
                    'fixture-sha': ('fixture_sha256', '0' * 64), 'extra-key': ('unlisted', False)}[case]
                manifest[field] = value; manifest_path.write_text(json.dumps(manifest))
            try: audit(root, fixture)
            except (ValueError, FileNotFoundError): pass
            else: raise ValueError('Delta accepted mutation: ' + case)
            shutil.rmtree(root)
    print(json.dumps({'cases': 1 + len(cases), 'all_nineteen_negative_rejected': True, 'positive': positive}, indent=2))


if __name__ == '__main__':
    main()
