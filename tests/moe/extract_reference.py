#!/usr/bin/env python3
"""Export hash-verified external reference arrays; stdlib only, no inference.

This is test preparation outside the engine. Never regenerate expected values
from the implementation under test. Output is an ephemeral little-endian file.
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct

FIELDS = [
    ('ffn_moe_logits', 256, 'f32'), ('ffn_moe_probs', 256, 'f32'),
    ('ffn_moe_topk', 8, 'i32'), ('ffn_moe_weights_norm', 8, 'f32'),
    ('ffn_moe_down', 2048 * 8, 'f32'), ('ffn_moe_out', 2048, 'f32'),
    ('ffn_shexp', 2048, 'f32'), ('shared_expert_gate', 1, 'f32'),
    ('shared_expert_gate_sigmoid', 1, 'f32'), ('ffn_shexp_gated', 2048, 'f32'),
]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    if manifest['sha256'] != '3b46d1066bc91cc2d613e3bc22ce691dd77e6f0d33c9060690d24ce6de494375':
        raise ValueError('Unexpected model identity')
    rows = []
    for case in manifest['cases']:
        wanted = {f'{name}-{layer}' for name, _, _ in FIELDS for layer in range(40)}
        selected = [t for t in case['tensors'] if t['name'] in wanted]
        tensors = {t['name']: t for t in selected}
        if len(tensors) != len(selected) or tensors.keys() != wanted:
            raise ValueError('Missing or ambiguous MoE tensor names')
        for layer in range(40):
            arrays = []
            tokens = None
            for name, width, dtype in FIELDS:
                t = tensors[f'{name}-{layer}']
                ne, nb = t['ne'], t['nb']
                elements = 1
                for dim in ne:
                    elements *= dim
                if t['dtype'] != dtype or len(ne) != 4 or len(nb) != 4 or nb[0] != 4:
                    raise ValueError('Unexpected dtype/layout')
                if elements % width or t['logical_bytes'] != elements * 4:
                    raise ValueError('Unexpected logical shape')
                n = elements // width
                if tokens is not None and tokens != n:
                    raise ValueError('Inconsistent token counts')
                tokens = n
                path = Path(t['external_file'])
                raw = path.read_bytes()
                if len(raw) != t['bytes'] or hashlib.sha256(raw).hexdigest() != t['sha256']:
                    raise ValueError(f'Physical payload hash mismatch: {case["case"]}/{name}-{layer}')
                chunks = []
                for i3 in range(ne[3]):
                    for i2 in range(ne[2]):
                        for i1 in range(ne[1]):
                            offset = i3 * nb[3] + i2 * nb[2] + i1 * nb[1]
                            chunks.append(raw[offset:offset + ne[0] * 4])
                data = b''.join(chunks)
                if len(data) != elements * 4 or hashlib.sha256(data).hexdigest() != t['logical_sha256']:
                    raise ValueError(f'Logical payload hash mismatch: {case["case"]}/{name}-{layer}')
                arrays.append((data, width * 4))
            for token in range(tokens):
                rows.append(b''.join(data[token * stride:(token + 1) * stride] for data, stride in arrays))
    if not rows:
        raise ValueError('No reference rows')
    payload = b'MOEMAT01' + struct.pack('<I', len(rows)) + b''.join(rows)
    with args.output.open('xb') as out:
        out.write(payload)
    print(json.dumps({'rows': len(rows), 'bytes': len(payload), 'sha256': hashlib.sha256(payload).hexdigest(),
                      'scope': 'External fixed-model intermediate arrays; component tests only'}, indent=2))

if __name__ == '__main__':
    main()
