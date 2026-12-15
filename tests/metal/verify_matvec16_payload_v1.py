#!/usr/bin/env python3
"""重建固定输入，以Python任意精度整数逐操作舍入，独立验证ARM16 GPU的完整采集。"""
import argparse
from array import array
import hashlib
import json
from pathlib import Path
import sys

from verify_conv_payload_v1 import add, multiply
from verify_fma_output_v1 import reference as fma

WIDTHS = (1, 2, 3, 4, 5, 7, 8, 12, 15, 16, 17, 19, 20, 21, 31, 32, 33,
          63, 64, 65, 127, 128, 129, 255, 256, 257, 2047, 2048, 2049, 4097)


def inputs():
    """只按固定协议生成输入；不从待审计输出推导期望值。"""
    seed = 0x10325476

    def next_word():
        nonlocal seed
        seed = (seed * 1664525 + 1013904223) & 0xffffffff
        return (seed & 0x807fffff) | ((80 + (seed >> 24) % 81) << 23)

    for storage in ('F32', 'BF16'):
        for width in WIDTHS:
            x = [next_word() for _ in range(width)]
            w = [next_word() for _ in range(7 * width)]
            if storage == 'BF16':
                w = [((v + 0x7fff + ((v >> 16) & 1)) >> 16) << 16 for v in w]
            yield storage, 7, x, w
    for rows in (1, 256):
        yield 'F32', rows, [next_word() for _ in range(2048)], [next_word() for _ in range(rows * 2048)]
    for width in (17, 20):
        x, w = [0] * width, [0] * width
        x[0], w[0] = 0x3f800000, 0xbf800000
        x[16], w[16] = 0x3f7ffffe, 0x3f800001
        yield 'F32', 1, x, w
    domain = (0, 0x80000000, 1, 0x80000001, 0x007fffff, 0x807fffff,
              0x00800000, 0x80800000, 0x3f800000, 0xbf800000, 0x7f7fffff, 0xff7fffff)
    for width in (1, 4, 16, 17, 20):
        w = [0] * (len(domain) * width)
        for row, word in enumerate(domain):
            w[row * width + width - 1] = word
        yield 'F32', len(domain), [0x3f000000] * width, w


def dot(x, w, arm16=True):
    """各次FMA、加法、乘法独立最近偶数舍入，保留尾部与有符号零语义。"""
    lanes = [0] * (16 if arm16 else 64)
    full = len(x) - len(x) % len(lanes)
    for i in range(full):
        lane = i % len(lanes)
        lanes[lane] = fma(w[i], x[i], lanes[lane])
    if arm16:
        for i in range(4):
            lanes[i] = add(add(lanes[i], lanes[i + 8]), add(lanes[i + 4], lanes[i + 12]))
        result = add(add(lanes[0], lanes[1]), add(lanes[2], lanes[3]))
        tail = len(x) - len(x) % 4
        for i in range(full, tail):
            result = add(result, multiply(w[i], x[i]))
    else:
        for stride in (32, 16, 8, 4):
            for i in range(stride):
                lanes[i] = add(lanes[i], lanes[i + stride])
        result = add(add(add(lanes[0], lanes[1]), lanes[2]), lanes[3])
        tail = full
    for i in range(tail, len(x)):
        result = fma(w[i], x[i], result)
    return result if arm16 else add(0, result)


def audit(folder):
    """拒绝输入、文件清单、形状及任一输出位不符；不推断整模型或性能验收。"""
    folder = Path(folder)
    if sys.byteorder != 'little':
        raise ValueError('ARM16 capture reader requires little endian')
    cases = list(inputs())
    expected_files = {'manifest.json'} | {
        f'case-{i}-{name}.f32' for i in range(len(cases))
        for name in ('input', 'weights', 'host', 'resident', 'slice', 'slice-resident')}
    if {p.name for p in folder.iterdir()} != expected_files:
        raise ValueError('ARM16 complete capture inventory differs')
    manifest = json.loads((folder / 'manifest.json').read_text())
    descriptors = [{'index': i, 'rows': rows, 'columns': len(x), 'first_row': int(rows > 1),
                    'slice_rows': rows - int(rows > 1), 'storage': storage}
                   for i, (storage, rows, x, _) in enumerate(cases)]
    if (not isinstance(manifest, dict) or set(manifest) != {'schema', 'cases', 'different_from64'}
            or manifest['schema'] != 'matvec16-ieee-v1'
            or type(manifest['different_from64']) is not int or manifest['different_from64'] <= 0
            or json.dumps(manifest['cases'], sort_keys=True) != json.dumps(descriptors, sort_keys=True)):
        raise ValueError('ARM16 capture descriptor/schema/type differs')
    descriptions, identities = [], {}
    differences64 = values = 0

    def exact(name, expected):
        path = folder / name
        if path.is_symlink():
            raise ValueError('ARM16 capture symlink')
        raw = path.read_bytes()
        own = array('I'); own.frombytes(raw)
        if list(own) != expected:
            raise ValueError('ARM16 complete integer bit mismatch: ' + name)
        identities[name] = {'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()}

    for i, (storage, rows, x, w) in enumerate(cases):
        width, first = len(x), int(rows > 1)
        descriptions.append({'index': i, 'rows': rows, 'columns': width, 'first_row': first,
                             'slice_rows': rows - first, 'storage': storage})
        exact(f'case-{i}-input.f32', x)
        exact(f'case-{i}-weights.f32', w)
        expected = [dot(x, w[row * width:(row + 1) * width]) for row in range(rows)]
        differences64 += sum(expected[row] != dot(x, w[row * width:(row + 1) * width], False) for row in range(rows))
        for suffix in ('host', 'resident'):
            exact(f'case-{i}-{suffix}.f32', expected)
        for suffix in ('slice', 'slice-resident'):
            exact(f'case-{i}-{suffix}.f32', expected[first:])
        values += 2 * rows + 2 * (rows - first)
    expected_manifest = {'schema': 'matvec16-ieee-v1', 'cases': descriptions, 'different_from64': differences64}
    # 规范JSON比较同时拒绝bool冒充整数或浮点冒充整数。
    if json.dumps(manifest, sort_keys=True) != json.dumps(expected_manifest, sort_keys=True) or not differences64:
        raise ValueError('ARM16 manifest/schema/type or arithmetic discriminator differs')
    raw = (folder / 'manifest.json').read_bytes()
    identities['manifest.json'] = {'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()}
    return {'status': 'ARM16_COMPLETE_INPUTS_AND_OUTPUTS_INTEGER_VERIFIED', 'cases': len(cases),
            'output_values': values, 'different_from64': differences64, 'files': identities,
            'arithmetic': 'unbounded integer FMA/add/multiply, nearest-even after each reference operation',
            'whole_model_acceptance': False, 'performance_acceptance': False, 'full_gpu_tensor_graph': False}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture', type=Path)
    print(json.dumps(audit(parser.parse_args().capture), indent=2))
