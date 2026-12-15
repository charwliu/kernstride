#!/usr/bin/env python3
"""独立重建GPU路由全输入域计划，核验固定F64界、概率平局、权重和设备缩放原始位。"""
import argparse
import json
import math
from pathlib import Path
import struct

PROFILE = 'msl400-range-exp-sequential-f32-topk-id-v1'
EPS, U, TINY = 2.0**-23, 2.0**-24, 2.0**-149


def need(condition, message):
    if not condition:
        raise ValueError(message)


def f32(value):
    return struct.unpack('<f', struct.pack('<f', value))[0]


def pack(values):
    return struct.pack('<' + 'f' * len(values), *values)


def unpack(raw):
    return struct.unpack('<' + 'f' * (len(raw) // 4), raw)


def planned(fixture=None):
    """独立重建全部实际输入，包含精确次正规位及64位随机状态截断。"""
    def rows(values, k, source=0):
        raw = pack(values)
        return [(len(values), k, policy, source, raw) for policy in (0, 1)]

    result = []
    for n in range(1, 257):
        values = [((i * 137 + n * 29) % 521 - 260) / 16 for i in range(n)]
        for k in sorted({1, max(1, n // 2), n}):
            result.extend(rows(values, k))
        result.extend(rows([0.0 if i % 2 == 0 else -0.0 for i in range(n)], n))
    largest = unpack(bytes.fromhex('ffff7f7f'))[0]
    edges = [[-largest, largest, 0, -largest, largest], [largest] * 3, [-largest] * 2,
             [0, TINY, -TINY, -0.0], [0, -104.0, -103.972076416015625, -80, -16],
             [0, 2.0**-25, -2.0**-25], [1.0, unpack(bytes.fromhex('0100803f'))[0],
                                       unpack(bytes.fromhex('ffff7f3f'))[0]]]
    for values in edges:
        result.extend(rows(values, 1))
        result.extend(rows(values, len(values)))
    state = 0xd62a91c75f310b83
    mask = 2**64 - 1
    for iteration in range(128):
        values = []
        while len(values) < 1 + iteration * 73 % 256:
            state = (state ^ (state << 13)) & mask
            state = (state ^ (state >> 7)) & mask
            state = (state ^ (state << 17)) & mask
            value = struct.unpack('<f', struct.pack('<I', state & 0xffffffff))[0]
            if math.isfinite(value):
                values.append(value)
        result.extend(rows(values, min(6, len(values))))
    need(len(result) == 2324, 'synthetic plan case inventory')
    if fixture is not None:
        raw = Path(fixture).read_bytes()
        need(raw[:8] == b'DSRIN001' and len(raw) == 12 + 374 * 64 * 4, 'actual fixture size/magic')
        need(struct.unpack_from('<I', raw, 8)[0] == 374, 'actual fixture row inventory')
        for i in range(374):
            values = unpack(raw[12 + i * 256:12 + (i + 1) * 256])
            result.extend(rows(values, 6, 1))
    return result


def limits(logits):
    """F64指数及顺序F32归约/除法的执行前固定界。"""
    maximum = max(logits)
    differences = [float(x) - maximum for x in logits]
    exponent = [math.exp(d) for d in differences]
    errors = [32 * EPS * (1 + abs(d)) * e + 16 * TINY for d, e in zip(differences, exponent)]
    total, error_sum = math.fsum(exponent), math.fsum(errors)
    steps = len(logits) - 1
    gamma = steps * U / (1 - steps * U)
    sum_bound = error_sum + gamma * (total + error_sum) + steps * TINY
    need(total > sum_bound, 'bound denominator invalid')
    probabilities = [x / total for x in exponent]
    bounds = [(1 + U) * (e + p * sum_bound) / (total - sum_bound) + U * p + TINY
              for e, p in zip(errors, probabilities)]
    return probabilities, bounds


def audit(root, fixture=None):
    root = Path(root)
    manifest = json.loads((root / 'manifest.json').read_text())
    plan = planned(fixture)
    need(manifest == {'profile': PROFILE, 'cases': len(plan), 'real_input_rows': 374 if fixture else 0,
                      'all_widths': 256, 'whole_model_acceptance': False, 'performance_acceptance': False},
         'routing manifest inventory/identity')
    raw = (root / 'cases.bin').read_bytes()
    need(raw[:8] == b'DSROUTE1', 'routing capture magic')
    offset = 8

    def read(size):
        nonlocal offset
        value = raw[offset:offset + size]
        need(len(value) == size, 'truncated complete routing arrays')
        offset += size
        return value

    maximum, probability_values, weights, scales = 0.0, 0, 0, 0
    for case, (n, k, policy, source, expected) in enumerate(plan):
        header = struct.unpack('<7I', read(28))
        need(header == (n, k, policy, source, k // 2, 17, 0), 'routing header/order/inventory')
        input_raw = read(n * 4)
        need(input_raw == expected, 'routing complete input differs from independent plan')
        logits = unpack(input_raw)
        p_raw, w_raw, id_raw = read(n * 4), read(k * 4), read(k * 4)
        probabilities, actual_weights = unpack(p_raw), unpack(w_raw)
        ids = struct.unpack('<' + 'I' * k, id_raw)
        scale_in, scale_out = read(17 * 4), read(17 * 4)
        need(all(math.isfinite(x) for x in (*logits, *probabilities, *actual_weights)), 'nonfinite routing array')
        need(all(0 <= p <= 1 and not math.copysign(1, p) < 0 for p in probabilities), 'probability range/zero sign')
        ideal, bounds = limits(logits)
        for actual, reference, bound in zip(probabilities, ideal, bounds):
            difference = abs(actual - reference)
            need(difference <= bound, f'original probability bound failed case {case}')
            maximum = max(maximum, difference)
        need(abs(math.fsum(probabilities) - 1) <= math.fsum(bounds) + 16 * 2.0**-52, 'probability total bound')
        expected_ids = sorted(range(n), key=lambda i: (-probabilities[i], i))[:k]
        need(list(ids) == expected_ids, 'actual probability top-k / tie ID order')
        selected_sum = 0.0
        for i in ids:
            selected_sum = f32(selected_sum + probabilities[i])
        expected_weights = [f32(probabilities[i] / selected_sum) if policy else probabilities[i] for i in ids]
        need(w_raw == pack(expected_weights), 'weight policy exact F32 bits')
        scale_expected = [0.0, -0.0, TINY, -TINY, 2.0**-126, -2.0**-126, 1, -1, 2, -2,
                          .25, -.25, 128, -128, .125, .5, 4]
        need(scale_in == pack(scale_expected), 'scale complete input inventory')
        scaled = pack([f32(x * actual_weights[k // 2]) for x in scale_expected])
        need(scale_out == scaled, 'device resident weight product IEEE bits / signed zero')
        probability_values += n
        weights += k
        scales += 17
    need(offset == len(raw), 'trailing routing capture data')
    return {'status': 'GPU_ROUTING_COMPONENT_ORIGINAL_BOUNDS_AND_DEVICE_WEIGHTS_VERIFIED',
            'profile': PROFILE, 'cases': len(plan), 'complete_probability_values': probability_values,
            'complete_selected_weights': weights, 'exact_device_scale_values': scales,
            'real_input_rows': 374 if fixture else 0, 'maximum_same_input_probability_abs': maximum,
            'full_model_gpu_routing': False, 'whole_model_acceptance': False, 'performance_acceptance': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture', type=Path)
    parser.add_argument('--real-rows', type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.capture, args.real_rows), indent=2))


if __name__ == '__main__':
    main()
