#!/usr/bin/env python3
"""独立读取固定外部参考和完整GPU输出，检查分数位、概率及加权PV误差界。"""
import argparse
from array import array
import hashlib
import json
import math
from pathlib import Path
import struct
import sys

FIXTURE_SHA = 'c1e8b9bfb35fbe94345ce8105378490a138999863608cb68d34fdc2e8839daa5'
EPS, TINY = 2 ** -23, 2 ** -149


def floats(data, count):
    """解码长度准确、全有限的小端F32。"""
    if len(data) != count * 4:
        raise ValueError('attention complete array bytes differ')
    values = array('f')
    values.frombytes(data)
    if sys.byteorder != 'little':
        values.byteswap()
    if any(not math.isfinite(x) for x in values):
        raise ValueError('attention nonfinite array')
    return values


def cases(fixture):
    """读取固定120例原始参考，不生成新参考或重新估计门限。"""
    fixture = Path(fixture)
    with fixture.open('rb') as file:
        if hashlib.file_digest(file, 'sha256').hexdigest() != FIXTURE_SHA:
            raise ValueError('attention original fixture SHA differs')
        file.seek(0)
        if file.read(12) != b'ATTF3201' + struct.pack('<I', 120):
            raise ValueError('attention original fixture header differs')
        for index in range(120):
            heads, dim, count = struct.unpack('<III', file.read(12))
            if not 0 < heads <= 10 or not 0 < dim <= 128 or not 0 < count <= 4096:
                raise ValueError('attention original fixture shape differs')
            file.seek((heads * dim + count * heads * dim) * 4, 1)  # Q和K由完整固定分数检验。
            values = floats(file.read(count * heads * dim * 4), count * heads * dim)
            scores = file.read(heads * count * 4)
            probabilities = floats(file.read(heads * count * 4), heads * count)
            output = floats(file.read(heads * dim * 4), heads * dim)
            if dim == 128:
                yield index, heads, count, values, scores, probabilities, output
        if file.read(1):
            raise ValueError('attention original fixture has trailing bytes')


def audit(root, fixture):
    """按完整数组比较，使用独立F64加权和及固定概率/扰动/舍入门限。"""
    root = Path(root)
    inventory = set()
    samples = qk_values = pv_values = 0
    maximum_probability_error = maximum_output_error = 0.0
    for index, heads, count, values, expected_scores, gold_p, gold_v in cases(fixture):
        data = {}
        for kind, size in [('scores', heads * count), ('probabilities', heads * count), ('values', heads * 128)]:
            name = f'case-{index}-{kind}.f32'
            inventory.add(name)
            payload = (root / name).read_bytes()
            data[kind] = floats(payload, size)
            if kind == 'scores' and payload != expected_scores:
                raise ValueError('attention complete QK bits differ')
        scores, own_p, own_v = (data[k] for k in ('scores', 'probabilities', 'values'))
        for i, probability in enumerate(own_p):
            error = abs(probability - gold_p[i])
            if not 0 <= probability <= 1 or error > 8 * EPS * gold_p[i] + 4 * TINY:
                raise ValueError('attention external probability bound differs')
            maximum_probability_error = max(maximum_probability_error, error)
        operations = (count if count < 32 else math.ceil(count / 4)) + 3
        gamma = operations * EPS / (1 - operations * EPS)
        for head in range(heads):
            probabilities = own_p[head * count:(head + 1) * count]
            gold = gold_p[head * count:(head + 1) * count]
            row = scores[head * count:(head + 1) * count]
            maximum = max(row)
            exponents = [math.exp(x - maximum) for x in row]
            total = math.fsum(exponents)
            probability_bound = (math.ceil(count / 4) + 12) * EPS
            if abs(math.fsum(probabilities) - 1) > probability_bound:
                raise ValueError('attention probability normalization differs')
            for p, exponent in zip(probabilities, exponents, strict=True):
                ideal = exponent / total
                if abs(p - ideal) > probability_bound * ideal + 4 * TINY:
                    raise ValueError('attention independent F64 probability bound differs')
            for dim in range(128):
                column = [values[(t * heads + head) * 128 + dim] for t in range(count)]
                products = [p * v for p, v in zip(probabilities, column, strict=True)]
                own_mass = math.fsum(abs(x) for x in products)
                gold_mass = math.fsum(abs(p * v) for p, v in zip(gold, column, strict=True))
                perturbation = math.fsum(abs(a - b) * abs(v) for a, b, v in zip(probabilities, gold, column, strict=True))
                actual, expected = own_v[head * 128 + dim], gold_v[head * 128 + dim]
                if abs(actual - math.fsum(products)) > gamma * own_mass + 4 * count * TINY:
                    raise ValueError('attention independent F64 own-probability PV bound differs')
                error = abs(actual - expected)
                if error > perturbation + gamma * (own_mass + gold_mass) + 4 * count * TINY:
                    raise ValueError('attention complete external PV perturbation bound differs')
                maximum_output_error = max(maximum_output_error, error)
        samples += 1
        qk_values += heads * count
        pv_values += heads * 128
    if {str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()} != inventory:
        raise ValueError('attention exact output inventory differs')
    if (samples, qk_values, pv_values, len(inventory)) != (105, 404602, 72960, 315):
        raise ValueError('attention complete reference coverage differs')
    return {'cases': samples, 'qk_values_bit_exact': qk_values, 'complete_pv_values': pv_values,
            'files': len(inventory), 'all_probability_and_pv_bounds_passed': True,
            'probability_max_abs': maximum_probability_error, 'output_max_abs': maximum_output_error,
            'model_attention_on_gpu': False, 'whole_model_acceptance': False, 'performance_acceptance': False}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('fixture', type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.root, args.fixture), indent=2))
