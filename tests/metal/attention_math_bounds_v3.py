#!/usr/bin/env python3
"""同输入注意力的独立F64数学界；每头只求一次最大值，避免概率核验的平方复杂度。

保持v2全部数值运算、门限和返回结果；既有冻结采集继续绑定原v2源码。
本模块仅计算数学界，不替代运行库、模型、来源或完整执行审计。
"""
import math
import struct


def check_case(q, keys, history, scores, p, reference, actual, token):
    """独立F64数学界；只读实际案例数组，不调用Torch或引擎算子。"""
    if type(token) is not int or not 1 <= token <= 4096:
        raise ValueError('External attention token domain differs')
    if any(not math.isfinite(x) for data in (q, keys, history, scores, p, reference, actual) for x in data):
        raise ValueError('External attention nonfinite case')
    eps, tiny = 2 ** -23, 2 ** -149
    scale = struct.unpack('<f', struct.pack('<I', 0x413504f3))[0]
    if any(len(x) != 1280 for x in (q, actual, reference)) or len(scores) != token * 10 or len(p) != token * 10 or len(keys) != token * 1280 or len(history) != token * 1280:
        raise ValueError('External attention complete real shape differs')
    gamma_qk = 130 * eps / (1 - 130 * eps)
    operations = (token if token < 32 else math.ceil(token / 4)) + 3
    gamma_pv = operations * eps / (1 - operations * eps)
    case_maximum = 0.0
    for head in range(10):
        row = scores[head * token:(head + 1) * token]
        probabilities = p[head * token:(head + 1) * token]
        for t in range(token):
            products = [float(q[head * 128 + d]) * keys[(t * 10 + head) * 128 + d] for d in range(128)]
            ideal = math.fsum(products) / scale
            mass = math.fsum(abs(x) for x in products) / scale
            if abs(row[t] - ideal) > gamma_qk * (mass + abs(ideal)) + 130 * tiny:
                raise ValueError('External attention full real QK independent F64 dot bound differs')
        row_maximum = max(row)
        exponents = [math.exp(float(x) - row_maximum) for x in row]
        denominator = math.fsum(exponents)
        p_bound = (math.ceil(token / 4) + 12) * eps
        if abs(math.fsum(probabilities) - 1) > p_bound:
            raise ValueError('External attention full probability sum differs')
        for probability, exponent in zip(probabilities, exponents, strict=True):
            ideal = exponent / denominator
            if not 0 <= probability <= 1 or abs(probability - ideal) > p_bound * ideal + 4 * tiny:
                raise ValueError('External attention full probability independent F64 bound differs')
        for d in range(128):
            column = [float(history[(t * 10 + head) * 128 + d]) for t in range(token)]
            mass = math.fsum(probability * abs(v) for probability, v in zip(probabilities, column, strict=True))
            ideal = math.fsum(probability * v for probability, v in zip(probabilities, column, strict=True))
            i = head * 128 + d
            if abs(reference[i] - ideal) > gamma_pv * mass + 4 * token * tiny:
                raise ValueError('External attention full reference PV independent F64 bound differs')
            perturbation = math.fsum((8 * eps * probability + 4 * tiny) * abs(v)
                                    for probability, v in zip(probabilities, column, strict=True))
            error = abs(float(actual[i]) - reference[i])
            if error > perturbation + gamma_pv * (2 * mass + perturbation) + 4 * token * tiny:
                raise ValueError('External attention complete GPU output probability/rounding bound differs')
            case_maximum = max(case_maximum, error)
    return case_maximum
