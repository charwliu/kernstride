#!/usr/bin/env python3
"""同输入GPU/Torch路由均使用组件原F64界；两者之差使用事先确定的三角不等式。"""
import math

from verify_routing_payload_v1 import limits, pack

REFERENCE = 'Torch2.6 CPU softmax(F32), stable descending argsort, original probability gather'
BOUND = 'original-routing-f64-bound-per-implementation; pairwise-triangle-2B-v1'


def check_rows(scores, actual, ids, weights, reference, reference_ids, reference_weights):
    """比较全部64专家概率，分别验证本实现的实际概率top-k与权重原始位。"""
    rows, tail = divmod(len(scores), 64)
    if (not rows or tail or any(len(a) != rows * 64 for a in (actual, reference))
            or any(len(a) != rows * 6 for a in (ids, weights, reference_ids, reference_weights))):
        raise ValueError('Torch routing complete row/shape differs')
    if any(not math.isfinite(v) for a in (scores, actual, ids, weights, reference, reference_ids, reference_weights) for v in a):
        raise ValueError('Torch routing nonfinite input/output')
    maximum_gpu = maximum_reference = maximum_pair = 0.0
    differences = []
    for row in range(rows):
        offset, selected = row * 64, row * 6
        ideal, bounds = limits(scores[offset:offset + 64])
        gpu, ref = actual[offset:offset + 64], reference[offset:offset + 64]
        for values, chosen, scaled in ((gpu, ids[selected:selected + 6], weights[selected:selected + 6]),
                                       (ref, reference_ids[selected:selected + 6], reference_weights[selected:selected + 6])):
            if any(p < 0 or p > 1 or math.copysign(1, p) < 0 for p in values):
                raise ValueError('Torch routing probability domain/sign differs')
            expected = sorted(range(64), key=lambda i: (-values[i], i))[:6]
            if list(chosen) != expected or pack(scaled) != pack([values[i] for i in expected]):
                raise ValueError('Torch routing actual probability top-k/tie/weight bits differ')
            if abs(math.fsum(values) - 1) > math.fsum(bounds) + 16 * 2**-52:
                raise ValueError('Torch routing complete probability total bound')
        for g, r, i, b in zip(gpu, ref, ideal, bounds, strict=True):
            if abs(g-i) > b or abs(r-i) > b or abs(g-r) > 2*b:
                raise ValueError('Torch routing original F64/triangle bound failed')
            maximum_gpu = max(maximum_gpu, abs(g-i))
            maximum_reference = max(maximum_reference, abs(r-i))
            maximum_pair = max(maximum_pair, abs(g-r))
        if list(ids[selected:selected + 6]) != list(reference_ids[selected:selected + 6]):
            differences.append(row)
    return {'rows': rows, 'probability_values': rows * 64, 'weight_values': rows * 6,
            'maximum_gpu_vs_f64_abs': maximum_gpu, 'maximum_torch_vs_f64_abs': maximum_reference,
            'maximum_gpu_vs_torch_abs': maximum_pair,
            'different_ordered_id_rows_diagnostic': differences, 'cross_implementation_id_equality_required': False,
            'original_probability_bounds_verified': True, 'pairwise_bound': BOUND,
            'actual_probability_topk_ties_and_weight_bits_verified': True}
