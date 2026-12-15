"""用独立Decimal高精度生成F64词表诊断参考；不参与引擎运行。"""

from decimal import Decimal, localcontext
from pathlib import Path
import hashlib
import json
import struct


ROOT = Path(__file__).resolve().parent
# 每组为原始F32位与重复次数；所有位置都核验，不抽样大词表。
CASES = [
    ('dominant-tail', [(0, 1), (0xc2200000, 1)]),  # 0, -40
    ('dominant-tail-reversed', [(0xc2200000, 1), (0, 1)]),
    ('vocabulary-202048-tail', [(0, 1), (0xc2200000, 202047)]),
    ('vocabulary-248320-tail', [(0, 1), (0xc2200000, 248319)]),
    ('vocabulary-248320-tail-reversed', [(0xc2200000, 248319), (0, 1)]),
    ('uniform-202048', [(0x447a0000, 202048)]),  # 1000
    ('uniform-248320', [(0, 248320)]),
    ('equal-peaks-and-tail', [(0, 2), (0xc2200000, 65535)]),
    ('mixed-scales', [(0xc3c80000, 17), (0, 1), (0xc1a00000, 10001),
                      (0xbf800000, 3), (0xc2200000, 65537)]),
    ('near-unit-peaks', [(0x3f800000, 1), (0x3f800001, 2), (0x3f7fffff, 7)]),
    ('zero-and-f32-subnormal', [(0, 1), (0x80000000, 1), (1, 1), (0x80000001, 1)]),
    ('f32-extremes', [(0x7f7fffff, 1), (0xff7fffff, 1), (0, 1)]),
    ('single', [(0x3f800000, 1)]),
    ('masked', [(0xff800000, 3), (0, 1), (0xc2200000, 1024)]),
    ('masked-equal-peaks', [(0xff800000, 4), (0, 3), (0x80000000, 2)]),
]
for gap in [80, 100, 700, 740, 744, 745, 746, 800]:
    bits = struct.unpack('<I', struct.pack('<f', -gap))[0]
    CASES.append(('gap-' + str(gap), [(0, 1), (bits, 1)]))


def number(bits):
    return struct.unpack('<f', struct.pack('<I', bits))[0]


def f64_bits(value):
    return struct.unpack('<Q', struct.pack('<d', float(value)))[0]


def oracle(groups, precision):
    with localcontext() as context:
        context.prec = precision
        maximum = max(Decimal.from_float(number(bits)) for bits, _ in groups)
        # 逐组加权高精度求和，独立于C++逐元素F64累加及log1p实现。
        terms = []
        for bits, count in groups:
            value = Decimal.from_float(number(bits))
            delta = value - maximum
            terms.append(Decimal(count) * delta.exp() if delta >= -2000 else Decimal(0))
        normalizer = sum(terms, Decimal(0)).ln()
        return [f64_bits(Decimal.from_float(number(bits)) - maximum - normalizer)
                for bits, _ in groups]


def main():
    lines = ['/** @file', ' * @brief 独立Decimal 500/800位一致的完整词表logprob冻结参考。', ' */',
             '#pragma once', '#include <array>', '#include <cstddef>', '#include <cstdint>', '#include <span>',
             '#include <string_view>', 'namespace logprob_reference {',
             '/** @brief 一组相同原始F32与完整期望F64。 */',
             'struct Group {', '    uint32_t bits; ///< 原始F32位。',
             '    std::size_t count; ///< 连续重复元素数。',
             '    uint64_t expected; ///< 独立计算后最近偶数舍入的F64位。', '};',
             '/** @brief 独立词表及明确掩码策略。 */', 'struct Case {',
             '    std::string_view name; ///< 固定案例名。',
             '    std::span<const Group> groups; ///< 覆盖完整词表的连续分组。',
             '    std::span<const uint64_t> top; ///< 独立按分数及最小ID排序的最高候选。',
             '    bool allow_masks; ///< 是否明确允许负无穷。', '};']
    rows = []
    for index, (name, groups) in enumerate(CASES):
        expected = oracle(groups, 500)
        assert expected == oracle(groups, 800), name
        lines.append('/** @brief ' + name + '的完整分组参考。 */')
        lines.append('inline constexpr std::array case_' + str(index) + '{')
        for (bits, count), golden in zip(groups, expected):
            lines.append(f'    Group{{0x{bits:08x}u, {count}, 0x{golden:016x}ull}},')
        lines.append('};')
        scores = [number(bits) for bits, count in groups for _ in range(count)]
        top = sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:min(7, len(scores))]
        lines.append('/** @brief ' + name + '的独立最高候选ID。 */')
        lines.append('inline constexpr std::array<uint64_t, ' + str(len(top)) + '> top_' + str(index) +
                     '{' + ', '.join(str(i) for i in top) + '};')
        rows.append({'name': name, 'groups': [
            {'f32_bits': bits, 'count': count, 'f64_logprob_bits': golden}
            for (bits, count), golden in zip(groups, expected)], 'top_ids': top})
    lines.append('/** @brief 全部固定案例；每组的所有位置均验证。 */')
    lines.append('inline constexpr std::array cases{')
    for index, (name, groups) in enumerate(CASES):
        masks = any(bits == 0xff800000 for bits, _ in groups)
        lines.append(f'    Case{{"{name}", case_{index}, top_{index}, {str(masks).lower()}}},')
    lines += ['};', '} // namespace logprob_reference', '']
    data = '\n'.join(lines).encode()
    (ROOT / 'logprob_reference.hpp').write_bytes(data)
    result = {'oracle': 'Python decimal exp/ln, weighted groups, 500 and 800 decimal digits',
              'float_inputs': 'exact F32 via bit decoding and Decimal.from_float',
              'rounding': 'both precisions must produce identical F64 bits',
              'extreme_cutoff': 'delta<-2000 contributes less than N*exp(-2000); N<=248320, below half minimum F64 subnormal',
              'scalar_gate_ULP': 8, 'negative_reference_requires_negative_actual': True,
              'cases': rows, 'case_count': len(rows),
              'complete_values': sum(count for _, groups in CASES for _, count in groups),
              'unformatted_header_sha256': hashlib.sha256(data).hexdigest(),
              'model_or_GPU_executed': False}
    (ROOT / 'logprob_reference.json').write_text(json.dumps(result, indent=2) + '\n')
    print(result['case_count'], 'cases,', result['complete_values'], 'complete logprob elements')


if __name__ == '__main__':
    main()
