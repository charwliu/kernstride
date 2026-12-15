"""独立流式复读MXFP8算术v3：整数RNE oracle、固定输入计划及全部256码decode。

只读取CPU文件，不导入producer、不运行模型/GPU。--output只能是捕获目录外的新文件。
--self-test仅检查本读者的整数舍入、signed zero、decode和标准mt19937状态。
"""
import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import stat
import struct
import sys

SEED = 0x61C88647
RANDOM_PAIRS = 1 << 20
U32 = 0xFFFFFFFF


def need(condition, message):
    if not condition:
        raise ValueError(message)


def exact(actual, expected, label):
    need(type(actual) is type(expected), label + ': type')
    if type(expected) is dict:
        need(actual.keys() == expected.keys(), label + ': keys')
        for key in expected:
            exact(actual[key], expected[key], label + '.' + key)
    elif type(expected) in (list, tuple):
        need(len(actual) == len(expected), label + ': length')
        for i, value in enumerate(expected):
            exact(actual[i], value, label + f'[{i}]')
    else:
        need(actual == expected, label + ': value')


def strict_json(data):
    def pairs(rows):
        result = {}
        for key, value in rows:
            need(key not in result, 'Duplicate JSON key')
            result[key] = value
        return result
    def reject(value):
        raise ValueError('Unexpected float/constant: ' + value)
    def integer(value):
        number = int(value)
        need(0 <= number <= (1 << 64) - 1, 'JSON uint64 range')
        return number
    return json.loads(data.decode('utf-8'), object_pairs_hook=pairs,
                      parse_float=reject, parse_constant=reject, parse_int=integer)


def stamp(info):
    return (info.st_dev, info.st_ino, info.st_mode, info.st_nlink, info.st_size,
            info.st_mtime_ns, info.st_ctime_ns)


def regular(path):
    info = path.lstat()
    need(stat.S_ISREG(info.st_mode) and info.st_nlink == 1, 'Single-link regular input: ' + str(path))
    return info


@contextmanager
def guarded_fd(path):
    first = regular(path)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    primary = None
    try:
        need(stamp(os.fstat(fd)) == stamp(first), 'Replaced before open')
        yield fd
    except BaseException as failure:
        primary = failure
        raise
    finally:
        cleanup = None
        def postcheck():
            need(stamp(first) == stamp(os.fstat(fd)) == stamp(path.lstat()), 'File changed during read')
        for operation in (postcheck, lambda: os.close(fd)):
            try:
                operation()
            except BaseException as failure:
                earlier = primary if primary is not None else cleanup
                if earlier is None:
                    cleanup = failure
                else:
                    earlier.add_note('reader finalization: ' + repr(failure))
        if primary is None and cleanup is not None:
            raise cleanup


def read_exact(fd, size):
    chunks, total = [], 0
    while total < size:
        block = os.read(fd, min(1 << 20, size - total))
        need(bool(block), 'Truncated payload')
        chunks.append(block)
        total += len(block)
    return b''.join(chunks)


def read_small(path):
    info = regular(path)
    need(info.st_size <= 1 << 20, 'Metadata exceeds bound')
    with guarded_fd(path) as fd:
        data = read_exact(fd, info.st_size)
        need(not os.read(fd, 1), 'Metadata tail')
    return data


def tree(root):
    need(stat.S_ISDIR(root.lstat().st_mode), 'Ordinary root required')
    result = {str(root): stamp(root.lstat())}
    for path in root.iterdir():
        result[str(path)] = stamp(regular(path))
    need(set(p.name for p in root.iterdir()) == {'inputs.u32', 'outputs.u32', 'summary.json', 'manifest.json'},
         'Exact four-file capture set required')
    return result


def round_shift(number, shift):
    if shift <= 0:
        return number << -shift
    quotient, remainder = divmod(number, 1 << shift)
    half = 1 << (shift - 1)
    return quotient + int(remainder > half or (remainder == half and quotient & 1))


def pack(number, power, sign):
    """任意精确二进制整数×2^power，直接按RNE打包F32，不经主机浮点运算。"""
    if not number:
        return sign
    high = number.bit_length() - 1
    exponent = high + power
    if exponent < -126:
        return sign | round_shift(number, -(power + 149))
    q = round_shift(number, high - 23)
    if q >= 1 << 24:
        q >>= 1
        exponent += 1
    if exponent > 127:
        return sign | 0x7F800000
    return sign | ((exponent + 127) << 23) | (q & 0x7FFFFF)


def components(bits):
    exponent, fraction = (bits >> 23) & 255, bits & 0x7FFFFF
    return ((1 << 23) | fraction, exponent - 150) if exponent else (fraction, -149)


def add(a, b):
    if not a & 0x7FFFFFFF and not b & 0x7FFFFFFF:
        return a & b & 0x80000000
    ma, pa = components(a)
    mb, pb = components(b)
    power = min(pa, pb)
    left = (-ma if a >> 31 else ma) << (pa - power)
    right = (-mb if b >> 31 else mb) << (pb - power)
    total = left + right
    return pack(abs(total), power, 0x80000000 if total < 0 else 0)


def multiply(a, b):
    ma, pa = components(a)
    mb, pb = components(b)
    return pack(ma * mb, pa + pb, (a ^ b) & 0x80000000)


def finite(bits):
    return bits & 0x7F800000 != 0x7F800000


def oracle(a, b):
    if not finite(a) or not finite(b):
        return 0, 0, 0
    plus, times = add(a, b), multiply(a, b)
    return (plus if finite(plus) else 0, times if finite(times) else 0,
            int(finite(plus)) | (int(finite(times)) << 1))


def decode(code):
    """独立ldexp解码，全部非零结果均可精确表示；不是其他FP8格式的NaN约定。"""
    exponent, fraction = (code >> 3) & 15, code & 7
    significand = 8 + fraction if exponent else fraction
    value = math.ldexp(significand, exponent - 10 if exponent else -9)
    if code & 128:
        value = -value
    return struct.unpack('<I', struct.pack('<f', value))[0]


def specials():
    values = {0, 1, 2, 0x003FFFFF, 0x00400000, 0x007FFFFE, 0x007FFFFF,
              0x3FC00000, 0x7F800000, 0x7F800001, 0x7FC00000}
    for exponent in (1, 24, 25, 26, 63, 64, 65, 103, 126, 127, 128, 190, 191, 254):
        values.update((exponent << 23) | fraction for fraction in (0, 1, 0x7FFFFF))
    return sorted(values | {x | 0x80000000 for x in values})


def cpp_random(seed):
    """使用标准MT19937单整数初始化状态，而非Python不同的init_by_array seed接口。"""
    state = [seed]
    for i in range(1, 624):
        previous = state[-1]
        state.append((1812433253 * (previous ^ (previous >> 30)) + i) & U32)
    rng = random.Random(0)
    rng.setstate((3, tuple(state + [624]), None))
    return rng


def input_plan():
    values = specials()
    ordinal = 0
    for a in values:
        for b in values:
            yield a, b, 1
            if ordinal % 5 == 0:
                yield a, b, 0
            ordinal += 1
    for code in range(256):
        yield code, 0x3F800000, 1
    rng = cpp_random(SEED)
    for _ in range(RANDOM_PAIRS):
        a, b, decision = (rng.getrandbits(32) for _ in range(3))
        yield a, b, int(decision % 5 != 0)


def payload_pass(root, count):
    ip, op = root / 'inputs.u32', root / 'outputs.u32'
    need(regular(ip).st_size == count * 12 and regular(op).st_size == count * 40, 'Whole raw lengths required')
    plan = input_plan()
    hashes = [hashlib.sha256(), hashlib.sha256()]
    stats = {'initial_valid_false_cases': 0, 'native_add_replay_cases': 0,
             'native_multiply_replay_cases': 0, 'directed_nonreplay_checks': 0}
    decoded = [decode(code) for code in range(256)]
    seen = 0
    with guarded_fd(ip) as inf, guarded_fd(op) as outf:
        for first in range(0, count, 8192):
            rows = min(8192, count - first)
            ib, ob = read_exact(inf, rows * 12), read_exact(outf, rows * 40)
            hashes[0].update(ib)
            hashes[1].update(ob)
            for offset, (inputs, outputs) in enumerate(zip(struct.iter_unpack('<3I', ib), struct.iter_unpack('<10I', ob))):
                index = first + offset
                need(inputs == next(plan), f'Fixed input plan differs at {index}')
                a, b, valid = inputs
                plus, times, flags = oracle(a, b)
                expected = (plus, times, plus, times, flags, flags) if valid else (0,) * 6
                need(outputs[:6] == expected, f'Exact GPU/old/oracle differs at {index}')
                replay = outputs[8]
                need(not replay & ~3, 'Unknown replay bits')
                if not replay & 1:
                    need(flags & 1 and outputs[6] == plus, f'Native add published invalid/different bits at {index}')
                if not replay & 2:
                    need(flags & 2 and outputs[7] == times, f'Native multiply published invalid/different bits at {index}')
                need(outputs[9] == decoded[a & 255], f'FP8 decode differs at {index}')
                seen |= 1 << (a & 255)
                stats['initial_valid_false_cases'] += not valid
                stats['native_add_replay_cases'] += bool(replay & 1)
                stats['native_multiply_replay_cases'] += bool(replay & 2)
                directed = ((a == 0x3F800001 and b in (0x3FC00000, 0x33800000)) or
                            (a == 0xBF800001 and b in (0x3FC00000, 0xB3800000)))
                if directed:
                    stats['directed_nonreplay_checks'] += 1
                    need(replay == 0, 'Directed native RNE cases must execute without replay')
        need(not os.read(inf, 1) and not os.read(outf, 1), 'Unexpected raw tail')
    need(next(plan, None) is None and seen.bit_count() == 256, 'Complete plan and all256 decode coverage required')
    stats.update(inputs_sha256=hashes[0].hexdigest(), outputs_sha256=hashes[1].hexdigest())
    return stats


def verify(root):
    root = Path(root)
    source = Path(__file__).resolve()
    source_identity = (stamp(regular(source)), hashlib.sha256(read_small(source)).hexdigest())
    before = tree(root)
    summary = strict_json(read_small(root / 'summary.json'))
    exact(strict_json(read_small(root / 'manifest.json')), summary, 'Published summary')
    need(type(summary) is dict and type(summary.get('device')) is str and summary['device'], 'Device string required')
    need(type(summary.get('library_sha256')) is str and re.fullmatch(r'[0-9a-f]{64}', summary['library_sha256']), 'Library SHA required')
    values = specials()
    pairs = len(values) ** 2
    count = pairs + (pairs + 4) // 5 + 256 + RANDOM_PAIRS
    first = payload_pass(root, count)
    second = payload_pass(root, count)
    exact(second, first, 'Two complete payload passes')
    expected = dict(schema='mxfp8-arithmetic-v3', passed=True, device=summary['device'],
                    library_sha256=summary['library_sha256'], cases=count, special_values=values,
                    special_cartesian_pairs=pairs, random_pairs=RANDOM_PAIRS, decode_sweep_rows=256,
                    mt19937_seed=SEED, mismatching_rows=0, first_mismatch=None,
                    input_words_per_row=3, output_words_per_row=10,
                    flags_layout='bit0=add_valid;bit1=multiply_valid;independent initial_valid',
                    native_layout='words6/7=nativeAdd/nativeMul;word8 replay bits0/1;word9=decode(a&255)',
                    native_CPU_initial_valid=True, replayed_native_temporaries_unconstrained=True,
                    input_bytes=count*12, output_bytes=count*40,
                    CPU_FE_TONEAREST_and_non_FTZ_preflight=True, fast_old_and_CPU_bitwise_equal=True,
                    performance_acceptance=False, whole_model_acceptance=False, portable_GPU_RNE_guarantee=False,
                    **first)
    exact(summary, expected, 'Complete v3 summary')
    exact(tree(root), before, 'Whole capture read-after identity guard')
    exact((stamp(regular(source)), hashlib.sha256(read_small(source)).hexdigest()), source_identity, 'Reader source guard')
    return dict(passed=True, schema='mxfp8-arithmetic-independent-v1', cases=count, decode_codes=256,
                full_read_passes=2, raw_bytes_per_pass=count*52, read_after_guard_verified=True,
                integer_RNE_oracle_verified=True, actual_GPU_provenance_verified=False,
                performance_acceptance=False, whole_model_acceptance=False, **first)


def self_test():
    cases = [(add, 0x3F800001, 0x33800000, 0x3F800002),
             (multiply, 0x3F800001, 0x3FC00000, 0x3FC00002),
             (add, 0x80000000, 0x80000000, 0x80000000),
             (add, 0x3F800000, 0xBF800000, 0), (multiply, 0x80000000, 0x3F800000, 0x80000000),
             (multiply, 0x00800000, 0x3F000000, 0x00400000),
             (add, 0x007FFFFF, 1, 0x00800000), (add, 0x7F7FFFFF, 0x7F7FFFFF, 0x7F800000)]
    for function, a, b, expected in cases:
        need(function(a, b) == expected, 'Integer RNE self-test')
    need(decode(0) == 0 and decode(128) == 0x80000000 and decode(127) == 0x43F00000
         and decode(255) == 0xC3F00000 and decode(1) == 0x3B000000, 'Decode self-test')
    rng = cpp_random(5489)
    need([rng.getrandbits(32) for _ in range(5)] == [3499211612, 581869302, 3890346734, 3586334585, 545404204],
         'Standard mt19937 self-test')
    need(len(specials()) == 106, 'Special plan count')
    print('PASS integer RNE, signed zero, decode and mt19937 CPU self-tests')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    need(args.root is not None, '--root required')
    output = None
    if args.output:
        need(not os.path.lexists(args.output), 'New output required')
        output = args.output.parent.resolve(strict=True) / args.output.name
        need(not output.is_relative_to(args.root.resolve(strict=True)), 'Output must be outside immutable capture')
    result = verify(args.root)
    text = json.dumps(result, indent=2, allow_nan=False) + '\n'
    if output:
        with output.open('x', encoding='utf-8') as stream:
            stream.write(text)
    print(text, end='')
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as failure:
        print(type(failure).__name__ + ': ' + str(failure), file=sys.stderr)
        sys.exit(1)
