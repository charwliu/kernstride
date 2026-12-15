"""独立整数复算RMS平方、顺序F64诊断、端点证书及完整F32输出。

不导入producer算术，不使用宿主浮点算术或std::fma；真实heap/status5不在正常组件范围。
按固定组件schema审计正常值和已提交数值拒绝，不将正常Completed外推为SDK故障验收。
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import struct
import re
import subprocess
from types import SimpleNamespace


IO_PATH = Path(__file__).absolute().with_name("evidence_io.py")
IO_SHA = "a1c4f80b2f16bef042c5e8bc417be7952784eacf852c87dc5ac8703ab8244afb"
FORMATS = {32: (24, -126, 127, 8), 64: (53, -1022, 1023, 11)}
FINAL_CAPTURE_SCHEMA = "rms-certified-component-v1"
PROVIDERS = {"std::generic_category": "/opt/llvm/23.1.5/lib/c++/libc++.1.0.dylib",
             "__cxa_throw": "/opt/llvm/23.1.5/lib/c++/libc++abi.1.0.dylib",
             "_Unwind_Resume": "/opt/llvm/23.1.5/lib/unwind/libunwind.1.0.dylib"}
SENTINEL = dict(floor_sum=0x123456789abcdef0, base_exponent=-777,
                lower_mean_bits=0x12345678, upper_mean_bits=0x87654321, accepted=True)


def need(condition, message):
    if not condition:
        raise ValueError(message)


def integer(value, low, high, label):
    need(type(value) is int and low <= value <= high, label)
    return value


def exact(actual, expected, label):
    """递归严格比较类型，禁止bool冒充状态/退出码。"""
    need(type(actual) is type(expected), label + ": type")
    if type(expected) is dict:
        need(set(actual) == set(expected), label + ": fields")
        for key in expected:
            exact(actual[key], expected[key], label + "." + key)
    elif type(expected) in (list, tuple):
        need(len(actual) == len(expected), label + ": count")
        for i, (a, b) in enumerate(zip(actual, expected)):
            exact(a, b, label + ":" + str(i))
    else:
        need(actual == expected, label + ": value")


def round_ratio(numerator, denominator, power=0, sign=0, width=32):
    """无界整数有理数n/d*2^power单次RNE；支持零、次正规、进位和上溢。"""
    precision, emin, emax, ebits = FORMATS[width]
    need(type(numerator) is int and numerator >= 0 and type(denominator) is int and denominator > 0, "Unsigned rational")
    integer(power, -10000, 10000, "Bounded rational power")
    integer(sign, 0, 1, "IEEE sign")
    fraction = precision - 1
    signed = sign << (width - 1)
    if numerator == 0:
        return signed
    high = numerator.bit_length() - denominator.bit_length()
    if (numerator < denominator << high) if high >= 0 else (numerator << -high < denominator):
        high -= 1
    quantum = max(power + high - fraction, emin - fraction)
    shift = power - quantum
    n, d = (numerator << shift, denominator) if shift >= 0 else (numerator, denominator << -shift)
    q, rem = divmod(n, d)
    q += int(2 * rem > d or (2 * rem == d and q & 1))
    if q >= 1 << precision:
        q >>= 1
        quantum += 1
    if q < 1 << fraction:
        return signed | q
    exponent = quantum + fraction
    if exponent > emax:
        return signed | (((1 << ebits) - 1) << fraction)
    return signed | ((exponent - emin + 1) << fraction) | (q & ((1 << fraction) - 1))


def unpack(word, width=32):
    """有限IEEE位展开为符号、非负整数有效数和二次幂；不丢失零符号。"""
    integer(word, 0, (1 << width) - 1, "IEEE word")
    precision, emin, _, ebits = FORMATS[width]
    fraction = precision - 1
    exponent = (word >> fraction) & ((1 << ebits) - 1)
    need(exponent != (1 << ebits) - 1, "Finite IEEE operand")
    significand = word & ((1 << fraction) - 1)
    if exponent:
        significand |= 1 << fraction
    return word >> (width - 1), significand, (exponent + emin - 1 if exponent else emin) - fraction


def convert(word, source_width=32, target_width=64):
    sign, significand, power = unpack(word, source_width)
    return round_ratio(significand, 1, power, sign, target_width)


def multiply(a, b, width=32):
    sa, ma, ea = unpack(a, width)
    sb, mb, eb = unpack(b, width)
    return round_ratio(ma * mb, 1, ea + eb, sa ^ sb, width)


def add(a, b, width=32):
    sa, ma, ea = unpack(a, width)
    sb, mb, eb = unpack(b, width)
    power = min(ea, eb)
    total = ((-ma if sa else ma) << (ea - power)) + ((-mb if sb else mb) << (eb - power))
    negative = int(total < 0) if total else int(not ma and not mb and sa and sb)
    return round_ratio(abs(total), 1, power, negative, width)


def divide(a, b, width=32):
    sa, ma, ea = unpack(a, width)
    sb, mb, eb = unpack(b, width)
    need(mb != 0, "Nonzero IEEE divisor")
    return round_ratio(ma, mb, ea - eb, sa ^ sb, width)


def sqrt_word(word):
    """精确平方比较确定sqrt的最近偶数格点；不调用宿主float/sqrt。"""
    sign, significand, power = unpack(word)
    need(not sign or significand == 0, "Nonnegative sqrt")
    if not significand:
        return word
    high = (significand.bit_length() - 1 + power) // 2
    quantum = max(high - 23, -149)
    shift = power - 2 * quantum
    n, d = (significand << shift, 1) if shift >= 0 else (significand, 1 << -shift)
    floor = math.isqrt(n // d)
    midpoint_squared = d * (2 * floor + 1) ** 2
    floor += int(4 * n > midpoint_squared or (4 * n == midpoint_squared and floor & 1))
    return round_ratio(floor, 1, quantum)


def finite_word(word):
    integer(word, 0, 0xffffffff, "F32 word")
    return (word & 0x7f800000) != 0x7f800000


class Numerical(ValueError):
    """独立数学参考的第一个数值失败阶段，不是伪造SDK状态。"""

    def __init__(self, stage):
        super().__init__("Independent RMS numerical failure: " + stage)
        self.stage = stage


def checked(word, stage):
    if not finite_word(word):
        raise Numerical(stage)
    return word


def words(raw, count, finite=True):
    need(type(raw) is bytes and len(raw) == 4 * count, "Complete little-endian F32 payload")
    result = list(struct.unpack("<" + str(count) + "I", raw))
    if finite:
        need(all(finite_word(word) for word in result), "Complete finite F32 payload")
    return result


def payload(values):
    return struct.pack("<" + str(len(values)) + "I", *values)


def square_words(inputs):
    need(bool(inputs), "Nonempty RMS input")
    return [checked(multiply(word, word), "square") for word in inputs]


def rms_reference(inputs, weights, epsilon, gain):
    """每平方F32、每加法F64、除法F64后转F32；完整复算诊断和逐项原收尾。"""
    integer(gain, 0, 2, "Gain enum")
    need((gain == 0 and not weights) or (gain != 0 and len(weights) == len(inputs)), "Gain shape")
    need(finite_word(epsilon) and 0 < epsilon < 0x7f800000, "Positive finite epsilon")
    squares = square_words(inputs)
    total = 0
    for square in squares:
        total = add(total, convert(square), 64)
    rounded_sum = convert(total, 64, 32)  # 此诊断允许Inf；不能据此判RMS失败。
    mean = checked(convert(divide(total, round_ratio(len(inputs), 1, width=64), 64), 64, 32), "mean")
    shifted = checked(add(mean, epsilon), "epsilon")
    root = sqrt_word(shifted)
    inverse = checked(divide(0x3f800000, root), "inverse")
    output = []
    for index, word in enumerate(inputs):
        scale = 0x3f800000 if gain == 0 else weights[index] if gain == 1 else checked(add(0x3f800000, weights[index]), "gain")
        normalized = checked(multiply(word, inverse), "normalize")
        output.append(checked(multiply(normalized, scale), "output"))
    return dict(squares=squares, diagnostic=struct.pack("<4IQ", rounded_sum, mean, root, inverse, total),
                mean_bits=mean, output=payload(output))


def certificate_reference(inputs):
    """用精确有理端点独立求证，不复用GPU的q/tail舍入实现。"""
    need(bool(inputs), "Nonempty certificate input")
    if len(inputs) > 4096:
        return dict(floor_sum=0, base_exponent=0, lower_mean_bits=0, upper_mean_bits=0, accepted=False)
    squares = square_words(inputs)
    positive = [unpack(word) for word in squares if word]
    if not positive:
        return dict(floor_sum=0, base_exponent=0, lower_mean_bits=0, upper_mean_bits=0, accepted=True)
    maximum = max(m.bit_length() - 1 + e for _, m, e in positive)
    base = maximum - 48
    total = 0
    for _, mantissa, power in positive:
        total += mantissa << (power - base) if power >= base else mantissa >> (base - power)
    radius = 1024 * (len(inputs) + 1)
    need(0 < total - radius and total + len(inputs) + radius < 1 << 62, "Proven endpoint integer bounds")
    for endpoint in (total - radius, total + len(inputs) + radius):
        need(1 << 35 <= endpoint // len(inputs) < 1 << 49, "Proven q range")
    lower = round_ratio(total - radius, len(inputs), base)
    upper = round_ratio(total + len(inputs) + radius, len(inputs), base)
    return dict(floor_sum=total, base_exponent=base, lower_mean_bits=lower, upper_mean_bits=upper,
                accepted=lower == upper and finite_word(lower))


def audit_control(raw, expected, status=0):
    """全64B逐字段及全部保留字核对；不能用公开certificate替代原始控制快照。"""
    need(type(raw) is bytes and len(raw) == 64, "Complete 64-byte control")
    floor, base, lower, upper, accepted = struct.unpack_from("<QiIII", raw)
    exact(dict(floor_sum=floor, base_exponent=base, lower_mean_bits=lower, upper_mean_bits=upper,
               accepted=bool(accepted)), expected, "Independent raw certificate")
    integer(accepted, 0, 1, "Raw accepted boolean word")
    exact(struct.unpack_from("<2I", raw, 24), (0, 0), "Control reserved words")
    exact(struct.unpack_from("<3I", raw, 32), (0 if expected["accepted"] else 1, 1, 1), "Original fallback indirect groups")
    exact(struct.unpack_from("<5I", raw, 44), (0, 0, 0, 0, 0), "Control padding words")
    integer(status, 0, 1, "Original full numerical status")
    return dict(accepted=expected["accepted"], numerical_status=status)


def fixtures():
    """独立重建45份固定输入/增益；不信任manifest自签夹具。"""
    epsilon = round_ratio(1, 1000000)
    plans = [("shape" + str(n), [round_ratio(abs((i * 17 + 11) % 37 - 18), 32,
              sign=int((i * 17 + 11) % 37 < 18)) for i in range(n)], epsilon, False, False)
             for n in (1, 63, 64, 65, 128, 2048, 4096, 4097)]
    plans += [("signed-zero", [0x80000000 if i % 2 else 0 for i in range(65)], epsilon, False, False),
              ("square-underflow", [0x80000001 if i % 2 else 1 for i in range(65)], 1, False, False),
              ("square-normal-boundary", [0x1fffffff + i % 3 for i in range(65)], 1, False, False),
              ("wide-exponents", [((0, 0x80000000, 1, 0x00800000, 0x20000000, 0x3f800001, 0x5f000000, 0xdf000000))[i % 8]
                                  for i in range(128)], epsilon, False, False),
              ("maximum-finite-square", [0x5f7fffff] * 64, epsilon, False, True),
              ("midpoint4", [0x3f800000] * 3 + [0x3f800001], epsilon, True, False),
              ("midpoint64", [0x3f800001] * 16 + [0x3f800000] * 48, epsilon, True, False)]
    result = []
    for name, inputs, eps, reject, sum_inf in plans:
        for gain in range(3):
            weights = []
            if gain:
                for i in range(len(inputs)):
                    numerator, denominator = ((i % 9 - 4, 8) if gain == 1 else (i % 5 - 18, 16))
                    weights.append(round_ratio(abs(numerator), denominator, sign=int(numerator < 0)))
                weights[0] = 0x80000000
            result.append(dict(name=f"{name}-gain{gain}", inputs=inputs, weights=weights, epsilon=eps, gain=gain,
                               forced_reject=reject, sum_diagnostic_inf=sum_inf))
    return result


def audit_case(data, fixture):
    """正常case数学和四份完整输出；SDK文件集由最终schema适配器另行严格校验。"""
    inputs, weights, epsilon, gain = (fixture[key] for key in ("inputs", "weights", "epsilon", "gain"))
    exact(words(data["input.f32"], len(inputs)), inputs, "Complete fixed input bits")
    exact(words(data["gain.f32"], len(weights)), weights, "Complete fixed gain bits")
    exact(words(data["epsilon.f32"], 1), [epsilon], "Fixed epsilon bits")
    reference = rms_reference(inputs, weights, epsilon, gain)
    exact(data["old-diagnostic.bin"], reference["diagnostic"], "All diagnostic words independently recomputed")
    for name in ("old-output.f32", "certified-output.f32", "nullable-output.f32", "cpu-output.f32"):
        words(data[name], len(inputs))
        exact(data[name], reference["output"], "Full independently recomputed output: " + name)
    certificate = certificate_reference(inputs)
    if len(inputs) <= 4096:
        need(certificate["lower_mean_bits"] <= reference["mean_bits"] <= certificate["upper_mean_bits"], "Old mean bracket")
    if fixture["forced_reject"]:
        need(not certificate["accepted"] and reference["mean_bits"] == 0x3f800000, "Fixed exact midpoint rejects")
    if fixture["sum_diagnostic_inf"]:
        need(struct.unpack_from("<I", reference["diagnostic"])[0] == 0x7f800000, "Explicit sum diagnostic infinity control")
    return certificate


def node(s):
    return (s.st_dev, s.st_ino, s.st_mode, s.st_nlink, s.st_size, s.st_mtime_ns, s.st_ctime_ns)


def load_safe_io():
    """先对同FD完整源码算固定SHA并守卫，再exec拥有型bytes；不import后重开。"""
    fd = os.open(IO_PATH, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    primary = None
    try:
        first = os.fstat(fd)
        need(stat.S_ISREG(first.st_mode) and first.st_nlink == 1 and 0 < first.st_size < 1 << 20, "Bounded ordinary helper")
        raw = bytearray()
        while part := os.read(fd, 65536):
            raw.extend(part)
            need(len(raw) <= first.st_size, "Helper grew")
        need(len(raw) == first.st_size and node(first) == node(os.fstat(fd)) == node(IO_PATH.lstat()), "Same-FD helper guard")
        need(hashlib.sha256(raw).hexdigest() == IO_SHA, "Fixed safe-IO helper SHA before exec")
    except BaseException as error:
        primary = error
        raise
    finally:
        try:
            os.close(fd)
        except BaseException as error:
            if primary is None:
                raise
            primary.add_note("Secondary helper close: " + repr(error))
    scope = {"__name__": "Independent_certified_RMS_IO", "__file__": str(IO_PATH)}
    exec(compile(bytes(raw), str(IO_PATH), "exec"), scope)
    return SimpleNamespace(**scope)


def case_files(fixture):
    result = {"input.f32", "gain.f32", "epsilon.f32", "old-output.f32", "certified-output.f32",
              "nullable-output.f32", "cpu-output.f32", "old-diagnostic.bin", "certificate.json",
              "certified-sdk.json", "nullable-sdk.json"}
    if len(fixture["inputs"]) <= 4096:
        result.update(("certified-control.bin", "nullable-control.bin"))
    return result


def audit_sdk(data, label, expected, host_old, io):
    value = io.strict_json(data[label + "-sdk.json"])
    need(type(value) is dict, "SDK record object")
    pointer = value.get("indirect_buffer_pointer")
    integer(pointer, 0 if host_old else 1, (1 << 64) - 1, "Actual indirect buffer identity")
    if host_old:
        exact(pointer, 0, "Host old path has no indirect buffer")
    wanted = dict(public_factory_requests=1, control_bindings=0 if host_old else 1,
        indirect_method_calls=0 if host_old else 1, wait_method_calls=1, actual_SDK_status=4,
        actual_error_present=False, retained_references=True, raw_control_copied_after_original_wait=not host_old,
        raw_control_bytes=0 if host_old else 64, raw_control_file="" if host_old else label + "-control.bin",
        indirect_buffer_pointer=pointer, indirect_offset=0 if host_old else 32,
        threads=[0, 0, 0] if host_old else [64, 1, 1],
        groups_after_original_wait=[] if host_old else [0 if expected["accepted"] else 1, 1, 1],
        invalid_mapping=False, host_old_path=host_old, physical_submissions_independently_verified=False)
    exact(value, wanted, "Actual SDK Completed/indirect ABI/control after wait")
    if not host_old:
        audit_control(data[label + "-control.bin"], expected)


def failure_fixtures():
    one, maximum, epsilon = 0x3f800000, 0x7f7fffff, round_ratio(1, 1000000)
    return [dict(name="square-overflow", inputs=[maximum, 0, 0, 0], weights=[], epsilon=epsilon, gain=0, stage="square"),
            dict(name="ordinary-gain-overflow", inputs=[one, 0, 0, 0], weights=[maximum, one, one, one], epsilon=epsilon, gain=1, stage="output"),
            dict(name="centered-gain-overflow", inputs=[one, 0, 0, 0], weights=[maximum, one, one, one], epsilon=epsilon, gain=2, stage="output"),
            dict(name="epsilon-add-overflow", inputs=[0x5f7fffff] * 4, weights=[], epsilon=maximum, gain=0, stage="epsilon")]


def capture_files():
    result = {"manifest.json"}
    for fixture in fixtures():
        result.update(fixture["name"] + "/" + leaf for leaf in case_files(fixture))
    result.update("budget/" + leaf for leaf in ("input.f32", "gain.f32", "epsilon.f32", "same-budget-old-output.f32"))
    for fixture in failure_fixtures():
        result.update("errors/" + fixture["name"] + "/" + leaf for leaf in (
            "input.f32", "gain.f32", "epsilon.f32", "old-certificate.json", "certified-certificate.json"))
    result.update("errors/upload-" + code + ".f32" for code in ("7fc00001", "7f800000"))
    return result


def audit_failures(data, rows, io):
    expected_rows = []
    for fixture in failure_fixtures():
        prefix = "errors/" + fixture["name"] + "/"
        for leaf, expected in (("input.f32", payload(fixture["inputs"])), ("gain.f32", payload(fixture["weights"])),
                               ("epsilon.f32", payload([fixture["epsilon"]]))):
            exact(data[prefix + leaf], expected, "Fixed failing input bytes")
        try:
            rms_reference(fixture["inputs"], fixture["weights"], fixture["epsilon"], fixture["gain"])
        except Numerical as error:
            exact(error.stage, fixture["stage"], "Independent first numerical failure stage")
        else:
            raise ValueError("Numerical fixture failed to fail independently")
        modes = []
        for certified in (False, True):
            label = "certified" if certified else "old"
            exact(io.strict_json(data[prefix + label + "-certificate.json"]), SENTINEL, "Failure leaves public certificate unpublished")
            modes.append(dict(certified=certified, first_error="Metal RMS nonfinite arithmetic/output", error_code=7,
                failed=True, observed_command_requests=1, resident_after=4 * (len(fixture["inputs"]) + len(fixture["weights"])),
                unpublished_sentinels_preserved=True, zero_command_failed_retry=True))
        expected_rows.append(dict(name=fixture["name"], modes=modes))
    for word in (0x7fc00001, 0x7f800000):
        leaf = f"upload-{word:08x}.f32"
        exact(data["errors/" + leaf], payload([word]), "Actual NaN/Inf upload control bits")
        expected_rows.append(dict(input_bits=word, file=leaf, first_error="Metal vector nonfinite input", RMS_invoked=False,
                                  observed_command_requests=0, healthy=True))
    exact(rows, expected_rows, "All numerical/upload errors, health, ledger and original primary message")


def audit_capture(data, library, library_sha, io):
    exact(set(data), capture_files(), "Closed complete normal capture file set")
    manifest = io.strict_json(data["manifest.json"])
    wanted_rows, accepted, rejected, old_host = [], 0, 0, 0
    for fixture in fixtures():
        prefix = fixture["name"] + "/"
        part = {leaf: data[prefix + leaf] for leaf in case_files(fixture)}
        certificate = audit_case(part, fixture)
        exact(io.strict_json(part["certificate.json"]), certificate, "Published full independent certificate")
        host_old = len(fixture["inputs"]) > 4096
        for label in ("certified", "nullable"):
            audit_sdk(part, label, certificate, host_old, io)
        if host_old:
            old_host += 1
        else:
            exact(part["certified-control.bin"], part["nullable-control.bin"], "Nullable/public full control bridge")
            if certificate["accepted"]:
                accepted += 1
            else:
                rejected += 1
        wanted_rows.append(dict(name=fixture["name"], elements=len(fixture["inputs"]), gain=fixture["gain"], certificate=certificate,
            forced_certificate_reject=fixture["forced_reject"], host_old_path=host_old,
            sum_diagnostic_infinity_expected=fixture["sum_diagnostic_inf"], observed_command_requests_per_API=1,
            all_outputs_CPU_old_new_nullable_bit_equal=True))
    epsilon, count = round_ratio(1, 1000000), 65
    for leaf, raw in (("input.f32", payload([0x3f800000] * count)), ("gain.f32", b""), ("epsilon.f32", payload([epsilon]))):
        exact(data["budget/" + leaf], raw, "Budget fixture independent input")
    expected = rms_reference([0x3f800000] * count, [], epsilon, 0)
    exact(data["budget/same-budget-old-output.f32"], expected["output"], "Same-budget old full output independently recomputed")
    budget = dict(budget_bytes=2 * count * 4 + 64 + 4 + 24 - 1, resident_before=count * 4,
        error="Metal RMS workspace budget", observed_rejected_command_requests=0,
        certificate_sentinel_preserved=True, same_budget_old_full_output_verified=True)
    need(type(manifest) is dict and "errors" in manifest, "Manifest errors field")
    audit_failures(data, manifest["errors"], io)
    exact(manifest, dict(schema=FINAL_CAPTURE_SCHEMA, status="complete_normal_scope", library=library,
        library_sha256_at_configure=library_sha, cases=wanted_rows, budget=budget, errors=manifest["errors"],
        old_reduction="f64_sum", full_output_bits_verified=True, actual_indirect_grid_observed=True,
        physical_submissions_independently_verified=False, SDK_heap_nil_verified=False,
        SDK_status5_fresh_rebuild_verified=False, RMS_raw_NaN_Inf_status_verified=False,
        submitted_numeric_failure_verified=True, model_executed=False, performance_acceptance=False,
        Qwen_factory_enabled=False), "Complete manifest independently reconstructed")
    return dict(cases=45, gain_modes=3, accepted_cases=accepted, same_command_exact_fallback_cases=rejected,
        host_old_cases=old_host, full_output_arrays=181, old_diagnostics=45,
        raw_control_snapshots=2 * (accepted + rejected), submitted_numerical_cases=4,
        upload_only_nonfinite_controls=2, budget_rejections=1,
        independently_recomputed_all_output_bits=True, independently_recomputed_old_F64_and_certificate=True,
        actual_indirect_offset=32, actual_threads=[64, 1, 1], original_SDK_status=4,
        error_health_and_retry_command_counts_native_assertions_only=True)


class Reads:
    """小源/控制/原件的FD读后守卫，次要守卫错误不能覆盖主错误。"""

    def __init__(self, io):
        self.io, self.files = io, {}

    def read(self, path, maximum=2 << 20):
        path = Path(path).absolute()
        raw, digest = self.io.read_file(path, maximum)
        record = (raw, digest, node(path.lstat()), maximum)
        if path in self.files:
            exact(record, self.files[path], "Repeated source/control identity")
        self.files[path] = record
        return raw

    def document(self, path):
        return self.io.strict_json(self.read(path))

    def __enter__(self):
        return self

    def __exit__(self, kind, primary, traceback):
        try:
            for path, (raw, digest, saved, maximum) in self.files.items():
                after, after_digest = self.io.read_file(path, maximum)
                exact(after, raw, "All consumed source/control/capture full bytes read-after")
                exact(after_digest, digest, "All consumed source/control/capture SHA read-after")
                exact(node(path.lstat()), saved, "Read-after node")
        except BaseException as error:
            if primary is None:
                raise
            primary.add_note("Secondary read-after guard: " + repr(error))
        return False


def audit_terminals(records, checks, tool, args):
    need(type(records) is list and len(records) == 2 and type(checks) is list and len(checks) == 2, "Both native modes")
    need(type(args.native_pids) is list and len(args.native_pids) == 2, "Explicit actual native PIDs")
    expected_tool = dict(session_id=args.tool_session, chunk_id=args.tool_chunk, actual_exit=0, original_tool_terminal=True)
    if args.tool_session is None:
        expected_tool["exec_completed_directly"] = True
    exact(tool, expected_tool, "Original outer actual terminal")
    previous, executable, library = 0, None, None
    for role, pid, record, check in zip(("normal", "validation"), args.native_pids, records, checks):
        integer(pid, 1, (1 << 31) - 1, "Expected original PID")
        start = integer(record["started_monotonic_ns"], 1, (1 << 64) - 1, "Original start")
        end = integer(record["ended_monotonic_ns"], 1, (1 << 64) - 1, "Original end")
        observed = integer(check["observed_monotonic_ns"], 1, (1 << 64) - 1, "Original preflight time")
        need(previous <= observed <= start < end, "Serial original native intervals and actual prelaunch gate")
        previous = end
        exact(check, dict(name=role, active_rows=[], checker_pid=args.checker_pid, own_pid_excluded=True,
                          observed_monotonic_ns=observed), "Actual expected checker PID and empty preflight")
        command = record["command"]
        need(type(command) is list and len(command) == 4 and all(type(x) is str for x in command), "Original four-argument command")
        if executable is None:
            executable, library = command[:2]
            need(Path(executable).is_absolute() and Path(library).is_absolute(), "Absolute executable and library")
        exact(record, dict(name=role, pid=pid, actual_exit=0, original_Popen_wait=True,
            started_monotonic_ns=start, ended_monotonic_ns=end,
            command=[executable, library, str(args.root.absolute() / role), "normal"]), "Original Popen terminal and role argv")
    return executable, library


def audit_runtime(raw, role, pid):
    providers, validation = {}, []
    for line in raw.decode("utf-8").splitlines():
        if line.startswith("runtime "):
            parts = line[8:].split(" -> ")
            need(len(parts) == 2 and parts[0] not in providers, "Unique runtime provider")
            providers[parts[0]] = parts[1]
        elif line.startswith("image="):
            need(len(line) > 6, "Nonempty runtime image")
        elif line:
            match = re.fullmatch(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d+ engine-metal-rms-certified-tests\[" +
                                 str(pid) + r":\d+\] Metal (API|GPU) Validation Enabled", line)
            need(match is not None, "Unexpected runtime/validation diagnostic: " + line)
            validation.append(match[1])
    exact(providers, PROVIDERS, "Actual three private LLVM providers")
    exact(validation, [] if role == "normal" else ["API", "GPU"], "Actual SDK/API shader validation mode")


def verify_capture(args):
    """全部父输入双遍、全部捕获与源读后守卫；新QA身份明确late-bound。"""
    io = load_safe_io()
    root, repository = args.root.absolute(), args.source_repository.absolute()
    captures, summaries, trees = {}, {}, {}
    with Reads(io) as reads:
        source_ids = {}
        for path in (Path(__file__).absolute(), Path(__file__).with_name("test_rms_certified.py").absolute(), IO_PATH):
            raw = reads.read(path, 1 << 20)
            source_ids[str(path)] = dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
        before, after = reads.document(root / "before.json"), reads.document(root / "after.json")
        inputs = before["inputs"]
        need(type(inputs) is dict and len(inputs) == args.expected_input_count, "Caller-pinned actual input count")
        late = [str(repository / "tests/performance" / leaf) for leaf in ("verify_rms_certified.py", "test_rms_certified.py")]
        exact(before, dict(schema="rms-certified-component-inputs-v1", inputs=inputs,
            source_commit=args.source_commit, production_source=args.production_source_commit,
            complete_compile_runtime_closure=False, model_loaded=False, performance_capture=False,
            real_heap_or_driver_faults_captured=False, public_Session_reset_acceptance=False, late_QA_paths=late), "Original component scope")
        exact(after, dict(inputs=inputs, read_after_guards=True, native_failure=None), "All original inputs unchanged")
        executable, library = audit_terminals(reads.document(root / "native-terminals.json"),
            reads.document(root / "prelaunch-checks.json"), reads.document(root / "original-tool-terminal.json"), args)
        for path in (executable, library, str(root / "run-current.py")):
            need(path in inputs, "Actual native/controller/library prebound")
        exact(inputs[library]["sha256"], args.library_sha256, "Caller-pinned actual new metallib")
        for relative in ("tests/metal/rms_certified.cpp", "tests/metal/sdk_fault_source.hpp", "src/metal/rms_certified.metal",
                         "src/metal/rms_certified_internal.hpp", "src/metal/rms_norm.metal", "src/metal/activation_quant.metal",
                         "src/metal/matvec.cpp", "include/engine/metal_matvec.hpp", "tests/performance/rms-certified/CMakeLists.txt"):
            path = repository / relative
            raw = reads.read(path, 1 << 20)
            exact(inputs.get(str(path)), dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest()), "Actual source prebinding")
            exact(raw, subprocess.check_output(["git", "-C", str(repository), "show", args.source_commit + ":" + relative]), "Frozen producer Git bytes")
        initial = io.input_pass(inputs)
        for role, pid in zip(("normal", "validation"), args.native_pids):
            exact(reads.read(root / (role + ".stdout")), b"PASS certified RMS normal full bits and numerical errors; real SDK heap/status5 remain open\n", "Original normal-scope stdout")
            audit_runtime(reads.read(root / (role + ".stderr")), role, pid)
            tree, files, directories = io.tree(root / role)
            exact(files, capture_files(), "Complete original capture set")
            wanted_dirs = {fixture["name"] for fixture in fixtures()} | {"budget", "errors"} | {"errors/" + f["name"] for f in failure_fixtures()}
            exact(directories, wanted_dirs, "Closed original capture directories")
            trees[role] = tree
            captures[role] = {leaf: reads.read(root / role / leaf) for leaf in sorted(files)}
            summaries[role] = audit_capture(captures[role], library, args.library_sha256, io)
        for leaf, raw in captures["normal"].items():
            if leaf.endswith("-sdk.json"):
                a, b = (io.strict_json(captures[role][leaf]) for role in ("normal", "validation"))
                # 真实对象地址属于各原进程；其余字段和全部control/输出必须完整一致。
                a.pop("indirect_buffer_pointer")
                b.pop("indirect_buffer_pointer")
                exact(a, b, "Normal/validation SDK semantics excluding process-local pointer")
            else:
                exact(raw, captures["validation"][leaf], "Normal/validation complete capture bytes bridge")
        exact(io.input_pass(inputs), initial, "All input SHA/alias/node second pass")
    for role, tree in trees.items():
        exact(io.tree(root / role)[0], tree, "Final capture file set/node guard")
    return dict(schema="rms-certified-independent-v1", status="passed_limited_normal_component_scope",
        source_commit=args.source_commit, production_source=args.production_source_commit,
        library_sha256=args.library_sha256, input_count=len(inputs), full_input_SHA_passes=2, capture_read_passes=2,
        captures=summaries, capture_files=sum(len(data) for data in captures.values()),
        capture_identities={role: {leaf: dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest()) for leaf, raw in data.items()} for role, data in captures.items()},
        original_native_pids=args.native_pids, checker_pid=args.checker_pid,
        original_tool=dict(session_id=args.tool_session, chunk_id=args.tool_chunk, actual_exit=0, original_tool_terminal=True,
                           **({"exec_completed_directly": True} if args.tool_session is None else {})),
        QA_sources=source_ids, QA_sources_late_bound_not_producer_prebound=True, complete_compile_runtime_closure=False,
        all_read_after_guards_verified=True, normal_validation_full_payload_bridge=True,
        SDK_heap_nil_verified=False, SDK_status5_fresh_rebuild_verified=False, RMS_raw_NaN_Inf_status_verified=False,
        physical_submissions_independently_verified=False, physical_zero_grid_execution_count_verified=False,
        public_Session_reset_acceptance=False, Qwen_whole_model_acceptance=False, external_oracle_equivalence=False,
        continuous_quiescence_verified=False, performance_acceptance=False, P0_complete=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source-repository", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--production-source-commit", required=True)
    parser.add_argument("--library-sha256", required=True)
    parser.add_argument("--expected-input-count", type=int, required=True)
    parser.add_argument("--native-pids", type=lambda value: [int(x) for x in value.split(",")], required=True)
    parser.add_argument("--checker-pid", type=int, required=True)
    parser.add_argument("--tool-session", type=lambda value: None if value == "direct" else int(value), required=True)
    parser.add_argument("--tool-chunk", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for value, pattern in ((args.source_commit, r"[0-9a-f]{40}"), (args.production_source_commit, r"[0-9a-f]{40}"),
                           (args.library_sha256, r"[0-9a-f]{64}")):
        need(re.fullmatch(pattern, value) is not None, "Explicit full source/library pin")
    need(args.expected_input_count > 0 and args.checker_pid > 0 and (args.tool_session is None or args.tool_session > 0)
         and args.tool_chunk, "Explicit actual count/checker/tool pins")
    need(not args.output.exists() and not args.output.is_symlink() and args.output.parent.is_dir(), "New report path")
    for role in ("normal", "validation"):
        need(not args.output.resolve().is_relative_to((args.root / role).resolve()), "Report outside frozen capture")
    result = verify_capture(args)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
