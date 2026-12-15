"""认证RMS独立整数读者的有界CPU正反例；不加载模型、不创建SDK对象。"""

import hashlib
import json
import os
from pathlib import Path
import stat
import struct
import tempfile
from types import SimpleNamespace
import unittest


def load_reader():
    """同FD完整读源、身份守卫、先算SHA，再执行同一份原字节。"""
    path = Path(__file__).with_name("verify_rms_certified.py").absolute()
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        first = os.fstat(fd)
        if not stat.S_ISREG(first.st_mode) or first.st_nlink != 1 or not 0 < first.st_size < 1 << 20:
            raise ValueError("Ordinary bounded reader source")
        raw = bytearray()
        while part := os.read(fd, 65536):
            raw.extend(part)
            if len(raw) > first.st_size:
                raise ValueError("Reader grew")
        stamp = lambda s: (s.st_dev, s.st_ino, s.st_mode, s.st_nlink, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
        if len(raw) != first.st_size or stamp(first) != stamp(os.fstat(fd)) or stamp(first) != stamp(path.lstat()):
            raise ValueError("Reader source same-FD guard")
        digest = hashlib.sha256(raw).hexdigest()
    finally:
        os.close(fd)
    scope = {"__name__": "Certified_RMS_independent_units", "__file__": str(path)}
    exec(compile(bytes(raw), str(path), "exec"), scope)
    return SimpleNamespace(**scope), digest


r, READER_SHA = load_reader()


def raw_control(certificate):
    raw = bytearray(64)
    struct.pack_into("<QiIII", raw, 0, certificate["floor_sum"], certificate["base_exponent"],
                     certificate["lower_mean_bits"], certificate["upper_mean_bits"], int(certificate["accepted"]))
    struct.pack_into("<3I", raw, 32, 0 if certificate["accepted"] else 1, 1, 1)
    return bytes(raw)


def scalar_case():
    """固定可手算：x=1、epsilon=3、无增益，mean=1/root=2/output=1/2。"""
    fixture = dict(name="hand-scalar", inputs=[0x3f800000], weights=[], epsilon=0x40400000, gain=0,
                   forced_reject=False, sum_diagnostic_inf=False)
    data = {"input.f32": struct.pack("<I", 0x3f800000), "gain.f32": b"", "epsilon.f32": struct.pack("<I", 0x40400000),
            "old-diagnostic.bin": struct.pack("<4IQ", 0x3f800000, 0x3f800000, 0x40000000, 0x3f000000, 0x3ff0000000000000)}
    for name in ("old", "certified", "nullable", "cpu"):
        data[name + "-output.f32"] = struct.pack("<I", 0x3f000000)
    return data, fixture


def controls():
    args = SimpleNamespace(root=Path("/synthetic/root"), native_pids=[101, 102], tool_session=103,
                           tool_chunk="abc123", checker_pid=100)
    rows, checks = [], []
    for i, (role, pid) in enumerate(zip(("normal", "validation"), args.native_pids)):
        start = 1000 * (i + 1)
        rows.append(dict(name=role, pid=pid, actual_exit=0, original_Popen_wait=True,
            started_monotonic_ns=start, ended_monotonic_ns=start + 500,
            command=["/build/probe", "/build/new.metallib", str(args.root / role), "normal"]))
        checks.append(dict(name=role, active_rows=[], checker_pid=100, own_pid_excluded=True, observed_monotonic_ns=start - 1))
    return rows, checks, dict(session_id=103, chunk_id="abc123", actual_exit=0, original_tool_terminal=True), args


class IntegerMathTests(unittest.TestCase):
    def test_f32_tie_even_lower(self):
        self.assertEqual(r.round_ratio((1 << 24) + 1, 1, -24), 0x3f800000)

    def test_f32_tie_even_upper(self):
        self.assertEqual(r.round_ratio((1 << 24) + 3, 1, -24), 0x3f800002)

    def test_non_power_two_denominator(self):
        self.assertEqual(r.round_ratio(1, 3), 0x3eaaaaab)

    def test_f64_tie_even(self):
        self.assertEqual(r.round_ratio((1 << 53) + 1, 1, -53, width=64), 0x3ff0000000000000)

    def test_subnormal_zero_midpoint(self):
        self.assertEqual(r.round_ratio(1, 1, -150), 0)
        self.assertEqual(r.round_ratio(3, 1, -150), 2)

    def test_subnormal_normal_boundary_tie(self):
        self.assertEqual(r.round_ratio((1 << 24) - 1, 1, -150), 0x00800000)

    def test_overflow_midpoint(self):
        self.assertEqual(r.round_ratio((1 << 25) - 1, 1, 103), 0x7f800000)
        self.assertEqual(r.round_ratio((1 << 26) - 3, 1, 102), 0x7f7fffff)

    def test_signed_zero_multiply(self):
        self.assertEqual(r.multiply(0x80000001, 1), 0x80000000)
        self.assertEqual(r.multiply(0x80000000, 0x80000000), 0)

    def test_signed_zero_add(self):
        self.assertEqual(r.add(0x80000000, 0x80000000), 0x80000000)
        self.assertEqual(r.add(0x3f800000, 0xbf800000), 0)

    def test_f64_step_order(self):
        first = r.add(r.round_ratio(1, 1, 53, width=64), r.round_ratio(1, 1, width=64), 64)
        second = r.add(first, r.round_ratio(1, 1, width=64), 64)
        self.assertEqual(second, r.round_ratio(1, 1, 53, width=64))
        self.assertNotEqual(second, r.round_ratio((1 << 53) + 2, 1, width=64))

    def test_sqrt_exact(self):
        self.assertEqual(r.sqrt_word(0x40800000), 0x40000000)
        self.assertEqual(r.sqrt_word(0x80000000), 0x80000000)

    def test_sqrt_irrational(self):
        self.assertEqual(r.sqrt_word(0x40000000), 0x3fb504f3)

    def test_square_then_sum_no_fusion(self):
        ref = r.rms_reference([0x3f800000] * 3 + [0x3f800001], [], r.round_ratio(1, 1000000), 0)
        self.assertEqual(ref["mean_bits"], 0x3f800000)
        self.assertEqual(ref["squares"][-1], 0x3f800002)

    def test_all_output_words_known_scalar(self):
        data, fixture = scalar_case()
        certificate = r.audit_case(data, fixture)
        self.assertTrue(certificate["accepted"])

    def test_gain_signed_zero(self):
        result = r.rms_reference([0x3f800000], [0x80000000], 0x40400000, 1)
        self.assertEqual(result["output"], struct.pack("<I", 0x80000000))

    def test_centered_gain(self):
        result = r.rms_reference([0x3f800000], [0xbf800000], 0x40400000, 2)
        self.assertEqual(result["output"], bytes(4))

    def test_square_zero_does_not_zero_output(self):
        result = r.rms_reference([1], [], 1, 0)
        self.assertEqual(result["squares"], [0])
        self.assertNotEqual(result["output"], bytes(4))

    def test_invalid_square_is_not_zero(self):
        with self.assertRaises(r.Numerical) as caught:
            r.certificate_reference([0x7f7fffff])
        self.assertEqual(caught.exception.stage, "square")

    def test_nonfinite_operand(self):
        for word in (0x7f800000, 0x7fc00001):
            with self.subTest(word=word), self.assertRaises(ValueError):
                r.unpack(word)

    def test_boolean_word_rejected(self):
        with self.assertRaises(ValueError):
            r.unpack(True)

    def test_empty_rejected(self):
        with self.assertRaises(ValueError):
            r.certificate_reference([])

    def test_full_zero_certificate(self):
        self.assertEqual(r.certificate_reference([0, 0x80000000]),
                         dict(floor_sum=0, base_exponent=0, lower_mean_bits=0, upper_mean_bits=0, accepted=True))

    def test_both_midpoint_shapes_reject(self):
        for values in ([0x3f800000] * 3 + [0x3f800001], [0x3f800001] * 16 + [0x3f800000] * 48):
            with self.subTest(count=len(values)):
                self.assertFalse(r.certificate_reference(values)["accepted"])

    def test_large_shape_is_host_old(self):
        self.assertEqual(r.certificate_reference([0] * 4097),
                         dict(floor_sum=0, base_exponent=0, lower_mean_bits=0, upper_mean_bits=0, accepted=False))

    def test_fixture_and_closed_file_counts(self):
        self.assertEqual(len(r.fixtures()), 45)
        self.assertEqual(len(r.capture_files()), 606)
        self.assertEqual(sum(len(f["inputs"]) > 4096 for f in r.fixtures()), 3)

    def test_actual_control_known(self):
        certificate = r.certificate_reference([0x3f800000])
        self.assertTrue(r.audit_control(raw_control(certificate), certificate)["accepted"])

    def test_sum_inf_marker_is_one_way_requirement(self):
        fixture = next(f for f in r.fixtures() if f["name"] == "wide-exponents-gain0")
        reference = r.rms_reference(fixture["inputs"], fixture["weights"], fixture["epsilon"], fixture["gain"])
        self.assertEqual(struct.unpack_from("<I", reference["diagnostic"])[0], 0x7f800000)
        self.assertFalse(fixture["sum_diagnostic_inf"])
        data = {"input.f32": r.payload(fixture["inputs"]), "gain.f32": b"",
                "epsilon.f32": r.payload([fixture["epsilon"]]), "old-diagnostic.bin": reference["diagnostic"]}
        for label in ("old", "certified", "nullable", "cpu"):
            data[label + "-output.f32"] = reference["output"]
        r.audit_case(data, fixture)

    def test_original_receipts(self):
        self.assertEqual(r.audit_terminals(*controls()), ("/build/probe", "/build/new.metallib"))


def control_negative(name, offset, value):
    def test(self):
        expected = r.certificate_reference([0x3f800000])
        raw = bytearray(raw_control(expected))
        struct.pack_into("<I", raw, offset, value)
        with self.assertRaises(ValueError):
            r.audit_control(bytes(raw), expected)
    setattr(IntegerMathTests, "test_control_reject_" + name, test)


for name, offset, value in (("accepted2", 20, 2), ("wrong_floor", 0, 1), ("wrong_mean", 12, 0),
                            ("reserved", 24, 1), ("accepted_runs_fallback", 32, 1),
                            ("height_zero", 36, 0), ("depth_zero", 40, 0), ("padding", 60, 1)):
    control_negative(name, offset, value)


def payload_negative(name, leaf, replacement):
    def test(self):
        data, fixture = scalar_case()
        data[leaf] = replacement
        with self.assertRaises(ValueError):
            r.audit_case(data, fixture)
    setattr(IntegerMathTests, "test_payload_reject_" + name, test)


for name, leaf, raw in (("truncated", "old-output.f32", b"\0"),
                        ("NaN", "certified-output.f32", struct.pack("<I", 0x7fc00001)),
                        ("signedzero", "nullable-output.f32", struct.pack("<I", 0x80000000)),
                        ("diagnostic", "old-diagnostic.bin", bytes(24)),
                        ("input", "input.f32", bytes(4)), ("gain_extra", "gain.f32", bytes(4))):
    payload_negative(name, leaf, raw)


def receipt_negative(name, mutation):
    def test(self):
        values = controls()
        mutation(*values)
        with self.assertRaises((ValueError, KeyError)):
            r.audit_terminals(*values)
    setattr(IntegerMathTests, "test_receipt_reject_" + name, test)


for name, mutation in (
    ("wait_not_boolean", lambda rows, checks, tool, args: rows[0].update(original_Popen_wait=0)),
    ("wrong_checker", lambda rows, checks, tool, args: checks[0].update(checker_pid=99)),
    ("busy", lambda rows, checks, tool, args: checks[1].update(active_rows=[123])),
    ("gate_after_start", lambda rows, checks, tool, args: checks[1].update(observed_monotonic_ns=2001)),
    ("wrong_outer", lambda rows, checks, tool, args: tool.update(chunk_id="unknown")),
    ("incomplete", lambda rows, checks, tool, args: rows.pop()),
    ("exit", lambda rows, checks, tool, args: rows[1].update(actual_exit=1)),
):
    receipt_negative(name, mutation)


class SDKAndReadGuardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.io = r.load_safe_io()

    def test_direct_original_receipt(self):
        rows, checks, tool, args = controls()
        args.tool_session = None
        tool.update(session_id=None, exec_completed_directly=True)
        self.assertEqual(r.audit_terminals(rows, checks, tool, args), ("/build/probe", "/build/new.metallib"))

    def test_direct_requires_terminal_flag(self):
        rows, checks, tool, args = controls()
        args.tool_session = None
        tool.update(session_id=None)
        with self.assertRaises(ValueError):
            r.audit_terminals(rows, checks, tool, args)

    def test_duplicate_json(self):
        with self.assertRaises(ValueError):
            self.io.strict_json(b'{"accepted":true,"accepted":false}')

    def test_symlink_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "payload"
            path.write_bytes(b"x")
            alias = Path(directory) / "alias"
            alias.symlink_to(path)
            with self.assertRaises((ValueError, OSError)):
                self.io.read_file(alias)

    def test_hardlink_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "payload"
            path.write_bytes(b"x")
            os.link(path, Path(directory) / "other")
            with self.assertRaises(ValueError):
                self.io.read_file(path)

    def test_read_after_preserves_primary(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "payload"
            path.write_bytes(b"original")
            with self.assertRaisesRegex(RuntimeError, "primary") as caught:
                with r.Reads(self.io) as reads:
                    reads.read(path)
                    path.write_bytes(b"modified")
                    raise RuntimeError("primary")
            self.assertTrue(any("Secondary read-after" in note for note in caught.exception.__notes__))

    def test_numerical_failures_independent_stages(self):
        for fixture in r.failure_fixtures():
            with self.subTest(fixture=fixture["name"]), self.assertRaises(r.Numerical) as caught:
                r.rms_reference(fixture["inputs"], fixture["weights"], fixture["epsilon"], fixture["gain"])
            self.assertEqual(caught.exception.stage, fixture["stage"])


def sdk_fixture():
    expected = r.certificate_reference([0x3f800000])
    row = dict(public_factory_requests=1, control_bindings=1, indirect_method_calls=1, wait_method_calls=1,
        actual_SDK_status=4, actual_error_present=False, retained_references=True,
        raw_control_copied_after_original_wait=True, raw_control_bytes=64, raw_control_file="certified-control.bin",
        indirect_buffer_pointer=123456, indirect_offset=32, threads=[64, 1, 1],
        groups_after_original_wait=[0, 1, 1], invalid_mapping=False, host_old_path=False,
        physical_submissions_independently_verified=False)
    data = {"certified-sdk.json": json.dumps(row).encode(), "certified-control.bin": raw_control(expected)}
    return data, row, expected


def sdk_negative(name, mutation):
    def test(self):
        data, row, expected = sdk_fixture()
        mutation(row)
        data["certified-sdk.json"] = json.dumps(row).encode()
        with self.assertRaises(ValueError):
            r.audit_sdk(data, "certified", expected, False, self.io)
    setattr(SDKAndReadGuardTests, "test_SDK_reject_" + name, test)


for name, mutation in (
    ("status5", lambda row: row.update(actual_SDK_status=5)),
    ("unretained", lambda row: row.update(retained_references=False)),
    ("offset", lambda row: row.update(indirect_offset=0)),
    ("TPG32", lambda row: row.update(threads=[32, 1, 1])),
    ("not_copied", lambda row: row.update(raw_control_copied_after_original_wait=False)),
    ("pointer_nil", lambda row: row.update(indirect_buffer_pointer=0)),
    ("fallback_grid", lambda row: row.update(groups_after_original_wait=[1, 1, 1])),
    ("extra_method_call", lambda row: row.update(indirect_method_calls=2)),
):
    sdk_negative(name, mutation)


if __name__ == "__main__":
    unittest.main(verbosity=2)
