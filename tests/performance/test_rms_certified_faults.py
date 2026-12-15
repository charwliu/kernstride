"""RMS故障独立读者的有界CPU正反例；合成SDK字段不冒充真实GPU证据。"""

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
    """同FD完整原字节先算SHA/检查节点，再执行拥有型源码。"""
    path = Path(__file__).with_name("verify_rms_certified_faults.py").absolute()
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        first = os.fstat(fd)
        if not stat.S_ISREG(first.st_mode) or first.st_nlink != 1 or not 0 < first.st_size < 1 << 20:
            raise ValueError("Bounded ordinary reader source")
        raw = bytearray()
        while part := os.read(fd, 65536):
            raw.extend(part)
            if len(raw) > first.st_size:
                raise ValueError("Reader grew")
        stamp = lambda s: (s.st_dev, s.st_ino, s.st_mode, s.st_nlink, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
        if len(raw) != first.st_size or stamp(first) != stamp(os.fstat(fd)) or stamp(first) != stamp(path.lstat()):
            raise ValueError("Reader source FD/path changed")
        digest = hashlib.sha256(raw).hexdigest()
    finally:
        os.close(fd)
    scope = {"__name__": "Independent_RMS_fault_unit_reader", "__file__": str(path)}
    exec(compile(bytes(raw), str(path), "exec"), scope)
    return SimpleNamespace(**scope), digest


r, READER_SHA = load_reader()
LIBRARY = "/synthetic/frozen/matvec.metallib"
DESCRIPTION = "Caused GPU Timeout Error (00000002:kIOGPUCommandBufferCallbackErrorTimeout)"


def encoded(value):
    return json.dumps(value, allow_nan=False).encode()


def fault_sdk(certified=False, state="unsubmitted"):
    active = state != "unsubmitted"
    indirect = certified and active
    return dict(public_factory_requests=int(active), control_bindings=int(indirect), indirect_method_calls=int(indirect),
        wait_method_calls=int(active), actual_SDK_status=5 if state == "failed" else 4 if active else 0,
        actual_error_present=state == "failed", retained_references=active, raw_control_copied_after_original_wait=False,
        raw_control_bytes=0, indirect_buffer_pointer=12345 if indirect else 0, indirect_offset=32 if indirect else 0,
        threads=[64, 1, 1] if indirect else [0, 0, 0], invalid_mapping=False, physical_submissions_independently_verified=False)


def successful(data, prefix, certified, value, certificate):
    data[prefix + "-output.f32"] = value["output"]
    if certified:
        raw = bytearray(64)
        struct.pack_into("<QiIII", raw, 0, 65 << 48, -48, 0x3f800000, 0x3f800000, 1)
        struct.pack_into("<3I", raw, 32, 0, 1, 1)
        data[prefix + "-control.bin"] = bytes(raw)
        data[prefix + "-certificate.json"] = encoded(certificate)
        sdk = dict(public_factory_requests=1, control_bindings=1, indirect_method_calls=1, wait_method_calls=1,
            actual_SDK_status=4, actual_error_present=False, retained_references=True, raw_control_copied_after_original_wait=True,
            raw_control_bytes=64, raw_control_file=prefix.split("/")[-1] + "-control.bin", indirect_buffer_pointer=98765,
            indirect_offset=32, threads=[64, 1, 1], groups_after_original_wait=[0, 1, 1], invalid_mapping=False,
            host_old_path=False, physical_submissions_independently_verified=False)
    else:
        data[prefix + "-old-diagnostic.bin"] = value["diagnostic"]
        sdk = fault_sdk(state="completed")
    data[prefix + "-sdk.json"] = encoded(sdk)


def synthetic():
    inputs, epsilon, value, certificate = r.reference()
    data = {"input.f32": r.math_ref.payload(inputs), "gain.f32": b"", "epsilon.f32": r.math_ref.payload([epsilon]),
            "cpu-output.f32": value["output"]}
    successful(data, "old-warm", False, value, certificate)
    for prefix in ("warm", "allocation-count", "recovered-1", "recovered-4"):
        successful(data, "heap/" + prefix, True, value, certificate)
    data["heap/allocation-count.json"] = encoded(dict(calls=4, requested_bytes=0, heap_bytes=1 << 20, heap_used_bytes=1 << 20,
        actual_heap_call=False, options_mismatch=False, SDK_returned_nil=False, device_wide_memory_exhausted=False))
    rejected, recovered = [], []
    for ordinal in (1, 4):
        heap = r.heap_record(ordinal, True)
        prefix = f"heap/rejected-{ordinal}"
        data[prefix + "-heap.json"] = encoded(heap)
        data[prefix + "-sdk.json"] = encoded(fault_sdk())
        data[prefix + "-certificate.json"] = encoded(r.math_ref.SENTINEL)
        data[prefix + "-error.json"] = encoded(dict(returned_success=False, certificate_argument_supplied=True,
            original_error="Metal shared buffer allocation", error_code=6))
        rejected.append(dict(ordinal=ordinal, heap=heap, SDK=fault_sdk(), original_error="Metal shared buffer allocation",
                             certificate_sentinel_preserved=True))
        heap = r.heap_record(ordinal, False)
        data[f"heap/recovered-{ordinal}-heap.json"] = encoded(heap)
        recovered.append(dict(ordinal=ordinal, heap=heap, output_file=f"recovered-{ordinal}-output.f32", same_heap_pointer=87654,
                              full_output_matches_warm=True, resident_after_release=260))
    release = dict(schema="sdk-same-heap-release-v1", heap_bytes=1 << 20, used_before=1 << 20,
                   used_after=0, available_after=1 << 20, fill_buffer_released=True)
    data["heap/same-heap-release.json"] = encoded(release)
    driver_rows = []
    for certified in (False, True):
        directory = "driver-certified/" if certified else "driver-old/"
        for prefix in ("warm", "fresh"):
            successful(data, directory + prefix, certified, value, certificate)
        driver = dict(wait_encoded=True, host_fallback_released=False, host_release_bound_seconds=15,
                      status=5, domain="MTLCommandBufferErrorDomain", code=2)
        data[directory + "actual-fault.json"] = encoded(driver)
        data[directory + "failed-sdk.json"] = encoded(fault_sdk(certified, "failed"))
        data[directory + "failed-error.json"] = encoded(dict(returned_success=False, certificate_argument_supplied=certified,
            original_error=r.ERROR_PREFIX + DESCRIPTION, error_code=0))
        for prefix in ("failed", "failed-retry"):
            data[directory + prefix + "-certificate.json"] = encoded(r.math_ref.SENTINEL)
        sentinel = struct.pack("<4IQ", 0x3f800000, 0x40000000, 0x40400000, 0x40800000, 0x123456789abcdef0)
        data[directory + "unpublished-old-diagnostic.bin"] = sentinel
        data[directory + "failed-retry-old-diagnostic.bin"] = sentinel
        data[directory + "failed-retry-sdk.json"] = encoded(fault_sdk())
        row = dict(certified=certified, driver=driver, SDK=fault_sdk(certified, "failed"), failed_retry_SDK=fault_sdk(),
            failed_retry_APIs=[dict(API=api, error_code=5, original_error="Metal RMS input ownership/state", observed_factory_requests_so_far=0)
                              for api in ("rms_norm_certified", "rms_norm")], both_old_and_certified_retries_verified=True,
            failed_retry_certificate_sentinel_preserved=True, failed_retry_old_diagnostic_sentinel_preserved=True,
            original_error=r.ERROR_PREFIX + DESCRIPTION, certificate_argument_supplied=certified, certificate_sentinel_preserved=True,
            old_diagnostic_argument_supplied=not certified, SDK_failure_control_copied=False,
            recovery_kind="component-executor-rebuild", public_session_reset_verified=False, old_executor_remains_failed=True,
            fresh_output_full_bit_equal_to_warm=True, warm_output_file="warm-output.f32", fresh_output_file="fresh-output.f32",
            resident_before=260, fresh_resident_after_output_release=260)
        data[directory + "component-rebuild.json"] = encoded(row)
        driver_rows.append(row)
    data["manifest.json"] = encoded(dict(schema="rms-certified-faults-v1", status="complete_sdk_fault_scope", library=LIBRARY,
        library_sha256_at_configure=r.LIBRARY_SHA, elements=65, gain="none", heaps=dict(observed_allocation_count=4,
            heap_bytes=1 << 20, source_expected_allocation_bytes=[64, 4, 24, 260], rejected=rejected,
            same_heap_release=release, recovered=recovered), old_driver=driver_rows[0], certified_driver=driver_rows[1],
        fresh_executor_full_output_verified=True, public_session_reset_verified=False,
        physical_submissions_independently_verified=False, model_executed=False, performance_acceptance=False))
    return data


def mutate_json(data, leaf, mutation):
    value = json.loads(data[leaf])
    mutation(value)
    data[leaf] = encoded(value)


def controls():
    args = SimpleNamespace(root=Path("/synthetic/root"), native_pid=202, checker_pid=201, tool_session=203, tool_chunk="abc123")
    rows = [dict(name="validation", pid=202, actual_exit=0, original_Popen_wait=True, started_monotonic_ns=1000,
                 ended_monotonic_ns=2000, command=["/binary/probe", LIBRARY, "/synthetic/root/validation"])]
    checks = [dict(name="validation", active_rows=[], checker_pid=201, own_pid_excluded=True, observed_monotonic_ns=999)]
    return rows, checks, dict(session_id=203, chunk_id="abc123", actual_exit=0, original_tool_terminal=True), args


class FaultContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.io = r.math_ref.load_safe_io()
        cls.data = synthetic()

    def test_full_synthetic_contract(self):
        report = r.audit_capture(self.data, LIBRARY, self.io)
        self.assertEqual(report["capture_files"], 68)
        self.assertEqual(report["output_words"], 650)
        self.assertFalse(report["public_Session_reset_verified"])
        self.assertTrue(report["public_commit_calls_not_observed"])

    def test_fixed_math_certificate(self):
        inputs, _, reference, certificate = r.reference()
        self.assertEqual(inputs[:4], [0x3f800000, 0xbf800000, 0x3f800000, 0xbf800000])
        self.assertEqual(certificate["floor_sum"], 65 << 48)
        self.assertEqual(reference["mean_bits"], 0x3f800000)

    def test_closed_failed_control_absence(self):
        self.assertEqual(len(r.capture_files()), 68)
        self.assertFalse(any("failed-control" in name or "retry-control" in name for name in r.capture_files()))

    def test_original_receipt(self):
        executable, library, _ = r.terminals(*controls())
        self.assertEqual((executable, library), ("/binary/probe", LIBRARY))

    def test_direct_receipt(self):
        rows, checks, tool, args = controls()
        args.tool_session = None
        tool.update(session_id=None, exec_completed_directly=True)
        r.terminals(rows, checks, tool, args)

    def test_duplicate_json(self):
        with self.assertRaises(ValueError):
            self.io.strict_json(b'{"code":2,"code":0}')

    def test_nonfinite_json(self):
        with self.assertRaises(ValueError):
            self.io.strict_json(b'{"status":NaN}')

    def test_bool_not_error_code(self):
        with self.assertRaises(ValueError):
            r.error_record(dict(returned_success=False, certificate_argument_supplied=True,
                original_error="message", error_code=False), "message", 0, True)

    def test_symlink_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "raw"
            path.write_bytes(b"x")
            link = Path(directory) / "link"
            link.symlink_to(path)
            with self.assertRaises((ValueError, OSError)):
                self.io.read_file(link)

    def test_read_after_preserves_primary(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "raw"
            path.write_bytes(b"original")
            with self.assertRaisesRegex(RuntimeError, "primary") as caught:
                with r.math_ref.Reads(self.io) as reads:
                    reads.read(path)
                    path.write_bytes(b"modified")
                    raise RuntimeError("primary")
            self.assertTrue(any("Secondary read-after" in note for note in caught.exception.__notes__))


def capture_negative(name, mutation):
    def test(self):
        data = dict(self.data)
        mutation(data)
        with self.assertRaises((ValueError, KeyError)):
            r.audit_capture(data, LIBRARY, self.io)
    setattr(FaultContracts, "test_reject_" + name, test)


for name, mutation in (
    ("missing_output", lambda d: d.pop("driver-certified/fresh-output.f32")),
    ("failed_control", lambda d: d.update({"driver-certified/failed-control.bin": bytes(64)})),
    ("retry_control", lambda d: d.update({"driver-old/failed-retry-control.bin": bytes(64)})),
    ("truncated_output", lambda d: d.update({"heap/recovered-4-output.f32": b"\0"})),
    ("nonfinite_output", lambda d: d.update({"driver-certified/fresh-output.f32": struct.pack("<I", 0x7fc00001) * 65})),
    ("fresh_changed", lambda d: d.update({"driver-old/fresh-output.f32": bytes(260)})),
    ("wrong_input", lambda d: d.update({"input.f32": bytes(260)})),
    ("old_diagnostic", lambda d: d.update({"old-warm-old-diagnostic.bin": bytes(24)})),
    ("published_failed_diagnostic", lambda d: d.update({"driver-old/unpublished-old-diagnostic.bin": bytes(24)})),
    ("changed_retry_diagnostic", lambda d: d.update({"driver-certified/failed-retry-old-diagnostic.bin": bytes(24)})),
    ("nil_false", lambda d: mutate_json(d,"heap/rejected-1-heap.json",lambda j:j.update(SDK_returned_nil=False))),
    ("wrong_last_request", lambda d: mutate_json(d,"heap/rejected-4-heap.json",lambda j:j.update(requested_bytes=64))),
    ("not_full_heap", lambda d: mutate_json(d,"heap/rejected-1-heap.json",lambda j:j.update(heap_used_bytes=0))),
    ("heap_generic_error", lambda d: mutate_json(d,"heap/rejected-1-error.json",lambda j:j.update(original_error="allocation failed"))),
    ("nil_factory", lambda d: mutate_json(d,"heap/rejected-4-sdk.json",lambda j:j.update(public_factory_requests=1))),
    ("nil_certificate", lambda d: mutate_json(d,"heap/rejected-1-certificate.json",lambda j:j.update(accepted=False))),
    ("recovery_still_nil", lambda d: mutate_json(d,"heap/recovered-4-heap.json",lambda j:j.update(SDK_returned_nil=True))),
    ("heap_not_released", lambda d: mutate_json(d,"heap/same-heap-release.json",lambda j:j.update(used_after=256))),
    ("driver_completed", lambda d: mutate_json(d,"driver-old/actual-fault.json",lambda j:j.update(status=4))),
    ("driver_wrong_domain", lambda d: mutate_json(d,"driver-certified/actual-fault.json",lambda j:j.update(domain="other"))),
    ("driver_wrong_code", lambda d: mutate_json(d,"driver-certified/actual-fault.json",lambda j:j.update(code=1))),
    ("host_release", lambda d: mutate_json(d,"driver-old/actual-fault.json",lambda j:j.update(host_fallback_released=True))),
    ("failure_copied", lambda d: mutate_json(d,"driver-certified/failed-sdk.json",lambda j:j.update(raw_control_copied_after_original_wait=True))),
    ("failure_control_bytes", lambda d: mutate_json(d,"driver-certified/failed-sdk.json",lambda j:j.update(raw_control_bytes=64))),
    ("driver_null_pointer", lambda d: mutate_json(d,"driver-certified/failed-sdk.json",lambda j:j.update(indirect_buffer_pointer=0))),
    ("wrong_indirect_offset", lambda d: mutate_json(d,"driver-certified/failed-sdk.json",lambda j:j.update(indirect_offset=0))),
    ("driver_error_prefix_only", lambda d: mutate_json(d,"driver-old/failed-error.json",lambda j:j.update(original_error=r.ERROR_PREFIX))),
    ("driver_wrong_message", lambda d: mutate_json(d,"driver-old/failed-error.json",lambda j:j.update(original_error="Metal RMS nonfinite arithmetic/output"))),
    ("driver_wrong_argument", lambda d: mutate_json(d,"driver-old/failed-error.json",lambda j:j.update(certificate_argument_supplied=True))),
    ("retry_factory", lambda d: mutate_json(d,"driver-old/failed-retry-sdk.json",lambda j:j.update(public_factory_requests=1))),
    ("retry_certificate_changed", lambda d: mutate_json(d,"driver-certified/failed-retry-certificate.json",lambda j:j.update(accepted=False))),
    ("one_retry_missing", lambda d: mutate_json(d,"driver-certified/component-rebuild.json",lambda j:j["failed_retry_APIs"].pop())),
    ("old_executor_unfailed", lambda d: mutate_json(d,"driver-certified/component-rebuild.json",lambda j:j.update(old_executor_remains_failed=False))),
    ("ledger", lambda d: mutate_json(d,"driver-certified/component-rebuild.json",lambda j:j.update(resident_before=0))),
    ("Session_claim", lambda d: mutate_json(d,"driver-certified/component-rebuild.json",lambda j:j.update(public_session_reset_verified=True))),
    ("new_heap", lambda d: mutate_json(d,"manifest.json",lambda j:j["heaps"]["recovered"][1].update(same_heap_pointer=111))),
    ("scope_inflation", lambda d: mutate_json(d,"manifest.json",lambda j:j.update(performance_acceptance=True))),
):
    capture_negative(name, mutation)


def terminal_negative(name, mutation):
    def test(self):
        values = controls()
        mutation(*values)
        with self.assertRaises((ValueError, KeyError)):
            r.terminals(*values)
    setattr(FaultContracts, "test_receipt_reject_" + name, test)


for name, mutation in (
    ("nonboolean_wait", lambda rows, gates, tool, args: rows[0].update(original_Popen_wait=0)),
    ("exit", lambda rows, gates, tool, args: rows[0].update(actual_exit=1)),
    ("PID", lambda rows, gates, tool, args: rows[0].update(pid=9)),
    ("checker", lambda rows, gates, tool, args: gates[0].update(checker_pid=9)),
    ("busy", lambda rows, gates, tool, args: gates[0].update(active_rows=[9])),
    ("time", lambda rows, gates, tool, args: gates[0].update(observed_monotonic_ns=2001)),
    ("outer", lambda rows, gates, tool, args: tool.update(original_tool_terminal=False)),
    ("chunk", lambda rows, gates, tool, args: tool.update(chunk_id="unknown")),
):
    terminal_negative(name, mutation)


if __name__ == "__main__":
    unittest.main(verbosity=2)
