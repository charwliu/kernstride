"""资源观察器读者的有界纯CPU正反例；合成JSON不是SDK校准证据。"""

import copy
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest


path = Path(__file__).with_name("verify_resource_observer.py")
spec = importlib.util.spec_from_file_location("Resource_observer_independent_CPU", path)
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)


def fixture(page=16384):
    """三个仍同时拥有的原对象，允许设备读数因无关分配变化而下降。"""
    process = dict(proc_pid_rusage_return=0, errno=0, physical_footprint_bytes=123,
        lifetime_max_physical_footprint_bytes=999, resident_size_bytes=456, scope=r.PROCESS_SCOPE)
    events = []
    for i, (selector, size) in enumerate(zip(r.SELECTORS, (64, 32, page))):
        events.append(dict(selector=selector, requested_bytes=size, resource_options=0, device_address=100,
            returned_buffer_address=200 + i, returned_nil=False, returned_buffer_length=size,
            host_begin_ns=101 + i * 10, host_end_ns=106 + i * 10,
            device_current_allocated_bytes_after_call=400 - i))
    requests = dict(schema="GPU-SDK-resource-requests-v1", calls=3, saved_events=3, capacity=8192,
        overflow=False, scope=r.REQUEST_SCOPE, complete_current_thread_requests=True, events=events,
        background_threads_observed=False, heap_texture_and_driver_internal_allocations_observed=False,
        deallocations_or_live_buffer_inventory_observed=False, SDK_request_bytes_are_physical_pages=False,
        alias_bytes_are_upload_copy_bytes=False, device_allocated_bytes_are_process_footprint=False,
        all_CPU_copy_bytes=None, complete_instantaneous_physical_peak_bytes=None,
        instrumentation_overhead_present=True, performance_acceptance=False)
    return dict(schema="GPU-resource-observer-calibration-v1", status="complete", requests=requests,
        process_before=copy.deepcopy(process), process_while_alive=copy.deepcopy(process),
        process_after_release=copy.deepcopy(process), device_allocated_before=900,
        device_allocated_while_alive=800, device_allocated_after_release=950,
        window_begin_ns=100, window_end_ns=140, OS_page_bytes=page,
        original_copy_and_alias_verified=True, original_deallocator_callbacks_by_capture_end=1,
        original_deallocator_munmap_result=0, models_loaded=False, GPU_compute_commands_submitted=0,
        performance_acceptance=False)


def controls(root=Path("/synthetic/root")):
    args = SimpleNamespace(root=root, native_pid=27, checker_pid=24, tool_session=72, tool_chunk="abc123")
    native = [dict(pid=27, actual_exit=0, original_Popen_wait=True, wait_error=None,
        command=["/synthetic/bin/probe", str(root / "capture")],
        started_monotonic_ns=1000, ended_monotonic_ns=2000)]
    checks = [dict(checker_pid=24, observed_monotonic_ns=1100, own_pid_excluded=True, active_rows=[])]
    tool = dict(session_id=72, chunk_id="abc123", actual_exit=0, original_tool_terminal=True)
    return native, checks, tool, args


class ContractTests(unittest.TestCase):
    def reject(self, change):
        value = fixture()
        change(value)
        with self.assertRaises((ValueError, KeyError)):
            r.validate(value)

    def test_three_actual_selectors(self):
        out = r.validate(fixture())
        self.assertEqual(out["requested_bytes"], [64, 32, 16384])
        self.assertEqual(out["sum_method_span_ns"], 15)
        self.assertFalse(out["GPU_command_calls_independently_intercepted"])
        self.assertFalse(out["model_resource_acceptance"])
        self.assertIsNone(out["complete_instantaneous_physical_peak_bytes"])

    def test_page_from_actual_OS_not_fixed16K(self):
        self.assertEqual(r.validate(fixture(4096))["requested_bytes"], [64, 32, 4096])

    def test_unknown_schema(self):
        self.reject(lambda v: v.update(schema="other"))

    def test_extra_manifest_field(self):
        self.reject(lambda v: v.update(physical_peak=42))

    def test_missing_field(self):
        self.reject(lambda v: v.pop("process_before"))

    def test_bool_counts(self):
        self.reject(lambda v: v["requests"].update(calls=True))

    def test_float_counts(self):
        self.reject(lambda v: v["requests"].update(saved_events=3.0))

    def test_overflow(self):
        self.reject(lambda v: v["requests"].update(overflow=True))

    def test_incomplete(self):
        self.reject(lambda v: v["requests"].update(complete_current_thread_requests=False))

    def test_selector_order(self):
        self.reject(lambda v: v["requests"]["events"].reverse())

    def test_missing_event(self):
        self.reject(lambda v: v["requests"]["events"].pop())

    def test_wrong_original_option(self):
        self.reject(lambda v: v["requests"]["events"][0].update(resource_options=256))

    def test_copy_request_length(self):
        self.reject(lambda v: v["requests"]["events"][1].update(requested_bytes=64))

    def test_returned_length(self):
        self.reject(lambda v: v["requests"]["events"][2].update(returned_buffer_length=64))

    def test_nil_result(self):
        self.reject(lambda v: v["requests"]["events"][0].update(returned_nil=True, returned_buffer_address=0,
                                                                        returned_buffer_length=None))

    def test_two_device_receivers(self):
        self.reject(lambda v: v["requests"]["events"][2].update(device_address=101))

    def test_same_live_buffer_address(self):
        self.reject(lambda v: v["requests"]["events"][2].update(returned_buffer_address=200))

    def test_reversed_span(self):
        self.reject(lambda v: v["requests"]["events"][1].update(host_end_ns=110))

    def test_outside_window(self):
        self.reject(lambda v: v["requests"]["events"][2].update(host_end_ns=141))

    def test_overlap_calls(self):
        self.reject(lambda v: v["requests"]["events"][1].update(host_begin_ns=105))

    def test_no_callback_is_conditional_null(self):
        value = fixture()
        value.update(original_deallocator_callbacks_by_capture_end=0, original_deallocator_munmap_result=None)
        self.assertFalse(r.validate(value)["successful_deallocator_unmap_observed"])

    def test_no_callback_cannot_claim_unmap(self):
        self.reject(lambda v: v.update(original_deallocator_callbacks_by_capture_end=0))

    def test_callback_requires_result(self):
        self.reject(lambda v: v.update(original_deallocator_munmap_result=None))

    def test_callback_count_cannot_duplicate(self):
        self.reject(lambda v: v.update(original_deallocator_callbacks_by_capture_end=2))

    def test_munmap_failure_preserved_not_hidden(self):
        value = fixture()
        value["original_deallocator_munmap_result"] = -1
        out = r.validate(value)
        self.assertEqual(out["original_deallocator_munmap_result"], -1)
        self.assertFalse(out["successful_deallocator_unmap_observed"])

    def test_callback_bool_result_rejected(self):
        self.reject(lambda v: v.update(original_deallocator_munmap_result=False))

    def test_OS_failure_keeps_null_metrics(self):
        value = fixture()
        value["process_while_alive"].update(proc_pid_rusage_return=-1, errno=5,
            physical_footprint_bytes=None, lifetime_max_physical_footprint_bytes=None, resident_size_bytes=None)
        self.assertEqual(r.validate(value)["OS_snapshots"]["process_while_alive"]["errno"], 5)

    def test_OS_failure_cannot_claim_metric(self):
        self.reject(lambda v: v["process_before"].update(proc_pid_rusage_return=-1, errno=5))

    def test_OS_success_errno(self):
        self.reject(lambda v: v["process_before"].update(errno=5))

    def test_metric_negative(self):
        self.reject(lambda v: v["process_before"].update(physical_footprint_bytes=-1))

    def test_unmeasured_cannot_be_zero(self):
        self.reject(lambda v: v["requests"].update(complete_instantaneous_physical_peak_bytes=0))

    def test_scope_inflation_rejected(self):
        self.reject(lambda v: v["requests"].update(background_threads_observed=True))

    def test_fake_performance_acceptance_rejected(self):
        self.reject(lambda v: v.update(performance_acceptance=True))

    def test_unknown_CPUcopy_count_rejected(self):
        self.reject(lambda v: v["requests"].update(all_CPU_copy_bytes=32))

    def test_invalid_OSpage(self):
        self.reject(lambda v: v.update(OS_page_bytes=6144))

    def test_actual_decreasing_metric_not_rejected(self):
        value = fixture()
        value["process_after_release"]["physical_footprint_bytes"] = 1
        r.validate(value)


class ReceiptAndIOTests(unittest.TestCase):
    def test_exact_original_receipts(self):
        self.assertEqual(r.receipts(*controls())[1], 1000)

    def test_Popen_wait_is_boolean_not_zero(self):
        values = controls()
        values[0][0]["original_Popen_wait"] = 0
        with self.assertRaises(ValueError):
            r.receipts(*values)

    def test_wrong_caller_PID(self):
        values = controls()
        values[0][0]["pid"] = 28
        with self.assertRaises(ValueError):
            r.receipts(*values)

    def test_unknown_outer_is_not_success(self):
        values = controls()
        values[2]["actual_exit"] = None
        with self.assertRaises(ValueError):
            r.receipts(*values)

    def test_gate_outside_actual_interval(self):
        values = controls()
        values[1][0]["observed_monotonic_ns"] = 999
        with self.assertRaises(ValueError):
            r.receipts(*values)

    def test_busy_prelaunch(self):
        values = controls()
        values[1][0]["active_rows"] = [{"pid": 999}]
        with self.assertRaises(ValueError):
            r.receipts(*values)

    def test_direct_terminal(self):
        native, checks, tool, args = controls()
        args.tool_session = None
        tool.update(session_id=None, exec_command_completed_directly=True)
        r.receipts(native, checks, tool, args)

    def test_unique_private_provider_paths(self):
        raw = "\n".join("runtime " + k + " -> " + v for k, v in r.PROVIDERS.items()).encode()
        r.runtime_providers(raw)
        with self.assertRaises(ValueError):
            r.runtime_providers(raw + b"\nruntime __cxa_throw -> /usr/lib/libc++abi.dylib")

    def test_duplicate_truncated_nonfinite_JSON(self):
        for raw in (b'{"x":1,"x":2}', b'{"x":', b'{"x":NaN}', b'{"x":1e999}'):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                r.io.strict_json(raw)

    def test_capture_small_full_two_passes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "capture"
            path.mkdir()
            (path / "manifest.json").write_text(json.dumps(fixture()))
            out = r.verify_capture(path)
            self.assertEqual(out["full_capture_read_passes"], 2)
            self.assertTrue(out["source_capture_read_after_guard_verified"])

    def test_extra_capture_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "manifest.json").write_text(json.dumps(fixture()))
            (path / "extra").write_bytes(b"x")
            with self.assertRaises(ValueError):
                r.verify_capture(path)

    def test_control_symlink_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "target").write_bytes(b"small")
            (path / "alias").symlink_to(path / "target")
            with self.assertRaises(ValueError):
                r.io.read_file(path / "alias")

    def test_control_hardlink_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "target").write_bytes(b"small")
            r.os.link(path / "target", path / "other")
            with self.assertRaises(ValueError):
                r.io.read_file(path / "target")

    def test_input_alias_is_explicitly_supported(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "target").write_bytes(b"small")
            (path / "alias").symlink_to(path / "target")
            inputs = {str(path / "alias"): dict(bytes=5, sha256=hashlib.sha256(b"small").hexdigest())}
            self.assertEqual(len(r.io.input_pass(inputs)), 1)

    def test_read_after_modification_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "small"
            path.write_bytes(b"one")
            with self.assertRaises(ValueError):
                with r.Reads() as reads:
                    reads.read(path)
                    path.write_bytes(b"two")

    def test_primary_error_survives_secondary_guard(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "small"
            path.write_bytes(b"one")
            with self.assertRaisesRegex(RuntimeError, "primary") as caught:
                with r.Reads() as reads:
                    reads.read(path)
                    path.write_bytes(b"two")
                    raise RuntimeError("primary")
            self.assertTrue(any("Secondary" in note for note in caught.exception.__notes__))


if __name__ == "__main__":
    unittest.main()
