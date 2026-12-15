"""三类公开SDK缓冲请求校准的独立CPU读者；不加载SDK、模型或生产者。

--capture仅复读小型manifest；--root须显式钉住父原PID、工具终态与输入数。
设备分配、进程footprint和生命周期最大值分别保留，不相加、不推算瞬时峰值。
只复用固定SHA的安全FD/strictJSON/输入别名守卫；不调用旧读者的模型验证。
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess
from types import SimpleNamespace


IO_SHA = "a1c4f80b2f16bef042c5e8bc417be7952784eacf852c87dc5ac8703ab8244afb"
IO_PATH = Path(__file__).absolute().with_name("evidence_io.py")
REQUEST_SCOPE = ("current thread top-level three ordinary newBuffer selectors only; "
                 "excludes sparse/heap and internal paths")
PROCESS_SCOPE = ("whole current process; lifetime maximum includes setup/warmup; "
                 "overlaps shared Metal memory")
SELECTORS = ("newBufferWithLength:options:", "newBufferWithBytes:length:options:",
             "newBufferWithBytesNoCopy:length:options:deallocator:")
SOURCE_FILES = ("tests/performance/gpu_resource_observer.hpp",
                "tests/performance/resource_observer_probe.cpp",
                "tests/performance/resource-observer/CMakeLists.txt")
PROVIDERS = {"std::generic_category": "/opt/llvm/23.1.5/lib/c++/libc++.1.0.dylib",
             "__cxa_throw": "/opt/llvm/23.1.5/lib/c++/libc++abi.1.0.dylib",
             "_Unwind_Resume": "/opt/llvm/23.1.5/lib/unwind/libunwind.1.0.dylib"}


def need(condition, message):
    """显式检查，不使用会被-O移除的assert。"""
    if not condition:
        raise ValueError(message)


def stamp(s):
    return (s.st_dev, s.st_ino, s.st_mode, s.st_nlink, s.st_size, s.st_mtime_ns, s.st_ctime_ns)


def bootstrap():
    """同FD读取冻结CPU helper；此阶段不读取任何捕获或模型。"""
    fd = os.open(IO_PATH, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    primary = None
    try:
        first = os.fstat(fd)
        need(stat.S_ISREG(first.st_mode) and first.st_nlink == 1 and 0 < first.st_size < 1 << 20,
             "Ordinary bounded immutable CPU helper")
        raw = bytearray()
        while True:
            part = os.read(fd, 65536)
            if not part:
                break
            raw.extend(part)
            need(len(raw) <= first.st_size, "Helper grew")
        need(len(raw) == first.st_size and stamp(first) == stamp(os.fstat(fd)) == stamp(IO_PATH.lstat()),
             "Helper FD/path read guard")
        need(hashlib.sha256(raw).hexdigest() == IO_SHA, "Immutable CPU helper SHA")
    except BaseException as error:
        primary = error
        raise
    finally:
        try:
            os.close(fd)
        except BaseException as error:
            if primary is None:
                raise
            primary.add_note("Secondary helper FD close: " + repr(error))
    namespace = {"__name__": "Resource_observer_safe_CPU_IO", "__file__": str(IO_PATH)}
    exec(compile(bytes(raw), str(IO_PATH), "exec"), namespace)
    return SimpleNamespace(**namespace)


io = bootstrap()
exact, uint = io.exact, io.uint


def fields(value, names, label):
    need(type(value) is dict and set(value) == set(names), label + ": exact fields")


def flags(value, expected, label):
    need(type(value) is dict, label + ": object")
    for key, wanted in expected.items():
        need(key in value, label + ": missing " + key)
        exact(value[key], wanted, label + "." + key)


def process_snapshot(value):
    """OS失败仍是原始测量结果；无读数必须为null，不伪装成0。"""
    fields(value, {"proc_pid_rusage_return", "errno", "physical_footprint_bytes",
                   "lifetime_max_physical_footprint_bytes", "resident_size_bytes", "scope"}, "OS snapshot")
    exact(value["scope"], PROCESS_SCOPE, "Process/lifetime scope")
    code = value["proc_pid_rusage_return"]
    need(type(code) is int and code in (0, -1), "Original proc_pid_rusage return")
    need(uint(value["errno"], "Captured errno") <= (1 << 31) - 1, "Bounded errno")
    if code == 0:
        exact(value["errno"], 0, "Successful OS read clears recorded errno")
    for name in ("physical_footprint_bytes", "lifetime_max_physical_footprint_bytes", "resident_size_bytes"):
        if code == 0:
            uint(value[name], name)
        else:
            exact(value[name], None, "Failed OS read has no " + name)


def validate(manifest):
    """校准的固定三请求合同；不把请求长度和OS/device读数混为同一指标。"""
    fields(manifest, {"schema", "status", "requests", "process_before", "process_while_alive",
        "process_after_release", "device_allocated_before", "device_allocated_while_alive",
        "device_allocated_after_release", "window_begin_ns", "window_end_ns", "OS_page_bytes",
        "original_copy_and_alias_verified", "original_deallocator_callbacks_by_capture_end",
        "original_deallocator_munmap_result", "models_loaded", "GPU_compute_commands_submitted",
        "performance_acceptance"}, "Calibration")
    flags(manifest, dict(schema="GPU-resource-observer-calibration-v1", status="complete",
        original_copy_and_alias_verified=True, models_loaded=False, GPU_compute_commands_submitted=0,
        performance_acceptance=False), "Calibration")
    page = uint(manifest["OS_page_bytes"], "Actual OS page", positive=True)
    need(page >= 4096 and page & (page - 1) == 0, "Actual OS page power of two")
    begin = uint(manifest["window_begin_ns"], "C++ window begin", positive=True)
    end = uint(manifest["window_end_ns"], "C++ window end", positive=True)
    need(end > begin, "Positive same-clock observation window")
    requests = manifest["requests"]
    expected = dict(schema="GPU-SDK-resource-requests-v1", calls=3, saved_events=3, capacity=8192,
        overflow=False, scope=REQUEST_SCOPE, complete_current_thread_requests=True,
        background_threads_observed=False, heap_texture_and_driver_internal_allocations_observed=False,
        deallocations_or_live_buffer_inventory_observed=False, SDK_request_bytes_are_physical_pages=False,
        alias_bytes_are_upload_copy_bytes=False, device_allocated_bytes_are_process_footprint=False,
        all_CPU_copy_bytes=None, complete_instantaneous_physical_peak_bytes=None,
        instrumentation_overhead_present=True, performance_acceptance=False)
    fields(requests, {*expected, "events"}, "Request observation")
    flags(requests, expected, "Request observation")
    events = requests["events"]
    need(type(events) is list and len(events) == 3, "Exactly three actual top-level calls")
    address, buffers, previous, spans = None, set(), begin, []
    for event, selector, size in zip(events, SELECTORS, (64, 32, page)):
        fields(event, {"selector", "requested_bytes", "resource_options", "device_address",
            "returned_buffer_address", "returned_nil", "returned_buffer_length", "host_begin_ns",
            "host_end_ns", "device_current_allocated_bytes_after_call"}, "Original request")
        flags(event, dict(selector=selector, requested_bytes=size, resource_options=0,
                           returned_nil=False, returned_buffer_length=size), "Original request ABI")
        device = uint(event["device_address"], "Real receiver", positive=True)
        if address is None:
            address = device
        exact(device, address, "One actual device receiver")
        buffer = uint(event["returned_buffer_address"], "Real nonnil result", positive=True)
        need(buffer not in buffers, "Three simultaneously owned objects have distinct addresses")
        buffers.add(buffer)
        start, stop = (uint(event[key], key, positive=True) for key in ("host_begin_ns", "host_end_ns"))
        need(previous <= start <= stop <= end, "Actual SDK spans ordered inside C++ window")
        previous = stop
        spans.append(stop - start)
        uint(event["device_current_allocated_bytes_after_call"], "Actual SDK allocated bytes")
    callbacks = uint(manifest["original_deallocator_callbacks_by_capture_end"], "Observed callbacks")
    need(callbacks in (0, 1), "Single original no-copy object, at most one deallocator callback")
    result = manifest["original_deallocator_munmap_result"]
    if callbacks == 0:
        exact(result, None, "No observed callback implies unmeasured munmap result")
    else:
        need(type(result) is int and result in (0, -1), "Actual munmap return, no bool coercion")
    for key in ("process_before", "process_while_alive", "process_after_release"):
        process_snapshot(manifest[key])
    for key in ("device_allocated_before", "device_allocated_while_alive", "device_allocated_after_release"):
        uint(manifest[key], key)
    return dict(schema="resource-observer-independent-v1", status="passed",
        calibration_contract_passed=True, request_count=3, requested_bytes=[64, 32, page],
        selectors=list(SELECTORS), request_method_spans_ns=spans, sum_method_span_ns=sum(spans),
        window_ns=end - begin, original_deallocator_callbacks_by_capture_end=callbacks,
        original_deallocator_munmap_result=result,
        successful_deallocator_unmap_observed=callbacks == 1 and result == 0,
        OS_snapshots={key: manifest[key] for key in ("process_before", "process_while_alive", "process_after_release")},
        device_snapshots={key: manifest[key] for key in ("device_allocated_before", "device_allocated_while_alive",
                                                       "device_allocated_after_release")},
        actual_event_device_allocated_bytes=[event["device_current_allocated_bytes_after_call"] for event in events],
        copy_and_alias_contents_are_native_assertions_only=True, deallocator_arguments_are_not_raw_captured=True,
        allocations_on_other_threads_or_heap_or_internal_paths_verified=False,
        all_CPU_copy_bytes=None, complete_instantaneous_physical_peak_bytes=None,
        probe_declared_GPU_compute_commands=0, GPU_command_calls_independently_intercepted=False,
        models_loaded=False, model_resource_acceptance=False, P0_complete=False,
        performance_acceptance=False, instrumentation_overhead_present=True)


class Reads:
    """同FD读取，并在成功或主错误后复读所有已消费文件，保留主错误。"""
    def __init__(self):
        self.consumed = {}

    def __enter__(self):
        return self

    def read(self, path, maximum=2 << 20):
        path = Path(path).absolute()
        raw, identity = io.read_file(path, maximum)
        current = (raw, identity, stamp(path.lstat()), maximum)
        if path in self.consumed:
            exact(current, self.consumed[path], "Repeated source/control read")
        self.consumed[path] = current
        return raw

    def document(self, path):
        return io.strict_json(self.read(path))

    def sources(self):
        return {str(path): dict(bytes=len(self.read(path, 1 << 20)),
                               sha256=hashlib.sha256(self.read(path, 1 << 20)).hexdigest())
                for path in (Path(__file__).absolute(), IO_PATH)}

    def __exit__(self, kind, primary, traceback):
        try:
            for path, (raw, identity, node, maximum) in self.consumed.items():
                again, after = io.read_file(path, maximum)
                exact(again, raw, "Full source/control read-after bytes")
                exact(after, identity, "Full source/control read-after SHA")
                exact(stamp(path.lstat()), node, "Source/control node read-after")
        except BaseException as error:
            if primary is None:
                raise
            primary.add_note("Secondary read-after guard: " + repr(error))
        return False


def verify_capture(capture):
    """唯一manifest的完整集合、双遍字节和源守卫；不打开其他输入。"""
    capture = Path(capture).absolute()
    before, files, directories = io.tree(capture)
    exact(files, {"manifest.json"}, "Exact calibration capture file set")
    exact(directories, set(), "Flat calibration capture")
    with Reads() as reads:
        sources = reads.sources()
        result = validate(reads.document(capture / "manifest.json"))
        result.update(reader_sources=sources, capture_files=1, full_capture_read_passes=2,
                      source_capture_read_after_guard_verified=True)
    exact(io.tree(capture)[0], before, "Capture file set/node read-after")
    return result


def receipts(native, checks, tool, args):
    """只接受caller明确钉住的原进程和工具终态；不从positive PID推造成功。"""
    need(type(native) is list and len(native) == 1, "One original native record")
    record = native[0]
    flags(record, dict(pid=args.native_pid, actual_exit=0, original_Popen_wait=True,
                       wait_error=None), "Original native terminal")
    uint(record["pid"], "Actual PID", positive=True)
    if "wait_returncode" in record:
        exact(record["wait_returncode"], 0, "Separate original wait returncode")
    start = uint(record["started_monotonic_ns"], "Python native interval begin", positive=True)
    stop = uint(record["ended_monotonic_ns"], "Python native interval end", positive=True)
    need(stop > start, "Positive original native lifetime")
    command = record["command"]
    need(type(command) is list and len(command) == 2 and all(type(x) is str for x in command),
         "Actual probe binary/output invocation")
    exact(command[1], str(args.root.absolute() / "capture"), "Actual capture argument")
    need(Path(command[0]).is_absolute(), "Absolute actual binary")
    need(type(checks) is list and len(checks) == 1, "One original prelaunch snapshot")
    flags(checks[0], dict(checker_pid=args.checker_pid, own_pid_excluded=True, active_rows=[]), "Prelaunch snapshot")
    uint(args.checker_pid, "Caller actual checker PID", positive=True)
    observed = uint(checks[0]["observed_monotonic_ns"], "Python gate timestamp", positive=True)
    need(start <= observed <= stop, "Same Python clock gate within recorded original interval")
    expected = dict(session_id=args.tool_session, chunk_id=args.tool_chunk, actual_exit=0, original_tool_terminal=True)
    if args.tool_session is None:
        expected["exec_command_completed_directly"] = True
    exact(tool, expected, "Exact caller original tool terminal")
    return command, stop - start


def runtime_providers(raw):
    """核对唯一三行实际私有provider；不依赖image列表中的同名系统库。"""
    found = {}
    for line in raw.decode("utf-8").splitlines():
        if line.startswith("runtime "):
            pieces = line.removeprefix("runtime ").split(" -> ")
            need(len(pieces) == 2 and pieces[0] not in found, "Unique runtime provider record")
            found[pieces[0]] = pieces[1]
    exact(found, PROVIDERS, "Actual private runtime provider paths")


def verify_root(args):
    """仅显式root模式读取父输入集合；无模型接受范围，无来源闭包补签。"""
    root = args.root.absolute()
    with Reads() as reads:
        sources = reads.sources()
        before, after = (reads.document(root / name) for name in ("before.json", "after.json"))
        flags(before, dict(source_commit=args.source_commit, models_loaded=False, performance_capture=False,
                           complete_compile_runtime_closure=False), "Parent declared limited scope")
        inputs = before["inputs"]
        need(type(inputs) is dict and len(inputs) == args.expected_input_count, "Caller prebound exact input count")
        flags(after, dict(inputs=inputs, inputs_unchanged=True), "Original full pre/post identities")
        command, duration = receipts(reads.document(root / "native-terminal.json"),
            reads.document(root / "prelaunch-checks.json"), reads.document(root / "original-tool-terminal.json"), args)
        need(command[0] in inputs and str(root / "run-current.py") in inputs, "Bound binary and controller")
        for relative in SOURCE_FILES:
            path = args.source_repository.absolute() / relative
            raw = reads.read(path, 1 << 20)
            identity = dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
            exact(inputs.get(str(path)), identity, "Actual bound producer source: " + relative)
            original = subprocess.check_output(["git", "-C", str(args.source_repository), "show",
                                                args.source_commit + ":" + relative])
            exact(raw, original, "Actual frozen Git source: " + relative)
        stdout = reads.read(root / "native.stdout")
        exact(stdout, b"PASS three original SDK buffer selectors; copy/alias preserved; no GPU compute submitted\n",
              "Original successful native stdout")
        runtime_providers(reads.read(root / "native.stderr"))
        first = io.input_pass(inputs)
        result = verify_capture(root / "capture")
        need(result["window_ns"] <= duration, "C++ window duration fits native lifetime; epochs never subtracted")
        exact(io.input_pass(inputs), first, "Full input SHA/alias/node two-pass equality")
        dependency = str(args.source_repository.absolute() / "tests/metal/sdk_fault_source.hpp")
        result.update(parent_input_count=len(inputs), full_input_SHA_passes=2,
            original_native_pid=args.native_pid, original_tool=dict(session_id=args.tool_session,
                chunk_id=args.tool_chunk, actual_exit=0, original_tool_terminal=True),
            original_Popen_wait_verified_as_boolean=True, original_receipts_verified=True,
            prelaunch_snapshot_empty=True, continuous_quiescence_verified=False,
            source_commit=args.source_commit, reader_sources=sources, actual_private_providers_verified=True,
            SDK_method_dependency_prebound=dependency in inputs, complete_compile_runtime_closure=False)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--capture", type=Path)
    mode.add_argument("--root", type=Path)
    parser.add_argument("--source-commit")
    parser.add_argument("--source-repository", type=Path)
    parser.add_argument("--expected-input-count", type=int)
    parser.add_argument("--native-pid", type=int)
    parser.add_argument("--checker-pid", type=int)
    parser.add_argument("--tool-session", type=lambda s: None if s == "direct" else int(s))
    parser.add_argument("--tool-chunk")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    need(not args.output.exists() and not args.output.is_symlink() and args.output.parent.is_dir(), "New report destination")
    capture = args.capture or args.root / "capture"
    need(not args.output.absolute().is_relative_to(capture.absolute()), "Report outside frozen capture")
    if args.root:
        need(args.source_commit and re.fullmatch(r"[0-9a-f]{40}", args.source_commit) and args.source_repository
             and args.expected_input_count and args.native_pid and args.checker_pid and args.tool_chunk,
             "Explicit source/count/PID/checker/tool original pins required")
        result = verify_root(args)
    else:
        result = verify_capture(args.capture)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
