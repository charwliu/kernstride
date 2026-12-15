"""真实SDK RMS故障的独立CPU原件读者，仅证明component executor恢复。

同FD先验固定SHA再执行已冻结的独立整数参考/安全IO，不导入C++producer数学。
完整检查heap首尾nil、同heap恢复、SDK失败无control快照、两API拒绝及fresh全输出。
不执行SDK/GPU、不证明Session reset、物理提交、全模型或性能。
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import struct
import subprocess
from types import SimpleNamespace


SOURCE = "9a2c8199e3d29ce8a19fde59bf9e05598e45b4bb"
PRODUCTION = "0ae7ce6e7eb08e7dfa42df7f71f10a541e979b4e"
LIBRARY_SHA = "9878c34cffeaab80abd85ea3d916ffc587a038982c7b3a820be3811964393442"
MATH_PATH = Path(__file__).with_name("verify_rms_certified.py").absolute()
MATH_SHA = "71fa70cb4e71a81e9060d489013af41b38f753dd18174b4502de3e98142078a5"
NORMAL_REPORT_SHA = "dce21ca09239518939d1b93eba59353df6f50fec364e5608df07cdc5c04817df"
ERROR_PREFIX = "Metal RMS command: status=5; domain=MTLCommandBufferErrorDomain code=2; "


def need(condition, message):
    if not condition:
        raise ValueError(message)


def node(s):
    return (s.st_dev, s.st_ino, s.st_mode, s.st_nlink, s.st_size, s.st_mtime_ns, s.st_ctime_ns)


def load_math():
    """先SHA验证同FD完整源字节，之后只exec该拥有型bytes，禁止按路径重新import。"""
    fd = os.open(MATH_PATH, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    primary = None
    try:
        first = os.fstat(fd)
        need(stat.S_ISREG(first.st_mode) and first.st_nlink == 1 and 0 < first.st_size < 1 << 20, "Ordinary bounded frozen math source")
        raw = bytearray()
        while part := os.read(fd, 65536):
            raw.extend(part)
            need(len(raw) <= first.st_size, "Math source grew")
        need(len(raw) == first.st_size and node(first) == node(os.fstat(fd)) == node(MATH_PATH.lstat()), "Math same-FD/path guard")
        need(hashlib.sha256(raw).hexdigest() == MATH_SHA, "Fixed independent math SHA before exec")
    except BaseException as error:
        primary = error
        raise
    finally:
        try:
            os.close(fd)
        except BaseException as error:
            if primary is None:
                raise
            primary.add_note("Secondary math FD close: " + repr(error))
    scope = {"__name__": "Frozen_RMS_independent_fault_math", "__file__": str(MATH_PATH)}
    exec(compile(bytes(raw), str(MATH_PATH), "exec"), scope)
    return SimpleNamespace(**scope)


math_ref = load_math()
exact, integer = math_ref.exact, math_ref.integer


def reference():
    """固定65项交替正负一，无增益；完整结果仍用独立整数参考复算。"""
    inputs = [0xbf800000 if index % 2 else 0x3f800000 for index in range(65)]
    epsilon = math_ref.round_ratio(1, 1000000)
    value = math_ref.rms_reference(inputs, [], epsilon, 0)
    certificate = math_ref.certificate_reference(inputs)
    exact(certificate, dict(floor_sum=65 << 48, base_exponent=-48, lower_mean_bits=0x3f800000,
                           upper_mean_bits=0x3f800000, accepted=True), "Independent fixed accepted certificate")
    return inputs, epsilon, value, certificate


def success_files(prefix, certified):
    result = {prefix + "-sdk.json", prefix + "-output.f32"}
    if certified:
        result.update((prefix + "-control.bin", prefix + "-certificate.json"))
    else:
        result.add(prefix + "-old-diagnostic.bin")
    return result


def capture_files():
    result = {"manifest.json", "input.f32", "gain.f32", "epsilon.f32", "cpu-output.f32"}
    result.update(success_files("old-warm", False))
    for prefix in ("warm", "allocation-count", "recovered-1", "recovered-4"):
        result.update("heap/" + leaf for leaf in success_files(prefix, True))
    result.update("heap/" + leaf for leaf in ("allocation-count.json", "same-heap-release.json", "recovered-1-heap.json", "recovered-4-heap.json"))
    for ordinal in (1, 4):
        result.update(f"heap/rejected-{ordinal}-" + leaf for leaf in ("heap.json", "sdk.json", "certificate.json", "error.json"))
    for certified in (False, True):
        directory = "driver-certified/" if certified else "driver-old/"
        for prefix in ("warm", "fresh"):
            result.update(directory + leaf for leaf in success_files(prefix, certified))
        result.update(directory + leaf for leaf in ("actual-fault.json", "failed-sdk.json", "failed-certificate.json", "failed-error.json",
            "unpublished-old-diagnostic.bin", "failed-retry-sdk.json", "failed-retry-certificate.json",
            "failed-retry-old-diagnostic.bin", "component-rebuild.json"))
    return result


def fault_sdk(value, *, certified=False, state="unsubmitted"):
    """原fault_sdk的完整字段；status5从不允许CPU控制快照。"""
    need(state in ("unsubmitted", "completed", "failed"), "Explicit SDK lifecycle state")
    active = state != "unsubmitted"
    indirect = active and certified
    need(type(value) is dict, "SDK object")
    pointer = value.get("indirect_buffer_pointer")
    integer(pointer, 1 if indirect else 0, (1 << 64) - 1, "Actual indirect buffer pointer")
    if not indirect:
        exact(pointer, 0, "No indirect buffer outside certified command")
    exact(value, dict(public_factory_requests=int(active), control_bindings=int(indirect), indirect_method_calls=int(indirect),
        wait_method_calls=int(active), actual_SDK_status=5 if state == "failed" else 4 if active else 0,
        actual_error_present=state == "failed", retained_references=active, raw_control_copied_after_original_wait=False,
        raw_control_bytes=0, indirect_buffer_pointer=pointer, indirect_offset=32 if indirect else 0,
        threads=[64, 1, 1] if indirect else [0, 0, 0], invalid_mapping=False,
        physical_submissions_independently_verified=False), "Original SDK status/ABI/no unknown control read")
    return value


def heap_record(ordinal, refused):
    return dict(calls=ordinal, requested_bytes=64 if ordinal == 1 else 260, heap_bytes=1 << 20,
                heap_used_bytes=(1 << 20) if refused else 0, actual_heap_call=True, options_mismatch=False,
                SDK_returned_nil=refused, device_wide_memory_exhausted=False)


def error_record(value, message, code, supplied):
    exact(value, dict(returned_success=False, certificate_argument_supplied=supplied,
                      original_error=message, error_code=code), "Actual original Result and certificate argument")


def successful(data, prefix, certified, value, certificate, io):
    math_ref.words(data[prefix + "-output.f32"], 65)
    exact(data[prefix + "-output.f32"], value["output"], "Independent complete recovered/warm F32 bits")
    if certified:
        part = {leaf: data[leaf] for leaf in success_files(prefix, True)}
        math_ref.audit_sdk(part, prefix, certificate, False, io)
        exact(io.strict_json(data[prefix + "-certificate.json"]), certificate, "Public accepted certificate after SDK success")
    else:
        fault_sdk(io.strict_json(data[prefix + "-sdk.json"]), state="completed")
        exact(data[prefix + "-old-diagnostic.bin"], value["diagnostic"], "All old diagnostic bytes independently recomputed")


def heap_cases(data, value, certificate, io):
    part = {leaf[5:]: raw for leaf, raw in data.items() if leaf.startswith("heap/")}
    for prefix in ("warm", "allocation-count", "recovered-1", "recovered-4"):
        successful(part, prefix, True, value, certificate, io)
    count = dict(calls=4, requested_bytes=0, heap_bytes=1 << 20, heap_used_bytes=1 << 20, actual_heap_call=False,
                 options_mismatch=False, SDK_returned_nil=False, device_wide_memory_exhausted=False)
    exact(io.strict_json(part["allocation-count.json"]), count, "Observed all four original SDK allocations")
    rejected = []
    for ordinal in (1, 4):
        prefix = f"rejected-{ordinal}"
        heap = heap_record(ordinal, True)
        exact(io.strict_json(part[prefix + "-heap.json"]), heap, "Actual full heap first/last nil and request sizes")
        sdk = fault_sdk(io.strict_json(part[prefix + "-sdk.json"]))
        exact(io.strict_json(part[prefix + "-certificate.json"]), math_ref.SENTINEL, "Nil must not publish certificate")
        error_record(io.strict_json(part[prefix + "-error.json"]), "Metal shared buffer allocation", 6, True)
        rejected.append(dict(ordinal=ordinal, heap=heap, SDK=sdk, original_error="Metal shared buffer allocation", certificate_sentinel_preserved=True))
    release = dict(schema="sdk-same-heap-release-v1", heap_bytes=1 << 20, used_before=1 << 20,
                   used_after=0, available_after=1 << 20, fill_buffer_released=True)
    exact(io.strict_json(part["same-heap-release.json"]), release, "Original heap fill owner release")
    for ordinal in (1, 4):
        exact(io.strict_json(part[f"recovered-{ordinal}-heap.json"]), heap_record(ordinal, False), "Same ordinal actual nonnil on released heap")
    return rejected, release


def driver_case(data, certified, value, certificate, io):
    directory = "driver-certified/" if certified else "driver-old/"
    part = {leaf[len(directory):]: raw for leaf, raw in data.items() if leaf.startswith(directory)}
    for prefix in ("warm", "fresh"):
        successful(part, prefix, certified, value, certificate, io)
    driver = dict(wait_encoded=True, host_fallback_released=False, host_release_bound_seconds=15,
                  status=5, domain="MTLCommandBufferErrorDomain", code=2)
    exact(io.strict_json(part["actual-fault.json"]), driver, "Actual original driver domain/code2 and no host release")
    sdk = fault_sdk(io.strict_json(part["failed-sdk.json"]), certified=certified, state="failed")
    result = io.strict_json(part["failed-error.json"])
    need(type(result) is dict and type(result.get("original_error")) is str, "Complete original SDK error text")
    message = result["original_error"]
    need(re.fullmatch(re.escape(ERROR_PREFIX) + r"[^\r\n\x00]+", message) is not None, "Full original status/domain/code prefix and nonempty SDK description")
    error_record(result, message, 0, certified)
    diagnostic_sentinel = struct.pack("<4IQ", 0x3f800000, 0x40000000, 0x40400000, 0x40800000, 0x123456789abcdef0)
    for prefix in ("failed", "failed-retry"):
        exact(io.strict_json(part[prefix + "-certificate.json"]), math_ref.SENTINEL, "Original/retry certificate never published")
    for leaf in ("unpublished-old-diagnostic.bin", "failed-retry-old-diagnostic.bin"):
        exact(part[leaf], diagnostic_sentinel, "Original/retry diagnostic sentinel unchanged")
    retry = fault_sdk(io.strict_json(part["failed-retry-sdk.json"]))
    retries = [dict(API=api, error_code=5, original_error="Metal RMS input ownership/state", observed_factory_requests_so_far=0)
               for api in ("rms_norm_certified", "rms_norm")]
    rebuilt = dict(certified=certified, driver=driver, SDK=sdk, failed_retry_SDK=retry, failed_retry_APIs=retries,
        both_old_and_certified_retries_verified=True, failed_retry_certificate_sentinel_preserved=True,
        failed_retry_old_diagnostic_sentinel_preserved=True, original_error=message, certificate_argument_supplied=certified,
        certificate_sentinel_preserved=True, old_diagnostic_argument_supplied=not certified, SDK_failure_control_copied=False,
        recovery_kind="component-executor-rebuild", public_session_reset_verified=False, old_executor_remains_failed=True,
        fresh_output_full_bit_equal_to_warm=True, warm_output_file="warm-output.f32", fresh_output_file="fresh-output.f32",
        resident_before=260, fresh_resident_after_output_release=260)
    exact(io.strict_json(part["component-rebuild.json"]), rebuilt, "Both failed APIs reject; original primary error; fresh component full bridge and ledger")
    return rebuilt


def audit_capture(data, library, io):
    exact(set(data), capture_files(), "Complete fault set; failed/retry control files forbidden")
    inputs, epsilon, value, certificate = reference()
    for leaf, raw in (("input.f32", math_ref.payload(inputs)), ("gain.f32", b""),
                       ("epsilon.f32", math_ref.payload([epsilon])), ("cpu-output.f32", value["output"])):
        exact(data[leaf], raw, "Independent fixed fault fixture and complete output")
    successful(data, "old-warm", False, value, certificate, io)
    rejected, release = heap_cases(data, value, certificate, io)
    old = driver_case(data, False, value, certificate, io)
    certified = driver_case(data, True, value, certificate, io)
    manifest = io.strict_json(data["manifest.json"])
    need(type(manifest) is dict and type(manifest.get("heaps")) is dict, "Manifest heap object")
    recovered = manifest["heaps"].get("recovered")
    need(type(recovered) is list and len(recovered) == 2, "Both released-heap recovery ordinals")
    pointer = recovered[0].get("same_heap_pointer")
    integer(pointer, 1, (1 << 64) - 1, "Actual same original heap identity")
    wanted_recovered = [dict(ordinal=ordinal, heap=heap_record(ordinal, False), output_file=f"recovered-{ordinal}-output.f32",
                             same_heap_pointer=pointer, full_output_matches_warm=True, resident_after_release=260) for ordinal in (1, 4)]
    heaps = dict(observed_allocation_count=4, heap_bytes=1 << 20, source_expected_allocation_bytes=[64, 4, 24, 260],
                 rejected=rejected, same_heap_release=release, recovered=wanted_recovered)
    exact(manifest, dict(schema="rms-certified-faults-v1", status="complete_sdk_fault_scope", library=library,
        library_sha256_at_configure=LIBRARY_SHA, elements=65, gain="none", heaps=heaps, old_driver=old,
        certified_driver=certified, fresh_executor_full_output_verified=True, public_session_reset_verified=False,
        physical_submissions_independently_verified=False, model_executed=False, performance_acceptance=False), "Entire independently checked fault manifest")
    return dict(capture_files=len(data), complete_output_arrays=10, output_words=650,
        output_bits_independently_recomputed=True, certified_success_control_snapshots=6,
        heap_nil_ordinals=[1, 4], heap_request_bytes=[64, 260], original_heap_bytes=1 << 20,
        same_heap_complete_output_recovery=True, driver_cases=2, driver_status=5, driver_domain="MTLCommandBufferErrorDomain",
        driver_code=2, host_fallback_released=False, failed_APIs_per_driver=["rms_norm_certified", "rms_norm"],
        SDK_failure_control_read=False, physical_zero_grid_execution_count_verified=False,
        failed_executor_health_and_input_immutability_native_assertions_only=True,
        public_commit_calls_not_observed=True, original_error_descriptions_fully_retained=[old["original_error"], certified["original_error"]],
        SDK_description_not_independently_reconstructed=True, public_Session_reset_verified=False)


def terminals(records, checks, tool, args):
    need(type(records) is list and len(records) == 1 and type(checks) is list and len(checks) == 1, "One original validation native")
    expected_tool = dict(session_id=args.tool_session, chunk_id=args.tool_chunk, actual_exit=0, original_tool_terminal=True)
    if args.tool_session is None:
        expected_tool["exec_completed_directly"] = True
    exact(tool, expected_tool, "Original outer tool terminal")
    record, gate = records[0], checks[0]
    start = integer(record["started_monotonic_ns"], 1, (1 << 64) - 1, "Native start")
    end = integer(record["ended_monotonic_ns"], 1, (1 << 64) - 1, "Native end")
    observed = integer(gate["observed_monotonic_ns"], 1, (1 << 64) - 1, "Prelaunch time")
    need(observed <= start < end, "Actual original native interval")
    exact(gate, dict(name="validation", active_rows=[], checker_pid=args.checker_pid, own_pid_excluded=True,
                     observed_monotonic_ns=observed), "Actual caller-pinned checker PID and empty snapshot")
    command = record["command"]
    need(type(command) is list and len(command) == 3 and all(type(x) is str for x in command), "Original LIB NEWDIR command")
    executable, library = command[:2]
    need(Path(executable).is_absolute() and Path(library).is_absolute(), "Absolute actual executable/library")
    exact(record, dict(name="validation", pid=args.native_pid, actual_exit=0, original_Popen_wait=True,
        started_monotonic_ns=start, ended_monotonic_ns=end, command=[executable, library, str(args.root.absolute() / "validation")]), "Actual original Popen receipt")
    return executable, library, expected_tool


def runtime(raw, pid):
    providers, validation = {}, []
    for line in raw.decode("utf-8").splitlines():
        if line.startswith("runtime "):
            parts = line[8:].split(" -> ")
            need(len(parts) == 2 and parts[0] not in providers, "Unique actual private runtime provider")
            providers[parts[0]] = parts[1]
        elif line.startswith("image="):
            need(len(line) > 6, "Nonempty actual runtime image")
        elif line:
            match = re.fullmatch(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d+ engine-metal-rms-certified-faults\["
                                 + str(pid) + r":\d+\] Metal (API|GPU) Validation Enabled", line)
            need(match is not None, "Unexpected validation/runtime error: " + line)
            validation.append(match[1])
    exact(providers, math_ref.PROVIDERS, "Actual LLVM23 three private providers")
    exact(validation, ["API", "GPU"], "Actual API/Shader Validation enabled")


def verify(args):
    io = math_ref.load_safe_io()
    root, repository = args.root.absolute(), args.source_repository.absolute()
    normal_root = root.parent / "rms-certified-component"
    with math_ref.Reads(io) as reads:
        source_ids = {}
        for path in (Path(__file__).absolute(), Path(__file__).with_name("test_rms_certified_faults.py").absolute(), MATH_PATH, math_ref.IO_PATH):
            raw = reads.read(path, 1 << 20)
            source_ids[str(path)] = dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
        exact(source_ids[str(MATH_PATH)]["sha256"], MATH_SHA, "Frozen independent math identity after exec")
        before, after = reads.document(root / "before.json"), reads.document(root / "after.json")
        inputs = before["inputs"]
        need(type(inputs) is dict and len(inputs) == args.expected_input_count, "Actual caller-pinned input count")
        gate_path = normal_root / "independent-final-summary.json"
        exact(before, dict(schema="rms-certified-fault-inputs-v1", inputs=inputs, source_commit=SOURCE,
            production_source=PRODUCTION, library_sha256=LIBRARY_SHA,
            normal_gate=dict(summary=str(gate_path), identity=inputs[str(gate_path)]), complete_compile_runtime_closure=False,
            model_loaded=False, performance_capture=False, public_Session_reset_acceptance=False,
            late_QA_paths=[str(repository / "tests/performance" / leaf) for leaf in ("verify_rms_certified_faults.py", "test_rms_certified_faults.py")]), "Original bounded scope and normal gate binding")
        exact(after, dict(inputs=inputs, read_after_guards=True, native_failure=None), "All parent inputs original postguard")
        old_before, old_after = reads.document(normal_root / "before.json"), reads.document(normal_root / "after.json")
        exact(old_after, dict(inputs=old_before["inputs"], read_after_guards=True, native_failure=None), "Prior original normal pre/post identities")
        for path, identity in old_before["inputs"].items():
            exact(inputs.get(path), identity, "Every prior normal bound input inherited unchanged")
        for leaf in ("independent-normal.json", "independent-O.json"):
            raw = reads.read(normal_root / leaf, 1 << 20)
            exact(hashlib.sha256(raw).hexdigest(), NORMAL_REPORT_SHA, "Prior independently accepted report exact SHA")
        gate = reads.document(gate_path)
        need(gate.get("status") == "passed_limited_normal_component_scope", "Prior normal limited gate status")
        exact(gate.get("production_source"), PRODUCTION, "Same actual production archive source")
        exact(gate.get("library_sha256"), LIBRARY_SHA, "Same library across normal and faults")
        executable, library, original_tool = terminals(reads.document(root / "native-terminals.json"),
            reads.document(root / "prelaunch-checks.json"), reads.document(root / "original-tool-terminal.json"), args)
        for path in (executable, library, str(root / "run-current.py"), str(MATH_PATH)):
            need(path in inputs, "Actual native/controller/library/math reference prebound")
        exact(inputs[library]["sha256"], LIBRARY_SHA, "Frozen library exact identity")
        for relative in ("tests/metal/rms_certified_faults.cpp", "tests/metal/rms_certified.cpp", "tests/metal/sdk_fault_source.hpp",
                         "tests/performance/rms-certified-faults/CMakeLists.txt", "src/metal/rms_certified_internal.hpp", "src/metal/rms_certified.metal"):
            path = repository / relative
            raw = reads.read(path, 1 << 20)
            exact(inputs.get(str(path)), dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest()), "Actual test/production source prebinding")
            exact(raw, subprocess.check_output(["git", "-C", str(repository), "show", SOURCE + ":" + relative]), "Frozen final source bytes, not draft")
        initial = io.input_pass(inputs)
        exact(reads.read(root / "validation.stdout"), b"PASS certified RMS actual SDK heap1/4 and driver5/code2; same-heap and component fresh full-bit recovery\n", "Original fault-scope stdout")
        runtime(reads.read(root / "validation.stderr"), args.native_pid)
        tree, files, directories = io.tree(root / "validation")
        exact(files, capture_files(), "Closed actual fault capture set")
        exact(directories, {"heap", "driver-old", "driver-certified"}, "Exact scoped capture directories")
        data = {leaf: reads.read(root / "validation" / leaf) for leaf in sorted(files)}
        checked = audit_capture(data, library, io)
        exact(io.input_pass(inputs), initial, "All parent input SHA/alias/node full second pass")
    exact(io.tree(root / "validation")[0], tree, "Final capture file set/node guard")
    return dict(schema="rms-certified-faults-independent-v1", status="passed_limited_fault_component_scope",
        source_commit=SOURCE, production_source=PRODUCTION, library_sha256=LIBRARY_SHA, prior_normal_report_sha256=NORMAL_REPORT_SHA,
        input_count=len(inputs), full_input_SHA_passes=2, capture_read_passes=2, capture=checked,
        capture_identities={leaf: dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest()) for leaf, raw in data.items()},
        original_native_pid=args.native_pid, actual_checker_pid=args.checker_pid, original_tool=original_tool,
        reader_sources=source_ids, new_QA_sources_late_bound_not_producer_prebound=True,
        all_read_after_guards_verified=True, complete_compile_runtime_closure=False, continuous_quiescence_verified=False,
        physical_submissions_independently_verified=False, public_Session_reset_acceptance=False,
        Qwen_whole_model_acceptance=False, external_oracle_equivalence=False, performance_acceptance=False, P0_complete=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source-repository", type=Path, required=True)
    parser.add_argument("--expected-input-count", type=int, required=True)
    parser.add_argument("--native-pid", type=int, required=True)
    parser.add_argument("--checker-pid", type=int, required=True)
    parser.add_argument("--tool-session", type=lambda value: None if value == "direct" else int(value), required=True)
    parser.add_argument("--tool-chunk", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    need(args.expected_input_count > 0 and args.native_pid > 0 and args.checker_pid > 0 and args.tool_chunk
         and (args.tool_session is None or args.tool_session > 0), "Explicit actual count/PID/outer pins")
    need(not args.output.exists() and not args.output.is_symlink() and args.output.parent.is_dir(), "New report destination")
    need(not args.output.resolve().is_relative_to((args.root / "validation").resolve()), "Report outside sealed capture")
    result = verify(args)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
