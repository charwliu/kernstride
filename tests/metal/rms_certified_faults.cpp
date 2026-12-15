/** @file
 * @brief 显式RMS的真实heap nil及有界driver超时；只证明component executor恢复。
 * @details 复用冻结normal采集器的SDK原样转发，不改其任何字节，不包含Qwen组件CPP。
 */
/** @brief 仅本次包含期间重命名冻结normal入口，不更改其源文件或执行它。 */
#define main rms_certified_frozen_normal_entry
#include "rms_certified.cpp"
#undef main

namespace {
constexpr uint64_t fault_heap_bytes = uint64_t{1} << 20; ///< 原SDK已满小heap大小。
constexpr uint64_t fault_elements = 65;                  ///< 两个SIMD以上，输入平方均值严格为一。
constexpr std::string_view rms_timeout_prefix =
    "Metal RMS command: status=5; domain=MTLCommandBufferErrorDomain code=2; "; ///< 原公共错误前缀。

/** @brief 固定65项交替正负一，无增益，必走已证明均值路径。 @return 完整CPU夹具。 */
Case fault_fixture() {
    Case c;
    c.name = "accepted65-gainnone";
    c.input.resize(fault_elements);
    for (size_t i = 0; i < c.input.size(); ++i) {
        c.input[i] = i % 2 ? -1.0f : 1.0f;
    }
    return c;
}
/** @brief 保存实际观测，失败终态绝不生成control快照；不强制把未提交状态称为SDK错误。
 * @param root 新目录。 @param label 文件前缀。 @param observed 原API窗口。 @param factories 原factory次数。
 * @return 实际SDK字段。
 */
V fault_sdk(const fs::path& root, std::string_view label, const Observation& observed, uint64_t factories) {
    // 只有冻结observe_wait确实在Completed后复制过，才可能写文件；status5不得读取raw数组。
    if (observed.copied) {
        save(root / std::format("{}-control.bin", label), observed.raw);
    }
    V value(V::Object{{"public_factory_requests", json::number(factories)},
                      {"control_bindings", json::number(observed.bindings)},
                      {"indirect_method_calls", json::number(observed.indirects)},
                      {"wait_method_calls", json::number(observed.waits)},
                      {"actual_SDK_status", json::number(observed.status)},
                      {"actual_error_present", V(observed.error)},
                      {"retained_references", V(observed.retained)},
                      {"raw_control_copied_after_original_wait", V(observed.copied)},
                      {"raw_control_bytes", json::number(uint64_t(observed.copied ? 64 : 0))},
                      {"indirect_buffer_pointer", json::number(observed.buffer)},
                      {"indirect_offset", json::number(observed.offset)},
                      {"threads",
                       V(V::Array{json::number(uint64_t(observed.threads.width)),
                                  json::number(uint64_t(observed.threads.height)),
                                  json::number(uint64_t(observed.threads.depth))})},
                      {"invalid_mapping", V(observed.invalid)},
                      {"physical_submissions_independently_verified", V(false)}});
    document(root / std::format("{}-sdk.json", label), value);
    return value;
}
/** @brief 保存未被新API发布的全部证书哨兵与原错误字串。
 * @param root 新目录。 @param label 文件前缀。 @param result 原Result。 @param certificate 调用后公开证书。
 * @param supplied 此次是否真的向API传入证书指针。
 */
void fault_result(const fs::path& root, std::string_view label, const Result<gpu::MetalVector>& result,
                  const gpu::MetalRmsCertificate& certificate, bool supplied) {
    document(root / std::format("{}-certificate.json", label), certificate_document(certificate));
    document(root / std::format("{}-error.json", label),
             V(V::Object{{"returned_success", V(bool(result))},
                         {"certificate_argument_supplied", V(supplied)},
                         {"original_error", V(result ? std::string{} : std::string(result.error().message))},
                         {"error_code", json::number(result ? uint64_t(0) : uint64_t(result.error().code))}}));
}
/** @brief 完整成功路径采集及旧数学对照，GPU输出在返回前释放。
 * @param device 原executor。 @param input 原常驻输入。 @param c 原夹具。 @param root 新目录。
 * @param label 文件前缀。 @param certified 是否调用新API。 @param reference 完整warm/CPU对照。
 * @return 拥有型完整主机输出。
 */
std::vector<float>
successful(gpu::MetalMatvec& device, const gpu::MetalVector& input, const Case& c, const fs::path& root,
           std::string_view label, bool certified, std::span<const float> reference) {
    Observation observed;
    auto certificate = sentinel();
    gpu::MetalRmsDiagnostics diagnostic;
    Result<gpu::MetalVector> result;
    uint64_t factories = 0;
    {
        sdk::CommandRequests calls;
        Window window(observed);
        result = certified
                     ? device.rms_norm_certified(input, nullptr, {c.epsilon, tensor::RmsMath::f64_sum}, &certificate)
                     : device.rms_norm(input, nullptr, {c.epsilon, tensor::RmsMath::f64_sum}, &diagnostic);
        factories = calls.count();
    }
    if (!result) {
        fault_sdk(root, label, observed, factories);
        fault_result(root, label, result, certificate, certified);
        // 意外API失败先保留原错误；不能以缺失成功观测覆盖SDK根错。
        take(std::move(result));
    }
    if (certified) {
        save_observation(root, label, observed, factories, false, result ? &certificate : nullptr);
        check(certificate.accepted && certificate.floor_sum == (fault_elements << 48) &&
                  certificate.base_exponent == -48 && certificate.lower_mean_bits == 0x3f800000 &&
                  certificate.upper_mean_bits == 0x3f800000,
              "Fault fixture must exercise accepted certificate, not unproved fallback");
        document(root / std::format("{}-certificate.json", label), certificate_document(certificate));
    } else {
        fault_sdk(root, label, observed, factories);
        check(!observed.invalid && factories == 1 && observed.waits == 1 && observed.status == 4 && !observed.error &&
                  observed.retained && observed.bindings == 0 && observed.indirects == 0 && !observed.copied,
              "Old f64 RMS success has one real completed wait and no certified control");
        save(root / std::format("{}-old-diagnostic.bin", label), std::as_bytes(std::span(&diagnostic, 1)));
    }
    auto output = take(std::move(result));
    auto values = take(device.download(output));
    save(root / std::format("{}-output.f32", label), std::as_bytes(std::span(values)));
    exact(values, reference);
    return values;
}
/** @brief 首/尾真实heap nil，释放同一heap后在同序号恢复完整输出。
 * @param source 原已满SDK heap。 @param library 冻结库。 @param root 新目录。
 * @param c 原夹具。 @param reference 完整CPU/旧warm对照。 @return 实际合同记录。
 */
V heap_cases(sdk::Source& source, const fs::path& library, const fs::path& root, const Case& c,
             std::span<const float> reference) {
    cli_output::reserve_directory(root);
    auto device = take(gpu::MetalMatvec::create(library, budget, 0));
    auto input = take(device.upload_vector(c.input));
    const auto base = device.resident_bytes();
    successful(device, input, c, root, "warm", true, reference);
    uint64_t allocations = 0;
    {
        sdk::HeapFailure observe(source, std::numeric_limits<uint64_t>::max());
        successful(device, input, c, root, "allocation-count", true, reference);
        const auto report = observe.report();
        document(root / "allocation-count.json", report);
        allocations = report.at("calls").u64();
        check(!report.at("actual_heap_call").boolean(), "Allocation count must only forward original SDK requests");
    }
    check(allocations == 4 && !device.failed() && device.resident_bytes() == base,
          "Observed four post-warm allocations: control64/status4/diagnostic24/output260");
    const auto heap_pointer = reinterpret_cast<uintptr_t>(source.heap());
    V::Array rejected, recovered;
    for (uint64_t ordinal : {uint64_t(1), allocations}) {
        Observation observed;
        auto certificate = sentinel();
        Result<gpu::MetalVector> result;
        V report;
        uint64_t factories = 0;
        {
            sdk::CommandRequests calls;
            Window window(observed);
            sdk::HeapFailure fault(source, ordinal);
            result = device.rms_norm_certified(input, nullptr, {c.epsilon, tensor::RmsMath::f64_sum}, &certificate);
            factories = calls.count();
            report = fault.report();
        }
        const auto label = std::format("rejected-{}", ordinal);
        document(root / (label + "-heap.json"), report);
        const auto observed_sdk = fault_sdk(root, label, observed, factories);
        fault_result(root, label, result, certificate, true);
        check(!result && result.error().code == ErrorCode::resource_limit &&
                  result.error().message == "Metal shared buffer allocation" && !device.failed() &&
                  device.resident_bytes() == base && same(certificate, sentinel()) && factories == 0 &&
                  observed.waits == 0 && observed.bindings == 0 && observed.indirects == 0 && !observed.copied &&
                  !observed.invalid,
              "Real pre-command heap nil rolls back every charge and leaves certificate/context unchanged");
        check(report.at("actual_heap_call").boolean() && report.at("SDK_returned_nil").boolean() &&
                  !report.at("options_mismatch").boolean() && report.at("calls").u64() == ordinal &&
                  report.at("requested_bytes").u64() == (ordinal == 1 ? 64 : 260) &&
                  report.at("heap_bytes").u64() == fault_heap_bytes &&
                  report.at("heap_used_bytes").u64() == fault_heap_bytes,
              "Actual full1MiB heap returned nil at the exact requested first/last allocation");
        rejected.emplace_back(V::Object{{"ordinal", json::number(ordinal)},
                                        {"heap", report},
                                        {"SDK", observed_sdk},
                                        {"original_error", V(std::string(result.error().message))},
                                        {"certificate_sentinel_preserved", V(true)}});
    }
    const auto release = source.release_heap_fill();
    document(root / "same-heap-release.json", release);
    for (uint64_t ordinal : {uint64_t(1), allocations}) {
        V report;
        const auto label = std::format("recovered-{}", ordinal);
        {
            sdk::HeapFailure route(source, ordinal);
            successful(device, input, c, root, label, true, reference);
            report = route.report();
        }
        document(root / (label + "-heap.json"), report);
        check(
            reinterpret_cast<uintptr_t>(source.heap()) == heap_pointer && report.at("actual_heap_call").boolean() &&
                !report.at("SDK_returned_nil").boolean() && !report.at("options_mismatch").boolean() &&
                report.at("calls").u64() == ordinal &&
                report.at("requested_bytes").u64() == (ordinal == 1 ? 64 : 260) && !device.failed() &&
                device.resident_bytes() == base && source.heap()->usedSize() == 0,
            "Same original heap and same ordinal now actually succeed, release all resources and match warm full bits");
        exact(take(device.download(input)), c.input);
        recovered.emplace_back(V::Object{{"ordinal", json::number(ordinal)},
                                         {"heap", report},
                                         {"output_file", V(label + "-output.f32")},
                                         {"same_heap_pointer", json::number(uint64_t(heap_pointer))},
                                         {"full_output_matches_warm", V(true)},
                                         {"resident_after_release", json::number(device.resident_bytes())}});
    }
    return V(V::Object{{"observed_allocation_count", json::number(allocations)},
                       {"heap_bytes", json::number(fault_heap_bytes)},
                       {"source_expected_allocation_bytes",
                        V(V::Array{json::number(uint64_t(64)),
                                   json::number(uint64_t(4)),
                                   json::number(uint64_t(24)),
                                   json::number(uint64_t(260))})},
                       {"rejected", V(std::move(rejected))},
                       {"same_heap_release", release},
                       {"recovered", V(std::move(recovered))}});
}
/** @brief 真实SharedEvent超时原错误、未发布证书及新executor完整恢复。
 * @param source SDK有界事件来源。 @param library 冻结库。 @param root 新目录。 @param c 原夹具。
 * @param certified 新或旧RMS路径。 @param reference 完整warm/CPU对照。 @return 真实终态及恢复范围。
 */
V driver_case(sdk::Source& source, const fs::path& library, const fs::path& root, const Case& c, bool certified,
              std::span<const float> reference) {
    cli_output::reserve_directory(root);
    auto device = take(gpu::MetalMatvec::create(library, budget, 0));
    auto input = take(device.upload_vector(c.input));
    const auto base = device.resident_bytes();
    const auto warm = successful(device, input, c, root, "warm", certified, reference);
    check(device.resident_bytes() == base && !device.failed(), "Warm output released before timeout");
    Observation observed;
    auto certificate = sentinel();
    gpu::MetalRmsDiagnostics diagnostic{1, 2, 3, 4, 0x123456789abcdef0};
    const auto original_diagnostic = diagnostic;
    Result<gpu::MetalVector> result;
    V driver;
    uint64_t factories = 0;
    {
        sdk::CommandRequests calls;
        Window window(observed);
        sdk::DriverTimeout fault(source);
        result = certified
                     ? device.rms_norm_certified(input, nullptr, {c.epsilon, tensor::RmsMath::f64_sum}, &certificate)
                     : device.rms_norm(input, nullptr, {c.epsilon, tensor::RmsMath::f64_sum}, &diagnostic);
        factories = calls.count();
        fault.finish();
        driver = fault.report();
    }
    document(root / "actual-fault.json", driver);
    const auto actual_sdk = fault_sdk(root, "failed", observed, factories);
    fault_result(root, "failed", result, certificate, certified);
    save(root / "unpublished-old-diagnostic.bin", std::as_bytes(std::span(&diagnostic, 1)));
    check(!result && result.error().code == ErrorCode::io && device.failed() && device.resident_bytes() == base &&
              same(certificate, sentinel()) && std::memcmp(&diagnostic, &original_diagnostic, sizeof(diagnostic)) == 0,
          "Actual SDK failure isolates, refunds all outputs/scratch and does not publish certificate/diagnostics");
    check(driver.at("wait_encoded").boolean() && !driver.at("host_fallback_released").boolean() &&
              driver.at("host_release_bound_seconds").u64() == 15 && driver.at("status").u64() == 5 &&
              driver.at("domain").string() == "MTLCommandBufferErrorDomain" && driver.at("code").u64() == 2,
          "Real driver timeout domain/code2, never host-release completion as a substitute");
    check(!observed.invalid && factories == 1 && observed.waits == 1 && observed.status == 5 && observed.error &&
              observed.retained && !observed.copied && observed.bindings == uint64_t(certified) &&
              observed.indirects == uint64_t(certified),
          "Original wait5 observed; no CPU snapshot of unknown control");
    const std::string original_error = result.error().message;
    check(original_error.starts_with(rms_timeout_prefix), "Exact original Metal RMS command domain/code2 prefix");
    Observation blocked;
    uint64_t blocked_factories = 0;
    V::Array rejected_apis;
    {
        sdk::CommandRequests calls;
        Window window(blocked);
        auto retry = device.rms_norm_certified(input, nullptr, {c.epsilon, tensor::RmsMath::f64_sum}, &certificate);
        check(!retry && retry.error().code == ErrorCode::invalid_argument && calls.count() == 0 &&
                  same(certificate, sentinel()),
              "Old failed executor rejects reuse and preserves certificate sentinel");
        rejected_apis.emplace_back(V::Object{{"API", V(std::string("rms_norm_certified"))},
                                             {"error_code", json::number(uint64_t(retry.error().code))},
                                             {"original_error", V(std::string(retry.error().message))},
                                             {"observed_factory_requests_so_far", json::number(calls.count())}});
        auto old_retry = device.rms_norm(input, nullptr, {c.epsilon, tensor::RmsMath::f64_sum}, &diagnostic);
        check(!old_retry && old_retry.error().code == ErrorCode::invalid_argument && calls.count() == 0 &&
                  same(certificate, sentinel()) &&
                  std::memcmp(&diagnostic, &original_diagnostic, sizeof(diagnostic)) == 0,
              "Same failed executor also rejects old RMS without commands or diagnostic/certificate publication");
        rejected_apis.emplace_back(V::Object{{"API", V(std::string("rms_norm"))},
                                             {"error_code", json::number(uint64_t(old_retry.error().code))},
                                             {"original_error", V(std::string(old_retry.error().message))},
                                             {"observed_factory_requests_so_far", json::number(calls.count())}});
        blocked_factories = calls.count();
    }
    const auto rejected_sdk = fault_sdk(root, "failed-retry", blocked, blocked_factories);
    document(root / "failed-retry-certificate.json", certificate_document(certificate));
    save(root / "failed-retry-old-diagnostic.bin", std::as_bytes(std::span(&diagnostic, 1)));
    check(blocked_factories == 0 && blocked.waits == 0 && blocked.indirects == 0 && blocked.bindings == 0 &&
              !blocked.copied && !blocked.invalid && result.error().message == original_error,
          "Failed executor zero new command and original Result error retained");
    auto fresh = take(gpu::MetalMatvec::create(library, budget, 0));
    auto fresh_input = take(fresh.upload_vector(c.input));
    const auto fresh_base = fresh.resident_bytes();
    successful(fresh, fresh_input, c, root, "fresh", certified, warm);
    exact(take(fresh.download(fresh_input)), c.input);
    check(!fresh.failed() && fresh.resident_bytes() == fresh_base && fresh_base == base && device.failed() &&
              device.resident_bytes() == base && result.error().message == original_error,
          "Fresh component recovers full output; original failed executor stays isolated");
    V record(V::Object{{"certified", V(certified)},
                       {"driver", driver},
                       {"SDK", actual_sdk},
                       {"failed_retry_SDK", rejected_sdk},
                       {"failed_retry_APIs", V(std::move(rejected_apis))},
                       {"both_old_and_certified_retries_verified", V(true)},
                       {"failed_retry_certificate_sentinel_preserved", V(true)},
                       {"failed_retry_old_diagnostic_sentinel_preserved", V(true)},
                       {"original_error", V(original_error)},
                       {"certificate_argument_supplied", V(certified)},
                       {"certificate_sentinel_preserved", V(true)},
                       {"old_diagnostic_argument_supplied", V(!certified)},
                       {"SDK_failure_control_copied", V(false)},
                       {"recovery_kind", V(std::string("component-executor-rebuild"))},
                       {"public_session_reset_verified", V(false)},
                       {"old_executor_remains_failed", V(true)},
                       {"fresh_output_full_bit_equal_to_warm", V(true)},
                       {"warm_output_file", V(std::string("warm-output.f32"))},
                       {"fresh_output_file", V(std::string("fresh-output.f32"))},
                       {"resident_before", json::number(base)},
                       {"fresh_resident_after_output_release", json::number(fresh.resident_bytes())}});
    document(root / "component-rebuild.json", record);
    return record;
}
} // namespace

/** @brief 独立SDK故障采集器。 @param argc 参数数。 @param argv LIB NEWDIR或--cpu-self-test。
 * @return 所有真实SDK合同通过0；CPU自检不创建设备。
 */
int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--cpu-self-test") {
            cpu_self_test();
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--help") {
            std::println(
                "LIB NEWDIR; --cpu-self-test (CPU only). Real heap nil and <=15s driver timeout, no model/timing.");
            return 0;
        }
        require(argc == 3, ErrorCode::invalid_argument, "Expected LIB NEWDIR");
        const auto library = fs::canonical(argv[1]);
        require(
            library == fs::path(KS_EXPECTED_LIBRARY), ErrorCode::invalid_argument, "Use imported frozen library");
        const fs::path root = argv[2];
        cli_output::reserve_directory(root);
        test::gpu_runtime_identity(KS_EXPECTED_LLVM_ROOT);
        auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        require(bool(pool), ErrorCode::resource_limit, "RMS faults autorelease pool");
        sdk::Source source;
        Methods methods;
        const auto c = fault_fixture();
        save_inputs(root, c);
        const auto cpu = take(cpu::rms_norm(c.input, {}, c.epsilon, c.gain, cpu::RmsReduction::f64_sum));
        save(root / "cpu-output.f32", std::as_bytes(std::span(cpu)));
        auto old = take(gpu::MetalMatvec::create(library, budget, 0));
        auto input = take(old.upload_vector(c.input));
        const auto warm = successful(old, input, c, root, "old-warm", false, cpu);
        const auto heaps = heap_cases(source, library, root / "heap", c, warm);
        const auto old_driver = driver_case(source, library, root / "driver-old", c, false, warm);
        const auto certified_driver = driver_case(source, library, root / "driver-certified", c, true, warm);
        V manifest(V::Object{{"schema", V(std::string("rms-certified-faults-v1"))},
                             {"status", V(std::string("complete_sdk_fault_scope"))},
                             {"library", V(library.string())},
                             {"library_sha256_at_configure", V(std::string(KS_EXPECTED_LIBRARY_SHA))},
                             {"elements", json::number(fault_elements)},
                             {"gain", V(std::string("none"))},
                             {"heaps", heaps},
                             {"old_driver", old_driver},
                             {"certified_driver", certified_driver},
                             {"fresh_executor_full_output_verified", V(true)},
                             {"public_session_reset_verified", V(false)},
                             {"physical_submissions_independently_verified", V(false)},
                             {"model_executed", V(false)},
                             {"performance_acceptance", V(false)}});
        cli_output::publish_manifest(root, json::dump(manifest) + "\n");
        std::println(
            "PASS certified RMS actual SDK heap1/4 and driver5/code2; same-heap and component fresh full-bit recovery");
        return 0;
    }
    catch (const std::exception& error) {
        std::println(stderr, "Certified RMS faults: {}", error.what());
        return 1;
    }
}
