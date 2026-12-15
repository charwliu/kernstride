/** @file
 * @brief 通用工作区池的真实SDK容量、精确长度、活跃所有权及预算边界组件。
 * @details 仅导入固定W2归档；无模型、无Muse/Session、无heap/driver注入或性能结论。
 */
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstdint>
#include <optional>
#include <print>
#include <span>
#include <string>
#include <vector>
#include "kernstride/metal_matvec.hpp"
#include "generation_output.hpp"
#include KS_FROZEN_RUNTIME_HEADER
#include KS_FROZEN_METHOD_HEADER

namespace {
using namespace engine;
using V = json::Value;                                ///< 拥有型原始记录。
namespace fs = std::filesystem;                       ///< 父串行调度的全新捕获根。
namespace sdk = test::sdk_fault;                      ///< 只借用公开方法的RAII安装器，不创建故障来源。
constexpr uint64_t cache_bytes = uint64_t{8} << 20;   ///< 空闲池共同预扣额度。
constexpr uint64_t budget_bytes = uint64_t{32} << 20; ///< 避免字节/对象上限被活跃预算遮蔽。
constexpr uint64_t slots = 512;                       ///< 独立检验的实际对象上限。
static_assert(sizeof(float) == 4 && std::endian::native == std::endian::little);
std::atomic<IMP> original_buffer{};  ///< 原SDK实现，只原样转发。
std::atomic<IMP> original_command{}; ///< 原SDK命令工厂，只观察不提交。

/** @brief 原请求参数及真实SDK返回的完整有界副本，不retain资源。 */
struct Allocation {
    uint64_t receiver = 0;       ///< 原device地址。
    uint64_t bytes = 0;          ///< 原长度参数。
    uint64_t options = 0;        ///< 原选项参数。
    uint64_t returned = 0;       ///< 原+1对象返回地址，所有权原样交回调用者。
    uint64_t returned_bytes = 0; ///< 真实SDK length，nil时0。
    uint64_t storage = 0;        ///< 真实SDK storageMode，nil时0。
    uint64_t hazards = 0;        ///< 真实SDK hazardTrackingMode，nil时0。
    bool completed = false;      ///< 原调用正常返回；异常不伪称nil。
};

/** @brief 单次同步API窗口，溢出即失败，不截断为成功。 */
struct Trace {
    std::array<Allocation, 1024> allocations{}; ///< 覆盖513个同时活跃请求。
    uint64_t calls = 0;                         ///< 当前线程全部观察到的原公开分配请求。
    uint64_t commands = 0;                      ///< 当前线程原commandBuffer请求。
    bool overflow = false;                      ///< 记录容量超限。
};
thread_local Trace* active = nullptr; ///< 仅当前测试线程的同步窗口。

/** @brief 原参数/原返回/+1所有权透传，不伪造SDK结果。
 * @param object 原device。 @param selector 原方法。 @param bytes 原长度。 @param options 原选项。
 * @return 原SDK返回对象。
 */
MTL::Buffer* observe_buffer(id object, SEL selector, NS::UInteger bytes, MTL::ResourceOptions options) {
    auto* trace = active;
    Allocation* row = nullptr;
    if (trace) {
        const auto index = trace->calls++;
        if (index < trace->allocations.size()) {
            row = &trace->allocations[index];
            row->receiver = reinterpret_cast<uintptr_t>(object);
            row->bytes = bytes;
            row->options = options;
        } else {
            trace->overflow = true;
        }
    }
    using Call = MTL::Buffer* (*)(id, SEL, NS::UInteger, MTL::ResourceOptions);
    auto* result =
        reinterpret_cast<Call>(original_buffer.load(std::memory_order_acquire))(object, selector, bytes, options);
    if (row) {
        row->returned = reinterpret_cast<uintptr_t>(result);
        row->returned_bytes = result ? result->length() : 0;
        row->storage = result ? uint64_t(result->storageMode()) : 0;
        row->hazards = result ? uint64_t(result->hazardTrackingMode()) : 0;
        row->completed = true;
    }
    return result;
}

/** @brief 观察原commandBuffer工厂；本组件上传/下载不应请求命令。
 * @param object 原队列。 @param selector 原方法。 @return 原SDK结果。
 */
MTL::CommandBuffer* observe_command(id object, SEL selector) {
    if (active) {
        ++active->commands;
    }
    using Call = MTL::CommandBuffer* (*)(id, SEL);
    return reinterpret_cast<Call>(original_command.load(std::memory_order_acquire))(object, selector);
}

/** @brief 异常退出仍解除TLS借用，不改变原错误。 */
struct Window {
    /** @brief 开始独占窗口。 @param trace 活到窗口结束的原件。 */
    explicit Window(Trace& trace) {
        require(!active, ErrorCode::invalid_argument, "Nested pool observation");
        active = &trace;
    }
    /** @brief 解除借用，不抛异常。 */
    ~Window() noexcept {
        active = nullptr;
    }
    /** @brief 禁止复制。 @param other 原窗口。 */
    Window(const Window& other) = delete;
    /** @brief 禁止赋值。 @param other 原窗口。 @return 不可用。 */
    Window& operator=(const Window& other) = delete;
};

/** @brief 保留原类别及消息。 @tparam T 成功类型。 @param result 原Result。 @return 成功值。 */
template <class T>
T take(Result<T> result) {
    if (!result) {
        fail_owned(std::move(result).error());
    }
    return std::move(*result);
}

/** @brief 精确整数JSON。 @param value 原整数。 @return 整数值。 */
V number(uint64_t value) {
    return json::number(value);
}

/** @brief 捕获原窗口和完整数组，不修改或覆盖已有原件。 */
struct Capture {
    fs::path root;   ///< 新独占目录。
    V::Array rows;   ///< 有序SDK和逻辑账本记录。
    V::Array arrays; ///< 所有完整raw文件的形状及期望位。

    /** @brief 先保存完整原SDK记录，再核验计数和原参数。
     * @param name 阶段。 @param trace 原始窗口。 @param count 所需分配数，null表示仅记录构造期。
     * @param bytes 已知分配长度，0表示不限制。 */
    void requests(std::string_view name, const Trace& trace, std::optional<uint64_t> count, uint64_t bytes = 0) {
        V::Array raw;
        for (size_t i = 0; i < std::min<uint64_t>(trace.calls, trace.allocations.size()); ++i) {
            const auto& a = trace.allocations[i];
            raw.emplace_back(V::Object{{"ordinal", number(i + 1)},
                                       {"device_address", number(a.receiver)},
                                       {"requested_bytes", number(a.bytes)},
                                       {"resource_options", number(a.options)},
                                       {"SDK_call_returned", V(a.completed)},
                                       {"SDK_returned_address", number(a.returned)},
                                       {"SDK_returned_nil", V(a.completed && !a.returned)},
                                       {"SDK_returned_length", number(a.returned_bytes)},
                                       {"SDK_storage_mode", number(a.storage)},
                                       {"SDK_hazard_tracking_mode", number(a.hazards)}});
        }
        rows.emplace_back(V::Object{{"stage", V(std::string(name))},
                                    {"allocation_requests", number(trace.calls)},
                                    {"command_requests", number(trace.commands)},
                                    {"overflow", V(trace.overflow)},
                                    {"expected_allocation_requests", count ? number(*count) : V()},
                                    {"requests", V(std::move(raw))}});
        require(!trace.overflow && (!count || trace.calls == *count) && trace.commands == 0,
                ErrorCode::numerical,
                "Pool original SDK request count");
        // 构造期SDK内部请求只保留原参数和返回，不套上传缓冲的选项/长度合同。
        if (!count) {
            return;
        }
        for (size_t i = 0; i < trace.calls; ++i) {
            const auto& a = trace.allocations[i];
            require(a.completed && a.receiver && a.returned && a.returned_bytes == a.bytes &&
                        (!bytes || a.bytes == bytes) && a.options == uint64_t(sdk::options) &&
                        a.storage == uint64_t(MTL::StorageModeShared) &&
                        a.hazards == uint64_t(MTL::HazardTrackingModeTracked),
                    ErrorCode::numerical,
                    "Original SDK pool allocation parameters/return");
        }
    }

    /** @brief 记录完整公开账本和模式；不用池额度冒充物理占用。
     * @param name 阶段。 @param gpu 原执行器。 @param expected 独立推导的逻辑费用。 */
    void ledger(std::string_view name, const gpu::MetalMatvec& gpu, uint64_t expected) {
        rows.emplace_back(V::Object{{"stage", V(std::string(name))},
                                    {"resident_bytes", number(gpu.resident_bytes())},
                                    {"expected_resident_bytes", number(expected)},
                                    {"failed", V(gpu.failed())},
                                    {"activation_simd", V(gpu.activation_simd_enabled())},
                                    {"fused_guards", V(gpu.qwen_fused_graph_guards_enabled())}});
        require(!gpu.failed() && !gpu.activation_simd_enabled() && !gpu.qwen_fused_graph_guards_enabled() &&
                    gpu.resident_bytes() == expected,
                ErrorCode::numerical,
                "Pool logical ledger/health/flags");
    }

    /** @brief 保存所有原字节；小向量、大8MiB向量均完整落盘。
     * @param name 文件stem。 @param data 实际完整回读。 @param expected 完整期望向量。 */
    void values(std::string_view name, std::span<const float> data, std::span<const float> expected) {
        require(data.size() == expected.size(), ErrorCode::numerical, "Full pool array shape");
        const auto file = std::string(name) + ".f32";
        auto out = cli_output::new_file(root / file);
        out.write(reinterpret_cast<const char*>(data.data()), std::streamsize(data.size_bytes()));
        out.close();
        arrays.emplace_back(V::Object{{"file", V(file)},
                                      {"elements", number(data.size())},
                                      {"raw_bytes", number(data.size_bytes())},
                                      {"raw_saved", V(true)}});
        for (size_t i = 0; i < data.size(); ++i) {
            require(std::bit_cast<uint32_t>(data[i]) == std::bit_cast<uint32_t>(expected[i]),
                    ErrorCode::numerical,
                    "Full pool array bits changed");
        }
    }

    /** @brief 完整下载并保存；观察下载也不请求SDK分配/命令。
     * @param gpu 原执行器。 @param value 活跃原向量。 @param expected 全期望。 @param name 阶段及文件stem。 */
    void snapshot(gpu::MetalMatvec& gpu, const gpu::MetalVector& value, std::span<const float> expected,
                  std::string_view name) {
        Trace trace;
        std::vector<float> raw;
        {
            Window window(trace);
            raw = take(gpu.download(value));
        }
        requests(std::string(name) + "-download", trace, 0);
        values(name, raw, expected);
    }
};

/** @brief 记录构造期原SDK，创建共同预算执行器。
 * @param library 固定库。 @param capture 原件。 @param name 名称。 @param budget 总预算。 @param cache 预扣额度。
 * @return 已验证执行器。 */
gpu::MetalMatvec
create(const fs::path& library, Capture& capture, std::string_view name, uint64_t budget, uint64_t cache) {
    Trace trace;
    auto result = [&] {
        Window window(trace);
        return gpu::MetalMatvec::create(library, budget, cache);
    }();
    capture.rows.emplace_back(V::Object{{"stage", V(std::string(name) + "-configuration")},
                                        {"budget_bytes", number(budget)},
                                        {"cache_bytes", number(cache)},
                                        {"success", V(bool(result))}});
    capture.requests(std::string(name) + "-create", trace, std::nullopt);
    auto gpu = take(std::move(result));
    capture.ledger(std::string(name) + "-initial", gpu, cache);
    return gpu;
}

/** @brief 一次真实上传及精确分配窗口，不隐藏失败。
 * @param gpu 原上下文。 @param capture 原件。 @param name 阶段。 @param data 完整输入。 @param calls 预期SDK分配数。
 * @return 独占活跃向量。 */
gpu::MetalVector
upload(gpu::MetalMatvec& gpu, Capture& capture, std::string_view name, std::span<const float> data, uint64_t calls) {
    Trace trace;
    Result<gpu::MetalVector> result;
    {
        Window window(trace);
        result = gpu.upload_vector(data);
    }
    capture.requests(name, trace, calls, data.size_bytes());
    return take(std::move(result));
}

/** @brief 513个同时持有对象释放后，前512命中而第513必须重新分配。
 * @param library 固定库。 @param capture 全原件。 */
void object_limit(const fs::path& library, Capture& capture) {
    auto gpu = create(library, capture, "slots", budget_bytes, cache_bytes);
    std::vector<gpu::MetalVector> held;
    std::vector<float> cold, warm;
    held.reserve(slots + 1);
    for (uint32_t i = 0; i <= slots; ++i) {
        cold.push_back(float(i + 1) / 1024);
        warm.push_back(-float(i + 1) / 2048);
    }
    Trace cold_trace;
    {
        Window window(cold_trace);
        for (uint32_t i = 0; i <= slots; ++i) {
            held.push_back(take(gpu.upload_vector(std::span(&cold[i], 1))));
        }
    }
    capture.requests("slots-cold-513-held", cold_trace, slots + 1, 4);
    capture.ledger("slots-cold-active", gpu, cache_bytes + 4 * (slots + 1));
    std::vector<float> values;
    for (const auto& value : held) {
        values.push_back(take(gpu.download(value))[0]);
    }
    capture.values("slots-cold-all", values, cold);
    for (auto& value : held) {
        value = {};
    }
    held.clear();
    capture.ledger("slots-released", gpu, cache_bytes);
    Trace prefix;
    {
        Window window(prefix);
        for (uint32_t i = 0; i < slots; ++i) {
            held.push_back(take(gpu.upload_vector(std::span(&warm[i], 1))));
        }
    }
    capture.requests("slots-first-512-reborrow", prefix, 0);
    capture.ledger("slots-first-512-active", gpu, cache_bytes + 4 * slots);
    held.push_back(upload(gpu, capture, "slots-513th-reborrow", std::span(&warm[slots], 1), 1));
    values.clear();
    for (const auto& value : held) {
        values.push_back(take(gpu.download(value))[0]);
    }
    capture.values("slots-warm-all", values, warm);
    capture.ledger("slots-513-warm-active", gpu, cache_bytes + 4 * (slots + 1));
    for (auto& value : held) {
        value = {};
    }
    capture.ledger("slots-final", gpu, cache_bytes);
}

/** @brief 两个同时持有8MiB对象，释放后只能保留一个；所有大数组完整保存。
 * @param library 固定库。 @param capture 全原件。 */
void byte_limit(const fs::path& library, Capture& capture) {
    auto gpu = create(library, capture, "bytes", budget_bytes, cache_bytes);
    const std::vector<float> one(cache_bytes / 4, 1), two(cache_bytes / 4, -2), three(cache_bytes / 4, 3),
        four(cache_bytes / 4, -4);
    auto a = upload(gpu, capture, "bytes-cold-first", one, 1);
    auto b = upload(gpu, capture, "bytes-cold-second", two, 1);
    capture.ledger("bytes-two-cold-held", gpu, 3 * cache_bytes);
    capture.snapshot(gpu, a, one, "bytes-cold-first");
    capture.snapshot(gpu, b, two, "bytes-cold-second");
    a = {};
    b = {};
    capture.ledger("bytes-released", gpu, cache_bytes);
    auto c = upload(gpu, capture, "bytes-first-reborrow", three, 0);
    auto d = upload(gpu, capture, "bytes-second-reborrow", four, 1);
    capture.ledger("bytes-two-warm-held", gpu, 3 * cache_bytes);
    capture.snapshot(gpu, c, three, "bytes-warm-first-after-second");
    capture.snapshot(gpu, d, four, "bytes-warm-second");
    c = {};
    d = {};
    capture.ledger("bytes-final", gpu, cache_bytes);
}

/** @brief move后的活跃所有权、等长命中、异长失配及旧/新完整位。
 * @param library 固定库。 @param capture 全原件。 */
void ownership(const fs::path& library, Capture& capture) {
    auto gpu = create(library, capture, "owners", budget_bytes, cache_bytes);
    const std::array old{1.f, -0.f, 2.f, -3.f}, peer{4.f, 0.f, -5.f, 6.f}, next{7.f, -8.f, -0.f, 9.f};
    const std::array short_input{10.f, -0.f, -11.f};
    auto original = upload(gpu, capture, "owners-initial", old, 1);
    auto moved = std::move(original);
    require(!original.valid() && moved.valid(), ErrorCode::numerical, "Moved owner identity");
    auto other = upload(gpu, capture, "owners-held-owner-not-idle", peer, 1);
    capture.snapshot(gpu, moved, old, "owners-old-after-peer");
    capture.snapshot(gpu, other, peer, "owners-peer");
    capture.ledger("owners-two-held", gpu, cache_bytes + 32);
    other = {};
    auto same = upload(gpu, capture, "owners-same-length-hit", next, 0);
    capture.snapshot(gpu, same, next, "owners-hit-before-release");
    same = {};
    auto short_value = upload(gpu, capture, "owners-different-length-miss", short_input, 1);
    auto final = upload(gpu, capture, "owners-idle-exact-length-survives", peer, 0);
    capture.ledger("owners-old-short-new-held", gpu, cache_bytes + 44);
    capture.snapshot(gpu, moved, old, "owners-old-final");
    capture.snapshot(gpu, short_value, short_input, "owners-short-final");
    capture.snapshot(gpu, final, peer, "owners-new-final");
    moved = {};
    short_value = {};
    final = {};
    capture.ledger("owners-final", gpu, cache_bytes);
}

/** @brief 预算拒绝先记原错误；不得消耗SDK请求、改健康/配置或借走预扣额度。
 * @param gpu 原上下文。 @param capture 全原件。 @param name 阶段。 @param data 拒绝输入。 */
void refused(gpu::MetalMatvec& gpu, Capture& capture, std::string_view name, std::span<const float> data) {
    const auto resident = gpu.resident_bytes();
    Trace trace;
    Result<gpu::MetalVector> result;
    {
        Window window(trace);
        result = gpu.upload_vector(data);
    }
    capture.requests(name, trace, 0);
    capture.rows.emplace_back(V::Object{{"stage", V(std::string(name) + "-Result")},
                                        {"success", V(bool(result))},
                                        {"error_code", result ? V() : number(uint64_t(result.error().code))},
                                        {"error_message", V(result ? std::string{} : result.error().message)}});
    require(!result && result.error().code == ErrorCode::resource_limit &&
                result.error().message == "Metal resident vector budget",
            ErrorCode::numerical,
            "Original precharged active budget refusal");
    capture.ledger(std::string(name) + "-unchanged", gpu, resident);
}

/** @brief 预扣额度、活跃精确边界和命中仍另计活跃费。
 * @param library 固定库。 @param capture 全原件。 */
void budget(const fs::path& library, Capture& capture) {
    Trace trace;
    auto rejected = [&] {
        Window window(trace);
        return gpu::MetalMatvec::create(library, cache_bytes - 1, cache_bytes);
    }();
    capture.requests("budget-cache-exceeds-total", trace, 0);
    capture.rows.emplace_back(V::Object{{"stage", V("budget-create-Result")},
                                        {"success", V(bool(rejected))},
                                        {"error_code", rejected ? V() : number(uint64_t(rejected.error().code))},
                                        {"error_message", V(rejected ? std::string{} : rejected.error().message)}});
    require(!rejected && rejected.error().code == ErrorCode::resource_limit &&
                rejected.error().message == "Metal workspace cache budget",
            ErrorCode::numerical,
            "Original cache precharge refusal");
    const std::array one{1.f}, two{2.f}, three{3.f};
    const std::array eight{4.f, 5.f};
    auto reserved = create(library, capture, "budget-reserved-only", cache_bytes, cache_bytes);
    refused(reserved, capture, "budget-no-active-room", one);
    auto gpu = create(library, capture, "budget", cache_bytes + 8, cache_bytes);
    auto a = upload(gpu, capture, "budget-first-four", one, 1);
    auto b = upload(gpu, capture, "budget-second-four", two, 1);
    capture.ledger("budget-exact-full", gpu, cache_bytes + 8);
    refused(gpu, capture, "budget-third-four-refused", three);
    capture.snapshot(gpu, a, one, "budget-first-after-refusal");
    capture.snapshot(gpu, b, two, "budget-second-after-refusal");
    a = {};
    auto c = upload(gpu, capture, "budget-hit-still-charged", three, 0);
    capture.ledger("budget-hit-full", gpu, cache_bytes + 8);
    refused(gpu, capture, "budget-eight-refused", eight);
    capture.snapshot(gpu, b, two, "budget-old-final");
    capture.snapshot(gpu, c, three, "budget-new-final");
    b = {};
    c = {};
    capture.ledger("budget-final", gpu, cache_bytes);
}

/** @brief 全新根schema；不扩展到物理内存、GPU计算或模型。
 * @param capture 原件。 @param complete 四项是否完成。 @param error 原首错。 @return 完整文档。 */
V manifest(const Capture& capture, bool complete, std::string_view error = {}) {
    return V(V::Object{
        {"schema", V("workspace-pool-bounds-v1")},
        {"complete", V(complete)},
        {"production_source", V("a6aaaf1")},
        {"production_build", V(KS_EXPECTED_ENGINE_BUILD)},
        {"library", V(KS_EXPECTED_LIBRARY)},
        {"library_sha256", V("ca50ec1a3fc2c2214a0aec72720ba2d819c743e4d4142b193be72f90c57a0bb2")},
        {"cache_bytes", number(cache_bytes)},
        {"ordinary_budget_bytes", number(budget_bytes)},
        {"object_limit", number(slots)},
        {"cases", V(V::Array{V("object-limit"), V("byte-limit"), V("ownership-exact-length"), V("precharged-budget")})},
        {"observations", V(capture.rows)},
        {"arrays", V(capture.arrays)},
        {"original_error", V(std::string(error))},
        {"observation_scope",
         V("current-thread original newBufferWithLength:options: and commandBuffer; unchanged forwarding")},
        {"all_saved_arrays_complete", V(true)},
        {"model_loaded", V(false)},
        {"GPU_compute_exercised", V(false)},
        {"physical_memory_peak_measured", V(false)},
        {"heap_driver_failure_acceptance", V(false)},
        {"Muse_or_Session_acceptance", V(false)},
        {"performance_acceptance", V(false)}});
}
} // namespace

/** @brief 父显式调度的原生SDK组件；CPU入口不创建设备。
 * @param argc 参数数。 @param argv LIB NEW_ROOT或CPU选项。 @return 完整通过为0。 */
int main(int argc, char** argv) {
    std::optional<Capture> capture;
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--help") {
            std::println(
                "LIB NEW_ROOT: generic SDK pool limits/ownership; --runtime-identity; --cpu-self-test; no model");
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--runtime-identity") {
            test::gpu_runtime_identity(KS_EXPECTED_LLVM_ROOT);
            std::println("cpu-only runtime identity; gpu_initialized=false model_opened=false");
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--cpu-self-test") {
            require(slots + 1 == 513 && 3 * cache_bytes < budget_bytes && 4 * slots < cache_bytes,
                    ErrorCode::numerical,
                    "Independent pool boundary constants");
            require(std::bit_cast<uint32_t>(-0.f) == 0x80000000u && cache_bytes + 8 > cache_bytes,
                    ErrorCode::numerical,
                    "F32 signed-zero and active budget plan");
            std::println("PASS CPU pool plans; no SDK device/GPU/model");
            return 0;
        }
        require(argc == 3, ErrorCode::invalid_argument, "Expected LIB NEW_ROOT");
        require(fs::canonical(argv[1]) == fs::path(KS_EXPECTED_LIBRARY),
                ErrorCode::invalid_argument,
                "Use fixed W2 library");
        test::gpu_runtime_identity(KS_EXPECTED_LLVM_ROOT);
        auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        require(bool(pool), ErrorCode::resource_limit, "Pool component autorelease pool");
        auto device = NS::TransferPtr(MTL::CreateSystemDefaultDevice());
        require(bool(device), ErrorCode::unsupported, "Pool component SDK device");
        auto queue = NS::TransferPtr(device->newCommandQueue());
        require(bool(queue), ErrorCode::resource_limit, "Pool component SDK queue");
        sdk::Method buffers(
            device.get(), "newBufferWithLength:options:", reinterpret_cast<IMP>(observe_buffer), original_buffer);
        sdk::Method commands(queue.get(), "commandBuffer", reinterpret_cast<IMP>(observe_command), original_command);
        const fs::path root = argv[2];
        cli_output::reserve_directory(root);
        capture.emplace(Capture{root, {}, {}});
        object_limit(argv[1], *capture);
        byte_limit(argv[1], *capture);
        ownership(argv[1], *capture);
        budget(argv[1], *capture);
        cli_output::publish_manifest(root, json::dump(manifest(*capture, true)) + "\n");
        std::println(
            "PASS generic pool512/8MiB/exact-length/ownership/precharged-budget; full raw; no model/performance");
        return 0;
    }
    catch (const std::exception& error) {
        if (capture) {
            try {
                auto out = cli_output::new_file(capture->root / "failure.json");
                out << json::dump(manifest(*capture, false, error.what())) << '\n';
                out.close();
            }
            catch (const std::exception& secondary) {
                std::println(stderr, "Secondary pool evidence error: {}", secondary.what());
            }
        }
        std::println(stderr, "Workspace pool bounds: {}", error.what());
        return 1;
    }
}
