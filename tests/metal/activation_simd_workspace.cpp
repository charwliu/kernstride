/** @file
 * @brief 无模型SIMD启用回归：预扣额度、空闲复用、活跃资源拒绝及完整Q8字节。
 */
#include <array>
#include <atomic>
#include <bit>
#include <cfenv>
#include <format>
#include <print>
#include <span>
#include <vector>
#include "kernstride/activation_quant.hpp"
#include "kernstride/metal_matvec.hpp"
#include "generation_output.hpp"
#include "runtime.hpp"
#include "sdk_fault_source.hpp"

namespace {
using namespace engine;
namespace fs = std::filesystem;                       ///< 原件只写入新目录。
namespace sdk = test::sdk_fault;                      ///< 复用原SDK方法安装器，不启用故障注入。
using V = json::Value;                                ///< 拥有型JSON记录。
constexpr uint64_t cache_bytes = uint64_t{8} << 20;   ///< 候选实际预扣额度。
constexpr uint64_t budget_bytes = uint64_t{32} << 20; ///< 无模型组件共同预算。
std::atomic<IMP> original_buffer{};                   ///< 原SDK公开分配方法。
std::atomic<IMP> original_command{};                  ///< 原SDK公开命令方法。

/** @brief 一次同步API范围内的原SDK观察，不修改请求或返回值。 */
struct Observed {
    uint64_t buffers = 0;                                        ///< 实际newBufferWithLength:options:请求数。
    uint64_t commands = 0;                                       ///< 实际commandBuffer请求数，包含nil。
    bool overflow = false;                                       ///< 固定原命令记录容量超限时拒绝通过。
    std::array<NS::SharedPtr<MTL::CommandBuffer>, 4> retained{}; ///< 保留原命令直到读取真实终态。
};
thread_local Observed* active = nullptr; ///< 仅本测试线程的观察范围。

/** @brief 独占安装一次TLS观察，退出时保留实际原件。
 * @param value 调用方持有的观察结果。 */
struct Scope {
    /** @brief 进入独占观察范围。 @param value 调用方持有的实际结果。 */
    explicit Scope(Observed& value) {
        require(!active, ErrorCode::invalid_argument, "Nested workspace observation");
        active = &value;
    }
    /** @brief 异常退出也恢复TLS。 */
    ~Scope() noexcept {
        active = nullptr;
    }
    /** @brief 禁止复制，避免TLS所有权重叠。 @param other 原范围。 */
    Scope(const Scope& other) = delete;
    /** @brief 禁止赋值。 @param other 原范围。 @return 不可用。 */
    Scope& operator=(const Scope& other) = delete;
};

/** @brief 原样转发公开buffer分配，只记录请求次数。
 * @param object 原设备。 @param selector 原选择器。 @param bytes 原长度。 @param options 原选项。
 * @return 原SDK返回值。 */
MTL::Buffer* buffer(id object, SEL selector, NS::UInteger bytes, MTL::ResourceOptions options) {
    if (active) {
        ++active->buffers;
    }
    using Call = MTL::Buffer* (*)(id, SEL, NS::UInteger, MTL::ResourceOptions);
    return reinterpret_cast<Call>(original_buffer.load())(object, selector, bytes, options);
}

/** @brief 原样返回命令，仅retain原对象供同步API返回后读取status/error。
 * @param object 原队列。 @param selector 原选择器。 @return 原SDK返回值。 */
MTL::CommandBuffer* command(id object, SEL selector) {
    using Call = MTL::CommandBuffer* (*)(id, SEL);
    auto* actual = reinterpret_cast<Call>(original_command.load())(object, selector);
    if (active) {
        const auto index = active->commands++;
        if (index < active->retained.size()) {
            if (actual) {
                active->retained[index] = NS::RetainPtr(actual);
            }
        } else {
            active->overflow = true;
        }
    }
    return actual;
}

/** @brief 保留原错误并提取成功值。
 * @tparam T 返回类型。 @param result 实际API结果。 @return 拥有型成功值。 */
template <class T>
T take(Result<T> result) {
    if (!result) {
        fail_owned(std::move(result).error());
    }
    return std::move(*result);
}

/** @brief 保存完整字节且不覆盖原件。 @param path 新路径。 @param data 拥有型或稳定视图。 */
void save(const fs::path& path, std::span<const std::byte> data) {
    auto out = cli_output::new_file(path);
    out.write(reinterpret_cast<const char*>(data.data()), std::streamsize(data.size()));
    out.close();
}

/** @brief 核账本与健康，配置单独在每次启用前后比较。
 * @param gpu 同一原上下文。 @param resident 期望实际账本。 */
void ledger(const gpu::MetalMatvec& gpu, uint64_t resident) {
    require(!gpu.failed() && !gpu.qwen_fused_graph_guards_enabled() && gpu.resident_bytes() == resident,
            ErrorCode::numerical,
            "Workspace health/unfused/resident ledger");
}

/** @brief 验证实际启用结果、首个错误和零命令，不以公式代替状态观察。
 * @param gpu 原上下文。 @param label 阶段。 @param success 是否应允许。 @param rows 累积记录。 */
void enable(gpu::MetalMatvec& gpu, std::string_view label, bool success, V::Array& rows) {
    const auto resident = gpu.resident_bytes();
    const bool before = gpu.activation_simd_enabled();
    Observed observed;
    Result<void> result;
    {
        Scope scope(observed);
        result = gpu.enable_activation_simd();
    }
    ledger(gpu, resident);
    require(bool(result) == success && !observed.overflow && observed.commands == 0 && observed.buffers == 0 &&
                gpu.activation_simd_enabled() == (success || before),
            ErrorCode::numerical,
            "Enable preserves real flags/ledger and creates no SDK command or buffer");
    V error;
    if (!success) {
        require(result.error().code == ErrorCode::invalid_argument &&
                    result.error().message == "SIMD activation requires empty healthy unfused context",
                ErrorCode::numerical,
                "Active resource rejection preserves original error");
        error = V(V::Object{{"code", V("invalid_argument")}, {"message", V(std::string(result.error().message))}});
    }
    rows.emplace_back(V::Object{{"stage", V(std::string(label))},
                                {"success", V(success)},
                                {"activation_simd_before", V(before)},
                                {"activation_simd_after", V(gpu.activation_simd_enabled())},
                                {"resident_before", json::number(resident)},
                                {"resident_after", json::number(gpu.resident_bytes())},
                                {"healthy_after", V(!gpu.failed())},
                                {"SDK_command_requests", json::number(observed.commands)},
                                {"SDK_buffer_requests", json::number(observed.buffers)},
                                {"error", std::move(error)}});
}

/** @brief 上传真实活跃资源时拒绝启用，析构后恢复预扣基线。
 * @param gpu 原上下文。 @param cache 原预扣额度。 @param prefix 路径标签。 @param rows 累积记录。 */
void active_resources(gpu::MetalMatvec& gpu, uint64_t cache, std::string_view prefix, V::Array& rows) {
    std::array<float, 73> values{};
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = float(int(i % 19) - 9) / 16;
    }
    Observed vector_upload;
    {
        gpu::MetalVector vector;
        {
            Scope scope(vector_upload);
            vector = take(gpu.upload_vector(values));
        }
        ledger(gpu, cache + sizeof(values));
        require(vector_upload.commands == 0 && vector_upload.buffers == 1 && !vector_upload.overflow,
                ErrorCode::numerical,
                "First actual vector upload must observe allocation and no command");
        enable(gpu, std::format("{}-active-vector", prefix), false, rows);
    }
    ledger(gpu, cache);
    std::array<float, 64> weights{};
    for (size_t i = 0; i < weights.size(); ++i) {
        weights[i] = float(int(i % 13) - 6) / 32;
    }
    Observed weight_upload;
    {
        gpu::MetalMatrix parameters;
        {
            Scope scope(weight_upload);
            parameters = take(gpu.upload(DType::f32, std::as_bytes(std::span(weights)), 2, 32));
        }
        ledger(gpu, cache + sizeof(weights));
        require(weight_upload.commands == 0 && weight_upload.buffers == 1 && !weight_upload.overflow,
                ErrorCode::numerical,
                "Actual parameter upload must observe allocation and no command");
        enable(gpu, std::format("{}-active-parameters", prefix), false, rows);
    }
    ledger(gpu, cache);
    rows.emplace_back(V::Object{{"stage", V(std::format("{}-resources-released", prefix))},
                                {"vector_bytes", json::number(uint64_t(sizeof(values)))},
                                {"parameter_bytes", json::number(uint64_t(sizeof(weights)))},
                                {"vector_upload_SDK_commands", json::number(vector_upload.commands)},
                                {"vector_upload_SDK_buffers", json::number(vector_upload.buffers)},
                                {"parameter_upload_SDK_commands", json::number(weight_upload.commands)},
                                {"parameter_upload_SDK_buffers", json::number(weight_upload.buffers)},
                                {"actual_resident_after_release", json::number(gpu.resident_bytes())}});
}

/** @brief 在真实已释放向量的上下文中核查同长度借出是否仍调用SDK分配。
 * @param gpu 原上下文。 @param cache 预扣额度。 @return 真实观察，不冒称生产命中统计。 */
V reborrow(gpu::MetalMatvec& gpu, uint64_t cache) {
    std::array<float, 73> input{};
    Observed observed;
    {
        gpu::MetalVector vector;
        {
            Scope scope(observed);
            vector = take(gpu.upload_vector(input));
        }
        ledger(gpu, cache + sizeof(input));
    }
    ledger(gpu, cache);
    require(!observed.overflow && observed.commands == 0 && observed.buffers == (cache ? 0 : 1),
            ErrorCode::numerical,
            "Same-length reborrow must actually avoid public allocation only with enabled cache");
    return V(V::Object{{"elements", json::number(uint64_t(input.size()))},
                       {"SDK_buffer_requests", json::number(observed.buffers)},
                       {"SDK_command_requests", json::number(observed.commands)},
                       {"cached_reborrow_observed", V(cache != 0)},
                       {"resident_after_release", json::number(gpu.resident_bytes())}});
}

/** @brief 生成有效有限小夹具，包含正负零、跨lane最大值同幅异号和多轮尾块。
 * @param block 块宽。 @param blocks 块数。 @return 完整F32数组。 */
std::vector<float> fixture(size_t block, size_t blocks) {
    std::vector<float> input(block * blocks);
    for (size_t b = 0; b < blocks; ++b) {
        for (size_t i = 0; i < block; ++i) {
            input[b * block + i] = b % 3 == 1 ? std::bit_cast<float>(i % 2 ? uint32_t{0x80000000} : 0u)
                                              : float(int((i + b * 7) % 61) - 30) / 128;
        }
        if (b % 3 != 1) {
            input[b * block + 7] = b % 2 ? -2.0f : 2.0f;
            input[b * block + block - 1] = b % 2 ? 2.0f : -2.0f;
        }
    }
    return input;
}

/** @brief 独立保留全输入、生产CPU参考及两cache配置的SIMD输出和原命令终态。
 * @param gpu 已启用SIMD的原上下文。 @param cache 预扣额度。 @param root 独占输出目录。
 * @param shared 第一个cache配置的完整输出，供另一配置全字节比较。 @return 全部原件索引。 */
V quantize(gpu::MetalMatvec& gpu, uint64_t cache, const fs::path& root, std::vector<std::vector<std::byte>>& shared) {
    V::Array rows;
    size_t index = 0;
    for (bool q80 : {true, false}) {
        for (size_t blocks : {size_t{1}, size_t{3}, size_t{65}}) {
            auto input = fixture(q80 ? 32 : 256, blocks);
            std::vector<std::byte> expected;
            if (q80) {
                const auto values = take(cpu::quantize_activation_q8_0(input));
                const auto bytes = std::as_bytes(std::span(values));
                expected.assign(bytes.begin(), bytes.end());
            } else {
                const auto values = take(cpu::quantize_activation_q8_k(input));
                const auto bytes = std::as_bytes(std::span(values));
                expected.assign(bytes.begin(), bytes.end());
            }
            Observed observed;
            std::vector<std::byte> actual;
            {
                Scope scope(observed);
                const auto quantize =
                    [&]<class R, class Format>(R (gpu::MetalMatvec::*call)(std::span<const float>, Format)) {
                        return take((gpu.*call)(input, q80 ? Format::q8_0 : Format::q8_k));
                    };
                actual = quantize(&gpu::MetalMatvec::quantize_activation_gpu);
            }
            ledger(gpu, cache);
            require(actual == expected && !observed.overflow && observed.commands == 1 && observed.retained[0],
                    ErrorCode::numerical,
                    "Complete Q8 bytes and original single command");
            auto* original = observed.retained[0].get();
            const auto status = uint64_t(original->status());
            auto* error = original->error();
            require(status == 4 && !error, ErrorCode::io, "Original SDK quantization terminal");
            if (!cache) {
                shared.push_back(actual);
            } else {
                require(index < shared.size() && actual == shared[index],
                        ErrorCode::numerical,
                        "Cache zero/eight complete Q8 output equality");
            }
            const auto stem = std::format("{}-{}", q80 ? "q80" : "q8k", blocks);
            save(root / (stem + "-input.f32"), std::as_bytes(std::span(input)));
            save(root / (stem + "-CPU.bin"), expected);
            save(root / (stem + "-actual.bin"), actual);
            rows.emplace_back(V::Object{{"name", V(stem)},
                                        {"blocks", json::number(uint64_t(blocks))},
                                        {"input_elements", json::number(uint64_t(input.size()))},
                                        {"output_bytes", json::number(uint64_t(actual.size()))},
                                        {"full_CPU_bytes_equal", V(actual == expected)},
                                        {"SDK_command_requests", json::number(observed.commands)},
                                        {"original_status", json::number(status)},
                                        {"original_error", V()},
                                        {"original_command_retained", V(true)}});
            ++index;
        }
    }
    require(index == 6, ErrorCode::numerical, "Exactly six quantization cases per cache configuration");
    return V(std::move(rows));
}
} // namespace

/** @brief 无模型原生入口；帮助和运行库身份分支不创建设备。
 * @param argc 参数数。 @param argv LIB NEW_ROOT或CPU帮助选项。 @return 完整通过时0。 */
int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--help") {
            std::println("LIB NEW_ROOT: model-free SIMD cache0/8MiB regression; GPU only by explicit collector");
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--runtime-identity") {
            test::gpu_runtime_identity(KS_EXPECTED_LLVM_ROOT);
            std::println("cpu-only runtime identity; gpu_initialized=false model_opened=false");
            return 0;
        }
        require(argc == 3, ErrorCode::invalid_argument, "Expected LIB NEW_ROOT");
        require(std::fegetround() == FE_TONEAREST, ErrorCode::unsupported, "Q8 nearest-even host rounding");
        test::gpu_runtime_identity(KS_EXPECTED_LLVM_ROOT);
        const fs::path library = fs::absolute(argv[1]);
        require(fs::equivalent(library, KS_EXPECTED_LIBRARY),
                ErrorCode::invalid_argument,
                "Use the imported production metallib");
        const fs::path root = fs::absolute(argv[2]);
        cli_output::reserve_directory(root);
        auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        require(bool(pool), ErrorCode::resource_limit, "Workspace probe autorelease pool");
        auto device = NS::TransferPtr(MTL::CreateSystemDefaultDevice());
        require(bool(device), ErrorCode::unsupported, "Workspace probe Metal device");
        auto queue = NS::TransferPtr(device->newCommandQueue());
        require(bool(queue), ErrorCode::resource_limit, "Workspace probe observation queue");
        sdk::Method buffer_method(
            device.get(), "newBufferWithLength:options:", reinterpret_cast<IMP>(&buffer), original_buffer);
        sdk::Method command_method(queue.get(), "commandBuffer", reinterpret_cast<IMP>(&command), original_command);
        V::Array modes;
        std::vector<std::vector<std::byte>> shared;
        for (uint64_t cache : {uint64_t{0}, cache_bytes}) {
            const auto directory = root / (cache ? "cache8" : "cache0");
            cli_output::reserve_directory(directory);
            V::Array checks;
            {
                auto gpu = take(gpu::MetalMatvec::create(library, budget_bytes, cache));
                ledger(gpu, cache);
                require(!gpu.activation_simd_enabled(), ErrorCode::numerical, "Fresh context starts scalar");
                enable(gpu, "cold-enable", true, checks);
                active_resources(gpu, cache, "enabled", checks);
                enable(gpu, "enabled-released-idle", true, checks);
            }
            auto gpu = take(gpu::MetalMatvec::create(library, budget_bytes, cache));
            ledger(gpu, cache);
            require(!gpu.activation_simd_enabled(), ErrorCode::numerical, "Second fresh context starts scalar");
            active_resources(gpu, cache, "disabled", checks);
            enable(gpu, "disabled-released-idle", true, checks);
            auto borrowed = reborrow(gpu, cache);
            enable(gpu, "reborrow-released-idle", true, checks);
            auto outputs = quantize(gpu, cache, directory, shared);
            modes.emplace_back(V::Object{{"name", V(cache ? "cache8" : "cache0")},
                                         {"workspace_cache_budget_bytes", json::number(cache)},
                                         {"actual_initial_resident", json::number(cache)},
                                         {"checks", V(std::move(checks))},
                                         {"same_length_reborrow", std::move(borrowed)},
                                         {"quantization", std::move(outputs)},
                                         {"final_resident", json::number(gpu.resident_bytes())},
                                         {"final_healthy", V(!gpu.failed())},
                                         {"final_activation_simd", V(gpu.activation_simd_enabled())}});
        }
        auto text =
            json::dump(V(V::Object{{"schema", V("activation-simd-workspace-v1")},
                                   {"complete", V(true)},
                                   {"production_build", V(KS_EXPECTED_ENGINE_BUILD)},
                                   {"budget_bytes", json::number(budget_bytes)},
                                   {"modes", V(std::move(modes))},
                                   {"whole_model", V(false)},
                                   {"performance_acceptance", V(false)},
                                   {"CPU_reference", V("original production CPU Q8; not independent external oracle")},
                                   {"observation_scope",
                                    V("current-thread original public commandBuffer and newBufferWithLength:options:; "
                                      "forwarding unchanged")}})) +
            "\n";
        save(root / "manifest.json", std::as_bytes(std::span(text)));
        std::println("PASS cache0/8MiB, active vector/parameters, idle reuse and 12 complete Q8 outputs");
        return 0;
    }
    catch (const std::exception& error) {
        std::println(stderr, "SIMD workspace: {}", error.what());
        return 1;
    }
}
