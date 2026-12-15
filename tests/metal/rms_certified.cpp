/** @file
 * @brief 显式F64 RMS证书的组件全位采集；无模型、无性能结论。
 * @details normal对照旧诊断路径和CPU，保存原始数组与证书；真实heap/status5留待faults阶段。
 */
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <limits>
#include <print>
#include "../../src/metal/tensor_dispatch_internal.hpp"
#include "kernstride/metal_matvec.hpp"
#include "kernstride/ops.hpp"
#include "generation_output.hpp"
#include "runtime.hpp"
#include "sdk_fault_source.hpp"

namespace {
using namespace engine;
using V = json::Value;                          ///< 整数位及有限场景元数据。
namespace fs = std::filesystem;                 ///< 本次独占输出目录。
namespace sdk = test::sdk_fault;                ///< 原公开SDK方法转发，不伪造SDK返回。
constexpr uint64_t budget = uint64_t{32} << 20; ///< 小组件预算，不读取模型。
constexpr uint64_t scratch_bytes = 64 + 4 + 24; ///< 当前显式ABI的控制、状态、旧诊断费用。
static_assert(sizeof(gpu::MetalRmsDiagnostics) == 24);
static_assert(std::endian::native == std::endian::little);

/** @brief 单次公开API窗口的原SDK观测；内容只在原wait成功后读取。 */
struct Observation {
    NS::SharedPtr<MTL::Buffer> control; ///< 保持实际control到原wait快照完成。
    std::array<std::byte, 64> raw{};    ///< 原64B，不用公开证书反填。
    uint64_t bindings = 0;              ///< index5/length64的实际绑定次数。
    uint64_t indirects = 0;             ///< 实际indirect方法调用次数。
    uint64_t waits = 0;                 ///< 实际原wait调用次数。
    uint64_t status = 0;                ///< 原SDK终态枚举。
    uint64_t buffer = 0;                ///< 实际indirect buffer对象地址。
    uint64_t offset = 0;                ///< 实际间接参数偏移。
    MTL::Size threads{0, 0, 0};         ///< 原调用的线程组宽度。
    bool error = false;                 ///< 原NSError存在性。
    bool retained = false;              ///< 原命令的retainedReferences属性。
    bool copied = false;                ///< 原Completed后确实复制64B。
    bool invalid = false;               ///< 不完整映射或重复观测，禁止自签成功。
};
thread_local Observation* active = nullptr; ///< 仅当前测试线程的单次API窗口。
std::atomic<IMP> original_binding{};        ///< 实际setBuffer实现。
std::atomic<IMP> original_indirect{};       ///< 实际indirect dispatch实现。
std::atomic<IMP> original_wait{};           ///< 实际wait实现。

/** @brief 原样转发setBuffer，不在编码时读取内容。 @param object 原encoder。 @param selector 原方法。
 * @param buffer 原buffer。 @param offset 原偏移。 @param index 原绑定槽。
 */
void observe_binding(id object, SEL selector, MTL::Buffer* buffer, NS::UInteger offset, NS::UInteger index) {
    using Call = void (*)(id, SEL, MTL::Buffer*, NS::UInteger, NS::UInteger);
    reinterpret_cast<Call>(original_binding.load())(object, selector, buffer, offset, index);
    if (active && index == 5 && buffer && buffer->length() == 64) {
        ++active->bindings;
        active->invalid |= offset != 0 || active->bindings != 1;
        active->control = NS::RetainPtr(buffer);
    }
}
/** @brief 观察真实间接调用及ABI参数，不读取尚未由GPU写好的args。
 * @param object 原encoder。 @param selector 原方法。 @param buffer 原间接buffer。
 * @param offset 原间接偏移。 @param threads 原线程组宽度。
 */
void observe_indirect(id object, SEL selector, const MTL::Buffer* buffer, NS::UInteger offset, MTL::Size threads) {
    using Call = void (*)(id, SEL, const MTL::Buffer*, NS::UInteger, MTL::Size);
    reinterpret_cast<Call>(original_indirect.load())(object, selector, buffer, offset, threads);
    if (active) {
        ++active->indirects;
        active->buffer = reinterpret_cast<uintptr_t>(buffer);
        active->offset = offset;
        active->threads = threads;
        active->invalid |= active->indirects != 1 || !buffer || buffer != active->control.get();
    }
}
/** @brief 原wait恰调用一次；原Completed且命令仍retain资源时才复制完整control。
 * @param object 原command。 @param selector 原wait方法。
 */
void observe_wait(id object, SEL selector) {
    using Call = void (*)(id, SEL);
    auto* observation = active;
    auto command = NS::RetainPtr(reinterpret_cast<MTL::CommandBuffer*>(object));
    reinterpret_cast<Call>(original_wait.load())(object, selector);
    if (!observation) {
        return;
    }
    ++observation->waits;
    observation->invalid |= observation->waits != 1;
    observation->status = uint64_t(command->status());
    observation->error = command->error() != nullptr;
    observation->retained = command->retainedReferences();
    if (observation->status == uint64_t(MTL::CommandBufferStatusCompleted) && !observation->error &&
        observation->retained && observation->control) {
        auto* buffer = observation->control.get();
        if (!observation->copied && buffer->length() == 64 && buffer->storageMode() == MTL::StorageModeShared &&
            buffer->contents()) {
            std::memcpy(observation->raw.data(), buffer->contents(), observation->raw.size());
            observation->copied = true;
        } else {
            observation->invalid = true;
        }
    }
}
/** @brief 只在样本SDK实际类安装转发，样本command永不提交。 */
class Methods {
    NS::SharedPtr<MTL::Device> device_;                 ///< 实际系统设备。
    NS::SharedPtr<MTL::CommandQueue> queue_;            ///< 真实样本队列。
    NS::SharedPtr<MTL::CommandBuffer> sample_;          ///< 未提交的样本command。
    NS::SharedPtr<MTL::ComputeCommandEncoder> encoder_; ///< 样本encoder，只end一次。
    std::unique_ptr<sdk::Method> binding_;              ///< 恢复setBuffer后才释放样本。
    std::unique_ptr<sdk::Method> indirect_;             ///< 恢复indirect方法。
    std::unique_ptr<sdk::Method> wait_;                 ///< 恢复wait方法。
public:
    /** @brief 获取真实类并安装三项转发；nil直接拒绝，不伪造对象。 */
    Methods() {
        device_ = NS::TransferPtr(MTL::CreateSystemDefaultDevice());
        require(bool(device_), ErrorCode::unsupported, "RMS SDK observation device");
        queue_ = NS::TransferPtr(device_->newCommandQueue());
        require(bool(queue_), ErrorCode::resource_limit, "RMS SDK observation queue");
        sample_ = NS::RetainPtr(queue_->commandBuffer());
        require(bool(sample_), ErrorCode::resource_limit, "RMS SDK observation sample command");
        encoder_ = NS::RetainPtr(sample_->computeCommandEncoder());
        require(bool(encoder_), ErrorCode::resource_limit, "RMS SDK observation sample encoder");
        encoder_->endEncoding();
        binding_ = std::make_unique<sdk::Method>(
            encoder_.get(), "setBuffer:offset:atIndex:", reinterpret_cast<IMP>(&observe_binding), original_binding);
        indirect_ = std::make_unique<sdk::Method>(
            encoder_.get(),
            "dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:",
            reinterpret_cast<IMP>(&observe_indirect),
            original_indirect);
        wait_ = std::make_unique<sdk::Method>(
            sample_.get(), "waitUntilCompleted", reinterpret_cast<IMP>(&observe_wait), original_wait);
    }
};
/** @brief 仅一个API窗口；退出时释放已完成快照的额外buffer所有权。 */
class Window {
    Observation& observation_; ///< 栈对象寿命覆盖整个API和析构。
public:
    /** @brief 启用TLS。 @param observation 单次观测。 */
    explicit Window(Observation& observation) : observation_(observation) {
        require(!active, ErrorCode::invalid_argument, "Nested RMS SDK observation");
        active = &observation;
    }
    /** @brief 无异常退出，不改SDK状态。 */
    ~Window() noexcept {
        active = nullptr;
        observation_.control.reset();
    }
};

/** @brief 保留引擎原错误。 @tparam T 结果类型。 @param result 原Result。 @return 成功值。 */
template <class T>
T take(Result<T> result) {
    if (!result) {
        fail_owned(std::move(result).error());
    }
    return std::move(*result);
}
/** @brief 明确校验。 @param ok 条件。 @param message 错误。 */
void check(bool ok, std::string_view message) {
    require(ok, ErrorCode::numerical, message);
}
/** @brief 保存完整原字节，禁止覆盖已有文件。 @param path 新文件。 @param bytes 全部字节。 */
void save(const fs::path& path, std::span<const std::byte> bytes) {
    auto stream = cli_output::new_file(path);
    stream.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
    stream.close();
}
/** @brief 保存结构化对象，不序列化C++padding。 @param path 新文件。 @param value 完整对象。 */
void document(const fs::path& path, const V& value) {
    const auto text = json::dump(value) + "\n";
    save(path, std::as_bytes(std::span(text.data(), text.size())));
}
/** @brief 完整F32位比较，包括符号零。 @param a 实际。 @param b 参考。 */
void exact(std::span<const float> a, std::span<const float> b) {
    check(a.size() == b.size(), "Certified RMS full shape");
    for (size_t i = 0; i < a.size(); ++i) {
        require(std::isfinite(a[i]) && std::bit_cast<uint32_t>(a[i]) == std::bit_cast<uint32_t>(b[i]),
                ErrorCode::numerical,
                std::format("Certified RMS full bits index={} actual={:08x} reference={:08x}",
                            i,
                            std::bit_cast<uint32_t>(a[i]),
                            std::bit_cast<uint32_t>(b[i])));
    }
}
/** @brief 仅成功才允许覆盖的非零哨兵；字段比较不读取padding。 @return 固定证书。 */
gpu::MetalRmsCertificate sentinel() {
    return {0x123456789abcdef0, -777, 0x12345678, 0x87654321, true};
}
/** @brief 比较证书全部公开字段。 @param a 实际。 @param b 期望。 @return 是否相同。 */
bool same(const gpu::MetalRmsCertificate& a, const gpu::MetalRmsCertificate& b) {
    return a.floor_sum == b.floor_sum && a.base_exponent == b.base_exponent && a.lower_mean_bits == b.lower_mean_bits &&
           a.upper_mean_bits == b.upper_mean_bits && a.accepted == b.accepted;
}
/** @brief 证书公开字段的精确整数表示。 @param c 证书。 @return 无padding对象。 */
V certificate_document(const gpu::MetalRmsCertificate& c) {
    return V(V::Object{{"floor_sum", json::number(c.floor_sum)},
                       {"base_exponent", json::number(int64_t(c.base_exponent))},
                       {"lower_mean_bits", json::number(uint64_t(c.lower_mean_bits))},
                       {"upper_mean_bits", json::number(uint64_t(c.upper_mean_bits))},
                       {"accepted", V(c.accepted)}});
}
/** @brief 原control的固定ABI整数读取。 @tparam T 整数类型。 @param observation 原快照。
 * @param offset 字节偏移。 @return 实际位。
 */
template <class T>
T control_field(const Observation& observation, size_t offset) {
    T value;
    check(offset + sizeof(T) <= observation.raw.size(), "RMS raw control field extent");
    std::memcpy(&value, observation.raw.data() + offset, sizeof(T));
    return value;
}
/** @brief 先保存真实SDK原件，再核对原终态、间接ABI及证书；不把零grid称作物理执行计数。
 * @param directory 原场景目录。 @param label 路径前缀。 @param observation 原API窗口。
 * @param factories Source原factory方法次数。 @param host_old 大形状host旧路。
 * @param published 非空时核对本次公开证书字段。
 */
void save_observation(const fs::path& directory, std::string_view label, const Observation& observation,
                      uint64_t factories, bool host_old, const gpu::MetalRmsCertificate* published) {
    V::Array groups;
    if (observation.copied) {
        save(directory / std::format("{}-control.bin", label), observation.raw);
        for (size_t at : {32, 36, 40}) {
            groups.push_back(json::number(uint64_t(control_field<uint32_t>(observation, at))));
        }
    }
    document(
        directory / std::format("{}-sdk.json", label),
        V(V::Object{{"public_factory_requests", json::number(factories)},
                    {"control_bindings", json::number(observation.bindings)},
                    {"indirect_method_calls", json::number(observation.indirects)},
                    {"wait_method_calls", json::number(observation.waits)},
                    {"actual_SDK_status", json::number(observation.status)},
                    {"actual_error_present", V(observation.error)},
                    {"retained_references", V(observation.retained)},
                    {"raw_control_copied_after_original_wait", V(observation.copied)},
                    {"raw_control_bytes", json::number(uint64_t(observation.copied ? 64 : 0))},
                    {"raw_control_file", V(observation.copied ? std::format("{}-control.bin", label) : std::string{})},
                    {"indirect_buffer_pointer", json::number(observation.buffer)},
                    {"indirect_offset", json::number(observation.offset)},
                    {"threads",
                     V(V::Array{json::number(uint64_t(observation.threads.width)),
                                json::number(uint64_t(observation.threads.height)),
                                json::number(uint64_t(observation.threads.depth))})},
                    {"groups_after_original_wait", V(std::move(groups))},
                    {"invalid_mapping", V(observation.invalid)},
                    {"host_old_path", V(host_old)},
                    {"physical_submissions_independently_verified", V(false)}}));
    check(!observation.invalid && observation.waits == 1 && observation.status == 4 && !observation.error &&
              observation.retained && factories == 1,
          "Actual SDK Completed/retained single wait and factory");
    if (host_old) {
        check(observation.bindings == 0 && observation.indirects == 0 && !observation.copied,
              "N>4096 is host old path, not same-command GPU fallback");
        return;
    }
    check(observation.bindings == 1 && observation.indirects == 1 && observation.copied && observation.offset == 32 &&
              observation.threads.width == 64 && observation.threads.height == 1 && observation.threads.depth == 1,
          "Actual control mapping, indirect offset32 and TPG64");
    const uint32_t accepted = control_field<uint32_t>(observation, 20);
    check(accepted <= 1 && control_field<uint32_t>(observation, 32) == (accepted ? 0u : 1u) &&
              control_field<uint32_t>(observation, 36) == 1 && control_field<uint32_t>(observation, 40) == 1,
          "Original completed control has zero-grid on accept or one-grid exact fallback");
    if (published) {
        const gpu::MetalRmsCertificate raw{control_field<uint64_t>(observation, 0),
                                           control_field<int32_t>(observation, 8),
                                           control_field<uint32_t>(observation, 12),
                                           control_field<uint32_t>(observation, 16),
                                           accepted == 1};
        check(same(raw, *published), "Full raw control fields match terminal-published public certificate");
    }
    for (size_t i = 24; i < 64; ++i) {
        if (i < 32 || i >= 44) {
            check(observation.raw[i] == std::byte{0}, "Original reserved control bytes remain zero");
        }
    }
}
/** @brief 小场景的原始输入和期望路径。 */
struct Case {
    std::string name;                 ///< 稳定唯一名称。
    std::vector<float> input;         ///< 原输入，包括符号零及次正规数。
    std::vector<float> weight;        ///< 无增益时为空，其余与input等长。
    float epsilon = 1e-6f;            ///< 正有限原F32稳定项。
    cpu::Gain gain = cpu::Gain::none; ///< 原始增益模式。
    bool forced_reject = false;       ///< 明确跨均值midpoint，必须拒绝证书。
    bool sum_diagnostic_inf = false;  ///< F32和诊断允许溢出，实际均值仍须有限。
};
/** @brief 构造固定场景，不使用随机扫描。 @return 全部正常夹具。 */
std::vector<Case> fixtures() {
    std::vector<Case> cases;
    const auto append = [&](std::string name,
                            std::vector<float>
                                input,
                            float epsilon = 1e-6f,
                            bool forced_reject = false,
                            bool sum_inf = false) {
        for (auto gain : {cpu::Gain::none, cpu::Gain::ordinary, cpu::Gain::centered}) {
            Case c;
            c.name = std::format("{}-gain{}", name, uint32_t(gain));
            c.input = input;
            c.epsilon = epsilon;
            c.gain = gain;
            c.forced_reject = forced_reject;
            c.sum_diagnostic_inf = sum_inf;
            if (gain != cpu::Gain::none) {
                c.weight.resize(input.size());
                for (size_t i = 0; i < input.size(); ++i) {
                    c.weight[i] =
                        gain == cpu::Gain::ordinary ? float(int(i % 9) - 4) / 8 : -1.0f + float(int(i % 5) - 2) / 16;
                }
                c.weight[0] = -0.0f;
            }
            cases.push_back(std::move(c));
        }
    };
    for (uint32_t n : {1, 63, 64, 65, 128, 2048, 4096, 4097}) {
        std::vector<float> x(n);
        for (size_t i = 0; i < n; ++i) {
            x[i] = float(int((i * 17 + 11) % 37) - 18) / 32;
        }
        append(std::format("shape{}", n), std::move(x));
    }
    std::vector<float> zero(65), tiny(65), boundary(65), wide(128);
    for (size_t i = 0; i < zero.size(); ++i) {
        zero[i] = i % 2 ? -0.0f : 0.0f;
        tiny[i] = std::bit_cast<float>(uint32_t(i % 2 ? 0x80000001 : 1));
        // x=2^-63的相邻F32，平方跨最小正常数边界。
        boundary[i] = std::bit_cast<float>(uint32_t(0x1fffffff + i % 3));
    }
    for (size_t i = 0; i < wide.size(); ++i) {
        constexpr std::array<uint32_t, 8> bits{
            0, 0x80000000, 1, 0x00800000, 0x20000000, 0x3f800001, 0x5f000000, 0xdf000000};
        wide[i] = std::bit_cast<float>(bits[i % bits.size()]);
    }
    append("signed-zero", zero);
    append("square-underflow", tiny, std::numeric_limits<float>::denorm_min());
    append("square-normal-boundary", boundary, std::numeric_limits<float>::denorm_min());
    append("wide-exponents", wide);
    append("maximum-finite-square",
           std::vector<float>(64, std::bit_cast<float>(uint32_t(0x5f7fffff))),
           1e-6f,
           false,
           true);
    append("midpoint4", {1, 1, 1, std::bit_cast<float>(uint32_t(0x3f800001))}, 1e-6f, true);
    std::vector<float> midpoint(64, 1);
    std::fill_n(midpoint.begin(), 16, std::bit_cast<float>(uint32_t(0x3f800001)));
    append("midpoint64", midpoint, 1e-6f, true);
    return cases;
}
/** @brief CPU原顺序F32平方、F64和及F32均值，不使用GPU证书重写参考。
 * @param c 原夹具。 @return 原均值及诊断。
 */
gpu::MetalRmsDiagnostics reference_diagnostic(const Case& c) {
    double sum = 0;
    for (float x : c.input) {
        const float square = x * x;
        sum += double(square);
    }
    gpu::MetalRmsDiagnostics d;
    d.square_sum = float(sum);
    d.square_sum_f64_bits = std::bit_cast<uint64_t>(sum);
    d.mean = float(sum / double(c.input.size()));
    d.root = std::sqrt(d.mean + c.epsilon);
    d.scale = 1.0f / d.root;
    return d;
}
/** @brief 保存输入、增益和epsilon原始位。 @param root 本场景新目录。 @param c 夹具。 */
void save_inputs(const fs::path& root, const Case& c) {
    save(root / "input.f32", std::as_bytes(std::span(c.input)));
    save(root / "gain.f32", std::as_bytes(std::span(c.weight)));
    save(root / "epsilon.f32", std::as_bytes(std::span(&c.epsilon, 1)));
}
/** @brief 一场景三条独立API路径的完整输出；不将SDK方法次数当物理提交。
 * @param device 健康上下文。 @param root 新场景目录。 @param c 原夹具。 @return 验证记录。
 */
V normal_case(gpu::MetalMatvec& device, const fs::path& root, const Case& c) {
    cli_output::reserve_directory(root);
    save_inputs(root, c);
    auto input = take(device.upload_vector(c.input));
    gpu::MetalVector weight;
    if (c.gain != cpu::Gain::none) {
        weight = take(device.upload_vector(c.weight));
    }
    const auto base = device.resident_bytes();
    auto cpu = take(cpu::rms_norm(c.input, c.weight, c.epsilon, c.gain, cpu::RmsReduction::f64_sum));
    gpu::MetalRmsDiagnostics diagnostic;
    std::vector<float> old;
    {
        sdk::CommandRequests calls;
        auto output = take(device.rms_norm(input,
                                           weight.valid() ? &weight : nullptr,
                                           {c.epsilon, tensor::RmsMath::f64_sum, gpu::detail::rms_gain(c.gain)},
                                           &diagnostic));
        old = take(device.download(output));
        check(calls.count() == 1, "Old RMS one observed commandBuffer request");
    }
    exact(old, cpu);
    const auto expected = reference_diagnostic(c);
    check(std::memcmp(&diagnostic, &expected, sizeof(expected)) == 0, "Old RMS all diagnostic bits versus CPU");
    check(std::isfinite(diagnostic.mean), "Finite mean despite optional sum diagnostic overflow");
    if (c.sum_diagnostic_inf) {
        check(std::bit_cast<uint32_t>(diagnostic.square_sum) == 0x7f800000, "Expected F32 sum diagnostic infinity");
    }
    auto certificate = sentinel();
    std::vector<float> certified;
    Observation certified_sdk;
    uint64_t certified_factories = 0;
    {
        sdk::CommandRequests calls;
        Window window(certified_sdk);
        auto output =
            take(device.rms_norm_certified(input,
                                           weight.valid() ? &weight : nullptr,
                                           {c.epsilon, tensor::RmsMath::f64_sum, gpu::detail::rms_gain(c.gain)},
                                           &certificate));
        certified = take(device.download(output));
        certified_factories = calls.count();
        check(calls.count() == 1, "Certified/fallback RMS one observed commandBuffer request");
    }
    save_observation(root, "certified", certified_sdk, certified_factories, c.input.size() > 4096, &certificate);
    exact(certified, old);
    if (c.input.size() > 4096) {
        check(same(certificate, {}), "Large shape uses old host path and empty certificate");
    } else if (certificate.accepted) {
        check(certificate.lower_mean_bits == certificate.upper_mean_bits &&
                  certificate.lower_mean_bits == std::bit_cast<uint32_t>(diagnostic.mean),
              "Accepted certificate endpoints equal original rounded mean bits");
    }
    if (c.input.size() <= 4096) {
        const auto mean = std::bit_cast<uint32_t>(diagnostic.mean);
        check(certificate.lower_mean_bits <= mean && mean <= certificate.upper_mean_bits,
              "Certificate endpoints bracket the actual old rounded mean");
        const bool all_zero_square = std::ranges::all_of(c.input, [](float x) { return x * x == 0.0f; });
        if (all_zero_square || c.input.size() == 1) {
            check(certificate.accepted, "Zero-square and single-element fixtures must exercise accepted path");
        }
    }
    if (c.forced_reject) {
        check(!certificate.accepted && certificate.lower_mean_bits != certificate.upper_mean_bits &&
                  std::bit_cast<uint32_t>(diagnostic.mean) == 0x3f800000,
              "Exact halfway mean must reject certificate and use same-command exact fallback");
    }
    std::vector<float> nullable;
    Observation nullable_sdk;
    uint64_t nullable_factories = 0;
    {
        sdk::CommandRequests calls;
        Window window(nullable_sdk);
        auto output =
            take(device.rms_norm_certified(input,
                                           weight.valid() ? &weight : nullptr,
                                           {c.epsilon, tensor::RmsMath::f64_sum, gpu::detail::rms_gain(c.gain)}));
        nullable = take(device.download(output));
        nullable_factories = calls.count();
        check(calls.count() == 1, "Nullable certificate one observed commandBuffer request");
    }
    save_observation(root, "nullable", nullable_sdk, nullable_factories, c.input.size() > 4096, nullptr);
    check(certified_sdk.raw == nullable_sdk.raw, "Nullable/public certificate modes retain same complete raw control");
    exact(nullable, old);
    check(!device.failed() && device.resident_bytes() == base, "Normal RMS scratch/output accounting restored");
    save(root / "old-output.f32", std::as_bytes(std::span(old)));
    save(root / "certified-output.f32", std::as_bytes(std::span(certified)));
    save(root / "nullable-output.f32", std::as_bytes(std::span(nullable)));
    save(root / "cpu-output.f32", std::as_bytes(std::span(cpu)));
    save(root / "old-diagnostic.bin", std::as_bytes(std::span(&diagnostic, 1)));
    document(root / "certificate.json", certificate_document(certificate));
    return V(V::Object{{"name", V(c.name)},
                       {"elements", json::number(uint64_t(c.input.size()))},
                       {"gain", json::number(uint64_t(c.gain))},
                       {"certificate", certificate_document(certificate)},
                       {"forced_certificate_reject", V(c.forced_reject)},
                       {"host_old_path", V(c.input.size() > 4096)},
                       {"sum_diagnostic_infinity_expected", V(c.sum_diagnostic_inf)},
                       {"observed_command_requests_per_API", json::number(uint64_t(1))},
                       {"all_outputs_CPU_old_new_nullable_bit_equal", V(true)}});
}
/** @brief 零命令预算拒绝保持证书、健康和账本；同预算旧路径仍完整成功。
 * @param library 冻结库。 @param root 新目录。 @return 完整记录。
 */
V budget_case(const fs::path& library, const fs::path& root) {
    cli_output::reserve_directory(root);
    Case c;
    c.name = "budget";
    c.input.assign(65, 1);
    const uint64_t base = c.input.size() * sizeof(float);
    const uint64_t total_budget = base + base + scratch_bytes - 1;
    auto device = take(gpu::MetalMatvec::create(library, total_budget, 0));
    auto input = take(device.upload_vector(c.input));
    auto certificate = sentinel();
    std::string message;
    {
        sdk::CommandRequests calls;
        auto result = device.rms_norm_certified(
            input, nullptr, {c.epsilon, tensor::RmsMath::f64_sum, gpu::detail::rms_gain(c.gain)}, &certificate);
        check(!result && result.error().code == ErrorCode::resource_limit && calls.count() == 0,
              "Certified RMS budget zero command rejection");
        message = result.error().message;
        check(message == "Metal RMS workspace budget" && !device.failed() && device.resident_bytes() == base &&
                  same(certificate, sentinel()),
              "Budget rejection preserves certificate/context/accounting");
    }
    auto output =
        take(device.rms_norm(input, nullptr, {c.epsilon, tensor::RmsMath::f64_sum, gpu::detail::rms_gain(c.gain)}));
    const auto values = take(device.download(output));
    exact(values, take(cpu::rms_norm(c.input, {}, c.epsilon, c.gain, cpu::RmsReduction::f64_sum)));
    save_inputs(root, c);
    save(root / "same-budget-old-output.f32", std::as_bytes(std::span(values)));
    return V(V::Object{{"budget_bytes", json::number(total_budget)},
                       {"resident_before", json::number(base)},
                       {"error", V(message)},
                       {"observed_rejected_command_requests", json::number(uint64_t(0))},
                       {"certificate_sentinel_preserved", V(true)},
                       {"same_budget_old_full_output_verified", V(true)}});
}
/** @brief 有限上传后的数值失败须隔离且保留未发布证书；NaN/Inf仅证明上传前置拒绝。
 * @param library 固定库。 @param root 新目录。 @return 全部原错误及状态。
 */
V numerical_errors(const fs::path& library, const fs::path& root) {
    cli_output::reserve_directory(root);
    V::Array rows;
    for (uint32_t kind = 0; kind < 4; ++kind) {
        Case c;
        constexpr std::array names{
            "square-overflow", "ordinary-gain-overflow", "centered-gain-overflow", "epsilon-add-overflow"};
        c.name = names[kind];
        c.input.assign(4, 0);
        c.input[0] = kind == 0 ? std::numeric_limits<float>::max() : 1.0f;
        if (kind == 3) {
            c.input.assign(4, std::bit_cast<float>(uint32_t(0x5f7fffff)));
            c.epsilon = std::numeric_limits<float>::max();
        }
        if (kind == 1 || kind == 2) {
            c.weight.assign(4, 1);
            c.weight[0] = std::numeric_limits<float>::max();
            c.gain = kind == 1 ? cpu::Gain::ordinary : cpu::Gain::centered;
        }
        const auto directory = root / c.name;
        cli_output::reserve_directory(directory);
        save_inputs(directory, c);
        V::Array modes;
        for (bool certified : {false, true}) {
            auto device = take(gpu::MetalMatvec::create(library, budget, 0));
            auto input = take(device.upload_vector(c.input));
            gpu::MetalVector weight;
            if (!c.weight.empty()) {
                weight = take(device.upload_vector(c.weight));
            }
            const auto base = device.resident_bytes();
            auto certificate = sentinel();
            gpu::MetalRmsDiagnostics diagnostic{1, 2, 3, 4, 0x123456789abcdef0};
            const auto original = diagnostic;
            sdk::CommandRequests calls;
            auto result =
                certified
                    ? device.rms_norm_certified(input,
                                                weight.valid() ? &weight : nullptr,
                                                {c.epsilon, tensor::RmsMath::f64_sum, gpu::detail::rms_gain(c.gain)},
                                                &certificate)
                    : device.rms_norm(input,
                                      weight.valid() ? &weight : nullptr,
                                      {c.epsilon, tensor::RmsMath::f64_sum, gpu::detail::rms_gain(c.gain)},
                                      &diagnostic);
            check(!result && result.error().code == ErrorCode::numerical && calls.count() == 1 && device.failed() &&
                      device.resident_bytes() == base && same(certificate, sentinel()) &&
                      std::memcmp(&diagnostic, &original, sizeof(original)) == 0,
                  "Numeric failure isolates, refunds output/scratch, preserves unpublished certificate/diagnostic");
            const std::string first_error = result.error().message;
            check(first_error == "Metal RMS nonfinite arithmetic/output", "Original RMS numerical root message");
            auto retry = device.rms_norm_certified(input,
                                                   weight.valid() ? &weight : nullptr,
                                                   {c.epsilon, tensor::RmsMath::f64_sum, gpu::detail::rms_gain(c.gain)},
                                                   &certificate);
            check(!retry && retry.error().code == ErrorCode::invalid_argument && calls.count() == 1 &&
                      same(certificate, sentinel()) && result.error().message == first_error,
                  "Quarantined retry has zero extra commands and preserves original Result error");
            const auto mode = certified ? "certified" : "old";
            document(directory / std::format("{}-certificate.json", mode), certificate_document(certificate));
            modes.emplace_back(V::Object{{"certified", V(certified)},
                                         {"first_error", V(first_error)},
                                         {"error_code", json::number(uint64_t(ErrorCode::numerical))},
                                         {"failed", V(device.failed())},
                                         {"observed_command_requests", json::number(calls.count())},
                                         {"resident_after", json::number(base)},
                                         {"unpublished_sentinels_preserved", V(true)},
                                         {"zero_command_failed_retry", V(true)}});
        }
        rows.emplace_back(V::Object{{"name", V(c.name)}, {"modes", V(std::move(modes))}});
    }
    for (uint32_t bits : {0x7fc00001u, 0x7f800000u}) {
        auto device = take(gpu::MetalMatvec::create(library, budget, 0));
        const std::array input{std::bit_cast<float>(bits)};
        sdk::CommandRequests calls;
        auto result = device.upload_vector(input);
        check(!result && result.error().code == ErrorCode::numerical && calls.count() == 0 && !device.failed() &&
                  device.resident_bytes() == 0 && result.error().message == "Metal vector nonfinite input",
              "NaN/Inf upload rejects before RMS and leaves executor healthy");
        const auto file = std::format("upload-{:08x}.f32", bits);
        save(root / file, std::as_bytes(std::span(input)));
        rows.emplace_back(V::Object{{"input_bits", json::number(uint64_t(bits))},
                                    {"file", V(file)},
                                    {"first_error", V(std::string(result.error().message))},
                                    {"RMS_invoked", V(false)},
                                    {"observed_command_requests", json::number(uint64_t(0))},
                                    {"healthy", V(true)}});
    }
    return V(std::move(rows));
}
/** @brief CPU自检只验证夹具与均值边界，不初始化任何SDK对象。 */
void cpu_self_test() {
    check(std::fegetround() == FE_TONEAREST, "CPU self-test requires nearest even");
    uint64_t halfway = 0;
    for (const auto& c : fixtures()) {
        const auto output = take(cpu::rms_norm(c.input, c.weight, c.epsilon, c.gain, cpu::RmsReduction::f64_sum));
        exact(output, output);
        const auto d = reference_diagnostic(c);
        check(std::isfinite(d.mean) && std::isfinite(d.scale), "Finite reference mean/scale");
        if (c.forced_reject) {
            double sum = 0;
            for (float x : c.input) {
                const float square = x * x;
                sum += double(square);
            }
            check(sum / double(c.input.size()) == 1.0 + 0x1p-24 && std::bit_cast<uint32_t>(d.mean) == 0x3f800000,
                  "Fixed midpoint fixture exactly halfway, nearest even lower F32");
            ++halfway;
        }
    }
    check(halfway == 6, "Both midpoint shapes and all three gains");
    check(!same(sentinel(), {}), "Nonzero certificate sentinel");
    std::println("PASS certified RMS CPU fixtures; no SDK/device/model initialized");
}
} // namespace

/** @brief 小组件独占采集器。 @param argc 数量。 @param argv LIB NEWDIR normal|faults或--cpu-self-test。
 * @return 完整normal成功0，未实现faults明确拒绝且不初始化设备。
 */
int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--cpu-self-test") {
            cpu_self_test();
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--help") {
            std::println("LIB NEWDIR normal|faults; --cpu-self-test (CPU only). faults not implemented in this stage.");
            return 0;
        }
        require(argc == 4, ErrorCode::invalid_argument, "Expected LIB NEWDIR normal|faults");
        require(std::string_view(argv[3]) == "normal" || std::string_view(argv[3]) == "faults",
                ErrorCode::invalid_argument,
                "Expected normal|faults mode");
        require(std::string_view(argv[3]) == "normal",
                ErrorCode::unsupported,
                "Only normal component scope implemented; real heap/status5 and raw nonfinite RMS remain open");
        const auto library = fs::canonical(argv[1]);
        require(
            library == fs::path(KS_EXPECTED_LIBRARY), ErrorCode::invalid_argument, "Use imported frozen library");
        const fs::path root = argv[2];
        cli_output::reserve_directory(root);
        test::gpu_runtime_identity(KS_EXPECTED_LLVM_ROOT);
        auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        require(bool(pool), ErrorCode::resource_limit, "Certified RMS test autorelease pool");
        sdk::Source source;
        Methods methods;
        auto device = take(gpu::MetalMatvec::create(library, budget, 0));
        V::Array rows;
        for (const auto& c : fixtures()) {
            rows.push_back(normal_case(device, root / c.name, c));
            check(device.resident_bytes() == 0, "Complete normal case releases input/gain and output");
        }
        const auto rejected_budget = budget_case(library, root / "budget");
        const auto errors = numerical_errors(library, root / "errors");
        const auto manifest = V(V::Object{{"schema", V(std::string("rms-certified-component-v1"))},
                                          {"status", V(std::string("complete_normal_scope"))},
                                          {"library", V(library.string())},
                                          {"library_sha256_at_configure", V(std::string(KS_EXPECTED_LIBRARY_SHA))},
                                          {"cases", V(std::move(rows))},
                                          {"budget", rejected_budget},
                                          {"errors", errors},
                                          {"old_reduction", V(std::string("f64_sum"))},
                                          {"full_output_bits_verified", V(true)},
                                          {"actual_indirect_grid_observed", V(true)},
                                          {"physical_submissions_independently_verified", V(false)},
                                          {"SDK_heap_nil_verified", V(false)},
                                          {"SDK_status5_fresh_rebuild_verified", V(false)},
                                          {"RMS_raw_NaN_Inf_status_verified", V(false)},
                                          {"submitted_numeric_failure_verified", V(true)},
                                          {"model_executed", V(false)},
                                          {"performance_acceptance", V(false)},
                                          {"Qwen_factory_enabled", V(false)}});
        cli_output::publish_manifest(root, json::dump(manifest) + "\n");
        std::println("PASS certified RMS normal full bits and numerical errors; real SDK heap/status5 remain open");
        return 0;
    }
    catch (const std::exception& error) {
        std::println(stderr, "Certified RMS component: {}", error.what());
        return 1;
    }
}
