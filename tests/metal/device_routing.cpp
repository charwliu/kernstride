/** @file
 * @brief 独立验证Tiny常驻设备路由与旧GPU路由逐位一致、所有权和能力边界。
 * @note 仅显式诊断下载专家编号；不读取模型权重，不以主机参考回退设备执行。
 */
#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstdio>
#include <format>
#include <fstream>
#include <limits>
#include <numeric>
#include <print>
#include <type_traits>
#include "kernstride/json.hpp"
#include "../../src/metal/tensor_dispatch_internal.hpp"
#include "kernstride/metal_matvec.hpp"
#include "runtime.hpp"

namespace {
using namespace engine;
using Policy = moe::WeightPolicy;
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559 && sizeof(uint32_t) == 4);
static_assert(std::endian::native == std::endian::little);
static_assert(!std::is_copy_constructible_v<gpu::MetalExpertIndices> &&
              !std::is_copy_assignable_v<gpu::MetalExpertIndices> &&
              std::is_nothrow_move_constructible_v<gpu::MetalExpertIndices> &&
              std::is_nothrow_move_assignable_v<gpu::MetalExpertIndices>);
static_assert(!std::is_copy_constructible_v<gpu::MetalDeviceRouting> &&
              std::is_nothrow_move_constructible_v<gpu::MetalDeviceRouting>);

/** @brief 断言测试条件。 @param ok 条件。 @param label 可复现说明。 */
void check(bool ok, std::string_view label) {
    require(ok, ErrorCode::numerical, label);
}
/** @brief 消费成功结果；原样传播失败。 @tparam T 成功类型。 @param result 结果。 @return 成功值。 */
template <class T>
T take(Result<T> result) {
    if (!result) {
        fail_owned(std::move(result).error());
    }
    return std::move(*result);
}
/** @brief 检查精确拒绝类别。 @tparam T 成功类型。 @param result 结果。 @param code 类别。 @param label 说明。 */
template <class T>
void rejected(Result<T> result, ErrorCode code, std::string_view label) {
    require(!result, ErrorCode::numerical, std::format("{} unexpectedly succeeded", label));
    require(result.error().code == code,
            ErrorCode::numerical,
            std::format("{} actual={} expected={}: {}",
                        label,
                        error_name(result.error().code),
                        error_name(code),
                        result.error().message));
}
/** @brief 完整F32逐位比较，包括符号零。 @param a 实际。 @param b 旧GPU结果。 @param label 说明。 */
void exact(std::span<const float> a, std::span<const float> b, std::string_view label) {
    check(a.size() == b.size(), std::format("{} length", label));
    for (size_t i = 0; i < a.size(); ++i) {
        const auto actual = std::bit_cast<uint32_t>(a[i]), expected = std::bit_cast<uint32_t>(b[i]);
        require(actual == expected,
                ErrorCode::numerical,
                std::format("{} index={} actual={:08x} expected={:08x}", label, i, actual, expected));
    }
}
/** @brief 完整U32逐项比较，不用摘要替代。 @param a 实际。 @param b 旧GPU结果。 @param label 说明。 */
void exact_ids(std::span<const uint32_t> a, std::span<const uint32_t> b, std::string_view label) {
    check(a.size() == b.size(), std::format("{} length", label));
    for (size_t i = 0; i < a.size(); ++i) {
        require(
            a[i] == b[i], ErrorCode::numerical, std::format("{} index={} actual={} expected={}", label, i, a[i], b[i]));
    }
}
/** @brief 捕获恢复舍入环境，防止失败断言污染后续诊断。 */
class Rounding {
    int saved_ = std::fegetround(); ///< 进入测试时的主机模式。
public:
    /** @brief 恢复原模式。 */
    ~Rounding() {
        std::fesetround(saved_);
    }
    /** @brief 切换模式。 @param mode 标准FE模式。 */
    void set(int mode) {
        check(std::fesetround(mode) == 0, "host rounding switch");
    }
};
/** @brief 完整主机诊断快照；不得用作设备执行输入。 */
struct Snapshot {
    std::vector<float> probabilities; ///< 全部概率。
    std::vector<float> weights;       ///< 全部权重。
    std::vector<uint32_t> experts;    ///< 全部编号。
};
/** @brief 读取旧GPU入口的完整结果。 @param device 设备。 @param result 旧GPU结果。 @return 诊断快照。 */
Snapshot snapshot(gpu::MetalMatvec& device, const gpu::MetalRouting& result) {
    return {take(device.download(result.probabilities)), take(device.download(result.weights)), result.experts};
}
/** @brief 显式诊断下载新GPU结果；普通路由不经过此函数。 @param device 设备。 @param result 新结果。
 * @return 诊断快照。 */
Snapshot snapshot(gpu::MetalMatvec& device, const gpu::MetalDeviceRouting& result) {
    return {take(device.download(result.probabilities)),
            take(device.download(result.weights)),
            take(device.download(result.experts))};
}
/** @brief 仅用已下载概率审查范围、唯一性、确定性排序和权重策略，不参与执行。
 * @param result 快照。 @param n 专家数。 @param k 选择数。 @param policy 权重策略。 @param qwen 专用排序。 */
void diagnose(const Snapshot& result, uint32_t n, uint32_t k, Policy policy, bool qwen) {
    check(result.probabilities.size() == n && result.weights.size() == k && result.experts.size() == k,
          "complete diagnostic dimensions");
    for (auto value : result.probabilities) {
        check(std::isfinite(value) && value >= 0 && value <= 1, "finite probability range");
    }
    std::array<bool, 256> seen{};
    for (auto id : result.experts) {
        check(id < n && !seen[id], "all diagnostic IDs unique/in range");
        seen[id] = true;
    }
    if (qwen) {
        return; // Qwen顺序和F64选中归约由专用旧GPU入口逐位约束。
    }
    std::vector<uint32_t> expected(n);
    std::iota(expected.begin(), expected.end(), 0u);
    std::ranges::sort(expected, [&](uint32_t a, uint32_t b) {
        return result.probabilities[a] > result.probabilities[b] ||
               (result.probabilities[a] == result.probabilities[b] && a < b);
    });
    expected.resize(k);
    exact_ids(result.experts, expected, "generic probability/ID tie order");
    float denominator = 0;
    for (auto id : expected) {
        denominator += result.probabilities[id];
    }
    for (size_t i = 0; i < k; ++i) {
        const float probability = result.probabilities[expected[i]];
        const float weight = policy == Policy::original_probability ? probability : probability / denominator;
        const std::array<float, 1> actual{result.weights[i]}, reference{weight};
        exact(actual, reference, "generic diagnostic weight policy");
    }
}
/** @brief 有限、固定上界的合成输入计划。 */
struct Case {
    std::string label;         ///< 可审计标签。
    std::vector<float> logits; ///< 仅有限F32。
    uint32_t k;                ///< 选中数。
};
/** @brief 覆盖线程边界、平局、符号零、次正规及负差溢出。 @return 固定计划。 */
std::vector<Case> plan() {
    std::vector<Case> out;
    const auto largest = std::numeric_limits<float>::max();
    const std::array<float, 10> edges{
        largest, -largest, 0, -0.f, 0x1p-149f, -0x1p-149f, -80, -103.972076416015625f, -104, largest};
    for (uint32_t n : {1u, 2u, 64u, 256u}) {
        for (uint32_t pattern = 0; pattern < 8; ++pattern) {
            std::vector<float> values(n);
            for (uint32_t i = 0; i < n; ++i) {
                switch (pattern) {
                case 0:
                    values[i] = float(int((i * 137 + n * 29) % 521) - 260) / 16;
                    break;
                case 1:
                    values[i] = .25f;
                    break;
                case 2:
                    values[i] = i % 2 ? -0.f : 0.f;
                    break;
                case 3:
                    values[i] = edges[i % edges.size()];
                    break;
                case 4:
                    values[i] = -largest;
                    break;
                case 5:
                    values[i] = i % 2 ? 0x1p-149f : -0x1p-149f;
                    break;
                case 6:
                    values[i] = i % 3 ? -0x1p-25f : 0.f;
                    break;
                default:
                    values[i] = float(i % 5) / 8;
                    break;
                }
            }
            std::vector<uint32_t> ks{1, std::min(6u, n), n};
            std::ranges::sort(ks);
            ks.erase(std::unique(ks.begin(), ks.end()), ks.end());
            for (auto k : ks) {
                out.push_back({std::format("n{}-pattern{}-k{}", n, pattern, k), values, k});
            }
        }
    }
    return out;
}
/** @brief 写有限JSON元数据和完整小端F32/U32；失败采集保留complete=false。 */
class Capture {
    std::filesystem::path folder_; ///< 仅允许新目录。
    json::Value::Array rows_;      ///< 固定计划的完整行索引。
    /** @brief 重写有效JSON清单。 @param complete 所有所选断言均已实际执行。
     * @param routing_only_checked 已完成有索引夹具。 @param no_index_checked 已完成无索引夹具。 */
    void manifest(bool complete, bool routing_only_checked = false, bool no_index_checked = false) const {
        if (folder_.empty()) {
            return;
        }
        std::ofstream out;
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out.open(folder_ / "manifest.json");
        out << json::dump(json::Value(json::Value::Object{{"schema", json::Value("tiny-device-routing-independent-v1")},
                                                          {"complete", json::Value(complete)},
                                                          {"routing_only_checked", json::Value(routing_only_checked)},
                                                          {"no_index_checked", json::Value(no_index_checked)},
                                                          {"endian", json::Value("little")},
                                                          {"float_format", json::Value("IEEE754-binary32")},
                                                          {"reference", json::Value("same-input-legacy-GPU-route")},
                                                          {"host_reference_diagnostic_only", json::Value(true)},
                                                          {"whole_model_acceptance", json::Value(false)},
                                                          {"performance_acceptance", json::Value(false)},
                                                          {"cases", json::Value(rows_)}}))
            << '\n';
        out.close();
    }
    /** @brief 写完整数组。 @tparam T 四字节元素。 @param name 文件名。 @param values 完整数组。 */
    template <class T>
    void save(const std::string& name, const std::vector<T>& values) const {
        static_assert(sizeof(T) == 4);
        std::ofstream out;
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out.open(folder_ / name, std::ios::binary);
        out.write(reinterpret_cast<const char*>(values.data()), static_cast<std::streamsize>(values.size() * 4));
        out.close();
    }

public:
    /** @brief 在任何设备创建前独占新采集目录。 @param folder 新目录或空路径。 */
    explicit Capture(std::filesystem::path folder) : folder_(std::move(folder)) {
        if (!folder_.empty()) {
            require(std::filesystem::create_directory(folder_), ErrorCode::io, "NEW_CAPTURE must be a new directory");
            manifest(false);
        }
    }
    /** @brief 在比较前落盘新旧原始结果，保留失败证据。 @param c 输入。 @param policy 策略。
     * @param qwen 算术配置。 @param old 旧GPU快照。 @param current 新GPU快照。
     * @param separate_reference 是否来自正常库的独立参考上下文。 */
    void record(const Case& c, Policy policy, bool qwen, const Snapshot& old, const Snapshot& current,
                bool separate_reference = false) {
        if (folder_.empty()) {
            return;
        }
        const auto prefix = std::format("case-{:04}", rows_.size());
        save(prefix + "-input.f32", c.logits);
        save(prefix + "-old-probabilities.f32", old.probabilities);
        save(prefix + "-new-probabilities.f32", current.probabilities);
        save(prefix + "-old-weights.f32", old.weights);
        save(prefix + "-new-weights.f32", current.weights);
        save(prefix + "-old-experts.u32", old.experts);
        save(prefix + "-new-experts.u32", current.experts);
        rows_.emplace_back(json::Value::Object{
            {"prefix", json::Value(prefix)},
            {"label", json::Value(c.label)},
            {"experts", json::number(uint64_t(c.logits.size()))},
            {"top_k", json::number(uint64_t(c.k))},
            {"reference_context", json::Value(separate_reference ? "separate-full-library" : "same-context")},
            {"policy",
             json::Value(policy == Policy::original_probability ? "original_probability" : "normalized_selected")},
            {"profile",
             json::Value(std::string(qwen ? gpu::metal_qwen_routing_math_profile : gpu::metal_routing_math_profile))}});
        manifest(false);
    }
    /** @brief 全部所选检查成功后才标记完整。 @param routing_only_checked 有索引夹具已检查。
     * @param no_index_checked 无索引夹具已检查。 */
    void finish(bool routing_only_checked, bool no_index_checked) const {
        manifest(true, routing_only_checked, no_index_checked);
    }
};
/** @brief 同一设备输入的新旧GPU完整对照；旧结果释放后测量新结果预算。
 * @param device 设备。 @param c 输入。 @param policy 策略。 @param qwen 专用算术。 @param capture 采集。 */
void row(gpu::MetalMatvec& device, const Case& c, Policy policy, bool qwen, Capture& capture) {
    check(device.resident_bytes() == 0, "row starts without charges");
    auto input = take(device.upload_vector(c.logits));
    const uint64_t n = c.logits.size(), k = c.k;
    Snapshot old;
    {
        auto result =
            take(qwen ? device.route(input, gpu::detail::qwen_arm_routing(c.k)) : device.route(input, {c.k, policy}));
        check(device.resident_bytes() == 8 * n + 4 * k, "legacy persistent charge");
        old = snapshot(device, result);
    }
    check(device.resident_bytes() == 4 * n, "legacy outputs released");
    {
        auto result = take(qwen ? device.route_device(input, gpu::detail::qwen_arm_routing(c.k))
                                : device.route_device(input, {c.k, policy}));
        check(result.probabilities.valid() && result.probabilities.size() == n && result.weights.valid() &&
                  result.weights.size() == k && result.experts.valid() && result.experts.size() == k &&
                  result.experts.expert_count() == n,
              "device output handles and dimensions");
        check(device.resident_bytes() == 8 * n + 8 * k, "device persistent input/probability/weight/ID charges");
        const auto current = snapshot(device, result);
        check(device.resident_bytes() == 8 * n + 8 * k, "diagnostic download retains all charges");
        capture.record(c, policy, qwen, old, current);
        exact(current.probabilities, old.probabilities, "all probability bits");
        exact(current.weights, old.weights, "all selected weight bits");
        exact_ids(current.experts, old.experts, "all selected IDs");
        diagnose(current, static_cast<uint32_t>(n), c.k, policy, qwen);
        exact(take(device.download(input)), c.logits, "input bits preserved");
    }
    check(device.resident_bytes() == 4 * n && !device.failed(), "device outputs refunded");
}
/** @brief 完整固定计划，Qwen保持专用旧入口逐位对照。 @param library 库。 @param capture 采集。 */
void arithmetic(const std::filesystem::path& library, Capture& capture) {
    auto device = take(gpu::MetalMatvec::create(library));
    check(device.has_device_routing_kernel() && device.has_routing_kernel() && device.has_qwen_routing_kernel() &&
              device.routing_math_profile() == gpu::metal_routing_math_profile &&
              device.qwen_routing_math_profile() == gpu::metal_qwen_routing_math_profile,
          "full library routing capabilities/profiles");
    size_t count = 0;
    for (const auto& c : plan()) {
        for (auto policy : {Policy::original_probability, Policy::normalized_selected}) {
            try {
                row(device, c, policy, false, capture);
            }
            catch (...) {
                std::println(stderr, "case={} qwen=false policy={}", c.label, int(policy));
                throw;
            }
            check(device.resident_bytes() == 0, "generic row complete refund");
            ++count;
        }
        try {
            row(device, c, Policy::normalized_selected, true, capture);
        }
        catch (...) {
            std::println(stderr, "case={} qwen=true", c.label);
            throw;
        }
        check(device.resident_bytes() == 0, "Qwen row complete refund");
        ++count;
    }
    std::println("PASS {} same-input GPU pairs: full F32 bits/all IDs, generic policies and Qwen profile", count);
}
/** @brief 测试28B峰值、24B持久、失败重试与句柄独立退款。 @param library 库。 */
void budgets(const std::filesystem::path& library) {
    const std::array<float, 2> values{0, 1};
    for (bool qwen : {false, true}) {
        for (auto policy : {Policy::original_probability, Policy::normalized_selected}) {
            if (qwen && policy == Policy::original_probability) {
                continue;
            }
            for (uint64_t budget : {27u, 28u}) {
                auto device = take(gpu::MetalMatvec::create(library, budget));
                auto input = take(device.upload_vector(values));
                const auto route = [&] {
                    return qwen ? device.route_device(input, gpu::detail::qwen_arm_routing(1))
                                : device.route_device(input, {1, policy});
                };
                if (budget == 27) {
                    rejected(route(), ErrorCode::resource_limit, "27B peak rejected");
                    rejected(route(), ErrorCode::resource_limit, "27B retry rejected without poison");
                    check(!device.failed() && device.resident_bytes() == 8, "budget rejection preserves input only");
                    exact(take(device.download(input)), values, "budget refusal input usable");
                    input = gpu::MetalVector{};
                    const std::array<float, 1> single{1};
                    input = take(device.upload_vector(single));
                    {
                        auto retry = take(route());
                        check(device.resident_bytes() == 16, "smaller retry after refusal");
                    }
                    check(!device.failed() && device.resident_bytes() == 4, "smaller retry refunded");
                } else {
                    {
                        auto result = take(route());
                        check(device.resident_bytes() == 24, "28B peak leaves exactly 24B persistent");
                        check(take(device.download(result.experts)) == std::vector<uint32_t>{1}, "tight budget IDs");
                        result.probabilities = gpu::MetalVector{};
                        check(device.resident_bytes() == 16, "probabilities refund 8B independently");
                        result.weights = gpu::MetalVector{};
                        check(device.resident_bytes() == 12, "weights refund 4B independently");
                        result.experts = gpu::MetalExpertIndices{};
                        check(device.resident_bytes() == 8, "IDs refund 4B independently");
                    }
                    {
                        auto retry = take(route());
                        check(device.resident_bytes() == 24, "28B retry after refund");
                    }
                    check(device.resident_bytes() == 8 && !device.failed(), "28B scope refund");
                }
                input = gpu::MetalVector{};
                check(device.resident_bytes() == 0, "all budget handles refunded");
            }
        }
    }
    std::println("PASS exact 27/28B peak, 24B persistent, retry and independent refunds");
}
/** @brief 前置拒绝均不得分配或隔离健康上下文。 @param library 库。 */
void preflight(const std::filesystem::path& library) {
    auto device = take(gpu::MetalMatvec::create(library)), other = take(gpu::MetalMatvec::create(library));
    const std::array<float, 2> values{0, 1};
    auto input = take(device.upload_vector(values)), foreign = take(other.upload_vector(values));
    auto wide = take(device.upload_vector(std::vector<float>(257)));
    gpu::MetalVector empty;
    gpu::MetalExpertIndices empty_ids;
    const auto charge = device.resident_bytes(), other_charge = other.resident_bytes();
    const auto unchanged = [&] {
        check(!device.failed() && device.resident_bytes() == charge && !other.failed() &&
                  other.resident_bytes() == other_charge,
              "preflight preserves contexts and charges");
    };
    for (bool qwen : {false, true}) {
        const auto route = [&](const gpu::MetalVector& x, uint32_t k) {
            return qwen ? device.route_device(x, gpu::detail::qwen_arm_routing(k))
                        : device.route_device(x, {k, moe::WeightPolicy::original_probability});
        };
        for (auto k : {0u, 3u, UINT32_MAX}) {
            rejected(route(input, k), ErrorCode::invalid_argument, "invalid top-k");
            unchanged();
        }
        for (const auto* x : {&empty, &foreign, &wide}) {
            rejected(route(*x, 1), ErrorCode::invalid_argument, "empty/foreign/too-wide logits");
            unchanged();
        }
        for (int mode : {FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO}) {
            Rounding rounding;
            rounding.set(mode);
            auto refused = route(input, 1);
            rounding.set(FE_TONEAREST);
            rejected(std::move(refused), ErrorCode::unsupported, "non-nearest FE");
            unchanged();
        }
    }
    for (int invalid : {-1, 2, 77, std::numeric_limits<int>::max()}) {
        rejected(device.route_device(input, {1, static_cast<Policy>(invalid)}),
                 ErrorCode::invalid_argument,
                 "invalid policy");
        unchanged();
    }
    rejected(device.route_device(input, {1, Policy::original_probability, tensor::RoutingProfile::qwen_arm_vector}),
             ErrorCode::invalid_argument,
             "Qwen ARM routing requires normalized weights");
    rejected(device.route_device(input, {1, Policy::normalized_selected, tensor::RoutingProfile(99)}),
             ErrorCode::invalid_argument,
             "unknown routing profile");
    unchanged();
    rejected(device.download(empty_ids), ErrorCode::invalid_argument, "empty diagnostic ID handle");
    unchanged();
    for (float bad : {std::numeric_limits<float>::infinity(),
                      -std::numeric_limits<float>::infinity(),
                      std::numeric_limits<float>::quiet_NaN()}) {
        const std::array<float, 2> nonfinite{0, bad};
        rejected(device.upload_vector(nonfinite), ErrorCode::numerical, "nonfinite upload rejected");
        unchanged();
    }
    {
        auto result = take(device.route_device(input, {1, Policy::original_probability}));
        auto normalized = take(device.route_device(input, {1, Policy::normalized_selected}));
        const auto weights = take(device.download(result.weights));
        check(weights.size() == 1 && weights.front() > 0.f && weights.front() < 1.f, "original probability retained");
        exact(take(device.download(normalized.weights)), std::array{1.f}, "one selected slot is normalized to one");
        const auto base = device.resident_bytes();
        rejected(other.download(result.experts), ErrorCode::invalid_argument, "cross-context ID download");
        rejected(other.download(result.probabilities), ErrorCode::invalid_argument, "cross-context F32 download");
        check(!other.failed() && other.resident_bytes() == other_charge && !device.failed() &&
                  device.resident_bytes() == base,
              "cross-context rejection no poison or charge");
    }
    const std::array<float, 8> eight{};
    auto eight_input = take(device.upload_vector(eight));
    {
        auto result = take(device.route_device(eight_input, gpu::detail::qwen_arm_routing(8)));
        check(result.experts.size() == 8, "Qwen eight selected slots");
    }
    std::println("PASS policy/profile/top-k/shape/FE/cross-context/nonfinite preflight");
}
/** @brief 移动、替换、输入独立性及执行器销毁后句柄寿命。 @param library 库。 */
void ownership(const std::filesystem::path& library) {
    auto device = take(gpu::MetalMatvec::create(library));
    const std::array<float, 2> values{0, 1};
    auto input = take(device.upload_vector(values));
    auto result = take(device.route_device(input, {1, moe::WeightPolicy::original_probability}));
    const auto expected = snapshot(device, result);
    auto moved_input = std::move(input);
    check(!input.valid() && input.size() == 0, "moved input empty");
    rejected(device.route_device(input, {1, moe::WeightPolicy::original_probability}),
             ErrorCode::invalid_argument,
             "moved input refused");
    auto moved = std::move(result);
    check(!result.probabilities.valid() && !result.weights.valid() && !result.experts.valid() &&
              result.experts.size() == 0 && result.experts.expert_count() == 0 && device.resident_bytes() == 24,
          "aggregate move transfers all charges");
    rejected(device.download(result.experts), ErrorCode::invalid_argument, "moved IDs refused");
    result = take(device.route_device(moved_input, {1, moe::WeightPolicy::original_probability}));
    check(device.resident_bytes() == 40, "two independent device outputs");
    result = std::move(moved);
    check(device.resident_bytes() == 24 && !moved.experts.valid(), "aggregate move assignment refunds destination");
    auto ids = std::move(result.experts);
    check(!result.experts.valid() && result.experts.size() == 0 && result.experts.expert_count() == 0,
          "individual ID move empties metadata");
    result.experts = std::move(ids);
    moved_input = gpu::MetalVector{};
    check(device.resident_bytes() == 16, "output owns storage independently of logits");
    exact(take(device.download(result.probabilities)), expected.probabilities, "probability survives logits");
    exact_ids(take(device.download(result.experts)), expected.experts, "IDs survive logits");
    auto executor = std::move(device);
    check(!device.has_device_routing_kernel() && !device.has_qwen_routing_kernel() && device.resident_bytes() == 0,
          "moved executor capability metadata");
    rejected(device.route_device(result.probabilities, {1, moe::WeightPolicy::original_probability}),
             ErrorCode::invalid_argument,
             "moved executor generic");
    rejected(device.route_device(result.probabilities, gpu::detail::qwen_arm_routing(1)),
             ErrorCode::invalid_argument,
             "moved executor Qwen");
    rejected(device.download(result.experts), ErrorCode::invalid_argument, "moved executor ID download");
    exact_ids(take(executor.download(result.experts)), expected.experts, "executor move preserves context");
    {
        auto reroute = take(executor.route_device(result.probabilities, {1, moe::WeightPolicy::original_probability}));
    }
    auto replacement = take(gpu::MetalMatvec::create(library));
    replacement = std::move(executor);
    check(replacement.resident_bytes() == 16 && !executor.has_device_routing_kernel(), "executor move assignment");
    result = gpu::MetalDeviceRouting{};
    check(replacement.resident_bytes() == 0 && !replacement.failed(), "all moved charges released");
    gpu::MetalDeviceRouting survivor;
    {
        auto temporary = take(gpu::MetalMatvec::create(library));
        auto x = take(temporary.upload_vector(values));
        survivor = take(temporary.route_device(x, {1, moe::WeightPolicy::original_probability}));
    }
    check(survivor.probabilities.valid() && survivor.weights.valid() && survivor.experts.valid() &&
              survivor.experts.size() == 1 && survivor.experts.expert_count() == 2,
          "handles outlive executor");
    survivor = gpu::MetalDeviceRouting{};
    std::println("PASS input/output independence, move construction/assignment, context lifetime");
}
/** @brief 用公开设备算子产生数值故障，检查新路由拒绝坏状态且退款。
 * @param library 完整库，必须具备权重缩放。 */
void failed_state(const std::filesystem::path& library) {
    auto device = take(gpu::MetalMatvec::create(library));
    const std::array<float, 2> values{0, 1}, invalid_weights{-1, .5f};
    auto input = take(device.upload_vector(values));
    auto result = take(device.route_device(input, {1, moe::WeightPolicy::original_probability}));
    auto bad = take(device.upload_vector(invalid_weights));
    const auto base = device.resident_bytes();
    // 选中合法的第二项；设备必须同时发现未选中的负权重，并隔离提交后的上下文。
    rejected(device.scale_by_weight(input, bad, 1), ErrorCode::numerical, "submitted invalid weight");
    check(device.failed() && device.resident_bytes() == base, "failed command publishes no output");
    rejected(device.route_device(input, {1, moe::WeightPolicy::original_probability}),
             ErrorCode::invalid_argument,
             "generic failed state");
    rejected(
        device.route_device(input, gpu::detail::qwen_arm_routing(1)), ErrorCode::invalid_argument, "Qwen failed state");
    rejected(device.download(result.experts), ErrorCode::invalid_argument, "failed-state ID download");
    rejected(device.download(result.probabilities), ErrorCode::invalid_argument, "failed-state probability download");
    check(device.resident_bytes() == base && result.experts.valid(), "valid handle does not imply healthy context");
    result = gpu::MetalDeviceRouting{};
    bad = gpu::MetalVector{};
    input = gpu::MetalVector{};
    check(device.failed() && device.resident_bytes() == 0, "failed context still refunds all owners");
    std::println("PASS submitted numerical failure isolation, no later route/download, all charges refunded");
}
/** @brief 精简能力库：路由不依赖scale或packed，缺索引或Qwen算术必须前置拒绝。
 * @param library 夹具库。 @param reference_library 正常库，只为独立参考上下文使用。
 * @param index_present 是否保留索引验证；有索引夹具同时隐藏scale。 @param capture 可选采集。 */
void capability(const std::filesystem::path& library, const std::filesystem::path& reference_library,
                bool index_present, Capture& capture) {
    auto device = take(gpu::MetalMatvec::create(library));
    check(device.has_routing_kernel() == !index_present && device.has_device_routing_kernel() == index_present &&
              !device.has_packed_kernel() && !device.has_packed_ieee_kernel() && !device.has_device_expert_kernels() &&
              !device.has_qwen_routing_kernel() && device.qwen_routing_math_profile().empty(),
          "fixture capabilities: router/index without scale, or router/scale without index; no packed/Qwen");
    const Case c{"routing-only-independent-reference", {0, 1}, 1};
    auto input = take(device.upload_vector(c.logits));
    if (index_present) {
        auto reference = take(gpu::MetalMatvec::create(reference_library));
        check(reference.has_routing_kernel(), "full reference library supports legacy route");
        auto reference_input = take(reference.upload_vector(c.logits));
        for (auto policy : {Policy::original_probability, Policy::normalized_selected}) {
            Snapshot old;
            {
                auto legacy = take(reference.route(reference_input, {c.k, policy}));
                check(reference.resident_bytes() == 20, "independent legacy reference charges");
                old = snapshot(reference, legacy);
            }
            check(reference.resident_bytes() == 8 && device.resident_bytes() == 8,
                  "reference outputs released without changing fixture charges");
            {
                auto result = take(device.route_device(input, {c.k, policy}));
                check(result.probabilities.valid() && result.probabilities.size() == 2 && result.weights.valid() &&
                          result.weights.size() == 1 && result.experts.valid() && result.experts.size() == 1 &&
                          result.experts.expert_count() == 2 && device.resident_bytes() == 24,
                      "router/index without scale or packed produces all resident outputs");
                const auto current = snapshot(device, result);
                capture.record(c, policy, false, old, current, true);
                exact(current.probabilities, old.probabilities, "routing-only all probability bits");
                exact(current.weights, old.weights, "routing-only all weight bits");
                exact_ids(current.experts, old.experts, "routing-only all IDs");
                diagnose(current, 2, c.k, policy, false);
                check(device.resident_bytes() == 24 && reference.resident_bytes() == 8,
                      "independent diagnostics preserve both contexts' charges");
            }
            check(device.resident_bytes() == 8 && !device.failed() && reference.resident_bytes() == 8 &&
                      !reference.failed(),
                  "routing-only/reference output refund and health");
            exact(take(reference.download(reference_input)), c.logits, "reference input bits preserved");
        }
    } else {
        for (auto policy : {Policy::original_probability, Policy::normalized_selected}) {
            {
                auto old = take(device.route(input, {1, policy}));
                check(old.experts == std::vector<uint32_t>{1} && device.resident_bytes() == 20,
                      "no-index fixture legacy route works for both policies");
            }
            rejected(device.route_device(input, {1, policy}), ErrorCode::unsupported, "index validator absent");
            check(!device.failed() && device.resident_bytes() == 8, "no-index preflight no allocation or poison");
        }
        {
            auto retry = take(device.route(input, {1, moe::WeightPolicy::original_probability}));
        }
    }
    rejected(device.route_device(input, gpu::detail::qwen_arm_routing(1)),
             ErrorCode::unsupported,
             "no Qwen device fallback");
    rejected(device.route(input, gpu::detail::qwen_arm_routing(1)), ErrorCode::unsupported, "no Qwen legacy fallback");
    check(!device.failed() && device.resident_bytes() == 8, "missing Qwen preflight preserves state/charges");
    exact(take(device.download(input)), c.logits, "fixture input remains usable");
    input = gpu::MetalVector{};
    check(device.resident_bytes() == 0 && !device.failed(), "all capability fixture charges released");
    std::println("PASS capability fixture index_present={} scale_independent={} no packed/no Qwen fallback",
                 index_present,
                 index_present);
}
} // namespace
/** @brief 在库加载和设备创建前处理CLI；无隐式默认库。
 * @param argc 参数数。 @param argv LIB [NEW_CAPTURE [ROUTING_ONLY_LIB [NO_INDEX_LIB]]]，或--help。
 * @return 帮助和全部实际检查成功为0；无参、错误及检查失败为1。
 */
int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--help") {
            std::println("Usage: {} LIB [NEW_CAPTURE [ROUTING_ONLY_LIB [NO_INDEX_LIB]]]", argv[0]);
            std::println("GPU component checks; explicit diagnostic downloads only. NEW_CAPTURE must not exist.");
            require(std::fflush(stdout) == 0, ErrorCode::io, "help flush");
            return 0;
        }
        require(argc >= 2 && argc <= 5,
                ErrorCode::invalid_argument,
                "Expected LIB [NEW_CAPTURE [ROUTING_ONLY_LIB [NO_INDEX_LIB]]] or --help");
        for (int i = 1; i < argc; ++i) {
            require(argv[i][0] && !std::string_view(argv[i]).starts_with("--"),
                    ErrorCode::invalid_argument,
                    "Expected nonempty positional paths");
        }
        test::gpu_runtime_identity(KS_EXPECTED_LLVM_ROOT);
        Rounding rounding;
        rounding.set(FE_TONEAREST);
        Capture capture(argc >= 3 ? std::filesystem::path(argv[2]) : std::filesystem::path{});
        arithmetic(argv[1], capture);
        budgets(argv[1]);
        preflight(argv[1]);
        ownership(argv[1]);
        failed_state(argv[1]);
        if (argc >= 4) {
            capability(argv[3], argv[1], true, capture);
        }
        if (argc >= 5) {
            capability(argv[4], argv[1], false, capture);
        }
        std::println(
            "PASS device routing component; routing_only_checked={} no_index_checked={}", argc >= 4, argc >= 5);
        require(std::fflush(stdout) == 0, ErrorCode::io, "progress flush");
        capture.finish(argc >= 4, argc >= 5);
        return 0;
    }
    catch (const std::exception& error) {
        std::println(stderr, "{}", error.what());
        return 1;
    }
}
