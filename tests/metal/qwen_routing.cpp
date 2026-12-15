/** @file
 * @brief Qwen ARM向量softmax、LLVM23完整argsort和常驻权重串接验证。 */
#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <print>
#include <set>
#include "../../src/metal/tensor_dispatch_internal.hpp"
#include "kernstride/metal_matvec.hpp"
#include "runtime.hpp"

namespace {
using namespace engine;
/** @brief 提取结果。 @tparam T 类型。 @param r 结果。 @return 成功值。 */
template <class T>
T take(Result<T> r) {
    if (!r) {
        fail(r.error().code, r.error().message);
    }
    return std::move(*r);
}
/** @brief 检查条件。 @param ok 条件。 @param text 错误描述。 */
void check(bool ok, std::string_view text) {
    require(ok, ErrorCode::numerical, text);
}
/** @brief 原始位。 @param x F32。 @return 位。 */
uint32_t bits(float x) {
    return std::bit_cast<uint32_t>(x);
}
/** @brief 逐位检查。 @param a 实际。 @param b 参考。 @param label 标记。 */
void exact(std::span<const float> a, std::span<const float> b, std::string_view label) {
    check(a.size() == b.size(), "Qwen routing array size");
    for (size_t i = 0; i < a.size(); ++i) {
        require(bits(a[i]) == bits(b[i]),
                ErrorCode::numerical,
                std::format("{} index={} actual={:08x} expected={:08x}", label, i, bits(a[i]), bits(b[i])));
    }
}
/** @brief 检查拒绝分类。 @tparam T 类型。 @param r 结果。 @param code 分类。 */
template <class T>
void rejected(Result<T> r, ErrorCode code) {
    check(!r && r.error().code == code, "Qwen routing rejection code");
}
/** @brief 写完整数组。 @tparam T 类型。 @tparam N 长度。 @param file 文件。 @param values 数组。 */
template <class T, size_t N>
void write(std::ofstream& file, std::span<T, N> values) {
    if (file.is_open()) {
        file.write(reinterpret_cast<const char*>(values.data()), values.size_bytes());
    }
}
/** @brief 每个输入必须与Python计划独立重建一致。 */
struct Case {
    std::string label;
    std::vector<float> values;
    uint32_t k;
};
/** @brief 生成全部宽度及阈值对抗计划。 @return 完整计划。 */
std::vector<Case> plan() {
    std::vector<Case> out;
    const auto add = [&](std::string label, const std::vector<float>& v) {
        const auto n = static_cast<uint32_t>(v.size());
        for (auto k : std::set<uint32_t>{1, std::min(8u, n), n}) {
            out.push_back({label, v, k});
        }
    };
    for (uint32_t n = 1; n <= 256; ++n) {
        std::vector<float> v(n);
        for (uint32_t i = 0; i < n; ++i) {
            v[i] = float(int((i * 137 + n * 29) % 521) - 260) / 16;
        }
        add(std::format("all-width-{}", n), v);
    }
    for (uint32_t n : {1u,  2u,  3u,  4u,  5u,   7u,   8u,   9u,   22u,  23u,  24u,  25u,
                       26u, 63u, 64u, 65u, 126u, 127u, 128u, 129u, 130u, 254u, 255u, 256u}) {
        std::vector<float> v(n);
        for (uint32_t pattern = 0; pattern < 9; ++pattern) {
            std::vector<uint32_t> killer;
            const uint32_t even = n - n % 4;
            for (uint32_t i = 1; i <= even / 2; i += 2) {
                killer.push_back(i);
                killer.push_back(even / 2 + i);
            }
            for (uint32_t i = 2; i <= even; i += 2) {
                killer.push_back(i);
            }
            for (uint32_t i = even + 1; i <= n; ++i) {
                killer.push_back(i);
            }
            for (uint32_t i = 0; i < n; ++i) {
                switch (pattern) {
                case 0:
                    v[i] = 0;
                    break;
                case 1:
                    v[i] = float(int(i % 3) - 1);
                    break;
                case 2:
                    v[i] = float(i) / 16;
                    break;
                case 3:
                    v[i] = -float(i) / 16;
                    break;
                case 4:
                    v[i] = float(std::min(i, n - 1 - i)) / 16;
                    break;
                case 5:
                    v[i] = float(killer[i]) / 16;
                    break;
                case 6:
                    v[i] = i % 2 ? -0.f : 0.f;
                    break;
                case 7:
                    v[i] = std::bit_cast<float>(i % 4 == 0   ? 1u
                                                : i % 4 == 1 ? 0x80000001u
                                                : i % 4 == 2 ? 0x007fffffu
                                                             : 0x807fffffu);
                    break;
                default:
                    v[i] = float((i * 17) % 5) / 8;
                    break;
                }
            }
            add(std::format("boundary-{}-pattern-{}", n, pattern), v);
        }
        // 小值放在不同四项位置/标量尾项，包含F32差值负溢出和exp下溢边界。
        const std::array<float, 12> edge{0,
                                         -0.f,
                                         -80,
                                         -87.33654475f,
                                         -103,
                                         -103.972076416015625f,
                                         -104,
                                         -std::numeric_limits<float>::max(),
                                         std::numeric_limits<float>::max(),
                                         0x1p-149f,
                                         -0x1p-149f,
                                         -16};
        for (uint32_t shift = 0; shift < 4; ++shift) {
            for (uint32_t i = 0; i < n; ++i) {
                v[i] = edge[(i + shift) % edge.size()];
            }
            add(std::format("edge-{}-shift-{}", n, shift), v);
        }
        // 无巨大正最大值掩盖尾项指数边界。
        const std::array<float, 8> tail{0, -80, -87.33654475f, -103, -103.972076416015625f, -104, -16, -0.f};
        for (uint32_t i = 0; i < n; ++i) {
            v[i] = tail[i % tail.size()];
        }
        add(std::format("exp-tail-{}", n), v);
    }
    uint32_t state = 0x971d2ba3u;
    for (uint32_t iteration = 0; iteration < 96; ++iteration) {
        std::vector<float> v(1 + (iteration * 73) % 256);
        for (auto& value : v) {
            do {
                state = state * 1664525u + 1013904223u;
                value = std::bit_cast<float>(state);
            }
            while (!std::isfinite(value));
        }
        add(std::format("random-{}", iteration), v);
    }
    return out;
}
/** @brief 完整采集、CPU逐位对照和GPU权重串接；失败打印可复现输入。
 * @param library 新库。 @param folder 可选新采集目录。 */
void arithmetic(const std::filesystem::path& library, const std::filesystem::path& folder) {
    auto device = take(gpu::MetalMatvec::create(library));
    check(device.has_qwen_routing_kernel() &&
              device.qwen_routing_math_profile() == "msl400-qwen-arm-vector-llvm23-argsort-v1",
          "Qwen routing capability/profile");
    std::ofstream capture;
    if (!folder.empty()) {
        check(!std::filesystem::exists(folder) && std::filesystem::create_directory(folder),
              "Qwen routing capture must be new");
        capture.exceptions(std::ios::badbit | std::ios::failbit);
        capture.open(folder / "cases.bin", std::ios::binary);
        capture.write("QWROUT01", 8);
    }
    const auto cases = plan();
    size_t index = 0, tie_discriminators = 0;
    for (const auto& c : cases) {
        try {
            {
                auto reference = take(moe::route(c.values,
                                                 c.k,
                                                 moe::RoutingMath::arm_vector,
                                                 moe::WeightPolicy::normalized_selected,
                                                 moe::ExpertOrder::llvm23_reference_argsort));
                auto input = take(device.upload_vector(c.values));
                auto result = take(device.route(input, gpu::detail::qwen_arm_routing(c.k)));
                const auto p = take(device.download(result.probabilities)), w = take(device.download(result.weights));
                exact(p, reference.probabilities, "Qwen probability");
                exact(w, reference.weights, "Qwen weight");
                if (result.experts != reference.experts) {
                    std::println(stderr, "actual_ids={} expected_ids={}", result.experts, reference.experts);
                    fail(ErrorCode::numerical, "Qwen LLVM23 full argsort IDs mismatch");
                }
                auto id_order = take(moe::route(c.values,
                                                c.k,
                                                moe::RoutingMath::arm_vector,
                                                moe::WeightPolicy::normalized_selected,
                                                moe::ExpertOrder::probability_then_id));
                tie_discriminators += id_order.experts != reference.experts;
                check(device.resident_bytes() == 8 * c.values.size() + 4 * c.k, "Qwen routing persistent budget");
                const std::array<float, 17> scale_input{0,
                                                        -0.f,
                                                        0x1p-149f,
                                                        -0x1p-149f,
                                                        0x1p-126f,
                                                        -0x1p-126f,
                                                        1,
                                                        -1,
                                                        2,
                                                        -2,
                                                        .25f,
                                                        -.25f,
                                                        128,
                                                        -128,
                                                        .125f,
                                                        .5f,
                                                        4};
                const uint32_t selected = c.k - 1;
                auto data = take(device.upload_vector(scale_input));
                // 缩放直接读取route_qwen产生的常驻权重，下载值只供断言。
                auto scaled = take(device.scale_by_weight(data, result.weights, selected));
                const auto scaled_host = take(device.download(scaled));
                std::array<float, 17> expected{};
                for (size_t i = 0; i < expected.size(); ++i) {
                    expected[i] = scale_input[i] * reference.weights[selected];
                }
                exact(scaled_host, expected, "Qwen resident weight product");
                exact(take(device.download(input)), c.values, "Qwen input preserved");
                const std::array<uint32_t, 4> header{static_cast<uint32_t>(c.values.size()), c.k, selected, 17};
                write(capture, std::span(header));
                write(capture, std::span(c.values));
                write(capture, std::span(p));
                write(capture, std::span(w));
                write(capture, std::span(result.experts));
                write(capture, std::span(scale_input));
                write(capture, std::span(scaled_host));
            }
            check(!device.failed() && device.resident_bytes() == 0, "Qwen routing temporary charge leak");
        }
        catch (...) {
            std::println(stderr, "REPRO case={} label={} n={} k={} input_bits:", index, c.label, c.values.size(), c.k);
            for (auto value : c.values) {
                std::print(stderr, "{:08x} ", bits(value));
            }
            std::println(stderr, "");
            std::fflush(stderr);
            throw;
        }
        ++index;
    }
    check(tie_discriminators > 0, "Qwen cases must distinguish ID tie breaking");
    if (capture.is_open()) {
        capture.close();
        std::ofstream manifest(folder / "manifest.json");
        manifest.exceptions(std::ios::badbit | std::ios::failbit);
        manifest << json::dump(json::Value(json::Value::Object{
                        {"schema", json::Value("qwen-routing-capture-v1")},
                        {"profile", json::Value("msl400-qwen-arm-vector-llvm23-argsort-v1")},
                        {"cases", json::number(static_cast<uint64_t>(cases.size()))},
                        {"tie_discriminators", json::number(static_cast<uint64_t>(tie_discriminators))},
                        {"whole_model_acceptance", json::Value(false)},
                        {"performance_acceptance", json::Value(false)}}))
                 << '\n';
        manifest.close();
    }
    std::println("PASS Qwen routing cases={} tie_discriminators={} full CPU probability/weight bits and IDs",
                 cases.size(),
                 tie_discriminators);
}
/** @brief 提交前拒绝、预算边界、移动及旧库能力；不接受隐式旧路由回退。
 * @param library 新库。 @param old 可选旧ARM16库。 */
void controls(const std::filesystem::path& library, const std::filesystem::path& old) {
    auto device = take(gpu::MetalMatvec::create(library)), other = take(gpu::MetalMatvec::create(library));
    const std::array<float, 2> values{0, 1};
    auto x = take(device.upload_vector(values)), foreign = take(other.upload_vector(values));
    gpu::MetalVector empty;
    rejected(device.route(x, gpu::detail::qwen_arm_routing(0)), ErrorCode::invalid_argument);
    rejected(device.route(x, gpu::detail::qwen_arm_routing(3)), ErrorCode::invalid_argument);
    rejected(device.route(foreign, gpu::detail::qwen_arm_routing(1)), ErrorCode::invalid_argument);
    rejected(device.route(empty, gpu::detail::qwen_arm_routing(1)), ErrorCode::invalid_argument);
    auto wide = take(device.upload_vector(std::vector<float>(257)));
    rejected(device.route(wide, gpu::detail::qwen_arm_routing(1)), ErrorCode::invalid_argument);
    const auto charge = device.resident_bytes();
    for (int mode : {FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO}) {
        check(std::fesetround(mode) == 0, "Qwen rounding switch");
        auto r = device.route(x, gpu::detail::qwen_arm_routing(1));
        check(std::fesetround(FE_TONEAREST) == 0, "Qwen rounding restore");
        rejected(std::move(r), ErrorCode::unsupported);
    }
    check(!device.failed() && device.resident_bytes() == charge, "Qwen rejection changes charges");
    rejected(device.scale_by_weight(x, foreign, 0), ErrorCode::invalid_argument);
    rejected(device.scale_by_weight(foreign, x, 0), ErrorCode::invalid_argument);
    rejected(device.scale_by_weight(x, x, 2), ErrorCode::invalid_argument);
    auto moved = std::move(device);
    check(!device.has_qwen_routing_kernel() && device.qwen_routing_math_profile().empty(), "Qwen moved capability");
    rejected(device.route(x, gpu::detail::qwen_arm_routing(1)), ErrorCode::invalid_argument);
    (void)take(moved.route(x, gpu::detail::qwen_arm_routing(1)));
    const std::array<float, 8> eight{};
    auto eight_input = take(moved.upload_vector(eight));
    check(take(moved.route(eight_input, gpu::detail::qwen_arm_routing(8))).experts.size() == 8, "Qwen eight selected slots");
    for (uint64_t budget : {27u, 28u}) {
        auto tight = take(gpu::MetalMatvec::create(library, budget));
        auto input = take(tight.upload_vector(values));
        {
            auto r = tight.route(input, gpu::detail::qwen_arm_routing(1));
            if (budget == 27) {
                rejected(std::move(r), ErrorCode::resource_limit);
            } else {
                check(bool(r) && tight.resident_bytes() == 20, "Qwen exact success budget");
            }
        }
        check(!tight.failed() && tight.resident_bytes() == 8, "Qwen exact budget leak");
    }
    for (uint64_t budget : {23u, 24u}) {
        auto tight = take(gpu::MetalMatvec::create(library, budget));
        auto input = take(tight.upload_vector(values));
        const std::array<float, 1> half{.5f};
        auto weight = take(tight.upload_vector(half));
        {
            auto r = tight.scale_by_weight(input, weight, 0);
            if (budget == 23) {
                rejected(std::move(r), ErrorCode::resource_limit);
            } else {
                check(bool(r), "Qwen scale exact budget");
            }
        }
        check(!tight.failed() && tight.resident_bytes() == 12, "Qwen scale budget leak");
    }
    if (!old.empty()) {
        auto legacy = take(gpu::MetalMatvec::create(old));
        auto input = take(legacy.upload_vector(values));
        check(!legacy.has_qwen_routing_kernel() && legacy.qwen_routing_math_profile().empty(), "Qwen old capability");
        rejected(legacy.route(input, gpu::detail::qwen_arm_routing(1)), ErrorCode::unsupported);
        check(!legacy.failed() && legacy.resident_bytes() == 8, "Qwen old rejection state");
        (void)take(legacy.route(input, {1, moe::WeightPolicy::original_probability}));
    }
    std::println("PASS Qwen ownership/FE/move/default-topk/exact-budget/old-capability legacy_checked={}",
                 !old.empty());
}
} // namespace
/** @brief 运行Qwen路由小组件。 @param argc 参数数。 @param argv LIB [NEW_CAPTURE [OLD_LIB]]。 @return 成功0。 */
int main(int argc, char** argv) {
    try {
        check(argc >= 2 && argc <= 4, "Expected LIB [NEW_CAPTURE [OLD_LIB]]");
        arithmetic(argv[1], argc >= 3 ? std::filesystem::path(argv[2]) : std::filesystem::path{});
        controls(argv[1], argc >= 4 ? std::filesystem::path(argv[3]) : std::filesystem::path{});
        test::gpu_runtime_identity(KS_EXPECTED_LLVM_ROOT);
        return 0;
    }
    catch (const std::exception& e) {
        std::println(stderr, "{}", e.what());
        return 1;
    }
}
