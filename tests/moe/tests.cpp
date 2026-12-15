/**
 * @file
 * @brief MoE 手算与外部固定参考验证，以及 LLVM 运行时绑定检查。
 */
#include <CommonCrypto/CommonDigest.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cxxabi.h>
#include <dlfcn.h>
#include <fstream>
#include <limits>
#include <print>
#include <stdexcept>
#include <string>
#include <system_error>
#include <unwind.h>
#include "../runtime_provider.hpp"
#include "kernstride/moe_routing.hpp"
#include "qwen_tie_383.hpp"

namespace {
static_assert(__cplusplus >= 202302L);
static_assert(_LIBCPP_VERSION >= 230000 && _LIBCPP_VERSION < 240000);
constexpr auto eps = 0x1p-23; ///< F32在1附近的相邻值间距。
size_t checks = 0;            ///< 已执行的断言数。
/** @brief 验证条件并累计检查数。 @param ok 条件。 @param message 错误说明。 */
void check(bool ok, const std::string& message) {
    ++checks;
    if (!ok) {
        throw std::runtime_error(message);
    }
}
/** @brief 检查旧路径的有限数值误差界。 @param actual 实际值。 @param expected 参考值。 @param tolerance 误差界。 @param
 * message 错误说明。 */
void near(float actual, double expected, double tolerance, const std::string& message) {
    check(std::isfinite(actual) && std::abs(double(actual) - expected) <= tolerance, message);
}
/** @brief 提取成功结果。 @tparam T 结果类型。 @param r 返回对象。 @return 成功值。 */
template <class T>
T take(engine::Result<T> r) {
    if (!r) {
        throw std::runtime_error(r.error().message);
    }
    return std::move(*r);
}

/**
 * @brief 验证当前测试使用的 C++ 标准库、异常和栈展开符号绑定到指定 LLVM。
 */
void runtime() {
    engine::test::verify_runtime_providers(MOE_LLVM_ROOT, stdout, "runtime ");
}

/**
 * @brief 覆盖手算路由、精确平局、归一化、极端有限值以及非法输入拒绝。
 * @param math 待测路由配置。
 */
void unit(engine::moe::RoutingMath math) {
    using namespace engine::moe;
    const auto route_profile = [math](std::span<const float> logits, size_t k) { return route(logits, k, math); };
    // 64 选 6 的均匀分布：原始概率总和为 6/64，不能误写成 1。
    const auto raw = take(route(std::array<float, 64>{}, 6, math, WeightPolicy::original_probability));
    check(raw.experts == std::vector<uint32_t>{0, 1, 2, 3, 4, 5}, "raw probability tie IDs");
    check(raw.weights == std::vector<float>(6, 1.f / 64), "Unnormalized selected weights retain probability mass");
    const std::array<float, 6> ones{1, 1, 1, 1, 1, 1};
    check(take(weighted_sum(ones, raw.weights, 1, WeightPolicy::original_probability))[0] == 6.f / 64,
          "raw aggregation must not renormalize");
    check(!weighted_sum(ones, raw.weights, 1), "Qwen default still rejects unnormalized weights");
    const auto single = take(route(std::array{0.f, 0.f}, 1, math, WeightPolicy::original_probability));
    check(single.weights == std::vector<float>{.5f}, "top-1 raw weight must not become one");
    check(!route(std::array{0.f}, 1, math, static_cast<WeightPolicy>(99)), "invalid routing policy");
    check(!route(std::array{0.f}, 1, math, WeightPolicy::normalized_selected, static_cast<ExpertOrder>(99)),
          "invalid expert order policy");
    check(!weighted_sum(std::array{1.f}, std::array{1.f}, 1, static_cast<WeightPolicy>(99)),
          "invalid aggregation policy");
    check(!weighted_sum(std::array{1.f, 1.f}, std::array{.75f, .75f}, 1, WeightPolicy::original_probability),
          "raw probability mass cannot exceed one");
    check(!weighted_sum(std::array{1.f}, std::array{-.1f}, 1, WeightPolicy::original_probability),
          "raw weights cannot be negative");
    const auto uniform = take(route_profile(std::array{0.f, 0.f, 0.f, 0.f}, 2));
    check(uniform.experts == std::vector<uint32_t>{0, 1}, "ties use increasing ID");
    check(uniform.weights == std::vector<float>{.5f, .5f}, "uniform selected weights");
    check(uniform.probabilities == std::vector<float>(4, .25f), "uniform probabilities");
    auto r = take(route_profile(std::array{0.f, float(std::log(2.)), float(std::log(3.))}, 2));
    check(r.experts == std::vector<uint32_t>{2, 1}, "known ordering");
    near(r.weights[0], .6, 2 * eps, "known 3/5 weight");
    near(r.weights[1], .4, 2 * eps, "known 2/5 weight");
    auto all = take(route_profile(std::array{0.f, 0.f}, 2));
    check(all.weights == all.probabilities, "all experts selected");
    auto extreme =
        take(route_profile(std::array{std::numeric_limits<float>::max(), -std::numeric_limits<float>::max()}, 1));
    check(extreme.experts[0] == 0 && extreme.weights[0] == 1.f && extreme.probabilities[1] == 0.f, "finite extremes");
    auto zero = take(route_profile(std::array{-0.f, 0.f}, 1));
    check(zero.experts[0] == 0, "signed zero tie");
    const std::array outputs{2.f, -4.f, 6.f, 8.f};
    check(take(weighted_sum(outputs, std::array{.25f, .75f}, 2)) == std::vector<float>{5.f, 5.f},
          "hand-calculated expert sum");
    check(take(gated_shared(std::array{2.f, -4.f}, 0)) == std::vector<float>{1.f, -2.f}, "gate zero is half");
    check(take(gated_shared(std::array{2.f, -4.f}, 1000)) == std::vector<float>{2.f, -4.f}, "saturated positive gate");
    check(take(gated_shared(std::array{2.f, -4.f}, -1000)) == std::vector<float>{0.f, -0.f}, "saturated negative gate");
    check(!route_profile({}, 1) && !route_profile(std::array{1.f}, 0) && !route_profile(std::array{1.f}, 2),
          "invalid routing dimensions");
    check(!route_profile(std::vector<float>(257), 8), "expert count outside profile");
    for (float bad : {std::numeric_limits<float>::quiet_NaN(),
                      std::numeric_limits<float>::infinity(),
                      -std::numeric_limits<float>::infinity()}) {
        check(!route_profile(std::array{0.f, bad}, 1), "non-finite routing rejected");
        check(!weighted_sum(std::array{bad}, std::array{1.f}, 1), "non-finite expert rejected");
        check(!weighted_sum(std::array{1.f}, std::array{bad}, 1), "non-finite weight rejected");
        check(!gated_shared(std::array{bad}, 0) && !gated_shared(std::array{1.f}, bad),
              "non-finite shared inputs rejected");
    }
    check(!weighted_sum(outputs, std::array{.25f, .5f}, 2), "unnormalized weights rejected");
    check(!weighted_sum(outputs, std::array{-.1f, 1.1f}, 2), "invalid weight range rejected");
    check(!weighted_sum(outputs, std::array{.5f, .5f}, 3), "shape mismatch rejected");
    check(!weighted_sum({}, {}, 0) && !gated_shared({}, 0), "empty dimensions rejected");
    check(!weighted_sum({}, std::array{.5f, .5f}, std::numeric_limits<size_t>::max()), "dimension overflow rejected");
}

/**
 * @brief 严格读取已提取的外部 MoE 二进制参考，不生成待测操作的期望值。
 */
struct Reader {
    std::ifstream file; ///< 已校验身份并用于顺序读取参考数据的二进制流。
    /** @brief 打开并验证完整夹具身份。 @param path 文件。 @param expected 固定 SHA-256。 */
    explicit Reader(const char* path,
                    std::string_view expected = "e367da3d3c299bd13fb23210ca49d1dcd465f0298dcd280520c4a589ce612f28") :
        file(path, std::ios::binary) {
        check(bool(file), "open reference fixture");
        const std::vector<char> raw((std::istreambuf_iterator<char>(file)), {});
        check(raw.size() < UINT32_MAX, "fixture size");
        std::array<unsigned char, CC_SHA256_DIGEST_LENGTH> digest{};
        CC_SHA256(raw.data(), static_cast<CC_LONG>(raw.size()), digest.data());
        constexpr std::string_view hex = "0123456789abcdef";
        std::string hash;
        for (auto value : digest) {
            hash += hex[value >> 4];
            hash += hex[value & 15];
        }
        check(hash == expected, "fixture SHA-256");
        file.clear();
        file.seekg(0);
    }
    /** @brief 读取一个小端整数。 @return 无符号值。 */
    uint32_t u32() {
        std::array<unsigned char, 4> b{};
        file.read(reinterpret_cast<char*>(b.data()), 4);
        check(bool(file), "truncated reference fixture");
        return uint32_t(b[0]) | (uint32_t(b[1]) << 8) | (uint32_t(b[2]) << 16) | (uint32_t(b[3]) << 24);
    }
    /** @brief 读取有限 F32 数组。 @param n 元素数。 @return 连续数组。 */
    std::vector<float> floats(size_t n) {
        std::vector<float> out(n);
        for (auto& v : out) {
            v = std::bit_cast<float>(u32());
            check(std::isfinite(v), "non-finite fixture");
        }
        return out;
    }
};

/**
 * @brief 对固定的 788 行真实路由记录逐项比较路由和专家聚合。
 * @param path 经外部提取器验证后生成的 MOEMAT01 参考文件。
 * @details 专家编号和顺序精确比较；F32 误差按各数值操作的规模界逐元素检查，
 * 并要求完整记录、有限值和文件末尾一致。
 */
void reference(const char* path) {
    using namespace engine::moe;
    Reader in(path);
    std::array<char, 8> magic{};
    in.file.read(magic.data(), magic.size());
    check(std::string_view(magic.data(), magic.size()) == "MOEMAT01", "fixture magic");
    const auto rows = in.u32();
    check(rows == 788, "expected all 8 cases, 40 layers, 788 token rows (last layer only final token)");
    double max_prob = 0, max_weight = 0, max_sum = 0, max_shared = 0, max_chained = 0;
    for (uint32_t row = 0; row < rows; ++row) {
        const auto label = " row=" + std::to_string(row);
        auto logits = in.floats(256), probabilities = in.floats(256);
        std::vector<uint32_t> ids(8);
        for (auto& id : ids) {
            id = in.u32();
        }
        auto weights = in.floats(8), down = in.floats(8 * 2048), routed = in.floats(2048), shared = in.floats(2048);
        const float gate = in.floats(1)[0], sigmoid = in.floats(1)[0];
        auto shared_gated = in.floats(2048);
        const auto arm = take(route(logits, 8, RoutingMath::arm_vector));
        check(arm.experts == ids, "ARM reference top8 IDs/order" + label);
        check(std::memcmp(arm.probabilities.data(), probabilities.data(), 256 * sizeof(float)) == 0,
              "ARM reference probabilities bitwise" + label);
        check(std::memcmp(arm.weights.data(), weights.data(), 8 * sizeof(float)) == 0,
              "ARM reference weights bitwise" + label);
        auto selection = take(route(logits, 8));
        check(selection.experts == ids, "reference top8 IDs/order" + label);
        for (size_t i = 0; i < 256; ++i) {
            near(selection.probabilities[i],
                 probabilities[i],
                 16 * eps * std::max(double(probabilities[i]), 1e-30),
                 "reference softmax" + label);
            max_prob = std::max(max_prob, std::abs(double(selection.probabilities[i]) - probabilities[i]));
        }
        for (size_t i = 0; i < 8; ++i) {
            near(selection.weights[i], weights[i], 36 * eps * weights[i], "reference normalized weights" + label);
            max_weight = std::max(max_weight, std::abs(double(selection.weights[i]) - weights[i]));
        }
        // Isolate aggregation from the preceding softmax rounding differences.
        const auto aggregate = take(weighted_sum(down, weights, 2048));
        const auto chained = take(weighted_sum(down, selection.weights, 2048));
        const auto gated = take(gated_shared(shared, gate));
        near(take(gated_shared(std::array{1.f}, gate))[0],
             sigmoid,
             8 * eps * std::max(double(sigmoid), 1e-30),
             "reference sigmoid" + label);
        for (size_t d = 0; d < 2048; ++d) {
            double magnitude = 0;
            for (size_t e = 0; e < 8; ++e) {
                magnitude += std::abs(double(weights[e]) * down[e * 2048 + d]);
            }
            near(aggregate[d], routed[d], 24 * eps * magnitude, "reference weighted sum" + label);
            near(chained[d], routed[d], 64 * eps * magnitude, "reference routing then aggregation" + label);
            max_chained = std::max(max_chained, std::abs(double(chained[d]) - routed[d]));
            near(gated[d],
                 shared_gated[d],
                 12 * eps * std::max(std::abs(double(shared_gated[d])), 1e-30),
                 "reference shared gate" + label);
            max_sum = std::max(max_sum, std::abs(double(aggregate[d]) - routed[d]));
            max_shared = std::max(max_shared, std::abs(double(gated[d]) - shared_gated[d]));
        }
    }
    check(in.file.peek() == std::char_traits<char>::eof(), "trailing fixture bytes");
    std::println("ARM routing: 788 rows, 208032 F32 probabilities/weights and 6304 IDs bitwise exact");
    std::println("Qwen component rows={} max_abs softmax={} weight={} aggregation={} shared_gate={} chained={}",
                 rows,
                 max_prob,
                 max_weight,
                 max_sum,
                 max_shared,
                 max_chained);
}
/** @brief 比较包含标量尾部、极值、平局、top-1/top-all 的独立路由图。 @param path 固定夹具。 */
void routing_reference(const char* path) {
    Reader in(path, "6ee747bb562f2ed2863b06431393a1e24b5b3d293f16979ee8f3a93034b33ac0");
    std::array<char, 8> magic{};
    in.file.read(magic.data(), magic.size());
    check(std::string_view(magic.data(), magic.size()) == "ROUTE001" && in.u32() == 104, "router fixture header");
    size_t values = 0, indices = 0, tied_cases = 0, differing_ids = 0;
    for (size_t row = 0; row < 104; ++row) {
        const auto n = in.u32(), k = in.u32();
        check(n >= 1 && n <= 256 && k >= 1 && k <= n, "router fixture shape");
        const auto logits = in.floats(n), probabilities = in.floats(n);
        std::vector<uint32_t> ids(k);
        for (auto& id : ids) {
            id = in.u32();
        }
        const auto weights = in.floats(k);
        const auto actual = take(engine::moe::route(logits, k, engine::moe::RoutingMath::arm_vector));
        const auto reference_order = take(engine::moe::route(logits,
                                                             k,
                                                             engine::moe::RoutingMath::arm_vector,
                                                             engine::moe::WeightPolicy::normalized_selected,
                                                             engine::moe::ExpertOrder::llvm23_reference_argsort));
        check(reference_order.experts == ids, "reference full argsort IDs/order case=" + std::to_string(row));
        check(std::memcmp(reference_order.probabilities.data(), probabilities.data(), n * sizeof(float)) == 0,
              "reference argsort probabilities unchanged");
        check(std::memcmp(reference_order.weights.data(), weights.data(), k * sizeof(float)) == 0,
              "reference argsort selected weights exact");
        const auto label = " case=" + std::to_string(row);
        std::vector<uint32_t> sorted = actual.experts;
        std::sort(sorted.begin(), sorted.end());
        check(std::adjacent_find(sorted.begin(), sorted.end()) == sorted.end(), "router duplicate IDs" + label);
        size_t differing = 0;
        for (size_t j = 0; j < k; ++j) {
            check(actual.experts[j] < n && ids[j] < n, "router ID range" + label);
            check(std::bit_cast<uint32_t>(probabilities[actual.experts[j]]) ==
                      std::bit_cast<uint32_t>(probabilities[ids[j]]),
                  "router non-tied reference ID mismatch" + label);
            if (j && actual.probabilities[actual.experts[j - 1]] == actual.probabilities[actual.experts[j]]) {
                check(actual.experts[j - 1] < actual.experts[j], "router deterministic tied order" + label);
            }
            differing += actual.experts[j] != ids[j];
        }
        const auto last = actual.experts.back();
        for (uint32_t id = 0; id < last; ++id) {
            if (actual.probabilities[id] == actual.probabilities[last]) {
                check(std::binary_search(sorted.begin(), sorted.end(), id),
                      "router tied cutoff uses lower IDs" + label);
            }
        }
        if (differing) {
            ++tied_cases;
            differing_ids += differing;
            std::print("Reference unstable tie{} n={} k={} IDs=", label, n, k);
            for (auto id : ids) {
                std::print("{},", id);
            }
            std::print(" own=");
            for (auto id : actual.experts) {
                std::print("{},", id);
            }
            std::println("");
        }
        check(std::memcmp(actual.probabilities.data(), probabilities.data(), n * 4) == 0,
              "router boundary probabilities" + label);
        check(std::memcmp(actual.weights.data(), weights.data(), k * 4) == 0, "router boundary weights" + label);
        values += n + k;
        indices += k;
    }
    check(in.file.peek() == std::char_traits<char>::eof(), "router trailing fixture bytes");
    std::println("104 routing boundary cases, {} F32 outputs bitwise exact; {} selected IDs, {} cases with {} "
                 "differing tied IDs",
                 values,
                 indices,
                 tied_cases,
                 differing_ids);
    std::println("LLVM23 reference argsort: all {} selected IDs and weights bitwise exact; deterministic generic "
                 "policy retained",
                 indices);
}

/** @brief 真实383/15平局必须复现参考顺序，且只改顺序即可解释聚合坐标差异。 */
void qwen_tie_regression() {
    using namespace engine::moe;
    const auto floats = []<size_t N>(const std::array<uint32_t, N>& bits) {
        std::array<float, N> result{};
        for (size_t i = 0; i < N; ++i) {
            result[i] = std::bit_cast<float>(bits[i]);
        }
        return result;
    };
    const auto logits = floats(qwen_tie_383::logits_bits);
    const auto probabilities = floats(qwen_tie_383::probability_bits);
    const auto weights = floats(qwen_tie_383::weight_bits);
    const auto scalar = floats(qwen_tie_383::expert_scalar_bits);
    const auto reference = take(route(
        logits, 8, RoutingMath::arm_vector, WeightPolicy::normalized_selected, ExpertOrder::llvm23_reference_argsort));
    const auto stable = take(route(logits, 8, RoutingMath::arm_vector));
    check(std::ranges::equal(reference.experts, qwen_tie_383::reference_ids), "Qwen383/15 reference argsort IDs");
    check(stable.experts[6] == 180 && stable.experts[7] == 223, "generic deterministic ID order remains");
    check(logits[180] == logits[223] && probabilities[180] == probabilities[223],
          "real tie is exact at logits and probabilities");
    check(std::memcmp(reference.probabilities.data(), probabilities.data(), sizeof(probabilities)) == 0 &&
              std::memcmp(stable.probabilities.data(), probabilities.data(), sizeof(probabilities)) == 0,
          "real complete router probabilities unchanged");
    check(std::memcmp(reference.weights.data(), weights.data(), sizeof(weights)) == 0,
          "real selected normalized weights exact");
    const auto corrected = take(weighted_sum(scalar, reference.weights, 1));
    std::array<float, 8> old_scalar{};
    for (size_t i = 0; i < 8; ++i) {
        const auto it = std::ranges::find(qwen_tie_383::reference_ids, stable.experts[i]);
        check(it != qwen_tie_383::reference_ids.end(), "real reference/stable expert sets equal");
        old_scalar[i] = scalar[static_cast<size_t>(it - qwen_tie_383::reference_ids.begin())];
    }
    const auto legacy = take(weighted_sum(old_scalar, stable.weights, 1));
    check(std::bit_cast<uint32_t>(corrected[0]) == qwen_tie_383::expected_scalar_bits[0],
          "real expert scalar aggregation matches reference");
    check(std::bit_cast<uint32_t>(legacy[0]) != qwen_tie_383::expected_scalar_bits[0],
          "real aggregation is order sensitive");
    std::println(
        "PASS Qwen383/15 real tie, unchanged complete probabilities, reference IDs and order-sensitive expert sum");
}
} // namespace
/** @brief 执行手算和可选独立参考检查。 @param argc 参数数。 @param argv 夹具选择。 @return 状态。 */
int main(int argc, char** argv) {
    try {
        check(argc <= 2 || (argc == 3 && std::string_view(argv[1]) == "--router-fixture"),
              "Usage: moe-tests [reference-fixture | --router-fixture fixture]");
        runtime();
        unit(engine::moe::RoutingMath::stable);
        unit(engine::moe::RoutingMath::arm_vector);
        qwen_tie_regression();
        check(!engine::moe::route(std::array{0.f}, 1, static_cast<engine::moe::RoutingMath>(99)),
              "invalid routing enum");
        check(std::fesetround(FE_DOWNWARD) == 0, "set rounding");
        const bool rejected = !engine::moe::route(std::array{0.f}, 1, engine::moe::RoutingMath::arm_vector);
        check(std::fesetround(FE_TONEAREST) == 0, "restore rounding");
        check(rejected, "unsupported routing rounding");
        if (argc == 2) {
            reference(argv[1]);
        }
        if (argc == 3) {
            routing_reference(argv[2]);
        }
        std::println("PASS {} checks (MoE components only; not complete model inference)", checks);
        return 0;
    }
    catch (const std::exception& e) {
        std::println(stderr, "FAIL {}", e.what());
        return 1;
    }
}
