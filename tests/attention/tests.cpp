/** @file tests.cpp @brief CPU 因果/GQA 注意力及滑窗状态边界测试。 */
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <limits>
#include <print>
#include <stdexcept>
#include <type_traits>
#include "kernstride/attention.hpp"
#include "kernstride/quant.hpp"

using namespace engine;
using namespace engine::cpu;
namespace {
/** @brief 已执行的断言数。 */
size_t assertions = 0;
/** @brief 累计检查，条件不满足时抛出异常。 @param value 条件。 @param label 失败说明。 */
void check(bool value, std::string_view label) {
    ++assertions;
    if (!value) {
        throw std::runtime_error(std::string(label));
    }
}
/** @brief 提取操作的成功值。 @tparam T 值类型。 @param r 结果。 @return 移出的值。 */
template <class T>
T must(Result<T> r) {
    if (!r) {
        throw std::runtime_error(r.error().message);
    }
    return std::move(*r);
}
/** @brief 检查无返回值操作是否成功。 @param r 结果。 */
void must(Result<void> r) {
    if (!r) {
        throw std::runtime_error(r.error().message);
    }
}
/** @brief 要求操作失败且错误码匹配。 @tparam T 结果类型。 @param r 结果。 @param code 期望错误码。 */
template <class T>
void rejected(Result<T> r, ErrorCode code) {
    check(!r, "Expected rejection");
    check(r.error().code == code, "Wrong rejection error code");
}
/** @brief 比较有限数值的绝对误差。 @param a 实际值。 @param b 参考值。 @param eps 绝对误差上限。 */
void near(float a, double b, double eps = 1e-6) {
    check(std::isfinite(a) && std::isfinite(b) && std::abs(double(a) - b) <= eps, "Attention numeric mismatch");
}
/** @brief 独立 F64 数学参考，直接按绝对位置枚举掩码并执行逐头 softmax。
 * @param in 注意力输入和掩码配置。 @return 按词元、查询头、通道排列的参考输出。 */
std::vector<double> oracle(const AttentionInput& in) {
    std::vector<double> out(in.queries.size());
    for (uint64_t token = 0; token < in.query_tokens; ++token) {
        for (uint64_t h = 0; h < in.query_heads; ++h) {
            std::vector<double> scores(static_cast<size_t>(in.key_tokens), -INFINITY);
            const auto pos = in.query_position + token, kv = h / (in.query_heads / in.kv_heads);
            double maximum = -INFINITY;
            for (uint64_t t = 0; t < in.key_tokens; ++t) {
                const auto kp = in.key_position + t;
                if (kp > pos || (in.window && pos - kp >= in.window)) {
                    continue;
                }
                double dot = 0;
                for (uint64_t d = 0; d < in.head_dim; ++d) {
                    dot += double(in.queries[(token * in.query_heads + h) * in.head_dim + d]) *
                           in.keys[(t * in.kv_heads + kv) * in.head_dim + d];
                }
                scores[t] = dot * in.scale;
                maximum = std::max(maximum, scores[t]);
            }
            double sum = 0;
            for (auto& s : scores) {
                s = std::exp(s - maximum);
                sum += s;
            }
            for (uint64_t d = 0; d < in.head_dim; ++d) {
                for (uint64_t t = 0; t < in.key_tokens; ++t) {
                    out[(token * in.query_heads + h) * in.head_dim + d] +=
                        (scores[t] / sum) * double(in.values[(t * in.kv_heads + kv) * in.head_dim + d]);
                }
            }
        }
    }
    return out;
}
/** @brief 验证手算的因果、GQA及滑窗边界。 */
void hand_cases() {
    std::array<float, 2> q{0, 0}, k{0, 0}, v{2, 6};
    AttentionInput in{q, k, v, 2, 2, 1, 1, 1, 0, 0, 0, 1, true};
    auto result = must(causal_gqa(in));
    near(result.values[0], 2, 0);
    near(result.values[1], 4, 0);
    near(result.probabilities[1], 0, 0);
    near(result.probabilities[2], .5, 0);
    const std::array<float, 1> q1{1};
    const std::array<float, 2> logs{0, float(std::log(3.))};
    in = {q1, logs, v, 1, 2, 1, 1, 1, 1, 0, 0, 1, true};
    result = must(causal_gqa(in));
    near(result.values[0], 5);
    near(result.probabilities[0], .25);
    std::array<float, 4> q4{}, k4{}, v4{1, 10, 3, 30};
    in = {q4, k4, v4, 1, 2, 4, 2, 1, 1, 0, 0, 1, true};
    result = must(causal_gqa(in));
    near(result.values[0], 2, 0);
    near(result.values[1], 2, 0);
    near(result.values[2], 20, 0);
    near(result.values[3], 20, 0);
    std::array<float, 4> vv{1, 2, 3, 4};
    in = {q4, k4, vv, 4, 4, 1, 1, 1, 0, 0, 2, 1, true};
    result = must(causal_gqa(in));
    for (size_t i = 0; i < 4; ++i) {
        near(result.values[i], i ? double(i) + .5 : 1, 0);
    }
    near(result.probabilities[12], 0, 0);
    near(result.probabilities[13], 0, 0);
    near(result.probabilities[14], .5, 0);
    near(result.probabilities[15], .5, 0);
    const std::array<float, 1> q0{0};
    const std::array<float, 4> absvals{1, 3, 5, 7};
    in = {q0, k4, absvals, 1, 4, 1, 1, 1, 42, 40, 2, 1, true};
    near(must(causal_gqa(in)).values[0], 4, 0);
    in.query_position = 39;
    rejected(causal_gqa(in), ErrorCode::numerical);
    in.query_position = 40;
    in.window = 0;
    near(must(causal_gqa(in)).values[0], 1, 0);
}
/** @brief 用固定伪随机输入对照独立F64数学参考。 */
void math_cases() {
    uint32_t random = 0x12345678;
    const auto fill = [&](size_t n) {
        std::vector<float> x(n);
        for (auto& f : x) {
            random = random * 1664525 + 1013904223;
            f = float(int((random >> 8) % 2049) - 1024) / 512;
        }
        return x;
    };
    for (uint64_t dim : {1, 3, 17}) {
        for (uint64_t heads : {2, 4, 8}) {
            for (uint64_t kv : {1, 2}) {
                for (uint64_t window : {0, 1, 3}) {
                    auto q = fill(5 * heads * dim), k = fill(9 * kv * dim), v = fill(9 * kv * dim);
                    AttentionInput in{q, k, v, 5, 9, heads, kv, dim, 2, 0, window, .375f, true};
                    auto got = must(causal_gqa(in));
                    auto ref = oracle(in);
                    for (size_t i = 0; i < ref.size(); ++i) {
                        near(got.values[i],
                             ref[i],
                             64 * std::numeric_limits<float>::epsilon() * (dim + 9) * (1 + std::abs(ref[i])));
                    }
                    for (uint64_t t = 0; t < 5; ++t) {
                        for (uint64_t h = 0; h < heads; ++h) {
                            double sum = 0;
                            for (uint64_t j = 0; j < 9; ++j) {
                                auto p = got.probabilities[(t * heads + h) * 9 + j];
                                check(p >= 0 && p <= 1, "Probability range");
                                sum += p;
                                if (j > t + 2 || (window && t + 2 - j >= window)) {
                                    near(p, 0, 0);
                                }
                            }
                            near(float(sum), 1, 4e-7);
                        }
                    }
                }
            }
        }
    }
}
/** @brief 验证形状、配置、容量及溢出的分类拒绝。 */
void invalid_inputs() {
    std::array<float, 1> z{0};
    AttentionInput in{z, z, z, 1, 1, 1, 1, 1, 0, 0, 0, 1, false};
    auto copy = in;
    copy.query_heads = 3;
    copy.kv_heads = 2;
    rejected(causal_gqa(copy), ErrorCode::invalid_argument);
    copy = in;
    copy.query_tokens = 0;
    rejected(causal_gqa(copy), ErrorCode::invalid_argument);
    copy = in;
    copy.scale = 0;
    rejected(causal_gqa(copy), ErrorCode::invalid_argument);
    copy = in;
    copy.query_tokens = 2;
    copy.query_position = UINT64_MAX;
    rejected(causal_gqa(copy), ErrorCode::overflow);
    const std::array<float, 2> bad{0, NAN};
    const std::array<float, 2> keys{0, 1};
    copy = in;
    copy.key_tokens = 2;
    copy.keys = bad;
    copy.values = keys;
    rejected(causal_gqa(copy), ErrorCode::numerical);
    const std::array<float, 1> huge{std::numeric_limits<float>::max()};
    copy = in;
    copy.queries = huge;
    copy.keys = huge;
    rejected(causal_gqa(copy), ErrorCode::numerical);
    rejected(AttentionCache::create({0, 1, 1, 3, 2, 1, KVStorage::f32, 1024}), ErrorCode::invalid_argument);
    rejected(AttentionCache::create({1, 1, 1, 0, 0, 1, KVStorage::f32, 1024}), ErrorCode::invalid_argument);
    rejected(AttentionCache::create({1, 1, 1, 3, 2, 1, KVStorage::f32, 1}), ErrorCode::resource_limit);
    rejected(AttentionCache::create({1, 1, 1, 3, 2, 1, KVStorage(99), 1024}), ErrorCode::unsupported);
    rejected(AttentionCache::create({UINT64_MAX, 1, 2, 3, 2, 1, KVStorage::f32, 1024}), ErrorCode::overflow);
}
/** @brief 比较环形缓存与连续历史注意力，并核对容量拒绝后的状态。 */
void ring_against_kernel() {
    const std::array<float, 12> q{1, 0, -1, 0, 1, .5f, 1, 1, 1, -1, 0, 1};
    for (uint64_t window : {0, 1, 3, 7}) {
        auto cache = must(AttentionCache::create({4, 2, 3, 32, window, .5f, KVStorage::f32, 65536}));
        std::vector<float> keys, values;
        for (uint64_t p = 0; p < 32; ++p) {
            std::array<float, 6> k{}, v{};
            for (size_t j = 0; j < 6; ++j) {
                k[j] = float(int((p + j) % 7) - 3) / 4;
                v[j] = float(p * 3 + j) / 16;
            }
            keys.insert(keys.end(), k.begin(), k.end());
            values.insert(values.end(), v.begin(), v.end());
            auto got = must(cache.append(q, k, v));
            AttentionInput in{q, keys, values, 1, p + 1, 4, 2, 3, p, 0, window, .5f, false};
            auto direct = must(causal_gqa(in));
            check(got.values == direct.values, "Ring attention matches contiguous causal kernel exactly");
            check(got.next_position == p + 1, "Append advances once");
            const auto snapshot = must(cache.snapshot());
            const auto count = window ? std::min(p + 1, window) : p + 1;
            check(snapshot.metadata.logical_start == p + 1 - count && snapshot.metadata.valid_tokens == count,
                  "Ring logical metadata");
            const auto& logical = std::get<std::vector<float>>(snapshot.keys);
            check(logical == std::vector<float>(keys.end() - static_cast<ptrdiff_t>(count * 6), keys.end()),
                  "Ring key order");
        }
        const auto state = must(cache.snapshot(KVOrder::physical));
        rejected(cache.append(q, std::array<float, 6>{}, std::array<float, 6>{}), ErrorCode::bounds);
        check(state == must(cache.snapshot(KVOrder::physical)), "Capacity rejection preserves physical state");
    }
}
/** @brief 验证BF16舍入、移动语义、失败隔离及reset清零。 */
void bf16_and_failure() {
    auto cache = must(AttentionCache::create({1, 1, 2, 8, 2, 1, KVStorage::bf16, 1024}));
    const std::array<float, 2> q{0, 0}, k{1, 1};
    const std::array<float, 2> value{std::bit_cast<float>(0x3f808000u), std::bit_cast<float>(0x3f818000u)};
    auto out = must(cache.append(q, k, value));
    near(out.values[0], 1, 0);
    near(out.values[1], bf16_to_f32(0x3f82), 0);
    check(std::get<std::vector<uint16_t>>(must(cache.snapshot()).values) == std::vector<uint16_t>{0x3f80, 0x3f82},
          "Actual BF16 payload");
    must(cache.append(q, k, value));
    const auto before = must(cache.snapshot(KVOrder::physical));
    rejected(cache.append(std::array<float, 1>{0}, k, value), ErrorCode::invalid_argument);
    rejected(cache.append(q, k, std::array<float, 2>{NAN, 0}), ErrorCode::numerical);
    rejected(cache.append(q, k, std::array<float, 2>{std::numeric_limits<float>::max(), 0}), ErrorCode::numerical);
    check(before == must(cache.snapshot(KVOrder::physical)), "Precommit BF16/shape failures preserve wrapped slot");
    auto f32 = must(AttentionCache::create({1, 1, 1, 8, 2, 1, KVStorage::f32, 1024}));
    const std::array<float, 1> zero{0}, one{1}, huge{std::numeric_limits<float>::max()};
    must(f32.append(zero, one, one));
    must(f32.append(zero, one, one));
    const auto old = must(f32.snapshot(KVOrder::physical));
    rejected(f32.append(huge, huge, one), ErrorCode::numerical);
    check(old == must(f32.snapshot(KVOrder::physical)), "QK overflow preserves ring");
    auto moved = std::move(cache);
    rejected(cache.append(q, k, value), ErrorCode::invalid_argument);
    rejected(cache.reset(), ErrorCode::invalid_argument);
    check(before == must(moved.snapshot(KVOrder::physical)), "Move retains cache");
    must(moved.reset());
    auto fresh = must(AttentionCache::create(moved.config()));
    check(must(moved.snapshot(KVOrder::physical)) == must(fresh.snapshot(KVOrder::physical)), "Reset zeroes all state");
}
/** @brief 验证4096词元中的滑窗边界、物理KV与reset重放。 */
void long_window() {
    auto cache = must(AttentionCache::create({2, 1, 2, 4096, 2048, .25f, KVStorage::bf16, 65536}));
    const std::array<float, 4> q{};
    std::vector<float> history;
    for (uint64_t p = 0; p < 4096; ++p) {
        const std::array<float, 2> k{float(p % 256) / 128, float(p % 127) / 64},
            v{float(p % 13) / 8, float((p * 3) % 17) / 8};
        history.insert(history.end(), v.begin(), v.end());
        const auto result = must(cache.append(q, k, v));
        check(result.next_position == p + 1, "4096 position progression");
        if (p + 1 == 2047 || p + 1 == 2048 || p + 1 == 2049 || p + 1 == 4095 || p + 1 == 4096) {
            const auto snapshot = must(cache.snapshot());
            const auto count = std::min<uint64_t>(p + 1, 2048), start = p + 1 - count;
            check(snapshot.metadata.logical_start == start && snapshot.metadata.valid_tokens == count &&
                      snapshot.metadata.physical_start == start % 2048,
                  "Long ring boundary metadata");
            const auto& actual = std::get<std::vector<uint16_t>>(snapshot.values);
            double average[2]{};
            for (uint64_t t = 0; t < count; ++t) {
                for (size_t d = 0; d < 2; ++d) {
                    const auto ref = history[(start + t) * 2 + d];
                    check(actual[t * 2 + d] == f32_to_bf16(ref), "Long BF16 retained row");
                    average[d] += ref / count;
                }
            }
            for (size_t h = 0; h < 2; ++h) {
                for (size_t d = 0; d < 2; ++d) {
                    near(result.values[h * 2 + d], average[d], 2e-5);
                }
            }
        }
    }
    const auto before = must(cache.snapshot(KVOrder::physical));
    rejected(cache.append(q, std::array<float, 2>{}, std::array<float, 2>{}), ErrorCode::bounds);
    check(before == must(cache.snapshot(KVOrder::physical)), "4097 refusal leaves state unchanged");
    must(cache.reset());
    auto fresh = must(AttentionCache::create(cache.config()));
    for (size_t p = 0; p < 7; ++p) {
        const std::array<float, 2> k{float(p), -float(p)}, v{float(p), float(p + 1)};
        check(must(cache.append(q, k, v)).values == must(fresh.append(q, k, v)).values, "Reset replay result");
    }
    check(must(cache.snapshot(KVOrder::physical)) == must(fresh.snapshot(KVOrder::physical)),
          "Reset replay physical KV");
}
} // namespace
/** @brief 运行CPU注意力和缓存回归。 @return 全部通过为0，任一检查失败为1。 */
int main() {
    static_assert(!std::is_copy_constructible_v<AttentionCache> &&
                  std::is_nothrow_move_constructible_v<AttentionCache>);
    size_t cases = 0;
    const auto run = [&](std::string_view name, auto fn) {
        fn();
        ++cases;
        std::println("PASS {}", name);
    };
    try {
        run("causal/GQA/window hand calculations", hand_cases);
        run("F64 independent mathematical checks", math_cases);
        run("typed input/config rejection", invalid_inputs);
        run("ring versus contiguous attention", ring_against_kernel);
        run("BF16/move/precommit failure", bf16_and_failure);
        run("2047/2048/2049/4095/4096/reset", long_window);
        std::println("PASS {} cases, {} assertions; attention/KV components only", cases, assertions);
        return 0;
    }
    catch (const std::exception& e) {
        std::println(stderr, "FAIL {}", e.what());
        return 1;
    }
}
