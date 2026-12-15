/**
 * @file
 * @brief 递归算子的手算、状态续接、非法输入及独立外部核参考测试。
 */
#include <CommonCrypto/CommonDigest.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <print>
#include <stdexcept>
#include <string>
#include "kernstride/gated_delta.hpp"
using namespace engine::cpu;
namespace {
/** @brief 检查测试条件。 @param ok 条件值。 @param message 失败原因。 */
void check(bool ok, const char* message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}
/** @brief 提取成功结果。 @tparam T 成功值类型。 @param r 待检查的结果。 @return 成功值。 */
template <class T>
T take(engine::Result<T> r) {
    if (!r) {
        throw std::runtime_error(r.error().message);
    }
    return std::move(*r);
}
/** @brief 检查逐元素数值界。 @param a 实测值。 @param b 期望值。 @param tolerance 绝对误差上限。 */
void near(float a, double b, double tolerance) {
    check(std::isfinite(a) && std::abs(double(a) - b) <= tolerance, "Numerical mismatch");
}
/** @brief 用非对称状态和不同头构造可以逐项手算的例子。 */
void unit() {
    auto c = take(causal_conv1d(std::array{1.f, 10.f, 2.f, 20.f, 3.f, 30.f, 4.f, 40.f},
                                std::array{1.f, 2.f, 3.f, 4.f, -1.f, 0.f, 1.f, 2.f},
                                std::array<float, 6>{},
                                4,
                                2,
                                4));
    check(c.raw == std::vector<float>{4, 20, 11, 50, 20, 80, 30, 100}, "Causal convolution ordering");
    check(c.history == std::vector<float>{2, 3, 4, 20, 30, 40}, "Convolution history channel/time axes");
    auto one = take(causal_conv1d(std::array{2.f, -3.f}, std::array{.5f, 2.f}, {}, 1, 2, 1));
    check(one.raw == std::vector<float>{1, -6} && one.history.empty(), "Kernel width one");
    auto first = take(causal_conv1d(std::array{1.f, 10.f, 2.f, 20.f},
                                    std::array{1.f, 2.f, 3.f, 4.f, -1.f, 0.f, 1.f, 2.f},
                                    std::array<float, 6>{},
                                    2,
                                    2,
                                    4));
    auto next = take(causal_conv1d(
        std::array{3.f, 30.f, 4.f, 40.f}, std::array{1.f, 2.f, 3.f, 4.f, -1.f, 0.f, 1.f, 2.f}, first.history, 2, 2, 4));
    check(next.history == c.history && std::equal(next.raw.begin(), next.raw.end(), c.raw.begin() + 4),
          "Convolution split continuation");
    auto norm = take(gdn_l2_norm(std::array{3.f, 4.f, 0.f, 0.f}, 2, 1.f));
    near(norm[0], 3 / std::sqrt(26.), 1e-7);
    near(norm[1], 4 / std::sqrt(26.), 1e-7);
    check(norm[2] == 0 && norm[3] == 0, "Zero L2 vector");
    auto gates = take(delta_gates(std::array{0.f, 1000.f, -1000.f, 0.f},
                                  std::array{0.f, 1000.f, -1000.f, 0.f},
                                  std::array{0.f, 0.f},
                                  std::array{-1.f, -2.f}));
    near(gates.log_decay[0], -std::log(2.), 1e-7);
    check(gates.log_decay[1] == -2000 && gates.log_decay[2] == 0, "Stable softplus extremes");
    check(gates.beta == std::vector<float>{.5f, 1.f, 0.f, .5f}, "Stable sigmoid extremes");
    // 单头非对称状态，明确区分 S 的行列与更新前/后的输出。
    std::vector<float> state{1, 2, 3, 4};
    auto d = take(gated_delta({1, 1, 1, 2},
                              std::array{0.f, 1.f},
                              std::array{1.f, 0.f},
                              std::array{5.f, 6.f},
                              std::array{0.f},
                              std::array{.5f},
                              state));
    check(d.state == std::vector<float>{3, 2, 4.5f, 4} && state == std::vector<float>{1, 2, 3, 4},
          "Delta state orientation and input preservation");
    near(d.values[0], 2 / std::sqrt(2.), 2e-7);
    near(d.values[1], 4 / std::sqrt(2.), 4e-7);
    auto decay = take(gated_delta({1, 1, 1, 1},
                                  std::array{1.f},
                                  std::array{1.f},
                                  std::array{5.f},
                                  std::array{float(std::log(.5))},
                                  std::array{.5f},
                                  std::array{2.f}));
    near(decay.state[0], 3, 1e-6);
    near(decay.values[0], 3, 1e-6);
    auto tile = take(gated_delta({1, 2, 4, 2},
                                 std::array{1.f, 0.f, 0.f, 1.f},
                                 std::array{1.f, 0.f, 0.f, 1.f},
                                 std::array{1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f},
                                 std::array<float, 4>{},
                                 std::array{1.f, 1.f, 1.f, 1.f},
                                 std::array<float, 16>{}));
    check(tile.state == std::vector<float>{1, 0, 2, 0, 0, 3, 0, 4, 5, 0, 6, 0, 0, 7, 0, 8},
          "Value heads tile modulo key heads");
    const auto grouped = take(gated_delta({1, 2, 4, 1, true},
                                          std::array{1.f, 2.f},
                                          std::array{1.f, 1.f},
                                          std::array{1.f, 1.f, 1.f, 1.f},
                                          std::array<float, 4>{},
                                          std::array{1.f, 1.f, 1.f, 1.f},
                                          std::array<float, 4>{}));
    check(grouped.values == std::vector<float>{1, 1, 2, 2}, "MLX consecutive value heads share a key head");
    for (float bad : {std::numeric_limits<float>::quiet_NaN(),
                      std::numeric_limits<float>::infinity(),
                      -std::numeric_limits<float>::infinity()}) {
        check(!causal_conv1d(std::array{bad}, std::array{1.f}, {}, 1, 1, 1), "Invalid convolution data");
        check(!gdn_l2_norm(std::array{bad}, 1, 1e-6f), "Invalid norm data");
        check(!delta_gates(std::array{bad}, std::array{0.f}, std::array{0.f}, std::array{-1.f}), "Invalid gate data");
        check(!gated_delta({1, 1, 1, 1},
                           std::array{1.f},
                           std::array{1.f},
                           std::array{1.f},
                           std::array{0.f},
                           std::array{.5f},
                           std::array{bad}),
              "Invalid initial state");
    }
    check(!causal_conv1d({}, {}, {}, 0, 1, 4), "Zero convolution dimensions");
    check(!causal_conv1d({}, {}, {}, UINT64_MAX, 2, 4), "Convolution shape overflow");
    check(!causal_conv1d(std::array{1.f}, std::array{1.f}, {}, 1, 1, 4), "Convolution history mismatch");
    check(!gdn_l2_norm(std::array{1.f, 2.f, 3.f}, 2, 1e-6f) && !gdn_l2_norm(std::array{1.f}, 1, 0),
          "Norm shape and epsilon");
    check(!delta_gates(std::array{0.f}, std::array{0.f}, std::array{0.f}, std::array{1.f}),
          "Already transformed negative A required");
    check(!gated_delta({1, 2, 3, 1}, {}, {}, {}, {}, {}, {}), "Invalid head multiple");
    check(!gated_delta({UINT64_MAX, 1, 2, 2}, {}, {}, {}, {}, {}, {}), "Recurrent dimensions overflow");
    check(!gated_delta({1, 1, 1, 1},
                       std::array{1.f},
                       std::array{1.f},
                       std::array{1.f},
                       std::array{1.f},
                       std::array{.5f},
                       std::array{0.f}),
          "Positive decay log rejected");
    check(!gated_delta({1, 1, 1, 1},
                       std::array{1.f},
                       std::array{1.f},
                       std::array{1.f},
                       std::array{0.f},
                       std::array{1.1f},
                       std::array{0.f}),
          "Invalid beta rejected");
    const auto max = std::numeric_limits<float>::max();
    check(!causal_conv1d(std::array{max}, std::array{2.f}, {}, 1, 1, 1), "Convolution arithmetic overflow");
    check(!gdn_l2_norm(std::array{max}, 1, 1e-6f), "Norm arithmetic overflow");
    check(!gated_delta({1, 1, 1, 1},
                       std::array{max},
                       std::array{max},
                       std::array{max},
                       std::array{0.f},
                       std::array{1.f},
                       std::array{max}),
          "Recurrence arithmetic overflow");
}
/** @brief 按小端读取固定参考夹具。 */
struct Reader {
    std::ifstream file; ///< 输入流。
    /** @brief 打开夹具。 @param path 夹具路径。 */
    explicit Reader(const char* path) : file(path, std::ios::binary) {
        check(bool(file), "Missing reference");
    }
    /** @brief 读取小端整数。 @return 解码值，截断时失败。 */
    uint32_t u32() {
        std::array<unsigned char, 4> b{};
        file.read(reinterpret_cast<char*>(b.data()), 4);
        check(bool(file), "Truncated reference");
        return uint32_t(b[0]) | (uint32_t(b[1]) << 8) | (uint32_t(b[2]) << 16) | (uint32_t(b[3]) << 24);
    }
    /** @brief 读取有限 F32 数组。 @param n 元素数。 @return 数组。 */
    std::vector<float> floats(size_t n) {
        std::vector<float> v(n);
        for (auto& x : v) {
            x = std::bit_cast<float>(u32());
            check(std::isfinite(x), "Nonfinite reference");
        }
        return v;
    }
};
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
/** @brief 完整验证参考夹具的固定 SHA-256，禁止修改期望数组后继续通过测试。 @param path 夹具路径。 */
void verify_fixture(const char* path) {
    std::ifstream file(path, std::ios::binary);
    check(bool(file), "Reference fixture missing");
    CC_SHA256_CTX context;
    check(CC_SHA256_Init(&context) == 1, "SHA256 init");
    std::array<char, 65536> buffer{};
    while (file.read(buffer.data(), buffer.size()) || file.gcount()) {
        check(CC_SHA256_Update(&context, buffer.data(), static_cast<CC_LONG>(file.gcount())) == 1, "SHA256 update");
    }
    check(file.eof(), "Reference fixture read failed");
    std::array<unsigned char, CC_SHA256_DIGEST_LENGTH> hash{};
    check(CC_SHA256_Final(hash.data(), &context) == 1, "SHA256 final");
    constexpr char hex[] = "0123456789abcdef";
    std::string value;
    for (auto b : hash) {
        value += hex[b >> 4];
        value += hex[b & 15];
    }
    check(value == "628b46d6767f72627b6fac2bf0d79e873fd759ff288d39df5e989d0fbe22c1cb",
          "Reference fixture SHA-256 mismatch");
}
#pragma clang diagnostic pop
/** @brief 逐位比较浮点数组，包含符号零。 @param a 左数组。 @param b 右数组。 @return 位模式全部相同。 */
bool same_bits(std::span<const float> a, std::span<const float> b) {
    return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(), [](float x, float y) {
               return std::bit_cast<uint32_t>(x) == std::bit_cast<uint32_t>(y);
           });
}
/** @brief 比较固定外部 CPU 核的完整输出及状态。 @param path 已验证身份的夹具。 */
void reference(const char* path) {
    verify_fixture(path);
    Reader r(path);
    std::array<char, 8> magic{};
    r.file.read(magic.data(), 8);
    check(std::string_view(magic.data(), 8) == "GDNREF01" && r.u32() == 3, "Reference header");
    double max_state = 0, max_output = 0;
    size_t compared = 0;
    for (uint64_t tokens : {1u, 7u, 129u}) {
        check(r.u32() == tokens && r.u32() == 16 && r.u32() == 32 && r.u32() == 128, "Reference profile dimensions");
        const size_t qrow = 16 * 128, vrow = 32 * 128, sn = 32 * 128 * 128;
        auto q = r.floats(tokens * qrow), k = r.floats(tokens * qrow), v = r.floats(tokens * vrow),
             g = r.floats(tokens * 32), b = r.floats(tokens * 32), initial = r.floats(sn);
        auto expected = r.floats(tokens * vrow), expected_state = r.floats(sn);
        auto actual = take(gated_delta({tokens, 16, 32, 128}, q, k, v, g, b, initial));
        const auto fused = take(gated_delta({tokens, 16, 32, 128}, q, k, v, g, b, initial, DotReduction::arm_fma16));
        check(same_bits(fused.values, expected) && same_bits(fused.state, expected_state),
              "ARM dot/FMA state differs from external reference");
        for (size_t i = 0; i < expected.size(); ++i) {
            near(actual.values[i], expected[i], 32 * 0x1p-23 * std::max(1., std::abs(double(expected[i]))));
            max_output = std::max(max_output, std::abs(double(actual.values[i]) - expected[i]));
        }
        for (size_t i = 0; i < sn; ++i) {
            near(actual.state[i], expected_state[i], 32 * 0x1p-23 * std::max(1., std::abs(double(expected_state[i]))));
            max_state = std::max(max_state, std::abs(double(actual.state[i]) - expected_state[i]));
        }
        // 与自身逐词元续接必须逐位一致，检测批次边界和状态续接错误。
        std::vector<float> state = initial, seq, fused_state = initial, fused_seq;
        for (size_t t = 0; t < tokens; ++t) {
            auto step = take(gated_delta({1, 16, 32, 128},
                                         std::span(q).subspan(t * qrow, qrow),
                                         std::span(k).subspan(t * qrow, qrow),
                                         std::span(v).subspan(t * vrow, vrow),
                                         std::span(g).subspan(t * 32, 32),
                                         std::span(b).subspan(t * 32, 32),
                                         state));
            auto fused_step = take(gated_delta({1, 16, 32, 128},
                                               std::span(q).subspan(t * qrow, qrow),
                                               std::span(k).subspan(t * qrow, qrow),
                                               std::span(v).subspan(t * vrow, vrow),
                                               std::span(g).subspan(t * 32, 32),
                                               std::span(b).subspan(t * 32, 32),
                                               fused_state,
                                               DotReduction::arm_fma16));
            fused_state = std::move(fused_step.state);
            fused_seq.insert(fused_seq.end(), fused_step.values.begin(), fused_step.values.end());
            state = std::move(step.state);
            seq.insert(seq.end(), step.values.begin(), step.values.end());
        }
        check(state == actual.state && seq == actual.values, "Sequential and batched recurrence differ");
        check(same_bits(fused_state, fused.state) && same_bits(fused_seq, fused.values),
              "ARM profile sequential/batched recurrence differs");
        compared += expected.size() + sn;
    }
    check(r.file.peek() == std::char_traits<char>::eof(), "Trailing reference data");
    std::println("reference_values={} max_abs_output={} max_abs_state={} ARM dot/FMA output/state exact; "
                 "sequential/batched exact",
                 compared,
                 max_output,
                 max_state);
}
} // namespace
/** @brief 运行单元测试及可选外部参考比较。 @param argc 参数个数。 @param argv 可选夹具路径。 @return 成功为零。 */
int main(int argc, char** argv) {
    try {
        check(argc <= 2, "Usage: recurrent-tests [fixture]");
        unit();
        if (argc == 2) {
            reference(argv[1]);
        }
        std::println("PASS recurrent CPU components; full model not tested");
        return 0;
    }
    catch (const std::exception& e) {
        std::println(stderr, "{}", e.what());
        return 1;
    }
}
