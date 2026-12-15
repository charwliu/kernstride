/** @file
 * @brief 激活的有限值、分组边界、极值、无效配置及外部 CPU 全量对照。 */
#include <CommonCrypto/CommonDigest.h>
#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <print>
#include <stdexcept>
#include "kernstride/gated_delta.hpp"
namespace {
using namespace engine;
using namespace engine::cpu;
/** @brief 检查条件。 @param ok 条件。 @param text 失败说明。 */
void check(bool ok, const char* text) {
    if (!ok) {
        throw std::runtime_error(text);
    }
}
/** @brief 提取成功值。 @tparam T 数据类型。 @param r 结果。 @return 值。 */
template <class T>
T take(Result<T> r) {
    if (!r) {
        throw std::runtime_error(r.error().message);
    }
    return std::move(*r);
}
/** @brief 读取完整数组。 @tparam T 数据类型。 @param in 流。 @param n 元素数。 @return 数组。 */
template <class T>
std::vector<T> read(std::ifstream& in, size_t n) {
    std::vector<T> result(n);
    in.read(reinterpret_cast<char*>(result.data()), static_cast<std::streamsize>(n * sizeof(T)));
    check(bool(in), "Truncated fixture");
    return result;
}
/** @brief 验证边界和融合前后 API 的拒绝行为。 */
void unit() {
    constexpr auto mode = PointwiseMath::arm_vector;
    const std::array x{-std::numeric_limits<float>::max(), -0.f, 0.f, std::numeric_limits<float>::max()};
    const auto sig = take(activate(x, Activation::sigmoid, mode));
    check(sig[0] == 0 && sig[1] == .5f && sig[2] == .5f && sig[3] == 1, "Sigmoid extremes");
    const auto silu = take(activate(x, Activation::silu, mode));
    check(std::signbit(silu[0]) && silu[0] == 0 && std::signbit(silu[1]) && silu[3] == x[3],
          "SiLU finite extremes/signed zero");
    check(!activate({}, Activation::silu, mode), "Reject empty activation");
    check(!activate(x, static_cast<Activation>(99), mode), "Reject unknown operation");
    check(!activate(x, Activation::silu, static_cast<PointwiseMath>(99)), "Reject unknown math");
    for (float v : {NAN, INFINITY, -INFINITY}) {
        check(!activate(std::array{v}, Activation::silu, mode), "Reject nonfinite");
    }
    check(std::fesetround(FE_DOWNWARD) == 0, "Set rounding");
    const bool rejected = !activate(x, Activation::silu, mode);
    check(std::fesetround(FE_TONEAREST) == 0, "Restore rounding");
    check(rejected, "Reject unsupported rounding");
    check(!delta_gates(
              std::array{1.f}, std::array{1.f}, std::array{0.f}, std::array{-1.f}, static_cast<PointwiseMath>(99)),
          "Reject gate math");
    check(!causal_conv1d(std::array{1.f}, std::array{1.f}, {}, 1, 1, 1, static_cast<PointwiseMath>(99)),
          "Reject convolution math");
    // 每个词元通道行必须独立决定 SIMD 尾部，不能跨行拼成四元素组。
    const std::array input{-.1f, -.2f, -.3f, -.4f, -.5f, -.6f};
    const std::array kernel{1.f, 1.f, 1.f};
    const auto conv = take(causal_conv1d(input, kernel, {}, 2, 3, 1, mode));
    for (size_t t = 0; t < 2; ++t) {
        const auto expected = take(activate(std::span(input).subspan(t * 3, 3), Activation::silu, mode));
        for (size_t i = 0; i < 3; ++i) {
            check(std::bit_cast<uint32_t>(conv.activated[t * 3 + i]) == std::bit_cast<uint32_t>(expected[i]),
                  "Convolution row tail boundary");
        }
    }
}
/** @brief 核验固定参考哈希并逐位比较全部激活输出。 @param path 夹具路径。 */
void reference(const char* path) {
    static_assert(std::endian::native == std::endian::little);
    std::ifstream in(path, std::ios::binary);
    check(bool(in), "Missing fixture");
    const std::vector<char> raw((std::istreambuf_iterator<char>(in)), {});
    check(raw.size() < UINT32_MAX, "Fixture size");
    std::array<unsigned char, CC_SHA256_DIGEST_LENGTH> hash{};
    CC_SHA256(raw.data(), static_cast<CC_LONG>(raw.size()), hash.data());
    const std::string_view hex = "0123456789abcdef";
    std::string sha;
    for (auto b : hash) {
        sha += hex[b >> 4];
        sha += hex[b & 15];
    }
    check(sha == "2c939e2718ffc69d22fe5c3a7f0379a9fe265e11fc26c29f1fbfd84a574b260f", "Fixture SHA-256");
    in.clear();
    in.seekg(0);
    const auto magic = read<char>(in, 8);
    check(std::string(magic.begin(), magic.end()) == "PTWREF01", "Magic");
    check(read<uint32_t>(in, 1)[0] == 120, "Case count");
    size_t values = 0, mismatches = 0;
    std::array<size_t, 3> by_operation{};
    for (size_t c = 0; c < 120; ++c) {
        const auto h = read<uint32_t>(in, 2);
        check(h[0] > 0 && h[0] <= 65537 && h[1] < 8, "Fixture shape");
        const auto x = read<float>(in, h[0]);
        size_t op_index = 0;
        for (auto op : {Activation::sigmoid, Activation::silu, Activation::softplus}) {
            const auto expected = read<float>(in, h[0]), actual = take(activate(x, op, PointwiseMath::arm_vector));
            for (size_t i = 0; i < actual.size(); ++i) {
                check(std::isfinite(expected[i]), "Nonfinite reference");
                if (std::bit_cast<uint32_t>(actual[i]) != std::bit_cast<uint32_t>(expected[i])) {
                    if (mismatches < 10) {
                        std::println(stderr,
                                     "case={} n={} op={} i={} x={} actual={} expected={}",
                                     c,
                                     h[0],
                                     op_index,
                                     i,
                                     x[i],
                                     actual[i],
                                     expected[i]);
                    }
                    ++mismatches;
                    ++by_operation[op_index];
                }
                ++values;
            }
            ++op_index;
        }
    }
    check(in.peek() == std::char_traits<char>::eof(), "Trailing fixture bytes");
    std::println("pointwise_values={} bit_mismatches={} sigmoid={} silu={} softplus={}",
                 values,
                 mismatches,
                 by_operation[0],
                 by_operation[1],
                 by_operation[2]);
    check(mismatches == 0, "External activations differ");
}
} // namespace
/** @brief 执行测试。 @param argc 参数数。 @param argv 可选夹具。 @return 成功为零。 */
int main(int argc, char** argv) {
    try {
        check(argc <= 2, "Usage: pointwise-tests [fixture]");
        unit();
        if (argc == 2) {
            reference(argv[1]);
        }
        std::println("PASS pointwise");
    }
    catch (const std::exception& e) {
        std::println(stderr, "{}", e.what());
        return 1;
    }
}
