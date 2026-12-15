/** @file
 * @brief F64 平方和与分步递归归一化的边界及外部参考测试。 */
#include <CommonCrypto/CommonDigest.h>
#include <array>
#include <bit>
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
/** @brief 检查测试条件。 @param ok 条件。 @param text 错误说明。 */
void check(bool ok, const char* text) {
    if (!ok) {
        throw std::runtime_error(text);
    }
}
/** @brief 提取成功结果。 @tparam T 成功值类型。 @param r 结果。 @return 值。 */
template <class T>
T take(Result<T> r) {
    if (!r) {
        throw std::runtime_error(r.error().message);
    }
    return std::move(*r);
}
/** @brief 读取固定数量元素。 @tparam T 元素类型。 @param in 流。 @param n 元素数。 @return 数组。 */
template <class T>
std::vector<T> read(std::ifstream& in, size_t n) {
    std::vector<T> result(n);
    in.read(reinterpret_cast<char*>(result.data()), static_cast<std::streamsize>(n * sizeof(T)));
    check(bool(in), "Truncated fixture");
    return result;
}
/** @brief 验证累加溢出差异、参数拒绝和分步公式边界。 */
void unit() {
    std::vector<float> x(2048, 1e18f);
    check(!rms_norm(x, {}, 1e-6f, Gain::none), "F32 accumulator overflow rejected");
    auto y = take(rms_norm(x, {}, 1e-6f, Gain::none, RmsReduction::f64_sum));
    for (float v : y) {
        check(std::abs(v - 1.f) < 2e-7f, "F64 sum avoids spurious accumulator overflow");
    }
    x[0] = std::numeric_limits<float>::max();
    check(!rms_norm(x, {}, 1e-6f, Gain::none, RmsReduction::f64_sum), "F32 square overflow remains rejected");
    std::array a{1.f, 2.f, 3.f};
    check(!rms_norm(a, {}, 1e-6f, static_cast<Gain>(99)), "Reject unknown gain");
    check(!rms_norm(a, {}, 1e-6f, Gain::none, static_cast<RmsReduction>(99)), "Reject unknown RMS reduction");
    check(!gdn_l2_norm(a, 3, 1e-6f, static_cast<RmsReduction>(99)), "Reject unknown GDN reduction");
    check(!gdn_l2_norm(a, 2, 1e-6f, RmsReduction::f64_sum), "Reject GDN partial head");
    check(!gdn_l2_norm(a, 3, 0.f, RmsReduction::f64_sum), "Reject zero epsilon");
    a.fill(0.f);
    y = take(gdn_l2_norm(a, 3, 1e-6f, RmsReduction::f64_sum));
    for (float v : y) {
        check(v == 0 && std::isfinite(v), "Zero vector");
    }
    a[0] = NAN;
    check(!gdn_l2_norm(a, 3, 1e-6f, RmsReduction::f64_sum), "Reject NaN");
    a.fill(1e19f);
    check(!rms_norm(a, {}, std::numeric_limits<float>::max(), Gain::none, RmsReduction::f64_sum),
          "Reject denominator overflow");
}
/** @brief 完整哈希核验后逐位比较固定外部 CPU 图。 @param path 夹具路径。 */
void reference(const char* path) {
    static_assert(std::endian::native == std::endian::little);
    std::ifstream in(path, std::ios::binary);
    check(bool(in), "Missing fixture");
    const std::vector<char> raw((std::istreambuf_iterator<char>(in)), {});
    check(raw.size() < UINT32_MAX, "Fixture too large");
    std::array<unsigned char, CC_SHA256_DIGEST_LENGTH> hash{};
    CC_SHA256(raw.data(), static_cast<CC_LONG>(raw.size()), hash.data());
    const std::string_view hex = "0123456789abcdef";
    std::string sha;
    for (auto b : hash) {
        sha += hex[b >> 4];
        sha += hex[b & 15];
    }
    check(sha == "ade4179874d3fd82e128d9f2d137ce7e76f3f8b1e0a71ec8252bd875d52fddfe", "Fixture SHA-256");
    in.clear();
    in.seekg(0);
    const auto magic = read<char>(in, 8);
    check(std::string(magic.begin(), magic.end()) == "RMSREF01", "Magic");
    check(read<uint32_t>(in, 1)[0] == 90, "Case count");
    size_t values = 0, mismatches = 0;
    float worst = 0;
    const std::array gains{Gain::none, Gain::ordinary, Gain::centered};
    for (size_t c = 0; c < 90; ++c) {
        const auto h = read<uint32_t>(in, 3);
        check(h[0] > 0 && h[0] <= 2048 && h[1] == 3 && h[2] < 3, "Fixture shape");
        const auto n = h[0];
        const auto eps = read<float>(in, 1)[0];
        const auto x = read<float>(in, n * h[1]), w = read<float>(in, n), rms = read<float>(in, n * h[1]),
                   l2 = read<float>(in, n * h[1]);
        std::vector<float> actual;
        for (size_t row = 0; row < h[1]; ++row) {
            auto y = take(rms_norm(std::span(x).subspan(row * n, n),
                                   h[2] ? std::span(w) : std::span<const float>{},
                                   eps,
                                   gains[h[2]],
                                   RmsReduction::f64_sum));
            actual.insert(actual.end(), y.begin(), y.end());
        }
        const auto normalized = take(gdn_l2_norm(x, n, eps, RmsReduction::f64_sum));
        for (size_t i = 0; i < actual.size(); ++i) {
            for (const auto pair : {std::pair{actual[i], rms[i]}, std::pair{normalized[i], l2[i]}}) {
                check(std::isfinite(pair.first) && std::isfinite(pair.second), "Nonfinite norm");
                worst = std::max(worst, std::abs(pair.first - pair.second));
                if (std::bit_cast<uint32_t>(pair.first) != std::bit_cast<uint32_t>(pair.second)) {
                    if (mismatches < 6) {
                        std::println(
                            stderr, "case={} n={} index={} actual={} expected={}", c, n, i, pair.first, pair.second);
                    }
                    ++mismatches;
                }
                ++values;
            }
        }
    }
    check(in.peek() == std::char_traits<char>::eof(), "Trailing fixture bytes");
    std::println("normalization_values={} bit_mismatches={} max_abs={}", values, mismatches, worst);
    check(mismatches == 0, "External norm differs");
}
} // namespace
/** @brief 运行归一化测试。 @param argc 参数数。 @param argv 可选参考路径。 @return 成功为零。 */
int main(int argc, char** argv) {
    try {
        check(argc <= 2, "Usage: norm-tests [fixture]");
        unit();
        if (argc == 2) {
            reference(argv[1]);
        }
        std::println("PASS RMS/GDN normalization");
    }
    catch (const std::exception& e) {
        std::println(stderr, "{}", e.what());
        return 1;
    }
}
