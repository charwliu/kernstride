/** @file
 * @brief 四路 SDK softmax 的掩码、极值、舍入环境及独立 PyTorch/F64 验证。 */
#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstdio>
#include <format>
#include <fstream>
#include <limits>
#include <print>
#include "kernstride/ops.hpp"
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#include <CommonCrypto/CommonDigest.h>

namespace {
using namespace engine;
using namespace engine::cpu;
/** @brief 检查断言。 @param ok 条件。 @param text 失败说明。 */
void check(bool ok, std::string_view text) {
    if (!ok) {
        throw std::runtime_error(std::string(text));
    }
}
/** @brief 提取结果。 @tparam T 结果类型。 @param x 结果。 @return 成功值。 */
template <class T>
T take(Result<T> x) {
    if (!x) {
        throw std::runtime_error(x.error().message);
    }
    return std::move(*x);
}
/** @brief 读取完整二进制数据。 @tparam T 元素类型。 @param file 输入。 @param n 数量。 @return 数据。 */
template <class T>
std::vector<T> read(std::ifstream& file, size_t n) {
    std::vector<T> out(n);
    file.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(n * sizeof(T)));
    return out;
}
/** @brief 验证输入错误、掩码语义及舍入环境。 */
void unit() {
    constexpr auto math = SoftmaxMath::four_lane_sdk_f32;
    check(!softmax({}, math), "empty softmax");
    check(!softmax(std::array{1.f}, static_cast<SoftmaxMath>(99)), "unknown math");
    for (float x : {NAN, INFINITY}) {
        check(!softmax(std::array{0.f, x}, math), "invalid input");
    }
    check(!softmax(std::array{-INFINITY, -INFINITY}, math), "all masked");
    const auto extreme = take(
        softmax(std::array{std::numeric_limits<float>::max(), -std::numeric_limits<float>::max(), -INFINITY}, math));
    check(extreme == std::vector<float>({1, 0, 0}), "extreme finite range and mask");
    for (size_t n : {1, 2, 3, 4, 5, 7, 8, 9, 31, 32, 33, 127, 128, 129, 4096}) {
        std::vector<float> row(n, -INFINITY);
        row[n / 2] = 0;
        const auto actual = take(softmax(row, math));
        for (size_t i = 0; i < n; ++i) {
            check(actual[i] == (i == n / 2 ? 1 : 0), "one unmasked probability");
        }
    }
    check(std::fesetround(FE_DOWNWARD) == 0, "set rounding");
    const auto rejected = softmax(std::array{0.f, 1.f}, math);
    check(std::fesetround(FE_TONEAREST) == 0, "restore rounding");
    check(!rejected && rejected.error().code == ErrorCode::unsupported, "unsupported rounding rejected");
}
/** @brief 完整哈希绑定的外部参考与独立 F64 数学比较。 @param path 夹具。 */
void reference(const char* path) {
    static_assert(std::endian::native == std::endian::little);
    std::ifstream file(path, std::ios::binary);
    file.exceptions(std::ios::badbit | std::ios::failbit);
    const std::vector<char> bytes((std::istreambuf_iterator<char>(file)), {});
    check(bytes.size() < UINT32_MAX, "fixture size");
    std::array<unsigned char, CC_SHA256_DIGEST_LENGTH> hash{};
    check(CC_SHA256(bytes.data(), static_cast<CC_LONG>(bytes.size()), hash.data()), "fixture hash");
    std::string digest;
    for (auto b : hash) {
        digest += std::format("{:02x}", b);
    }
    check(digest == "a2a9888168789816f5ba0750086cc273e3a9163a7fd6b2133c2e075ad65a4d29", "fixture SHA-256");
    file.clear();
    file.seekg(0);
    const auto magic = read<char>(file, 8);
    check(std::string_view(magic.data(), magic.size()) == "SFSDKF01", "fixture magic");
    check(read<uint32_t>(file, 1)[0] == 1045, "fixture cases");
    constexpr double epsilon = std::numeric_limits<float>::epsilon();
    constexpr double underflow = 4. * std::numeric_limits<float>::denorm_min();
    size_t values = 0, bit_exact = 0;
    double max_abs = 0, max_relative = 0;
    for (size_t c = 0; c < 1045; ++c) {
        const auto n = read<uint32_t>(file, 1)[0];
        check(n > 0 && n <= 65537, "fixture length");
        const auto x = read<float>(file, n), expected = read<float>(file, n);
        const auto actual = take(softmax(x, SoftmaxMath::four_lane_sdk_f32));
        double maximum = -INFINITY;
        for (float v : x) {
            check(!std::isnan(v) && v != INFINITY, "reference input");
            maximum = std::max(maximum, double(v));
        }
        check(std::isfinite(maximum), "reference has unmasked value");
        std::vector<double> ideal(n);
        double sum = 0;
        for (size_t i = 0; i < n; ++i) {
            ideal[i] = std::exp(double(x[i]) - maximum);
            sum += ideal[i];
        }
        // 原始分数的 F64 理想值还须计入 F32 减最大值的扰动。
        // 分子与归一化分母的指数扰动共同给出 exp(2*delta) 的相对因子。
        double maximum_shift_error = 0;
        for (size_t i = 0; i < n; ++i) {
            if (ideal[i] > 0) {
                const float shifted = x[i] - static_cast<float>(maximum);
                check(std::isfinite(shifted), "finite ideal exponent has finite F32 shift");
                maximum_shift_error =
                    std::max(maximum_shift_error, std::abs(double(shifted) - (double(x[i]) - maximum)));
            }
        }
        // 宽度相关预算只用于组件数学核查，不作为整模型门限。
        const double operations = std::ceil(double(n) / 4) + 8;
        const double reduction_relative = 2 * operations * epsilon / (1 - operations * epsilon);
        const double mathematical_relative =
            std::expm1(2 * maximum_shift_error) + reduction_relative * std::exp(2 * maximum_shift_error);
        for (size_t i = 0; i < n; ++i) {
            check(std::isfinite(expected[i]) && expected[i] >= 0 && expected[i] <= 1, "reference probability");
            const double error = std::abs(double(actual[i]) - expected[i]);
            const double bound = 8 * epsilon * expected[i] + underflow;
            if (error > bound) {
                throw std::runtime_error(
                    std::format("softmax case {} n={} i={} actual={} reference={} error={} bound={}",
                                c,
                                n,
                                i,
                                actual[i],
                                expected[i],
                                error,
                                bound));
            }
            const double probability = ideal[i] / sum;
            check(std::abs(double(actual[i]) - probability) <= mathematical_relative * probability + underflow,
                  "independent F64 mathematical check");
            check(x[i] != -INFINITY || actual[i] == 0, "masked probability remains zero");
            max_abs = std::max(max_abs, error);
            if (expected[i] >= std::numeric_limits<float>::min()) {
                max_relative = std::max(max_relative, error / expected[i]);
            }
            bit_exact += std::bit_cast<uint32_t>(actual[i]) == std::bit_cast<uint32_t>(expected[i]);
        }
        values += n;
    }
    check(file.peek() == std::char_traits<char>::eof() && values == 1585614, "complete fixture");
    std::println(
        "PASS softmax 1045 cases / {} values, reference bound 8eps*p+4denorm; bit exact={} max_abs={} max_relative={}",
        values,
        bit_exact,
        max_abs,
        max_relative);
}
} // namespace
/** @brief 单元与可选外部夹具。 @param argc 参数数。 @param argv 可选夹具。 @return 成功为零。 */
int main(int argc, char** argv) {
    try {
        check(argc == 1 || argc == 2, "optional reference fixture");
        unit();
        if (argc == 2) {
            reference(argv[1]);
        }
        std::println("PASS softmax mask/range/rounding checks");
        return 0;
    }
    catch (const std::exception& error) {
        std::println(stderr, "{}", error.what());
        return 1;
    }
}
