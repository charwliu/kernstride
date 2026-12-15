/** @file
 * @brief 分组 F32 RMS 的独立 Torch 参考、真实同输入与参数边界核查。 */
#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstdio>
#include <format>
#include <fstream>
#include <limits>
#include <print>
#include <stdexcept>
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#include <CommonCrypto/CommonDigest.h>
#include "kernstride/gated_delta.hpp"

namespace {
using namespace engine;
using namespace engine::cpu;
/** @brief 核查条件。 @param ok 条件。 @param message 失败说明。 */
void check(bool ok, std::string_view message) {
    if (!ok) {
        throw std::runtime_error(std::string(message));
    }
}
/** @brief 提取成功结果。 @tparam T 类型。 @param result 结果。 @return 值。 */
template <class T>
T take(Result<T> result) {
    if (!result) {
        throw std::runtime_error(result.error().message);
    }
    return std::move(*result);
}
/** @brief 完整读取二进制数据。 @tparam T 类型。 @param file 文件。 @param count 数量。 @return 数组。 */
template <class T>
std::vector<T> read(std::ifstream& file, size_t count) {
    std::vector<T> out(count);
    file.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(count * sizeof(T)));
    check(bool(file), "truncated RMS fixture");
    return out;
}
/** @brief 新配置的参数、溢出和舍入模式边界。 */
void unit() {
    constexpr auto math = RmsReduction::arm_cascade_f32;
    std::array x{1.f, 2.f, 3.f};
    check(!rms_norm({}, {}, 1e-6f, Gain::none, math), "empty input");
    check(!rms_norm(x, {}, 0, Gain::none, math), "invalid epsilon");
    check(!rms_norm(x, {}, 1e-6f, Gain::ordinary, math), "missing gain");
    check(!gdn_l2_norm(x, 3, 1e-6f, math), "cascade is not a GDN profile");
    const int rounding = std::fegetround();
    check(std::fesetround(FE_DOWNWARD) == 0, "set rounding");
    const auto rounded = rms_norm(x, {}, 1e-6f, Gain::none, math);
    check(std::fesetround(rounding) == 0, "restore rounding");
    check(!rounded && rounded.error().code == ErrorCode::unsupported, "reject unsupported rounding");
    x[0] = std::numeric_limits<float>::infinity();
    check(!rms_norm(x, {}, 1e-6f, Gain::none, math), "reject infinity");
    x[0] = std::numeric_limits<float>::max();
    check(!rms_norm(x, {}, 1e-6f, Gain::none, math), "reject square overflow");
    x.fill(1e19f);
    check(!rms_norm(x, {}, std::numeric_limits<float>::max(), Gain::none, math), "reject denominator overflow");
    std::vector<float> large(4096, 1e18f);
    check(!rms_norm(large, {}, 1e-6f, Gain::none, math), "reject sum overflow");
}
/** @brief 哈希绑定后逐位核对独立完整运算结果。 @param path 固定参考文件。 */
void reference(const char* path) {
    static_assert(std::endian::native == std::endian::little);
    std::ifstream file(path, std::ios::binary);
    check(bool(file), "missing RMS fixture");
    const std::vector<char> bytes((std::istreambuf_iterator<char>(file)), {});
    check(bytes.size() <= UINT32_MAX, "fixture hash limit");
    std::array<unsigned char, CC_SHA256_DIGEST_LENGTH> digest{};
    check(CC_SHA256(bytes.data(), static_cast<CC_LONG>(bytes.size()), digest.data()), "fixture hash failure");
    std::string hash;
    for (auto byte : digest) {
        hash += std::format("{:02x}", byte);
    }
    check(hash == "8f79397a2d3af879fcf12c6fc6d635b8aaabf66c964c4e86b00517bb67a51856", "RMS fixture identity");
    file.clear();
    file.seekg(0);
    const auto magic = read<char>(file, 8);
    check(std::string(magic.begin(), magic.end()) == "RMSCASC1", "RMS fixture magic");
    check(read<uint32_t>(file, 1)[0] == 460, "RMS fixture coverage");
    size_t count = 0;
    for (size_t c = 0; c < 460; ++c) {
        const auto header = read<uint32_t>(file, 2);
        const size_t n = header[0];
        check(n > 0 && n <= 65537 && header[1] <= 2, "RMS fixture shape");
        const auto epsilon = read<float>(file, 1)[0];
        const auto x = read<float>(file, n), weights = read<float>(file, header[1] ? n : 0),
                   expected = read<float>(file, n);
        const auto actual =
            take(rms_norm(x, weights, epsilon, static_cast<Gain>(header[1]), RmsReduction::arm_cascade_f32));
        for (size_t i = 0; i < n; ++i) {
            check(std::isfinite(expected[i]), "nonfinite RMS reference");
            if (std::bit_cast<uint32_t>(actual[i]) != std::bit_cast<uint32_t>(expected[i])) {
                throw std::runtime_error(
                    std::format("RMS case {} element {} differs: {} vs {}", c, i, actual[i], expected[i]));
            }
        }
        count += n;
    }
    check(file.peek() == std::char_traits<char>::eof() && count == 2153054, "RMS fixture complete coverage");
    std::println("PASS 460 independent RMS cases / {} values bit exact", count);
}
} // namespace
/** @brief 执行参数边界和可选外部参考。 @param argc 参数数。 @param argv 可选参考路径。 @return 成功为零。 */
int main(int argc, char** argv) {
    try {
        check(argc == 1 || argc == 2, "expected optional RMS fixture");
        unit();
        if (argc == 2) {
            reference(argv[1]);
        }
        std::println("PASS cascade RMS boundaries");
        return 0;
    }
    catch (const std::exception& error) {
        std::println(stderr, "{}", error.what());
        return 1;
    }
}
#pragma clang diagnostic pop
