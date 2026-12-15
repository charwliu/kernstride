/** @file
 * @brief 独立 F32 RoPE 的完整相位、同输入旋转和范围拒绝核查。 */
#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <format>
#include <fstream>
#include <limits>
#include <print>
#include <stdexcept>
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#include <CommonCrypto/CommonDigest.h>
#include "../../src/cpu/rope_independent_internal.hpp"
#include "kernstride/ops.hpp"

namespace {
using namespace engine;
using namespace engine::cpu;
/** @brief 核查条件。 @param ok 条件。 @param message 失败说明。 */
void check(bool ok, std::string_view message) {
    if (!ok) {
        throw std::runtime_error(std::string(message));
    }
}
/** @brief 提取结果。 @tparam T 类型。 @param result 结果。 @return 值。 */
template <class T>
T take(Result<T> result) {
    if (!result) {
        throw std::runtime_error(result.error().message);
    }
    return std::move(*result);
}
/** @brief 完整读取。 @tparam T 类型。 @param file 流。 @param count 数量。 @return 数组。 */
template <class T>
std::vector<T> read(std::ifstream& file, size_t count) {
    std::vector<T> data(count);
    file.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(count * sizeof(T)));
    check(bool(file), "truncated independent RoPE fixture");
    return data;
}
/** @brief 检查 F32 参数拒绝、溢出和未旋转尾部。 */
void unit() {
    constexpr auto mode = RopeMath::independent_f32;
    const std::array x{1.f, 2.f, -0.f, 3.f};
    check(!rope_half_split(x, 1, 4, 3, 1, 10000, mode), "odd rotary width");
    check(!rope_half_split(x, 1, 4, 2, uint64_t(INT32_MAX) + 1, 10000, mode), "position overflow");
    check(!rope_half_split(x, 1, 4, 2, 1, 1e300, mode), "base F32 overflow");
    check(!rope_half_split(x, 1, 4, 2, 1, 1e-300, mode), "base F32 underflow");
    const auto y = take(rope_half_split(x, 1, 4, 2, 1, 10000, mode));
    check(std::memcmp(y.data() + 2, x.data() + 2, 2 * sizeof(float)) == 0, "unrotated tail bit preservation");
    const std::array extreme{1.f, std::numeric_limits<float>::infinity(), 0.f, 0.f};
    check(!rope_half_split(extreme, 1, 4, 2, 1, 10000, mode), "nonfinite input");
    check(!rope_half_split(
              std::vector<float>(128, 1.f), 1, 128, 128, INT32_MAX, std::numeric_limits<float>::denorm_min(), mode),
          "angle overflow");
    const int rounding = std::fegetround();
    check(std::fesetround(FE_UPWARD) == 0, "set rounding");
    const auto rejected = rope_half_split(x, 1, 4, 2, 1, 10000, mode);
    check(std::fesetround(rounding) == 0, "restore rounding");
    check(!rejected && rejected.error().code == ErrorCode::unsupported, "reject unsupported rounding");
}
/** @brief 比较完整 4096 相位和固定真实 Q/K。 @param path 独立参考二进制。 */
void reference(const char* path) {
    static_assert(std::endian::native == std::endian::little);
    std::ifstream file(path, std::ios::binary);
    check(bool(file), "missing independent RoPE fixture");
    const std::vector<char> data((std::istreambuf_iterator<char>(file)), {});
    std::array<unsigned char, CC_SHA256_DIGEST_LENGTH> digest{};
    check(data.size() <= UINT32_MAX && CC_SHA256(data.data(), static_cast<CC_LONG>(data.size()), digest.data()),
          "fixture hash failure");
    std::string hash;
    for (auto byte : digest) {
        hash += std::format("{:02x}", byte);
    }
    check(hash == "043cc953c80394dfe7542f463507b26e2f03d299eac81ab57629388898fc0ac3", "RoPE fixture identity");
    file.clear();
    file.seekg(0);
    const auto magic = read<char>(file, 8);
    check(std::string(magic.begin(), magic.end()) == "RPF32V01", "RoPE fixture magic");
    check(read<uint32_t>(file, 3) == std::vector<uint32_t>({64, 4096, 4272}), "RoPE fixture coverage");
    const auto frequencies = read<float>(file, 64);
    double cosine_max = 0, sine_max = 0, maximum = 0, actual_maximum = 0;
    constexpr double epsilon = std::numeric_limits<float>::epsilon();
    for (uint64_t pos = 0; pos < 4096; ++pos) {
        const auto angles = read<float>(file, 64), cosines = read<float>(file, 64), sines = read<float>(file, 64);
        for (uint64_t j = 0; j < 64; ++j) {
            const auto phase = detail::independent_rope_phase(j, 128, pos, 10000);
            check(std::bit_cast<uint32_t>(phase.frequency) == std::bit_cast<uint32_t>(frequencies[j]),
                  "F32 frequency differs");
            check(std::bit_cast<uint32_t>(phase.angle) == std::bit_cast<uint32_t>(angles[j]), "F32 angle differs");
            const double ce = std::abs(double(phase.cosine) - cosines[j]), se = std::abs(double(phase.sine) - sines[j]);
            check(ce <= 2 * epsilon && se <= 2 * epsilon,
                  "SDK trigonometric roundoff exceeds two epsilon absolute bound");
            cosine_max = std::max(cosine_max, ce);
            sine_max = std::max(sine_max, se);
        }
    }
    size_t values = 0;
    for (size_t c = 0; c < 4272; ++c) {
        const auto header = read<uint32_t>(file, 4);
        const auto theta = read<float>(file, 1)[0];
        const uint32_t heads = header[0], dim = header[1], rotary = header[2], pos = header[3];
        check((heads == 1 || heads == 10) && (dim == 128 || dim == 144) && rotary == 128 && pos < 4096 &&
                  theta == 10000,
              "case dimensions");
        const auto x = read<float>(file, heads * dim), expected = read<float>(file, heads * dim);
        const auto output = take(rope_half_split(x, heads, dim, rotary, pos, theta, RopeMath::independent_f32));
        for (size_t h = 0; h < heads; ++h) {
            for (size_t j = 0; j < dim; ++j) {
                const size_t index = h * dim + j;
                check(std::isfinite(expected[index]), "nonfinite RoPE reference");
                if (j >= rotary) {
                    check(std::bit_cast<uint32_t>(output[index]) == std::bit_cast<uint32_t>(expected[index]),
                          "tail bit mismatch");
                    continue;
                }
                const size_t pair = h * dim + (j + 64) % 128;
                // 两个相位各最多 2 epsilon，另计两个乘法和加法的舍入裕量。
                const double bound = 8 * epsilon * (std::abs(double(x[index])) + std::abs(double(x[pair])));
                const double difference = std::abs(double(output[index]) - expected[index]);
                if (difference > bound) {
                    throw std::runtime_error(
                        std::format("RoPE case {} element {} differs by {} bound {}", c, index, difference, bound));
                }
                maximum = std::max(maximum, difference);
                if (c >= 4272 - 24) {
                    actual_maximum = std::max(actual_maximum, difference);
                }
            }
        }
        values += output.size();
    }
    check(file.peek() == std::char_traits<char>::eof() && values == 668704, "complete RoPE fixture");
    std::println("PASS independent RoPE phases=262144 cos_max={} sin_max={} outputs={} max_error={} actual_max={}",
                 cosine_max,
                 sine_max,
                 values,
                 maximum,
                 actual_maximum);
}
} // namespace
/** @brief 执行边界与可选参考。 @param argc 数量。 @param argv 可选参考路径。 @return 成功为零。 */
int main(int argc, char** argv) {
    try {
        check(argc == 1 || argc == 2, "expected optional independent RoPE fixture");
        unit();
        if (argc == 2) {
            reference(argv[1]);
        }
        std::println("PASS independent F32 RoPE boundaries");
        return 0;
    }
    catch (const std::exception& error) {
        std::println(stderr, "{}", error.what());
        return 1;
    }
}
#pragma clang diagnostic pop
