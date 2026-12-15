/** @file
 * @brief F32 点积的分组边界、尾部、错误路径与独立外部 CPU 比较。 */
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
/** @brief 检查测试条件。 @param ok 条件。 @param text 失败说明。 */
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
/** @brief 读取固定长度数组。 @tparam T 元素类型。 @param in 流。 @param n 数量。 @return 数组。 */
template <class T>
std::vector<T> read(std::ifstream& in, size_t n) {
    std::vector<T> result(n);
    in.read(reinterpret_cast<char*>(result.data()), static_cast<std::streamsize>(n * sizeof(T)));
    check(bool(in), "Truncated fixture");
    return result;
}
/** @brief 验证点积和矩阵投影的失败边界。 */
void unit() {
    const std::array a{1.f, 2.f, 3.f}, b{4.f, 5.f, 6.f};
    check(take(dot_f32(a, b, DotReduction::arm_fma16)) == 32.f, "Short scalar tail");
    check(!dot_f32(a, std::span(b).first(2), DotReduction::arm_fma16), "Reject unequal length");
    check(!dot_f32({}, {}, DotReduction::arm_fma16), "Reject empty dot");
    check(!dot_f32(a, b, static_cast<DotReduction>(99)), "Reject unknown dot mode");
    for (float v : {NAN, INFINITY, -INFINITY}) {
        check(!dot_f32(std::array{v}, std::array{1.f}, DotReduction::arm_fma16), "Reject nonfinite input");
    }
    check(!dot_f32(std::array{std::numeric_limits<float>::max()}, std::array{2.f}, DotReduction::arm_fma16),
          "Reject output overflow");
    // BF16 行解码必须与独立逐项转换后的 F32 ARM 点积逐位相同，覆盖尾部和不对齐输入。
    for (size_t width : {size_t{1}, size_t{17}, size_t{128}, size_t{1280}}) {
        std::vector<std::byte> storage(1 + 2 * width * 2);
        std::vector<float> decoded(2 * width), input(width);
        for (size_t i = 0; i < 2 * width; ++i) {
            const uint16_t bits = f32_to_bf16(float(int(i % 31) - 15) / 7.f);
            storage[1 + 2 * i] = std::byte(bits & 255);
            storage[2 + 2 * i] = std::byte(bits >> 8);
            decoded[i] = bf16_to_f32(bits);
            if (i < width) {
                input[i] = float(int(i % 13) - 6) / 3.f;
            }
        }
        auto actual =
            take(matvec(DType::bf16, std::span(storage).subspan(1), 2, width, input, DotReduction::arm_fma16));
        for (size_t row = 0; row < 2; ++row) {
            const auto expected =
                take(dot_f32(std::span(decoded).subspan(row * width, width), input, DotReduction::arm_fma16));
            check(std::bit_cast<uint32_t>(actual[row]) == std::bit_cast<uint32_t>(expected),
                  "BF16 decoded ARM projection");
        }
    }
    check(!matvec(DType::f32, {}, 1, 3, a, DotReduction::arm_fma16), "Reject matrix bytes");
    check(!matvec(DType::q8_0, {}, 1, 3, a, DotReduction::arm_fma16), "Reject quantized F32 reduction");
    check(!matvec(DType::f32, {}, 1, 3, a, static_cast<DotReduction>(99)), "Reject unknown matvec mode");
    check(!gated_delta({1, 1, 1, 1},
                       std::array{1.f},
                       std::array{1.f},
                       std::array{1.f},
                       std::array{0.f},
                       std::array{.5f},
                       std::array{0.f},
                       static_cast<DotReduction>(99)),
          "Reject unknown recurrent mode");
}
/** @brief 验证外部夹具完整哈希及全部点积位模式。 @param path 夹具路径。 */
void reference(const char* path) {
    static_assert(std::endian::native == std::endian::little);
    std::ifstream in(path, std::ios::binary);
    check(bool(in), "Missing fixture");
    const std::vector<char> bytes((std::istreambuf_iterator<char>(in)), {});
    check(bytes.size() < UINT32_MAX, "Fixture size");
    std::array<unsigned char, CC_SHA256_DIGEST_LENGTH> hash{};
    CC_SHA256(bytes.data(), static_cast<CC_LONG>(bytes.size()), hash.data());
    const std::string_view hex = "0123456789abcdef";
    std::string sha;
    for (auto b : hash) {
        sha += hex[b >> 4];
        sha += hex[b & 15];
    }
    check(sha == "3cbd6d496089fe0a195e46a2e169a633a86ed4c83a81fa29848184f7af76087e", "Fixture SHA-256");
    in.clear();
    in.seekg(0);
    const auto magic = read<char>(in, 8);
    check(std::string(magic.begin(), magic.end()) == "DOTREF01", "Magic");
    check(read<uint32_t>(in, 1)[0] == 120, "Case count");
    size_t values = 0, mismatches = 0;
    for (size_t c = 0; c < 120; ++c) {
        const auto h = read<uint32_t>(in, 2);
        check(h[0] > 0 && h[0] <= 2048 && h[1] == 9, "Fixture shape");
        const auto n = h[0];
        const auto x = read<float>(in, n), w = read<float>(in, n * h[1]), expected = read<float>(in, h[1]);
        const auto raw = std::as_bytes(std::span(w));
        std::vector<std::byte> storage(raw.size() + 1);
        std::copy(raw.begin(), raw.end(), storage.begin() + 1);
        const auto actual =
            take(matvec(DType::f32, std::span(storage).subspan(1), h[1], n, x, DotReduction::arm_fma16));
        for (size_t r = 0; r < h[1]; ++r) {
            const auto direct = take(dot_f32(std::span(w).subspan(r * n, n), x, DotReduction::arm_fma16));
            check(std::bit_cast<uint32_t>(actual[r]) == std::bit_cast<uint32_t>(direct), "Matrix/direct dot differ");
            if (std::bit_cast<uint32_t>(direct) != std::bit_cast<uint32_t>(expected[r])) {
                if (mismatches < 5) {
                    std::println(stderr, "case={} n={} row={} actual={} expected={}", c, n, r, direct, expected[r]);
                }
                ++mismatches;
            }
            ++values;
        }
    }
    check(in.peek() == std::char_traits<char>::eof(), "Trailing fixture");
    std::println("dot_values={} bit_mismatches={} unaligned_matvec=exact", values, mismatches);
    check(mismatches == 0, "External dot differs");
}
} // namespace
/** @brief 运行点积测试。 @param argc 参数数。 @param argv 可选夹具。 @return 成功为零。 */
int main(int argc, char** argv) {
    try {
        check(argc <= 2, "Usage: dot-tests [fixture]");
        unit();
        if (argc == 2) {
            reference(argv[1]);
        }
        std::println("PASS F32 dot");
    }
    catch (const std::exception& e) {
        std::println(stderr, "{}", e.what());
        return 1;
    }
}
