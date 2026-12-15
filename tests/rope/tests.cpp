/** @file
 * @brief 文本 RoPE 算术、参数边界与独立外部图的全量比较。 */
#include <CommonCrypto/CommonDigest.h>
#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <print>
#include <stdexcept>
#include "kernstride/ops.hpp"
namespace {
using namespace engine;
using namespace engine::cpu;
/** @brief 检查测试条件。 @param ok 条件。 @param text 失败信息。 */
void check(bool ok, const char* text) {
    if (!ok) {
        throw std::runtime_error(text);
    }
}
/** @brief 提取成功结果。 @tparam T 数据类型。 @param r 结果。 @return 数据。 */
template <class T>
T take(Result<T> r) {
    if (!r) {
        throw std::runtime_error(r.error().message);
    }
    return std::move(*r);
}
/** @brief 按类型读取明确数量元素。 @tparam T 类型。 @param in 流。 @param n 数量。 @return 独立数组。 */
template <class T>
std::vector<T> read(std::ifstream& in, size_t n) {
    std::vector<T> out(n);
    in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(n * sizeof(T)));
    check(bool(in), "Truncated fixture");
    return out;
}
/** @brief 验证参数、范围、舍入环境与不旋转通道。 */
void unit() {
    const std::array<float, 4> x{1.f, 2.f, -0.f, 3.f};
    const auto mode = RopeMath::arm_recurrent_f32;
    check(!rope_half_split(x, 1, 4, 3, 1, 1e7, mode), "Reject odd rotary width");
    check(!rope_half_split(x, 1, 4, 2, uint64_t(INT32_MAX) + 1, 1e7, mode), "Reject position overflow");
    check(!rope_half_split(x, 1, 4, 2, 1, 1e300, mode), "Reject F32 base overflow");
    check(!rope_half_split(x, 1, 4, 2, 1, 1e-300, mode), "Reject F32 base underflow");
    check(!rope_half_split(x, 1, 4, 2, 1, 1e7, static_cast<RopeMath>(99)), "Reject unknown math");
    const auto y = take(rope_half_split(x, 1, 4, 2, 1, 1e7, mode));
    check(std::memcmp(y.data() + 2, x.data() + 2, 8) == 0, "Preserve unrotated bits");
    const auto legacy = take(rope_half_split(x, 1, 4, 2, 1, 1e7));
    const auto explicit_legacy = take(rope_half_split(x, 1, 4, 2, 1, 1e7, RopeMath::direct_f64));
    check(std::memcmp(legacy.data(), explicit_legacy.data(), 16) == 0, "Preserve default math");
    const std::array<float, 4> bad{1.f, INFINITY, 0.f, 0.f};
    check(!rope_half_split(bad, 1, 4, 2, 1, 1e7, mode), "Reject nonfinite input");
    const int rounding = std::fegetround();
    check(std::fesetround(FE_DOWNWARD) == 0, "Set rounding");
    const auto refused = rope_half_split(x, 1, 4, 2, 1, 1e7, mode);
    check(std::fesetround(rounding) == 0, "Restore rounding");
    check(!refused, "Reject non-nearest rounding");
}
/** @brief 核验固定夹具身份再逐位比较全部输出。 @param path 原始参考文件。 */
void reference(const char* path) {
    static_assert(std::endian::native == std::endian::little);
    std::ifstream in(path, std::ios::binary);
    check(bool(in), "Missing reference");
    std::vector<char> raw((std::istreambuf_iterator<char>(in)), {});
    std::array<unsigned char, CC_SHA256_DIGEST_LENGTH> digest{};
    check(raw.size() < UINT32_MAX, "Fixture size");
    CC_SHA256(raw.data(), static_cast<CC_LONG>(raw.size()), digest.data());
    const std::string_view hex = "0123456789abcdef";
    std::string sha;
    for (auto v : digest) {
        sha += hex[v >> 4];
        sha += hex[v & 15];
    }
    check(sha == "c38fdfcae95066b4727383f893b9dae8cff403d80b10638e4a5e1c6c4e146ecd", "Fixture SHA-256");
    in.clear();
    in.seekg(0);
    const auto magic = read<char>(in, 8);
    check(std::string(magic.begin(), magic.end()) == "ROPE0001", "Fixture magic");
    check(read<uint32_t>(in, 1)[0] == 528, "Case count");
    size_t outputs = 0;
    for (size_t i = 0; i < 528; ++i) {
        const auto h = read<uint32_t>(in, 5);
        const auto theta = read<float>(in, 1)[0];
        const auto dim = h[0], heads = h[1], rotary = h[2], position = h[3];
        check((dim == 64 || dim == 256) && (heads == 1 || heads == 16) && (rotary == 32 || rotary == 64) &&
                  position <= INT32_MAX && h[4] < 3,
              "Fixture dimensions");
        const auto x = read<float>(in, dim * heads), expected = read<float>(in, dim * heads);
        const auto actual = take(rope_half_split(x, heads, dim, rotary, position, theta, RopeMath::arm_recurrent_f32));
        if (std::memcmp(actual.data(), expected.data(), actual.size() * 4) != 0) {
            std::println(stderr, "rope case={} position={} dim={} pattern={}", i, position, dim, h[4]);
            for (size_t j = 0; j < actual.size(); ++j) {
                if (std::bit_cast<uint32_t>(actual[j]) != std::bit_cast<uint32_t>(expected[j])) {
                    std::println(stderr, "index={} actual={:a} expected={:a}", j, actual[j], expected[j]);
                    break;
                }
            }
            check(false, "RoPE differs from external graph");
        }
        outputs += actual.size();
    }
    check(in.peek() == std::char_traits<char>::eof(), "Trailing data");
    std::println("text RoPE outputs={} bitwise exact", outputs);
}
} // namespace
/** @brief 运行边界测试和可选固定外部参考检查。 @param argc 参数数。 @param argv 可选夹具。 @return 成功为零。 */
int main(int argc, char** argv) {
    try {
        check(argc <= 2, "Usage: rope-tests [fixture]");
        unit();
        if (argc == 2) {
            reference(argv[1]);
        }
        std::println("PASS text RoPE arithmetic");
    }
    catch (const std::exception& e) {
        std::println(stderr, "{}", e.what());
        return 1;
    }
}
