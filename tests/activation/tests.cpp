/** @file
 * @brief 临时 Q8 量化边界、错误路径及固定外部 ARM 点积的全量比较。 */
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
#include "kernstride/activation_quant.hpp"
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
/** @brief 测试舍入、并列极值、无效参数和极小/极大激活。 */
void unit() {
    std::array<float, 256> x{};
    auto z = take(quantize_activation_q8_k(x));
    check(z[0].scale == 0 && z[0].codes == std::array<int8_t, 256>{} && z[0].sums == std::array<int16_t, 16>{},
          "Zero Q8_K");
    x[0] = 127;
    x[1] = -127;
    x[2] = .5f;
    x[3] = 1.5f;
    x[4] = -2.5f;
    auto a = take(quantize_activation_q8_0(x));
    check(a[0].scale == 0x3c00 && a[0].codes[2] == 0 && a[0].codes[3] == 2 && a[0].codes[4] == -2, "Q8_0 ties even");
    z = take(quantize_activation_q8_k(x));
    check(z[0].scale == -1 && z[0].codes[0] == -127 && z[0].codes[1] == 127, "Q8_K first extremum sign");
    std::swap(x[0], x[1]);
    z = take(quantize_activation_q8_k(x));
    check(z[0].scale == 1 && z[0].codes[0] == -127 && z[0].codes[1] == 127, "Q8_K opposite first sign");
    check(!quantize_activation_q8_0({}) && !quantize_activation_q8_k(std::span(x).first(32)), "Invalid shape");
    for (float v : {INFINITY, -INFINITY, NAN}) {
        x[0] = v;
        check(!quantize_activation_q8_0(x) && !quantize_activation_q8_k(x), "Reject nonfinite");
    }
    x.fill(1e-37f);
    check(!quantize_activation_q8_0(x) && !quantize_activation_q8_k(x), "Reject inverse overflow");
    x.fill(std::numeric_limits<float>::max());
    check(!quantize_activation_q8_0(x), "Reject F16 scale overflow");
    check(bool(quantize_activation_q8_k(x)), "Q8_K supports large finite scale");
    x.fill(1);
    check(std::fesetround(FE_DOWNWARD) == 0, "Set test rounding");
    const bool rejected = !quantize_activation_q8_0(x) && !quantize_activation_q8_k(x);
    check(std::fesetround(FE_TONEAREST) == 0, "Restore rounding");
    check(rejected, "Unsupported rounding mode");
    std::array<std::byte, 144> w{};
    check(!matvec_q8(DType::f32, w, 1, 256, x), "Reject unsupported weight type");
    check(!matvec_q8(DType::q4_k, w, 2, 256, x), "Reject wrong weight bytes");
    check(!matvec_q8(DType::q4_k, w, 0, 256, x), "Reject zero rows");
    w[0] = std::byte{0};
    w[1] = std::byte{0x7c};
    check(!matvec_q8(DType::q4_k, w, 1, 256, x), "Reject nonfinite weight scale");
}
/** @brief 核验固定夹具身份再逐项比较量化码和整数投影。 @param path 原始参考文件。 */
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
    check(sha == "c6fe9d800d17676e6ea75c24435b22b20f099b57b01016bdc6c905e37ac89f71", "Fixture SHA-256");
    in.clear();
    in.seekg(0);
    const auto magic = read<char>(in, 8);
    check(std::string(magic.begin(), magic.end()) == "Q8ACT001", "Fixture magic");
    check(read<uint32_t>(in, 1)[0] == 120, "Case count");
    const std::array types{DType::q8_0, DType::q4_k, DType::q5_k, DType::q6_k};
    size_t codes = 0, outputs = 0;
    float max_error = 0;
    size_t mismatches = 0;
    for (size_t i = 0; i < 120; ++i) {
        const auto h = read<uint32_t>(in, 3);
        check(h[0] < 4 && h[1] <= 2048 && h[2] == 9, "Fixture shape");
        const auto type = types[h[0]];
        const auto info = type_info(type);
        const auto n = h[1];
        const auto x = read<float>(in, n);
        const auto quant = read<std::byte>(in, type == DType::q8_0 ? n / 32 * 34 : n / 256 * 292);
        if (type == DType::q8_0) {
            const auto a = take(quantize_activation_q8_0(x));
            for (size_t b = 0; b < a.size(); ++b) {
                check(std::memcmp(&a[b].scale, quant.data() + b * 34, 2) == 0, "Q8_0 scale mismatch");
                check(std::memcmp(a[b].codes.data(), quant.data() + b * 34 + 2, 32) == 0, "Q8_0 codes mismatch");
            }
        } else {
            const auto a = take(quantize_activation_q8_k(x));
            for (size_t b = 0; b < a.size(); ++b) {
                check(std::memcmp(&a[b].scale, quant.data() + b * 292, 4) == 0, "Q8_K scale mismatch");
                check(std::memcmp(a[b].codes.data(), quant.data() + b * 292 + 4, 256) == 0, "Q8_K codes mismatch");
                check(std::memcmp(a[b].sums.data(), quant.data() + b * 292 + 260, 32) == 0, "Q8_K sums mismatch");
            }
        }
        const auto w = read<std::byte>(in, h[2] * (n / info.block_elements) * info.block_bytes);
        const auto expected = read<float>(in, h[2]);
        // 故意使权重字节不对齐，检查实现未使用有对齐前提的结构体强转。
        std::vector<std::byte> unaligned(w.size() + 1);
        std::copy(w.begin(), w.end(), unaligned.begin() + 1);
        const auto actual = take(matvec_q8(type, std::span(unaligned).subspan(1), h[2], n, x));
        for (size_t j = 0; j < actual.size(); ++j) {
            const float diff = std::abs(actual[j] - expected[j]);
            max_error = std::max(max_error, diff);
            if (std::bit_cast<uint32_t>(actual[j]) != std::bit_cast<uint32_t>(expected[j])) {
                if (mismatches < 8) {
                    std::println(stderr,
                                 "case={} type={} n={} row={} actual={} expected={} abs={}",
                                 i,
                                 h[0],
                                 n,
                                 j,
                                 actual[j],
                                 expected[j],
                                 diff);
                }
                ++mismatches;
            }
        }
        codes += n;
        outputs += actual.size();
    }
    check(in.peek() == std::char_traits<char>::eof(), "Trailing data");
    std::println("codes={} outputs={} bit_mismatches={} max_abs={}", codes, outputs, mismatches, max_error);
    check(mismatches == 0, "External ARM projection differs");
}
} // namespace
/** @brief 运行边界测试和可选固定外部参考检查。 @param argc 参数数。 @param argv 可选夹具。 @return 成功为零。 */
int main(int argc, char** argv) {
    try {
        check(argc <= 2, "Usage: activation-tests [fixture]");
        unit();
        if (argc == 2) {
            reference(argv[1]);
        }
        std::println("PASS Q8 activation/projection");
    }
    catch (const std::exception& e) {
        std::println(stderr, "{}", e.what());
        return 1;
    }
}
