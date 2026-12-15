/** @file
 * @brief packed K-type 算术顺序、错误路径及独立外部核的全量比较。 */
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
/** @brief 检查新归约方式的参数、字节边界及非有限尺度拒绝。 */
void unit() {
    const std::array<float, 256> x{};
    for (auto type : {DType::q4_k, DType::q5_k, DType::q6_k}) {
        std::vector<std::byte> w(type_info(type).block_bytes);
        check(take(matvec_q8(type, w, 1, 256, x, Q8Reduction::packed))[0] == 0, "Zero packed K block");
        check(!matvec_q8(type, w, 0, 256, x, Q8Reduction::packed), "Reject zero rows");
        check(!matvec_q8(type, w, 2, 256, x, Q8Reduction::packed), "Reject truncated storage");
        const size_t scale = type == DType::q6_k ? 208 : 0;
        w[scale + 1] = std::byte{0x7c};
        check(!matvec_q8(type, w, 1, 256, x, Q8Reduction::packed), "Reject infinite scale");
    }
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
    check(sha == "0e7545a6197cd4ee49e0538cbe28b0e8d4cfcdadafc3550d22490d5d7023048d", "Fixture SHA-256");
    in.clear();
    in.seekg(0);
    const auto magic = read<char>(in, 8);
    check(std::string(magic.begin(), magic.end()) == "KPACK001", "Fixture magic");
    check(read<uint32_t>(in, 1)[0] == 120, "Case count");
    size_t outputs = 0;
    for (size_t i = 0; i < 120; ++i) {
        const auto h = read<uint32_t>(in, 3);
        const auto n = h[1], rows = h[2];
        check(h[0] < 3 && n > 0 && n <= 4096 && n % 256 == 0 && rows == 16, "Fixture shape");
        const auto type = std::array{DType::q4_k, DType::q5_k, DType::q6_k}[h[0]];
        const auto x = read<float>(in, n);
        const size_t stride = n / 256 * type_info(type).block_bytes;
        const auto w = read<std::byte>(in, rows * stride);
        const auto expected = read<float>(in, rows);
        std::vector<std::byte> unaligned(w.size() + 1);
        std::copy(w.begin(), w.end(), unaligned.begin() + 1);
        const auto actual = take(matvec_q8(type, std::span(unaligned).subspan(1), rows, n, x, Q8Reduction::packed));
        if (std::memcmp(actual.data(), expected.data(), rows * 4) != 0) {
            std::println(stderr, "packed case={} type={} n={}", i, h[0], n);
            for (size_t r = 0; r < rows; ++r) {
                if (std::bit_cast<uint32_t>(actual[r]) != std::bit_cast<uint32_t>(expected[r])) {
                    std::println(stderr, "row={} actual={} expected={}", r, actual[r], expected[r]);
                }
            }
            check(false, "Packed full matrix differs");
        }
        // 算术顺序按每个输出独立定义，不要求自有矩阵的行数必须是四的倍数。
        for (size_t subset : {size_t(1), size_t(3)}) {
            const auto part =
                take(matvec_q8(type, std::span(w).first(subset * stride), subset, n, x, Q8Reduction::packed));
            check(std::memcmp(part.data(), expected.data(), subset * 4) == 0, "Partial row group differs");
        }
        outputs += rows;
    }
    check(in.peek() == std::char_traits<char>::eof(), "Trailing data");
    std::println("packed K-type outputs={} bitwise exact", outputs);
}
} // namespace
/** @brief 运行边界测试和可选固定外部参考检查。 @param argc 参数数。 @param argv 可选夹具。 @return 成功为零。 */
int main(int argc, char** argv) {
    try {
        check(argc <= 2, "Usage: packed-k-tests [fixture]");
        unit();
        if (argc == 2) {
            reference(argv[1]);
        }
        std::println("PASS packed K-type arithmetic");
    }
    catch (const std::exception& e) {
        std::println(stderr, "{}", e.what());
        return 1;
    }
}
