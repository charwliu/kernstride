/** @file
 * @brief 64 路 FMA 的真实同输入、独立形状、未对齐权重与尾部边界核查。 */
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
#include "kernstride/gated_delta.hpp"

namespace {
using namespace engine;
using namespace engine::cpu;
/** @brief 核查条件。 @param ok 条件。 @param message 错误。 */
void check(bool ok, std::string_view message) {
    if (!ok) {
        throw std::runtime_error(std::string(message));
    }
}
/** @brief 提取值。 @tparam T 类型。 @param result 结果。 @return 成功值。 */
template <class T>
T take(Result<T> result) {
    if (!result) {
        throw std::runtime_error(result.error().message);
    }
    return std::move(*result);
}
/** @brief 完整读取。 @tparam T 类型。 @param file 文件。 @param count 数量。 @return 数组。 */
template <class T>
std::vector<T> read(std::ifstream& file, size_t count) {
    std::vector<T> data(count);
    file.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(count * sizeof(T)));
    check(bool(file), "truncated projection reference");
    return data;
}
/** @brief 参数、舍入、有限性与数学上精确可表示的尾部案例。 */
void unit() {
    constexpr auto mode = DotReduction::arm_fma64;
    for (size_t n : {size_t(1),
                     size_t(17),
                     size_t(63),
                     size_t(64),
                     size_t(65),
                     size_t(129),
                     size_t(1281),
                     size_t(2049),
                     size_t(2112),
                     size_t(4097),
                     size_t(6849)}) {
        std::vector<float> x(n), y(n);
        double exact = 0;
        for (size_t i = 0; i < n; ++i) {
            x[i] = float(int(i % 17) - 8) * 0.25f;
            y[i] = float(int(i % 11) - 5) * 0.125f;
            exact += double(x[i]) * y[i];
        }
        check(take(dot_f32(x, y, mode)) == float(exact) &&
                  take(dot_f32(x, y, DotReduction::arm_fma64_unblocked)) == float(exact),
              "exactly representable tail dot");
    }
    const std::array x{1.f, 2.f, 3.f};
    check(!dot_f32({}, {}, mode), "reject empty dot");
    check(!dot_f32(x, x, DotReduction::arm_matrix_fma64), "matrix profile requires context");
    check(!dot_f32(x, std::span(x).first(2), mode), "reject shape");
    check(!dot_f32(std::array{INFINITY}, std::array{1.f}, mode), "reject nonfinite");
    check(!dot_f32(std::array{std::numeric_limits<float>::max()}, std::array{2.f}, mode), "reject overflow");
    check(!matvec(DType::q8_0, {}, 1, 3, x, mode), "reject unsupported matrix dtype");
    check(!matvec(DType::f32, {}, 1, 3, x, mode), "reject matrix storage shape");
    check(!gated_delta({1, 1, 1, 1},
                       std::array{1.f},
                       std::array{1.f},
                       std::array{1.f},
                       std::array{0.f},
                       std::array{.5f},
                       std::array{0.f},
                       mode),
          "64-lane mode is not a recurrent profile");
    const int rounding = std::fegetround();
    check(std::fesetround(FE_DOWNWARD) == 0, "set rounding");
    const auto rejected = dot_f32(x, x, mode);
    const auto matrix_rejected =
        matvec(DType::f32, std::as_bytes(std::span(x)), 1, 3, x, DotReduction::arm_matrix_fma64);
    check(std::fesetround(rounding) == 0, "restore rounding");
    check(!rejected && rejected.error().code == ErrorCode::unsupported && !matrix_rejected &&
              matrix_rejected.error().code == ErrorCode::unsupported,
          "reject unsupported rounding");
}
/** @brief 全文件身份核对后逐位比较三种算子入口。 @param path 独立投影参考。 */
void reference(const char* path) {
    static_assert(std::endian::native == std::endian::little);
    const auto hash = [](std::span<const char> bytes) {
        std::array<unsigned char, CC_SHA256_DIGEST_LENGTH> digest{};
        check(bytes.size() <= UINT32_MAX && CC_SHA256(bytes.data(), static_cast<CC_LONG>(bytes.size()), digest.data()),
              "fixture SHA failure");
        std::string text;
        for (auto byte : digest) {
            text += std::format("{:02x}", byte);
        }
        return text;
    };
    std::ifstream file(path, std::ios::binary);
    check(bool(file), "missing projection fixture");
    const std::vector<char> data((std::istreambuf_iterator<char>(file)), {});
    check(hash(data) == "917e234e9c9710bebd2e7d8b80e2b70b55d9dd8d33e407a34327ad7393dd51f1",
          "projection fixture identity");
    const auto manifest_path = std::filesystem::path(path).parent_path() / "manifest.json";
    std::ifstream manifest_file(manifest_path, std::ios::binary);
    const std::vector<char> manifest_bytes((std::istreambuf_iterator<char>(manifest_file)), {});
    check(hash(manifest_bytes) == "2c00a9ace194e4ea5f99f1e8b2547d41c6aa1dfe4c2b2790e150cae9dd3ef901",
          "projection context identity");
    const auto manifest = take(read_json_file(manifest_path));
    check(manifest.at("cases").array().size() == 209, "projection context coverage");
    file.clear();
    file.seekg(0);
    const auto magic = read<char>(file, 8);
    check(std::string(magic.begin(), magic.end()) == "PRJFMA64", "projection fixture magic");
    check(read<uint32_t>(file, 1)[0] == 209, "projection case coverage");
    size_t values = 0, panel_only = 0, unblocked_only = 0;
    for (size_t c = 0; c < 209; ++c) {
        const auto h = read<uint32_t>(file, 3);
        const size_t rows = h[0], cols = h[1], original = h[2];
        check(rows > 0 && rows <= 64 && cols > 0 && cols <= 8256 && cols % 64 == 0 && original >= rows &&
                  original <= 6848,
              "projection shape");
        const auto& context = manifest.at("cases").array()[c];
        check(context.at("original_rows").u64() == original && context.at("columns").u64() == cols &&
                  context.at("rows_exported").u64() == rows && context.at("row_indices").array().size() == rows,
              "original matrix context");
        const auto x = read<float>(file, cols), w = read<float>(file, rows * cols), expected = read<float>(file, rows);
        // 在原始完整矩阵形状中放置所导出的行，其他行填零；保持参考分派的 M/K 上下文。
        std::vector<std::byte> packed_f32(1 + original * cols * 4), packed_bf16(1 + original * cols * 2);
        std::vector<bool> selected(original, false);
        std::vector<size_t> indices;
        for (size_t r = 0; r < rows; ++r) {
            const size_t index = context.at("row_indices").array()[r].u64();
            check(index < original && !selected[index], "invalid row context index");
            selected[index] = true;
            indices.push_back(index);
            for (size_t j = 0; j < cols; ++j) {
                const float value = w[r * cols + j];
                const uint32_t bits = std::bit_cast<uint32_t>(value);
                check(std::isfinite(value) && (bits & 0xffffu) == 0, "weights are exactly BF16-derived F32");
                const uint16_t bf = static_cast<uint16_t>(bits >> 16);
                std::memcpy(packed_f32.data() + 1 + (index * cols + j) * 4, &value, 4);
                std::memcpy(packed_bf16.data() + 1 + (index * cols + j) * 2, &bf, 2);
            }
        }
        const auto f32 = take(
            matvec(DType::f32, std::span(packed_f32).subspan(1), original, cols, x, DotReduction::arm_matrix_fma64));
        const auto bf16 = take(
            matvec(DType::bf16, std::span(packed_bf16).subspan(1), original, cols, x, DotReduction::arm_matrix_fma64));
        for (size_t r = 0; r < original; ++r) {
            if (!selected[r]) {
                check(f32[r] == 0 && bf16[r] == 0, "nonselected zero row changed");
            }
        }
        bool panel_all = true, unblocked_all = true;
        for (size_t r = 0; r < rows; ++r) {
            const auto weights = std::span(w).subspan(r * cols, cols);
            const auto panel = take(dot_f32(weights, x, DotReduction::arm_fma64));
            const auto unblocked = take(dot_f32(weights, x, DotReduction::arm_fma64_unblocked));
            check(std::isfinite(expected[r]), "nonfinite projection reference");
            const auto target = std::bit_cast<uint32_t>(expected[r]);
            panel_all = panel_all && std::bit_cast<uint32_t>(panel) == target;
            unblocked_all = unblocked_all && std::bit_cast<uint32_t>(unblocked) == target;
            for (float actual : {f32[indices[r]], bf16[indices[r]]}) {
                if (std::bit_cast<uint32_t>(actual) != target) {
                    throw std::runtime_error(
                        std::format("projection case {} original M={} K={} selected row {} differs {} vs {}",
                                    c,
                                    original,
                                    cols,
                                    r,
                                    actual,
                                    expected[r]));
                }
            }
        }
        check(panel_all || unblocked_all, "reference row arithmetic outside explicit profiles");
        panel_only += panel_all && !unblocked_all;
        unblocked_only += unblocked_all && !panel_all;
        values += rows;
    }
    check(file.peek() == std::char_traits<char>::eof() && values == 12420 && panel_only > 0 && unblocked_only > 0,
          "complete projection and dispatch coverage");
    std::println("PASS 209 projection cases / {} selected rows bit exact through full-context F32/BF16 matrices; "
                 "panel-only={} unblocked-only={}",
                 values,
                 panel_only,
                 unblocked_only);
}
} // namespace
/** @brief 执行边界和可选参考。 @param argc 数量。 @param argv 可选参考。 @return 成功为零。 */
int main(int argc, char** argv) {
    try {
        check(argc == 1 || argc == 2, "expected optional projection reference");
        unit();
        if (argc == 2) {
            reference(argv[1]);
        }
        std::println("PASS 64-lane FMA boundaries");
        return 0;
    }
    catch (const std::exception& e) {
        std::println(stderr, "{}", e.what());
        return 1;
    }
}
#pragma clang diagnostic pop
