/** @file
 * @brief 常驻F32向量的串接、源复制、移动所有权、预算和提交后故障语义。
 */
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <print>
#include <type_traits>
#include "kernstride/activation_quant.hpp"
#include "kernstride/metal_matvec.hpp"
#include "runtime.hpp"

namespace {
using namespace engine;
/** @brief 提取成功值。 @tparam T 类型。 @param value 结果。 @return 值。 */
template <class T>
T take(Result<T> value) {
    if (!value) {
        fail(value.error().code, value.error().message);
    }
    return std::move(*value);
}
/** @brief 比较完整F32位。 @param a 实际。 @param b 参考。 */
void exact(std::span<const float> a, std::span<const float> b) {
    require(a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size_bytes()) == 0,
            ErrorCode::numerical,
            "resident vector complete bytes differ");
}
/** @brief GPU输出直接串接两个量化投影；只在最终位置下载F32。
 * @param library 离线库。 */
void chain(const std::filesystem::path& library) {
    auto device = take(gpu::MetalMatvec::create(library));
    {
        std::vector<float> input(256), first(32 * 256);
        for (size_t i = 0; i < input.size(); ++i) {
            input[i] = float(int(i % 31) - 15) / 8;
        }
        for (size_t row = 0; row < 32; ++row) {
            first[row * 256 + row] = 1;
            first[row * 256 + row + 32] = .5f;
        }
        std::vector<std::byte> q8(256 * 34), q6(210);
        for (size_t row = 0; row < 256; ++row) {
            q8[row * 34 + 1] = std::byte{0x3c};
            q8[row * 34 + 2] = std::byte(row % 7 + 1);
        }
        for (size_t i = 192; i < 208; ++i) {
            q6[i] = std::byte{1};
        }
        q6[209] = std::byte{0x3c};
        auto a = take(device.upload(DType::f32, std::as_bytes(std::span(first)), 32, 256));
        auto b = take(device.upload(DType::q8_0, q8, 256, 32));
        auto c = take(device.upload(DType::q6_k, q6, 1, 256));
        auto x = take(device.upload_vector(input));
        auto y = take(device.project(a, x));
        auto z = take(device.project_packed_gpu(b, y));
        auto final = take(device.project_packed_gpu(c, z));
        auto expected_y = take(cpu::matvec(
            DType::f32, std::as_bytes(std::span(first)), 32, 256, input, cpu::DotReduction::arm_matrix_fma64));
        auto expected_z = take(cpu::matvec_q8(DType::q8_0, q8, 256, 32, expected_y, cpu::Q8Reduction::packed));
        auto expected = take(cpu::matvec_q8(DType::q6_k, q6, 1, 256, expected_z, cpu::Q8Reduction::packed));
        require(expected[0] > 1, ErrorCode::numerical, "nontrivial resident chain reference expected");
        exact(take(device.download(final)), expected);
        require(device.resident_bytes() == 43862 && x.size() == 256 && y.size() == 32 && z.size() == 256 &&
                    final.size() == 1,
                ErrorCode::numerical,
                "resident chain logical budget or shape differs");
        require(
            !device.project(b, y) && !device.failed(), ErrorCode::numerical, "packed weight accepted by floating API");
        require(!device.project(a, y) && !device.project(a, x, {32, 0}) && !device.failed(),
                ErrorCode::numerical,
                "resident shape/range rejection poisoned context");
    }
    require(device.resident_bytes() == 0, ErrorCode::numerical, "resident chain resources not returned");
    std::println(
        "PASS resident F32->Q8_0->Q6_K chain; no intermediate F32 readback; exact CPU bytes; all charges returned");
}
/** @brief 移动、复制源独立性、跨上下文拒绝、预算和输入错误。 @param library 离线库。 */
void ownership(const std::filesystem::path& library) {
    static_assert(!std::is_copy_constructible_v<gpu::MetalVector> &&
                  std::is_nothrow_move_constructible_v<gpu::MetalVector>);
    auto device = take(gpu::MetalMatvec::create(library));
    std::array<float, 1> input{2};
    auto x = take(device.upload_vector(input));
    input[0] = 9;
    exact(take(device.download(x)), std::array<float, 1>{2});
    auto moved = std::move(x);
    require(!x.valid() && x.size() == 0 && moved.valid() && moved.size() == 1 && !device.download(x),
            ErrorCode::numerical,
            "moved resident vector accepted");
    auto other = take(gpu::MetalMatvec::create(library));
    require(
        !other.download(moved) && !other.failed() && !device.failed(), ErrorCode::numerical, "foreign vector accepted");
    auto executor = std::move(device);
    exact(take(executor.download(moved)), std::array<float, 1>{2});
    require(!device.download(moved), ErrorCode::numerical, "moved executor accepted vector");
    moved = {};
    require(executor.resident_bytes() == 0, ErrorCode::numerical, "vector move assignment charge leak");
    require(!executor.upload_vector({}) && !executor.upload_vector(std::array{INFINITY}) && !executor.failed(),
            ErrorCode::numerical,
            "invalid upload poisoned vector context");
    auto small = take(gpu::MetalMatvec::create(library, 23));
    const std::array<float, 2> weights{1, 2};
    auto matrix = take(small.upload(DType::f32, std::as_bytes(std::span(weights)), 2, 1));
    auto value = take(small.upload_vector(std::array<float, 1>{1}));
    require(!small.project(matrix, value) && small.resident_bytes() == 12 && !small.failed(),
            ErrorCode::numerical,
            "resident output budget rejection changed accounting");
    exact(take(small.download(value)), std::array<float, 1>{1});
    value = {};
    require(!small.upload_vector(std::array<float, 4>{}) && small.resident_bytes() == 8,
            ErrorCode::numerical,
            "resident upload budget changed accounting");
    gpu::MetalVector survivor;
    {
        auto temporary = take(gpu::MetalMatvec::create(library));
        survivor = take(temporary.upload_vector(std::array<float, 1>{1}));
    }
    require(survivor.valid() && survivor.size() == 1, ErrorCode::numerical, "vector did not retain context ownership");
    std::println("PASS resident ownership/moves/foreign context/source copy/budget/input/lifetime contracts");
}
/** @brief 数值失败隔离及GPU临时量化拒绝时归还输出预算。 @param library 离线库。 */
void failures(const std::filesystem::path& library) {
    auto broken = take(gpu::MetalMatvec::create(library));
    const std::array<float, 1> maximum{std::numeric_limits<float>::max()};
    auto weight = take(broken.upload(DType::f32, std::as_bytes(std::span(maximum)), 1, 1));
    auto x = take(broken.upload_vector(std::array<float, 1>{2}));
    const auto output = broken.project(weight, x);
    require(!output && output.error().code == ErrorCode::numerical && broken.failed() && broken.resident_bytes() == 8 &&
                !broken.download(x) && !broken.upload_vector(std::array<float, 1>{1}),
            ErrorCode::numerical,
            "resident submitted failure did not isolate or return output budget");
    auto healthy = take(gpu::MetalMatvec::create(library));
    const std::array<std::byte, 34> bytes{};
    auto quantized = take(healthy.upload(DType::q8_0, bytes, 1, 32));
    const std::vector<float> bad(32, std::numeric_limits<float>::max());
    auto input = take(healthy.upload_vector(bad));
    const auto rejected = healthy.project_packed_gpu(quantized, input);
    require(!rejected && rejected.error().code == ErrorCode::numerical && !healthy.failed() &&
                healthy.resident_bytes() == 162,
            ErrorCode::numerical,
            "resident GPU scale rejection poisoned or leaked output budget");
    exact(take(healthy.download(input)), bad);
    auto zero = take(healthy.upload_vector(std::array<float, 32>{}));
    auto result = take(healthy.project_packed_gpu(quantized, zero));
    exact(take(healthy.download(result)), std::array<float, 1>{0});
    std::println("PASS resident submitted failure isolation and healthy GPU activation refusal/reuse");
}
} // namespace
/** @brief 实际GPU常驻向量验证。 @param argc 参数数。 @param argv LIBRARY。 @return 成功零。 */
int main(int argc, char** argv) {
    try {
        require(argc == 2, ErrorCode::invalid_argument, "Expected LIBRARY");
        ownership(argv[1]);
        chain(argv[1]);
        failures(argv[1]);
        test::gpu_runtime_identity(KS_EXPECTED_LLVM_ROOT);
        return 0;
    }
    catch (const std::exception& error) {
        std::println(stderr, "{}", error.what());
        return 1;
    }
}
