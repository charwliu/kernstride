/** @file
 * @brief 稳定SiLU的有限域、范围缩减边界、常驻串接、所有权/预算及旧库拒绝测试。
 */
#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstdio>
#include <format>
#include <fstream>
#include <limits>
#include <numbers>
#include <print>
#include "kernstride/metal_matvec.hpp"
#include "kernstride/pointwise.hpp"
#include "kernstride/quant.hpp"
#include "runtime.hpp"

namespace {
using namespace engine;
/** @brief 提取成功值。 @tparam T 类型。 @param value 结果。 @return 成功值。 */
template <class T>
T take(Result<T> value) {
    if (!value) {
        fail(value.error().code, value.error().message);
    }
    return std::move(*value);
}
/** @brief 比较所有原始位。 @param a 实际值。 @param b 期望值。 */
void exact(std::span<const float> a, std::span<const float> b) {
    require(a.size() == b.size(), ErrorCode::numerical, "SiLU bit comparison shape");
    for (size_t i = 0; i < a.size(); ++i) {
        require(std::bit_cast<uint32_t>(a[i]) == std::bit_cast<uint32_t>(b[i]),
                ErrorCode::numerical,
                "SiLU input bits changed");
    }
}
/** @brief 核验预先固定的指数传播/舍入界及精确区域，不以实际误差重设门限。
 * @param input 原始输入。 @param actual GPU输出。 @return 最大绝对误差。
 */
double compare(std::span<const float> input, std::span<const float> actual) {
    const auto reference = take(cpu::activate(input, cpu::Activation::silu, cpu::PointwiseMath::stable));
    require(input.size() == actual.size(), ErrorCode::numerical, "SiLU output shape");
    constexpr double eps = std::numeric_limits<float>::epsilon(), tiny = std::numeric_limits<float>::denorm_min();
    double maximum = 0;
    for (size_t i = 0; i < input.size(); ++i) {
        const double error = std::abs(double(actual[i]) - reference[i]);
        const double limit = 16 * eps * std::abs(double(reference[i])) + 16 * tiny * (std::abs(double(input[i])) + 1);
        require(std::isfinite(actual[i]) && error <= limit,
                ErrorCode::numerical,
                std::format("SiLU original bound failed index{} input{:08x} actual{:08x} reference{:08x}",
                            i,
                            std::bit_cast<uint32_t>(input[i]),
                            std::bit_cast<uint32_t>(actual[i]),
                            std::bit_cast<uint32_t>(reference[i])));
        maximum = std::max(maximum, error);
        if (std::abs(input[i]) < 0x1p-25f) {
            // 本GPU配置明确返回exp=1；SDK expf在临界点可能相差1 ULP，不能据此要求两配置逐位一致。
            const float half_input = input[i] * .5f;
            require(std::bit_cast<uint32_t>(actual[i]) == std::bit_cast<uint32_t>(half_input),
                    ErrorCode::numerical,
                    "SiLU GPU-defined small-input half differs");
        }
        if (input[i] == 0.f || std::abs(input[i]) >= 104.f) {
            require(std::bit_cast<uint32_t>(actual[i]) == std::bit_cast<uint32_t>(reference[i]),
                    ErrorCode::numerical,
                    std::format("SiLU exact region differs index{} input{:08x} actual{:08x} reference{:08x}",
                                i,
                                std::bit_cast<uint32_t>(input[i]),
                                std::bit_cast<uint32_t>(actual[i]),
                                std::bit_cast<uint32_t>(reference[i])));
        }
        if (actual[i] == 0) {
            require(std::signbit(actual[i]) == std::signbit(input[i]), ErrorCode::numerical, "SiLU zero sign differs");
        }
    }
    return maximum;
}
/** @brief 保存完整F32输出。 @param path 新文件。 @param values 完整值。 */
void save(const std::filesystem::path& path, std::span<const float> values) {
    std::ofstream stream(path, std::ios::binary);
    stream.exceptions(std::ios::badbit | std::ios::failbit);
    stream.write(reinterpret_cast<const char*>(values.data()), values.size_bytes());
    stream.close();
}
/** @brief 覆盖完整有限BF16/F16域、密集网格、范围缩减邻点及随机有限F32。
 * @param library 新库。 @param output 可选新导出目录。
 */
void arithmetic(const std::filesystem::path& library, const std::filesystem::path& output) {
    std::vector<float> values;
    const auto add = [&](float x) {
        if (std::isfinite(x)) {
            values.push_back(x);
        }
    };
    for (uint32_t bits = 0; bits < 65536; ++bits) {
        add(cpu::bf16_to_f32(static_cast<uint16_t>(bits)));
    }
    require(values.size() == 65280, ErrorCode::numerical, "SiLU complete finite BF16 input domain");
    for (uint32_t bits = 0; bits < 65536; ++bits) {
        add(cpu::f16_to_f32(static_cast<uint16_t>(bits)));
    }
    require(values.size() == 65280 + 63488, ErrorCode::numerical, "SiLU complete finite F16 input domain");
    for (int i = -65536; i <= 65536; ++i) {
        add(float(i) / 512.f);
    }
    const float infinity = std::numeric_limits<float>::infinity();
    for (int k = -150; k <= 150; ++k) {
        const float x = (float(k) + .5f) * std::numbers::ln2_v<float>;
        add(x);
        add(std::nextafter(x, infinity));
        add(std::nextafter(x, -infinity));
    }
    for (float x : {0.f,
                    -0.f,
                    0x1p-25f,
                    -0x1p-25f,
                    104.f,
                    -104.f,
                    103.972076416015625f,
                    -103.972076416015625f,
                    16.63553237915039f,
                    -16.63553237915039f}) {
        add(x);
        add(std::nextafter(x, infinity));
        add(std::nextafter(x, -infinity));
    }
    uint64_t state = 0x76583fea15ac420b;
    while (values.size() < 1000000) {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        add(std::bit_cast<float>(uint32_t(state)));
    }
    auto device = take(gpu::MetalMatvec::create(library));
    require(device.stable_silu_math_profile() == gpu::metal_stable_silu_math_profile,
            ErrorCode::unsupported,
            "SiLU explicit math identity missing");
    double maximum = 0;
    {
        auto input = take(device.upload_vector(values));
        auto activation = take(device.silu_stable(input));
        const auto actual = take(device.download(activation));
        maximum = compare(values, actual);
        exact(take(device.download(input)), values);
        if (!output.empty()) {
            require(std::filesystem::create_directory(output), ErrorCode::io, "SiLU capture must be new");
            save(output / "input.f32", values);
            save(output / "output.f32", actual);
        }
        for (size_t n : {1, 3, 4, 31, 32, 33, 63, 64, 65, 127, 128, 129, 896, 1280, 1792, 65537}) {
            std::vector<float> tail(n);
            for (size_t i = 0; i < n; ++i) {
                tail[i] = float(int(i % 257) - 128) / 16;
            }
            auto x = take(device.upload_vector(tail));
            auto y = take(device.silu_stable(x));
            (void)compare(tail, take(device.download(y)));
        }
    }
    require(device.resident_bytes() == 0 && !device.failed(), ErrorCode::numerical, "SiLU arithmetic charge leak");
    std::println("PASS stable SiLU complete finiteBF16=65280 finiteF16=63488 total=1000000 /16 widths /input bits "
                 "unchanged /original bound /signed zero /saturation; max_abs={:.17g}",
                 maximum);
}
/** @brief GPU SiLU、逐项乘法及恒等投影串接，仅下载最后输出。 @param library 新库。 */
void chain(const std::filesystem::path& library) {
    auto device = take(gpu::MetalMatvec::create(library));
    {
        std::array<float, 64> values{};
        std::array<float, 64 * 64> weights{};
        for (size_t i = 0; i < 64; ++i) {
            values[i] = float(int(i) - 32) / 8;
            weights[i * 64 + i] = 1;
        }
        auto x = take(device.upload_vector(values));
        auto activation = take(device.silu_stable(x));
        auto square = take(device.binary(activation, activation, tensor::BinaryOp::multiply));
        auto matrix = take(device.upload(DType::f32, std::as_bytes(std::span(weights)), 64, 64));
        auto projected = take(device.project(matrix, square));
        const auto actual = take(device.download(projected));
        const auto reference = take(cpu::activate(values, cpu::Activation::silu, cpu::PointwiseMath::stable));
        for (size_t i = 0; i < 64; ++i) {
            const float gold = reference[i] * reference[i];
            require(std::isfinite(actual[i]) &&
                        std::abs(double(actual[i]) - gold) <=
                            64 * std::numeric_limits<float>::epsilon() * std::abs(double(gold)) + 1e-42,
                    ErrorCode::numerical,
                    "SiLU resident chain bound");
        }
    }
    require(device.resident_bytes() == 0, ErrorCode::numerical, "SiLU chain charge leak");
    std::println("PASS GPU SiLU->multiply->projection /only final output downloaded");
}
/** @brief 核验所有权、舍入、精确预算、移动、失败状态及旧库能力。 @param library 新库。 @param old 旧库。 */
void controls(const std::filesystem::path& library, const std::filesystem::path& old) {
    const std::array<float, 1> value{.5f};
    auto device = take(gpu::MetalMatvec::create(library));
    auto foreign = take(gpu::MetalMatvec::create(library));
    {
        auto input = take(device.upload_vector(value));
        auto other = take(foreign.upload_vector(value));
        const auto charged = device.resident_bytes();
        require(!device.silu_stable(other) && !device.silu_stable({}) && !device.failed() &&
                    device.resident_bytes() == charged,
                ErrorCode::numerical,
                "SiLU ownership rejection changed state");
        require(std::fesetround(FE_UPWARD) == 0, ErrorCode::unsupported, "SiLU rounding setup");
        const auto rejected = device.silu_stable(input);
        require(std::fesetround(FE_TONEAREST) == 0, ErrorCode::unsupported, "SiLU rounding restore");
        require(!rejected && !device.failed() && device.resident_bytes() == charged,
                ErrorCode::numerical,
                "SiLU rounding preflight changed state");
        auto moved = std::move(device);
        require(device.failed() && !device.has_stable_silu_kernel() && device.stable_silu_math_profile().empty(),
                ErrorCode::numerical,
                "SiLU moved executor metadata");
        (void)compare(value, take(moved.download(take(moved.silu_stable(input)))));
    }
    for (uint64_t budget : {11u, 12u}) {
        auto tight = take(gpu::MetalMatvec::create(library, budget));
        auto input = take(tight.upload_vector(value));
        auto result = tight.silu_stable(input);
        require(bool(result) == (budget == 12) && !tight.failed() && tight.resident_bytes() == (result ? 8u : 4u),
                ErrorCode::numerical,
                "SiLU exact workspace budget");
    }
    auto failed = take(gpu::MetalMatvec::create(library));
    const std::array<float, 1> large{std::numeric_limits<float>::max()};
    auto input = take(failed.upload_vector(large));
    require(!failed.scale(input, 2) && failed.failed() && !failed.silu_stable(input),
            ErrorCode::numerical,
            "SiLU accepted an isolated context");
    if (!old.empty()) {
        auto legacy = take(gpu::MetalMatvec::create(old));
        auto x = take(legacy.upload_vector(value));
        const auto charged = legacy.resident_bytes();
        const auto result = legacy.silu_stable(x);
        require(!legacy.has_stable_silu_kernel() && legacy.stable_silu_math_profile().empty() && !result &&
                    result.error().code == ErrorCode::unsupported && !legacy.failed() &&
                    legacy.resident_bytes() == charged,
                ErrorCode::numerical,
                "SiLU old library rejection changed state");
    }
    std::println("PASS SiLU ownership /rounding /move /exact budget /isolated context /old capability");
}
} // namespace
/** @brief 执行真实GPU SiLU组件测试。 @param argc 参数数。 @param argv LIBRARY [NEW_CAPTURE [OLD_LIBRARY]]。
 * @return 成功0，失败1。
 */
int main(int argc, char** argv) {
    try {
        require(argc >= 2 && argc <= 4, ErrorCode::invalid_argument, "Expected LIBRARY [NEW_CAPTURE [OLD_LIBRARY]]");
        arithmetic(argv[1], argc >= 3 ? std::filesystem::path(argv[2]) : std::filesystem::path{});
        chain(argv[1]);
        controls(argv[1], argc == 4 ? std::filesystem::path(argv[3]) : std::filesystem::path{});
        require(std::fflush(stdout) == 0, ErrorCode::io, "SiLU progress flush");
        test::gpu_runtime_identity(KS_EXPECTED_LLVM_ROOT);
        return 0;
    }
    catch (const std::exception& error) {
        std::println(stderr, "{}", error.what());
        return 1;
    }
}
