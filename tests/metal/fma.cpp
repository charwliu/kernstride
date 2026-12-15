/** @file
 * @brief 严格常驻F32融合乘加的ARM完整位比较、边界、资源拒绝和提交后隔离。
 */
#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <format>
#include <fstream>
#include <limits>
#include <print>
#include "kernstride/metal_matvec.hpp"
#include "runtime.hpp"

namespace {
using namespace engine;
/** @brief 提取成功值。 @tparam T 结果类型。 @param value 结果。 @return 成功值。 */
template <class T>
T take(Result<T> value) {
    if (!value) {
        fail(value.error().code, value.error().message);
    }
    return std::move(*value);
}
/** @brief 逐项比较完整原始位。 @param own GPU结果。 @param gold 独立ARM结果。 */
void exact(std::span<const float> own, std::span<const float> gold) {
    require(own.size() == gold.size(), ErrorCode::numerical, "FMA complete size differs");
    for (size_t i = 0; i < own.size(); ++i) {
        require(std::bit_cast<uint32_t>(own[i]) == std::bit_cast<uint32_t>(gold[i]),
                ErrorCode::numerical,
                std::format("FMA mismatch {} actual {:08x} expected {:08x}",
                            i,
                            std::bit_cast<uint32_t>(own[i]),
                            std::bit_cast<uint32_t>(gold[i])));
    }
}
/** @brief 写入原始F32采集，全部检查写入与关闭。 @param path 新文件。 @param values 完整数组。 */
void save(const std::filesystem::path& path, std::span<const float> values) {
    std::ofstream file(path, std::ios::binary);
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file.write(reinterpret_cast<const char*>(values.data()), values.size_bytes());
    file.close();
}
/** @brief 生成跨指数随机有限位和融合特有边界，对照ARM并可导出独立整数审计。
 * @param library 离线库。 @param output 可选新目录。
 */
void arithmetic(const std::filesystem::path& library, const std::filesystem::path& output) {
    constexpr size_t count = 1000000;
    std::vector<float> a, b, c, expected;
    const auto add = [&](float x, float y, float z) {
        const float result = std::fma(x, y, z);
        if (std::isfinite(x) && std::isfinite(y) && std::isfinite(z) && std::isfinite(result)) {
            a.push_back(x);
            b.push_back(y);
            c.push_back(z);
            expected.push_back(result);
        }
    };
    const float maximum = std::numeric_limits<float>::max(), tiny = std::numeric_limits<float>::denorm_min();
    add(maximum, 2, -maximum);
    add(std::ldexp(1.f, 127), 2, -maximum);
    add(tiny, .5f, tiny);
    add(-tiny, .5f, -tiny);
    add(std::bit_cast<float>(0x3f800001u), std::bit_cast<float>(0x3f7ffffeu), -1);
    const float halfway = std::ldexp(1.f, -24);
    add(1, 1, halfway);
    add(std::nextafter(1.f, 2.f), 1, halfway);
    add(1, 1, std::nextafter(halfway, 1.f));
    add(1, 1, std::nextafter(halfway, 0.f));
    add(1, 1, -std::ldexp(1.f, -25));
    add(std::nextafter(1.f, 0.f), 1, -std::ldexp(1.f, -25));
    add(-tiny, .5f, std::numeric_limits<float>::min());
    add(tiny, .5f, -std::numeric_limits<float>::min());
    add(tiny, .5f, 0);
    add(-tiny, .5f, -0.f);
    for (float x : {0.f, -0.f}) {
        for (float y : {1.f, -1.f}) {
            for (float z : {0.f, -0.f}) {
                add(x, y, z);
            }
        }
    }
    add(1.0f, 1.0f, -1.0f);
    add(-1.0f, 1.0f, 1.0f);
    add(tiny, maximum, tiny);
    add(std::numeric_limits<float>::min(), std::numeric_limits<float>::min(), -0.f);
    // 原生正常域的内外边界；非零残差2^-126必须走原生，2^-127必须保留次正规回退。
    for (uint32_t sum : {173u, 174u, 378u, 379u}) {
        const uint32_t ea = sum / 2, eb = sum - ea;
        for (uint32_t sign : {0u, 0x80000000u}) {
            const float x = std::bit_cast<float>(sign | (ea << 23) | 1u);
            const float y = std::bit_cast<float>((eb << 23) | 1u);
            volatile float product = x * y;
            add(x, y, -product);
        }
    }
    for (uint32_t exponent : {23u, 24u, 252u, 253u}) {
        for (uint32_t sign : {0u, 0x80000000u}) {
            add(1.0f, 1.0f, std::bit_cast<float>(sign | (exponent << 23)));
        }
    }
    // c=0触发同一个乘法助手，覆盖正常乘积域128..380两侧、正负号和尾数极值。
    for (uint32_t sum : {127u, 128u, 380u, 381u}) {
        const uint32_t ea = sum / 2, eb = sum - ea;
        for (uint32_t sign : {0u, 0x80000000u}) {
            for (uint32_t fraction : {0u, 0x7fffffu}) {
                add(std::bit_cast<float>(sign | (ea << 23) | fraction),
                    std::bit_cast<float>((eb << 23) | fraction),
                    0.0f);
            }
        }
    }
    uint64_t state = 0xe315a23c9b721641;
    const auto next = [&] {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        return std::bit_cast<float>(uint32_t(state));
    };
    while (a.size() < count) {
        const float x = next(), y = next(), z = next();
        add(x, y, z);
    }
    auto device = take(gpu::MetalMatvec::create(library));
    require(device.has_fma_kernel(), ErrorCode::unsupported, "new FMA library required");
    {
        auto x = take(device.upload_vector(a)), y = take(device.upload_vector(b)), z = take(device.upload_vector(c));
        auto result = take(device.fused_multiply_add(x, y, z));
        const auto actual = take(device.download(result));
        exact(actual, expected);
        exact(take(device.download(x)), a);
        exact(take(device.download(y)), b);
        exact(take(device.download(z)), c);
        if (!output.empty()) {
            require(std::filesystem::create_directory(output), ErrorCode::io, "FMA capture must be a new directory");
            save(output / "a.f32", a);
            save(output / "b.f32", b);
            save(output / "c.f32", c);
            save(output / "output.f32", actual);
        }
        for (size_t width : {1, 3, 31, 63, 64, 65, 127, 128, 129, 1024, 65537}) {
            auto tail_a = take(device.upload_vector(std::span(a).first(width)));
            auto tail_b = take(device.upload_vector(std::span(b).first(width)));
            auto tail_c = take(device.upload_vector(std::span(c).first(width)));
            auto tail = take(device.fused_multiply_add(tail_a, tail_b, tail_c));
            exact(take(device.download(tail)), std::span(expected).first(width));
        }
    }
    require(device.resident_bytes() == 0 && !device.failed(), ErrorCode::numerical, "FMA arithmetic charge leak");
    std::println("PASS FMA native ARM complete bits values=1000000 /11 widths/subnormal/signed "
                 "zero/cancellation/intermediate overflow/inputs unchanged");
}
/** @brief FMA、RMS和投影保持设备值，只下载最终结果。 @param library 离线库。 */
void chain(const std::filesystem::path& library) {
    auto device = take(gpu::MetalMatvec::create(library));
    {
        std::array<float, 64> a{}, b{}, c{};
        std::array<float, 64 * 64> weights{};
        std::vector<float> expected;
        for (size_t i = 0; i < 64; ++i) {
            a[i] = float(int(i % 17) - 8) / 8;
            b[i] = .25f;
            c[i] = .5f;
            weights[i * 64 + i] = 1;
            expected.push_back(std::fma(a[i], b[i], c[i]));
        }
        auto x = take(device.upload_vector(a)), y = take(device.upload_vector(b)), z = take(device.upload_vector(c));
        auto matrix = take(device.upload(DType::f32, std::as_bytes(std::span(weights)), 64, 64));
        auto first = take(device.fused_multiply_add(x, y, z));
        auto norm = take(device.rms_norm(first, nullptr, {1e-6f, tensor::RmsMath::sequential_f32}));
        auto projected = take(device.project(matrix, norm));
        auto last = take(device.fused_multiply_add(projected, y, z));
        expected = take(cpu::rms_norm(expected, {}, 1e-6f, cpu::Gain::none, cpu::RmsReduction::f32));
        for (size_t i = 0; i < 64; ++i) {
            expected[i] = std::fma(expected[i], b[i], c[i]);
        }
        exact(take(device.download(last)), expected);
    }
    require(device.resident_bytes() == 0, ErrorCode::numerical, "FMA chain charge leak");
    std::println("PASS FMA->RMS->projection->FMA /only final F32 download/all charges returned");
}
/** @brief 检查所有权/形状/舍入、精确预算、移动和提交后溢出。 @param library 新库。 @param old 可选旧库。 */
void contracts(const std::filesystem::path& library, const std::filesystem::path& old) {
    auto device = take(gpu::MetalMatvec::create(library));
    auto x = take(device.upload_vector(std::array{1.f, 2.f}));
    auto short_input = take(device.upload_vector(std::array{1.f}));
    auto other = take(gpu::MetalMatvec::create(library));
    auto foreign = take(other.upload_vector(std::array{1.f, 2.f}));
    const auto charge = device.resident_bytes();
    require(!device.fused_multiply_add({}, x, x) && !device.fused_multiply_add(x, short_input, x) &&
                !device.fused_multiply_add(x, x, short_input) && !device.fused_multiply_add(foreign, x, x) &&
                !device.fused_multiply_add(x, foreign, x) && !device.fused_multiply_add(x, x, foreign) &&
                !device.failed() && device.resident_bytes() == charge,
            ErrorCode::numerical,
            "FMA preflight damage");
    const int rounding = std::fegetround();
    require(std::fesetround(FE_UPWARD) == 0, ErrorCode::unsupported, "FMA set rounding");
    const auto refused = device.fused_multiply_add(x, x, x);
    require(std::fesetround(rounding) == 0, ErrorCode::unsupported, "FMA restore rounding");
    require(!refused && refused.error().code == ErrorCode::unsupported && !device.failed(),
            ErrorCode::numerical,
            "FMA rounding refusal");
    auto moved = std::move(device);
    require(
        !device.has_fma_kernel() && !device.fused_multiply_add(x, x, x), ErrorCode::numerical, "FMA moved executor");
    exact(take(moved.download(take(moved.fused_multiply_add(x, x, x)))), std::array{2.f, 6.f});
    for (uint64_t budget : {19, 20}) {
        auto limited = take(gpu::MetalMatvec::create(library, budget));
        auto a = take(limited.upload_vector(std::array{1.f})), b = take(limited.upload_vector(std::array{2.f})),
             c = take(limited.upload_vector(std::array{3.f}));
        auto result = limited.fused_multiply_add(a, b, c);
        if (budget == 19) {
            require(!result && result.error().code == ErrorCode::resource_limit && !limited.failed() &&
                        limited.resident_bytes() == 12,
                    ErrorCode::numerical,
                    "FMA status-inclusive budget refusal");
        } else {
            exact(take(limited.download(take(std::move(result)))), std::array{5.f});
        }
    }
    auto huge = take(moved.upload_vector(std::array{std::numeric_limits<float>::max(), 1.f}));
    const auto before = moved.resident_bytes();
    const auto overflow = moved.fused_multiply_add(huge, x, huge);
    require(!overflow && overflow.error().code == ErrorCode::numerical && moved.failed() &&
                moved.resident_bytes() == before && !moved.download(x) && !moved.fused_multiply_add(x, x, x),
            ErrorCode::numerical,
            "FMA submitted failure isolation");
    // 指数和381、最大尾数的正负乘积溢出：有限结果生成器不会保留这些拒绝例。
    for (uint32_t sign : {0u, 0x80000000u}) {
        auto edge = take(gpu::MetalMatvec::create(library));
        auto left = take(edge.upload_vector(std::array{std::bit_cast<float>(sign | (190u << 23) | 0x7fffffu)}));
        auto right = take(edge.upload_vector(std::array{std::bit_cast<float>((191u << 23) | 0x7fffffu)}));
        auto zero = take(edge.upload_vector(std::array{0.0f}));
        const auto charge = edge.resident_bytes();
        const auto result = edge.fused_multiply_add(left, right, zero);
        require(!result && result.error().code == ErrorCode::numerical && edge.failed() &&
                    edge.resident_bytes() == charge && !edge.download(left),
                ErrorCode::numerical,
                "Exponent381 multiply overflow must preserve numerical quarantine");
    }
    if (!old.empty()) {
        auto legacy = take(gpu::MetalMatvec::create(old));
        auto a = take(legacy.upload_vector(std::array{1.f}));
        const auto missing = legacy.fused_multiply_add(a, a, a);
        require(!legacy.has_fma_kernel() && !missing && missing.error().code == ErrorCode::unsupported &&
                    !legacy.failed() && legacy.resident_bytes() == 4,
                ErrorCode::numerical,
                "FMA old library refusal");
    }
    std::println("PASS FMA ownership/shape/move/rounding/exact budget/real overflow/isolation; old library checked={}",
                 !old.empty());
}
} // namespace
/** @brief 运行真实GPU FMA检查。 @param argc 参数数。 @param argv LIBRARY [LEGACY_LIBRARY [NEW_CAPTURE]]。 @return
 * 成功零。 */
int main(int argc, char** argv) {
    try {
        require(argc >= 2 && argc <= 4, ErrorCode::invalid_argument, "LIBRARY [LEGACY_LIBRARY [NEW_CAPTURE]]");
        require(std::fegetround() == FE_TONEAREST, ErrorCode::unsupported, "FMA nearest-even profile required");
        arithmetic(argv[1], argc == 4 ? std::filesystem::path(argv[3]) : std::filesystem::path{});
        chain(argv[1]);
        contracts(argv[1], argc >= 3 ? std::filesystem::path(argv[2]) : std::filesystem::path{});
        test::gpu_runtime_identity(KS_EXPECTED_LLVM_ROOT);
        return 0;
    }
    catch (const std::exception& error) {
        std::println(stderr, "{}", error.what());
        return 1;
    }
}
