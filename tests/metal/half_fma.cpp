/** @file
 * @brief 固定F16单次舍入乘加的完整原始位、双重舍入边界及设备错误隔离验证。 */
#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <format>
#include <fstream>
#include <print>
#include "kernstride/metal_matvec.hpp"
#include "kernstride/quant.hpp"
#include "runtime.hpp"
namespace {
using namespace engine;
/** @brief 提取结果。 @tparam T 类型。 @param r 结果。 @return 成功值。 */
template <class T>
T take(Result<T> r) {
    if (!r) {
        fail(r.error().code, r.error().message);
    }
    return std::move(*r);
}
/** @brief CPU直接F64到F16，避免经由F32中间舍入。 @param x 值。 @return 精确F32表示。 */
float half(double x) {
    return float(static_cast<_Float16>(x));
}
/** @brief CPU参考先转换三个输入，再做F16单次舍入。 @param a 左。 @param b 右。 @param c 加数。 @return 结果。 */
float reference(float a, float b, float c) {
    return half(std::fma(double(half(a)), double(half(b)), double(half(c))));
}
/** @brief 完整原始位比较。 @param a 实际。 @param b 参考。 */
void exact(std::span<const float> a, std::span<const float> b) {
    require(a.size() == b.size(), ErrorCode::numerical, "Half FMA complete shape");
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::bit_cast<uint32_t>(a[i]) != std::bit_cast<uint32_t>(b[i])) {
            fail(ErrorCode::numerical,
                 std::format("Half FMA word{} actual={:08x} cpu={:08x}",
                             i,
                             std::bit_cast<uint32_t>(a[i]),
                             std::bit_cast<uint32_t>(b[i])));
        }
    }
}
/** @brief 保存实际原始数组。 @param p 新路径。 @param x 数据。 */
void save(const std::filesystem::path& p, std::span<const float> x) {
    std::ofstream f(p, std::ios::binary);
    f.write(reinterpret_cast<const char*>(x.data()), std::streamsize(x.size_bytes()));
    f.close();
    require(bool(f), ErrorCode::io, "Half FMA capture close");
}
/** @brief 全有限F16三个位置、宽指数F32采样及双重舍入固定位。 @param lib 库。 @param out 可选新采集目录。 */
void arithmetic(const std::filesystem::path& lib, const std::filesystem::path& out) {
    std::vector<float> a, b, c, cpu;
    uint64_t traps = 0;
    const auto add = [&](float x, float y, float z) {
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) || !std::isfinite(half(x)) ||
            !std::isfinite(half(y)) || !std::isfinite(half(z))) {
            return;
        }
        const float r = reference(x, y, z);
        if (!std::isfinite(r)) {
            return;
        }
        const float wrong = half(std::fma(half(x), half(y), half(z)));
        traps += std::bit_cast<uint32_t>(r) != std::bit_cast<uint32_t>(wrong);
        a.push_back(x);
        b.push_back(y);
        c.push_back(z);
        cpu.push_back(r);
    };
    const float tiny = std::ldexp(1.f, -24);
    add(1.0009765625f, 1.5f, -tiny);
    add(1.0029296875f, 1.5f, tiny);
    require(traps == 2, ErrorCode::numerical, "Half FMA two explicit F32 double-rounding traps");
    add(65504.f, 2.f, -65504.f);
    add(-65504.f, 2.f, 65504.f);
    add(tiny, .5f, tiny);
    add(-tiny, .5f, -tiny);
    for (float x : {0.f, -0.f}) {
        for (float y : {1.f, -1.f}) {
            for (float z : {0.f, -0.f}) {
                add(x, y, z);
            }
        }
    }
    for (uint32_t i = 0; i < 65536; ++i) {
        const float x = cpu::f16_to_f32(uint16_t(i));
        if (std::isfinite(x)) {
            add(x, .25f, .5f);
            add(.25f, x, .5f);
            add(0, 1, x);
        }
    }
    const size_t exhaustive = a.size();
    uint32_t seed = 7919;
    const auto next = [&] {
        seed = seed * 1664525u + 1013904223u;
        return (seed & 1u) ? cpu::f16_to_f32(uint16_t(seed >> 8)) : std::bit_cast<float>(seed);
    };
    while (a.size() < 1000000) {
        const float x = next(), y = next(), z = next();
        add(x, y, z);
    }
    auto g = take(gpu::MetalMatvec::create(lib));
    require(g.has_half_fma_kernel() && g.half_fma_math_profile() == gpu::metal_half_fma_math_profile,
            ErrorCode::unsupported,
            "Half FMA capability/profile");
    {
        auto x = take(g.upload_vector(a)), y = take(g.upload_vector(b)), z = take(g.upload_vector(c));
        const auto charge = g.resident_bytes();
        auto result = take(g.half_fused_multiply_add(x, y, z));
        auto actual = take(g.download(result));
        exact(actual, cpu);
        exact(take(g.download(x)), a);
        exact(take(g.download(y)), b);
        exact(take(g.download(z)), c);
        require(g.resident_bytes() == charge + a.size() * 4, ErrorCode::numerical, "Half FMA persistent output charge");
        for (size_t count : {1, 2, 3, 31, 32, 33, 63, 64, 65, 127, 128, 129, 65537}) {
            auto p = take(g.upload_vector(std::span(a).first(count))),
                 q = take(g.upload_vector(std::span(b).first(count))),
                 r = take(g.upload_vector(std::span(c).first(count)));
            exact(take(g.download(take(g.half_fused_multiply_add(p, q, r)))), std::span(cpu).first(count));
        }
        if (!out.empty()) {
            require(std::filesystem::create_directory(out), ErrorCode::io, "Half FMA new capture directory");
            save(out / "a.f32", a);
            save(out / "b.f32", b);
            save(out / "c.f32", c);
            save(out / "cpu.f32", cpu);
            save(out / "gpu.f32", actual);
            std::ofstream f(out / "manifest.json");
            f << json::dump(
                     json::Value(json::Value::Object{{"profile", json::Value(std::string(g.half_fma_math_profile()))},
                                                     {"values", json::number(uint64_t(a.size()))},
                                                     {"all_finite_f16_in_each_input", json::Value(true)},
                                                     {"double_rounding_traps", json::number(traps)},
                                                     {"whole_model_acceptance", json::Value(false)}}))
              << '\n';
            f.close();
            require(bool(f), ErrorCode::io, "Half FMA manifest close");
        }
    }
    require(!g.failed() && g.resident_bytes() == 0, ErrorCode::numerical, "Half FMA arithmetic lifetime");
    std::println("PASS Half FMA values=1000000 exhaustive_prefix={} double_rounding_traps={} /complete CPU bits /13 "
                 "tails /readonly",
                 exhaustive,
                 traps);
}
/** @brief 所有权/形状/舍入/预算/旧库及两种提交后溢出。 @param lib 新库。 @param old 可选旧库。 */
void contracts(const std::filesystem::path& lib, const std::filesystem::path& old) {
    auto g = take(gpu::MetalMatvec::create(lib));
    auto x = take(g.upload_vector(std::array{1.f, 2.f}));
    auto short_x = take(g.upload_vector(std::array{1.f}));
    auto other = take(gpu::MetalMatvec::create(lib));
    auto foreign = take(other.upload_vector(std::array{1.f, 2.f}));
    const auto charge = g.resident_bytes();
    require(!g.half_fused_multiply_add({}, x, x) && !g.half_fused_multiply_add(x, short_x, x) &&
                !g.half_fused_multiply_add(x, x, short_x) && !g.half_fused_multiply_add(foreign, x, x) &&
                !g.half_fused_multiply_add(x, foreign, x) && !g.half_fused_multiply_add(x, x, foreign) && !g.failed() &&
                g.resident_bytes() == charge,
            ErrorCode::numerical,
            "Half FMA healthy preflight");
    const int mode = std::fegetround();
    require(std::fesetround(FE_DOWNWARD) == 0, ErrorCode::unsupported, "Half FMA change rounding");
    const auto rejected = g.half_fused_multiply_add(x, x, x);
    require(std::fesetround(mode) == 0, ErrorCode::unsupported, "Half FMA restore rounding");
    require(!rejected && !g.failed(), ErrorCode::numerical, "Half FMA rounding refusal");
    for (uint64_t budget : {19, 20}) {
        auto d = take(gpu::MetalMatvec::create(lib, budget));
        auto v = take(d.upload_vector(std::array{1.f, 2.f}));
        auto r = d.half_fused_multiply_add(v, v, v);
        require(bool(r) == (budget == 20) && !d.failed(), ErrorCode::numerical, "Half FMA exact workspace boundary");
        if (r) {
            exact(take(d.download(*r)), std::array{2.f, 6.f});
        }
    }
    for (bool conversion : {false, true}) {
        auto d = take(gpu::MetalMatvec::create(lib));
        auto a = take(d.upload_vector(std::array{conversion ? 70000.f : 65504.f}));
        auto b = take(d.upload_vector(std::array{2.f})), c = take(d.upload_vector(std::array{0.f}));
        const auto before = d.resident_bytes();
        auto r = d.half_fused_multiply_add(a, b, c);
        require(!r && r.error().code == ErrorCode::numerical && d.failed() && d.resident_bytes() == before &&
                    !d.download(a),
                ErrorCode::numerical,
                "Half FMA submitted conversion/result failure isolation");
    }
    if (!old.empty()) {
        auto d = take(gpu::MetalMatvec::create(old));
        auto v = take(d.upload_vector(std::array{1.f}));
        const auto r = d.half_fused_multiply_add(v, v, v);
        require(!d.has_half_fma_kernel() && d.half_fma_math_profile().empty() && !r &&
                    r.error().code == ErrorCode::unsupported && !d.failed(),
                ErrorCode::numerical,
                "Half FMA old library capability");
    }
    std::println("PASS Half FMA healthy ownership shape rounding budget /two numerical faults /old capability");
}
} // namespace
/** @brief F16算术组件验证。 @param argc 参数数。 @param argv LIB [OLD [NEW_CAPTURE]]。 @return 成功零。 */
int main(int argc, char** argv) {
    try {
        require(argc >= 2 && argc <= 4, ErrorCode::invalid_argument, "Expected LIB [OLD [NEW_CAPTURE]]");
        arithmetic(argv[1], argc == 4 ? argv[3] : "");
        contracts(argv[1], argc >= 3 ? argv[2] : "");
        test::gpu_runtime_identity(KS_EXPECTED_LLVM_ROOT);
        return 0;
    }
    catch (const std::exception& e) {
        std::println(stderr, "{}", e.what());
        return 1;
    }
}
