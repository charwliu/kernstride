/** @file
 * @brief 逐头广播RMS的完整CPU位比较、epsilon边界与提交后隔离验证。 */
#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstdio>
#include <format>
#include <fstream>
#include <limits>
#include <print>
#include "../../src/metal/tensor_dispatch_internal.hpp"
#include "kernstride/metal_matvec.hpp"
#include "runtime.hpp"
namespace {
using namespace engine;
/** @brief 提取成功值。 @tparam T 类型。 @param r 结果。 @return 成功值。 */
template <class T>
T take(Result<T> r) {
    if (!r) {
        fail(r.error().code, r.error().message);
    }
    return std::move(*r);
}
/** @brief 包括符号零的完整位比较。 @param a 实际值。 @param b 期望值。 */
void exact(std::span<const float> a, std::span<const float> b) {
    require(a.size() == b.size(), ErrorCode::numerical, "Head RMS compare shape");
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::bit_cast<uint32_t>(a[i]) != std::bit_cast<uint32_t>(b[i])) {
            fail(ErrorCode::numerical,
                 std::format("Head RMS bits index{} actual{:08x} expected{:08x}",
                             i,
                             std::bit_cast<uint32_t>(a[i]),
                             std::bit_cast<uint32_t>(b[i])));
        }
    }
}
/** @brief 原始位写入。 @param p 新路径。 @param x 完整数组。 */
void save(const std::filesystem::path& p, std::span<const float> x) {
    static_assert(std::endian::native == std::endian::little);
    std::ofstream f(p, std::ios::binary);
    f.write(reinterpret_cast<const char*>(x.data()), std::streamsize(x.size_bytes()));
    f.close();
    require(bool(f), ErrorCode::io, "Head RMS capture write");
}
/** @brief 固定合成案例及明确归约。 */
struct Case {
    gpu::MetalHeadNormShape shape; ///< 词元及头数。
    float epsilon;                 ///< 原始epsilon。
    cpu::RmsReduction reduction;   ///< 明确归约。
};
/** @brief 十二个可独立重建的案例。 */
constexpr std::array cases{Case{{1, 1}, 1e-6f, cpu::RmsReduction::f32},
                           Case{{1, 1}, 1e-6f, cpu::RmsReduction::f64_sum},
                           Case{{7, 3}, 1e-6f, cpu::RmsReduction::f32},
                           Case{{7, 3}, 1e-6f, cpu::RmsReduction::f64_sum},
                           Case{{129, 32}, 1e-6f, cpu::RmsReduction::f32},
                           Case{{129, 32}, 1e-6f, cpu::RmsReduction::f64_sum},
                           Case{{4, 5}, .125f, cpu::RmsReduction::f64_sum},
                           Case{{1, 1}, 1e-6f, cpu::RmsReduction::f64_sum},
                           Case{{1, 1}, std::numeric_limits<float>::max(), cpu::RmsReduction::f32},
                           Case{{4096, 1}, 1e-6f, cpu::RmsReduction::f64_sum},
                           Case{{1, 2}, std::bit_cast<float>(1u), cpu::RmsReduction::f32},
                           Case{{1, 2}, std::bit_cast<float>(1u), cpu::RmsReduction::f64_sum}};
/** @brief 主机测试输入。 */
struct Inputs {
    std::vector<float> x;    ///< 连续头。
    std::vector<float> gain; ///< 广播128项增益。
};
/** @brief 构造逐坐标不同且含负零的增益。 @param id 案例号。 @return 输入。 */
Inputs inputs(size_t id) {
    const auto s = cases[id].shape;
    Inputs out{std::vector<float>(size_t(s.tokens) * s.heads * 128), std::vector<float>(128)};
    uint32_t seed = uint32_t((id + 1) * 7919);
    for (auto& x : out.x) {
        seed = seed * 1664525u + 1013904223u;
        x = std::bit_cast<float>(0x3f000000u | (seed & 0x7fffffu)) - .75f;
    }
    for (size_t i = 0; i < 128; ++i) {
        out.gain[i] = float(int((i * 11 + id * 3) % 23) - 11) * .125f;
    }
    out.gain[0] = -0.f;
    out.gain[1] = 0.f;
    if (id < 2 || id >= 10) {
        for (size_t i = 0; i < out.x.size(); ++i) {
            constexpr std::array words{0u, 0x80000000u, 1u, 0x80000001u};
            out.x[i] = std::bit_cast<float>(words[i % 4]);
        }
    }
    if (id == 7) {
        for (size_t i = 0; i < out.x.size(); ++i) {
            out.x[i] = i % 2 ? -1e19f : 1e19f;
        }
    }
    if (id >= 10) {
        out.gain[0] = std::numeric_limits<float>::max();
        out.gain[1] = -std::numeric_limits<float>::max();
    }
    return out;
}
/** @brief 既有CPU逐头对照。 @param c 配置。 @param x 输入。 @return 完整结果。 */
std::vector<float> reference(Case c, const Inputs& x) {
    std::vector<float> out;
    out.reserve(x.x.size());
    for (size_t i = 0; i < x.x.size(); i += 128) {
        auto y =
            take(cpu::rms_norm(std::span(x.x).subspan(i, 128), x.gain, c.epsilon, cpu::Gain::ordinary, c.reduction));
        out.insert(out.end(), y.begin(), y.end());
    }
    return out;
}
/** @brief 完整位比较与原始GPU结果归档。 @param lib 库。 @param id 案例。 @param capture 可选目录。 */
void compare(const std::filesystem::path& lib, size_t id, const std::filesystem::path& capture) {
    const auto c = cases[id];
    const auto x = inputs(id);
    const auto expected = reference(c, x);
    auto g = take(gpu::MetalMatvec::create(lib));
    require(g.has_head_norm_kernel() && !g.head_norm_math_profile(gpu::detail::rms_math(c.reduction)).empty(),
            ErrorCode::unsupported,
            "Head RMS capability/profile");
    {
        auto a = take(g.upload_vector(x.x)), w = take(g.upload_vector(x.gain));
        const auto charged = g.resident_bytes();
        auto out = take(g.head_rms_norm(c.shape, a, w, 128, {c.epsilon, gpu::detail::rms_math(c.reduction)}));
        require(g.resident_bytes() == charged + x.x.size() * 4, ErrorCode::numerical, "Head RMS output budget");
        const auto y = take(g.download(out));
        exact(y, expected);
        exact(take(g.download(a)), x.x);
        exact(take(g.download(w)), x.gain);
        if (!capture.empty()) {
            const auto p = std::format("case{}-", id);
            save(capture / (p + "input.f32"), x.x);
            save(capture / (p + "gain.f32"), x.gain);
            save(capture / (p + "output.f32"), y);
        }
    }
    require(g.resident_bytes() == 0, ErrorCode::numerical, "Head RMS budget release");
    std::println("PASS head RMS case={} complete CPU bits /broadcast gain /readonly", id);
}
/** @brief 前置错误和合法配置数值错误。 @param lib 新库。 @param old 旧库。 */
void controls(const std::filesystem::path& lib, const std::filesystem::path& old) {
    auto g = take(gpu::MetalMatvec::create(lib));
    auto x = inputs(0);
    auto a = take(g.upload_vector(x.x)), w = take(g.upload_vector(x.gain));
    const auto charged = g.resident_bytes();
    const auto run =
        [&](gpu::MetalHeadNormShape s, float eps = 1e-6f, tensor::RmsMath mode = tensor::RmsMath::f64_sum) {
            return g.head_rms_norm(s, a, w, 128, {eps, mode});
        };
    for (auto s : {gpu::MetalHeadNormShape{0, 1}, {4097, 1}, {1, 0}, {1, UINT32_MAX}, {2, 1}}) {
        require(
            !run(s) && !g.failed() && g.resident_bytes() == charged, ErrorCode::numerical, "Head RMS shape preflight");
    }
    for (float eps :
         {0.f, -0.f, -1.f, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
        require(!run({1, 1}, eps) && !g.failed(), ErrorCode::numerical, "Head RMS epsilon preflight");
    }
    require(!run({1, 1}, 1e-6f, tensor::RmsMath::arm_cascade_f32) &&
                g.head_norm_math_profile(tensor::RmsMath::arm_cascade_f32).empty() && !g.failed(),
            ErrorCode::numerical,
            "Head RMS reduction preflight");
    auto short_gain = take(g.upload_vector(std::array{1.f}));
    require(!g.head_rms_norm({1, 1}, a, short_gain, 128, {1e-6f, tensor::RmsMath::f64_sum}),
            ErrorCode::numerical,
            "Head RMS gain shape");
    gpu::MetalVector empty;
    require(!g.head_rms_norm({1, 1}, empty, w, 128, {1e-6f, tensor::RmsMath::f64_sum}),
            ErrorCode::numerical,
            "Head RMS empty");
    auto other = take(gpu::MetalMatvec::create(lib));
    auto foreign = take(other.upload_vector(x.gain));
    require(!g.head_rms_norm({1, 1}, a, foreign, 128, {1e-6f, tensor::RmsMath::f64_sum}) && !g.failed(),
            ErrorCode::numerical,
            "Head RMS foreign gain");
    require(std::fesetround(FE_DOWNWARD) == 0, ErrorCode::unsupported, "Head RMS rounding setup");
    auto r = run({1, 1});
    require(std::fesetround(FE_TONEAREST) == 0, ErrorCode::unsupported, "Head RMS rounding restore");
    require(!r && r.error().code == ErrorCode::unsupported && !g.failed(),
            ErrorCode::numerical,
            "Head RMS rounding accepted");
    const auto needed = x.x.size() * 4 + 4;
    auto small = take(gpu::MetalMatvec::create(lib, charged + needed - 1));
    auto sa = take(small.upload_vector(x.x)), sw = take(small.upload_vector(x.gain));
    require(!small.head_rms_norm({1, 1}, sa, sw, 128, {1e-6f, tensor::RmsMath::f64_sum}) && !small.failed() &&
                small.resident_bytes() == charged,
            ErrorCode::numerical,
            "Head RMS one byte short");
    auto tight = take(gpu::MetalMatvec::create(lib, charged + needed));
    auto ta = take(tight.upload_vector(x.x)), tw = take(tight.upload_vector(x.gain));
    {
        auto out = take(tight.head_rms_norm({1, 1}, ta, tw, 128, {1e-6f, tensor::RmsMath::f64_sum}));
        require(tight.resident_bytes() == charged + needed - 4, ErrorCode::numerical, "Head RMS exact budget");
    }
    require(tight.resident_bytes() == charged, ErrorCode::numerical, "Head RMS exact release");
    auto moved = std::move(g);
    require(!g.has_head_norm_kernel() && g.head_norm_math_profile(tensor::RmsMath::f64_sum).empty() && !run({1, 1}),
            ErrorCode::numerical,
            "Head RMS moved");
    {
        auto out = take(moved.head_rms_norm({1, 1}, a, w, 128, {1e-6f, tensor::RmsMath::f64_sum}));
    }
    for (unsigned fault = 0; fault < 4; ++fault) {
        auto bad = take(gpu::MetalMatvec::create(lib));
        Inputs bx{std::vector<float>(128, 0), std::vector<float>(128, 1)};
        auto mode = cpu::RmsReduction::f64_sum;
        float eps = 1e-6f;
        if (fault == 0) {
            bx.x[0] = std::numeric_limits<float>::max();
        }
        if (fault == 1) {
            std::fill(bx.x.begin(), bx.x.end(), 1e19f);
            mode = cpu::RmsReduction::f32;
        }
        if (fault == 2) {
            std::fill(bx.x.begin(), bx.x.end(), std::bit_cast<float>(0x5f7fffffu));
            eps = std::numeric_limits<float>::max();
        }
        if (fault == 3) {
            bx.x[0] = 1;
            bx.gain[0] = std::numeric_limits<float>::max();
        }
        auto cpu = cpu::rms_norm(bx.x, bx.gain, eps, cpu::Gain::ordinary, mode);
        require(
            !cpu && cpu.error().code == ErrorCode::numerical, ErrorCode::numerical, "Head RMS fault must match CPU");
        auto ba = take(bad.upload_vector(bx.x)), bw = take(bad.upload_vector(bx.gain));
        const auto before = bad.resident_bytes();
        auto result = bad.head_rms_norm({1, 1}, ba, bw, 128, {eps, gpu::detail::rms_math(mode)});
        require(!result && result.error().code == ErrorCode::numerical && bad.failed() &&
                    bad.resident_bytes() == before && !bad.download(ba),
                ErrorCode::numerical,
                "Head RMS submitted isolation");
    }
    if (!old.empty()) {
        auto legacy = take(gpu::MetalMatvec::create(old));
        auto la = take(legacy.upload_vector(x.x)), lw = take(legacy.upload_vector(x.gain));
        auto result = legacy.head_rms_norm({1, 1}, la, lw, 128, {1e-6f, tensor::RmsMath::f64_sum});
        require(!legacy.has_head_norm_kernel() && legacy.head_norm_math_profile(tensor::RmsMath::f64_sum).empty() &&
                    !result && result.error().code == ErrorCode::unsupported && !legacy.failed(),
                ErrorCode::numerical,
                "Head RMS old capability");
    }
    std::println("PASS head RMS parameters /ownership /rounding /budget /move /four numerical faults /old capability");
}
} // namespace
/** @brief 验证入口。 @param argc 参数数。 @param argv LIBRARY [OLD_LIBRARY [CAPTURE]]。 @return 成功0。 */
int main(int argc, char** argv) {
    try {
        require(argc >= 2 && argc <= 4, ErrorCode::invalid_argument, "Expected LIBRARY [OLD_LIBRARY [CAPTURE]]");
        const std::filesystem::path lib = argv[1], old = argc >= 3 ? argv[2] : "", capture = argc == 4 ? argv[3] : "";
        if (!capture.empty()) {
            require(std::filesystem::create_directory(capture), ErrorCode::io, "Head RMS capture exists");
        }
        for (size_t i = 0; i < cases.size(); ++i) {
            compare(lib, i, capture);
        }
        controls(lib, old);
        test::gpu_runtime_identity(KS_EXPECTED_LLVM_ROOT);
        if (!capture.empty()) {
            std::string entries = "[";
            for (size_t i = 0; i < cases.size(); ++i) {
                const auto c = cases[i];
                if (i) {
                    entries += ",";
                }
                entries += std::format("[{},{},{},{}]",
                                       c.shape.tokens,
                                       c.shape.heads,
                                       std::bit_cast<uint32_t>(c.epsilon),
                                       c.reduction == cpu::RmsReduction::f64_sum ? 1 : 0);
            }
            entries += "]";
            const auto text = std::format(
                R"({{"schema":"metal-head-norm-capture-v1","profiles":["{}","{}"],"cases":{},"dtype":"F32LE","output_source":"gpu-download","qwen_model_integration":false}})",
                gpu::metal_head_norm_f32_math_profile,
                gpu::metal_head_norm_f64_math_profile,
                entries);
            std::ofstream f(capture / "manifest.json", std::ios::binary);
            f.write(text.data(), std::streamsize(text.size()));
            f.close();
            require(bool(f), ErrorCode::io, "Head RMS manifest write");
        }
        return 0;
    }
    catch (const std::exception& e) {
        std::println(stderr, "{}", e.what());
        return 1;
    }
}
