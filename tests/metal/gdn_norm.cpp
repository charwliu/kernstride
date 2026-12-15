/** @file
 * @brief GDN Q/K归一化与V分离的完整位比较、GPU串接、预算及错误隔离验证。 */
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
#include "kernstride/gated_delta.hpp"
#include "kernstride/metal_matvec.hpp"
#include "runtime.hpp"

namespace {
using namespace engine;
constexpr tensor::GdnNormMath gdn_math(cpu::RmsReduction reduction) {
    return reduction == cpu::RmsReduction::f64_sum ? tensor::GdnNormMath::f64_sum : tensor::GdnNormMath::sequential_f32;
}

/** @brief 提取成功值。 @tparam T 结果类型。 @param r 结果。 @return 拥有的成功值。 */
template <class T>
T take(Result<T> r) {
    if (!r) {
        fail(r.error().code, r.error().message);
    }
    return std::move(*r);
}
/** @brief 逐位比较包括符号零。 @param a 实际值。 @param b 期望值。 */
void exact(std::span<const float> a, std::span<const float> b) {
    require(a.size() == b.size(), ErrorCode::numerical, "GDN norm comparison shape");
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::bit_cast<uint32_t>(a[i]) != std::bit_cast<uint32_t>(b[i])) {
            fail(ErrorCode::numerical,
                 std::format("GDN norm bits index{} actual{:08x} expected{:08x}",
                             i,
                             std::bit_cast<uint32_t>(a[i]),
                             std::bit_cast<uint32_t>(b[i])));
        }
    }
}
/** @brief 保存实际原始位。 @param path 新目录中的文件。 @param x 完整数组。 */
void save(const std::filesystem::path& path, std::span<const float> x) {
    static_assert(std::endian::native == std::endian::little);
    std::ofstream stream(path, std::ios::binary);
    stream.write(reinterpret_cast<const char*>(x.data()), std::streamsize(x.size_bytes()));
    stream.close();
    require(bool(stream), ErrorCode::io, "GDN norm capture write");
}
/** @brief 单个明确数值配置，不共用F32直接式与F64 RMS的预期结果。 */
struct Case {
    gpu::MetalDeltaShape shape;  ///< 单序列头形状。
    float epsilon;               ///< 原始F32稳定项。
    cpu::RmsReduction reduction; ///< 明确归约配置。
};
/** @brief 固定、可独立重建的十二个合成案例。 */
constexpr std::array cases{Case{{1, 1, 1}, 1e-6f, cpu::RmsReduction::f32},
                           Case{{1, 1, 1}, 1e-6f, cpu::RmsReduction::f64_sum},
                           Case{{7, 2, 4}, 1e-6f, cpu::RmsReduction::f32},
                           Case{{7, 2, 4}, 1e-6f, cpu::RmsReduction::f64_sum},
                           Case{{129, 16, 32}, 1e-6f, cpu::RmsReduction::f32},
                           Case{{129, 16, 32}, 1e-6f, cpu::RmsReduction::f64_sum},
                           Case{{4, 3, 6}, .125f, cpu::RmsReduction::f64_sum},
                           Case{{1, 1, 1}, 1e-6f, cpu::RmsReduction::f64_sum},
                           Case{{1, 1, 1}, std::numeric_limits<float>::max(), cpu::RmsReduction::f32},
                           Case{{4096, 1, 1}, 1e-6f, cpu::RmsReduction::f64_sum},
                           Case{{1, 1, 1}, std::bit_cast<float>(1u), cpu::RmsReduction::f32},
                           Case{{1, 1, 1}, std::bit_cast<float>(65u), cpu::RmsReduction::f64_sum}};
/** @brief 构造非对称Q/K/V与显式符号零/次正规/大平方和案例。 @param id 案例号。 @return 混合输入。 */
std::vector<float> input(size_t id) {
    const auto s = cases[id].shape;
    std::vector<float> x(size_t(s.tokens) * (2 * s.key_heads + s.value_heads) * 128);
    uint32_t seed = uint32_t((id + 1) * 7919);
    for (auto& v : x) {
        seed = seed * 1664525u + 1013904223u;
        v = std::bit_cast<float>(0x3f000000u | (seed & 0x7fffffu)) - .75f;
    }
    if (id < 2 || id >= 10) {
        for (size_t i = 0; i < 128; ++i) {
            x[i] = i % 2 ? -0.f : 0.f;
            x[128 + i] = std::bit_cast<float>(uint32_t(i % 2 ? 0x80000001u : 1u));
            constexpr std::array words{0u, 0x80000000u, 1u, 0x80000001u, 0x7f7fffffu, 0xff7fffffu};
            x[256 + i] = std::bit_cast<float>(words[i % words.size()]);
        }
    }
    if (id == 7) {
        for (size_t i = 0; i < 256; ++i) {
            x[i] = i % 2 ? -1e19f : 1e19f;
        }
    }
    return x;
}
/** @brief 测试用主机QKV。 */
struct HostQkv {
    std::vector<float> q; ///< Q。
    std::vector<float> k; ///< K。
    std::vector<float> v; ///< V。
};
/** @brief 使用已存在CPU归一化逐词元对照。 @param c 案例。 @param x 混合输入。 @return 完整QKV。 */
HostQkv reference(Case c, std::span<const float> x) {
    HostQkv out;
    const auto s = c.shape;
    const size_t width = (2 * s.key_heads + s.value_heads) * 128, qwidth = s.key_heads * 128;
    for (size_t t = 0; t < s.tokens; ++t) {
        auto q = take(cpu::gdn_l2_norm(x.subspan(t * width, qwidth), 128, c.epsilon, c.reduction));
        auto k = take(cpu::gdn_l2_norm(x.subspan(t * width + qwidth, qwidth), 128, c.epsilon, c.reduction));
        out.q.insert(out.q.end(), q.begin(), q.end());
        out.k.insert(out.k.end(), k.begin(), k.end());
        const auto v = x.subspan(t * width + 2 * qwidth, s.value_heads * 128);
        out.v.insert(out.v.end(), v.begin(), v.end());
    }
    return out;
}
/** @brief 完整CPU位比较、分块索引、只读和持久预算测试。
 * @param library 新库。 @param id 案例号。 @param capture 可选新归档目录。 */
void compare(const std::filesystem::path& library, size_t id, const std::filesystem::path& capture) {
    const auto c = cases[id];
    const auto s = c.shape;
    const auto x = input(id);
    const auto expected = reference(c, x);
    auto gpu = take(gpu::MetalMatvec::create(library));
    require(gpu.has_gdn_norm_kernel() && !gpu.gdn_norm_math_profile(gdn_math(c.reduction)).empty(),
            ErrorCode::unsupported,
            "GDN norm capability/profile");
    {
        auto mixed = take(gpu.upload_vector(x));
        const auto charged = gpu.resident_bytes();
        auto out =
            take(gpu.gdn_qkv_norm128(s.tokens, mixed, {s.key_heads, s.value_heads, c.epsilon, gdn_math(c.reduction)}));
        require(gpu.resident_bytes() == charged + x.size() * 4, ErrorCode::numerical, "GDN norm persistent budget");
        const auto q = take(gpu.download(out.query)), k = take(gpu.download(out.key)),
                   v = take(gpu.download(out.value));
        exact(q, expected.q);
        exact(k, expected.k);
        exact(v, expected.v);
        exact(take(gpu.download(mixed)), x);
        HostQkv joined;
        size_t consumed = 0;
        const size_t width = (2 * s.key_heads + s.value_heads) * 128;
        while (consumed < s.tokens) {
            const auto step =
                uint32_t(std::min<size_t>(s.tokens - consumed, s.tokens <= 129 ? 1 : (consumed % 127) + 1));
            auto part = take(gpu.upload_vector(std::span(x).subspan(consumed * width, size_t(step) * width)));
            auto next =
                take(gpu.gdn_qkv_norm128(step, part, {s.key_heads, s.value_heads, c.epsilon, gdn_math(c.reduction)}));
            auto a = take(gpu.download(next.query)), b = take(gpu.download(next.key)),
                 d = take(gpu.download(next.value));
            joined.q.insert(joined.q.end(), a.begin(), a.end());
            joined.k.insert(joined.k.end(), b.begin(), b.end());
            joined.v.insert(joined.v.end(), d.begin(), d.end());
            consumed += step;
        }
        exact(joined.q, q);
        exact(joined.k, k);
        exact(joined.v, v);
        if (!capture.empty()) {
            const auto prefix = std::format("case{}-", id);
            save(capture / (prefix + "input.f32"), x);
            save(capture / (prefix + "query.f32"), q);
            save(capture / (prefix + "key.f32"), k);
            save(capture / (prefix + "value.f32"), v);
        }
    }
    require(gpu.resident_bytes() == 0, ErrorCode::numerical, "GDN norm budget release");
    std::println("PASS GDN norm case={} complete Q/K/V CPU bits /chunk split /readonly", id);
}
/** @brief 卷积到递推全设备串接，链完成后才下载中间量作同输入对照。 @param library 新库。 */
void chain(const std::filesystem::path& library) {
    auto gpu = take(gpu::MetalMatvec::create(library));
    {
        constexpr gpu::MetalDeltaShape s{2, 2, 4};
        constexpr size_t channels = 1024;
        std::vector<float> mixed(2 * channels), weights(channels * 4), history(channels * 3), state(4 * 128 * 128),
            beta(8, .5f), decay(8, 1.f);
        for (size_t i = 0; i < mixed.size(); ++i) {
            mixed[i] = float(int(i % 29) - 14) * .03125f;
        }
        for (size_t i = 0; i < weights.size(); ++i) {
            weights[i] = float(int(i % 11) - 5) * .0625f;
        }
        auto a = take(gpu.upload_vector(mixed)), w = take(gpu.upload_vector(weights)),
             h = take(gpu.upload_vector(history));
        auto conv = take(gpu.causal_conv4({2, channels}, a, w, h));
        auto activated = take(gpu.silu_stable(conv.raw));
        auto qkv = take(gpu.gdn_qkv_norm128(
            s.tokens, activated, {s.key_heads, s.value_heads, 1e-6f, tensor::GdnNormMath::f64_sum}));
        auto d = take(gpu.upload_vector(decay)), b = take(gpu.upload_vector(beta)),
             initial = take(gpu.upload_vector(state));
        auto delta = take(gpu.delta_recur128(s, qkv.query, qkv.key, qkv.value, d, b, initial));
        const auto actual_activation = take(gpu.download(activated));
        auto expected = reference({s, 1e-6f, cpu::RmsReduction::f64_sum}, actual_activation);
        exact(take(gpu.download(qkv.query)), expected.q);
        exact(take(gpu.download(qkv.key)), expected.k);
        exact(take(gpu.download(qkv.value)), expected.v);
        const std::vector<float> log_decay(8, 0);
        auto cpu = take(cpu::gated_delta(
            {2, 2, 4, 128}, expected.q, expected.k, expected.v, log_decay, beta, state, cpu::DotReduction::arm_fma16));
        exact(take(gpu.download(delta.values)), cpu.values);
        exact(take(gpu.download(delta.state)), cpu.state);
    }
    require(gpu.resident_bytes() == 0, ErrorCode::numerical, "GDN chain budget release");
    std::println("PASS GPU conv -> SiLU -> GDN QKV norm -> delta /no intermediate host execution");
}
/** @brief 参数、能力、预算和受控数值错误；旧输入只读，错误上下文不复用。
 * @param library 新库。 @param old 可选旧库。 */
void controls(const std::filesystem::path& library, const std::filesystem::path& old) {
    auto gpu = take(gpu::MetalMatvec::create(library));
    auto x = input(0);
    auto mixed = take(gpu.upload_vector(x));
    const auto charged = gpu.resident_bytes();
    const auto run =
        [&](gpu::MetalDeltaShape s, float eps = 1e-6f, tensor::GdnNormMath mode = tensor::GdnNormMath::f64_sum) {
            return gpu.gdn_qkv_norm128(s.tokens, mixed, {s.key_heads, s.value_heads, eps, mode});
        };
    for (auto s :
         {gpu::MetalDeltaShape{0, 1, 1}, {4097, 1, 1}, {1, 0, 1}, {1, 2, 3}, {1, UINT32_MAX, UINT32_MAX}, {2, 1, 1}}) {
        require(!run(s) && !gpu.failed() && gpu.resident_bytes() == charged,
                ErrorCode::numerical,
                "GDN norm shape rejection");
    }
    for (float eps :
         {0.f, -0.f, -1.f, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
        require(!run({1, 1, 1}, eps) && !gpu.failed(), ErrorCode::numerical, "GDN norm epsilon rejected late");
    }
    require(!run({1, 1, 1}, 1e-6f, tensor::GdnNormMath::qwen_reference) &&
                gpu.gdn_norm_math_profile(tensor::GdnNormMath::qwen_reference).empty() && !gpu.failed(),
            ErrorCode::numerical,
            "GDN norm unsupported reduction");
    for (uint32_t word : {1u, 64u}) {
        const auto eps = std::bit_cast<float>(word);
        auto cpu_rejected = cpu::gdn_l2_norm(std::span(x).first(128), 128, eps, cpu::RmsReduction::f64_sum);
        auto rejected = run({1, 1, 1}, eps);
        require(!cpu_rejected && cpu_rejected.error().code == ErrorCode::invalid_argument && !rejected &&
                    rejected.error().code == ErrorCode::invalid_argument && !gpu.failed() &&
                    gpu.resident_bytes() == charged,
                ErrorCode::numerical,
                "GDN norm scaled epsilon preflight must match CPU");
    }
    gpu::MetalVector empty;
    require(!gpu.gdn_qkv_norm128(1, empty, {1, 1, 1e-6f, tensor::GdnNormMath::f64_sum}),
            ErrorCode::numerical,
            "GDN norm empty input");
    auto foreign_gpu = take(gpu::MetalMatvec::create(library));
    auto foreign = take(foreign_gpu.upload_vector(x));
    require(!gpu.gdn_qkv_norm128(1, foreign, {1, 1, 1e-6f, tensor::GdnNormMath::f64_sum}) && !gpu.failed(),
            ErrorCode::numerical,
            "GDN norm foreign input");
    require(std::fesetround(FE_DOWNWARD) == 0, ErrorCode::unsupported, "GDN norm rounding setup");
    auto rounding = run({1, 1, 1});
    require(std::fesetround(FE_TONEAREST) == 0, ErrorCode::unsupported, "GDN norm rounding restore");
    require(!rounding && rounding.error().code == ErrorCode::unsupported && !gpu.failed(),
            ErrorCode::numerical,
            "GDN norm rounding accepted");
    const auto needed = charged + 4;
    auto small = take(gpu::MetalMatvec::create(library, charged + needed - 1));
    auto sd = take(small.upload_vector(x));
    require(!small.gdn_qkv_norm128(1, sd, {1, 1, 1e-6f, tensor::GdnNormMath::f64_sum}) && !small.failed() &&
                small.resident_bytes() == charged,
            ErrorCode::numerical,
            "GDN norm budget one byte short");
    auto tight = take(gpu::MetalMatvec::create(library, charged + needed));
    auto td = take(tight.upload_vector(x));
    {
        auto out = take(tight.gdn_qkv_norm128(1, td, {1, 1, 1e-6f, tensor::GdnNormMath::f64_sum}));
        require(tight.resident_bytes() == 2 * charged, ErrorCode::numerical, "GDN norm exact budget");
    }
    require(tight.resident_bytes() == charged, ErrorCode::numerical, "GDN norm exact release");
    auto moved = std::move(gpu);
    require(!gpu.has_gdn_norm_kernel() && gpu.gdn_norm_math_profile(tensor::GdnNormMath::f64_sum).empty() &&
                !run({1, 1, 1}),
            ErrorCode::numerical,
            "GDN norm moved executor");
    {
        auto out = take(moved.gdn_qkv_norm128(1, mixed, {1, 1, 1e-6f, tensor::GdnNormMath::f64_sum}));
    }
    for (unsigned fault = 0; fault < 4; ++fault) {
        auto bad = take(gpu::MetalMatvec::create(library));
        std::vector<float> bx(384, 0);
        auto mode = cpu::RmsReduction::f64_sum;
        float eps = 1e-6f;
        if (fault == 0) {
            bx[0] = std::numeric_limits<float>::max();
        }
        if (fault == 1) {
            std::fill(bx.begin(), bx.begin() + 256, 1e19f);
            mode = cpu::RmsReduction::f32;
        }
        if (fault == 2) {
            std::fill(bx.begin(), bx.begin() + 256, std::bit_cast<float>(0x5f7fffffu));
            eps = std::numeric_limits<float>::max();
        }
        if (fault == 3) {
            std::fill(bx.begin(), bx.begin() + 256, 1e18f);
            eps = std::numeric_limits<float>::max();
            mode = cpu::RmsReduction::f32;
        }
        auto cpu_failed = cpu::gdn_l2_norm(std::span(bx).first(128), 128, eps, mode);
        require(!cpu_failed && cpu_failed.error().code == ErrorCode::numerical,
                ErrorCode::numerical,
                "GDN norm controlled fault must match CPU numerical error");
        auto bd = take(bad.upload_vector(bx));
        const auto before = bad.resident_bytes();
        auto failed = bad.gdn_qkv_norm128(1, bd, {1, 1, eps, gdn_math(mode)});
        require(!failed && failed.error().code == ErrorCode::numerical && bad.failed() &&
                    bad.resident_bytes() == before && !bad.download(bd),
                ErrorCode::numerical,
                "GDN norm submitted isolation");
    }
    auto fresh = take(gpu::MetalMatvec::create(library));
    auto f = take(fresh.upload_vector(x));
    {
        auto out = take(fresh.gdn_qkv_norm128(1, f, {1, 1, 1e-6f, tensor::GdnNormMath::f64_sum}));
    }
    if (!old.empty()) {
        auto legacy = take(gpu::MetalMatvec::create(old));
        auto ld = take(legacy.upload_vector(x));
        auto result = legacy.gdn_qkv_norm128(1, ld, {1, 1, 1e-6f, tensor::GdnNormMath::f64_sum});
        require(!legacy.has_gdn_norm_kernel() && legacy.gdn_norm_math_profile(tensor::GdnNormMath::f64_sum).empty() &&
                    !result && result.error().code == ErrorCode::unsupported && !legacy.failed(),
                ErrorCode::numerical,
                "GDN norm old capability");
    }
    std::println(
        "PASS GDN norm shape /epsilon /ownership /rounding /budget /move /four submitted faults /old capability");
}
} // namespace
/** @brief 实际GPU验证入口。 @param argc 参数数。 @param argv LIBRARY [OLD_LIBRARY [CAPTURE]]。 @return 成功0。 */
int main(int argc, char** argv) {
    try {
        require(argc >= 2 && argc <= 4, ErrorCode::invalid_argument, "Expected LIBRARY [OLD_LIBRARY [CAPTURE]]");
        const std::filesystem::path library = argv[1], old = argc >= 3 ? argv[2] : "",
                                    capture = argc == 4 ? argv[3] : "";
        if (!capture.empty()) {
            require(std::filesystem::create_directory(capture), ErrorCode::io, "GDN norm capture exists");
        }
        for (size_t id = 0; id < cases.size(); ++id) {
            compare(library, id, capture);
        }
        controls(library, old);
        chain(library);
        test::gpu_runtime_identity(KS_EXPECTED_LLVM_ROOT);
        if (!capture.empty()) {
            std::string entries = "[";
            for (size_t i = 0; i < cases.size(); ++i) {
                const auto c = cases[i];
                if (i) {
                    entries += ",";
                }
                entries += std::format("[{},{},{},{},{}]",
                                       c.shape.tokens,
                                       c.shape.key_heads,
                                       c.shape.value_heads,
                                       std::bit_cast<uint32_t>(c.epsilon),
                                       c.reduction == cpu::RmsReduction::f64_sum ? 1 : 0);
            }
            entries += "]";
            const auto manifest = std::format(
                R"({{"schema":"metal-gdn-norm-capture-v1","profiles":["{}","{}"],"cases":{},"dtype":"F32LE","output_source":"gpu-download","native_gpu_fp64":false,"qwen_model_integration":false}})",
                gpu::metal_gdn_norm_f32_math_profile,
                gpu::metal_gdn_norm_f64_math_profile,
                entries);
            std::ofstream stream(capture / "manifest.json", std::ios::binary);
            stream.write(manifest.data(), std::streamsize(manifest.size()));
            stream.close();
            require(bool(stream), ErrorCode::io, "GDN norm manifest write");
        }
        return 0;
    }
    catch (const std::exception& error) {
        std::println(stderr, "{}", error.what());
        return 1;
    }
}
