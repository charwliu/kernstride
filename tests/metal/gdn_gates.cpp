/** @file
 * @brief GPU门控/衰减的完整有限16位域、稳定公式界、设备串接与错误协议测试。 */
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
/** @brief 提取成功值。 @tparam T 结果类型。 @param r 结果。 @return 拥有的值。 */
template <class T>
T take(Result<T> r) {
    if (!r) {
        fail(r.error().code, r.error().message);
    }
    return std::move(*r);
}
/** @brief 固定位比较。 @param a 实际值。 @param b 期望值。 */
void exact(std::span<const float> a, std::span<const float> b) {
    require(a.size() == b.size(), ErrorCode::numerical, "Gates exact shape");
    for (size_t i = 0; i < a.size(); ++i) {
        require(
            std::bit_cast<uint32_t>(a[i]) == std::bit_cast<uint32_t>(b[i]), ErrorCode::numerical, "Gates exact bits");
    }
}
/** @brief 原始数组写入。 @param p 新目录中的路径。 @param x 完整数组。 */
void save(const std::filesystem::path& p, std::span<const float> x) {
    static_assert(std::endian::native == std::endian::little);
    std::ofstream f(p, std::ios::binary);
    f.write(reinterpret_cast<const char*>(x.data()), std::streamsize(x.size_bytes()));
    f.close();
    require(bool(f), ErrorCode::io, "Gates capture write");
}
/** @brief 由独立审计器重新构造的固定八个案例。 */
constexpr std::array<gpu::MetalGdnGateShape, 8> cases{
    {{1, 1}, {7, 3}, {129, 32}, {4096, 2}, {4096, 16}, {4096, 16}, {1, 8}, {4096, 32}}};
/** @brief 只读主机测试输入。 */
struct Inputs {
    std::vector<float> alpha;  ///< [词元,头]。
    std::vector<float> logits; ///< 同形beta分数。
    std::vector<float> bias;   ///< 每头偏置。
    std::vector<float> a;      ///< 每头负A。
};
/** @brief 构造有界随机、完整BF16/F16及有限F32采样。 @param id 案例号。 @return 输入。 */
Inputs inputs(size_t id) {
    const auto s = cases[id];
    const size_t n = size_t(s.tokens) * s.heads;
    Inputs x{
        std::vector<float>(n), std::vector<float>(n), std::vector<float>(s.heads), std::vector<float>(s.heads, -1.f)};
    uint32_t seed = uint32_t((id + 1) * 7919);
    for (size_t i = 0; i < n; ++i) {
        seed = seed * 1664525u + 1013904223u;
        x.alpha[i] = float(int(seed >> 16) - 32768) * 0x1p-8f;
        seed = seed * 1664525u + 1013904223u;
        x.logits[i] = float(int(seed >> 16) - 32768) * 0x1p-8f;
    }
    for (size_t h = 0; h < s.heads; ++h) {
        x.bias[h] = float(int(h % 7) - 3) * .25f;
        x.a[h] = -float(h % 4 + 1) * .25f;
    }
    if (id == 0) {
        x.alpha[0] = 0;
        x.logits[0] = 0;
        x.bias[0] = 0;
        x.a[0] = -1;
    }
    if (id == 4 || id == 5) {
        std::vector<float> domain;
        for (uint32_t word = 0; word < 65536; ++word) {
            if (id == 4) {
                if ((word & 0x7f80u) != 0x7f80u) {
                    domain.push_back(std::bit_cast<float>(word << 16));
                }
            } else if ((word & 0x7c00u) != 0x7c00u) {
                const int exponent = int((word >> 10) & 31);
                const uint32_t fraction = word & 1023;
                float f =
                    exponent ? std::ldexp(float(fraction + 1024), exponent - 25) : std::ldexp(float(fraction), -24);
                domain.push_back(word & 0x8000u ? -f : f);
            }
        }
        constexpr std::array tail{
            -104.f, -103.f, -100.f, -80.f, -32.f, -20.f, -16.635532f, -0.f, 0.f, 16.635532f, 20.f, 32.f, 104.f};
        for (size_t i = 0; i < n; ++i) {
            x.alpha[i] = i < domain.size() ? domain[i] : tail[(i - domain.size()) % tail.size()];
            x.logits[i] =
                i < domain.size() ? domain[domain.size() - 1 - i] : tail[(i - domain.size() + 3) % tail.size()];
        }
        std::fill(x.bias.begin(), x.bias.end(), 0.f);
        std::fill(x.a.begin(), x.a.end(), id == 4 ? -1.f : -.5f);
    }
    if (id == 6) {
        x.alpha = {-104, -103, -100, -80, -20, 0, -0.f, -16.5};
        x.logits = {
            std::numeric_limits<float>::max(), -std::numeric_limits<float>::max(), 0, -0.f, -104, -103, 20, -20};
        std::fill(x.bias.begin(), x.bias.end(), 0.f);
        std::fill(x.a.begin(), x.a.end(), -std::numeric_limits<float>::max());
        x.a[5] = -std::numeric_limits<float>::denorm_min();
        x.a[6] = -1;
    }
    if (id == 7) {
        for (size_t i = 0; i < n; ++i) {
            do {
                seed = seed * 1664525u + 1013904223u;
            }
            while ((seed & 0x7f800000u) == 0x7f800000u);
            x.alpha[i] = std::bit_cast<float>(seed);
            do {
                seed = seed * 1664525u + 1013904223u;
            }
            while ((seed & 0x7f800000u) == 0x7f800000u);
            x.logits[i] = std::bit_cast<float>(seed);
        }
        std::fill(x.bias.begin(), x.bias.end(), 0.f);
        std::fill(x.a.begin(), x.a.end(), -.125f);
    }
    return x;
}
/** @brief 独立F64稳定公式及执行前固定误差界，不把SDK F32结果当逐位真值。
 * @param x 输入。 @param log 对数衰减。 @param beta 更新率。 @param decay GPU指数。 */
void bounds(const Inputs& x, std::span<const float> log, std::span<const float> beta, std::span<const float> decay) {
    constexpr double eps = 0x1p-23, tiny = 0x1p-149;
    require(log.size() == x.alpha.size() && beta.size() == log.size() && decay.size() == log.size(),
            ErrorCode::numerical,
            "Gates result shape");
    for (size_t i = 0; i < log.size(); ++i) {
        const size_t h = i % x.a.size();
        const float biased = x.alpha[i] + x.bias[h];
        const double y = biased, e = std::exp(-std::abs(y)), sp = std::max(y, 0.) + std::log1p(e),
                     ideal_log = double(x.a[h]) * sp;
        const double be = std::exp(-std::abs(double(x.logits[i]))),
                     ideal_beta = x.logits[i] >= 0 ? 1 / (1 + be) : be / (1 + be);
        const double log_bound =
            64 * eps * std::abs(ideal_log) + 64 * tiny * (std::abs(double(x.a[h])) + std::abs(ideal_log) + 1);
        const double ideal_decay = std::exp(double(log[i]));
        const double exp_bound = 16 * eps * ideal_decay + 16 * tiny * (std::abs(double(log[i])) + 1);
        require(std::isfinite(log[i]) && log[i] <= 0 && std::isfinite(beta[i]) && beta[i] >= 0 && beta[i] <= 1 &&
                    std::isfinite(decay[i]) && decay[i] >= 0 && decay[i] <= 1,
                ErrorCode::numerical,
                "Gates finite/domain");
        require(std::abs(double(log[i]) - ideal_log) <= log_bound &&
                    std::abs(double(beta[i]) - ideal_beta) <= 32 * eps * ideal_beta + 32 * tiny &&
                    std::abs(double(decay[i]) - ideal_decay) <= exp_bound,
                ErrorCode::numerical,
                "Gates predetermined F64 local bounds");
        const double lower = std::exp(std::min(0., ideal_log - log_bound)),
                     upper = std::exp(std::min(0., ideal_log + log_bound));
        require(decay[i] >= lower - exp_bound && decay[i] <= upper + exp_bound,
                ErrorCode::numerical,
                "Gates propagated decay interval");
        if (biased >= 32) {
            const float exact_log = x.a[h] * biased;
            exact(log.subspan(i, 1), std::span(&exact_log, 1));
        }
        if (biased <= -104) {
            require(std::bit_cast<uint32_t>(log[i]) == 0x80000000u, ErrorCode::numerical, "Gates exact negative tail");
        }
        if (x.logits[i] == 0) {
            require(beta[i] == .5f, ErrorCode::numerical, "Gates zero sigmoid");
        }
        if (x.logits[i] >= 104) {
            require(beta[i] == 1, ErrorCode::numerical, "Gates positive sigmoid tail");
        }
        if (x.logits[i] <= -104) {
            require(std::bit_cast<uint32_t>(beta[i]) == 0, ErrorCode::numerical, "Gates negative sigmoid tail");
        }
        if (log[i] == 0) {
            require(decay[i] == 1, ErrorCode::numerical, "Gates zero exp");
        }
        if (log[i] <= -104) {
            require(std::bit_cast<uint32_t>(decay[i]) == 0, ErrorCode::numerical, "Gates negative exp tail");
        }
    }
}
/** @brief 上传只读测试输入。 @param g 执行器。 @param x 主机输入。 @return 四个设备向量。 */
std::array<gpu::MetalVector, 4> upload(gpu::MetalMatvec& g, const Inputs& x) {
    return {take(g.upload_vector(x.alpha)),
            take(g.upload_vector(x.logits)),
            take(g.upload_vector(x.bias)),
            take(g.upload_vector(x.a))};
}
/** @brief 测试调用。 @param g 执行器。 @param s 形状。 @param x 设备输入。 @return 常驻结果。 */
Result<gpu::MetalGdnGates>
run(gpu::MetalMatvec& g, gpu::MetalGdnGateShape s, const std::array<gpu::MetalVector, 4>& x) {
    return g.gdn_gates(s, x[0], x[1], x[2], x[3]);
}
/** @brief 完整域/来源及预算核验。 @param lib 新库。 @param id 案例号。 @param capture 可选新目录。 */
void compare(const std::filesystem::path& lib, size_t id, const std::filesystem::path& capture) {
    const auto x = inputs(id);
    auto g = take(gpu::MetalMatvec::create(lib));
    require(g.has_gdn_gates_kernel() && g.gdn_gates_math_profile() == gpu::metal_gdn_gates_math_profile,
            ErrorCode::unsupported,
            "Gates capability/profile");
    {
        auto d = upload(g, x);
        const auto before = g.resident_bytes();
        auto out = take(run(g, cases[id], d));
        require(g.resident_bytes() == before + x.alpha.size() * 12, ErrorCode::numerical, "Gates persistent budget");
        const auto log = take(g.download(out.log_decay)), beta = take(g.download(out.beta)),
                   decay = take(g.download(out.decay));
        bounds(x, log, beta, decay);
        const std::array originals{&x.alpha, &x.logits, &x.bias, &x.a};
        for (size_t i = 0; i < 4; ++i) {
            exact(take(g.download(d[i])), *originals[i]);
        }
        if (!capture.empty()) {
            const auto prefix = std::format("case{}-", id);
            const std::array names{"alpha", "logits", "bias", "a", "log", "beta", "decay"};
            const std::array values{&x.alpha, &x.logits, &x.bias, &x.a, &log, &beta, &decay};
            for (size_t i = 0; i < names.size(); ++i) {
                save(capture / (prefix + names[i] + ".f32"), *values[i]);
            }
        }
    }
    require(g.resident_bytes() == 0, ErrorCode::numerical, "Gates budget release");
    std::println("PASS GDN gates case={} complete predetermined F64 bounds /exact tails /readonly", id);
}
/** @brief 同输入CPU递推，接收已计算衰减，不再次调用CPU exp。
 * @param q Q。 @param k K。 @param v V。 @param d 实际GPU衰减。 @param b 实际GPU更新率。 @return 输出/最终状态。 */
cpu::DeltaOutput prepared(std::span<const float> q, std::span<const float> k, std::span<const float> v,
                          std::span<const float> d, std::span<const float> b) {
    cpu::DeltaOutput out{std::vector<float>(1024), std::vector<float>(4 * 128 * 128)};
    for (size_t t = 0; t < 2; ++t) {
        for (size_t h = 0; h < 4; ++h) {
            const auto key = k.subspan((t * 2 + h % 2) * 128, 128), query = q.subspan((t * 2 + h % 2) * 128, 128);
            for (size_t j = 0; j < 128; ++j) {
                auto row = std::span(out.state).subspan((h * 128 + j) * 128, 128);
                for (auto& s : row) {
                    s *= d[t * 4 + h];
                }
                const float prediction = take(cpu::dot_f32(row, key, cpu::DotReduction::arm_fma16));
                const float delta = (v[(t * 4 + h) * 128 + j] - prediction) * b[t * 4 + h];
                for (size_t i = 0; i < 128; ++i) {
                    row[i] = std::fma(key[i], delta, row[i]);
                }
                out.values[(t * 4 + h) * 128 + j] =
                    take(cpu::dot_f32(row, query, cpu::DotReduction::arm_fma16)) * std::bit_cast<float>(0x3db504f3u);
            }
        }
    }
    return out;
}
/** @brief 门控与卷积/归一化到递推的设备串接；之后才下载作对照。 @param lib 新库。 */
void chain(const std::filesystem::path& lib) {
    auto g = take(gpu::MetalMatvec::create(lib));
    {
        constexpr size_t channels = 1024;
        std::vector<float> x(2 * channels), w(channels * 4), h(channels * 3), state(4 * 128 * 128);
        for (size_t i = 0; i < x.size(); ++i) {
            x[i] = float(int(i % 29) - 14) * .03125f;
        }
        for (size_t i = 0; i < w.size(); ++i) {
            w[i] = float(int(i % 11) - 5) * .0625f;
        }
        auto a = take(g.upload_vector(x)), weight = take(g.upload_vector(w)), history = take(g.upload_vector(h));
        Inputs gate_inputs{
            {-.75, -.5, -.25, 0, .25, .5, .75, 1}, {-4, -3, -2, -1, 0, 1, 2, 3}, {-.5, 0, .5, 1}, {-.25, -.5, -1, -2}};
        auto gi = upload(g, gate_inputs);
        auto gates = take(run(g, {2, 4}, gi));
        auto conv = take(g.causal_conv4({2, channels}, a, weight, history));
        auto activated = take(g.silu_stable(conv.raw));
        auto qkv = take(g.gdn_qkv_norm128(2, activated, {2, 4, 1e-6f, tensor::GdnNormMath::f64_sum}));
        auto initial = take(g.upload_vector(state));
        auto delta = take(g.delta_recur128({2, 2, 4}, qkv.query, qkv.key, qkv.value, gates.decay, gates.beta, initial));
        auto q = take(g.download(qkv.query)), k = take(g.download(qkv.key)), v = take(g.download(qkv.value));
        auto d = take(g.download(gates.decay)), b = take(g.download(gates.beta)),
             log = take(g.download(gates.log_decay));
        bounds(gate_inputs, log, b, d);
        auto expected = prepared(q, k, v, d, b);
        exact(take(g.download(delta.values)), expected.values);
        exact(take(g.download(delta.state)), expected.state);
    }
    require(g.resident_bytes() == 0, ErrorCode::numerical, "Gates chain budget release");
    std::println("PASS GPU gates + conv -> SiLU -> QKV norm -> delta /no intermediate host execution");
}
/** @brief 参数、所有权、预算、非法A健康拒绝与合法域数值隔离。 @param lib 新库。 @param old 可选旧库。 */
void controls(const std::filesystem::path& lib, const std::filesystem::path& old) {
    auto g = take(gpu::MetalMatvec::create(lib));
    auto x = inputs(0);
    auto d = upload(g, x);
    const auto charged = g.resident_bytes();
    for (auto s : {gpu::MetalGdnGateShape{0, 1}, {4097, 1}, {1, 0}, {2, UINT32_MAX}, {2, 1}}) {
        require(!run(g, s, d) && !g.failed() && g.resident_bytes() == charged,
                ErrorCode::numerical,
                "Gates shape rejection");
    }
    gpu::MetalVector empty;
    require(!g.gdn_gates({1, 1}, empty, d[1], d[2], d[3]) && !g.failed(), ErrorCode::numerical, "Gates empty input");
    auto other = take(gpu::MetalMatvec::create(lib));
    auto foreign = take(other.upload_vector(x.a));
    require(!g.gdn_gates({1, 1}, d[0], d[1], d[2], foreign) && !g.failed(), ErrorCode::numerical, "Gates ownership");
    require(std::fesetround(FE_DOWNWARD) == 0, ErrorCode::unsupported, "Gates rounding setup");
    auto rounding = run(g, {1, 1}, d);
    require(std::fesetround(FE_TONEAREST) == 0, ErrorCode::unsupported, "Gates rounding restore");
    require(!rounding && rounding.error().code == ErrorCode::unsupported && !g.failed(),
            ErrorCode::numerical,
            "Gates rounding rejection");
    const uint64_t needed = 16;
    auto small = take(gpu::MetalMatvec::create(lib, charged + needed - 1));
    auto sd = upload(small, x);
    require(!run(small, {1, 1}, sd) && !small.failed() && small.resident_bytes() == charged,
            ErrorCode::numerical,
            "Gates one byte short");
    auto tight = take(gpu::MetalMatvec::create(lib, charged + needed));
    auto td = upload(tight, x);
    {
        auto out = take(run(tight, {1, 1}, td));
        require(tight.resident_bytes() == charged + 12, ErrorCode::numerical, "Gates exact budget");
    }
    require(tight.resident_bytes() == charged, ErrorCode::numerical, "Gates output release");
    auto moved = std::move(g);
    require(!g.has_gdn_gates_kernel() && g.gdn_gates_math_profile().empty() && !run(g, {1, 1}, d),
            ErrorCode::numerical,
            "Gates move");
    {
        auto out = take(run(moved, {1, 1}, d));
    }
    for (float a : {0.f, -0.f, 1.f}) {
        auto rejected = x;
        rejected.a[0] = a;
        auto rd = upload(moved, rejected);
        const auto before = moved.resident_bytes();
        auto result = run(moved, {1, 1}, rd);
        require(!result && result.error().code == ErrorCode::invalid_argument && !moved.failed() &&
                    moved.resident_bytes() == before,
                ErrorCode::numerical,
                "Gates A domain must stay healthy");
    }
    {
        Inputs mixed{{std::numeric_limits<float>::max(), 0}, {0, 0}, {std::numeric_limits<float>::max(), 0}, {-1, 0}};
        auto md = upload(moved, mixed);
        auto result = run(moved, {1, 2}, md);
        auto cpu = cpu::delta_gates(mixed.alpha, mixed.logits, mixed.bias, mixed.a);
        require(!result && result.error().code == ErrorCode::invalid_argument && !cpu &&
                    cpu.error().code == ErrorCode::invalid_argument && !moved.failed(),
                ErrorCode::numerical,
                "Gates invalid A priority");
    }
    for (unsigned fault = 0; fault < 2; ++fault) {
        auto bad = take(gpu::MetalMatvec::create(lib));
        auto bx = x;
        if (fault == 0) {
            bx.alpha[0] = std::numeric_limits<float>::max();
            bx.bias[0] = std::numeric_limits<float>::max();
        } else {
            bx.alpha[0] = 2;
            bx.a[0] = -std::numeric_limits<float>::max();
        }
        auto bd = upload(bad, bx);
        const auto before = bad.resident_bytes();
        auto result = run(bad, {1, 1}, bd);
        auto cpu = cpu::delta_gates(bx.alpha, bx.logits, bx.bias, bx.a);
        require(!result && result.error().code == ErrorCode::numerical && !cpu &&
                    cpu.error().code == ErrorCode::numerical && bad.failed() && bad.resident_bytes() == before &&
                    !bad.download(bd[0]),
                ErrorCode::numerical,
                "Gates legal-domain submitted isolation");
    }
    auto fresh = take(gpu::MetalMatvec::create(lib));
    auto fd = upload(fresh, x);
    {
        auto out = take(run(fresh, {1, 1}, fd));
    }
    if (!old.empty()) {
        auto legacy = take(gpu::MetalMatvec::create(old));
        auto ld = upload(legacy, x);
        auto result = run(legacy, {1, 1}, ld);
        require(!legacy.has_gdn_gates_kernel() && legacy.gdn_gates_math_profile().empty() && !result &&
                    result.error().code == ErrorCode::unsupported && !legacy.failed(),
                ErrorCode::numerical,
                "Gates old capability");
    }
    std::println("PASS GDN gates shape /ownership /rounding /budget /move /healthy A rejection /two numerical faults "
                 "/old capability");
}
} // namespace
/** @brief 实际GPU门控验证。 @param argc 参数数。 @param argv LIBRARY [OLD_LIBRARY [CAPTURE]]。 @return 成功0。 */
int main(int argc, char** argv) {
    try {
        require(argc >= 2 && argc <= 4, ErrorCode::invalid_argument, "Expected LIBRARY [OLD_LIBRARY [CAPTURE]]");
        const std::filesystem::path lib = argv[1], old = argc >= 3 ? argv[2] : "", capture = argc == 4 ? argv[3] : "";
        if (!capture.empty()) {
            require(std::filesystem::create_directory(capture), ErrorCode::io, "Gates capture exists");
        }
        for (size_t i = 0; i < cases.size(); ++i) {
            compare(lib, i, capture);
        }
        controls(lib, old);
        chain(lib);
        test::gpu_runtime_identity(KS_EXPECTED_LLVM_ROOT);
        if (!capture.empty()) {
            const auto text = std::format(
                R"({{"schema":"metal-gdn-gates-capture-v1","profile":"{}","cases":[[1,1],[7,3],[129,32],[4096,2],[4096,16],[4096,16],[1,8],[4096,32]],"dtype":"F32LE","output_source":"gpu-download","bounds_ulpscale":[64,32,16],"native_gpu_fp64":false,"qwen_model_integration":false}})",
                gpu::metal_gdn_gates_math_profile);
            std::ofstream f(capture / "manifest.json", std::ios::binary);
            f.write(text.data(), std::streamsize(text.size()));
            f.close();
            require(bool(f), ErrorCode::io, "Gates manifest write");
        }
        return 0;
    }
    catch (const std::exception& e) {
        std::println(stderr, "{}", e.what());
        return 1;
    }
}
