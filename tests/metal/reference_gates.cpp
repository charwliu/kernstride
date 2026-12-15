/** @file
 * @brief 完整有限F16/BF16与F32采样的ARM门控/衰减逐位对照及前置/提交失败验证。 */
#include <array>
#include <bit>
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
/** @brief 提取值。 @tparam T 类型。 @param r 结果。 @return 值。 */
template <class T>
T take(Result<T> r) {
    if (!r) {
        fail(r.error().code, r.error().message);
    }
    return std::move(*r);
}
/** @brief 完整位比较。 @param a 实际。 @param b 期望。 */
void exact(std::span<const float> a, std::span<const float> b) {
    require(a.size() == b.size(), ErrorCode::numerical, "Reference gates shape");
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::bit_cast<uint32_t>(a[i]) != std::bit_cast<uint32_t>(b[i])) {
            fail(ErrorCode::numerical,
                 std::format("Reference gates bits at{} actual{:08x} expected{:08x}",
                             i,
                             std::bit_cast<uint32_t>(a[i]),
                             std::bit_cast<uint32_t>(b[i])));
        }
    }
}
/** @brief 小端F32保存。 @param path 路径。 @param x 数组。 */
void save(const std::filesystem::path& path, std::span<const float> x) {
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(x.data()), std::streamsize(x.size_bytes()));
    f.close();
    require(bool(f), ErrorCode::io, "Reference gates write");
}
/** @brief 五组明确形状。 */
constexpr std::array shapes{gpu::MetalGdnGateShape{2040, 32},
                            gpu::MetalGdnGateShape{1984, 32},
                            gpu::MetalGdnGateShape{4096, 32},
                            gpu::MetalGdnGateShape{7, 5},
                            gpu::MetalGdnGateShape{1, 1}};
/** @brief 完整域或确定性F32输入。 @param id 案例。 @return alpha/logits/bias/A。 */
std::array<std::vector<float>, 4> input(size_t id) {
    const auto s = shapes[id];
    const auto n = size_t(s.tokens) * s.heads;
    std::array<std::vector<float>, 4> x;
    if (id < 2) {
        for (uint32_t i = 0; i < 65536; ++i) {
            float f = id == 0 ? cpu::bf16_to_f32(uint16_t(i)) : cpu::f16_to_f32(uint16_t(i));
            if (std::isfinite(f)) {
                x[0].push_back(f);
            }
        }
    } else {
        uint32_t seed = 7919;
        while (x[0].size() < n) {
            seed = seed * 1664525u + 1013904223u;
            float f = x[0].size() % 2 ? std::bit_cast<float>(seed)
                                      : (std::bit_cast<float>(0x3f000000u | (seed & 0x7fffffu)) - .75f) * 88.f;
            if (std::isfinite(f)) {
                x[0].push_back(f);
            }
        }
    }
    require(x[0].size() == n, ErrorCode::numerical, "Reference gates full domain");
    x[1].resize(n);
    for (size_t i = 0; i < n; ++i) {
        x[1][i] = x[0][n - 1 - i];
    }
    x[2].resize(s.heads);
    x[3].resize(s.heads);
    for (uint32_t i = 0; i < s.heads; ++i) {
        x[2][i] = float(int(i % 13) - 6) * .125f;
        x[3][i] = -float(i % 7 + 1) * .03125f;
    }
    return x;
}
/** @brief 完整CPU门控/exp比较与实际GPU原始结果。 @param lib 库。 @param id 案例。 @param capture 可选目录。 */
void compare(const std::filesystem::path& lib, size_t id, const std::filesystem::path& capture) {
    const auto x = input(id);
    auto expected = take(cpu::delta_gates(x[0], x[1], x[2], x[3], cpu::PointwiseMath::arm_vector));
    std::vector<float> d;
    for (float l : expected.log_decay) {
        d.push_back(std::exp(l));
    }
    auto g = take(gpu::MetalMatvec::create(lib));
    auto alpha = take(g.upload_vector(x[0])), beta = take(g.upload_vector(x[1])), bias = take(g.upload_vector(x[2])),
         a = take(g.upload_vector(x[3]));
    const auto charged = g.resident_bytes();
    {
        auto r = take(g.gdn_gates(shapes[id], alpha, beta, bias, a, tensor::GdnGateMath::arm_reference));
        auto log = take(g.download(r.log_decay)), b = take(g.download(r.beta)), decay = take(g.download(r.decay));
        exact(log, expected.log_decay);
        exact(b, expected.beta);
        exact(decay, d);
        exact(take(g.download(alpha)), x[0]);
        exact(take(g.download(beta)), x[1]);
        require(g.resident_bytes() == charged + log.size() * 12, ErrorCode::numerical, "Reference gate output budget");
        if (!capture.empty()) {
            for (size_t i = 0; i < 4; ++i) {
                save(capture / std::format("case{}-input{}.f32", id, i), x[i]);
            }
            save(capture / std::format("case{}-log.f32", id), log);
            save(capture / std::format("case{}-beta.f32", id), b);
            save(capture / std::format("case{}-decay.f32", id), decay);
            save(capture / std::format("case{}-cpu-log.f32", id), expected.log_decay);
            save(capture / std::format("case{}-cpu-beta.f32", id), expected.beta);
            save(capture / std::format("case{}-cpu-decay.f32", id), d);
        }
    }
    require(g.resident_bytes() == charged, ErrorCode::numerical, "Reference gate release");
    std::println("PASS reference gates case={} all log beta decay CPU bits /readonly /budget", id);
}
/** @brief 非法A域健康拒绝优先级、数值隔离及旧库。 @param lib 库。 @param old 旧库。 */
void controls(const std::filesystem::path& lib, const std::filesystem::path& old) {
    auto g = take(gpu::MetalMatvec::create(lib));
    auto alpha = take(g.upload_vector(std::array{std::numeric_limits<float>::max(), 0.f}));
    auto beta = take(g.upload_vector(std::array{0.f, 0.f}));
    auto dt = take(g.upload_vector(std::array{std::numeric_limits<float>::max(), 0.f}));
    auto a = take(g.upload_vector(std::array{-1.f, 0.f}));
    const auto charged = g.resident_bytes();
    auto r = g.gdn_gates({1, 2}, alpha, beta, dt, a, tensor::GdnGateMath::arm_reference);
    require(!r && r.error().code == ErrorCode::invalid_argument && !g.failed() && g.resident_bytes() == charged,
            ErrorCode::numerical,
            "Reference gate A priority/healthy release");
    auto good = take(g.upload_vector(std::array{-1.f, -1.f}));
    r = g.gdn_gates({1, 2}, alpha, beta, dt, good, tensor::GdnGateMath::arm_reference);
    require(!r && r.error().code == ErrorCode::numerical && g.failed(),
            ErrorCode::numerical,
            "Reference gate numeric poison");
    if (!old.empty()) {
        auto legacy = take(gpu::MetalMatvec::create(old));
        auto x = take(legacy.upload_vector(std::array{0.f})), negative = take(legacy.upload_vector(std::array{-1.f}));
        auto missing = legacy.gdn_gates({1, 1}, x, x, x, negative, tensor::GdnGateMath::arm_reference);
        require(!missing && missing.error().code == ErrorCode::unsupported && !legacy.failed() &&
                    !legacy.has_gdn_gates_kernel(tensor::GdnGateMath::arm_reference),
                ErrorCode::numerical,
                "Reference gate old capability");
    }
    std::println("PASS reference gates healthy A rejection priority /numeric isolation /old capability");
}
} // namespace
/** @brief 门控组件验证。 @param argc 参数数。 @param argv LIB [OLD [CAPTURE]]。 @return 成功零。 */
int main(int argc, char** argv) {
    try {
        require(argc >= 2 && argc <= 4, ErrorCode::invalid_argument, "Expected LIB [OLD [CAPTURE]]");
        std::filesystem::path capture = argc == 4 ? argv[3] : "";
        if (!capture.empty()) {
            require(std::filesystem::create_directory(capture), ErrorCode::io, "Reference gates capture exists");
        }
        for (size_t i = 0; i < shapes.size(); ++i) {
            compare(argv[1], i, capture);
        }
        controls(argv[1], argc >= 3 ? argv[2] : "");
        if (!capture.empty()) {
            std::string text = "{\"profile\":\"msl400-arm-formula-table-software-f64-gdn-gates-v1\",\"cases\":[[2040,"
                               "32],[1984,32],[4096,32],[7,5],[1,1]],\"whole_model_acceptance\":false}\n";
            std::ofstream f(capture / "manifest.json");
            f.write(text.data(), std::streamsize(text.size()));
            f.close();
            require(bool(f), ErrorCode::io, "Reference gate manifest");
        }
        test::gpu_runtime_identity(KS_EXPECTED_LLVM_ROOT);
        return 0;
    }
    catch (const std::exception& e) {
        std::println(stderr, "{}", e.what());
        return 1;
    }
}
