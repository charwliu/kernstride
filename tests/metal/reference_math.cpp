/** @file
 * @brief 完整有限低精度域与F32采样的参考候选激活诊断，保存所有原始输入/结果和差异。 */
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
#include "kernstride/metal_matvec.hpp"
#include "kernstride/pointwise.hpp"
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
/** @brief 完整原始位归档。 @param path 路径。 @param x 数组。 */
void save(const std::filesystem::path& path, std::span<const float> x) {
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(x.data()), std::streamsize(x.size_bytes()));
    f.close();
    require(bool(f), ErrorCode::io, "Reference math capture write");
}
/** @brief 不依赖GPU的CPU参考。 @param x 输入。 @param op 操作。 @return 结果。 */
std::vector<float> reference(const std::vector<float>& x, gpu::MetalReferenceOperation op) {
    if (op == gpu::MetalReferenceOperation::arm_silu) {
        return take(cpu::activate(x, cpu::Activation::silu, cpu::PointwiseMath::arm_vector));
    }
    if (op == gpu::MetalReferenceOperation::arm_sigmoid) {
        return take(cpu::activate(x, cpu::Activation::sigmoid, cpu::PointwiseMath::arm_vector));
    }
    if (op == gpu::MetalReferenceOperation::arm_softplus) {
        return take(cpu::activate(x, cpu::Activation::softplus, cpu::PointwiseMath::arm_vector));
    }
    std::vector<float> out;
    out.reserve(x.size());
    for (float v : x) {
        out.push_back((op == gpu::MetalReferenceOperation::scalar_exp || op == gpu::MetalReferenceOperation::q112_exp)
                          ? std::exp(v)
                          : std::log(v));
    }
    return out;
}
/** @brief 确定性完整有限F16/BF16、密集区间及随机F32位。 @return 原始输入序列。 */
std::vector<float> values() {
    std::vector<float> x;
    for (uint32_t i = 0; i < 65536; ++i) {
        auto h = cpu::f16_to_f32(uint16_t(i));
        if (std::isfinite(h)) {
            x.push_back(h);
        }
        auto b = cpu::bf16_to_f32(uint16_t(i));
        if (std::isfinite(b)) {
            x.push_back(b);
        }
    }
    uint32_t seed = 7919;
    for (uint32_t i = 0; i < 262144; ++i) {
        seed = seed * 1664525u + 1013904223u;
        float a = std::bit_cast<float>(0x3f000000u | (seed & 0x7fffffu));
        x.push_back((a - .5f) * 398.f - 110.f);
        float b = std::bit_cast<float>(seed);
        if (std::isfinite(b)) {
            x.push_back(b);
        }
    }
    for (uint32_t word : {0u,
                          0x80000000u,
                          1u,
                          0x80000001u,
                          0x7f7fffffu,
                          0xff7fffffu,
                          0x42b17217u,
                          0x42b17218u,
                          0x42b17219u,
                          0xc2cff1b4u,
                          0xc2cff1b5u,
                          0xc2cff1b6u,
                          0x32800000u,
                          0xb2800000u,
                          0x33000000u,
                          0xb3000000u}) {
        for (int delta = -3; delta <= 3; ++delta) {
            uint32_t v = word + uint32_t(delta);
            float f = std::bit_cast<float>(v);
            if (std::isfinite(f)) {
                x.push_back(f);
            }
        }
    }
    return x;
}
/** @brief 前置拒绝、提交后隔离、旧库及精确预算。 @param library 新库。 @param old 可选旧库。 */
void controls(const std::filesystem::path& library, const std::filesystem::path& old) {
    auto g = take(gpu::MetalMatvec::create(library));
    auto x = take(g.upload_vector(std::array{1.f, 2.f, 3.f}));
    require(!g.reference_activation(x, static_cast<gpu::MetalReferenceOperation>(99)) && !g.failed(),
            ErrorCode::numerical,
            "Reference operation preflight");
    auto foreign = take(gpu::MetalMatvec::create(library));
    auto f = take(foreign.upload_vector(std::array{1.f}));
    require(!g.reference_activation(f, gpu::MetalReferenceOperation::arm_silu) && !g.failed(),
            ErrorCode::numerical,
            "Reference ownership");
    require(std::fesetround(FE_DOWNWARD) == 0, ErrorCode::unsupported, "Reference rounding setup");
    auto r = g.reference_activation(x, gpu::MetalReferenceOperation::arm_silu);
    require(std::fesetround(FE_TONEAREST) == 0, ErrorCode::unsupported, "Reference rounding restore");
    require(!r && !g.failed(), ErrorCode::numerical, "Reference rounding accepted");
    for (auto op : {gpu::MetalReferenceOperation::scalar_exp, gpu::MetalReferenceOperation::scalar_log}) {
        auto bad = take(gpu::MetalMatvec::create(library));
        auto bx = take(bad.upload_vector(std::array{
            (op == gpu::MetalReferenceOperation::scalar_exp || op == gpu::MetalReferenceOperation::q112_exp) ? 100.f
                                                                                                             : 0.f}));
        auto result = bad.reference_activation(bx, op);
        require(!result && result.error().code == ErrorCode::numerical && bad.failed() && !bad.download(bx),
                ErrorCode::numerical,
                "Reference submitted isolation");
    }
    if (!old.empty()) {
        auto legacy = take(gpu::MetalMatvec::create(old));
        auto lx = take(legacy.upload_vector(std::array{1.f}));
        require(!legacy.has_reference_activation_kernel() && legacy.reference_math_profile().empty() &&
                    !legacy.reference_activation(lx, gpu::MetalReferenceOperation::arm_silu) && !legacy.failed(),
                ErrorCode::numerical,
                "Reference old capability");
    }
    for (uint64_t budget : {uint64_t(27), uint64_t(28)}) {
        auto tight = take(gpu::MetalMatvec::create(library, budget));
        auto a = take(tight.upload_vector(std::array{1.f, 2.f, 3.f}));
        auto result = tight.reference_activation(a, gpu::MetalReferenceOperation::arm_silu);
        require(bool(result) == (budget == 28) && !tight.failed(), ErrorCode::numerical, "Reference exact budget");
    }
    for (size_t n = 1; n <= 7; ++n) {
        std::vector<float> a(n);
        for (size_t i = 0; i < n; ++i) {
            a[i] = float(i) * .37f - .8f;
        }
        auto d = take(g.upload_vector(a));
        auto y = take(g.download(take(g.reference_activation(d, gpu::MetalReferenceOperation::arm_silu))));
        auto cpu = reference(a, gpu::MetalReferenceOperation::arm_silu);
        for (size_t i = 0; i < n; ++i) {
            require(std::bit_cast<uint32_t>(y[i]) == std::bit_cast<uint32_t>(cpu[i]),
                    ErrorCode::numerical,
                    "Reference vector/tail bits");
        }
    }
    std::println("PASS reference activation ownership /rounding /budget /two submitted faults /old capability /vector "
                 "scalar tails");
}
} // namespace
/** @brief 候选数学诊断。 @param argc 数量。 @param argv LIBRARY [OLD_LIBRARY [CAPTURE]]。 @return
 * 成功零，差异计数不当作兼容通过。 */
int main(int argc, char** argv) {
    try {
        require(argc >= 2 && argc <= 4, ErrorCode::invalid_argument, "Expected LIBRARY [OLD_LIBRARY [CAPTURE]]");
        const std::filesystem::path capture = argc == 4 ? argv[3] : "";
        if (!capture.empty()) {
            require(std::filesystem::create_directory(capture), ErrorCode::io, "Reference capture exists");
        }
        const auto all = values();
        auto g = take(gpu::MetalMatvec::create(argv[1]));
        json::Value::Array cases;
        for (uint32_t code = 0; code < 7; ++code) {
            auto op = static_cast<gpu::MetalReferenceOperation>(code);
            std::vector<float> input;
            for (float x : all) {
                if (((code != 1 && code != 6) || x > 0) && ((code != 0 && code != 5) || std::isfinite(std::exp(x)))) {
                    input.push_back(x);
                }
            }
            auto cpu = reference(input, op);
            auto data = take(g.upload_vector(input));
            auto actual = take(g.download(take(g.reference_activation(data, op))));
            auto unchanged = take(g.download(data));
            require(std::ranges::equal(std::as_bytes(std::span(input)), std::as_bytes(std::span(unchanged))),
                    ErrorCode::numerical,
                    "Reference input readonly");
            uint64_t differences = 0;
            double maximum = 0;
            for (size_t i = 0; i < input.size(); ++i) {
                if (std::bit_cast<uint32_t>(actual[i]) != std::bit_cast<uint32_t>(cpu[i])) {
                    if (differences < 5) {
                        std::println("DIFF op={} index={} input={:08x} actual={:08x} cpu={:08x}",
                                     code,
                                     i,
                                     std::bit_cast<uint32_t>(input[i]),
                                     std::bit_cast<uint32_t>(actual[i]),
                                     std::bit_cast<uint32_t>(cpu[i]));
                    }
                    ++differences;
                }
                maximum = std::max(maximum, std::abs(double(actual[i]) - cpu[i]));
            }
            require(std::isfinite(maximum), ErrorCode::numerical, "Reference nonfinite result");
            if (code < 5) {
                require(differences == 0, ErrorCode::numerical, "Reference SDK complete bits differ");
            }
            if (!capture.empty()) {
                save(capture / std::format("op{}-input.f32", code), input);
                save(capture / std::format("op{}-cpu.f32", code), cpu);
                save(capture / std::format("op{}-gpu.f32", code), actual);
            }
            cases.emplace_back(json::Value::Object{{"operation", json::number(uint64_t(code))},
                                                   {"values", json::number(uint64_t(input.size()))},
                                                   {"different_words", json::number(differences)}});
            std::println("RESULT op={} values={} differences={} max_abs={}", code, input.size(), differences, maximum);
            require(std::fflush(stdout) == 0, ErrorCode::io, "Reference progress flush");
        }
        controls(argv[1], argc >= 3 ? argv[2] : "");
        test::gpu_runtime_identity(KS_EXPECTED_LLVM_ROOT);
        if (!capture.empty()) {
            auto text = json::dump(json::Value(
                            json::Value::Object{{"profile", json::Value(std::string(g.reference_math_profile()))},
                                                {"cases", json::Value(std::move(cases))},
                                                {"whole_model_acceptance", json::Value(false)}})) +
                        "\n";
            std::ofstream f(capture / "manifest.json");
            f.write(text.data(), std::streamsize(text.size()));
            f.close();
            require(bool(f), ErrorCode::io, "Reference manifest write");
        }
        return 0;
    }
    catch (const std::exception& e) {
        std::println(stderr, "{}", e.what());
        return 1;
    }
}
