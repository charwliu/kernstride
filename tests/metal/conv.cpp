/** @file
 * @brief 四抽头设备卷积的布局、舍入、GPU历史续接、预算及故障隔离验证。 */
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
/** @brief 提取成功结果。 @tparam T 结果类型。 @param r 结果。 @return 拥有的成功值。 */
template <class T>
T take(Result<T> r) {
    if (!r) {
        fail(r.error().code, r.error().message);
    }
    return std::move(*r);
}
/** @brief 完整比较F32位，保留符号零。 @param a 实际数组。 @param b 期望数组。 */
void exact(std::span<const float> a, std::span<const float> b) {
    require(a.size() == b.size(), ErrorCode::numerical, "Conv comparison shape");
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::bit_cast<uint32_t>(a[i]) != std::bit_cast<uint32_t>(b[i])) {
            fail(ErrorCode::numerical,
                 std::format("Conv bits index{} actual{:08x} expected{:08x}",
                             i,
                             std::bit_cast<uint32_t>(a[i]),
                             std::bit_cast<uint32_t>(b[i])));
        }
    }
}
/** @brief 保存完整原始位。 @param path 新目录中的文件。 @param values 实际数组。 */
void save(const std::filesystem::path& path, std::span<const float> values) {
    static_assert(std::endian::native == std::endian::little);
    std::ofstream stream(path, std::ios::binary);
    stream.write(reinterpret_cast<const char*>(values.data()), std::streamsize(values.size_bytes()));
    stream.close();
    require(bool(stream), ErrorCode::io, "Conv capture write");
}
/** @brief 只有测试使用的主机输入。 */
struct Inputs {
    std::vector<float> input;   ///< [词元,通道]。
    std::vector<float> kernel;  ///< [通道,4]。
    std::vector<float> history; ///< [通道,3]，最旧到最新。
};
/** @brief 非对称、不可交换的通道/抽头测试输入。 @param s 形状。 @return 主机输入。 */
Inputs inputs(gpu::MetalConvShape s) {
    Inputs x;
    const auto fill = [](size_t n, uint32_t seed) {
        std::vector<float> v(n);
        for (float& item : v) {
            seed = seed * 1664525u + 1013904223u;
            item = std::bit_cast<float>(0x3f000000u | (seed & 0x007fffffu)) - .75f;
        }
        return v;
    };
    x.input = fill(size_t(s.tokens) * s.channels, 17);
    x.kernel = fill(size_t(s.channels) * 4, 31);
    x.history = fill(size_t(s.channels) * 3, 97);
    return x;
}
/** @brief 上传三个只读输入。 @param gpu 执行器。 @param x 主机输入。 @return 设备输入。 */
std::array<gpu::MetalVector, 3> upload(gpu::MetalMatvec& gpu, const Inputs& x) {
    return {take(gpu.upload_vector(x.input)), take(gpu.upload_vector(x.kernel)), take(gpu.upload_vector(x.history))};
}
/** @brief 调用卷积。 @param gpu 执行器。 @param s 形状。 @param x 设备输入。 @return 设备输出。 */
Result<gpu::MetalConvOutput>
run(gpu::MetalMatvec& gpu, gpu::MetalConvShape s, const std::array<gpu::MetalVector, 3>& x) {
    return gpu.causal_conv4(s, x[0], x[1], x[2]);
}
/** @brief 验证同输入CPU结果、GPU历史续接及串接SiLU；仅导出真实GPU下载。
 * @param library 离线库。 @param s 形状。 @param x 只读主机测试输入。 @param capture 可选归档目录。 */
void compare(const std::filesystem::path& library, gpu::MetalConvShape s, const Inputs& x,
             const std::filesystem::path& capture) {
    auto gpu = take(gpu::MetalMatvec::create(library));
    require(gpu.has_conv4_kernel() && gpu.conv4_math_profile() == gpu::metal_conv4_math_profile,
            ErrorCode::unsupported,
            "Conv capability/profile");
    const auto expected = take(cpu::causal_conv1d(x.input, x.kernel, x.history, s.tokens, s.channels, 4));
    {
        auto device = upload(gpu, x);
        const auto charged = gpu.resident_bytes();
        auto out = take(run(gpu, s, device));
        require(gpu.resident_bytes() == charged + 4 * (expected.raw.size() + expected.history.size()),
                ErrorCode::numerical,
                "Conv output budget");
        const auto raw = take(gpu.download(out.raw)), history = take(gpu.download(out.history));
        exact(raw, expected.raw);
        exact(history, expected.history);
        exact(take(gpu.download(device[0])), x.input);
        exact(take(gpu.download(device[1])), x.kernel);
        exact(take(gpu.download(device[2])), x.history);
        auto silu = take(gpu.silu_stable(out.raw));
        const auto activated = take(gpu.download(silu));
        for (size_t i = 0; i < raw.size(); ++i) {
            const double e = std::exp(-std::abs(double(raw[i])));
            const double ideal = double(raw[i]) * (raw[i] >= 0 ? 1 / (1 + e) : e / (1 + e));
            require(std::isfinite(activated[i]) &&
                        std::abs(double(activated[i]) - ideal) <=
                            16 * 0x1p-23 * std::abs(ideal) + 16 * 0x1p-149 * (std::abs(double(raw[i])) + 1),
                    ErrorCode::numerical,
                    "Conv -> GPU stable SiLU bound");
        }
        auto state = take(gpu.upload_vector(x.history));
        std::vector<float> sequence;
        size_t consumed = 0;
        while (consumed < s.tokens) {
            // 短批次逐词元；长批次跨1/2/3和4096边界的可变切分，历史不下载。
            const auto step = uint32_t(
                std::min<size_t>(s.tokens - consumed, s.tokens <= 129 ? 1 : (consumed < 7 ? 1 : (consumed % 127) + 1)));
            auto part =
                take(gpu.upload_vector(std::span(x.input).subspan(consumed * s.channels, size_t(step) * s.channels)));
            auto next = take(gpu.causal_conv4({step, s.channels}, part, device[1], state));
            const auto values = take(gpu.download(next.raw));
            sequence.insert(sequence.end(), values.begin(), values.end());
            state = std::move(next.history);
            consumed += step;
        }
        exact(sequence, expected.raw);
        exact(take(gpu.download(state)), expected.history);
        if (!capture.empty()) {
            const auto prefix = std::format("{}-{}-", s.tokens, s.channels);
            save(capture / (prefix + "input.f32"), x.input);
            save(capture / (prefix + "kernel.f32"), x.kernel);
            save(capture / (prefix + "initial.f32"), x.history);
            save(capture / (prefix + "raw.f32"), raw);
            save(capture / (prefix + "history.f32"), history);
            save(capture / (prefix + "silu.f32"), activated);
        }
    }
    require(gpu.resident_bytes() == 0, ErrorCode::numerical, "Conv budget not returned");
    std::println("PASS conv4 tokens={} channels={} complete CPU bits /GPU history /SiLU", s.tokens, s.channels);
}
/** @brief 参数、所有权、舍入、精确预算及提交后隔离检查。 @param library 新库。 @param old 可选旧库。 */
void controls(const std::filesystem::path& library, const std::filesystem::path& old) {
    auto gpu = take(gpu::MetalMatvec::create(library));
    auto x = inputs({1, 1});
    auto device = upload(gpu, x);
    const auto charged = gpu.resident_bytes();
    for (auto shape : {gpu::MetalConvShape{0, 1},
                       gpu::MetalConvShape{4097, 1},
                       gpu::MetalConvShape{1, 0},
                       gpu::MetalConvShape{1, UINT32_MAX},
                       gpu::MetalConvShape{2, 1}}) {
        require(!run(gpu, shape, device) && !gpu.failed() && gpu.resident_bytes() == charged,
                ErrorCode::numerical,
                "Conv shape rejection changed state");
    }
    gpu::MetalVector empty;
    require(!gpu.causal_conv4({1, 1}, empty, device[1], device[2]) && !gpu.failed(),
            ErrorCode::numerical,
            "Conv empty input");
    auto other = take(gpu::MetalMatvec::create(library));
    auto foreign = take(other.upload_vector(x.kernel));
    require(!gpu.causal_conv4({1, 1}, device[0], foreign, device[2]) && !gpu.failed(),
            ErrorCode::numerical,
            "Conv foreign kernel");
    auto short_history = take(gpu.upload_vector(std::array{0.f, 0.f}));
    require(!gpu.causal_conv4({1, 1}, device[0], device[1], short_history) && !gpu.failed(),
            ErrorCode::numerical,
            "Conv history shape");
    require(std::fesetround(FE_DOWNWARD) == 0, ErrorCode::unsupported, "Conv rounding setup");
    auto rejected = run(gpu, {1, 1}, device);
    require(std::fesetround(FE_TONEAREST) == 0, ErrorCode::unsupported, "Conv rounding restore");
    require(!rejected && rejected.error().code == ErrorCode::unsupported && !gpu.failed(),
            ErrorCode::numerical,
            "Conv rounding accepted");
    const uint64_t needed = 4 * (1 + 3) + 4;
    auto small = take(gpu::MetalMatvec::create(library, charged + needed - 1));
    auto sd = upload(small, x);
    require(!run(small, {1, 1}, sd) && !small.failed() && small.resident_bytes() == charged,
            ErrorCode::numerical,
            "Conv budget one byte short");
    auto tight = take(gpu::MetalMatvec::create(library, charged + needed));
    auto td = upload(tight, x);
    {
        auto result = take(run(tight, {1, 1}, td));
        require(tight.resident_bytes() == charged + needed - 4, ErrorCode::numerical, "Conv exact budget");
    }
    require(tight.resident_bytes() == charged, ErrorCode::numerical, "Conv exact release");
    auto moved = std::move(gpu);
    require(!gpu.has_conv4_kernel() && gpu.conv4_math_profile().empty() && !run(gpu, {1, 1}, device),
            ErrorCode::numerical,
            "Conv moved executor");
    {
        auto out = take(run(moved, {1, 1}, device));
    }
    // 上传NaN/Inf由通用入口拒绝；有限输入产生的中间乘法/加法溢出必须在提交后隔离。
    for (bool product : {true, false}) {
        auto bad = take(gpu::MetalMatvec::create(library));
        Inputs bx{{product ? std::numeric_limits<float>::max() : 0.f},
                  product ? std::vector<float>{0, 0, 0, 2} : std::vector<float>{1, 1, 0, 0},
                  product
                      ? std::vector<float>{0, 0, 0}
                      : std::vector<float>{std::numeric_limits<float>::max(), std::numeric_limits<float>::max(), 0}};
        auto bd = upload(bad, bx);
        const auto before = bad.resident_bytes();
        auto failed = run(bad, {1, 1}, bd);
        require(!failed && failed.error().code == ErrorCode::numerical && bad.failed() &&
                    bad.resident_bytes() == before && !bad.download(bd[0]) && !run(bad, {1, 1}, bd),
                ErrorCode::numerical,
                "Conv submitted isolation");
    }
    auto fresh = take(gpu::MetalMatvec::create(library));
    auto fd = upload(fresh, x);
    auto recovered = take(run(fresh, {1, 1}, fd));
    exact(take(fresh.download(recovered.raw)), take(cpu::causal_conv1d(x.input, x.kernel, x.history, 1, 1, 4)).raw);
    const auto before_reject = fresh.resident_bytes();
    for (float invalid : {std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
        auto result = fresh.upload_vector(std::array{invalid});
        require(!result && result.error().code == ErrorCode::numerical && !fresh.failed() &&
                    fresh.resident_bytes() == before_reject,
                ErrorCode::numerical,
                "Conv nonfinite upload rejection");
    }
    if (!old.empty()) {
        auto legacy = take(gpu::MetalMatvec::create(old));
        auto ld = upload(legacy, x);
        auto result = run(legacy, {1, 1}, ld);
        require(!legacy.has_conv4_kernel() && legacy.conv4_math_profile().empty() && !result &&
                    result.error().code == ErrorCode::unsupported && !legacy.failed(),
                ErrorCode::numerical,
                "Conv old library capability");
    }
    std::println("PASS conv4 shape /ownership /rounding /budget /move /submitted isolation /old capability");
}
} // namespace
/** @brief 实际设备执行入口。 @param argc 参数数。 @param argv LIBRARY [OLD_LIBRARY [CAPTURE]]。 @return 成功0。 */
int main(int argc, char** argv) {
    try {
        require(argc >= 2 && argc <= 4, ErrorCode::invalid_argument, "Expected LIBRARY [OLD_LIBRARY [CAPTURE]]");
        const std::filesystem::path library = argv[1], old = argc >= 3 ? argv[2] : "",
                                    capture = argc == 4 ? argv[3] : "";
        if (!capture.empty()) {
            require(std::filesystem::create_directory(capture), ErrorCode::io, "Conv capture exists");
        }
        compare(library, {1, 1}, {{2}, {1, 2, 3, 4}, {-3, -2, -1}}, capture);
        const float eps = 0x1p-23f;
        Inputs cancellation{{0, 0}, {1, 1 - eps, 0, 0, 1, 1, 1, 1}, {-1, 1 + eps, 0, -0.f, 0.f, -0.f}};
        require(std::fma(cancellation.history[1], cancellation.kernel[1], -1.f) != 0,
                ErrorCode::numerical,
                "Conv FMA witness");
        compare(library, {1, 2}, cancellation, capture);
        Inputs subnormal{{std::numeric_limits<float>::denorm_min(), -std::numeric_limits<float>::denorm_min(), -0.f},
                         {0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1},
                         {-0.f, 0.f, -0.f, -0.f, 0.f, -0.f, -0.f, 0.f, -0.f}};
        compare(library, {1, 3}, subnormal, capture);
        const auto maximum = std::numeric_limits<float>::max();
        compare(library,
                {1, 4},
                {{maximum, maximum, maximum, maximum},
                 {.5, -.5, 0, .25, .5, -.5, 0, .25, .5, -.5, 0, .25, .5, -.5, 0, .25},
                 {maximum, maximum, 0, maximum, maximum, 0, maximum, maximum, 0, maximum, maximum, 0}},
                capture);
        for (auto s : {gpu::MetalConvShape{2, 2}, {3, 65}, {4, 63}, {7, 128}, {129, 8192}, {4096, 3}}) {
            compare(library, s, inputs(s), capture);
        }
        controls(library, old);
        test::gpu_runtime_identity(KS_EXPECTED_LLVM_ROOT);
        if (!capture.empty()) {
            const auto text = std::format(
                R"({{"schema":"metal-conv-capture-v1","profile":"{}","silu_profile":"{}","cases":[[1,1],[1,2],[1,3],[1,4],[2,2],[3,65],[4,63],[7,128],[129,8192],[4096,3]],"dtype":"F32LE","output_source":"gpu-download","qwen_model_integration":false}})",
                gpu::metal_conv4_math_profile,
                gpu::metal_stable_silu_math_profile);
            std::ofstream stream(capture / "manifest.json", std::ios::binary);
            stream.write(text.data(), std::streamsize(text.size()));
            stream.close();
            require(bool(stream), ErrorCode::io, "Conv manifest write");
        }
        return 0;
    }
    catch (const std::exception& error) {
        std::println(stderr, "{}", error.what());
        return 1;
    }
}
