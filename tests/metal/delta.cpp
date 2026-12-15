/** @file
 * @brief GDN常驻递推的位比较、连续状态、边界/隔离及固定llama.cpp参考核验。 */
#include <CommonCrypto/CommonDigest.h>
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
#include "kernstride/mapped_file.hpp"
#include "kernstride/metal_matvec.hpp"
#include "runtime.hpp"

namespace {
using namespace engine;
/** @brief 提取成功值。 @tparam T 类型。 @param result 结果。 @return 成功值。 */
template <class T>
T take(Result<T> result) {
    if (!result) {
        fail(result.error().code, result.error().message);
    }
    return std::move(*result);
}
/** @brief 逐位比较包括符号零。 @param a 实际数组。 @param b 期望数组。 */
void exact(std::span<const float> a, std::span<const float> b) {
    require(a.size() == b.size(), ErrorCode::numerical, "Delta comparison shape");
    for (size_t i = 0; i < a.size(); ++i) {
        require(std::bit_cast<uint32_t>(a[i]) == std::bit_cast<uint32_t>(b[i]),
                ErrorCode::numerical,
                std::format("Delta bits differ index{} actual{:08x} expected{:08x}",
                            i,
                            std::bit_cast<uint32_t>(a[i]),
                            std::bit_cast<uint32_t>(b[i])));
    }
}
/** @brief 含已计算衰减值的完整主机输入，只用于测试。 */
struct Inputs {
    std::vector<float> q;     ///< Q。
    std::vector<float> k;     ///< K。
    std::vector<float> v;     ///< V。
    std::vector<float> decay; ///< 衰减因子。
    std::vector<float> beta;  ///< 更新率。
    std::vector<float> state; ///< 初始状态。
};
/** @brief 上传六个只读输入。 @param gpu 执行器。 @param x 主机输入。 @return 拥有的设备输入。 */
std::array<gpu::MetalVector, 6> upload(gpu::MetalMatvec& gpu, const Inputs& x) {
    return {take(gpu.upload_vector(x.q)),
            take(gpu.upload_vector(x.k)),
            take(gpu.upload_vector(x.v)),
            take(gpu.upload_vector(x.decay)),
            take(gpu.upload_vector(x.beta)),
            take(gpu.upload_vector(x.state))};
}
/** @brief 调用递推。 @param gpu 执行器。 @param shape 形状。 @param x 完整设备输入。 @return 设备结果。 */
Result<gpu::MetalDeltaOutput>
run(gpu::MetalMatvec& gpu, gpu::MetalDeltaShape shape, const std::array<gpu::MetalVector, 6>& x) {
    return gpu.delta_recur128(shape, x[0], x[1], x[2], x[3], x[4], x[5]);
}
/** @brief 独立CPU同输入递推；使用原生F32/FMA和既有ARM16点积。
 * @param s 形状。 @param x 已计算衰减的真实输入。 @return 输出和最终状态。
 */
cpu::DeltaOutput reference(gpu::MetalDeltaShape s, const Inputs& x) {
    cpu::DeltaOutput out{std::vector<float>(size_t(s.tokens) * s.value_heads * 128), x.state};
    const float scale = 1.f / std::sqrt(128.f);
    require(std::bit_cast<uint32_t>(scale) == 0x3db504f3u, ErrorCode::numerical, "Delta scale bits");
    for (size_t t = 0; t < s.tokens; ++t) {
        for (size_t h = 0; h < s.value_heads; ++h) {
            const auto base = (t * s.key_heads + h % s.key_heads) * 128;
            const auto key = std::span(x.k).subspan(base, 128), query = std::span(x.q).subspan(base, 128);
            for (size_t j = 0; j < 128; ++j) {
                auto row = std::span(out.state).subspan((h * 128 + j) * 128, 128);
                for (float& item : row) {
                    item *= x.decay[t * s.value_heads + h];
                }
                const float prediction = take(cpu::dot_f32(row, key, cpu::DotReduction::arm_fma16));
                const float residual =
                    (x.v[(t * s.value_heads + h) * 128 + j] - prediction) * x.beta[t * s.value_heads + h];
                for (size_t i = 0; i < 128; ++i) {
                    row[i] = std::fma(key[i], residual, row[i]);
                }
                out.values[(t * s.value_heads + h) * 128 + j] =
                    take(cpu::dot_f32(row, query, cpu::DotReduction::arm_fma16)) * scale;
            }
        }
    }
    return out;
}
/** @brief 构造非对称状态与不相同的头，区分取模映射和普通GQA。 @param s 形状。 @return 输入。 */
Inputs inputs(gpu::MetalDeltaShape s) {
    Inputs x;
    const auto fill = [](size_t n, size_t seed, float scale) {
        std::vector<float> v(n);
        for (size_t i = 0; i < n; ++i) {
            v[i] = float(int((i * 17 + seed) % 61) - 30) * scale;
        }
        return v;
    };
    x.q = fill(size_t(s.tokens) * s.key_heads * 128, 7, 0x1p-10f);
    x.k = fill(x.q.size(), 13, 0x1p-10f);
    x.v = fill(size_t(s.tokens) * s.value_heads * 128, 19, 0x1p-7f);
    x.state = fill(size_t(s.value_heads) * 128 * 128, 31, 0x1p-12f);
    x.decay.resize(size_t(s.tokens) * s.value_heads);
    x.beta.resize(x.decay.size());
    for (size_t i = 0; i < x.decay.size(); ++i) {
        x.decay[i] = float(i % 5) * .25f;
        x.beta[i] = float((i + 3) % 5) * .25f;
    }
    return x;
}
/** @brief 比较批次与始终留在GPU的逐词元状态续接。 @param gpu 执行器。 @param s 形状。 @param x 输入。
 * @param expected_values 外部或独立CPU的完整输出。 @param expected_state 完整最终状态。
 * @return 从批次GPU结果下载的完整输出和状态，供独立归档；不返回参考数组。
 */
cpu::DeltaOutput compare(gpu::MetalMatvec& gpu, gpu::MetalDeltaShape s, const Inputs& x,
                         std::span<const float> expected_values, std::span<const float> expected_state) {
    const auto before = gpu.resident_bytes();
    cpu::DeltaOutput captured;
    {
        auto device = upload(gpu, x);
        const auto charged = gpu.resident_bytes();
        auto output = take(run(gpu, s, device));
        require(gpu.resident_bytes() == charged + (expected_values.size() + expected_state.size()) * 4,
                ErrorCode::numerical,
                "Delta persistent output budget");
        captured.values = take(gpu.download(output.values));
        captured.state = take(gpu.download(output.state));
        exact(captured.values, expected_values);
        exact(captured.state, expected_state);
        for (size_t i = 0; i < device.size(); ++i) {
            const std::array originals{&x.q, &x.k, &x.v, &x.decay, &x.beta, &x.state};
            exact(take(gpu.download(device[i])), *originals[i]);
        }
        auto state = take(gpu.upload_vector(x.state));
        std::vector<float> sequence;
        for (size_t t = 0; t < s.tokens; ++t) {
            const auto slice = [t](const std::vector<float>& v, size_t width) {
                return std::vector<float>(v.begin() + t * width, v.begin() + (t + 1) * width);
            };
            auto q = take(gpu.upload_vector(slice(x.q, s.key_heads * 128))),
                 k = take(gpu.upload_vector(slice(x.k, s.key_heads * 128))),
                 v = take(gpu.upload_vector(slice(x.v, s.value_heads * 128))),
                 d = take(gpu.upload_vector(slice(x.decay, s.value_heads))),
                 b = take(gpu.upload_vector(slice(x.beta, s.value_heads)));
            auto next = take(gpu.delta_recur128({1, s.key_heads, s.value_heads}, q, k, v, d, b, state));
            const auto values = take(gpu.download(next.values));
            sequence.insert(sequence.end(), values.begin(), values.end());
            state = std::move(next.state);
        }
        exact(sequence, expected_values);
        exact(take(gpu.download(state)), expected_state);
    }
    require(gpu.resident_bytes() == before, ErrorCode::numerical, "Delta budget not returned");
    return captured;
}
/** @brief 手工布局/符号零与通用头映射覆盖。 @param library 库路径。 */
void arithmetic(const std::filesystem::path& library) {
    auto gpu = take(gpu::MetalMatvec::create(library));
    require(gpu.has_delta_kernel() && gpu.delta_math_profile() == gpu::metal_delta_math_profile,
            ErrorCode::unsupported,
            "Delta capability/profile");
    for (auto shape : {gpu::MetalDeltaShape{1, 1, 1}, gpu::MetalDeltaShape{7, 2, 4}, gpu::MetalDeltaShape{4, 3, 6}}) {
        auto x = inputs(shape);
        const auto ref = reference(shape, x);
        compare(gpu, shape, x, ref.values, ref.state);
    }
    auto x = inputs({1, 1, 1});
    for (size_t i = 0; i < x.q.size(); ++i) {
        x.q[i] = std::numeric_limits<float>::denorm_min();
        x.k[i] = 0;
    }
    for (size_t i = 0; i < x.state.size(); ++i) {
        x.state[i] = i % 2 ? -0.f : 0.f;
    }
    x.decay[0] = -0.f;
    x.beta[0] = -0.f;
    const auto ref = reference({1, 1, 1}, x);
    compare(gpu, {1, 1, 1}, x, ref.values, ref.state);
    std::println("PASS delta128 modulo heads /state axes /signed zero /subnormal /GPU continuation");
}
/** @brief 参数、预算、舍入、跨上下文、移动及提交后隔离验证。 @param library 新库。 @param old 可选旧库。 */
void controls(const std::filesystem::path& library, const std::filesystem::path& old) {
    auto gpu = take(gpu::MetalMatvec::create(library));
    auto x = inputs({1, 1, 1});
    auto device = upload(gpu, x);
    const auto charged = gpu.resident_bytes();
    for (auto shape : {gpu::MetalDeltaShape{0, 1, 1},
                       gpu::MetalDeltaShape{4097, 1, 1},
                       gpu::MetalDeltaShape{1, 0, 1},
                       gpu::MetalDeltaShape{1, 2, 3},
                       gpu::MetalDeltaShape{1, UINT32_MAX, UINT32_MAX},
                       gpu::MetalDeltaShape{2, 1, 1}}) {
        require(!run(gpu, shape, device) && !gpu.failed() && gpu.resident_bytes() == charged,
                ErrorCode::numerical,
                "Delta shape rejection changed state");
    }
    gpu::MetalVector empty;
    require(!gpu.delta_recur128({1, 1, 1}, empty, device[1], device[2], device[3], device[4], device[5]),
            ErrorCode::numerical,
            "Delta empty input accepted");
    auto other = take(gpu::MetalMatvec::create(library));
    auto foreign = take(other.upload_vector(x.q));
    require(!gpu.delta_recur128({1, 1, 1}, foreign, device[1], device[2], device[3], device[4], device[5]) &&
                !gpu.failed(),
            ErrorCode::numerical,
            "Delta foreign context accepted");
    require(std::fesetround(FE_DOWNWARD) == 0, ErrorCode::unsupported, "Delta rounding setup");
    auto rejected = run(gpu, {1, 1, 1}, device);
    require(std::fesetround(FE_TONEAREST) == 0, ErrorCode::unsupported, "Delta rounding restore");
    require(!rejected && rejected.error().code == ErrorCode::unsupported && !gpu.failed(),
            ErrorCode::numerical,
            "Delta rounding accepted");
    const auto needed = (x.v.size() + x.state.size()) * 4 + 4;
    auto small = take(gpu::MetalMatvec::create(library, charged + needed - 1));
    auto sd = upload(small, x);
    require(!run(small, {1, 1, 1}, sd) && !small.failed() && small.resident_bytes() == charged,
            ErrorCode::numerical,
            "Delta budget rejection");
    auto exact_gpu = take(gpu::MetalMatvec::create(library, charged + needed));
    auto ed = upload(exact_gpu, x);
    auto result = take(run(exact_gpu, {1, 1, 1}, ed));
    require(!exact_gpu.failed(), ErrorCode::numerical, "Delta exact budget failed");
    auto moved = std::move(gpu);
    auto mr = take(run(moved, {1, 1, 1}, device));
    require(!gpu.has_delta_kernel() && gpu.delta_math_profile().empty(),
            ErrorCode::numerical,
            "Delta moved executor capability");
    const auto ref = reference({1, 1, 1}, x);
    exact(take(moved.download(mr.state)), ref.state);
    for (int mode = 0; mode < 3; ++mode) {
        auto failed = take(gpu::MetalMatvec::create(library));
        auto bad = x;
        if (mode == 0) {
            bad.decay[0] = 1.25f;
        } else if (mode == 1) {
            bad.beta[0] = -.25f;
        } else {
            std::ranges::fill(bad.state, std::numeric_limits<float>::max());
            std::ranges::fill(bad.k, 2.f);
            bad.decay[0] = 1;
        }
        auto bd = upload(failed, bad);
        const auto bytes = failed.resident_bytes();
        const auto bad_result = run(failed, {1, 1, 1}, bd);
        require(!bad_result && bad_result.error().code == ErrorCode::numerical && failed.failed() &&
                    failed.resident_bytes() == bytes && !failed.download(bd[5]) && !run(failed, {1, 1, 1}, bd),
                ErrorCode::numerical,
                "Delta submitted failure not isolated");
    }
    if (!old.empty()) {
        auto legacy = take(gpu::MetalMatvec::create(old));
        auto ld = upload(legacy, x);
        const auto bytes = legacy.resident_bytes();
        auto lr = run(legacy, {1, 1, 1}, ld);
        require(!legacy.has_delta_kernel() && legacy.delta_math_profile().empty() && !lr &&
                    lr.error().code == ErrorCode::unsupported && !legacy.failed() && legacy.resident_bytes() == bytes,
                ErrorCode::numerical,
                "Delta old library rejection");
    }
    std::println("PASS delta128 ownership /shape /rounding /budget /move /submitted isolation /old capability");
}
/** @brief 将实际下载的F32位写入新文件；任何失败均不发布成功清单。
 * @param path 新文件路径。 @param values 完整原始数组。 */
void save(const std::filesystem::path& path, std::span<const float> values) {
    static_assert(std::endian::native == std::endian::little);
    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    stream.write(reinterpret_cast<const char*>(values.data()), std::streamsize(values.size_bytes()));
    stream.close();
    require(bool(stream), ErrorCode::io, "Delta capture write failed");
}
/** @brief SHA守卫后读取原始GDNREF01夹具，并按相同CPU expf准备衰减。
 * @param library 新库。 @param fixture 完整外部参考文件。
 * @param capture 可选的新目录，导出实际GPU数组与CPU预备衰减；已有路径拒绝。
 */
void external(const std::filesystem::path& library, const std::filesystem::path& fixture,
              const std::filesystem::path& capture) {
    if (!capture.empty()) {
        require(std::filesystem::create_directory(capture), ErrorCode::io, "Delta capture directory exists");
    }
    auto mapping = take(MappedFile::open(fixture));
    require(mapping->size() == 19351868, ErrorCode::invalid_argument, "Delta reference size");
    std::array<unsigned char, CC_SHA256_DIGEST_LENGTH> digest{};
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    CC_SHA256(mapping->slice(0, mapping->size()).data(), CC_LONG(mapping->size()), digest.data());
#pragma clang diagnostic pop
    std::string hash;
    for (auto byte : digest) {
        hash += std::format("{:02x}", byte);
    }
    require(hash == "628b46d6767f72627b6fac2bf0d79e873fd759ff288d39df5e989d0fbe22c1cb",
            ErrorCode::invalid_argument,
            "Delta reference SHA-256");
    Cursor cursor(mapping->slice(0, mapping->size()));
    auto magic = cursor.take(8);
    const auto u32 = [&] { return cursor.integer<uint32_t>(); };
    const auto floats = [&](size_t n) {
        std::vector<float> v(n);
        for (float& item : v) {
            item = std::bit_cast<float>(u32());
        }
        return v;
    };
    require(std::string_view(reinterpret_cast<const char*>(magic.data()), 8) == "GDNREF01" && u32() == 3,
            ErrorCode::invalid_argument,
            "Delta reference header");
    auto gpu = take(gpu::MetalMatvec::create(library));
    size_t values = 0;
    for (uint32_t tokens : {1u, 7u, 129u}) {
        require(u32() == tokens && u32() == 16 && u32() == 32 && u32() == 128,
                ErrorCode::invalid_argument,
                "Delta reference dimensions");
        const gpu::MetalDeltaShape shape{tokens, 16, 32};
        Inputs x;
        x.q = floats(tokens * 2048);
        x.k = floats(tokens * 2048);
        x.v = floats(tokens * 4096);
        auto log_decay = floats(tokens * 32);
        x.beta = floats(tokens * 32);
        x.state = floats(32 * 128 * 128);
        const auto expected = floats(tokens * 4096), state = floats(32 * 128 * 128);
        const auto cpu = take(cpu::gated_delta(
            {tokens, 16, 32, 128}, x.q, x.k, x.v, log_decay, x.beta, x.state, cpu::DotReduction::arm_fma16));
        exact(cpu.values, expected);
        exact(cpu.state, state);
        for (float v : log_decay) {
            x.decay.push_back(std::exp(v));
        }
        auto actual = compare(gpu, shape, x, expected, state);
        if (!capture.empty()) {
            save(capture / std::format("decay-{}.f32", tokens), x.decay);
            save(capture / std::format("values-{}.f32", tokens), actual.values);
            save(capture / std::format("state-{}.f32", tokens), actual.state);
        }
        values += expected.size() + state.size();
        std::println("PASS delta128 llama.cpp full output/state and GPU-only continuation tokens={}", tokens);
    }
    require(cursor.remaining() == 0, ErrorCode::invalid_argument, "Delta fixture trailing bytes");
    std::println("PASS delta128 external values={} exact", values);
    if (!capture.empty()) {
        const auto manifest = std::format(
            R"({{"schema":"metal-delta-capture-v1","profile":"{}","fixture_sha256":"{}","tokens":[1,7,129],"key_heads":16,"value_heads":32,"head_dim":128,"dtype":"F32LE","output_source":"gpu-download","decay_source":"cpu-std-exp-float","qwen_model_integration":false,"whole_model_acceptance":false}})",
            gpu::metal_delta_math_profile,
            hash);
        std::ofstream stream(capture / "manifest.json", std::ios::binary);
        stream.write(manifest.data(), std::streamsize(manifest.size()));
        stream.close();
        require(bool(stream), ErrorCode::io, "Delta capture manifest write failed");
    }
}
} // namespace
/** @brief 实际GPU递推验证入口。 @param argc 参数数。 @param argv LIBRARY [FIXTURE [OLD_LIBRARY [CAPTURE]]]。 @return
 * 0成功。 */
int main(int argc, char** argv) {
    try {
        require(
            argc >= 2 && argc <= 5, ErrorCode::invalid_argument, "Expected LIBRARY [FIXTURE [OLD_LIBRARY [CAPTURE]]]");
        arithmetic(argv[1]);
        controls(argv[1], argc >= 4 ? std::filesystem::path(argv[3]) : std::filesystem::path{});
        if (argc >= 3) {
            external(argv[1], argv[2], argc == 5 ? std::filesystem::path(argv[4]) : std::filesystem::path{});
        }
        test::gpu_runtime_identity(KS_EXPECTED_LLVM_ROOT);
        return 0;
    }
    catch (const std::exception& error) {
        std::println(stderr, "{}", error.what());
        return 1;
    }
}
