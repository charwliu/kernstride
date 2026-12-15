/** @file
 * @brief 固定ARM F16行点积的全输出位、归约边界、常驻生命周期与失败隔离。 */
#include <array>
#include <bit>
#include <cfenv>
#include <format>
#include <fstream>
#include <print>
#include "../../src/cpu/f16_dot_internal.hpp"
#include "kernstride/metal_matvec.hpp"
#include "runtime.hpp"
namespace {
using namespace engine;
/** @brief 提取成功结果。 @tparam T 值类型。 @param r 结果。 @return 成功值。 */
template <class T>
T take(Result<T> r) {
    if (!r) {
        fail(r.error().code, r.error().message);
    }
    return std::move(*r);
}
/** @brief 逐原始位比较。 @param a 实际。 @param b 参考。 */
void exact(std::span<const float> a, std::span<const float> b) {
    require(a.size() == b.size(), ErrorCode::numerical, "Half dot shape");
    for (size_t i = 0; i < a.size(); ++i) {
        require(
            std::bit_cast<uint32_t>(a[i]) == std::bit_cast<uint32_t>(b[i]),
            ErrorCode::numerical,
            std::format(
                "Half dot row{} {:08x} != {:08x}", i, std::bit_cast<uint32_t>(a[i]), std::bit_cast<uint32_t>(b[i])));
    }
}
/** @brief 保存完整原始数组。 @param p 目标。 @param x 数据。 */
void save(const std::filesystem::path& p, std::span<const float> x) {
    std::ofstream f(p, std::ios::binary);
    f.write(reinterpret_cast<const char*>(x.data()), std::streamsize(x.size_bytes()));
    f.close();
    require(bool(f), ErrorCode::io, "Half dot capture close");
}
/** @brief 多宽度、两级归约和余数的全位比较。 @param lib 库。 @param out 可选采集新目录。 */
void arithmetic(const std::filesystem::path& lib, const std::filesystem::path& out) {
    auto g = take(gpu::MetalMatvec::create(lib));
    require(g.has_half_dot_kernel() && g.half_dot_math_profile() == gpu::metal_half_dot_math_profile,
            ErrorCode::unsupported,
            "Half dot capability/profile");
    if (!out.empty()) {
        require(std::filesystem::create_directory(out), ErrorCode::io, "Half dot new capture");
    }
    constexpr std::array<size_t, 24> widths{1,   2,   3,   15,  31,  32,  33,  63,   64,   65,   127,  128,
                                            129, 255, 256, 257, 383, 511, 512, 1023, 1024, 2048, 4095, 4096};
    uint32_t seed = 104729;
    const auto next = [&] {
        seed = seed * 1664525u + 1013904223u;
        return std::bit_cast<float>((seed & 0x807fffffu) | ((110u + ((seed >> 24) % 16)) << 23));
    };
    size_t index = 0;
    for (const auto width : widths) {
        constexpr size_t rows = 67;
        std::vector<float> matrix(rows * width), vector(width), cpu(rows);
        for (auto& x : matrix) {
            x = next();
        }
        for (auto& x : vector) {
            x = next();
        }
        // 首行和输入含零符号及最小半精度次正规；不以随机数据替代边界。
        matrix[0] = -0.f;
        vector[0] = 0x1p-24f;
        if (width > 1) {
            matrix[1] = -0x1p-24f;
            vector[1] = .5f;
        }
        for (size_t r = 0; r < rows; ++r) {
            cpu[r] = cpu::detail::dot_f16_unchecked(
                width,
                [&](size_t c) { return cpu::detail::half_round(matrix[r * width + c]); },
                [&](size_t c) { return cpu::detail::half_round(vector[c]); });
        }
        {
            auto m = take(g.upload_vector(matrix)), v = take(g.upload_vector(vector));
            const auto before = g.resident_bytes();
            auto result = take(g.half_dot_rows(m, v, rows));
            auto actual = take(g.download(result));
            exact(actual, cpu);
            require(g.resident_bytes() == before + rows * 4, ErrorCode::numerical, "Half dot persistent charge");
            exact(take(g.download(m)), matrix);
            exact(take(g.download(v)), vector);
            if (!out.empty()) {
                const auto base = out / std::to_string(index);
                require(std::filesystem::create_directory(base), ErrorCode::io, "Half dot case directory");
                save(base / "matrix.f32", matrix);
                save(base / "vector.f32", vector);
                save(base / "cpu.f32", cpu);
                save(base / "gpu.f32", actual);
            }
        }
        require(g.resident_bytes() == 0 && !g.failed(), ErrorCode::numerical, "Half dot lifetime");
        ++index;
    }
    // 先在lane0留下负最小次正规，再遇到F32双重舍入反例，归约保留正确F16值。
    std::vector<float> a(64), b(64);
    a[0] = -0x1p-24f;
    b[0] = 1.f;
    a[32] = 1.0009765625f;
    b[32] = 1.5f;
    auto m = take(g.upload_vector(a)), v = take(g.upload_vector(b));
    exact(take(g.download(take(g.half_dot_rows(m, v, 1)))), std::array{1.5009765625f});
    // 非整32宽度的尾部乘积保留F32范围，不误舍入到半精度。
    auto h = take(g.upload_vector(std::array{65504.f}));
    exact(take(g.download(take(g.half_dot_rows(h, h, 1)))), std::array{4290774016.f});
    if (!out.empty()) {
        std::ofstream f(out / "manifest.json");
        const auto raw =
            json::dump(json::Value(json::Value::Object{{"profile", json::Value(std::string(g.half_dot_math_profile()))},
                                                       {"cases", json::number(uint64_t(widths.size()))},
                                                       {"rows", json::number(uint64_t(67))},
                                                       {"whole_model_acceptance", json::Value(false)}})) +
            "\n";
        f.write(raw.data(), std::streamsize(raw.size()));
        f.close();
        require(bool(f), ErrorCode::io, "Half dot manifest close");
    }
    std::println("PASS Half dot 24 widths/1608 complete words/readonly/lifetime/double-round trap/F32 tail range");
}
/** @brief 预检拒绝和提交后的输入/乘加/归约故障。 @param lib 新库。 @param old 旧库。 */
void contracts(const std::filesystem::path& lib, const std::filesystem::path& old) {
    auto g = take(gpu::MetalMatvec::create(lib)), other = take(gpu::MetalMatvec::create(lib));
    auto a = take(g.upload_vector(std::array{1.f, 2.f})), b = take(g.upload_vector(std::array{1.f}));
    auto foreign = take(other.upload_vector(std::array{1.f, 2.f}));
    const auto charge = g.resident_bytes();
    require(!g.half_dot_rows({}, a, 1) && !g.half_dot_rows(a, {}, 1) && !g.half_dot_rows(a, b, 0) &&
                !g.half_dot_rows(a, a, 2) && !g.half_dot_rows(a, b, uint64_t(UINT32_MAX) + 1) &&
                !g.half_dot_rows(foreign, a, 1) && !g.half_dot_rows(a, foreign, 1) && !g.failed() &&
                g.resident_bytes() == charge,
            ErrorCode::numerical,
            "Half dot preflight healthy");
    const int mode = std::fegetround();
    require(std::fesetround(FE_UPWARD) == 0, ErrorCode::unsupported, "Half dot rounding set");
    const auto refusal = g.half_dot_rows(a, a, 1);
    require(std::fesetround(mode) == 0, ErrorCode::unsupported, "Half dot rounding restore");
    require(!refusal && !g.failed(), ErrorCode::numerical, "Half dot rounding healthy");
    for (uint64_t budget : {263, 264}) {
        auto d = take(gpu::MetalMatvec::create(lib, budget));
        std::vector<float> x(32, 1);
        auto m = take(d.upload_vector(x)), v = take(d.upload_vector(x));
        auto r = d.half_dot_rows(m, v, 1);
        require(bool(r) == (budget == 264) && !d.failed(), ErrorCode::numerical, "Half dot exact budget");
        if (r) {
            exact(take(d.download(*r)), std::array{32.f});
        }
    }
    for (size_t fault = 0; fault < 4; ++fault) {
        auto d = take(gpu::MetalMatvec::create(lib));
        const size_t n = fault == 0 ? 1 : (fault == 2 ? 64 : 32);
        std::vector<float> x(n), y(n, 1);
        x[0] = fault == 0 ? 70000.f : 65504.f;
        if (fault == 1) {
            y[0] = 2;
        }
        if (fault == 2) {
            x[32] = 65504;
        }
        if (fault == 3) {
            x[16] = 65504;
        }
        auto m = take(d.upload_vector(x)), v = take(d.upload_vector(y));
        const auto before = d.resident_bytes();
        auto r = d.half_dot_rows(m, v, 1);
        require(!r && r.error().code == ErrorCode::numerical && d.failed() && d.resident_bytes() == before &&
                    !d.download(m),
                ErrorCode::numerical,
                "Half dot submitted fault isolation");
    }
    if (!old.empty()) {
        auto d = take(gpu::MetalMatvec::create(old));
        auto x = take(d.upload_vector(std::array{1.f}));
        auto r = d.half_dot_rows(x, x, 1);
        require(!d.has_half_dot_kernel() && d.half_dot_math_profile().empty() && !r &&
                    r.error().code == ErrorCode::unsupported && !d.failed(),
                ErrorCode::numerical,
                "Half dot old capability");
    }
    std::println("PASS Half dot healthy preflight/budget/rounding/old-library/four submitted numerical faults");
}
} // namespace
/** @brief 验证GPU行点积。 @param argc 参数数。 @param argv LIB [OLD [CAPTURE]]。 @return 成功零。 */
int main(int argc, char** argv) {
    try {
        require(argc >= 2 && argc <= 4, engine::ErrorCode::invalid_argument, "Expected LIB [OLD [CAPTURE]]");
        arithmetic(argv[1], argc == 4 ? argv[3] : "");
        contracts(argv[1], argc >= 3 ? argv[2] : "");
        engine::test::gpu_runtime_identity(KS_EXPECTED_LLVM_ROOT);
        return 0;
    }
    catch (const std::exception& e) {
        std::println(stderr, "{}", e.what());
        return 1;
    }
}
