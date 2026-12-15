/** @file
 * @brief 常驻GPU RMS的独立550例参考、IEEE位边界、诊断阶段及所有权/失败检查。
 */
#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstring>
#include <format>
#include <fstream>
#include <limits>
#include <print>
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#include <CommonCrypto/CommonDigest.h>
#include "../../src/cpu/rms_cascade_internal.hpp"
#include "../../src/metal/tensor_dispatch_internal.hpp"
#include "kernstride/metal_matvec.hpp"
#include "runtime.hpp"

namespace {
using namespace engine;
/** @brief 提取成功值。 @tparam T 类型。 @param value 结果。 @return 值。 */
template <class T>
T take(Result<T> value) {
    if (!value) {
        fail(value.error().code, value.error().message);
    }
    return std::move(*value);
}
/** @brief 完整比较F32位并报告首偏差。 @param a 实际。 @param b 参考。 @param label 场景。 */
void exact(std::span<const float> a, std::span<const float> b, std::string_view label) {
    require(a.size() == b.size(), ErrorCode::numerical, "RMS output dimensions differ");
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::bit_cast<uint32_t>(a[i]) != std::bit_cast<uint32_t>(b[i])) {
            fail(ErrorCode::numerical,
                 std::format("{} element{} actual={:08x} reference={:08x}",
                             label,
                             i,
                             std::bit_cast<uint32_t>(a[i]),
                             std::bit_cast<uint32_t>(b[i])));
        }
    }
}
/** @brief 独立CPU计算归约诊断；不调用GPU实现。 @param x 输入。 @param eps epsilon。
 * @param mode 归约。 @return 四个F32阶段与F64平方和的原始位。 */
gpu::MetalRmsDiagnostics diagnostic(std::span<const float> x, float eps, cpu::RmsReduction mode) {
    gpu::MetalRmsDiagnostics out;
    if (mode == cpu::RmsReduction::f64_sum) {
        double sum = 0;
        for (float value : x) {
            const float square = value * value;
            sum += double(square);
        }
        out.square_sum = float(sum);
        out.square_sum_f64_bits = std::bit_cast<uint64_t>(sum);
        out.mean = float(sum / double(x.size()));
    } else {
        if (mode == cpu::RmsReduction::arm_cascade_f32) {
            out.square_sum = cpu::detail::rms_square_sum_cascade(x);
        } else {
            for (float value : x) {
                const float square = value * value;
                out.square_sum += square;
            }
        }
        out.mean = out.square_sum / float(x.size());
        out.square_sum_f64_bits = std::bit_cast<uint64_t>(double(out.square_sum));
    }
    out.root = std::sqrt(out.mean + eps);
    out.scale = 1.0f / out.root;
    return out;
}
/** @brief 比较四阶段的原始位。 @param a 实际。 @param b 参考。 */
void exact_diagnostic(const gpu::MetalRmsDiagnostics& a, const gpu::MetalRmsDiagnostics& b) {
    exact(std::span(&a.square_sum, 1), std::span(&b.square_sum, 1), "square-sum");
    exact(std::span(&a.mean, 1), std::span(&b.mean, 1), "mean");
    exact(std::span(&a.root, 1), std::span(&b.root, 1), "sqrt");
    exact(std::span(&a.scale, 1), std::span(&b.scale, 1), "inverse");
    require(a.square_sum_f64_bits == b.square_sum_f64_bits, ErrorCode::numerical, "F64 square sum bits differ");
}
/** @brief 读取精确元素数。 @tparam T 类型。 @param file 文件。 @param n 数量。 @return 数组。 */
template <class T>
std::vector<T> read(std::ifstream& file, size_t n) {
    std::vector<T> out(n);
    file.read(reinterpret_cast<char*>(out.data()), std::streamsize(n * sizeof(T)));
    require(bool(file), ErrorCode::io, "RMS fixture truncated");
    return out;
}
/** @brief 保存完整二进制字节。 @param path 文件。 @param bytes 数据。 */
void save(const std::filesystem::path& path, std::span<const std::byte> bytes) {
    std::ofstream file(path, std::ios::binary);
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
    file.close();
}
/** @brief 上传参数并比较完整输出和诊断。 @param device GPU。 @param x 输入。 @param w 增益。
 * @param eps epsilon。 @param gain 增益策略。 @param mode 归约。
 * @param recorded 可选完整诊断输出。 @return GPU输出。 */
std::vector<float> compare(gpu::MetalMatvec& device, std::span<const float> x, std::span<const float> w, float eps,
                           cpu::Gain gain, cpu::RmsReduction mode, gpu::MetalRmsDiagnostics* recorded = nullptr) {
    auto input = take(device.upload_vector(x));
    gpu::MetalVector weight;
    if (gain != cpu::Gain::none) {
        weight = take(device.upload_vector(w));
    }
    gpu::MetalRmsDiagnostics observed;
    auto output = take(device.rms_norm(input,
                                       gain == cpu::Gain::none ? nullptr : &weight,
                                       {eps, gpu::detail::rms_math(mode), gpu::detail::rms_gain(gain)},
                                       &observed));
    auto expected = take(cpu::rms_norm(x, w, eps, gain, mode));
    auto actual = take(device.download(output));
    exact(actual, expected, "CPU RMS");
    exact_diagnostic(observed, diagnostic(x, eps, mode));
    if (recorded) {
        *recorded = observed;
    }
    return actual;
}
/** @brief 三种归约、全部增益、尾部/层级边界和非正规数。 @param device GPU。 */
void numerics(gpu::MetalMatvec& device) {
    uint32_t random = 912864;
    for (auto mode : {cpu::RmsReduction::f32, cpu::RmsReduction::arm_cascade_f32, cpu::RmsReduction::f64_sum}) {
        for (size_t n : {1, 3, 4, 15, 16, 17, 127, 128, 255, 256, 257, 1280, 2048, 4095, 4096, 65537}) {
            std::vector<float> input(n), weights(n);
            for (size_t i = 0; i < n; ++i) {
                random = random * 1664525u + 1013904223u;
                input[i] = float(int(random % 512) - 256) / 32;
                random = random * 1664525u + 1013904223u;
                weights[i] = float(int(random % 512) - 256) / 64;
            }
            for (auto gain : {cpu::Gain::none, cpu::Gain::ordinary, cpu::Gain::centered}) {
                compare(device,
                        input,
                        gain == cpu::Gain::none ? std::span<const float>{} : std::span<const float>(weights),
                        1e-6f,
                        gain,
                        mode);
            }
        }
    }
    const std::array edge{0.f,
                          -0.f,
                          std::numeric_limits<float>::denorm_min(),
                          -std::numeric_limits<float>::denorm_min(),
                          std::numeric_limits<float>::min(),
                          -std::numeric_limits<float>::min(),
                          1e-30f,
                          -1e-30f,
                          1e-20f,
                          -1e-20f,
                          1.f,
                          -1.f,
                          1e10f,
                          -1e10f};
    std::array<float, edge.size()> gain{};
    for (size_t i = 0; i < gain.size(); ++i) {
        gain[i] = i % 3 == 0 ? -1.f : i % 3 == 1 ? std::nextafter(-1.f, 0.f) : std::nextafter(-1.f, -INFINITY);
    }
    for (auto mode : {cpu::RmsReduction::f32, cpu::RmsReduction::arm_cascade_f32, cpu::RmsReduction::f64_sum}) {
        compare(device, edge, {}, 1e-6f, cpu::Gain::none, mode);
        compare(device, edge, gain, 1e-6f, cpu::Gain::ordinary, mode);
        compare(device, edge, gain, 1e-6f, cpu::Gain::centered, mode);
        const std::array tiny{1e-20f, -1e-20f, 1e-30f, -1e-30f};
        compare(device, tiny, {}, std::numeric_limits<float>::denorm_min(), cpu::Gain::none, mode);
    }
    require(device.resident_bytes() == 0, ErrorCode::numerical, "RMS numeric test leaked resident resources");
    compare(device, std::vector<float>(16, 1e19f), {}, 1e-6f, cpu::Gain::none, cpu::RmsReduction::f64_sum);
    std::println(
        "PASS RMS three reductions /three gains /tails and cascade boundaries /signed zero and subnormals exact");
}
/** @brief 核验跨指数F64逐项累加和除法舍入，并导出全部输入/输出/阶段位。
 * @param device GPU。 @param output 可选新目录。 */
void wide_f64(gpu::MetalMatvec& device, const std::filesystem::path& output) {
    uint32_t state = 874209;
    for (size_t n : {7, 17, 2047, 2048, 2049, 4095, 4096}) {
        std::vector<float> input(n);
        for (auto& value : input) {
            state = state * 1664525u + 1013904223u;
            const uint32_t exponent = 53u + ((state >> 16) % 137u);
            value = std::bit_cast<float>((state & 0x80000000u) | (exponent << 23) | (state & 0x7fffffu));
        }
        gpu::MetalRmsDiagnostics observed;
        auto actual = compare(device, input, {}, 1e-6f, cpu::Gain::none, cpu::RmsReduction::f64_sum, &observed);
        if (!output.empty()) {
            save(output / std::format("wide-f64-{}-input.f32", n), std::as_bytes(std::span(input)));
            save(output / std::format("wide-f64-{}-gpu.f32", n), std::as_bytes(std::span(actual)));
            save(output / std::format("wide-f64-{}-diagnostic.bin", n), std::as_bytes(std::span(&observed, 1)));
        }
    }
    std::println("PASS RMS F64 wide-exponent sums/divisions, F32 sum overflow with finite mean, all stage bits exact");
}
/** @brief 以零输入和独立epsilon直接核验平方根与倒数的F32位。 @param device GPU。 @param output 可选新目录。 */
void roots(gpu::MetalMatvec& device, const std::filesystem::path& output) {
    auto zero = take(device.upload_vector(std::array<float, 1>{0}));
    std::vector<float> epsilons;
    std::vector<gpu::MetalRmsDiagnostics> observed, expected;
    for (uint32_t exponent = 0; exponent < 255; ++exponent) {
        for (uint32_t fraction : {0u, 0x400000u, 0x7fffffu}) {
            uint32_t bits = (exponent << 23) | fraction;
            if (!bits) {
                bits = 1;
            }
            epsilons.push_back(std::bit_cast<float>(bits));
        }
    }
    uint32_t state = 745319;
    for (size_t i = 0; i < 1024; ++i) {
        state = state * 1664525u + 1013904223u;
        uint32_t bits = state & 0x7fffffffu;
        if (bits >= 0x7f800000u) {
            bits &= 0x7f7fffffu;
        }
        if (!bits) {
            bits = 1;
        }
        epsilons.push_back(std::bit_cast<float>(bits));
    }
    for (float epsilon : epsilons) {
        gpu::MetalRmsDiagnostics value;
        auto result = take(device.rms_norm(zero, nullptr, {epsilon, tensor::RmsMath::sequential_f32}, &value));
        auto reference = diagnostic(std::array<float, 1>{0}, epsilon, cpu::RmsReduction::f32);
        exact_diagnostic(value, reference);
        observed.push_back(value);
        expected.push_back(reference);
    }
    if (!output.empty()) {
        save(output / "epsilon.f32", std::as_bytes(std::span(epsilons)));
        save(output / "diagnostic-gpu.bin", std::as_bytes(std::span(observed)));
        save(output / "diagnostic-cpu.bin", std::as_bytes(std::span(expected)));
    }
    std::println("PASS RMS sqrt/inverse {} positive F32 epsilon patterns including all exponents exact",
                 epsilons.size());
}
/** @brief 参数/所有权/舍入/预算拒绝与提交后失败。 @param library 离线库。 */
void contracts(const std::filesystem::path& library) {
    auto device = take(gpu::MetalMatvec::create(library));
    auto input = take(device.upload_vector(std::array<float, 1>{1}));
    gpu::MetalRmsDiagnostics sentinel{1, 2, 3, 4};
    const auto original = sentinel;
    for (float epsilon : {0.f, -1.f, INFINITY, std::numeric_limits<float>::quiet_NaN()}) {
        require(!device.rms_norm(input, nullptr, {epsilon, tensor::RmsMath::sequential_f32}, &sentinel),
                ErrorCode::numerical,
                "invalid RMS epsilon accepted");
    }
    gpu::MetalVector empty_gain;
    require(!device.rms_norm(input, nullptr, {1e-6f, tensor::RmsMath::sequential_f32, tensor::RmsGain::centered}) &&
                !device.rms_norm(input, &empty_gain, {1e-6f, tensor::RmsMath::sequential_f32}) &&
                !device.rms_norm({}, nullptr, {1e-6f, tensor::RmsMath::sequential_f32}),
            ErrorCode::numerical,
            "RMS shape rejection missing");
    auto other = take(gpu::MetalMatvec::create(library));
    auto foreign = take(other.upload_vector(std::array<float, 1>{1}));
    require(!device.rms_norm(input, &foreign, {1e-6f, tensor::RmsMath::sequential_f32}),
            ErrorCode::numerical,
            "foreign RMS gain accepted");
    auto precise = take(device.rms_norm(input, nullptr, {1e-6f, tensor::RmsMath::f64_sum}));
    exact(take(device.download(precise)),
          take(cpu::rms_norm(std::array<float, 1>{1}, {}, 1e-6f, cpu::Gain::none, cpu::RmsReduction::f64_sum)),
          "F64 single row");
    precise = {};
    require(!device.rms_norm(input, nullptr, {1e-6f, tensor::RmsMath::sequential_f32, tensor::RmsGain(99)}) &&
                !device.rms_norm(input, nullptr, {1e-6f, tensor::RmsMath(99)}),
            ErrorCode::numerical,
            "unknown RMS policy accepted");
    require(std::fesetround(FE_DOWNWARD) == 0, ErrorCode::numerical, "set rounding");
    const auto rounding = device.rms_norm(input, nullptr, {1e-6f, tensor::RmsMath::sequential_f32});
    require(std::fesetround(FE_TONEAREST) == 0, ErrorCode::numerical, "restore rounding");
    require(!rounding && !device.failed() && std::memcmp(&sentinel, &original, sizeof(original)) == 0 &&
                device.resident_bytes() == 4,
            ErrorCode::numerical,
            "RMS rejection changed context/accounting/diagnostics");
    auto small = take(gpu::MetalMatvec::create(library, 35));
    auto one = take(small.upload_vector(std::array<float, 1>{1}));
    require(!small.rms_norm(one, nullptr, {1e-6f, tensor::RmsMath::sequential_f32}) && !small.failed() &&
                small.resident_bytes() == 4,
            ErrorCode::numerical,
            "RMS workspace rejection changed state");
    auto broken = take(gpu::MetalMatvec::create(library));
    auto maximum = take(broken.upload_vector(std::array<float, 1>{std::numeric_limits<float>::max()}));
    const auto bad = broken.rms_norm(maximum, nullptr, {1e-6f, tensor::RmsMath::arm_cascade_f32}, &sentinel);
    require(!bad && bad.error().code == ErrorCode::numerical && broken.failed() && broken.resident_bytes() == 4 &&
                !broken.download(maximum) && std::memcmp(&sentinel, &original, sizeof(original)) == 0,
            ErrorCode::numerical,
            "RMS submitted failure did not quarantine/refund/retain diagnostics");
    std::println("PASS RMS ownership/shape/policy/rounding/budget rejection and submitted-failure contracts");
}
/** @brief GPU归一化、投影、F64归一化串接，只有最终结果下载。 @param device GPU。 */
void chain(gpu::MetalMatvec& device) {
    {
        std::array<float, 32> x{}, w{};
        std::array<float, 96> matrix{};
        for (size_t i = 0; i < x.size(); ++i) {
            x[i] = float(int(i) - 15) / 8;
            w[i] = .5f + float(i % 5) / 8;
        }
        for (size_t i = 0; i < matrix.size(); ++i) {
            matrix[i] = float(int(i % 13) - 6) / 32;
        }
        auto input = take(device.upload_vector(x)), weight = take(device.upload_vector(w));
        auto a = take(device.upload(DType::f32, std::as_bytes(std::span(matrix)), 3, 32));
        auto normalized = take(device.rms_norm(input, &weight, {1e-6f, tensor::RmsMath::arm_cascade_f32}));
        auto projected = take(device.project(a, normalized));
        auto output = take(device.rms_norm(projected, nullptr, {1e-6f, tensor::RmsMath::f64_sum}));
        auto y = take(cpu::rms_norm(x, w, 1e-6f, cpu::Gain::ordinary, cpu::RmsReduction::arm_cascade_f32));
        auto z = take(
            cpu::matvec(DType::f32, std::as_bytes(std::span(matrix)), 3, 32, y, cpu::DotReduction::arm_matrix_fma64));
        exact(take(device.download(output)),
              take(cpu::rms_norm(z, {}, 1e-6f, cpu::Gain::none, cpu::RmsReduction::f64_sum)),
              "resident RMS chain");
        require(device.resident_bytes() == 792, ErrorCode::numerical, "RMS chain budget accounting differs");
        auto alias = take(device.rms_norm(input, &input, {1e-6f, tensor::RmsMath::sequential_f32}));
        exact(take(device.download(alias)),
              take(cpu::rms_norm(x, x, 1e-6f, cpu::Gain::ordinary, cpu::RmsReduction::f32)),
              "RMS aliased gain");
    }
    require(device.resident_bytes() == 0, ErrorCode::numerical, "RMS chain leaked buffers");
    std::println("PASS resident RMS->projection->F64 RMS chain; final-only F32 download; alias input/gain exact");
}
/** @brief 独立F64参考的90例270行RMS；同夹具的L2输出不属于本算子。
 * @param device GPU。 @param path 夹具。 @param output 可选新目录。 */
void reference_f64(gpu::MetalMatvec& device, const std::filesystem::path& path, const std::filesystem::path& output) {
    std::ifstream file(path, std::ios::binary);
    require(bool(file), ErrorCode::io, "F64 RMS reference missing");
    const std::vector<char> raw((std::istreambuf_iterator<char>(file)), {});
    std::array<unsigned char, CC_SHA256_DIGEST_LENGTH> digest{};
    require(raw.size() <= UINT32_MAX, ErrorCode::bounds, "F64 RMS fixture size");
    CC_SHA256(raw.data(), CC_LONG(raw.size()), digest.data());
    std::string hash;
    for (auto byte : digest) {
        hash += std::format("{:02x}", byte);
    }
    require(hash == "ade4179874d3fd82e128d9f2d137ce7e76f3f8b1e0a71ec8252bd875d52fddfe",
            ErrorCode::invalid_format,
            "F64 RMS fixture identity");
    file.clear();
    file.seekg(0);
    const auto magic = read<char>(file, 8);
    require(std::string(magic.begin(), magic.end()) == "RMSREF01" && read<uint32_t>(file, 1)[0] == 90,
            ErrorCode::invalid_format,
            "F64 RMS header");
    std::vector<float> all;
    for (size_t c = 0; c < 90; ++c) {
        const auto h = read<uint32_t>(file, 3);
        require(h[0] > 0 && h[0] <= 2048 && h[1] == 3 && h[2] < 3, ErrorCode::invalid_format, "F64 RMS shape");
        const auto epsilon = read<float>(file, 1)[0];
        const auto x = read<float>(file, h[0] * 3), w = read<float>(file, h[0]), expected = read<float>(file, h[0] * 3);
        read<float>(file, h[0] * 3);
        for (size_t row = 0; row < 3; ++row) {
            auto actual = compare(device,
                                  std::span(x).subspan(row * h[0], h[0]),
                                  h[2] ? std::span(w) : std::span<const float>{},
                                  epsilon,
                                  static_cast<cpu::Gain>(h[2]),
                                  cpu::RmsReduction::f64_sum);
            exact(actual,
                  std::span(expected).subspan(row * h[0], h[0]),
                  std::format("external F64 RMS case{} row{}", c, row));
            all.insert(all.end(), actual.begin(), actual.end());
        }
    }
    require(file.peek() == std::char_traits<char>::eof() && all.size() == 131544,
            ErrorCode::invalid_format,
            "F64 RMS coverage");
    if (!output.empty()) {
        save(output / "reference-f64-gpu.f32", std::as_bytes(std::span(all)));
    }
    std::println("PASS resident F64 RMS90 external cases /270 rows /131544 values byte exact; L2 excluded");
}
/** @brief 固定独立Torch参考的完整460例。 @param device GPU。 @param path 夹具。 @param output 可选新目录。 */
void reference(gpu::MetalMatvec& device, const std::filesystem::path& path, const std::filesystem::path& output) {
    std::ifstream file(path, std::ios::binary);
    require(bool(file), ErrorCode::io, "RMS fixture missing");
    const std::vector<char> raw((std::istreambuf_iterator<char>(file)), {});
    std::array<unsigned char, CC_SHA256_DIGEST_LENGTH> digest{};
    require(raw.size() <= UINT32_MAX, ErrorCode::bounds, "RMS fixture size");
    CC_SHA256(raw.data(), CC_LONG(raw.size()), digest.data());
    std::string hash;
    for (auto byte : digest) {
        hash += std::format("{:02x}", byte);
    }
    require(hash == "8f79397a2d3af879fcf12c6fc6d635b8aaabf66c964c4e86b00517bb67a51856",
            ErrorCode::invalid_format,
            "RMS fixture identity");
    file.clear();
    file.seekg(0);
    const auto magic = read<char>(file, 8);
    require(std::string(magic.begin(), magic.end()) == "RMSCASC1" && read<uint32_t>(file, 1)[0] == 460,
            ErrorCode::invalid_format,
            "RMS header");
    std::vector<float> all;
    for (size_t c = 0; c < 460; ++c) {
        const auto h = read<uint32_t>(file, 2);
        require(h[0] > 0 && h[0] <= 65537 && h[1] <= 2, ErrorCode::invalid_format, "RMS shape");
        const auto epsilon = read<float>(file, 1)[0];
        const auto x = read<float>(file, h[0]), w = read<float>(file, h[1] ? h[0] : 0),
                   expected = read<float>(file, h[0]);
        auto actual = compare(device, x, w, epsilon, static_cast<cpu::Gain>(h[1]), cpu::RmsReduction::arm_cascade_f32);
        exact(actual, expected, std::format("external RMS case{}", c));
        all.insert(all.end(), actual.begin(), actual.end());
    }
    require(file.peek() == std::char_traits<char>::eof() && all.size() == 2153054,
            ErrorCode::invalid_format,
            "RMS complete fixture coverage");
    if (!output.empty()) {
        save(output / "reference-gpu.f32", std::as_bytes(std::span(all)));
    }
    std::println("PASS resident RMS460 external cases /2153054 values byte exact");
}
} // namespace
/** @brief 实际GPU RMS与可选完整导出。 @param argc 数量。 @param argv LIBRARY [FIXTURE NEW_OUTPUT [F64_FIXTURE]]。
 * @return 成功零。 */
int main(int argc, char** argv) {
    try {
        require(argc == 2 || argc == 4 || argc == 5,
                ErrorCode::invalid_argument,
                "Expected LIBRARY [FIXTURE NEW_OUTPUT [F64_FIXTURE]]");
        const std::filesystem::path output = argc >= 4 ? argv[3] : "";
        if (!output.empty()) {
            require(!std::filesystem::exists(output) && std::filesystem::create_directory(output),
                    ErrorCode::io,
                    "RMS output must be new");
        }
        contracts(argv[1]);
        auto device = take(gpu::MetalMatvec::create(argv[1]));
        require(device.has_rms_kernel(), ErrorCode::unsupported, "RMS ABI missing");
        numerics(device);
        chain(device);
        roots(device, output);
        wide_f64(device, output);
        if (argc >= 4) {
            reference(device, argv[2], output);
        }
        if (argc == 5) {
            reference_f64(device, argv[4], output);
        }
        test::gpu_runtime_identity(KS_EXPECTED_LLVM_ROOT);
        return 0;
    }
    catch (const std::exception& error) {
        std::println(stderr, "{}", error.what());
        return 1;
    }
}
#pragma clang diagnostic pop
