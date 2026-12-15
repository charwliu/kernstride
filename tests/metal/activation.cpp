/** @file
 * @brief GPU Q8激活量化的完整布局、外部参考、广域位模式及舍入边界测试。
 */
#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstring>
#include <format>
#include <fstream>
#include <limits>
#include <print>
#include "kernstride/activation_quant.hpp"
#include "kernstride/metal_matvec.hpp"
#include "runtime.hpp"
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#include <CommonCrypto/CommonDigest.h>

namespace {
using namespace engine;
/** @brief 写入完整字节。 @param path 新输出文件。 @param bytes 数据。 */
void save_bytes(const std::filesystem::path& path, std::span<const std::byte> bytes) {
    std::ofstream file(path, std::ios::binary);
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    file.close();
}
/** @brief 提取成功值。 @tparam T 类型。 @param value 结果。 @return 值。 */
template <class T>
T take(Result<T> value) {
    if (!value) {
        fail(value.error().code, value.error().message);
    }
    return std::move(*value);
}
/** @brief 核对完整量化字节。 @param a 实际。 @param b 参考。 @param label 场景。 */
void exact(std::span<const std::byte> a, std::span<const std::byte> b, std::string_view label) {
    require(a.size() == b.size(), ErrorCode::numerical, "GPU activation byte count differs");
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) {
            fail(ErrorCode::numerical,
                 std::format("{} byte{} GPU={:02x} CPU={:02x}",
                             label,
                             i,
                             std::to_integer<unsigned>(a[i]),
                             std::to_integer<unsigned>(b[i])));
        }
    }
}
/** @brief CPU参考字节；仅测试使用。 @param x 输入。 @param kind 格式。 @return 字节。 */
Result<std::vector<std::byte>> cpu_bytes(std::span<const float> x, DType kind) {
    if (kind == DType::q8_0) {
        auto value = cpu::quantize_activation_q8_0(x);
        if (!value) {
            return std::unexpected(value.error());
        }
        auto raw = std::as_bytes(std::span(*value));
        return std::vector<std::byte>(raw.begin(), raw.end());
    }
    auto value = cpu::quantize_activation_q8_k(x);
    if (!value) {
        return std::unexpected(value.error());
    }
    auto raw = std::as_bytes(std::span(*value));
    return std::vector<std::byte>(raw.begin(), raw.end());
}
/** @brief 比较成功/拒绝及全部字节，并可保存实际输入输出。 @param device GPU。 @param input 输入。
 * @param kind 格式。 @param label 场景。 @param output 可选新目录。 */
void compare(gpu::MetalMatvec& device, std::span<const float> input, DType kind, std::string_view label,
             const std::filesystem::path& output = {}) {
    const auto expected = cpu_bytes(input, kind), actual = device.quantize_activation_gpu(input, kind);
    require(bool(expected) == bool(actual) && !device.failed(),
            ErrorCode::numerical,
            "GPU/CPU activation rejection or health differs");
    if (!expected) {
        require(expected.error().code == actual.error().code,
                ErrorCode::numerical,
                "activation rejection category differs");
        return;
    }
    exact(*actual, *expected, label);
    if (!output.empty()) {
        save_bytes(output / std::format("{}-input.f32", label), std::as_bytes(input));
        save_bytes(output / std::format("{}-gpu.bin", label), *actual);
        save_bytes(output / std::format("{}-cpu.bin", label), *expected);
    }
    std::println("PASS GPU activation {} input_values={} bytes={}", label, input.size(), actual->size());
}
/** @brief 广域有限位模式及正负精确极值平局。 @param device GPU。 @param kind 格式。 @param output 可选输出。 */
void stress(gpu::MetalMatvec& device, DType kind, const std::filesystem::path& output) {
    const bool q8 = kind == DType::q8_0;
    const size_t width = q8 ? 32 : 256, blocks = 8192;
    std::vector<float> input(width * blocks);
    uint32_t state = 420716;
    const auto next = [&] {
        state = state * 1664525u + 1013904223u;
        return state;
    };
    for (size_t b = 0; b < blocks; ++b) {
        const uint32_t exponent = 6 + uint32_t(b % (q8 ? 144 : 249));
        const uint32_t maxbits = (exponent << 23) | (next() & 0x7fffff);
        for (size_t j = 0; j < width; ++j) {
            input[b * width + j] = std::bit_cast<float>((next() % (maxbits + 1)) | (next() & 0x80000000u));
        }
        const auto first = b % width, second = (first + 1) % width;
        input[b * width + first] = std::bit_cast<float>(maxbits | (b % 2 ? 0x80000000u : 0));
        input[b * width + second] = std::bit_cast<float>(maxbits | (b % 2 ? 0 : 0x80000000u));
    }
    compare(device, input, kind, q8 ? "q80-wide" : "q8k-wide", output);
}
/** @brief 覆盖全部正有限F16相邻尺度中点及两侧F32。 @param device GPU。 @param output 输出。 */
void half_boundaries(gpu::MetalMatvec& device, const std::filesystem::path& output) {
    std::vector<float> input;
    input.reserve(31743 * 3 * 32);
    for (uint32_t bits = 0; bits < 0x7bff; ++bits) {
        const double midpoint = (double(cpu::f16_to_f32(uint16_t(bits))) + cpu::f16_to_f32(uint16_t(bits + 1))) * .5;
        const float maximum = float(midpoint * 127.0);
        for (float x : {std::nextafter(maximum, 0.f), maximum, std::nextafter(maximum, INFINITY)}) {
            const auto old = input.size();
            input.resize(old + 32);
            input[old] = x;
        }
    }
    compare(device, input, DType::q8_0, "q80-half-boundaries", output);
}
/** @brief 小向量零、极值、非正规、最近偶数及输入错误。 @param device GPU。 */
void edges(gpu::MetalMatvec& device) {
    for (auto kind : {DType::q8_0, DType::q8_k}) {
        const size_t width = kind == DType::q8_0 ? 32 : 256;
        for (float value : {0.f,
                            -0.f,
                            std::numeric_limits<float>::denorm_min(),
                            std::numeric_limits<float>::min(),
                            1e-37f,
                            1e-36f,
                            std::numeric_limits<float>::max(),
                            -std::numeric_limits<float>::max()}) {
            compare(device, std::vector<float>(width, value), kind, "edge");
        }
        std::vector<float> ties(width);
        for (size_t j = 0; j < width; ++j) {
            ties[j] = float(int(j % 127) - 63) + .5f;
        }
        ties[0] = 127;
        compare(device, ties, kind, "ties-even");
        ties[0] = -127;
        compare(device, ties, kind, "opposite-maximum");
        ties[1] = INFINITY;
        compare(device, ties, kind, "infinite");
        ties[1] = std::numeric_limits<float>::quiet_NaN();
        compare(device, ties, kind, "nan");
        require(!device.quantize_activation_gpu({}, kind) && !device.failed(),
                ErrorCode::numerical,
                "empty activation accepted or poisoned");
    }
    require(!device.quantize_activation_gpu(std::array<float, 32>{}, static_cast<DType>(99)) && !device.failed(),
            ErrorCode::numerical,
            "invalid kind accepted");
    require(std::fesetround(FE_DOWNWARD) == 0, ErrorCode::numerical, "set rounding");
    const auto wrong = device.quantize_activation_gpu(std::array<float, 32>{}, DType::q8_0);
    require(std::fesetround(FE_TONEAREST) == 0, ErrorCode::numerical, "restore rounding");
    require(!wrong && !device.failed(), ErrorCode::numerical, "rounding rejection damaged GPU");
}
/** @brief 读取精确数量的夹具元素。 @tparam T 类型。 @param file 输入。 @param n 数量。 @return 数组。 */
template <class T>
std::vector<T> read(std::ifstream& file, size_t n) {
    std::vector<T> value(n);
    file.read(reinterpret_cast<char*>(value.data()), static_cast<std::streamsize>(value.size() * sizeof(T)));
    require(bool(file), ErrorCode::io, "truncated activation reference");
    return value;
}
/** @brief 核对固定外部参考的完整尺度/码/分组和。 @param device GPU。 @param path 夹具。 @param output 输出目录。 */
void reference(gpu::MetalMatvec& device, const std::filesystem::path& path, const std::filesystem::path& output) {
    std::ifstream file(path, std::ios::binary);
    require(bool(file), ErrorCode::io, "activation reference missing");
    const std::vector<char> raw((std::istreambuf_iterator<char>(file)), {});
    std::array<unsigned char, CC_SHA256_DIGEST_LENGTH> hash{};
    require(raw.size() <= UINT32_MAX && CC_SHA256(raw.data(), static_cast<CC_LONG>(raw.size()), hash.data()),
            ErrorCode::io,
            "activation reference hash");
    std::string sha;
    for (auto byte : hash) {
        sha += std::format("{:02x}", byte);
    }
    require(sha == "c6fe9d800d17676e6ea75c24435b22b20f099b57b01016bdc6c905e37ac89f71",
            ErrorCode::invalid_format,
            "activation reference identity");
    file.clear();
    file.seekg(0);
    const auto magic = read<char>(file, 8);
    require(std::string(magic.begin(), magic.end()) == "Q8ACT001" && read<uint32_t>(file, 1)[0] == 120,
            ErrorCode::invalid_format,
            "activation reference header");
    size_t bytes = 0;
    std::vector<std::byte> all;
    for (size_t i = 0; i < 120; ++i) {
        const auto h = read<uint32_t>(file, 3);
        require(
            h[0] < 4 && h[1] > 0 && h[1] <= 2048 && h[2] == 9, ErrorCode::invalid_format, "activation reference shape");
        const auto type = std::array{DType::q8_0, DType::q4_k, DType::q5_k, DType::q6_k}[h[0]];
        const auto info = type_info(type);
        require(h[1] % info.block_elements == 0, ErrorCode::invalid_format, "activation reference block shape");
        const auto input = read<float>(file, h[1]);
        const bool q8 = type == DType::q8_0;
        const auto expected = read<std::byte>(file, q8 ? h[1] / 32 * 34 : h[1] / 256 * 292);
        const auto actual = take(device.quantize_activation_gpu(input, q8 ? DType::q8_0 : DType::q8_k));
        exact(actual, expected, std::format("external{}", i));
        all.insert(all.end(), actual.begin(), actual.end());
        bytes += actual.size();
        read<std::byte>(file, h[2] * (h[1] / info.block_elements) * info.block_bytes);
        read<float>(file, h[2]);
    }
    require(
        file.peek() == std::char_traits<char>::eof(), ErrorCode::invalid_format, "activation reference trailing data");
    save_bytes(output / "external-gpu.bin", all);
    std::println("PASS GPU activation external cases=120 bytes={}", bytes);
}
} // namespace
/** @brief 执行实际GPU量化；可保存完整合成输入及输出。 @param argc 数量。 @param argv LIBRARY [NEW_OUTPUT [FIXTURE]]。
 * @return 成功零。 */
int main(int argc, char** argv) {
    try {
        require(argc >= 2 && argc <= 4, ErrorCode::invalid_argument, "Expected LIBRARY [NEW_OUTPUT [FIXTURE]]");
        const std::filesystem::path output = argc >= 3 ? argv[2] : "";
        if (!output.empty()) {
            require(!std::filesystem::exists(output) && std::filesystem::create_directory(output),
                    ErrorCode::io,
                    "activation output must be new");
        }
        auto device = take(gpu::MetalMatvec::create(argv[1]));
        require(device.has_gpu_activation_kernel(), ErrorCode::unsupported, "GPU activation entry missing");
        edges(device);
        stress(device, DType::q8_0, output);
        stress(device, DType::q8_k, output);
        half_boundaries(device, output);
        if (argc == 4) {
            reference(device, argv[3], output);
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
