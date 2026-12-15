/** @file
 * @brief 常驻半区RoPE的完整位比较、相位表索引、资源拒绝和提交后隔离。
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
#include "../../src/cpu/rope_independent_internal.hpp"
#include "../../src/metal/library_identity_internal.hpp"
#include "kernstride/metal_matvec.hpp"
#include "runtime.hpp"

namespace {
using namespace engine;
/** @brief 提取成功值。 @tparam T 值类型。 @param value 结果。 @return 成功值。 */
template <class T>
T take(Result<T> value) {
    if (!value) {
        fail(value.error().code, value.error().message);
    }
    return std::move(*value);
}
/** @brief 包括有符号零的完整原始位比较。 @param own GPU值。 @param expected 独立结果。 */
void exact(std::span<const float> own, std::span<const float> expected) {
    require(own.size() == expected.size(), ErrorCode::numerical, "RoPE complete size differs");
    for (size_t i = 0; i < own.size(); ++i) {
        require(std::bit_cast<uint32_t>(own[i]) == std::bit_cast<uint32_t>(expected[i]),
                ErrorCode::numerical,
                std::format("RoPE bit mismatch at{} actual{:08x} expected{:08x}",
                            i,
                            std::bit_cast<uint32_t>(own[i]),
                            std::bit_cast<uint32_t>(expected[i])));
    }
}
/** @brief 独立ARM指令参考；每次乘法和加法显式舍入为F32，不使用MSL算法。
 * @param input 输入。 @param phases 全相位表。 @param dim 头宽。 @param rotary 旋转宽。
 * @param position 表位置。 @return 完整输出。
 */
std::vector<float>
reference(std::span<const float> input, std::span<const float> phases, size_t dim, size_t rotary, size_t position) {
    std::vector<float> out(input.begin(), input.end());
    for (size_t h = 0; h < input.size() / dim; ++h) {
        for (size_t j = 0; j < rotary / 2; ++j) {
            const size_t a = h * dim + j, b = a + rotary / 2, offset = position * rotary;
            volatile float first = input[a] * phases[offset + j];
            volatile float second = (-input[b]) * phases[offset + rotary / 2 + j];
            out[a] = first + second;
            volatile float third = input[b] * phases[offset + j];
            volatile float fourth = input[a] * phases[offset + rotary / 2 + j];
            out[b] = third + fourth;
        }
    }
    return out;
}
/** @brief 通过已验证CPU相位生成表；该准备过程不声称由GPU执行。
 * @param rotary 偶数旋转宽。 @param positions 容量。 @return 按位置的cos/sin半区。
 */
std::vector<float> phases(size_t rotary, size_t positions) {
    std::vector<float> table(rotary * positions);
    for (size_t p = 0; p < positions; ++p) {
        for (size_t j = 0; j < rotary / 2; ++j) {
            const auto phase = cpu::detail::independent_rope_phase(j, rotary, p, 10000);
            table[p * rotary + j] = phase.cosine;
            table[p * rotary + rotary / 2 + j] = phase.sine;
        }
    }
    return table;
}
/** @brief 检查多头、非64倍数尾部、部分旋转和全部位模式。 @param library 离线库。 */
void arithmetic(const std::filesystem::path& library) {
    auto device = take(gpu::MetalMatvec::create(library));
    require(device.has_rope_kernel(), ErrorCode::unsupported, "new RoPE library required");
    const std::array<uint32_t, 18> bits{0,
                                        0x80000000,
                                        1,
                                        0x80000001,
                                        0x007fffff,
                                        0x807fffff,
                                        0x00800000,
                                        0x80800000,
                                        0x00800001,
                                        0x80800001,
                                        0x3f800000,
                                        0xbf800000,
                                        0x3f7fffff,
                                        0xbf7fffff,
                                        0x3f800001,
                                        0xbf800001,
                                        0x33800000,
                                        0xb3800000};
    size_t cases = 0, values = 0;
    for (size_t dim : {2, 3, 4, 31, 32, 33, 63, 64, 65, 128, 144, 256}) {
        const size_t rotary = (dim > 128 ? 128 : dim) & ~size_t{1};
        const auto table = phases(rotary, 4096);
        auto phase_table = take(device.upload_vector(table));
        for (size_t heads : {1, 3, 10}) {
            std::vector<float> input(heads * dim);
            for (size_t i = 0; i < input.size(); ++i) {
                input[i] = std::bit_cast<float>(bits[i % bits.size()]);
            }
            auto x = take(device.upload_vector(input));
            for (size_t position : {0, 1, 7, 255, 256, 257, 1023, 1024, 1025, 2047, 2048, 2049, 4095}) {
                auto output =
                    take(device.rope_table(x, phase_table, dim, rotary, position, tensor::RotaryProducts::separate));
                exact(take(device.download(output)), reference(input, table, dim, rotary, position));
                ++cases;
                values += input.size();
            }
            exact(take(device.download(x)), input);
        }
        exact(take(device.download(phase_table)), table);
    }
    require(device.resident_bytes() == 0 && !device.failed(), ErrorCode::numerical, "RoPE arithmetic charge leak");
    std::println(
        "PASS RoPE native ARM complete bits cases={} values={} /subnormals/signed zero/partial tails/inputs unchanged",
        cases,
        values);
}
/** @brief RMS、RoPE、投影和残差直接串接，仅下载最终F32。 @param library 离线库。 */
void chain(const std::filesystem::path& library) {
    auto device = take(gpu::MetalMatvec::create(library));
    {
        std::array<float, 64> input{};
        std::array<float, 64 * 64> weights{};
        for (size_t i = 0; i < input.size(); ++i) {
            input[i] = float(int(i % 17) - 8) / 8;
            weights[i * 64 + i] = 1;
        }
        const auto coefficients = phases(64, 8);
        auto matrix = take(device.upload(DType::f32, std::as_bytes(std::span(weights)), 64, 64));
        auto x = take(device.upload_vector(input)), table = take(device.upload_vector(coefficients));
        auto norm = take(device.rms_norm(x, nullptr, {1e-6f, tensor::RmsMath::sequential_f32}));
        auto rotated = take(device.rope_table(norm, table, 64, 64, 3, tensor::RotaryProducts::separate));
        auto projected = take(device.project(matrix, rotated));
        auto residual = take(device.binary(x, projected, tensor::BinaryOp::add));
        auto output = take(device.rms_norm(residual, nullptr, {1e-6f, tensor::RmsMath::sequential_f32}));
        auto expected = take(cpu::rms_norm(input, {}, 1e-6f, cpu::Gain::none, cpu::RmsReduction::f32));
        expected = reference(expected, coefficients, 64, 64, 3);
        expected = take(cpu::matvec(
            DType::f32, std::as_bytes(std::span(weights)), 64, 64, expected, cpu::DotReduction::arm_matrix_fma64));
        for (size_t i = 0; i < input.size(); ++i) {
            expected[i] += input[i];
        }
        expected = take(cpu::rms_norm(expected, {}, 1e-6f, cpu::Gain::none, cpu::RmsReduction::f32));
        exact(take(device.download(output)), expected);
    }
    require(device.resident_bytes() == 0, ErrorCode::numerical, "RoPE resident chain charge leak");
    std::println("PASS resident RMS->RoPE->projection->residual->RMS /only final F32 download/all charges returned");
}
/** @brief 校验所有权、移动、舍入、预算、实际溢出和旧库拒绝。 @param library 新库。 @param old 可选旧库。 */
void contracts(const std::filesystem::path& library, const std::filesystem::path& old) {
    auto device = take(gpu::MetalMatvec::create(library));
    const std::array input{1.f, 2.f, 3.f, 4.f}, coefficients{1.f, 1.f, 0.f, -0.f};
    auto x = take(device.upload_vector(input)), table = take(device.upload_vector(coefficients));
    auto other = take(gpu::MetalMatvec::create(library));
    auto foreign = take(other.upload_vector(coefficients));
    const auto charge = device.resident_bytes();
    require(!device.rope_table(x, table, 0, 4, 0, tensor::RotaryProducts::separate) &&
                !device.rope_table(x, table, 3, 2, 0, tensor::RotaryProducts::separate) &&
                !device.rope_table(x, table, 4, 3, 0, tensor::RotaryProducts::separate) &&
                !device.rope_table(x, table, 4, 6, 0, tensor::RotaryProducts::separate) &&
                !device.rope_table(x, table, 4, 0, 0, tensor::RotaryProducts::separate) &&
                !device.rope_table(x, table, 4, 4, 1, tensor::RotaryProducts::separate) &&
                !device.rope_table(x, table, 4, 4, UINT64_MAX, tensor::RotaryProducts::separate) &&
                !device.rope_table({}, table, 4, 4, 0, tensor::RotaryProducts::separate) &&
                !device.rope_table(x, foreign, 4, 4, 0, tensor::RotaryProducts::separate) &&
                !device.rope_table(foreign, table, 4, 4, 0, tensor::RotaryProducts::separate) && !device.failed() &&
                device.resident_bytes() == charge,
            ErrorCode::numerical,
            "RoPE preflight corrupted state/accounting");
    const int rounding = std::fegetround();
    require(std::fesetround(FE_UPWARD) == 0, ErrorCode::unsupported, "RoPE set rounding");
    const auto rejected = device.rope_table(x, table, 4, 4, 0, tensor::RotaryProducts::separate);
    require(std::fesetround(rounding) == 0, ErrorCode::unsupported, "RoPE restore rounding");
    require(!rejected && rejected.error().code == ErrorCode::unsupported && !device.failed(),
            ErrorCode::numerical,
            "RoPE rounding refusal");
    auto moved = std::move(device);
    require(!device.rope_table(x, table, 4, 4, 0, tensor::RotaryProducts::separate) && !device.has_rope_kernel(),
            ErrorCode::numerical,
            "RoPE moved executor");
    exact(take(moved.download(take(moved.rope_table(x, table, 4, 4, 0, tensor::RotaryProducts::separate)))),
          reference(input, coefficients, 4, 4, 0));
    auto limited = take(gpu::MetalMatvec::create(library, 51));
    auto small_x = take(limited.upload_vector(input)), small_table = take(limited.upload_vector(coefficients));
    const auto denied = limited.rope_table(small_x, small_table, 4, 4, 0, tensor::RotaryProducts::separate);
    require(!denied && denied.error().code == ErrorCode::resource_limit && !limited.failed() &&
                limited.resident_bytes() == 32,
            ErrorCode::numerical,
            "RoPE budget refusal");
    auto failed = take(gpu::MetalMatvec::create(library));
    auto large =
        take(failed.upload_vector(std::array{std::numeric_limits<float>::max(), std::numeric_limits<float>::max()}));
    auto ones = take(failed.upload_vector(std::array{1.f, 1.f}));
    const auto overflow = failed.rope_table(large, ones, 2, 2, 0, tensor::RotaryProducts::separate);
    require(!overflow && overflow.error().code == ErrorCode::numerical && failed.failed() &&
                failed.resident_bytes() == 16 && !failed.download(large),
            ErrorCode::numerical,
            "RoPE submitted overflow isolation/charge");
    if (!old.empty()) {
        auto legacy = take(gpu::MetalMatvec::create(old));
        auto a = take(legacy.upload_vector(input)), b = take(legacy.upload_vector(coefficients));
        const auto missing = legacy.rope_table(a, b, 4, 4, 0, tensor::RotaryProducts::separate);
        require(!legacy.has_rope_kernel() && !missing && missing.error().code == ErrorCode::unsupported &&
                    !legacy.failed() && legacy.resident_bytes() == 32,
                ErrorCode::numerical,
                "RoPE legacy capability refusal");
        exact(take(legacy.download(a)), input);
    }
    std::println("PASS RoPE ownership/move/shape/position/rounding/budget/actual overflow isolation/legacy capability");
}
/** @brief 精确读取完整二进制数组。 @tparam T 元素类型。 @param file 输入流。 @param count 长度。 @return 值。 */
template <class T>
std::vector<T> read(std::ifstream& file, size_t count) {
    std::vector<T> data(count);
    file.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(count * sizeof(T)));
    require(bool(file), ErrorCode::io, "truncated independent RoPE reference");
    return data;
}
/** @brief 使用固定外部相位表比较全部4272个真实/边界旋转案例；完整导出GPU原始输出。
 * @param library 离线库。 @param fixture 固定Transformers/PyTorch参考。 @param output 新输出文件。
 */
void external(const std::filesystem::path& library, const std::filesystem::path& fixture,
              const std::filesystem::path& output) {
    std::string hash;
    for (auto byte : gpu::detail::metal_library_identity(fixture)) {
        hash += std::format("{:02x}", byte);
    }
    require(hash == "043cc953c80394dfe7542f463507b26e2f03d299eac81ab57629388898fc0ac3",
            ErrorCode::invalid_argument,
            "RoPE reference complete identity");
    require(!std::filesystem::exists(output), ErrorCode::invalid_argument, "Expected new RoPE GPU output");
    std::ifstream file(fixture, std::ios::binary);
    const auto magic = read<char>(file, 8);
    require(std::string(magic.begin(), magic.end()) == "RPF32V01" &&
                read<uint32_t>(file, 3) == std::vector<uint32_t>{64, 4096, 4272},
            ErrorCode::invalid_argument,
            "RoPE reference header");
    (void)read<float>(file, 64);
    std::vector<float> table;
    table.reserve(4096 * 128);
    for (size_t pos = 0; pos < 4096; ++pos) {
        (void)read<float>(file, 64);
        auto c = read<float>(file, 64), s = read<float>(file, 64);
        table.insert(table.end(), c.begin(), c.end());
        table.insert(table.end(), s.begin(), s.end());
    }
    auto device = take(gpu::MetalMatvec::create(library));
    auto phase_table = take(device.upload_vector(table));
    std::ofstream out(output, std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.write("RPROUT01", 8);
    const uint32_t cases = 4272;
    out.write(reinterpret_cast<const char*>(&cases), 4);
    size_t values = 0;
    for (size_t index = 0; index < cases; ++index) {
        const auto h = read<uint32_t>(file, 4);
        const auto theta = read<float>(file, 1)[0];
        require((h[0] == 1 || h[0] == 10) && (h[1] == 128 || h[1] == 144) && h[2] == 128 && h[3] < 4096 &&
                    theta == 10000,
                ErrorCode::invalid_argument,
                "RoPE external reference shape");
        auto input = read<float>(file, h[0] * h[1]), expected = read<float>(file, h[0] * h[1]);
        auto x = take(device.upload_vector(input));
        auto y = take(device.rope_table(x, phase_table, h[1], h[2], h[3], tensor::RotaryProducts::separate));
        const auto actual = take(device.download(y));
        exact(actual, expected);
        exact(actual, reference(input, table, h[1], h[2], h[3]));
        const uint32_t count = static_cast<uint32_t>(actual.size());
        out.write(reinterpret_cast<const char*>(&count), 4);
        out.write(reinterpret_cast<const char*>(actual.data()), static_cast<std::streamsize>(actual.size() * 4));
        values += actual.size();
    }
    require(file.peek() == std::char_traits<char>::eof() && values == 668704,
            ErrorCode::invalid_argument,
            "RoPE external complete inventory");
    out.close();
    exact(take(device.download(phase_table)), table);
    std::println("PASS RoPE external4272 /668704 complete outputs /all4096 phase positions /full PyTorch bits");
}
} // namespace
/** @brief 执行单位/旧库契约或全部外部参考。 @param argc 数量。
 * @param argv LIBRARY [LEGACY_LIBRARY]或LIBRARY --reference FIXTURE NEW_OUTPUT。 @return 成功零。
 */
int main(int argc, char** argv) {
    try {
        require(argc == 2 || argc == 3 || argc == 5,
                ErrorCode::invalid_argument,
                "LIBRARY [LEGACY_LIBRARY] or --reference FIXTURE NEW_OUTPUT");
        require(std::fegetround() == FE_TONEAREST, ErrorCode::unsupported, "RoPE nearest-even profile required");
        if (argc == 5) {
            require(
                std::string_view(argv[2]) == "--reference", ErrorCode::invalid_argument, "Unknown RoPE fixture mode");
            external(argv[1], argv[3], argv[4]);
        } else {
            arithmetic(argv[1]);
            chain(argv[1]);
            contracts(argv[1], argc == 3 ? std::filesystem::path(argv[2]) : std::filesystem::path{});
        }
        test::gpu_runtime_identity(KS_EXPECTED_LLVM_ROOT);
        return 0;
    }
    catch (const std::exception& error) {
        std::println(stderr, "{}", error.what());
        return 1;
    }
}
