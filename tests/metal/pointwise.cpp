/** @file
 * @brief 常驻逐项运算的完整位比较、残差链、所有权预算及提交后隔离。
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
#include "kernstride/metal_matvec.hpp"
#include "runtime.hpp"

namespace {
using namespace engine;
using tensor::BinaryOp;
/** @brief 提取成功值。 @tparam T 类型。 @param value 算子结果。 @return 成功值。 */
template <class T>
T take(Result<T> value) {
    if (!value) {
        fail(value.error().code, value.error().message);
    }
    return std::move(*value);
}
/** @brief 对全部F32原始位做比较，包括有符号零。 @param a 实际。 @param b 独立CPU结果。 */
void exact(std::span<const float> a, std::span<const float> b) {
    require(a.size() == b.size(), ErrorCode::numerical, "Metal pointwise output count");
    for (size_t i = 0; i < a.size(); ++i) {
        require(std::bit_cast<uint32_t>(a[i]) == std::bit_cast<uint32_t>(b[i]),
                ErrorCode::numerical,
                std::format("Metal pointwise differs at{} actual{:08x} expected{:08x}",
                            i,
                            std::bit_cast<uint32_t>(a[i]),
                            std::bit_cast<uint32_t>(b[i])));
    }
}
/** @brief 独立ARM浮点指令参考，不调用MSL整数算法。 @param a 左值。 @param b 右值。
 * @param operation 运算。 @return 严格单次F32结果。 */
float reference(float a, float b, BinaryOp operation) {
    volatile float left = a, right = b;
    return operation == BinaryOp::add ? left + right : left * right;
}
/** @brief 确定性原始位随机数。 @param state 状态。 @return 32位。 */
uint32_t random_bits(uint64_t& state) {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return static_cast<uint32_t>(state);
}
/** @brief 真实CPU指令与GPU完整位比较，覆盖全指数、取消、非正规数、零及分派尾部。
 * @param library 离线库。 */
void arithmetic(const std::filesystem::path& library) {
    auto device = take(gpu::MetalMatvec::create(library));
    require(device.has_pointwise_kernel(), ErrorCode::unsupported, "new pointwise library expected");
    const std::array<uint32_t, 26> edges{
        0,          0x80000000, 1,          0x80000001, 2,          0x80000002, 0x007fffff, 0x807fffff, 0x00800000,
        0x80800000, 0x00800001, 0x80800001, 0x3f000000, 0xbf000000, 0x3f7fffff, 0xbf7fffff, 0x3f800000, 0xbf800000,
        0x3f800001, 0xbf800001, 0x40000000, 0xc0000000, 0x7f7fffff, 0xff7fffff, 0x33800000, 0xb3800000};
    for (auto operation : {BinaryOp::add, BinaryOp::multiply}) {
        std::vector<float> a, b, expected;
        const auto append = [&](uint32_t x, uint32_t y) {
            const auto left = std::bit_cast<float>(x), right = std::bit_cast<float>(y);
            if (!std::isfinite(left) || !std::isfinite(right)) {
                return;
            }
            const auto value = reference(left, right, operation);
            if (std::isfinite(value)) {
                a.push_back(left);
                b.push_back(right);
                expected.push_back(value);
            }
        };
        for (auto x : edges) {
            for (auto y : edges) {
                append(x, y);
            }
        }
        uint64_t state = 0x9e3779b97f4a7c15ull;
        while (a.size() < 100003) {
            const auto x = random_bits(state), y = random_bits(state);
            append(x, y);
        }
        auto left = take(device.upload_vector(a)), right = take(device.upload_vector(b));
        auto output = take(device.binary(left, right, operation));
        exact(take(device.download(output)), expected);
        exact(take(device.download(left)), a);
        exact(take(device.download(right)), b);
        for (size_t count : {size_t{1},
                             size_t{3},
                             size_t{63},
                             size_t{64},
                             size_t{65},
                             size_t{127},
                             size_t{1280},
                             size_t{2048},
                             size_t{4099}}) {
            auto x = take(device.upload_vector(std::span(a).first(count)));
            auto y = take(device.upload_vector(std::span(b).first(count)));
            auto z = take(device.binary(x, y, operation));
            exact(take(device.download(z)), std::span(expected).first(count));
        }
    }
    for (uint32_t factor : {0u, 0x80000000u, 0x3f800000u, 0xbf800000u, 0x3f000000u, 0xbfc00000u, 1u, 0x00800000u}) {
        std::vector<float> input, expected;
        uint64_t state = 0x243f6a8885a308d3ull;
        while (input.size() < 20003) {
            const auto x = std::bit_cast<float>(random_bits(state));
            const auto value = reference(x, std::bit_cast<float>(factor), BinaryOp::multiply);
            if (std::isfinite(x) && std::isfinite(value)) {
                input.push_back(x);
                expected.push_back(value);
            }
        }
        auto x = take(device.upload_vector(input));
        auto y = take(device.scale(x, std::bit_cast<float>(factor)));
        exact(take(device.download(y)), expected);
        exact(take(device.download(x)), input);
    }
    require(device.resident_bytes() == 0, ErrorCode::numerical, "pointwise arithmetic charge leak");
    std::println(
        "PASS pointwise add/multiply100003 each /scale8x20003 /nine dispatch widths /full IEEE bits /inputs unchanged");
}
/** @brief RMS、投影、残差、缩放、乘法与RMS直接串接，只下载最终F32。
 * @param library 离线库。 */
void chain(const std::filesystem::path& library) {
    auto device = take(gpu::MetalMatvec::create(library));
    {
        std::array<float, 64> input{};
        std::array<float, 64 * 64> weights{};
        for (size_t i = 0; i < input.size(); ++i) {
            input[i] = float(int(i % 17) - 8) / 8;
            weights[i * 64 + i] = 1;
        }
        auto matrix = take(device.upload(DType::f32, std::as_bytes(std::span(weights)), 64, 64));
        auto x = take(device.upload_vector(input));
        auto normalized = take(device.rms_norm(x, nullptr, {1e-6f, tensor::RmsMath::sequential_f32}));
        auto projected = take(device.project(matrix, normalized));
        auto residual = take(device.binary(x, projected, BinaryOp::add));
        auto scaled = take(device.scale(residual, .25f));
        auto product = take(device.binary(scaled, x, BinaryOp::multiply));
        auto output = take(device.rms_norm(product, nullptr, {1e-6f, tensor::RmsMath::sequential_f32}));
        auto expected = take(cpu::rms_norm(input, {}, 1e-6f, cpu::Gain::none, cpu::RmsReduction::f32));
        expected = take(cpu::matvec(
            DType::f32, std::as_bytes(std::span(weights)), 64, 64, expected, cpu::DotReduction::arm_matrix_fma64));
        for (size_t i = 0; i < input.size(); ++i) {
            expected[i] = reference(input[i], expected[i], BinaryOp::add);
            expected[i] = reference(expected[i], .25f, BinaryOp::multiply);
            expected[i] = reference(expected[i], input[i], BinaryOp::multiply);
        }
        expected = take(cpu::rms_norm(expected, {}, 1e-6f, cpu::Gain::none, cpu::RmsReduction::f32));
        exact(take(device.download(output)), expected);
    }
    require(device.resident_bytes() == 0, ErrorCode::numerical, "pointwise chain charge leak");
    std::println(
        "PASS resident RMS->projection->residual->scale->multiply->RMS; only final F32 download; all charges returned");
}
/** @brief 参数、所有权、移动、舍入与预算拒绝保持健康；提交后溢出隔离。
 * @param library 离线库。 */
void contracts(const std::filesystem::path& library) {
    auto device = take(gpu::MetalMatvec::create(library));
    auto x = take(device.upload_vector(std::array{1.f, -0.f}));
    auto y = take(device.upload_vector(std::array{2.f, -0.f}));
    auto short_vector = take(device.upload_vector(std::array{1.f}));
    auto other = take(gpu::MetalMatvec::create(library));
    auto foreign = take(other.upload_vector(std::array{1.f, 2.f}));
    const auto charge = device.resident_bytes();
    require(!device.binary(x, y, static_cast<BinaryOp>(2)) &&
                !device.binary(x, {}, BinaryOp::add) &&
                !device.binary(x, short_vector, BinaryOp::add) &&
                !device.binary(x, foreign, BinaryOp::add) && !device.scale(x, INFINITY) &&
                !device.scale(x, NAN) && !device.failed() && device.resident_bytes() == charge,
            ErrorCode::numerical,
            "pointwise preflight poisoned state/accounting");
    const int old_round = std::fegetround();
    require(std::fesetround(FE_UPWARD) == 0, ErrorCode::unsupported, "set upward rounding");
    const auto rounding_rejected = device.binary(x, y, BinaryOp::add);
    require(std::fesetround(old_round) == 0, ErrorCode::unsupported, "restore rounding");
    require(!rounding_rejected && rounding_rejected.error().code == ErrorCode::unsupported && !device.failed(),
            ErrorCode::numerical,
            "pointwise wrong rounding accepted");
    auto alias = take(device.binary(x, x, BinaryOp::multiply));
    exact(take(device.download(alias)), std::array{1.f, 0.f});
    auto moved = std::move(x);
    require(!device.binary(x, y, BinaryOp::add) && !device.failed(),
            ErrorCode::numerical,
            "moved pointwise input accepted");
    auto executor = std::move(device);
    require(
        !device.binary(moved, y, BinaryOp::add), ErrorCode::numerical, "moved pointwise executor accepted");
    exact(take(executor.download(take(executor.binary(moved, y, BinaryOp::add)))), std::array{3.f, -0.f});
    auto small = take(gpu::MetalMatvec::create(library, 15));
    auto a = take(small.upload_vector(std::array{1.f})), b = take(small.upload_vector(std::array{2.f}));
    auto rejected = small.binary(a, b, BinaryOp::add);
    require(!rejected && rejected.error().code == ErrorCode::resource_limit && small.resident_bytes() == 8 &&
                !small.failed(),
            ErrorCode::numerical,
            "pointwise workspace budget leak");
    for (int operation = 0; operation < 3; ++operation) {
        auto broken = take(gpu::MetalMatvec::create(library));
        auto maximum = take(broken.upload_vector(std::array{std::numeric_limits<float>::max()}));
        auto rhs = take(broken.upload_vector(std::array{operation == 0 ? std::numeric_limits<float>::max() : 2.f}));
        const auto output =
            operation == 2 ? broken.scale(maximum, 2.f)
                           : broken.binary(maximum,
                                           rhs,
                                           operation == 0 ? BinaryOp::add : BinaryOp::multiply);
        require(!output && output.error().code == ErrorCode::numerical && broken.failed() &&
                    broken.resident_bytes() == 8 && !broken.download(maximum) && !broken.upload_vector(std::array{1.f}),
                ErrorCode::numerical,
                "pointwise submitted failure isolation/output charge");
    }
    std::println(
        "PASS pointwise ownership/moves/aliases/rounding/budget/invalid factor; add/multiply/scale overflow isolation");
}
/** @brief 真实旧库缺少新入口时拒绝，仍可使用健康的旧向量能力。 @param library 旧库。 */
void legacy(const std::filesystem::path& library) {
    auto device = take(gpu::MetalMatvec::create(library));
    require(!device.has_pointwise_kernel(), ErrorCode::numerical, "legacy library unexpectedly contains pointwise");
    auto x = take(device.upload_vector(std::array{1.f}));
    auto rejected = device.binary(x, x, BinaryOp::add);
    require(!rejected && rejected.error().code == ErrorCode::unsupported && !device.scale(x, 2.f) && !device.failed() &&
                device.resident_bytes() == 4,
            ErrorCode::numerical,
            "missing pointwise capability poisoned legacy context");
    exact(take(device.download(x)), std::array{1.f});
    std::println("PASS pointwise legacy capability refusal preserves context and inputs");
}
/** @brief 有界读取独立参考记录。 @tparam T 固定宽度类型。 @param input 文件。 @return 值。 */
template <class T>
T read(std::ifstream& input) {
    T value;
    input.read(reinterpret_cast<char*>(&value), sizeof(value));
    require(bool(input), ErrorCode::io, "pointwise fixture truncated");
    return value;
}
/** @brief 独立Python参考与全部GPU位比较并导出实际输出，不改写既有文件。
 * @param library 离线库。 @param fixture 完整夹具。 @param output 新输出文件。
 */
void external(const std::filesystem::path& library, const std::filesystem::path& fixture,
              const std::filesystem::path& output) {
    require(!std::filesystem::exists(output), ErrorCode::invalid_argument, "pointwise output must not exist");
    std::ifstream input(fixture, std::ios::binary);
    std::array<char, 8> magic{};
    input.read(magic.data(), magic.size());
    require(std::string_view(magic.data(), magic.size()) == "PWREF001",
            ErrorCode::invalid_format,
            "pointwise fixture magic");
    const auto cases = read<uint32_t>(input);
    require(cases > 0 && cases <= 1000, ErrorCode::invalid_format, "pointwise fixture case count");
    auto device = take(gpu::MetalMatvec::create(library));
    std::ofstream out(output, std::ios::binary);
    out.write("PWOUT001", 8);
    out.write(reinterpret_cast<const char*>(&cases), sizeof(cases));
    uint64_t values = 0;
    for (uint32_t i = 0; i < cases; ++i) {
        const auto operation = read<uint32_t>(input), count = read<uint32_t>(input), factor = read<uint32_t>(input);
        require(operation <= 2 && count > 0 && count <= 200000,
                ErrorCode::invalid_format,
                "pointwise fixture operation/width");
        std::array<std::vector<float>, 3> data;
        for (auto& array : data) {
            array.resize(count);
            input.read(reinterpret_cast<char*>(array.data()), static_cast<std::streamsize>(count) * 4);
            require(bool(input), ErrorCode::io, "pointwise fixture array truncated");
        }
        for (size_t j = 0; j < count; ++j) {
            require(operation != 2 || std::bit_cast<uint32_t>(data[1][j]) == factor,
                    ErrorCode::invalid_format,
                    "pointwise scale fixture factor differs");
            require(std::bit_cast<uint32_t>(
                        reference(data[0][j],
                                  data[1][j],
                                  operation == 0 ? BinaryOp::add : BinaryOp::multiply)) ==
                        std::bit_cast<uint32_t>(data[2][j]),
                    ErrorCode::numerical,
                    "independent Python fixture differs from native ARM reference");
        }
        auto x = take(device.upload_vector(data[0])), y = take(device.upload_vector(data[1]));
        auto result = operation == 2
                          ? take(device.scale(x, std::bit_cast<float>(factor)))
                          : take(device.binary(
                                x, y, operation == 0 ? BinaryOp::add : BinaryOp::multiply));
        const auto actual = take(device.download(result));
        exact(actual, data[2]);
        out.write(reinterpret_cast<const char*>(&count), sizeof(count));
        out.write(reinterpret_cast<const char*>(actual.data()), static_cast<std::streamsize>(actual.size() * 4));
        require(bool(out), ErrorCode::io, "pointwise complete GPU output write");
        values += count;
    }
    require(
        input.peek() == std::char_traits<char>::eof(), ErrorCode::invalid_format, "pointwise fixture trailing bytes");
    out.close();
    require(bool(out), ErrorCode::io, "pointwise GPU output close");
    std::println("PASS pointwise external cases={} values={} all bits exact", cases, values);
}
} // namespace
/** @brief 在真实GPU执行完整组件或外部参考。 @param argc 参数数。
 * @param argv LIBRARY [LEGACY_LIBRARY]或LIBRARY --reference FIXTURE NEW_OUTPUT。
 * @return 成功零。 */
int main(int argc, char** argv) {
    try {
        require(argc == 2 || argc == 3 || argc == 5,
                ErrorCode::invalid_argument,
                "LIBRARY [LEGACY_LIBRARY] or --reference FIXTURE NEW_OUTPUT");
        require(std::fegetround() == FE_TONEAREST, ErrorCode::unsupported, "nearest-even reference required");
        if (argc == 5) {
            require(std::string_view(argv[2]) == "--reference",
                    ErrorCode::invalid_argument,
                    "unknown pointwise fixture mode");
            external(argv[1], argv[3], argv[4]);
        } else {
            arithmetic(argv[1]);
            chain(argv[1]);
            contracts(argv[1]);
            if (argc == 3) {
                legacy(argv[2]);
            }
        }
        test::gpu_runtime_identity(KS_EXPECTED_LLVM_ROOT);
        return 0;
    }
    catch (const std::exception& error) {
        std::println(stderr, "{}", error.what());
        return 1;
    }
}
