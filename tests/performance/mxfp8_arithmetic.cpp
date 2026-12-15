/** @file
 * @brief MXFP8快速/旧整数GPU算术与独立volatile CPU F32的原始位属性测试；只由手动目标执行。
 */
#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <format>
#include <limits>
#include <print>
#include <random>
#include <span>
#include <string>
#include <vector>
#include "../../src/metal/library_identity_internal.hpp"
#include "../../src/metal/sdk_command_completion.hpp"
#include "../../src/metal/sdk_creation.hpp"
#include "../../src/metal/sdk_diagnostics.hpp"
#include "../metal/runtime.hpp"
#include "kernstride/error.hpp"
#include "kernstride/json.hpp"
#include "generation_output.hpp"

#pragma STDC FENV_ACCESS ON

namespace {
using namespace engine;
namespace fs = std::filesystem;
using V = json::Value;                      ///< 严格JSON输出值。
using Input = std::array<uint32_t, 3>;      ///< 标量ABI：a、b、initial_valid。
using Output = std::array<uint32_t, 10>;    ///< 六exact字段及native两结果、replay位、FP8解码位。
constexpr uint32_t seed = 0x61c88647u;      ///< 标准mt19937的明确32位种子。
constexpr uint32_t random_pairs = 1u << 20; ///< 不使用库相关的uniform_int_distribution。
static_assert(sizeof(Input) == 12 && sizeof(Output) == 40);
static_assert(std::endian::native == std::endian::little && sizeof(float) == 4);
static_assert(std::numeric_limits<float>::is_iec559 && std::numeric_limits<float>::digits == 24);

/** @brief 仅用指数位判断有限，避免让CPU先触碰sNaN。 @param bits F32原始位。 @return 是否有限。 */
bool finite(uint32_t bits) noexcept {
    return (bits & 0x7f800000u) != 0x7f800000u;
}

/** @brief 独立CPU原生单次F32运算，不调用软件IEEE辅助或GPU实现。
 * @param a 左值原始位。 @param b 右值原始位。 @param multiply 是否乘法。
 * @return 强制存回volatile float后的完整位模式；调用方已拒绝非有限输入。
 */
uint32_t cpu_operation(uint32_t a, uint32_t b, bool multiply) {
    volatile float left = std::bit_cast<float>(a);
    volatile float right = std::bit_cast<float>(b);
    if (multiply) {
        volatile float result = left * right;
        const float copied = result;
        return std::bit_cast<uint32_t>(copied);
    }
    volatile float result = left + right;
    const float copied = result;
    return std::bit_cast<uint32_t>(copied);
}

/** @brief 先验证RNE、输入/输出subnormal和signed zero；不改调用方舍入/FTZ状态。 */
void cpu_preflight() {
    require(std::fegetround() == FE_TONEAREST, ErrorCode::unsupported, "CPU requires FE_TONEAREST");
    struct Case {
        uint32_t a, b, expected; ///< 明确原始位输入/结果。
        bool multiply;           ///< 单次运算种类。
    };
    constexpr std::array cases{Case{0x00000001u, 0x3f800000u, 0x00000001u, true},
                               Case{0x00800000u, 0x3f000000u, 0x00400000u, true},
                               Case{0x007fffffu, 0x00000001u, 0x00800000u, false},
                               Case{0x00000001u, 0x00000000u, 0x00000001u, false},
                               Case{0x80000000u, 0x80000000u, 0x80000000u, false},
                               Case{0x80000000u, 0x3f800000u, 0x80000000u, true},
                               Case{0x3f800000u, 0xbf800000u, 0x00000000u, false},
                               Case{0x3f800001u, 0x33800000u, 0x3f800002u, false},
                               Case{0x3f800001u, 0x3fc00000u, 0x3fc00002u, true},
                               Case{0xbf800001u, 0xb3800000u, 0xbf800002u, false},
                               Case{0xbf800001u, 0x3fc00000u, 0xbfc00002u, true}};
    for (const auto& item : cases) {
        require(cpu_operation(item.a, item.b, item.multiply) == item.expected,
                ErrorCode::unsupported,
                "CPU rounding/subnormal/signed-zero preflight differs");
    }
}

/** @brief 为两种独立运算产生规范结果，非法输入/溢出按引擎合同输出0并撤销对应valid。
 * @param input 原始一行。 @return 加法结果、乘法结果及bit0/bit1有效标志。
 */
std::array<uint32_t, 3> cpu_expected(const Input& input) {
    if (!input[2] || !finite(input[0]) || !finite(input[1])) {
        return {};
    }
    const auto add = cpu_operation(input[0], input[1], false);
    const auto multiply = cpu_operation(input[0], input[1], true);
    return {finite(add) ? add : 0u,
            finite(multiply) ? multiply : 0u,
            uint32_t(finite(add)) | (uint32_t(finite(multiply)) << 1)};
}

/** @brief 不借用GPU位解码逻辑，用标准库ldexp构造全部256码；MXFP8的255码仍是有限-480。
 * @param code 原始字节。 @return 含正负零的完整F32位。
 */
uint32_t cpu_decode(uint32_t code) {
    const auto exponent = (code >> 3) & 15u, fraction = code & 7u;
    const auto significand = exponent ? 8u + fraction : fraction;
    const float magnitude = std::ldexp(float(significand), exponent ? int(exponent) - 10 : -9);
    const float value = code & 128u ? -magnitude : magnitude;
    return std::bit_cast<uint32_t>(value);
}

/** @brief 明确构造106个特殊原始位，正负号均覆盖；指数和127/128/380/381包含于笛卡尔积。
 * @return 去重排序后的位模式，包含sNaN而不进行任何浮点转换。
 */
std::vector<uint32_t> special_values() {
    std::vector<uint32_t> magnitudes{0u,
                                     1u,
                                     2u,
                                     0x003fffffu,
                                     0x00400000u,
                                     0x007ffffeu,
                                     0x007fffffu,
                                     0x3fc00000u,
                                     0x7f800000u,
                                     0x7f800001u,
                                     0x7fc00000u};
    for (uint32_t exponent : {1u, 24u, 25u, 26u, 63u, 64u, 65u, 103u, 126u, 127u, 128u, 190u, 191u, 254u}) {
        for (uint32_t fraction : {0u, 1u, 0x007fffffu}) {
            magnitudes.push_back((exponent << 23) | fraction);
        }
    }
    std::vector<uint32_t> values;
    for (auto magnitude : magnitudes) {
        values.push_back(magnitude);
        values.push_back(magnitude | 0x80000000u);
    }
    std::ranges::sort(values);
    const auto tail = std::ranges::unique(values);
    values.erase(tail.begin(), tail.end());
    return values;
}

/** @brief 每个特殊值对先测valid=true，每五对再加一份false；随后是固定一百万随机对。
 * @param values 特殊值。 @return 笛卡尔积后增加全部256码，再随机；每随机行消耗mt19937三次。
 */
std::vector<Input> make_inputs(std::span<const uint32_t> values) {
    std::vector<Input> inputs;
    inputs.reserve(random_pairs + values.size() * values.size() * 2);
    uint32_t ordinal = 0;
    for (auto a : values) {
        for (auto b : values) {
            inputs.push_back({a, b, 1});
            if (ordinal++ % 5 == 0) {
                inputs.push_back({a, b, 0});
            }
        }
    }
    for (uint32_t code = 0; code < 256; ++code) {
        inputs.push_back({code, 0x3f800000u, 1});
    }
    std::mt19937 random(seed);
    for (uint32_t i = 0; i < random_pairs; ++i) {
        const auto a = uint32_t(random()), b = uint32_t(random()), decision = uint32_t(random());
        inputs.push_back({a, b, uint32_t(decision % 5 != 0)});
    }
    return inputs;
}

/** @brief 独占写入全部原始字节，失败不覆盖已有文件。
 * @tparam T 原始元素。 @param path 新文件。 @param values 完整数组。
 */
template <class T>
void save(const fs::path& path, std::span<const T> values) {
    auto stream = cli_output::new_file(path);
    stream.write(reinterpret_cast<const char*>(values.data()), std::streamsize(values.size_bytes()));
    stream.close();
}

/** @brief 完整SHA的十六进制表示。 @param path 已完成写入/不可变的文件。 @return 小写64字节。 */
std::string digest(const fs::path& path) {
    std::string text;
    for (auto value : gpu::detail::metal_library_identity(path)) {
        text += std::format("{:02x}", value);
    }
    return text;
}

/** @brief 保存JSON到独占新文件。 @param path 新文件。 @param value 完整对象。 */
void document(const fs::path& path, const V& value) {
    const auto data = json::dump(value) + "\n";
    auto stream = cli_output::new_file(path);
    stream.write(data.data(), std::streamsize(data.size()));
    stream.close();
}
} // namespace

/** @brief LIB NEW_OUTPUT：一条GPU命令生成全部十字段，再与旧整数及独立CPU逐项核对。
 * @param argc 参数数。 @param argv 离线属性测试库及新目录；--help不访问设备或运行库。
 * @return 全部原始结果和flags逐位匹配才为0；失败不发布manifest，已采集数组保留。
 */
int main(int argc, char** argv) {
    fs::path output;
    bool reserved = false;
    std::string_view phase = "arguments";
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--help") {
            std::println("ks_mxfp8_arithmetic_tests LIB NEW_OUTPUT");
            return 0;
        }
        require(argc == 3, ErrorCode::invalid_argument, "Expected LIB NEW_OUTPUT");
        const auto library_path = fs::absolute(argv[1]);
        output = fs::absolute(argv[2]);
        cli_output::reserve_directory(output);
        reserved = true;
        phase = "CPU_preflight_and_inputs";
        cpu_preflight();
        const auto specials = special_values();
        const auto inputs = make_inputs(specials);
        const uint32_t count = uint32_t(inputs.size());
        require(inputs.size() == count && count > random_pairs, ErrorCode::overflow, "Property row count");
        std::vector<Output> results(count);
        save(output / "inputs.u32", std::span(inputs));
        const auto library_sha = digest(library_path);
        test::gpu_runtime_identity(KS_EXPECTED_LLVM_ROOT);
        phase = "SDK_objects";
        auto* allocation = NS::AutoreleasePool::alloc();
        require(allocation, ErrorCode::resource_limit, "Property pool allocation");
        auto pool = NS::TransferPtr(allocation->init());
        require(bool(pool), ErrorCode::resource_limit, "Property pool initialization");
        auto device = NS::TransferPtr(MTL::CreateSystemDefaultDevice());
        require(bool(device) && device->hasUnifiedMemory(), ErrorCode::unsupported, "Unified Metal device required");
        const auto name = gpu::detail::sdk_string(device->name(), "unknown");
        NS::Error* error = nullptr;
        auto* path = NS::String::string(library_path.c_str(), NS::UTF8StringEncoding);
        require(path, ErrorCode::resource_limit, "Property library path string");
        auto library = NS::TransferPtr(device->newLibrary(path, &error));
        gpu::detail::require_sdk_creation(library.get(), [&] { return gpu::detail::sdk_diagnostic(error); });
        auto function = NS::TransferPtr(
            library->newFunction(NS::String::string("engine_mxfp8_arithmetic_property_v1", NS::UTF8StringEncoding)));
        require(bool(function), ErrorCode::unsupported, "Property kernel missing");
        error = nullptr;
        auto pipeline = NS::TransferPtr(device->newComputePipelineState(function.get(), &error));
        gpu::detail::require_sdk_creation(pipeline.get(), [&] { return gpu::detail::sdk_diagnostic(error); });
        auto queue = NS::TransferPtr(device->newCommandQueue());
        require(bool(queue), ErrorCode::resource_limit, "Property command queue");
        const uint64_t input_bytes = inputs.size() * sizeof(Input), output_bytes = results.size() * sizeof(Output);
        require(input_bytes <= device->maxBufferLength() && output_bytes <= device->maxBufferLength(),
                ErrorCode::resource_limit,
                "Property buffer length limit");
        constexpr auto options = MTL::ResourceStorageModeShared | MTL::ResourceHazardTrackingModeTracked;
        auto source = NS::TransferPtr(device->newBuffer(inputs.data(), input_bytes, options));
        auto target = NS::TransferPtr(device->newBuffer(output_bytes, options));
        require(source && target && source->contents() && target->contents(),
                ErrorCode::resource_limit,
                "Property buffers");
        std::memset(target->contents(), 0xff, output_bytes);
        phase = "GPU_property_command";
        auto command = NS::RetainPtr(queue->commandBuffer());
        require(bool(command), ErrorCode::resource_limit, "Property command");
        auto* encoder = command->computeCommandEncoder();
        require(encoder, ErrorCode::resource_limit, "Property encoder");
        encoder->setComputePipelineState(pipeline.get());
        encoder->setBuffer(source.get(), 0, 0);
        encoder->setBuffer(target.get(), 0, 1);
        encoder->setBytes(&count, sizeof(count), 2);
        const auto threads = std::min<NS::UInteger>(256, pipeline->maxTotalThreadsPerThreadgroup());
        require(threads > 0, ErrorCode::unsupported, "Property threadgroup size");
        encoder->dispatchThreads(MTL::Size(count, 1, 1), MTL::Size(threads, 1, 1));
        encoder->endEncoding();
        command->commit();
        command->waitUntilCompleted();
        std::memcpy(results.data(), target->contents(), output_bytes);
        save(output / "outputs.u32", std::span<const Output>(results));
        gpu::detail::require_sdk_completed_command(
            command.get(), "MXFP8 arithmetic property", gpu::detail::sdk_diagnostic);
        phase = "full_CPU_bitwise_comparison";
        cpu_preflight(); // SDK返回后再次核对CPU环境，避免把改变的舍入/FTZ状态当作oracle。
        uint64_t differences = 0, sticky_false = 0, add_replay = 0, multiply_replay = 0, directed_native = 0;
        V first;
        for (size_t i = 0; i < inputs.size(); ++i) {
            const auto cpu = cpu_expected(inputs[i]);
            const auto native_cpu = cpu_expected(Input{inputs[i][0], inputs[i][1], 1});
            const auto replay = results[i][8];
            Output expected{cpu[0],
                            cpu[1],
                            cpu[0],
                            cpu[1],
                            cpu[2],
                            cpu[2],
                            native_cpu[0],
                            native_cpu[1],
                            replay,
                            cpu_decode(inputs[i][0] & 255u)};
            if (replay & 1) {
                expected[6] = results[i][6]; // 暂存不发布，不要求其数值。
            }
            if (replay & 2) {
                expected[7] = results[i][7];
            }
            add_replay += (replay & 1) != 0;
            multiply_replay += (replay & 2) != 0;
            // native没有valid输出，因此CPU会拒绝的运算必须要求replay，不能静默输出0。
            bool native_invalid = (replay & ~3u) != 0 || (!(replay & 1) && !(native_cpu[2] & 1)) ||
                                  (!(replay & 2) && !(native_cpu[2] & 2));
            const bool directed =
                (inputs[i][0] == 0x3f800001u && (inputs[i][1] == 0x3fc00000u || inputs[i][1] == 0x33800000u)) ||
                (inputs[i][0] == 0xbf800001u && (inputs[i][1] == 0x3fc00000u || inputs[i][1] == 0xb3800000u));
            if (directed) {
                ++directed_native;
                native_invalid = native_invalid || replay != 0; // 防止始终replay的空洞通过。
            }
            sticky_false += inputs[i][2] == 0;
            if (results[i] != expected || native_invalid) {
                if (differences == 0) {
                    V::Array in, actual, wanted;
                    for (auto bits : inputs[i]) {
                        in.emplace_back(json::number(uint64_t(bits)));
                    }
                    for (auto bits : results[i]) {
                        actual.emplace_back(json::number(uint64_t(bits)));
                    }
                    for (auto bits : expected) {
                        wanted.emplace_back(json::number(uint64_t(bits)));
                    }
                    first = V(V::Object{{"index", json::number(uint64_t(i))},
                                        {"input", V(std::move(in))},
                                        {"actual", V(std::move(actual))},
                                        {"expected", V(std::move(wanted))},
                                        {"invalid_native_without_replay", V(native_invalid)}});
                }
                ++differences;
            }
        }
        require(digest(library_path) == library_sha, ErrorCode::io, "Property metallib changed during run");
        V::Array special_bits;
        for (auto bits : specials) {
            special_bits.emplace_back(json::number(uint64_t(bits)));
        }
        const bool passed = differences == 0 && directed_native >= 4;
        const V summary(V::Object{
            {"schema", V(std::string("mxfp8-arithmetic-v3"))},
            {"passed", V(passed)},
            {"device", V(name)},
            {"library_sha256", V(library_sha)},
            {"cases", json::number(uint64_t(inputs.size()))},
            {"special_values", V(std::move(special_bits))},
            {"special_cartesian_pairs", json::number(uint64_t(specials.size() * specials.size()))},
            {"random_pairs", json::number(uint64_t(random_pairs))},
            {"decode_sweep_rows", json::number(uint64_t{256})},
            {"mt19937_seed", json::number(uint64_t(seed))},
            {"initial_valid_false_cases", json::number(sticky_false)},
            {"mismatching_rows", json::number(differences)},
            {"native_add_replay_cases", json::number(add_replay)},
            {"native_multiply_replay_cases", json::number(multiply_replay)},
            {"directed_nonreplay_checks", json::number(directed_native)},
            {"first_mismatch", std::move(first)},
            {"input_words_per_row", json::number(uint64_t{3})},
            {"output_words_per_row", json::number(uint64_t{10})},
            {"flags_layout", V(std::string("bit0=add_valid;bit1=multiply_valid;independent initial_valid"))},
            {"native_layout", V(std::string("words6/7=nativeAdd/nativeMul;word8 replay bits0/1;word9=decode(a&255)"))},
            {"native_CPU_initial_valid", V(true)},
            {"replayed_native_temporaries_unconstrained", V(true)},
            {"input_bytes", json::number(input_bytes)},
            {"output_bytes", json::number(output_bytes)},
            {"inputs_sha256", V(digest(output / "inputs.u32"))},
            {"outputs_sha256", V(digest(output / "outputs.u32"))},
            {"CPU_FE_TONEAREST_and_non_FTZ_preflight", V(true)},
            {"fast_old_and_CPU_bitwise_equal", V(passed)},
            {"performance_acceptance", V(false)},
            {"whole_model_acceptance", V(false)},
            {"portable_GPU_RNE_guarantee", V(false)}});
        document(output / "summary.json", summary);
        require(passed, ErrorCode::numerical, "MXFP8 arithmetic raw bits or flags differ; full arrays saved");
        cli_output::publish_manifest(output, json::dump(summary) + "\n");
        std::println("PASS {} MXFP8 arithmetic pairs; full GPU/old/CPU bits and flags match", inputs.size());
        return 0;
    }
    catch (const std::exception& failure) {
        if (reserved) {
            try {
                document(output / "error.json",
                         V(V::Object{{"phase", V(std::string(phase))},
                                     {"message", V(std::string(failure.what()))},
                                     {"passed", V(false)}}));
            }
            catch (...) {
            }
        }
        std::println(stderr, "{}: {}", phase, failure.what());
        return 1;
    }
}
