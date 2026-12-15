/** @file
 * @brief 合成MXFP8矩阵的production API与独立CPU SIMD32旧分离乘加DAG逐位对照；非模型/性能测试。
 */
#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <print>
#include <random>
#include <span>
#include <string>
#include <vector>
#include "../../src/metal/library_identity_internal.hpp"
#include "../metal/runtime.hpp"
#include "kernstride/metal_matvec.hpp"
#include "generation_output.hpp"

#pragma STDC FENV_ACCESS ON

namespace {
using namespace engine;
namespace fs = std::filesystem;
using V = json::Value;                      ///< 仅保存整数位和明确结果。
constexpr uint32_t matrix_rows = 16;        ///< 完整权重矩阵行数。
constexpr uint32_t first_row = 3;           ///< 非零行偏移。
constexpr uint32_t selected_rows = 11;      ///< 尾部不足四行的返回区间。
constexpr uint32_t base_seed = 0x6d786638u; ///< 确定的mt19937输入种子。
static_assert(sizeof(float) == 4 && std::endian::native == std::endian::little);

/** @brief 原样传播错误。 @tparam T 成功类型。 @param result API结果。 @return 移动成功值。 */
template <class T>
T take(Result<T> result) {
    if (!result) {
        fail_owned(std::move(result).error());
    }
    return std::move(*result);
}

/** @brief 一次独立F32乘法，禁止合并到下一次加法。 @param a 左值。 @param b 右值。 @return 已舍入F32。 */
float multiply(float a, float b) {
    volatile float left = a, right = b;
    volatile float result = left * right;
    return result;
}

/** @brief 一次独立F32加法。 @param a 左值。 @param b 右值。 @return 已舍入F32。 */
float add(float a, float b) {
    volatile float left = a, right = b;
    volatile float result = left + right;
    return result;
}

/** @brief 核查CPU环境，不借用任何GPU/整数IEEE参考实现。 */
void cpu_preflight() {
    require(std::fegetround() == FE_TONEAREST, ErrorCode::unsupported, "Projection CPU needs FE_TONEAREST");
    const auto f = [](uint32_t bits) { return std::bit_cast<float>(bits); };
    require(std::bit_cast<uint32_t>(multiply(f(1), 1.0f)) == 1 &&
                std::bit_cast<uint32_t>(multiply(f(0x00800000u), 0.5f)) == 0x00400000u &&
                std::bit_cast<uint32_t>(add(f(0x007fffffu), f(1))) == 0x00800000u &&
                std::bit_cast<uint32_t>(add(f(0x80000000u), f(0x80000000u))) == 0x80000000u &&
                std::bit_cast<uint32_t>(add(f(0x3f800001u), f(0x33800000u))) == 0x3f800002u &&
                std::bit_cast<uint32_t>(multiply(f(0x3f800001u), 1.5f)) == 0x3fc00002u,
            ErrorCode::unsupported,
            "Projection CPU RNE/gradual-underflow/signed-zero preflight");
}

/** @brief 用标准库ldexp独立解码本仓MXFP8全部256码，含有限255码和负零。
 * @param code 原始字节。 @return 精确F32码值。
 */
float decode(uint8_t code) {
    const uint32_t exponent = (code >> 3) & 15u, fraction = code & 7u;
    const auto significand = exponent ? 8u + fraction : fraction;
    const float magnitude = std::ldexp(float(significand), exponent ? int(exponent) - 10 : -9);
    return code & 128u ? -magnitude : magnitude;
}

/** @brief 合成用例模式，不读取任何模型/权重文件。 */
enum class Mode {
    domain,
    scale95,
    scale161,
    non_bf16,
    subnormal,
    row_origin,
    mixed_input_lane17,    ///< 仅lane17输入越界，检测只从lane0读取replay的错误。
    mixed_scale_component, ///< 首四行块仅r2的非lane0尺度越界，检测遗漏行分量的错误。
    mixed_scale_tail       ///< 尾块最后有效r2尺度越界，同时保留无效r3跳过检查。
};
/** @brief 每例固定形状与用途。 */
struct Case {
    const char* name; ///< 捕获文件前缀。
    uint32_t columns; ///< 正256倍数列宽。
    Mode mode;        ///< 域内或明确重放边界。
};
/** @brief 拥有本次全部合成载荷。 */
struct Fixture {
    std::vector<std::byte> packed; ///< 行主序码；常规例覆盖全部256码，定向例用稀疏非零项。
    std::vector<std::byte> scales; ///< 每32列一项E8M0。
    std::vector<float> input;      ///< 同一列向量用于全部行。
};

/** @brief 产生指定矩阵、原循环尺度及带符号零/指数边界的BF16 carrier输入。
 * @param item 固定用例。 @param seed 本例可复现种子。 @return 完整拥有型合成数据。
 */
Fixture fixture(const Case& item, uint32_t seed) {
    Fixture f;
    f.packed.resize(uint64_t(matrix_rows) * item.columns);
    f.scales.resize(f.packed.size() / 32);
    f.input.resize(item.columns);
    for (size_t i = 0; i < f.packed.size(); ++i) {
        f.packed[i] = std::byte((i * 167 + 13) & 255u);
    }
    constexpr std::array cycle{96u, 160u, 127u, 128u};
    for (size_t i = 0; i < f.scales.size(); ++i) {
        f.scales[i] = std::byte(cycle[i % cycle.size()]);
    }
    std::mt19937 random(seed);
    for (auto& value : f.input) {
        const uint32_t sign = uint32_t(random()) & 0x80000000u;
        const uint32_t exponent = 64 + uint32_t(random()) % 127;
        const uint32_t fraction = uint32_t(random()) & 127u;
        const uint32_t zero = uint32_t(random()) % 17 == 0;
        value = std::bit_cast<float>(zero ? sign : sign | (exponent << 23) | (fraction << 16));
    }
    constexpr std::array boundaries{0u,
                                    0x80000000u,
                                    64u << 23,
                                    0x80000000u | (64u << 23) | 0x007f0000u,
                                    (190u << 23) | 0x007f0000u,
                                    0x80000000u | (190u << 23),
                                    0x3f800000u,
                                    0xbf800000u};
    for (size_t i = 0; i < boundaries.size(); ++i) {
        f.input[i] = std::bit_cast<float>(boundaries[i]);
    }
    if (item.mode == Mode::scale95 || item.mode == Mode::scale161) {
        std::ranges::fill(f.scales, std::byte(item.mode == Mode::scale95 ? 95 : 161));
    } else if (item.mode == Mode::non_bf16 || item.mode == Mode::subnormal || item.mode == Mode::row_origin) {
        std::ranges::fill(f.input, 0.0f);
        std::ranges::fill(f.scales, std::byte{127});
        if (item.mode == Mode::non_bf16) {
            f.input[0] = std::bit_cast<float>(0x3f800001u);
        } else if (item.mode == Mode::subnormal) {
            // (157*167+13)%256=120，码120=256；scale127下必须完整得到原始位0x100。
            f.input[157] = std::bit_cast<float>(uint32_t{1});
        } else {
            f.input[0] = 1.0f;
            for (uint32_t row = 0; row < matrix_rows; ++row) {
                std::fill_n(
                    f.scales.begin() + uint64_t(row) * item.columns / 32, item.columns / 32, std::byte(119 + row));
            }
        }
    } else if (item.mode == Mode::mixed_input_lane17 || item.mode == Mode::mixed_scale_component ||
               item.mode == Mode::mixed_scale_tail) {
        std::ranges::fill(f.packed, std::byte{0});
        std::ranges::fill(f.scales, std::byte{127});
        std::ranges::fill(f.input, 0.0f);
        constexpr uint32_t column = 17 * 8;
        f.input[0] = item.mode == Mode::mixed_scale_tail ? std::ldexp(1.0f, -40) : 1.0f;
        f.input[column] = item.mode == Mode::mixed_input_lane17 ? std::bit_cast<float>(0x3f800001u) : 1.0f;
        for (uint32_t row = 0; row < matrix_rows; ++row) {
            f.packed[uint64_t(row) * item.columns] = std::byte{56}; // 码56=1，lane0保留正常贡献。
            f.packed[uint64_t(row) * item.columns + column] =
                std::byte(item.mode == Mode::mixed_input_lane17 ? 64 : 56); // 码64=2，其余用1。
        }
        // 输入越界例漏掉lane17的replay会发布1，而旧DAG为3+2^-22。
        if (item.mode != Mode::mixed_input_lane17) {
            const uint32_t row =
                item.mode == Mode::mixed_scale_component ? first_row + 2 : first_row + selected_rows - 1;
            f.scales[uint64_t(row) * (item.columns / 32) + column / 32] =
                std::byte(item.mode == Mode::mixed_scale_component ? 161 : 95);
            // 一项scale按格式覆盖32列（lane16..19），但仅lane17有非零乘积。
            // 第一块仅r2的scale161越界；尾块最后有效r2仅scale95越界，r3必须跳过。
        }
    }
    return f;
}

/** @brief 模拟旧SIMD32 DAG：逐lane连续8项分离乘加，分离乘scale/累加，再做1/2/4/8/16树。
 * @param f 完整合成载荷。 @param columns 列宽。 @return 行3起的11个完整F32原始位。
 */
std::vector<uint32_t> reference(const Fixture& f, uint32_t columns) {
    std::array<float, 256> weights;
    for (uint32_t i = 0; i < 256; ++i) {
        weights[i] = decode(uint8_t(i));
    }
    std::vector<uint32_t> output;
    for (uint32_t row = first_row; row < first_row + selected_rows; ++row) {
        std::array<float, 32> lanes{};
        for (uint32_t block = 0; block < columns; block += 256) {
            for (uint32_t lane = 0; lane < 32; ++lane) {
                const auto column = block + lane * 8;
                float partial = 0;
                for (uint32_t j = 0; j < 8; ++j) {
                    const auto code = std::to_integer<uint8_t>(f.packed[uint64_t(row) * columns + column + j]);
                    const auto product = multiply(weights[code], f.input[column + j]);
                    partial = add(partial, product);
                }
                const auto scale = std::to_integer<uint8_t>(f.scales[uint64_t(row) * (columns / 32) + column / 32]);
                const float factor = std::ldexp(1.0f, int(scale) - 127);
                const auto scaled = multiply(partial, factor);
                lanes[lane] = add(lanes[lane], scaled);
            }
        }
        for (uint32_t step = 1; step < 32; step *= 2) {
            for (uint32_t lane = 0; lane < 32; lane += 2 * step) {
                lanes[lane] = add(lanes[lane], lanes[lane + step]);
            }
        }
        require(std::isfinite(lanes[0]), ErrorCode::numerical, "Synthetic CPU projection unexpectedly nonfinite");
        output.push_back(std::bit_cast<uint32_t>(lanes[0]));
    }
    return output;
}

/** @brief 证明三个混合用例不会因漏重放而碰巧逐位相等；只计算CPU，不模拟SDK提交。
 * @param item 固定用例。 @param f 实际合成载荷。 @param expected 完整旧DAG输出位。
 * @note 删除越界lane的唯一非零贡献，构造错误发布暂存结果的见证；其余行必须保持原结果。
 */
void check_mixed_replay_witness(const Case& item, const Fixture& f, const std::vector<uint32_t>& expected) {
    if (item.mode != Mode::mixed_input_lane17 && item.mode != Mode::mixed_scale_component &&
        item.mode != Mode::mixed_scale_tail) {
        return;
    }
    auto omitted = f;
    const uint32_t target = item.mode == Mode::mixed_scale_tail ? selected_rows - 1 : 2;
    for (uint32_t r = 0; r < selected_rows; ++r) {
        if (item.mode == Mode::mixed_input_lane17 || r == target) {
            omitted.packed[uint64_t(first_row + r) * item.columns + 17 * 8] = std::byte{0};
        }
    }
    const auto missing = reference(omitted, item.columns);
    for (uint32_t r = 0; r < selected_rows; ++r) {
        const bool affected = item.mode == Mode::mixed_input_lane17 || r == target;
        uint32_t required = 0x40400001u, missing_required = 0x3f800000u;
        if (item.mode == Mode::mixed_scale_component) {
            required = affected ? 0x50800000u : 0x40000000u;
        } else if (item.mode == Mode::mixed_scale_tail) {
            required = affected ? 0x2f808000u : 0x3f800000u;
            missing_required = 0x2b800000u;
        }
        require(expected[r] == required && (affected ? missing[r] == missing_required && missing[r] != expected[r]
                                                     : missing[r] == expected[r]),
                ErrorCode::numerical,
                "Mixed replay fixture must distinguish omitted contribution and preserve unaffected rows");
    }
}

/** @brief 独占保存小型结果。 @param path 新路径。 @param bits 完整11行结果位。 */
void save(const fs::path& path, std::span<const uint32_t> bits) {
    auto file = cli_output::new_file(path);
    file.write(reinterpret_cast<const char*>(bits.data()), std::streamsize(bits.size_bytes()));
    file.close();
}

/** @brief 不写额外载荷的完整摘要。 @param data 已拥有字节。 @return 小写完整SHA。 */
std::string hash_bytes(std::span<const std::byte> data) {
    std::array<unsigned char, CC_SHA256_DIGEST_LENGTH> hash{};
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    require(data.size() <= UINT32_MAX && CC_SHA256(data.data(), CC_LONG(data.size()), hash.data()),
            ErrorCode::io,
            "Synthetic payload SHA");
#pragma clang diagnostic pop
    std::string text;
    for (auto byte : hash) {
        text += std::format("{:02x}", byte);
    }
    return text;
}

/** @brief 稳定表达固定库SHA。 @param path 离线库。 @return 小写完整SHA。 */
std::string library_hash(const fs::path& path) {
    std::string text;
    for (auto byte : gpu::detail::metal_library_identity(path)) {
        text += std::format("{:02x}", byte);
    }
    return text;
}
} // namespace

/** @brief LIB NEW_OUTPUT：只通过production API投影；必须由父目标链接当前native4后端实现。
 * @param argc 参数数。 @param argv 离线库及独占新目录；--help不访问GPU或运行库记录。
 * @return 全部154个GPU输出位等于独立旧DAG才为0；不代表整模型/性能验收。
 */
int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--help") {
            std::println("ks_mxfp8_projection_tests LIB NEW_OUTPUT");
            return 0;
        }
        require(argc == 3, ErrorCode::invalid_argument, "Expected LIB NEW_OUTPUT");
        const auto library = fs::absolute(argv[1]), output = fs::absolute(argv[2]);
        cli_output::reserve_directory(output);
        cpu_preflight();
        test::gpu_runtime_identity(KS_EXPECTED_LLVM_ROOT);
        const auto identity = library_hash(library);
        auto executor = take(gpu::MetalMatvec::create(library, uint64_t{16} << 20));
        constexpr std::array cases{Case{"bf16-256", 256, Mode::domain},
                                   Case{"bf16-768", 768, Mode::domain},
                                   Case{"bf16-6656", 6656, Mode::domain},
                                   Case{"bf16-19968", 19968, Mode::domain},
                                   Case{"bf16-65536", 65536, Mode::domain},
                                   Case{"bf16-65792", 65792, Mode::domain},
                                   Case{"scale95", 256, Mode::scale95},
                                   Case{"scale161", 256, Mode::scale161},
                                   Case{"non-bf16", 256, Mode::non_bf16},
                                   Case{"minsubnormal", 256, Mode::subnormal},
                                   Case{"row-origin", 256, Mode::row_origin},
                                   Case{"mixed-input-lane17", 256, Mode::mixed_input_lane17},
                                   Case{"mixed-scale-component-r2", 256, Mode::mixed_scale_component},
                                   Case{"mixed-scale-tail-r2", 256, Mode::mixed_scale_tail}};
        V::Array reports;
        uint32_t index = 0;
        for (const auto& item : cases) {
            const auto seed = base_seed + index++;
            auto f = fixture(item, seed);
            const auto cpu = reference(f, item.columns);
            check_mixed_replay_witness(item, f, cpu);
            require(std::ranges::any_of(cpu, [](uint32_t bits) { return (bits & 0x7fffffffu) != 0; }),
                    ErrorCode::numerical,
                    "Synthetic fixture cannot prove replay with all-zero expected result");
            if (item.mode == Mode::subnormal) {
                require(std::ranges::all_of(cpu, [](uint32_t bits) { return bits == 0x100; }),
                        ErrorCode::numerical,
                        "Independent minsubnormal oracle must equal 0x100");
            }
            save(output / (std::string(item.name) + "-cpu.u32"), cpu);
            std::vector<uint32_t> actual;
            const auto before = executor.resident_bytes();
            {
                auto matrix = take(executor.upload_mxfp8(f.packed, f.scales, matrix_rows, item.columns));
                auto input = take(executor.upload_vector(f.input));
                auto projected =
                    take(executor.matmul_mxfp8(matrix, input, tensor::Mxfp8Writeback::f32, {first_row, selected_rows}));
                const auto values = take(executor.download(projected));
                for (auto value : values) {
                    actual.push_back(std::bit_cast<uint32_t>(value));
                }
            }
            cpu_preflight();
            save(output / (std::string(item.name) + "-GPU.u32"), actual);
            V::Array cpu_bits, actual_bits;
            for (auto bits : cpu) {
                cpu_bits.emplace_back(json::number(uint64_t(bits)));
            }
            for (auto bits : actual) {
                actual_bits.emplace_back(json::number(uint64_t(bits)));
            }
            const bool equal = actual == cpu && !executor.failed() && executor.resident_bytes() == before;
            V report(V::Object{{"case", V(std::string(item.name))},
                               {"columns", json::number(uint64_t(item.columns))},
                               {"seed", json::number(uint64_t(seed))},
                               {"rows", json::number(uint64_t(matrix_rows))},
                               {"first_row", json::number(uint64_t(first_row))},
                               {"returned_rows", json::number(uint64_t(selected_rows))},
                               {"packed_sha256", V(hash_bytes(f.packed))},
                               {"scales_sha256", V(hash_bytes(f.scales))},
                               {"input_sha256", V(hash_bytes(std::as_bytes(std::span(f.input))))},
                               {"CPU_bits", V(std::move(cpu_bits))},
                               {"GPU_bits", V(std::move(actual_bits))},
                               {"resident_before", json::number(before)},
                               {"resident_after", json::number(executor.resident_bytes())},
                               {"backend_failed", V(executor.failed())},
                               {"passed", V(equal)}});
            auto file = cli_output::new_file(output / (std::string(item.name) + ".json"));
            file << json::dump(report) << '\n';
            file.close();
            require(equal, ErrorCode::numerical, "Production projection differs from independent CPU DAG");
            reports.emplace_back(std::move(report));
        }
        require(library_hash(library) == identity, ErrorCode::io, "Projection library changed during run");
        const V summary(
            V::Object{{"schema", V(std::string("mxfp8-projection-v1"))},
                      {"passed", V(true)},
                      {"cases", V(std::move(reports))},
                      {"library_sha256", V(identity)},
                      {"CPU_reference", V(std::string("volatile F32 SIMD32 separate multiply/add old DAG"))},
                      {"native_dispatch_observed_directly", V(false)},
                      {"model_weights_used", V(false)},
                      {"performance_acceptance", V(false)},
                      {"whole_model_acceptance", V(false)}});
        cli_output::publish_manifest(output, json::dump(summary) + "\n");
        std::println("PASS {} synthetic MXFP8 cases / {} projection words; production API equals CPU old DAG",
                     cases.size(),
                     cases.size() * selected_rows);
        return 0;
    }
    catch (const std::exception& failure) {
        std::println(stderr, "{}", failure.what());
        return 1;
    }
}
