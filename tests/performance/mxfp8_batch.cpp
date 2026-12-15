/** @file
 * @brief MXFP8投影/BF16融合与三请求批次的独立CPU合同；仅显式手动运行，不是模型或性能oracle。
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
#include <limits>
#include <print>
#include <random>
#include <span>
#include <string>
#include <vector>
#include "../../src/metal/library_identity_internal.hpp"
#include "../metal/runtime.hpp"
#include "../metal/sdk_fault_source.hpp"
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
 * @param f 完整合成载荷。 @param columns 列宽。 @param range 源行区间，零行数表示余下全部。
 * @return 指定区间的完整F32原始位；默认行3起11行。
 */
std::vector<uint32_t>
reference(const Fixture& f, uint32_t columns, gpu::MetalQuantizedRange range = {first_row, selected_rows}) {
    std::array<float, 256> weights;
    for (uint32_t i = 0; i < 256; ++i) {
        weights[i] = decode(uint8_t(i));
    }
    std::vector<uint32_t> output;
    const auto count = range.rows ? range.rows : matrix_rows - range.first_row;
    for (uint64_t row = range.first_row; row < range.first_row + count; ++row) {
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


/** @brief 独立BF16整数最近偶数回写；按商/余数判断，不调用生产BF16函数。
 * @param bits 原始有限F32位。 @return 仍以F32存储的BF16精度位。
 * @throws Failure 输入非有限或舍入成为Inf时为numerical。
 */
uint32_t bf16_reference(uint32_t bits) {
    require((bits & 0x7f800000u) != 0x7f800000u, ErrorCode::numerical, "CPU BF16 input nonfinite");
    uint32_t upper = bits >> 16;
    const uint32_t tail = bits & 65535u;
    if (tail > 32768u || (tail == 32768u && (upper & 1u))) {
        ++upper;
    }
    require((upper & 0x7f80u) != 0x7f80u, ErrorCode::numerical, "CPU BF16 rounded overflow");
    return upper << 16;
}

/** @brief 完整旧F32 DAG之后才做BF16舍入；保留各请求的独立行范围。
 * @param f 合成载荷。 @param columns 列宽。 @param range 原始源行区间。 @return 期望BF16精度F32位。
 */
std::vector<uint32_t> expected_bf16(const Fixture& f, uint32_t columns, gpu::MetalQuantizedRange range) {
    auto result = reference(f, columns, range);
    std::ranges::transform(result, result.begin(), bf16_reference);
    return result;
}

/** @brief 小型JSON独占发布，不覆盖已有捕获。 @param path 新文件。 @param value 完整对象。 */
void save_json(const fs::path& path, const V& value) {
    auto file = cli_output::new_file(path);
    file << json::dump(value) << '\n';
    file.close();
}

/** @brief 独占保存完整原始位，不保存模型权重。 @param path 新文件。 @param bits 连续F32原始位。 */
void save_bits(const fs::path& path, std::span<const uint32_t> bits) {
    auto file = cli_output::new_file(path);
    file.write(reinterpret_cast<const char*>(bits.data()), std::streamsize(bits.size_bytes()));
    file.close();
}

/** @brief 整数位数组转JSON。 @param bits 完整结果。 @return 无浮点JSON数组。 */
V numbers(std::span<const uint32_t> bits) {
    V::Array values;
    for (auto item : bits) {
        values.emplace_back(json::number(uint64_t(item)));
    }
    return V(std::move(values));
}

/** @brief 原始字节SHA；只用于当前合成输入与离线库身份。
 * @param bytes 有限载荷。 @return 小写完整SHA。
 */
std::string hash_bytes(std::span<const std::byte> bytes) {
    std::array<unsigned char, CC_SHA256_DIGEST_LENGTH> hash{};
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    require(bytes.size() <= UINT32_MAX && CC_SHA256(bytes.data(), CC_LONG(bytes.size()), hash.data()),
            ErrorCode::io,
            "Synthetic input SHA");
#pragma clang diagnostic pop
    std::string text;
    for (auto byte : hash) {
        text += std::format("{:02x}", byte);
    }
    return text;
}

/** @brief 离线库完整身份。 @param path 原库。 @return SHA文本。 */
std::string library_hash(const fs::path& path) {
    std::string text;
    for (auto byte : gpu::detail::metal_library_identity(path)) {
        text += std::format("{:02x}", byte);
    }
    return text;
}

/** @brief 只在显式下载后检查整份位数组；所有输出保存供独立读者重读。 */
struct Capture {
    fs::path root;             ///< 独占新目录。
    V::Array outputs;          ///< 每个实际输出的原始位和范围。
    V::Array groups;           ///< 每组三来源的完整SHA。
    V::Array refusals;         ///< 前置拒绝或提交后故障账本。
    V::Array command_requests; ///< 本线程公开方法请求计数，不等同于物理提交。
    uint64_t words = 0;        ///< 实际逐位比较的总数。
    /** @brief 保存单次API的真实公开commandBuffer请求数，包含返回nil的请求。
     * @param name 独占记录名。 @param observed 本线程实际计数。 @param expected 期望次数。
     * @note 调用方将计数范围限制为被测API，不包含热身、下载或其他健康检查。
     */
    void command_count(const std::string& name, uint64_t observed, uint64_t expected) {
        V record(V::Object{{"name", V(name)},
                           {"public_commandBuffer_requests", json::number(observed)},
                           {"expected_public_commandBuffer_requests", json::number(expected)},
                           {"scope", V(std::string("current thread / one API call / includes nil returns"))},
                           {"physical_GPU_submissions_independently_verified", V(false)},
                           {"passed", V(observed == expected)}});
        save_json(root / (name + ".json"), record);
        command_requests.emplace_back(std::move(record));
        require(observed == expected, ErrorCode::numerical, "Unexpected public commandBuffer request count");
    }
    /** @brief 核对完整GPU输出，失败也先保存差异，绝不只打印PASS。
     * @param gpu 当前上下文。 @param vector 实际输出。 @param expected 独立CPU期望。
     * @param name 唯一文件前缀。 @param range 源行范围。
     */
    void compare(gpu::MetalMatvec& gpu, const gpu::MetalVector& vector, const std::vector<uint32_t>& expected,
                 const std::string& name, gpu::MetalQuantizedRange range) {
        const auto values = take(gpu.download(vector));
        std::vector<uint32_t> actual;
        for (auto value : values) {
            actual.push_back(std::bit_cast<uint32_t>(value));
        }
        save_bits(root / (name + "-cpu.u32"), expected);
        save_bits(root / (name + "-GPU.u32"), actual);
        V report(V::Object{{"name", V(name)},
                           {"first_row", json::number(range.first_row)},
                           {"range_rows", json::number(range.rows)},
                           {"CPU_bits", numbers(expected)},
                           {"GPU_bits", numbers(actual)},
                           {"backend_failed", V(gpu.failed())},
                           {"passed", V(actual == expected && !gpu.failed())}});
        save_json(root / (name + ".json"), report);
        require(actual == expected && vector.size() == expected.size() && !gpu.failed(),
                ErrorCode::numerical,
                "Fused projection differs from CPU old F32 DAG then BF16");
        words += actual.size();
        outputs.emplace_back(std::move(report));
    }
};

/** @brief 三项使用不同源、行原点及行数，第三项零rows显式表示余下全部。 */
constexpr std::array ranges{
    gpu::MetalQuantizedRange{3, 11}, gpu::MetalQuantizedRange{1, 7}, gpu::MetalQuantizedRange{9, 0}};

/** @brief 同一输入下生成三份不同码/尺度载荷，避免交换请求仍碰巧通过。
 * @details 后两个来源将域外尺度恢复127，使尺度故障只需重放第一项，不能错误发布其暂存零值。
 * @param original 第一来源。 @param columns 列宽。 @return 拥有全部源，不复用GPU句柄。
 */
std::array<Fixture, 3> sources(const Fixture& original, uint32_t columns) {
    std::array<Fixture, 3> result{original, original, original};
    for (auto& code : result[1].packed) {
        code ^= std::byte{128};
    }
    for (size_t i = 1; i < result.size(); ++i) {
        for (auto& scale : result[i].scales) {
            const auto value = std::to_integer<uint32_t>(scale);
            if (value < 96 || value > 160) {
                scale = std::byte{127};
            }
        }
    }
    for (uint32_t row = 0; row < matrix_rows; ++row) {
        for (uint32_t column = 0; column < columns; ++column) {
            auto& code = result[2].packed[uint64_t(row) * columns + column];
            code = std::byte((std::to_integer<uint32_t>(code) + 13 * row + 5) & 255u);
        }
    }
    return result;
}

/** @brief 单项及三请求成功路径；完整源SHA、结果位和释放后的预算均必须正确。
 * @param gpu 健康上下文。 @param f 原载荷。 @param columns 列宽。 @param name 用例名。
 * @param capture 捕获器。
 */
void success_group(gpu::MetalMatvec& gpu, const Fixture& f, uint32_t columns, const std::string& name,
                   Capture& capture) {
    const auto initial = gpu.resident_bytes();
    auto data = sources(f, columns);
    {
        std::array<gpu::MetalMxfp8Matrix, 3> weights;
        V::Array identities;
        for (size_t i = 0; i < weights.size(); ++i) {
            weights[i] = take(gpu.upload_mxfp8(data[i].packed, data[i].scales, matrix_rows, columns));
            identities.emplace_back(V::Object{{"packed_SHA256", V(hash_bytes(data[i].packed))},
                                              {"scales_SHA256", V(hash_bytes(data[i].scales))},
                                              {"first_row", json::number(ranges[i].first_row)},
                                              {"rows", json::number(ranges[i].rows)}});
        }
        auto input = take(gpu.upload_vector(f.input));
        const auto owned = gpu.resident_bytes();
        {
            auto single =
                take(gpu.matmul_mxfp8(weights[0], input, tensor::Mxfp8Writeback::bf16_rounded_f32, ranges[0]));
            capture.compare(gpu, single, expected_bf16(data[0], columns, ranges[0]), name + "-single", ranges[0]);
        }
        require(gpu.resident_bytes() == owned, ErrorCode::numerical, "Single fused output budget leaked");
        const std::array requests{gpu::MetalMxfp8Projection{&weights[0], ranges[0]},
                                  gpu::MetalMxfp8Projection{&weights[1], ranges[1]},
                                  gpu::MetalMxfp8Projection{&weights[2], ranges[2]}};
        {
            auto batch = take(gpu.matmul_mxfp8_group(requests, input, tensor::Mxfp8Writeback::bf16_rounded_f32));
            require(batch.size() == 3, ErrorCode::numerical, "Batch result count/order");
            for (size_t i = 0; i < batch.size(); ++i) {
                capture.compare(gpu,
                                batch[i],
                                expected_bf16(data[i], columns, ranges[i]),
                                name + "-batch-" + std::to_string(i),
                                ranges[i]);
            }
        }
        require(!gpu.failed() && gpu.resident_bytes() == owned, ErrorCode::numerical, "Batch workspace/output leaked");
        capture.groups.emplace_back(V::Object{{"name", V(name)},
                                              {"columns", json::number(uint64_t(columns))},
                                              {"input_SHA256", V(hash_bytes(std::as_bytes(std::span(f.input))))},
                                              {"sources", V(std::move(identities))}});
    }
    require(gpu.resident_bytes() == initial && !gpu.failed(), ErrorCode::numerical, "Group source budget leaked");
    cpu_preflight();
}

/** @brief 合成一项非零输入；其余码为正零，便于区分F32与BF16两种溢出来源。
 * @param code 唯一非零权重码。 @param bits 唯一输入原始位。 @return 合法16x256源。
 */
Fixture sparse(uint8_t code, uint32_t bits) {
    Fixture f;
    f.packed.assign(matrix_rows * 256, std::byte{0});
    f.scales.assign(f.packed.size() / 32, std::byte{127});
    f.input.assign(256, 0.0f);
    f.input[0] = std::bit_cast<float>(bits);
    for (uint32_t row = 0; row < matrix_rows; ++row) {
        f.packed[row * 256] = std::byte(code);
    }
    return f;
}

/** @brief 次正规及正常数ties：包括BF16正/负零和正/负最小非正规数；F32在设备不丢失。
 * @param normal_ties 是否使用正常数的偶/奇舍入边界。 @return 独立稀疏合成矩阵。
 */
Fixture rounding_edges(bool normal_ties) {
    auto f = sparse(0, normal_ties ? 0x3f808000u : 0x00008000u);
    f.input[32] = std::bit_cast<float>(normal_ties ? 0x3f818000u : 0x00018000u);
    for (uint32_t row = 0; row < matrix_rows; ++row) {
        f.packed[row * 256 + ((row / 4) % 2 ? 32 : 0)] = std::byte(56u + (row % 2 ? 128u : 0u));
        if (!normal_ties && (row % 4) >= 2) {
            auto& code = f.packed[row * 256 + ((row / 4) % 2 ? 32 : 0)];
            code = std::byte(std::to_integer<uint32_t>(code) + 8);
        }
    }
    return f;
}

/** @brief 检查拒绝结果及完整逻辑预算；不把无泄漏等同于没有GPU提交计数证明。
 * @tparam T API结果类型。 @param result 真实结果。 @param code 期望类别。
 * @param gpu 当前上下文。 @param before 原预算。 @param failed 期望健康状态。
 * @param name 唯一拒绝名。 @param capture 捕获器。
 */
template <class T>
void rejection(const Result<T>& result, ErrorCode code, gpu::MetalMatvec& gpu, uint64_t before, bool failed,
               const std::string& name, Capture& capture) {
    const bool matches =
        !result && result.error().code == code && gpu.failed() == failed && gpu.resident_bytes() == before;
    V record(
        V::Object{{"name", V(name)},
                  {"returned_error", V(!result)},
                  {"expected_error", V(std::string(error_name(code)))},
                  {"actual_error", V(result ? std::string("success") : std::string(error_name(result.error().code)))},
                  {"resident_before", json::number(before)},
                  {"resident_after", json::number(gpu.resident_bytes())},
                  {"backend_failed", V(gpu.failed())},
                  {"passed", V(matches)}});
    save_json(capture.root / (name + ".json"), record);
    capture.refusals.emplace_back(std::move(record));
    require(matches, ErrorCode::numerical, "Refusal error class/health/budget mismatch");
}

/** @brief 最后请求无效时，前两项不得提前发布；拒绝后必须可再次执行合法批次。
 * @param library 原离线库。 @param capture 捕获器。
 */
void preflight_refusals(const fs::path& library, Capture& capture) {
    auto gpu = take(gpu::MetalMatvec::create(library, uint64_t{16} << 20));
    auto foreign = take(gpu::MetalMatvec::create(library, uint64_t{16} << 20));
    const auto f = sparse(56, 0x3f800000u);
    {
        auto matrix = take(gpu.upload_mxfp8(f.packed, f.scales, matrix_rows, 256));
        auto other = take(foreign.upload_mxfp8(f.packed, f.scales, matrix_rows, 256));
        auto input = take(gpu.upload_vector(f.input)), foreign_input = take(foreign.upload_vector(f.input));
        gpu::MetalMxfp8Matrix empty;
        const std::array good{gpu::MetalMxfp8Projection{&matrix, ranges[0]},
                              gpu::MetalMxfp8Projection{&matrix, ranges[1]},
                              gpu::MetalMxfp8Projection{&matrix, ranges[2]}};
        const auto owned = gpu.resident_bytes();
        const auto trial = [&](const std::string& name, auto requests, ErrorCode code) {
            auto result = gpu.matmul_mxfp8_group(requests, input, tensor::Mxfp8Writeback::bf16_rounded_f32);
            rejection(result, code, gpu, owned, false, name, capture);
            auto retry = take(gpu.matmul_mxfp8_group(good, input, tensor::Mxfp8Writeback::bf16_rounded_f32));
            require(retry.size() == 3 && !gpu.failed(), ErrorCode::numerical, "Preflight refusal poisoned retry");
            for (size_t i = 0; i < retry.size(); ++i) {
                capture.compare(
                    gpu, retry[i], expected_bf16(f, 256, ranges[i]), name + "-retry-" + std::to_string(i), ranges[i]);
            }
        };
        auto bad = good;
        bad.back().range = {3, matrix_rows};
        trial("reject-late-bounds", bad, ErrorCode::bounds);
        bad = good;
        bad.back().matrix = &other;
        trial("reject-late-foreign", bad, ErrorCode::invalid_argument);
        bad.back().matrix = nullptr;
        trial("reject-late-null", bad, ErrorCode::invalid_argument);
        bad.back().matrix = &empty;
        trial("reject-late-empty-handle", bad, ErrorCode::invalid_argument);
        trial("reject-empty-batch", std::span<const gpu::MetalMxfp8Projection>{}, ErrorCode::invalid_argument);
        trial("reject-65-requests", std::vector<gpu::MetalMxfp8Projection>(65, good[0]), ErrorCode::invalid_argument);
        auto result = gpu.matmul_mxfp8_group(good, foreign_input, tensor::Mxfp8Writeback::bf16_rounded_f32);
        rejection(result, ErrorCode::invalid_argument, gpu, owned, false, "reject-foreign-input", capture);
        require(!foreign.failed(), ErrorCode::numerical, "Foreign owner was changed by refusal");
        auto final = take(gpu.matmul_mxfp8_group(good, input, tensor::Mxfp8Writeback::bf16_rounded_f32));
        for (size_t i = 0; i < final.size(); ++i) {
            capture.compare(
                gpu, final[i], expected_bf16(f, 256, ranges[i]), "foreign-input-retry-" + std::to_string(i), ranges[i]);
        }
    }
    require(!gpu.failed() && !foreign.failed() && gpu.resident_bytes() == 0 && foreign.resident_bytes() == 0,
            ErrorCode::numerical,
            "Preflight refusal retained owned buffers");
}

/** @brief 精确预算边界：新库每项rows*4+8，旧库分离原始/回写缓冲时rows*8+8。
 * @param library 可为新库或缺少原地入口的旧库。 @param capture 捕获器。
 */
void budget_refusals(const fs::path& library, Capture& capture) {
    const auto f = sparse(56, 0x3f800000u);
    auto capabilities = take(gpu::MetalMatvec::create(library, uint64_t{16} << 20));
    const uint64_t multiplier = capabilities.has_bf16_inplace_kernel() ? 4 : 8;
    constexpr uint64_t resident = 3 * (matrix_rows * 256 + matrix_rows * 256 / 32) + 256 * 4;
    const uint64_t workspace = (11 + 7 + 7) * multiplier + 3 * 8;
    for (bool enough : {false, true}) {
        auto gpu = take(gpu::MetalMatvec::create(library, resident + workspace - (enough ? 0 : 1)));
        {
            std::array<gpu::MetalMxfp8Matrix, 3> matrices;
            for (auto& matrix : matrices) {
                matrix = take(gpu.upload_mxfp8(f.packed, f.scales, matrix_rows, 256));
            }
            auto input = take(gpu.upload_vector(f.input));
            require(gpu.resident_bytes() == resident, ErrorCode::numerical, "Declared resident budget formula");
            std::array requests{gpu::MetalMxfp8Projection{&matrices[0], ranges[0]},
                                gpu::MetalMxfp8Projection{&matrices[1], ranges[1]},
                                gpu::MetalMxfp8Projection{&matrices[2], ranges[2]}};
            auto result = gpu.matmul_mxfp8_group(requests, input, tensor::Mxfp8Writeback::bf16_rounded_f32);
            if (!enough) {
                rejection(
                    result, ErrorCode::resource_limit, gpu, resident, false, "reject-total-budget-one-byte", capture);
                for (auto& request : requests) {
                    request.range = {0, 1};
                }
                auto retry = take(gpu.matmul_mxfp8_group(requests, input, tensor::Mxfp8Writeback::bf16_rounded_f32));
                for (size_t i = 0; i < retry.size(); ++i) {
                    capture.compare(gpu,
                                    retry[i],
                                    expected_bf16(f, 256, requests[i].range),
                                    "budget-small-retry-" + std::to_string(i),
                                    requests[i].range);
                }
            } else {
                auto outputs = take(std::move(result));
                require(outputs.size() == 3, ErrorCode::numerical, "Exact budget batch count");
                for (size_t i = 0; i < outputs.size(); ++i) {
                    capture.compare(gpu,
                                    outputs[i],
                                    expected_bf16(f, 256, ranges[i]),
                                    "exact-budget-" + std::to_string(i),
                                    ranges[i]);
                }
            }
        }
        require(!gpu.failed() && gpu.resident_bytes() == 0, ErrorCode::numerical, "Budget branch leaked source/output");
    }
}

/** @brief F32投影溢出与仅BF16回写溢出必须分别隔离；晚项失败不能发布前两项。
 * @param library 离线库。 @param bf16_only 是否F32仍有限。 @param batch 是否故障在第三请求。
 * @param capture 捕获器。
 */
void numerical_failure(const fs::path& library, bool bf16_only, bool batch, Capture& capture) {
    auto gpu = take(gpu::MetalMatvec::create(library, uint64_t{16} << 20));
    const auto bad = sparse(bf16_only ? 56 : 64, 0x7f7fffffu), good = sparse(1, 0x7f7fffffu);
    const float product = multiply(decode(bf16_only ? 56 : 64), bad.input[0]);
    require(std::isfinite(product) == bf16_only, ErrorCode::numerical, "CPU overflow stage classification");
    if (bf16_only) {
        bool refused = false;
        try {
            (void)bf16_reference(std::bit_cast<uint32_t>(product));
        }
        catch (const Failure& failure) {
            refused = failure.error.code == ErrorCode::numerical;
        }
        require(refused, ErrorCode::numerical, "CPU BF16 max-finite must overflow");
    }
    const auto name = std::string(bf16_only ? "BF16-overflow" : "F32-overflow") + (batch ? "-late-batch" : "-single");
    {
        auto healthy = take(gpu.upload_mxfp8(good.packed, good.scales, matrix_rows, 256));
        auto invalid = take(gpu.upload_mxfp8(bad.packed, bad.scales, matrix_rows, 256));
        auto input = take(gpu.upload_vector(bad.input));
        const auto before = gpu.resident_bytes();
        const std::array requests{gpu::MetalMxfp8Projection{&healthy, ranges[0]},
                                  gpu::MetalMxfp8Projection{&healthy, ranges[1]},
                                  gpu::MetalMxfp8Projection{&invalid, ranges[2]}};
        if (batch) {
            auto result = gpu.matmul_mxfp8_group(requests, input, tensor::Mxfp8Writeback::bf16_rounded_f32);
            rejection(result, ErrorCode::numerical, gpu, before, true, name, capture);
        } else {
            auto result = gpu.matmul_mxfp8(invalid, input, tensor::Mxfp8Writeback::bf16_rounded_f32, ranges[0]);
            rejection(result, ErrorCode::numerical, gpu, before, true, name, capture);
        }
        rejection(gpu.matmul_mxfp8(healthy, input, tensor::Mxfp8Writeback::bf16_rounded_f32),
                  ErrorCode::invalid_argument,
                  gpu,
                  before,
                  true,
                  name + "-isolated-single",
                  capture);
        rejection(gpu.matmul_mxfp8_group(requests, input, tensor::Mxfp8Writeback::bf16_rounded_f32),
                  ErrorCode::invalid_argument,
                  gpu,
                  before,
                  true,
                  name + "-isolated-batch",
                  capture);
    }
    require(gpu.resident_bytes() == 0 && gpu.failed(), ErrorCode::numerical, "Numerical fault output/source cleanup");
}

/** @brief 可选真实SDK小heap拒绝；只替换第5次公开buffer方法调用，真实返回nil后健康重试。
 * @param library 正常库。 @param driver 是否改用真实event status5分支。 @param capture 捕获器。
 * @note 两个选项必须由父显式串行运行；本文件编译不执行它们，绝不声明整机OOM。
 */
void sdk_control(const fs::path& library, bool driver, Capture& capture) {
    test::sdk_fault::Source source;
    auto gpu = take(gpu::MetalMatvec::create(library, uint64_t{16} << 20));
    const auto f = sparse(56, 0x3f800000u);
    {
        auto matrix = take(gpu.upload_mxfp8(f.packed, f.scales, matrix_rows, 256));
        auto input = take(gpu.upload_vector(f.input));
        const std::array requests{gpu::MetalMxfp8Projection{&matrix, ranges[0]},
                                  gpu::MetalMxfp8Projection{&matrix, ranges[1]},
                                  gpu::MetalMxfp8Projection{&matrix, ranges[2]}};
        {
            auto warm = take(gpu.matmul_mxfp8_group(requests, input, tensor::Mxfp8Writeback::bf16_rounded_f32));
        }
        const auto before = gpu.resident_bytes();
        if (driver) {
            test::sdk_fault::DriverTimeout timeout(source);
            auto result = [&] {
                // 只计本次故障API；SDK status5不得引发第二次公开命令请求。
                test::sdk_fault::CommandRequests commands;
                auto result = gpu.matmul_mxfp8_group(requests, input, tensor::Mxfp8Writeback::bf16_rounded_f32);
                capture.command_count("SDK-driver-batch-command-requests", commands.count(), 1);
                return result;
            }();
            timeout.finish();
            const auto report = timeout.report();
            save_json(capture.root / "sdk-driver.json", report);
            rejection(result, ErrorCode::io, gpu, before, true, "SDK-driver-batch", capture);
            require(report.at("wait_encoded").boolean() && !report.at("host_fallback_released").boolean() &&
                        report.at("status").u64() == 5 && report.at("code").u64() == 2 &&
                        report.at("domain").string() == "MTLCommandBufferErrorDomain",
                    ErrorCode::numerical,
                    "Controlled batch requires real driver status5/code2 without host fallback");
            rejection(gpu.matmul_mxfp8_group(requests, input, tensor::Mxfp8Writeback::bf16_rounded_f32),
                      ErrorCode::invalid_argument,
                      gpu,
                      before,
                      true,
                      "SDK-driver-isolated-batch",
                      capture);
        } else {
            {
                test::sdk_fault::HeapFailure refused(source, 5);
                auto result = [&] {
                    // 部分输出/状态分配失败须在任何公开命令请求之前返回。
                    test::sdk_fault::CommandRequests commands;
                    auto result = gpu.matmul_mxfp8_group(requests, input, tensor::Mxfp8Writeback::bf16_rounded_f32);
                    capture.command_count("SDK-heap-refusal-command-requests", commands.count(), 0);
                    return result;
                }();
                const auto report = refused.report();
                save_json(capture.root / "sdk-heap.json", report);
                rejection(
                    result, ErrorCode::resource_limit, gpu, before, false, "SDK-partial-batch-allocation", capture);
                require(report.at("calls").u64() == 5 && report.at("actual_heap_call").boolean() &&
                            report.at("SDK_returned_nil").boolean() && !report.at("options_mismatch").boolean(),
                        ErrorCode::numerical,
                        "Expected real bounded heap nil after earlier batch allocations");
            }
            auto retry = [&] {
                // 退出故障路由后的三个正常请求合成一次公开commandBuffer请求。
                test::sdk_fault::CommandRequests commands;
                auto result = gpu.matmul_mxfp8_group(requests, input, tensor::Mxfp8Writeback::bf16_rounded_f32);
                capture.command_count("SDK-healthy-retry-command-requests", commands.count(), 1);
                return take(std::move(result));
            }();
            for (size_t i = 0; i < retry.size(); ++i) {
                capture.compare(gpu,
                                retry[i],
                                expected_bf16(f, 256, ranges[i]),
                                "SDK-healthy-retry-" + std::to_string(i),
                                ranges[i]);
            }
        }
    }
    require(
        gpu.resident_bytes() == 0 && gpu.failed() == driver, ErrorCode::numerical, "SDK fault owned-resource cleanup");
    if (driver) {
        auto fresh = take(gpu::MetalMatvec::create(library, uint64_t{16} << 20));
        success_group(fresh, f, 256, "SDK-fresh-context", capture);
    }
}
} // namespace

/** @brief LIB NEW_OUTPUT [--sdk-resource-control|--sdk-driver-control]；help在SDK/运行库记录之前退出。
 * @param argc 参数数。 @param argv 正常生产库、新目录及可选手动真实故障模式。
 * @return 全部完整位/分类/健康/预算合同通过为0；不证明提交次数、模型数学或整机内存耗尽。
 */
int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--help") {
            std::println("ks_mxfp8_batch_tests LIB NEW_OUTPUT [--sdk-resource-control|--sdk-driver-control]");
            return 0;
        }
        const std::string_view mode = argc == 4 ? argv[3] : "regular";
        require((argc == 3 || argc == 4) &&
                    (mode == "regular" || mode == "--sdk-resource-control" || mode == "--sdk-driver-control"),
                ErrorCode::invalid_argument,
                "Expected LIB NEW_OUTPUT [--sdk-resource-control|--sdk-driver-control]");
        const auto library = fs::absolute(argv[1]);
        Capture capture{.root = fs::absolute(argv[2]),
                        .outputs = {},
                        .groups = {},
                        .refusals = {},
                        .command_requests = {},
                        .words = 0};
        cli_output::reserve_directory(capture.root);
        cpu_preflight();
        require(bf16_reference(0x3f808000u) == 0x3f800000u && bf16_reference(0x3f818000u) == 0x3f820000u &&
                    bf16_reference(0x80008000u) == 0x80000000u && bf16_reference(0x00010000u) == 0x00010000u,
                ErrorCode::numerical,
                "Independent BF16 RNE/tie/signed-zero preflight");
        test::gpu_runtime_identity(KS_EXPECTED_LLVM_ROOT);
        const auto identity = library_hash(library);
        auto gpu = take(gpu::MetalMatvec::create(library, uint64_t{16} << 20));
        if (mode == "regular") {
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
            for (size_t i = 0; i < cases.size(); ++i) {
                const auto f = fixture(cases[i], base_seed + uint32_t(i));
                check_mixed_replay_witness(cases[i], f, reference(f, cases[i].columns));
                success_group(gpu, f, cases[i].columns, cases[i].name, capture);
            }
            const auto edges = rounding_edges(false);
            const auto bits = expected_bf16(edges, 256, ranges[0]);
            for (uint32_t required : {0u, 0x80000000u, 0x00010000u, 0x80010000u}) {
                require(std::ranges::find(bits, required) != bits.end(),
                        ErrorCode::numerical,
                        "BF16 edge fixture coverage");
            }
            success_group(gpu, edges, 256, "signed-zero-subnormal-ties", capture);
            success_group(gpu, rounding_edges(true), 256, "normal-even-odd-ties", capture);
            preflight_refusals(library, capture);
            budget_refusals(library, capture);
            for (bool bf16_only : {false, true}) {
                for (bool batch : {false, true}) {
                    numerical_failure(library, bf16_only, batch, capture);
                }
            }
        } else {
            sdk_control(library, mode == "--sdk-driver-control", capture);
        }
        cpu_preflight();
        require(!gpu.failed() && gpu.resident_bytes() == 0 && library_hash(library) == identity,
                ErrorCode::numerical,
                "Main context/library identity changed");
        const V report(
            V::Object{{"schema", V(std::string("mxfp8-batch-v1"))},
                      {"mode", V(std::string(mode))},
                      {"passed", V(true)},
                      {"library_SHA256", V(identity)},
                      {"bf16_inplace_available", V(gpu.has_bf16_inplace_kernel())},
                      {"CPU_reference", V(std::string("volatile F32 old SIMD32 DAG; independent integer BF16 RNE"))},
                      {"checked_words", json::number(capture.words)},
                      {"groups", V(std::move(capture.groups))},
                      {"outputs", V(std::move(capture.outputs))},
                      {"refusals", V(std::move(capture.refusals))},
                      {"public_commandBuffer_observations", V(std::move(capture.command_requests))},
                      {"SDK_submission_count_independently_verified", V(false)},
                      {"model_weights_used", V(false)},
                      {"whole_model_acceptance", V(false)},
                      {"device_wide_memory_exhausted", V(false)},
                      {"performance_acceptance", V(false)}});
        cli_output::publish_manifest(capture.root, json::dump(report) + "\n");
        std::println(
            "PASS fused MXFP8/BF16 {}: {} complete output words; no full-model/performance claim", mode, capture.words);
        return 0;
    }
    catch (const std::exception& failure) {
        std::println(stderr, "{}", failure.what());
        return 1;
    }
}
