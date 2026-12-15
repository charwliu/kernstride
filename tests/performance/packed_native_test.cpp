/** @file
 * @brief 原生packed四入口的独立SDK数值、充分域和原始错误位测试。
 * @details CPU模式不创建设备；真实GPU显式使用NEW_LIB OLD_LIB NEW_OUT。原生单独终态后另command回退，
 * 再用新资源验证同command双encoder的tracked依赖。完整输入、逐行domain、输出及guard全部保存。
 * CPU参考按标量整数分组与显式F32舍入计算，正常量化夹具另与公共CPU packed参考交叉核对。
 */
#define NS_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#include <Metal/Metal.hpp>
#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <print>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#include "../runtime_provider.hpp"
#include "kernstride/activation_quant.hpp"

namespace {
namespace fs = std::filesystem;         ///< 只创建新的小型capture。
using Bytes = std::vector<std::byte>;   ///< 原始小端量化字节。
constexpr uint32_t poison = 0x5b1ea5ed; ///< 输出与guard原始位哨兵。
constexpr uint32_t unset = 0xdeadbeef;  ///< native必须覆盖的domain哨兵。
constexpr size_t pad = 64;              ///< 每个SDK输入输出前后独立保护区。
constexpr auto options = MTL::ResourceStorageModeShared | MTL::ResourceHazardTrackingModeTracked;
constexpr std::array<const char*, 4> names{"engine_quantized_packed_native32_msl400_v1",
                                           "engine_quantized_packed_exact_fallback32_msl400_v1",
                                           "engine_quantized_expert_native32_msl400_v1",
                                           "engine_quantized_expert_exact_fallback32_msl400_v1"};

/** @brief 冻结32字节普通参数ABI。 */
struct QuantizedParams {
    uint32_t rows = 3, blocks = 1, first = 1, type = 0; ///< 行区间、块数和格式编号。
    std::array<uint32_t, 4> reserved{};                 ///< 保留零。
};
/** @brief 冻结48字节专家参数ABI；ids位于buffer6。 */
struct ExpertParams {
    QuantizedParams projection;                                  ///< 原普通投影参数。
    uint32_t selected = 0, count = 2, experts = 3, reserved = 0; ///< 设备列表范围。
};
static_assert(sizeof(QuantizedParams) == 32 && sizeof(ExpertParams) == 48);
static_assert(offsetof(QuantizedParams, type) == 12 && offsetof(ExpertParams, selected) == 32);
static_assert(alignof(ExpertParams) == 4 && std::endian::native == std::endian::little);

/** @brief Release也执行的断言。 @param ok 条件。 @param why 诊断。 */
void check(bool ok, std::string_view why) {
    if (!ok) {
        throw std::runtime_error(std::string(why));
    }
}
/** @brief 提取CPU公共参考结果。 @tparam T 成功类型。 @param r 返回值。 @return 成功值。 */
template <class T>
T take(engine::Result<T> r) {
    if (!r) {
        throw std::runtime_error(r.error().message);
    }
    return std::move(*r);
}
/** @brief 写任意平凡位模式，不使用未对齐成员调用。 @tparam T 位类型。 @param b 目标。 @param at 偏移。 @param x 值。 */
template <class T>
void put(Bytes& b, size_t at, T x) {
    check(at <= b.size() && sizeof(T) <= b.size() - at, "CPU write bounds");
    std::memcpy(b.data() + at, &x, sizeof(x));
}
/** @brief 读取平凡位模式。 @tparam T 类型。 @param b 数据。 @param at 偏移。 @return 原始值。 */
template <class T>
T get(std::span<const std::byte> b, size_t at) {
    check(at <= b.size() && sizeof(T) <= b.size() - at, "CPU read bounds");
    T x;
    std::memcpy(&x, b.data() + at, sizeof(x));
    return x;
}
/** @brief 权重块字节数。 @param type ABI格式。 @return 完整块字节数。 */
size_t stride(uint32_t type) {
    return std::array<size_t, 4>{34, 144, 176, 210}.at(type);
}
/** @brief ABI编号对应CPU枚举。 @param type 格式。 @return CPU格式。 */
engine::DType dtype(uint32_t type) {
    return std::array{engine::DType::q8_0, engine::DType::q4_k, engine::DType::q5_k, engine::DType::q6_k}.at(type);
}
/** @brief F16尺度字节偏移。 @param type 格式。 @return 偏移。 */
size_t scale_at(uint32_t type) {
    return type == 3 ? 208 : 0;
}
/** @brief 标量解出K分组尺度/最小值；不导入shader或GPU公式。 @param b 完整权重块。 @param g 32元素分组。 @return
 * 整数尺度和最小值。 */
std::pair<int, int> scale_min(std::span<const std::byte> b, size_t g) {
    const auto u = [&](size_t i) { return get<uint8_t>(b, i); };
    if (g < 4) {
        return {u(4 + g) & 63, u(8 + g) & 63};
    }
    return {(u(8 + g) & 15) + ((u(g) >> 6) * 16), (u(8 + g) >> 4) + ((u(4 + g) >> 6) * 16)};
}
/** @brief 独立rawCPU参考；Q6先舍入乘积再相加，禁止隐式收缩。
 * @param type 格式。 @param w 单行权重。 @param a 原始激活。 @param blocks 块数。
 * @param fused_q6 只用于证明固定反例能区分错误融合。 @return F32原始位。
 */
uint32_t reference(uint32_t type, std::span<const std::byte> w, std::span<const std::byte> a, size_t blocks,
                   bool fused_q6 = false) {
    float result = 0;
    for (size_t block = 0; block < blocks; ++block) {
        auto b = w.subspan(block * stride(type), stride(type));
        auto x = a.subspan(block * (type == 0 ? 34 : 292), type == 0 ? 34 : 292);
        const float d = engine::cpu::f16_to_f32(get<uint16_t>(b, scale_at(type)));
        check(std::isfinite(d), "Reference does not decode nonfinite weights");
        if (type == 0) {
            const float ad = engine::cpu::f16_to_f32(get<uint16_t>(x, 0));
            check(std::isfinite(ad), "Reference nonfinite Q8 activation");
            int sum = 0;
            for (size_t j = 0; j < 32; ++j) {
                sum += int(get<int8_t>(b, 2 + j)) * int(get<int8_t>(x, 2 + j));
            }
            const float scale = d * ad;
            result = std::fma(float(sum), scale, result);
        } else {
            const float ad = get<float>(x, 0), scale = d * ad;
            check(std::isfinite(ad), "Reference nonfinite K activation");
            if (type == 3) {
                int sum = 0;
                // 按256个逻辑列逐项解码；与GPU的32路整数归约实现独立。
                for (size_t k = 0; k < 256; ++k) {
                    const auto half = k / 128, q = k % 128 / 32, j = k % 32;
                    const auto low = get<uint8_t>(b, half * 64 + (q % 2) * 32 + j);
                    const auto high = get<uint8_t>(b, 128 + half * 32 + j);
                    const int code = int((low >> (q / 2 * 4) & 15) + ((high >> (q * 2) & 3) * 16)) - 32;
                    sum += code * int(get<int8_t>(b, 192 + k / 16)) * int(get<int8_t>(x, 4 + k));
                }
                if (fused_q6) {
                    result = std::fma(scale, float(sum), result);
                } else {
                    const float product = scale * float(sum);
                    result = result + product;
                }
            } else {
                const float dm = engine::cpu::f16_to_f32(get<uint16_t>(b, 2)) * ad;
                check(std::isfinite(engine::cpu::f16_to_f32(get<uint16_t>(b, 2))), "Reference nonfinite dmin");
                int minimum = 0;
                for (size_t pair = 0; pair < 4; ++pair) {
                    int sum = 0;
                    for (size_t h = 0; h < 2; ++h) {
                        const auto g = 2 * pair + h;
                        const auto [s, m] = scale_min(b, g);
                        for (size_t j = 0; j < 32; ++j) {
                            unsigned code = get<uint8_t>(b, (type == 1 ? 16 : 48) + pair * 32 + j) >> (h * 4) & 15;
                            if (type == 2) {
                                code += ((get<uint8_t>(b, 16 + j) >> g) & 1) * 16;
                            }
                            sum += int(code) * s * int(get<int8_t>(x, 4 + g * 32 + j));
                        }
                        minimum += m * (int(get<int16_t>(x, 260 + g * 4)) + int(get<int16_t>(x, 262 + g * 4)));
                    }
                    result = std::fma(scale, float(sum), result);
                }
                result = std::fma(-dm, float(minimum), result);
            }
        }
    }
    check(std::isfinite(result), "Reference finite output");
    return std::bit_cast<uint32_t>(result);
}
/** @brief 一例固定输入与显式域/错误预期。 */
struct Case {
    std::string name;                                                           ///< 稳定ASCII标识。
    bool expert = false, only_fallback = false;                                 ///< 使用哪组真实SDK入口。
    ExpertParams p;                                                             ///< 冻结完整参数。
    uint32_t rows = 3, grid_extra = 1, threads = 32, status = 0;                ///< 分配行数及越界组guard。
    uint32_t native_status = 0, final_status = 0;                               ///< 独立固定原数值错误预期。
    Bytes weights, activation;                                                  ///< 原始权重和激活，始终完整保存。
    std::vector<uint32_t> ids{2, 0}, domain{0, 0, 0}, expected, initial_domain; ///< 路由、域与完整输出预期。
};
/** @brief 当前被选中的权重首行，普通区间故意非零。 @param c 用例。 @return 首行。 */
size_t first_row(const Case& c) {
    return c.expert ? size_t(c.ids.at(c.p.selected)) * c.p.projection.rows : c.p.projection.first;
}
/** @brief 独立参考完整输出，不接受非有限raw尺度。 @param c 有效用例。 */
void expect(Case& c) {
    c.expected.clear();
    for (size_t row = 0; row < c.rows; ++row) {
        const auto offset = (first_row(c) + row) * c.p.projection.blocks * stride(c.p.projection.type);
        c.expected.push_back(
            reference(c.p.projection.type,
                      std::span(c.weights).subspan(offset, c.p.projection.blocks * stride(c.p.projection.type)),
                      c.activation,
                      c.p.projection.blocks));
    }
}
/** @brief 构造可与公共CPU packed参考交叉核对的确定性量化夹具。
 * @param type 格式。 @param blocks 块数。 @param expert 是否专家入口。 @return 完整小夹具。
 */
Case make(uint32_t type, uint32_t blocks, bool expert) {
    Case c;
    c.expert = expert;
    c.p.projection.type = type;
    c.p.projection.blocks = blocks;
    c.name = std::format("{}-t{}-b{}", expert ? "expert" : "ordinary", type, blocks);
    const size_t columns = size_t(blocks) * (type == 0 ? 32 : 256), stored_rows = 9;
    c.weights.resize(stored_rows * blocks * stride(type));
    uint32_t random = 1793;
    for (auto& b : c.weights) {
        random = random * 1664525u + 1013904223u;
        b = std::byte(random >> 24);
    }
    for (size_t i = 0; i < stored_rows * blocks; ++i) {
        put(c.weights, i * stride(type) + scale_at(type), uint16_t(i % 2 ? 0xb400 : 0x3800));
        if (type == 1 || type == 2) {
            put(c.weights, i * stride(type) + 2, uint16_t(0x3000));
        }
    }
    std::vector<float> input(columns);
    for (size_t i = 0; i < columns; ++i) {
        input[i] = float(int(i * 17 % 255) - 127) / 32;
    }
    if (type == 0) {
        const auto a = take(engine::cpu::quantize_activation_q8_0(input));
        c.activation.resize(blocks * 34);
        for (size_t b = 0; b < blocks; ++b) {
            put(c.activation, b * 34, a[b].scale);
            std::memcpy(c.activation.data() + b * 34 + 2, a[b].codes.data(), 32);
        }
    } else {
        const auto a = take(engine::cpu::quantize_activation_q8_k(input));
        c.activation.resize(blocks * 292);
        for (size_t b = 0; b < blocks; ++b) {
            put(c.activation, b * 292, a[b].scale);
            std::memcpy(c.activation.data() + b * 292 + 4, a[b].codes.data(), 256);
            std::memcpy(c.activation.data() + b * 292 + 260, a[b].sums.data(), 32);
        }
    }
    c.domain.assign(c.rows, blocks <= 256 ? 0 : 1);
    expect(c);
    const auto selected =
        std::span(c.weights).subspan(first_row(c) * blocks * stride(type), c.rows * blocks * stride(type));
    const auto public_ref =
        take(engine::cpu::matvec_q8(dtype(type), selected, c.rows, columns, input, engine::cpu::Q8Reduction::packed));
    for (size_t row = 0; row < c.rows; ++row) {
        check(c.expected[row] == std::bit_cast<uint32_t>(public_ref[row]),
              "Raw scalar/public packed CPU references differ");
    }
    return c;
}
/** @brief 修改所有或末块激活尺度；raw sums保持原位，因此也覆盖非量化器生成的合法ABI输入。
 * @param c 用例。 @param bits 原始尺度位。 @param last 是否仅改末块。
 */
void activation_scale(Case& c, uint32_t bits, bool last = false) {
    const auto type = c.p.projection.type;
    for (size_t b = last ? c.p.projection.blocks - 1 : 0; b < c.p.projection.blocks; ++b) {
        if (type == 0) {
            put(c.activation, b * 34, uint16_t(bits));
        } else {
            put(c.activation, b * 292, bits);
        }
    }
}
/** @brief 设置所有已选行权重尺度。 @param c 用例。 @param bits F16原始位。 @param secondary dmin。 @param last
 * 只改末块。 */
void weight_scale(Case& c, uint16_t bits, bool secondary = false, bool last = false) {
    const auto type = c.p.projection.type, blocks = c.p.projection.blocks;
    for (size_t row = 0; row < c.rows; ++row) {
        for (size_t b = last ? blocks - 1 : 0; b < blocks; ++b) {
            put(c.weights, ((first_row(c) + row) * blocks + b) * stride(type) + (secondary ? 2 : scale_at(type)), bits);
        }
    }
}
/** @brief 构造固定Q6非融合反例；两块sum=3，尺度为-1和1+2^-23。 @param expert 入口。 @return 固定夹具。 */
Case q6_counter(bool expert) {
    auto c = make(3, 2, expert);
    c.name += "-nonfused-counterexample";
    std::ranges::fill(c.weights, std::byte{0});
    std::ranges::fill(c.activation, std::byte{0});
    for (size_t row = 0; row < 9; ++row) {
        for (size_t b = 0; b < 2; ++b) {
            const size_t base = (row * 2 + b) * 210;
            std::fill_n(c.weights.begin() + base + 128, 64, std::byte{0xaa}); // Q6所有逻辑码默认32，即解码零。
            put(c.weights, base, uint8_t(3));
            put(c.weights, base + 192, int8_t(1));
            put(c.weights, base + 208, uint16_t(0x3c00));
        }
    }
    for (size_t b = 0; b < 2; ++b) {
        put(c.activation, b * 292, b ? uint32_t(0x3f800001) : uint32_t(0xbf800000));
        put(c.activation, b * 292 + 4, int8_t(1));
        put(c.activation, b * 292 + 260, int16_t(1));
    }
    expect(c);
    for (auto bits : c.expected) {
        check(bits == 0x35000000, "Fixed Q6 separated result must be 2^-21");
    }
    const auto offset = first_row(c) * 420;
    check(reference(3, std::span(c.weights).subspan(offset, 420), c.activation, 2, true) == 0x34c00000,
          "Fixed wrong-fused Q6 result must be 3*2^-23");
    return c;
}
/** @brief 固定Q5保守上界反例；raw short sums与codes故意不一致，ABI允许。
 * @param expert 入口。 @return 超过2^114且仍在native充分域的夹具。
 */
Case q5_large(bool expert) {
    auto c = make(2, 256, expert);
    c.name += "-raw-sums-large-bound";
    std::ranges::fill(c.weights, std::byte{0xff});
    weight_scale(c, 0x7bff);
    weight_scale(c, 0x7bff, true);
    for (size_t b = 0; b < 256; ++b) {
        put(c.activation, b * 292, uint32_t(0x5f400000));
        for (size_t j = 0; j < 256; ++j) {
            put(c.activation, b * 292 + 4 + j, int8_t(127));
        }
        for (size_t j = 0; j < 16; ++j) {
            put(c.activation, b * 292 + 260 + 2 * j, int16_t(-32768));
        }
    }
    expect(c);
    check(double(std::bit_cast<float>(c.expected[0])) > 1.07815 * std::ldexp(1.0, 114),
          "Q5 larger-bound counterexample");
    check(double(std::bit_cast<float>(c.expected[0])) < std::ldexp(1.0, 115), "Q5 conservative bound");
    return c;
}
/** @brief 有界完整用例集；预期由调用点固定，不根据GPU输出推导。 @return 全部用例。 */
std::vector<Case> cases() {
    std::vector<Case> suite;
    for (bool expert : {false, true}) {
        for (uint32_t type = 0; type < 4; ++type) {
            for (uint32_t blocks : {1u, 31u, 32u, 33u, 255u, 256u, 257u}) {
                suite.push_back(make(type, blocks, expert));
            }
            for (uint16_t half :
                 {uint16_t(0), uint16_t(0x8000), uint16_t(1), uint16_t(0x03ff), uint16_t(0x7bff), uint16_t(0xfbff)}) {
                auto c = make(type, 1, expert);
                c.name += std::format("-half-{:04x}", half);
                weight_scale(c, half);
                if (type == 1 || type == 2) {
                    weight_scale(c, half, true);
                }
                if (type == 0) {
                    activation_scale(c, half);
                }
                expect(c);
                suite.push_back(std::move(c));
            }
            {
                auto c = make(type, 1, expert);
                c.name += "-mixed-row-nonfinite";
                put(c.weights, (first_row(c) + 1) * stride(type) + scale_at(type), uint16_t(0x7c00));
                c.domain = {0, 1, 0};
                c.expected[1] = poison;
                c.final_status = 1;
                suite.push_back(std::move(c));
            }
            if (type != 0) {
                for (uint32_t bits : {0x1f800000u,
                                      0x20000000u,
                                      0x5f000000u,
                                      0x5f800000u,
                                      0x00000001u,
                                      0x80000001u,
                                      0u,
                                      0x80000000u,
                                      0xa0000000u,
                                      0xdf000000u}) {
                    auto c = make(type, 1, expert);
                    c.name += std::format("-K-scale-{:08x}", bits);
                    activation_scale(c, bits);
                    c.domain.assign(c.rows,
                                    ((bits & 0x7fffffff) == 0 || bits == 0x20000000u || bits == 0x5f000000u ||
                                     bits == 0xa0000000u || bits == 0xdf000000u)
                                        ? 0
                                        : 1);
                    expect(c);
                    suite.push_back(std::move(c));
                }
                auto c = make(type, 33, expert);
                c.name += "-last-block-unsafe";
                activation_scale(c, 0x1f800000, true);
                c.domain.assign(c.rows, 1);
                expect(c);
                suite.push_back(std::move(c));
            }
            for (uint16_t bits : {uint16_t(0x7c00), uint16_t(0xfc00), uint16_t(0x7e01)}) {
                for (uint32_t field = 0; field < ((type == 1 || type == 2) ? 3u : 2u); ++field) {
                    auto c = make(type, 33, expert);
                    c.name += std::format("-raw-nonfinite-{:04x}-field{}", bits, field);
                    if (field == 1) {
                        activation_scale(c,
                                         type == 0 ? uint32_t(bits)
                                                   : (bits == 0x7e01   ? 0x7fc00001u
                                                      : bits == 0xfc00 ? 0xff800000u
                                                                       : 0x7f800000u),
                                         true);
                    } else {
                        weight_scale(c, bits, field == 2, true);
                    }
                    c.domain.assign(c.rows, 1);
                    c.expected.assign(c.rows, poison);
                    c.final_status = 1;
                    suite.push_back(std::move(c));
                }
            }
            for (uint32_t status : {1u, 2u, 4u, 0x80000000u, 0xffffffffu}) {
                auto c = make(type, 1, expert);
                c.name += std::format("-prior-status-{:08x}", status);
                c.status = c.native_status = c.final_status = status;
                c.weights.resize(1);
                c.activation.resize(1);
                c.ids.resize(1);
                c.expected.assign(c.rows, poison); // 不提供足够推理字节；Shader Validation能检查错误访问。
                suite.push_back(std::move(c));
            }
        }
        suite.push_back(q6_counter(expert));
        suite.push_back(q5_large(expert));
        auto subnormal = make(3, 1, expert);
        subnormal.name += "-exact-F32-subnormal-one";
        std::ranges::fill(subnormal.weights, std::byte{0});
        std::ranges::fill(subnormal.activation, std::byte{0});
        for (size_t row = 0; row < 9; ++row) {
            const auto base = row * 210;
            std::fill_n(subnormal.weights.begin() + base + 128, 64, std::byte{0xaa});
            put(subnormal.weights, base, uint8_t(1));
            put(subnormal.weights, base + 192, int8_t(1));
            put(subnormal.weights, base + 208, uint16_t(0x3c00));
        }
        put(subnormal.activation, 0, uint32_t(1));
        put(subnormal.activation, 4, int8_t(1));
        put(subnormal.activation, 260, int16_t(1));
        subnormal.domain.assign(3, 1);
        expect(subnormal);
        check(subnormal.expected == std::vector<uint32_t>(3, 1), "Smallest subnormal retained by exact fallback");
        suite.push_back(std::move(subnormal));
        for (uint32_t threads : {16u, 64u}) {
            auto c = make(0, 1, expert);
            c.name += std::format("-wrong-geometry-{}", threads);
            c.threads = threads;
            c.native_status = c.final_status = 1;
            c.weights.resize(1);
            c.activation.resize(1);
            c.ids.resize(1);
            c.expected.assign(c.rows, poison);
            suite.push_back(std::move(c));
        }
        for (uint32_t bad = 0; bad < 2; ++bad) {
            auto c = make(0, 1, expert);
            c.name += std::format("-bad-native-params{}", bad);
            if (bad == 0) {
                c.p.projection.blocks = 0;
            } else {
                c.p.projection.type = 4;
            }
            c.native_status = c.final_status = 1;
            c.weights.resize(1);
            c.activation.resize(1);
            c.ids.resize(1);
            c.expected.assign(c.rows, poison);
            suite.push_back(std::move(c));
        }
        for (uint32_t mode : {0u, 1u, 2u}) {
            auto c = make(0, 1, expert);
            c.name += std::format("-standalone-fallback-domain{}", mode == 2 ? 9u : mode);
            c.only_fallback = true;
            c.initial_domain.assign(c.rows, mode == 2 ? 9 : mode);
            c.domain = c.initial_domain;
            if (mode != 1) {
                c.weights.resize(1);
                c.activation.resize(1);
                c.expected.assign(c.rows, poison);
                c.final_status = mode == 2 ? 1 : 0;
            }
            suite.push_back(std::move(c));
        }
        {
            auto c = make(0, 1, expert);
            c.name += "-standalone-fallback-mixed-domains";
            c.only_fallback = true;
            c.initial_domain = c.domain = {0, 1, 0};
            c.expected[0] = c.expected[2] = poison;
            suite.push_back(std::move(c));
        }
    }
    for (uint32_t bad = 0; bad < 5; ++bad) {
        auto c = make(0, 1, true);
        c.name += std::format("-expert-bounds{}", bad);
        if (bad == 0) {
            c.ids[0] = 3;
        }
        if (bad == 1) {
            c.p.selected = c.p.count;
        }
        if (bad == 2) {
            c.p.count = 0;
        }
        if (bad == 3) {
            c.p.experts = 257;
        }
        if (bad == 4) {
            c.p.projection.rows = 0x80000000;
            c.rows = 1;
            c.grid_extra = 0;
        }
        c.weights.resize(1);
        c.activation.resize(1);
        c.native_status = c.final_status = 4;
        c.domain.assign(c.rows, 0);
        c.expected.assign(c.rows, poison);
        auto fallback = c;
        fallback.name += "-standalone-fallback";
        fallback.only_fallback = true;
        fallback.domain.assign(c.rows, 1);
        fallback.initial_domain = fallback.domain;
        suite.push_back(std::move(c));
        suite.push_back(std::move(fallback));
    }
    return suite;
}
/** @brief 小CPU自测：公共参考交叉验证、固定反例和域外次正规结果。 @return 夹具总数。 */
size_t cpu_self_test() {
    check(std::fegetround() == FE_TONEAREST, "CPU reference requires nearest-even");
    const auto suite = cases();
    std::vector<std::string> unique;
    for (const auto& c : suite) {
        check(c.domain.size() == c.rows && c.expected.size() == c.rows, "Expected arrays complete");
        check(std::ranges::find(unique, c.name) == unique.end(), "Unique case name");
        unique.push_back(c.name);
    }
    return suite.size();
}
/** @brief 安全JSON字符串；保留SDK说明内嵌控制字节。 @param s 原字节。 @return JSON值。 */
std::string json(std::string_view s) {
    std::string out = "\"";
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') {
            out += '\\';
            out += char(c);
        } else if (c < 32) {
            out += std::format("\\u{:04x}", c);
        } else {
            out += char(c);
        }
    }
    return out + '"';
}
/** @brief 保存完整字节。 @param path 新路径。 @param bytes 数据。 */
void save(const fs::path& path, std::span<const std::byte> bytes) {
    std::ofstream f(path, std::ios::binary);
    f.exceptions(std::ios::failbit | std::ios::badbit);
    f.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
    f.close();
}
/** @brief 保存SDK原始NSError内容。 @param e SDK对象或nil。 @return 严格JSON。 */
std::string sdk_error(NS::Error* e) {
    if (!e) {
        return "null";
    }
    return std::format("{{\"domain\":{},\"code\":{},\"description\":{}}}",
                       json(e->domain() ? e->domain()->utf8String() : ""),
                       int64_t(e->code()),
                       json(e->localizedDescription() ? e->localizedDescription()->utf8String() : ""));
}
/** @brief 带完整前后guard的真实共享tracked资源。 */
struct Buffer {
    NS::SharedPtr<MTL::Buffer> value; ///< 原SDK对象保持到真实终态之后。
    Bytes initial;                    ///< 完整初始字节，不以指针别名保存。
    size_t size;                      ///< 有效数据字节。
    /** @brief 分配并完整初始化。 @param d SDK设备。 @param bytes 有效输入。 */
    Buffer(MTL::Device* d, std::span<const std::byte> bytes) : initial(bytes.size() + 2 * pad), size(bytes.size()) {
        check(!bytes.empty(), "Empty SDK payload is forbidden");
        for (size_t i = 0; i < initial.size(); ++i) {
            initial[i] = std::byte((i * 37 + 19) & 255);
        }
        std::memcpy(initial.data() + pad, bytes.data(), bytes.size());
        value = NS::TransferPtr(d->newBuffer(initial.data(), initial.size(), options));
        check(bool(value), "Real SDK buffer creation nil");
        check(value->storageMode() == MTL::StorageModeShared &&
                  value->hazardTrackingMode() == MTL::HazardTrackingModeTracked,
              "Actual shared/tracked storage required");
    }
    /** @brief 当前完整资源字节。 @return 借用视图。 */
    std::span<const std::byte> raw() const {
        return {static_cast<const std::byte*>(value->contents()), initial.size()};
    }
    /** @brief 检查输入完整不变或仅保护区不变。 @param input 是否只读输入。 */
    void guard(bool input) const {
        const auto r = raw();
        check(std::equal(r.begin(), r.begin() + pad, initial.begin()) &&
                  std::equal(r.end() - pad, r.end(), initial.end() - pad),
              "Complete SDK buffer redzones changed");
        if (input) {
            check(std::equal(r.begin(), r.end(), initial.begin()), "Read-only input bytes changed");
        }
    }
    /** @brief 取有效区U32字。 @param i 下标。 @return 当前字。 */
    uint32_t word(size_t i) const {
        check(i * 4 < size, "Output word bound");
        return get<uint32_t>(raw(), pad + i * 4);
    }
};
/** @brief 构造一组重复U32初始字节。 @param n 数量。 @param x 原始位。 @return 字节。 */
Bytes words(size_t n, uint32_t x) {
    Bytes b(n * 4);
    for (size_t i = 0; i < n; ++i) {
        put(b, i * 4, x);
    }
    return b;
}
/** @brief 每次同command路径使用新资源，避免第一次执行改写掩盖错误。 */
struct Resources {
    Buffer weights, activation, output, status, domain, ids; ///< 持有所有真实资源。
    /** @brief 完整初始化。 @param d 设备。 @param c 固定用例。 */
    Resources(MTL::Device* d, const Case& c) :
        weights(d, c.weights), activation(d, c.activation), output(d, words(c.rows, poison)),
        status(d, words(1, c.status)), domain(d, c.only_fallback ? std::as_bytes(std::span(c.initial_domain))
                                                                 : std::span<const std::byte>(words(c.rows, unset))),
        ids(d, std::as_bytes(std::span(c.ids))) {
    }
    /** @brief 完整输入及所有保护区检查。 */
    void guards() const {
        weights.guard(true);
        activation.guard(true);
        ids.guard(true);
        output.guard(false);
        status.guard(false);
        domain.guard(false);
    }
};
/** @brief 真正创建SDK函数和管线，不合成对象或状态。 @param d 设备。 @param l 新库。 @param name 冻结名称。 @return
 * SDK管线。 */
NS::SharedPtr<MTL::ComputePipelineState> pipeline(MTL::Device* d, MTL::Library* l, const char* name) {
    auto f = NS::TransferPtr(l->newFunction(NS::String::string(name, NS::UTF8StringEncoding)));
    check(bool(f), std::string("Missing actual function ") + name);
    NS::Error* e = nullptr;
    auto p = NS::TransferPtr(d->newComputePipelineState(f.get(), &e));
    check(bool(p) && !e, std::string("Actual pipeline creation: ") + sdk_error(e));
    check(p->threadExecutionWidth() == 32 && p->maxTotalThreadsPerThreadgroup() >= 64, "Actual SIMD width/capacity");
    return p;
}
/** @brief 在同一个真实command添加一个encoder；仅靠tracked资源依赖。
 * @param command SDK命令。 @param pipeline 管线。 @param r 所有资源。 @param c 固定参数。
 */
void encode(MTL::CommandBuffer* command, MTL::ComputePipelineState* pipeline, Resources& r, const Case& c) {
    auto* e = command->computeCommandEncoder();
    check(e != nullptr, "Actual compute encoder nil");
    e->setComputePipelineState(pipeline);
    e->setBuffer(r.weights.value.get(), pad, 0);
    e->setBuffer(r.activation.value.get(), pad, 1);
    e->setBuffer(r.output.value.get(), pad, 2);
    e->setBuffer(r.status.value.get(), pad, 3);
    e->setBytes(&c.p, c.expert ? sizeof(ExpertParams) : sizeof(QuantizedParams), 4);
    e->setBuffer(r.domain.value.get(), pad, 5);
    if (c.expert) {
        e->setBuffer(r.ids.value.get(), pad, 6);
    }
    e->dispatchThreadgroups(MTL::Size(c.rows + c.grid_extra, 1, 1), MTL::Size(c.threads, 1, 1));
    e->endEncoding();
}
/** @brief 保存实际终态和所有输出字节，随后按独立固定预期检查。
 * @param command 已提交命令。 @param r 资源。 @param c 用例。 @param phase native/fallback/together。
 * @param dir 用例目录。 @param native_only 是否为原生单独终态。
 */
void terminal(MTL::CommandBuffer* command, const Resources& r, const Case& c, std::string_view phase,
              const fs::path& dir, bool native_only) {
    command->waitUntilCompleted();
    const auto actual = command->status();
    const auto error = sdk_error(command->error());
    const auto prefix = std::string(phase);
    save(dir / (prefix + "-output-guard.u32"), r.output.raw());
    save(dir / (prefix + "-domain-guard.u32"), r.domain.raw());
    save(dir / (prefix + "-status-guard.u32"), r.status.raw());
    std::ofstream f(dir / (prefix + "-terminal.json"));
    f << std::format("{{\"actual_SDK_status\":{},\"error\":{},\"retained_references\":{},\"encoders\":{},\"commits\":1,"
                     "\"CPU_waits\":1}}\n",
                     uint64_t(actual),
                     error,
                     command->retainedReferences() ? "true" : "false",
                     phase == "together" ? 2 : 1);
    f.close();
    check(bool(f), "Save actual terminal");
    check(actual == MTL::CommandBufferStatusCompleted && !command->error(),
          "SDK command failed; inspect saved actual error");
    r.guards();
    check(r.status.word(0) == (native_only ? c.native_status : c.final_status),
          std::format("{} {} complete status bits", c.name, phase));
    for (size_t row = 0; row < c.rows; ++row) {
        check(r.domain.word(row) == c.domain[row],
              std::format(
                  "{} {} row{} domain actual={} expected={}", c.name, phase, row, r.domain.word(row), c.domain[row]));
        const auto expected = native_only && c.domain[row] == 1 ? poison : c.expected[row];
        check(r.output.word(row) == expected,
              std::format(
                  "{} {} row{} bits actual={:08x} expected={:08x}", c.name, phase, row, r.output.word(row), expected));
    }
}
/** @brief 完整保存固定输入和独立CPU预期。 @param dir 新用例目录。 @param c 用例。 */
void inputs(const fs::path& dir, const Case& c) {
    check(fs::create_directory(dir), "Case capture must be new");
    save(dir / "weights.bin", c.weights);
    save(dir / "activation.bin", c.activation);
    save(dir / "ids.u32", std::as_bytes(std::span(c.ids)));
    save(dir / "params.bin", std::as_bytes(std::span(&c.p, 1)).first(c.expert ? 48 : 32));
    save(dir / "expected-output.u32", std::as_bytes(std::span(c.expected)));
    save(dir / "expected-domain.u32", std::as_bytes(std::span(c.domain)));
    save(dir / "initial-domain.u32",
         c.only_fallback ? std::as_bytes(std::span(c.initial_domain))
                         : std::span<const std::byte>(words(c.rows, unset)));
    std::ofstream f(dir / "case.json");
    f << std::format("{{\"name\":{},\"expert\":{},\"fallback_only\":{},\"rows\":{},\"blocks\":{},\"type\":{},"
                     "\"threads\":{},\"grid\":{},\"initial_status\":{},\"native_status\":{},\"final_status\":{},"
                     "\"payload_offset\":64,\"guard_bytes_each_side\":64}}\n",
                     json(c.name),
                     c.expert ? "true" : "false",
                     c.only_fallback ? "true" : "false",
                     c.rows,
                     c.p.projection.blocks,
                     c.p.projection.type,
                     c.threads,
                     c.rows + c.grid_extra,
                     c.status,
                     c.native_status,
                     c.final_status);
    f.close();
    check(bool(f), "Save case metadata");
}
/** @brief 串行真实SDK测试。 @param new_library 新四入口库。 @param old_library 真实旧缺入口库。 @param out 新capture。
 */
void gpu(const fs::path& new_library, const fs::path& old_library, const fs::path& out) {
    check(fs::is_regular_file(new_library) && fs::is_regular_file(old_library) &&
              !fs::equivalent(new_library, old_library),
          "Two distinct library files required");
    check(fs::create_directory(out), "Capture must be new");
    engine::test::verify_runtime_providers(KS_EXPECTED_LLVM_ROOT, stderr, "runtime ");
    check(std::fegetround() == FE_TONEAREST, "CPU nearest-even required");
    const auto suite = cases();
    auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
    check(bool(pool), "SDK autorelease pool nil");
    auto device = NS::TransferPtr(MTL::CreateSystemDefaultDevice());
    check(bool(device), "SDK device nil");
    auto queue = NS::TransferPtr(device->newCommandQueue());
    check(bool(queue), "SDK queue nil");
    NS::Error* e = nullptr;
    auto old = NS::TransferPtr(device->newLibrary(NS::String::string(old_library.c_str(), NS::UTF8StringEncoding), &e));
    check(bool(old) && !e, std::string("Old SDK library creation: ") + sdk_error(e));
    for (const auto* name : names) {
        auto f = NS::TransferPtr(old->newFunction(NS::String::string(name, NS::UTF8StringEncoding)));
        check(!f, std::string("Old library unexpectedly supplies native entry ") + name);
    }
    auto old_function = NS::TransferPtr(
        old->newFunction(NS::String::string("engine_quantized_packed_simd32_ieee_msl400_v1", NS::UTF8StringEncoding)));
    check(bool(old_function), "Old library must be real packed SIMD baseline");
    auto lib = NS::TransferPtr(device->newLibrary(NS::String::string(new_library.c_str(), NS::UTF8StringEncoding), &e));
    check(bool(lib) && !e, std::string("New SDK library creation: ") + sdk_error(e));
    std::array<NS::SharedPtr<MTL::ComputePipelineState>, 4> pipelines;
    for (size_t i = 0; i < names.size(); ++i) {
        pipelines[i] = pipeline(device.get(), lib.get(), names[i]);
    }
    size_t commands = 0, encoders = 0, completed = 0;
    for (const auto& c : suite) {
        auto dir = out / c.name;
        inputs(dir, c);
        Resources separate(device.get(), c);
        const size_t base = c.expert ? 2 : 0;
        if (!c.only_fallback) {
            auto command = NS::RetainPtr(queue->commandBuffer());
            check(bool(command), "SDK command nil");
            encode(command.get(), pipelines[base].get(), separate, c);
            command->commit();
            ++commands;
            ++encoders;
            terminal(command.get(), separate, c, "native", dir, true);
        }
        {
            auto command = NS::RetainPtr(queue->commandBuffer());
            check(bool(command), "SDK command nil");
            encode(command.get(), pipelines[base + 1].get(), separate, c);
            command->commit();
            ++commands;
            ++encoders;
            terminal(command.get(), separate, c, "fallback", dir, false);
        }
        if (!c.only_fallback) {
            Resources together(device.get(), c);
            auto command = NS::RetainPtr(queue->commandBuffer());
            check(bool(command), "SDK command nil");
            encode(command.get(), pipelines[base].get(), together, c);
            encode(command.get(), pipelines[base + 1].get(), together, c);
            command->commit();
            ++commands;
            encoders += 2;
            terminal(command.get(), together, c, "together", dir, false);
        }
        ++completed;
        std::println("case={} passed={}/{}", c.name, completed, suite.size());
    }
    std::ofstream f(out / "manifest.json");
    f << std::format("{{\"schema\":\"packed-native-sdk-v1\",\"cases\":{},\"actual_commands\":{},\"encoders\":{},"
                     "\"actual_new_pipelines\":4,\"old_missing_entries\":4,\"device\":{},\"new_library\":{},\"old_"
                     "library\":{},\"CPU_reference_build\":{},\"LLVM_profile\":{},\"host_policy\":\"nil-messaging-v1\","
                     "\"model_read\":false,\"performance_acceptance\":false,\"all_passed\":true}}\n",
                     suite.size(),
                     commands,
                     encoders,
                     json(device->name()->utf8String()),
                     json(fs::canonical(new_library).string()),
                     json(fs::canonical(old_library).string()),
                     json(KS_REFERENCE_BUILD),
                     json(KS_EXPECTED_LLVM_PROFILE));
    f.close();
    check(bool(f), "Save final manifest");
    std::println("all_passed cases={} actual_commands={} encoders={}", suite.size(), commands, encoders);
}
} // namespace

/** @brief CPU入口不创建设备；GPU参数必须显式完整。 @param argc 参数数。 @param argv 参数。 @return
 * 成功0、参数错误2、测试失败1。 */
int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::println("Usage: {} --cpu-self-test | NEW_LIB OLD_LIB NEW_OUT\nNo GPU is used by --help/--cpu-self-test.",
                     argv[0]);
        return 0;
    }
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--cpu-self-test") {
            std::println("CPU passed cases={} Q6_nonfused=35000000 wrong_fused=34c00000", cpu_self_test());
            return 0;
        }
        if (argc != 4 || std::string_view(argv[1]).starts_with("--") || std::string_view(argv[2]).starts_with("--") ||
            std::string_view(argv[3]).starts_with("--")) {
            std::println(stderr, "Expected NEW_LIB OLD_LIB NEW_OUT or --help/--cpu-self-test");
            return 2;
        }
        if (!fs::is_regular_file(argv[1]) || !fs::is_regular_file(argv[2]) || fs::exists(argv[3]) ||
            !fs::is_directory(fs::path(argv[3]).parent_path())) {
            std::println(stderr, "Libraries must exist; NEW_OUT must be fresh with existing parent");
            return 2;
        }
        gpu(argv[1], argv[2], argv[3]);
        return 0;
    }
    catch (const std::exception& e) {
        std::println(stderr, "packed-native-test failed: {}", e.what());
        return 1;
    }
}
