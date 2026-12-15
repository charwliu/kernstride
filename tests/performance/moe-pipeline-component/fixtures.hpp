/** @file
 * @brief 八槽MoE组件的独立原字夹具；不链接引擎，不调用生产软件算术。
 */
#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace pipeline_test {
using Bytes = std::vector<std::byte>;   ///< 完整字节原件。
using Words = std::vector<uint32_t>;    ///< 不隐式转换的F32／状态原字。
constexpr size_t slots = 8;             ///< 固定专家槽。
constexpr size_t hidden = 512;          ///< 每槽gate/up宽度。
constexpr size_t rows = 2048;           ///< down及有序累加宽度。
constexpr size_t quant_bytes = 584;     ///< 两个完整292B Q8_K块。
constexpr uint32_t poison = 0x7fa12345; ///< 尚未发布的私有输出标记。

/** @brief 独立合同拒绝。 @param ok 条件。 @param message 固定说明。 */
inline void need(bool ok, std::string_view message) {
    if (!ok) {
        throw std::runtime_error(std::string(message));
    }
}
/** @brief 保存F32原字。 @param x 有限值或显式特殊值。 @return 位模式。 */
inline uint32_t bits(float x) {
    return std::bit_cast<uint32_t>(x);
}
/** @brief 恢复F32，不调用生产解码。 @param x 原字。 @return 值。 */
inline float value(uint32_t x) {
    return std::bit_cast<float>(x);
}
/** @brief 完整复制为拥有字节。 @tparam T 平凡对象。 @param x 完整跨度。 @return 原件。 */
template <class T>
Bytes raw(std::span<const T> x) {
    const auto b = std::as_bytes(x);
    return {b.begin(), b.end()};
}
/** @brief 完整复制vector。 @tparam T 平凡对象。 @param x 完整数组。 @return 原件。 */
template <class T>
Bytes raw(const std::vector<T>& x) {
    return raw(std::span<const T>(x));
}
/** @brief 不要求字节缓冲自然对齐的U32读取。 @param x 原件。 @param at 字节偏移。 @return 原字。 */
inline uint32_t word(std::span<const std::byte> x, size_t at) {
    need(at <= x.size() && x.size() - at >= 4, "word range");
    uint32_t result;
    std::memcpy(&result, x.data() + at, 4);
    return result;
}
/** @brief 独立直接参数；12个U32保持原ExpertProjectionParams ABI。 */
using Spec = std::array<uint32_t, 12>;
/** @brief 固定八个专家参数，末四字为slot/count/experts/reserved。 @return 完整384B。 */
inline std::array<Spec, slots> specs() {
    std::array<Spec, slots> out{};
    for (uint32_t s = 0; s < slots; ++s) {
        out[s] = {2048, 2, 0, 2, 0, 0, 0, 0, s, 8, 256, 0};
    }
    return out;
}
/** @brief 只用被访问的专家0..7；kernel仍按256专家校验编号，不伪称上传完整模型。
 * @return 仅物理专家0..7的完整Q5_K夹具字节。 */
inline Bytes weights() {
    Bytes out(slots * rows * 2 * 176);
    for (size_t e = 0; e < slots; ++e) {
        for (size_t r = 0; r < rows; ++r) {
            for (size_t b = 0; b < 2; ++b) {
                auto* p = out.data() + ((e * rows + r) * 2 + b) * 176;
                // d=2^-13、dmin=2^-14；所有独立scale/min为1，码沿行/槽/块变化。
                p[0] = std::byte{0x00};
                p[1] = std::byte{0x08};
                p[2] = std::byte{0x00};
                p[3] = std::byte{0x04};
                for (size_t i = 4; i < 12; ++i) {
                    p[i] = std::byte{1};
                }
                for (size_t i = 12; i < 16; ++i) {
                    p[i] = std::byte{0x11};
                }
                for (size_t i = 16; i < 176; ++i) {
                    p[i] = std::byte((i * 29 + e * 17 + r * 7 + b * 53) & 255);
                }
            }
        }
    }
    return out;
}

/** @brief 单次可复现夹具；额外错误注入明确属于合成组件测试。 */
struct Fixture {
    std::string name;                             ///< 稳定案例名。
    Words gates = Words(slots * hidden);          ///< 完整gate原字。
    Words ups = Words(slots * hidden);            ///< 完整up原字。
    Words ids{7, 3, 5, 0, 6, 2, 4, 1};            ///< 非连续／非排序的八个合法专家。
    Words routing = Words(slots, bits(0.125f));   ///< 完整路由权重。
    Words pair = Words(16);                       ///< gate/up本地状态。
    Words stages = Words(40);                     ///< 五阶段×八槽本地状态。
    std::array<Spec, slots> parameters = specs(); ///< 原ABI。
    uint32_t root = 0;                            ///< 已发布首错。
    uint32_t previous = 0;                        ///< 不可变前序状态。
    uint32_t previous_index = 0;                  ///< 原前序编号。
    uint32_t expected_first = 0;                  ///< 独立按语义指定的首错检查点。
    uint32_t expected_code = 0;                   ///< 首错原状态码。
    uint32_t activation_threads = 256;            ///< 新activation实际线程组。
    uint32_t down_threads = 32;                   ///< 新down实际线程组。
    bool short_inputs = false;                    ///< 故障前序使用4B标量及1B权重；不证明零读取。
    bool consume_only = false;                    ///< 只检查有序发布，不声称完整流水数学。
    bool fallback_required = false;               ///< 成功且要求原生域外行非零。
    bool mathematical_success = true;             ///< 只成功案例比较全部私有数学输出。
};
/** @brief 有变化、可区分槽和末行的有限输入。 @param name 稳定案例名。 @return 夹具。 */
inline Fixture finite(std::string name) {
    Fixture f;
    f.name = std::move(name);
    for (size_t s = 0; s < slots; ++s) {
        for (size_t i = 0; i < hidden; ++i) {
            f.gates[s * hidden + i] = bits(float(int((i * 13 + s * 7) % 33) - 16) / 8.f);
            f.ups[s * hidden + i] = bits(float(int((i * 19 + s * 3) % 29) - 14) / 16.f);
        }
    }
    f.ups.back() = bits(1.375f);
    return f;
}
/** @brief 数学成功及域边界，保留绝对极值正负tie、符号零、次正规零乘积。 @return 夹具。 */
inline std::vector<Fixture> successes() {
    std::vector<Fixture> out{finite("finite-permuted-experts")};
    auto ties = finite("absolute-ties-first-sign-and-last-element");
    std::ranges::fill(ties.gates, bits(1.f));
    std::ranges::fill(ties.ups, bits(0.25f));
    for (size_t s = 0; s < slots; ++s) {
        for (size_t b = 0; b < 2; ++b) {
            ties.ups[s * hidden + b * 256] = bits(s % 2 ? 2.f : -2.f);
            ties.ups[s * hidden + b * 256 + 255] = bits(s % 2 ? -2.f : 2.f);
        }
    }
    out.push_back(std::move(ties));
    auto zeros = finite("signed-zero-and-subnormal-products");
    for (size_t i = 0; i < zeros.gates.size(); ++i) {
        zeros.gates[i] = i % 2 ? 0x80000000u : 0u;
        zeros.ups[i] = i % 3 ? 0x80000001u : 1u;
    }
    out.push_back(std::move(zeros));
    for (int exponent : {-100, 80}) {
        auto f = finite(exponent < 0 ? "nonzero-low-scale-fallback" : "nonzero-high-scale-fallback");
        std::ranges::fill(f.gates, bits(1.f));
        for (size_t i = 0; i < f.ups.size(); ++i) {
            f.ups[i] = bits(std::ldexp(float(int(i % 7) - 3), exponent));
        }
        f.fallback_required = true;
        out.push_back(std::move(f));
    }
    auto mixed = finite("mixed-native-and-slot3-low-slot7-high-fallback");
    for (size_t s : {size_t(3), size_t(7)}) {
        for (size_t i = 0; i < hidden; ++i) {
            mixed.gates[s * hidden + i] = bits(1.f);
            mixed.ups[s * hidden + i] = bits(std::ldexp(float(int(i % 7) - 3), s == 3 ? -100 : 80));
        }
    }
    mixed.fallback_required = true;
    out.push_back(std::move(mixed));
    return out;
}
/** @brief 预期首错的直接语义算术，绝不从候选输出反推预期。 @param slot 槽。 @param stage 原8阶段。
 * @return 原一基逻辑检查点编号。 */
inline uint32_t checkpoint(uint32_t slot, uint32_t stage) {
    need(slot < 8 && stage < 8, "checkpoint scope");
    return 1 + slot * 8 + stage;
}
/** @brief 首中末槽、不同SIMD、编号、尺度以及前序拒绝。 @return 夹具。 */
inline std::vector<Fixture> failures() {
    std::vector<Fixture> out;
    for (size_t s : {size_t(0), size_t(3), size_t(7)}) {
        for (size_t i : {size_t(0), size_t(31), size_t(32), size_t(255), size_t(256), size_t(511)}) {
            auto f = finite("gate-nan-s" + std::to_string(s) + "-i" + std::to_string(i));
            f.gates[s * hidden + i] = 0x7fc12345;
            f.expected_first = checkpoint(s, 2);
            f.expected_code = 1;
            out.push_back(std::move(f));
        }
        for (uint32_t special : {0x7f800000u, 0xff800000u, 0x7fc12345u}) {
            auto f = finite("up-nonfinite-s" + std::to_string(s) + "-" + std::to_string(special));
            f.ups[s * hidden + 511] = special;
            f.expected_first = checkpoint(s, 3);
            f.expected_code = 1;
            out.push_back(std::move(f));
        }
        auto id = finite("illegal-expert-id-s" + std::to_string(s));
        id.ids[s] = 256;
        id.expected_first = checkpoint(s, 5);
        id.expected_code = 4;
        out.push_back(std::move(id));
    }
    auto quant = finite("subnormal-quantization-overflow");
    std::ranges::fill(quant.gates, bits(1.f));
    std::ranges::fill(quant.ups, 2u);
    quant.expected_first = 5;
    quant.expected_code = 2;
    out.push_back(std::move(quant));
    auto multiply = finite("finite-product-overflow");
    multiply.gates[511] = bits(100.f);
    multiply.ups[511] = 0x7f7fffff;
    multiply.expected_first = 4;
    multiply.expected_code = 1;
    out.push_back(std::move(multiply));
    auto route = finite("invalid-future-routing-weight-visible-to-slot0-scale");
    route.routing[7] = bits(-0.5f);
    route.expected_first = 7;
    route.expected_code = 1;
    out.push_back(std::move(route));
    for (bool root : {false, true}) {
        auto f = finite(root ? "published-root-with-4B-scalars-1B-weights"
                             : "failed-predecessor-with-4B-scalars-1B-weights");
        f.short_inputs = true;
        f.previous_index = 77;
        f.previous = root ? 0 : 1;
        f.root = root ? 73 : 0;
        f.expected_first = root ? 73 : 77;
        out.push_back(std::move(f));
    }
    for (size_t stage = 0; stage < 7; ++stage) {
        auto f = finite("synthetic-ordered-stage-" + std::to_string(stage));
        f.consume_only = true;
        if (stage < 2) {
            f.pair[stage] = 4;
        } else {
            f.stages[(stage - 2) * 8] = 4;
        }
        f.expected_first = checkpoint(0, stage);
        f.expected_code = 4;
        out.push_back(std::move(f));
    }
    auto race = finite("sum0-precedes-future-gate1");
    race.consume_only = true;
    race.pair[2] = 4;
    race.expected_first = 8;
    race.expected_code = 1;
    out.push_back(std::move(race));
    auto simultaneous = finite("same-block-silu-and-multiply-errors");
    simultaneous.gates[31] = 0x7fc12345;
    simultaneous.ups[255] = 0x7f800000;
    simultaneous.expected_first = 3;
    simultaneous.expected_code = 1;
    out.push_back(std::move(simultaneous));
    for (auto& f : out) {
        f.mathematical_success = false;
    }
    return out;
}
/** @brief 独立Q5_K原生域一行参考；普通F32乘法/std::fma，整数dot精确。
 * @param w 完整物理权重。 @param q 本槽完整584B。 @param expert 被选专家。 @param row 行。
 * @return 原始down位；只适用本夹具固定scale/min为1的Q5权重，未复用生产软件算术。
 */
inline uint32_t native_down(std::span<const std::byte> w, std::span<const std::byte> q, size_t expert, size_t row) {
    float result = 0.f;
    for (size_t block = 0; block < 2; ++block) {
        const auto* p = w.data() + ((expert * rows + row) * 2 + block) * 176;
        const auto* a = q.data() + block * 292;
        const float scale = std::ldexp(1.f, -13) * value(word(q, block * 292));
        const float minimum_scale = std::ldexp(1.f, -14) * value(word(q, block * 292));
        for (size_t pair = 0; pair < 4; ++pair) {
            int dot = 0;
            for (size_t h = 0; h < 2; ++h) {
                const size_t g = 2 * pair + h;
                for (size_t lane = 0; lane < 32; ++lane) {
                    const unsigned low = (std::to_integer<unsigned>(p[48 + pair * 32 + lane]) >> (h * 4)) & 15;
                    const unsigned high = ((std::to_integer<unsigned>(p[16 + lane]) >> g) & 1) << 4;
                    const auto code = std::bit_cast<int8_t>(std::to_integer<uint8_t>(a[4 + g * 32 + lane]));
                    dot += int(low | high) * int(code);
                }
            }
            result = std::fma(scale, float(dot), result);
        }
        int minimum = 0;
        for (size_t i = 0; i < 16; ++i) {
            int16_t sum;
            std::memcpy(&sum, a + 260 + 2 * i, 2);
            minimum += sum;
        }
        result = std::fma(-minimum_scale, float(minimum), result);
    }
    return bits(result);
}
} // namespace pipeline_test
