/** @file
 * @brief 独立实现临时 Q8 激活与带显式舍入边界的整数投影。 */
#include <algorithm>
#include <bit>
#include <cfenv>
#include <cmath>
#include "kernstride/activation_quant.hpp"
#include "kernstride/quant.hpp"
namespace engine::cpu {
namespace {
    /** @brief 校验量化输入和舍入环境。 @param x 输入。 @param block 块宽。 */
    void validate(std::span<const float> x, size_t block) {
        require(!x.empty() && x.size() % block == 0, ErrorCode::invalid_argument, "Activation block shape");
        require(std::fegetround() == FE_TONEAREST, ErrorCode::unsupported, "Q8 requires nearest-even environment");
        for (float v : x) {
            require(std::isfinite(v), ErrorCode::numerical, "Nonfinite Q8 activation");
        }
    }
    /** @brief 最近偶数舍入有界数据码。 @param x 绝对值不超过 128 的有限值。 @return 有符号码。 */
    int8_t code(float x) {
        require(std::isfinite(x) && std::abs(x) <= 128.f, ErrorCode::numerical, "Invalid Q8 code");
        const float base = std::floor(x);
        int n = static_cast<int>(base);
        if (x - base > .5f || (x - base == .5f && n % 2 != 0)) {
            ++n;
        }
        require(n >= -128 && n <= 127, ErrorCode::numerical, "Q8 code overflow");
        return static_cast<int8_t>(n);
    }
    /** @brief 读取已校验块的字节。 @param b 块。 @param i 偏移。 @return 无符号值。 */
    unsigned byte(std::span<const std::byte> b, size_t i) {
        return std::to_integer<unsigned>(b[i]);
    }
    /** @brief 读取有符号数据码。 @param b 块。 @param i 偏移。 @return 有符号值。 */
    int signed_byte(std::span<const std::byte> b, size_t i) {
        return std::bit_cast<int8_t>(static_cast<uint8_t>(byte(b, i)));
    }
    /** @brief 读取并校验小端 F16 尺度。 @param b 块。 @param i 偏移。 @return F32 尺度。 */
    float half(std::span<const std::byte> b, size_t i) {
        const float d = f16_to_f32(static_cast<uint16_t>(byte(b, i) | (byte(b, i + 1) << 8)));
        require(std::isfinite(d), ErrorCode::numerical, "Nonfinite weight scale");
        return d;
    }

    /**
     * @brief 解包 K 型 6 位分组尺度和最小值。
     * @param b 块。
     * @param g 分组号。
     * @return 尺度、最小值。
     */
    std::pair<int, int> scale_min(std::span<const std::byte> b, size_t g) {
        if (g < 4) {
            return {byte(b, 4 + g) & 63, byte(b, 8 + g) & 63};
        }
        return {(byte(b, 8 + g) & 15) | ((byte(b, g) >> 6) << 4), (byte(b, 8 + g) >> 4) | ((byte(b, 4 + g) >> 6) << 4)};
    }
    /**
     * @brief 按16项共同尺度重组Q6_K整数点积，便于编译器向量化解包。
     * @param b 完整210字节Q6_K权重块。 @param a 对应256项Q8_K激活。
     * @return 与逐项乘尺度完全相同的整数总和。
     * @details 每项绝对值不超过32*128*128，整块不超过2^27，所有分组中间值均在I32内。
     * 只重排精确整数运算；不移动块尺度的F32乘法、舍入或块间累加。
     */
    int q6_integer_sum(std::span<const std::byte> b, const ActivationQ8_K& a) {
        int total = 0;
        for (size_t h = 0; h < 2; ++h) {
            for (size_t q = 0; q < 4; ++q) {
                for (size_t group = 0; group < 2; ++group) {
                    int dot = 0;
                    for (size_t j = 0; j < 16; ++j) {
                        const size_t column = group * 16 + j;
                        const unsigned lo = byte(b, h * 64 + (q % 2) * 32 + column);
                        const unsigned hi = byte(b, 128 + h * 32 + column);
                        const int value =
                            static_cast<int>(((lo >> (q / 2 * 4)) & 15) | (((hi >> (q * 2)) & 3) << 4)) - 32;
                        dot += value * a.codes[h * 128 + q * 32 + column];
                    }
                    total += dot * signed_byte(b, 192 + h * 8 + q * 2 + group);
                }
            }
        }
        return total;
    }
    /** @brief 执行 Q8_0 行的交错四通道整数点积。 @param w 权重行。 @param x 激活块。 @return 点积。 */
    float dot8(std::span<const std::byte> w, std::span<const ActivationQ8_0> x) {
        std::array<std::array<float, 4>, 2> acc{};
        size_t i = 0;
        for (; i + 1 < x.size(); i += 2) {
            for (size_t p = 0; p < 2; ++p) {
                const auto b = w.subspan((i + p) * 34, 34);
                const float d = half(b, 0) * f16_to_f32(x[i + p].scale);
                for (size_t lane = 0; lane < 4; ++lane) {
                    int sum = 0;
                    for (size_t h = 0; h < 2; ++h) {
                        for (size_t j = 0; j < 4; ++j) {
                            const auto k = h * 16 + lane * 4 + j;
                            sum += signed_byte(b, 2 + k) * x[i + p].codes[k];
                        }
                    }
                    acc[p][lane] = std::fma(d, static_cast<float>(sum), acc[p][lane]);
                }
            }
        }
        float out =
            ((acc[0][0] + acc[0][1]) + (acc[0][2] + acc[0][3])) + ((acc[1][0] + acc[1][1]) + (acc[1][2] + acc[1][3]));
        if (i < x.size()) {
            const auto b = w.subspan(i * 34, 34);
            int sum = 0;
            for (size_t j = 0; j < 32; ++j) {
                sum += signed_byte(b, 2 + j) * x[i].codes[j];
            }
            out = std::fma(half(b, 0) * f16_to_f32(x[i].scale), static_cast<float>(sum), out);
        }
        return out;
    }
    /** @brief 按块累加 Q8_0 整数积，复现 packed 单列核的舍入顺序。 @param w 原始权重行。 @param x 激活块。 @return
     * 点积。 */
    float dot8_block_fma(std::span<const std::byte> w, std::span<const ActivationQ8_0> x) {
        float out = 0;
        for (size_t i = 0; i < x.size(); ++i) {
            const auto b = w.subspan(i * 34, 34);
            int32_t sum = 0;
            for (size_t j = 0; j < 32; ++j) {
                sum += signed_byte(b, 2 + j) * x[i].codes[j];
            }
            const float scale = half(b, 0) * f16_to_f32(x[i].scale);
            out = std::fma(static_cast<float>(sum), scale, out);
        }
        return out;
    }
    /** @brief 执行 K 型权重的一行整数投影。 @param type 权重类型。 @param w 权重行。 @param x 激活块。 @param packed
     * 是否使用 packed 单列算术。 @return 点积。
     */
    float dotk(DType type, std::span<const std::byte> w, std::span<const ActivationQ8_K> x, bool packed) {
        const size_t stride = type_info(type).block_bytes;
        float out = 0;
        for (size_t i = 0; i < x.size(); ++i) {
            const auto b = w.subspan(i * stride, stride);
            const auto& a = x[i];
            int total = 0;
            if (type == DType::q6_k) {
                total = q6_integer_sum(b, a);
                const float scale = half(b, 208) * a.scale;
                if (packed) {
                    // 冻结 Q6_K packed 核先舍入乘积再相加，不能融合为 FMA。
                    const float product = scale * static_cast<float>(total);
                    out += product;
                } else {
                    out = std::fma(scale, static_cast<float>(total), out);
                }
            } else {
                int minimum = 0, pair = 0;
                const float d = half(b, 0) * a.scale, m = half(b, 2) * a.scale;
                const size_t codes = type == DType::q4_k ? 16 : 48;
                for (size_t g = 0; g < 8; ++g) {
                    const auto [s, m] = scale_min(b, g);
                    minimum += m * (a.sums[2 * g] + a.sums[2 * g + 1]);
                    int group = 0;
                    for (size_t j = 0; j < 32; ++j) {
                        unsigned v = (byte(b, codes + (g / 2) * 32 + j) >> (g % 2 * 4)) & 15;
                        if (type == DType::q5_k) {
                            v |= ((byte(b, 16 + j) >> g) & 1) << 4;
                        }
                        group += static_cast<int>(v) * a.codes[g * 32 + j];
                    }
                    total += s * group;
                    pair += s * group;
                    if (packed && g % 2 == 1) {
                        out = std::fma(d, static_cast<float>(pair), out);
                        pair = 0;
                    }
                }
                if (packed) {
                    out = std::fma(-m, static_cast<float>(minimum), out);
                } else if (type == DType::q4_k) {
                    out = std::fma(-m, static_cast<float>(minimum), out);
                    out = std::fma(d, static_cast<float>(total), out);
                } else {
                    out += std::fma(d, static_cast<float>(total), -m * static_cast<float>(minimum));
                }
            }
        }
        return out;
    }
} // namespace
Result<std::vector<ActivationQ8_0>> quantize_activation_q8_0(std::span<const float> x) {
    return attempt([&] {
        validate(x, 32);
        std::vector<ActivationQ8_0> out(x.size() / 32);
        for (size_t b = 0; b < out.size(); ++b) {
            float maximum = 0;
            for (float v : x.subspan(b * 32, 32)) {
                maximum = std::max(maximum, std::abs(v));
            }
            const float d = maximum / 127.f, inverse = d ? 1.f / d : 0;
            out[b].scale = f32_to_f16(d);
            require(std::isfinite(inverse) && std::isfinite(f16_to_f32(out[b].scale)),
                    ErrorCode::numerical,
                    "Q8_0 activation scale overflow");
            for (size_t j = 0; j < 32; ++j) {
                out[b].codes[j] = code(x[b * 32 + j] * inverse);
            }
        }
        return out;
    });
}
Result<std::vector<ActivationQ8_K>> quantize_activation_q8_k(std::span<const float> x) {
    return attempt([&] {
        validate(x, 256);
        std::vector<ActivationQ8_K> out(x.size() / 256);
        for (size_t b = 0; b < out.size(); ++b) {
            float maximum = 0;
            for (float v : x.subspan(b * 256, 256)) {
                if (std::abs(v) > std::abs(maximum)) {
                    maximum = v;
                }
            }
            if (maximum == 0) {
                continue;
            }
            const float inverse = -127.f / maximum;
            require(std::isfinite(inverse), ErrorCode::numerical, "Q8_K activation scale overflow");
            out[b].scale = 1.f / inverse;
            for (size_t j = 0; j < 256; ++j) {
                out[b].codes[j] = code(x[b * 256 + j] * inverse);
                out[b].sums[j / 16] += out[b].codes[j];
            }
        }
        return out;
    });
}
Result<std::vector<float>> matvec_q8(DType type, std::span<const std::byte> weights, uint64_t rows, uint64_t columns,
                                     std::span<const float> x, Q8Reduction reduction) {
    return attempt([&] {
        require(type == DType::q8_0 || type == DType::q4_k || type == DType::q5_k || type == DType::q6_k,
                ErrorCode::unsupported,
                "Q8 matvec weight type");
        require(reduction == Q8Reduction::vector_dot || reduction == Q8Reduction::block_fma ||
                    reduction == Q8Reduction::packed,
                ErrorCode::invalid_argument,
                "Unknown Q8 reduction");
        require(reduction != Q8Reduction::block_fma || type == DType::q8_0,
                ErrorCode::unsupported,
                "Block FMA reduction only supports Q8_0");
        const auto info = type_info(type);
        require(rows > 0 && rows <= SIZE_MAX / sizeof(float) && columns > 0 && columns == x.size() &&
                    columns % info.block_elements == 0,
                ErrorCode::invalid_argument,
                "Q8 matvec shape");
        const auto stride = checked_mul(columns / info.block_elements, info.block_bytes);
        require(checked_mul(rows, stride) == weights.size(), ErrorCode::bounds, "Q8 matvec bytes");
        std::vector<float> out(static_cast<size_t>(rows));
        if (type == DType::q8_0) {
            auto a = quantize_activation_q8_0(x);
            if (!a) {
                fail_owned(std::move(a).error());
            }
            for (size_t r = 0; r < rows; ++r) {
                const auto row = weights.subspan(r * stride, stride);
                out[r] = reduction != Q8Reduction::vector_dot ? dot8_block_fma(row, *a) : dot8(row, *a);
            }
        } else {
            auto a = quantize_activation_q8_k(x);
            if (!a) {
                fail_owned(std::move(a).error());
            }
            for (size_t r = 0; r < rows; ++r) {
                out[r] = dotk(type, weights.subspan(r * stride, stride), *a, reduction == Q8Reduction::packed);
            }
        }
        for (float v : out) {
            require(std::isfinite(v), ErrorCode::numerical, "Q8 matvec nonfinite output");
        }
        return out;
    });
}
} // namespace engine::cpu
