/**
 * @file
 * @brief F32 诊断算子、可选 F64 RMS 平方和及维度和有限性检查。
 *
 * 构建配置关闭浮点收缩；各算子具体输入布局和限制见 engine/ops.hpp。
 */
#include <algorithm>
#include <array>
#include <cfenv>
#include <climits>
#include <cmath>

#include "dot_internal.hpp"
#include "kernstride/ops.hpp"
#include "rms_cascade_internal.hpp"
#include "rope_independent_internal.hpp"

namespace engine::cpu {
namespace {

    /**
     * @brief 拒绝输入或输出中的 NaN 与无穷。
     * @param x 待检查的数值视图。
     * @throws Failure 存在非有限值时抛出 numerical 错误。
     */
    void finite(std::span<const float> x) {
        for (const auto v : x) {
            require(std::isfinite(v), ErrorCode::numerical, "Nonfinite numeric input/output");
        }
    }

    /**
     * @brief 将嵌套解码失败转换为当前算子 attempt() 捕获的 Failure。
     * @param r 下层无返回数据的执行结果。
     */
    void success(Result<void> r) {
        if (!r) {
            fail_owned(std::move(r).error());
        }
    }
} // namespace

Result<float> dot_f32(std::span<const float> x, std::span<const float> y, DotReduction reduction) {
    return attempt([&] {
        require(!x.empty() && x.size() == y.size(), ErrorCode::invalid_argument, "Dot product shape");
        require(reduction != DotReduction::arm_matrix_fma64,
                ErrorCode::unsupported,
                "Matrix reduction requires matrix dimensions");
        require(reduction == DotReduction::sequential_f32 || reduction == DotReduction::arm_fma16 ||
                    reduction == DotReduction::arm_fma64 || reduction == DotReduction::arm_fma64_unblocked,
                ErrorCode::invalid_argument,
                "Unknown dot reduction");
        finite(x);
        finite(y);
        require((reduction != DotReduction::arm_fma64 && reduction != DotReduction::arm_fma64_unblocked) ||
                    std::fegetround() == FE_TONEAREST,
                ErrorCode::unsupported,
                "64-lane FMA dot requires nearest-even rounding");
        const float out = detail::dot_unchecked(x, y, reduction);
        require(std::isfinite(out), ErrorCode::numerical, "Nonfinite dot product");
        return out;
    });
}

Result<std::vector<float>>
rms_norm(std::span<const float> x, std::span<const float> weight, float eps, Gain gain, RmsReduction reduction) {
    return attempt([&] {
        require(!x.empty() && std::isfinite(eps) && eps > 0,
                ErrorCode::invalid_argument,
                "RMSNorm requires nonempty input and positive epsilon");
        require((gain == Gain::none || gain == Gain::ordinary || gain == Gain::centered) &&
                    (reduction == RmsReduction::f32 || reduction == RmsReduction::f64_sum ||
                     reduction == RmsReduction::arm_cascade_f32),
                ErrorCode::invalid_argument,
                "Unknown RMSNorm gain/reduction");
        require(gain == Gain::none ? weight.empty() : weight.size() == x.size(),
                ErrorCode::invalid_argument,
                "RMSNorm gain shape mismatch");
        finite(x);
        finite(weight);
        require(reduction != RmsReduction::arm_cascade_f32 || std::fegetround() == FE_TONEAREST,
                ErrorCode::unsupported,
                "Cascade RMSNorm requires nearest-even rounding");
        float mean = 0;
        if (reduction == RmsReduction::f64_sum) {
            double sum = 0;
            for (const auto v : x) {
                const float square = v * v;
                sum += static_cast<double>(square);
            }
            mean = static_cast<float>(sum / static_cast<double>(x.size()));
        } else if (reduction == RmsReduction::arm_cascade_f32) {
            mean = detail::rms_square_sum_cascade(x) / static_cast<float>(x.size());
        } else {
            float sum = 0;
            for (const auto v : x) {
                sum += v * v;
            }
            mean = sum / static_cast<float>(x.size());
        }
        require(std::isfinite(mean) && std::isfinite(mean + eps), ErrorCode::numerical, "RMSNorm mean overflow");
        const float scale = 1.0f / std::sqrt(mean + eps);
        std::vector<float> out(x.size());
        for (size_t i = 0; i < x.size(); ++i) {
            const float w = gain == Gain::none ? 1.0f : gain == Gain::centered ? 1.0f + weight[i] : weight[i];
            out[i] = (x[i] * scale) * w;
        }
        finite(out);
        return out;
    });
}

Result<std::vector<float>> matvec(DType type, std::span<const std::byte> weights, uint64_t rows, uint64_t columns,
                                  std::span<const float> x, DotReduction reduction) {
    return attempt([&] {
        require(reduction == DotReduction::sequential_f32 || reduction == DotReduction::arm_fma16 ||
                    reduction == DotReduction::arm_fma64 || reduction == DotReduction::arm_fma64_unblocked ||
                    reduction == DotReduction::arm_matrix_fma64,
                ErrorCode::invalid_argument,
                "Unknown matvec reduction");
        const bool arm = reduction != DotReduction::sequential_f32;
        require(!arm || type == DType::f32 || type == DType::bf16,
                ErrorCode::unsupported,
                "ARM F32 reduction requires F32 or BF16 weights");
        auto info = type_info(type);
        require(rows > 0 && rows <= SIZE_MAX / sizeof(float) && columns > 0 && columns == x.size() &&
                    columns % info.block_elements == 0,
                ErrorCode::invalid_argument,
                "Matvec shape/block mismatch");
        require(type != DType::u32 && type != DType::u8 && type != DType::i64,
                ErrorCode::unsupported,
                "Integer storage requires a typed numerical view");
        const auto stride = checked_mul(columns / info.block_elements, info.block_bytes);
        require(checked_mul(rows, stride) == weights.size(), ErrorCode::bounds, "Matvec storage size mismatch");
        finite(x);
        require((reduction == DotReduction::sequential_f32 || reduction == DotReduction::arm_fma16) ||
                    std::fegetround() == FE_TONEAREST,
                ErrorCode::unsupported,
                "64-lane FMA matvec requires nearest-even rounding");
        std::vector<float> out(static_cast<size_t>(rows));
        const auto effective =
            reduction == DotReduction::arm_matrix_fma64
                ? (checked_mul(rows, columns) >= (uint64_t{1} << 21) ? DotReduction::arm_fma64
                                                                     : DotReduction::arm_fma64_unblocked)
                : reduction;
        if (arm) {
            std::vector<float> row_values(x.size());
            for (size_t row = 0; row < rows; ++row) {
                success(decode(type, weights.subspan(row * stride, stride), row_values));
                finite(row_values);
                out[row] = detail::dot_unchecked(row_values, x, effective);
            }
            finite(out);
            return out;
        }
        std::array<float, 256> scratch{};
        for (uint64_t row = 0; row < rows; ++row) {
            float sum = 0;
            for (uint64_t j = 0; j < columns / info.block_elements; ++j) {
                auto values = std::span(scratch).first(info.block_elements);
                success(
                    decode(type,
                           weights.subspan(static_cast<size_t>(row * stride + j * info.block_bytes), info.block_bytes),
                           values));
                finite(values);
                for (size_t k = 0; k < values.size(); ++k) {
                    sum += values[k] * x[static_cast<size_t>(j * info.block_elements + k)];
                }
            }
            out[static_cast<size_t>(row)] = sum;
        }
        finite(out);
        return out;
    });
}

Result<std::vector<float>> matvec_mxfp8(std::span<const std::byte> packed, std::span<const std::byte> scales,
                                        uint64_t rows, uint64_t columns, std::span<const float> x) {
    return attempt([&] {
        require(rows > 0 && rows <= SIZE_MAX / sizeof(float) && columns > 0 && columns % 32 == 0 && columns == x.size(),
                ErrorCode::invalid_argument,
                "MXFP8 matvec shape mismatch");
        auto count = checked_mul(rows, columns);
        require(
            packed.size() == count && scales.size() == count / 32, ErrorCode::bounds, "MXFP8 matvec storage mismatch");
        finite(x);
        std::vector<float> out(static_cast<size_t>(rows));
        for (uint64_t r = 0; r < rows; ++r) {
            float sum = 0;
            for (uint64_t c = 0; c < columns; ++c) {
                const auto i = static_cast<size_t>(r * columns + c);
                const auto value =
                    mxfp8_to_f32(std::to_integer<uint8_t>(packed[i]), std::to_integer<uint8_t>(scales[i / 32]));
                require(std::isfinite(value), ErrorCode::numerical, "MXFP8 nonfinite weight");
                sum += value * x[static_cast<size_t>(c)];
            }
            out[static_cast<size_t>(r)] = sum;
        }
        finite(out);
        return out;
    });
}

Result<std::vector<float>> softmax(std::span<const float> x) {
    return softmax(x, SoftmaxMath::sequential_f32);
}

Result<std::vector<float>> softmax(std::span<const float> x, SoftmaxMath math) {
    return attempt([&] {
        require(math == SoftmaxMath::sequential_f32 || math == SoftmaxMath::four_lane_sdk_f32,
                ErrorCode::invalid_argument,
                "Unknown softmax math");
        require(math != SoftmaxMath::four_lane_sdk_f32 || std::fegetround() == FE_TONEAREST,
                ErrorCode::unsupported,
                "Four-lane softmax requires nearest-even rounding");
        require(!x.empty(), ErrorCode::invalid_argument, "Empty softmax");
        float maximum = -INFINITY;
        for (float v : x) {
            require(!std::isnan(v) && v != INFINITY, ErrorCode::numerical, "Invalid softmax logit");
            maximum = std::max(maximum, v);
        }
        require(std::isfinite(maximum), ErrorCode::numerical, "Softmax has no unmasked value");
        std::vector<float> out;
        out.reserve(x.size());
        float sum = 0;
        std::array<float, 4> lanes{};
        for (float v : x) {
            out.push_back(std::exp(v - maximum));
            if (math == SoftmaxMath::four_lane_sdk_f32 && x.size() >= 4) {
                lanes[(out.size() - 1) % 4] += out.back();
            } else {
                sum += out.back();
            }
        }
        if (math == SoftmaxMath::four_lane_sdk_f32 && x.size() >= 4) {
            sum = (lanes[0] + lanes[2]) + (lanes[1] + lanes[3]);
        }
        require(std::isfinite(sum) && sum > 0, ErrorCode::numerical, "Invalid softmax denominator");
        if (math == SoftmaxMath::four_lane_sdk_f32) {
            const float inverse = 1.f / sum;
            for (float& value : out) {
                value *= inverse;
            }
        } else {
            for (auto& v : out) {
                v /= sum;
            }
        }
        return out;
    });
}

Result<std::vector<float>> rope_half_split(std::span<const float> x, uint64_t heads, uint64_t dim, uint64_t rotary,
                                           uint64_t position, double theta, RopeMath math) {
    return attempt([&] {
        require(math == RopeMath::direct_f64 || math == RopeMath::arm_recurrent_f32 ||
                    math == RopeMath::independent_f32,
                ErrorCode::invalid_argument,
                "Unknown RoPE math");
        require(heads > 0 && dim > 0 && checked_mul(heads, dim) == x.size() && rotary > 0 && rotary <= dim &&
                    rotary % 2 == 0,
                ErrorCode::invalid_argument,
                "RoPE shape mismatch");
        require(std::isfinite(theta) && theta > 0 && position <= static_cast<uint64_t>(1) << 53,
                ErrorCode::invalid_argument,
                "RoPE theta/position range");
        finite(x);
        std::vector<float> out(x.begin(), x.end());
        if (math == RopeMath::independent_f32) {
            const float base = static_cast<float>(theta);
            require(position <= INT32_MAX && rotary <= INT32_MAX && std::isfinite(base) && base > 0,
                    ErrorCode::invalid_argument,
                    "Independent F32 RoPE theta/position/dimension range");
            require(std::fegetround() == FE_TONEAREST, ErrorCode::unsupported, "RoPE requires nearest-even rounding");
            for (uint64_t j = 0; j < rotary / 2; ++j) {
                const auto phase = detail::independent_rope_phase(j, rotary, position, base);
                require(std::isfinite(phase.frequency) && std::isfinite(phase.angle) && std::isfinite(phase.cosine) &&
                            std::isfinite(phase.sine),
                        ErrorCode::numerical,
                        "Independent F32 RoPE phase overflow");
                for (uint64_t h = 0; h < heads; ++h) {
                    const size_t a = static_cast<size_t>(h * dim + j), b = a + static_cast<size_t>(rotary / 2);
                    out[a] = x[a] * phase.cosine + (-x[b]) * phase.sine;
                    out[b] = x[b] * phase.cosine + x[a] * phase.sine;
                }
            }
            finite(out);
            return out;
        }
        if (math == RopeMath::arm_recurrent_f32) {
            const auto base = static_cast<float>(theta);
            require(position <= INT32_MAX && rotary <= INT32_MAX && std::isfinite(base) && base > 0,
                    ErrorCode::invalid_argument,
                    "F32 RoPE theta/position/dimension range");
            require(std::fegetround() == FE_TONEAREST, ErrorCode::unsupported, "RoPE requires nearest-even rounding");
            const float step = std::pow(base, -2.f / static_cast<float>(rotary));
            float angle = static_cast<float>(position);
            require(std::isfinite(step), ErrorCode::numerical, "RoPE frequency overflow");
            for (uint64_t j = 0; j < rotary / 2; ++j) {
                require(std::isfinite(angle), ErrorCode::numerical, "RoPE angle overflow");
                float s, c;
                // SDK 成对函数与独立 sinf/cosf 在部分输入上有一 ULP 差异。
                __sincosf(angle, &s, &c);
                for (uint64_t h = 0; h < heads; ++h) {
                    const auto a = static_cast<size_t>(h * dim + j), b = a + static_cast<size_t>(rotary / 2);
                    out[a] = std::fma(x[a], c, -(x[b] * s));
                    out[b] = std::fma(x[a], s, x[b] * c);
                }
                angle *= step;
            }
            finite(out);
            return out;
        }
        for (uint64_t h = 0; h < heads; ++h) {
            for (uint64_t j = 0; j < rotary / 2; ++j) {
                const double angle = static_cast<double>(position) *
                                     std::pow(theta, -2.0 * static_cast<double>(j) / static_cast<double>(rotary));
                const auto c = static_cast<float>(std::cos(angle)), s = static_cast<float>(std::sin(angle));
                const auto a = static_cast<size_t>(h * dim + j), b = static_cast<size_t>(h * dim + j + rotary / 2);
                out[a] = x[a] * c - x[b] * s;
                out[b] = x[b] * c + x[a] * s;
            }
        }
        finite(out);
        return out;
    });
}
} // namespace engine::cpu
