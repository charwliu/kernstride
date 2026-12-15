/**
 * @file
 * @brief Qwen 单序列因果卷积与递归状态更新的无副作用 CPU 实现。
 */
#include <algorithm>
#include <cmath>

#include "dot_internal.hpp"
#include "kernstride/gated_delta.hpp"

namespace engine::cpu {

namespace {
    /** @brief 检查整个借用数组是否有限。 @param x 待检查数组。 @throws Failure 发现 NaN 或无穷。 */
    void finite(std::span<const float> x) {
        require(std::ranges::all_of(x, [](float v) { return std::isfinite(v); }),
                ErrorCode::numerical,
                "Nonfinite recurrent input or output");
    }

    /** @brief 检查 F32 向量是否可由当前地址空间表示。 @param n 元素数。 @return 安全的 size_t 元素数。 */
    size_t count(uint64_t n) {
        require(n <= SIZE_MAX / sizeof(float), ErrorCode::overflow, "Recurrent array exceeds address space");
        return static_cast<size_t>(n);
    }

    /** @brief 稳定计算 sigmoid。 @param x 有限分数。 @return 处于 [0,1] 的门控值。 */
    float sigmoid(float x) {
        const float e = std::exp(-std::abs(x));
        return x >= 0 ? 1.0f / (1.0f + e) : e / (1.0f + e);
    }
} // namespace

Result<ConvOutput>
causal_conv1d(std::span<const float> input, std::span<const float> kernel, std::span<const float> history,
              uint64_t tokens, uint64_t channels, uint64_t kernel_size, PointwiseMath math) {
    return attempt([&] {
        require(math == PointwiseMath::stable || math == PointwiseMath::arm_vector,
                ErrorCode::invalid_argument,
                "Unknown convolution activation math");
        require(tokens && channels && kernel_size, ErrorCode::invalid_argument, "Empty convolution dimensions");
        const auto n = count(checked_mul(tokens, channels));
        const auto kn = count(checked_mul(channels, kernel_size));
        const auto hn = count(checked_mul(channels, kernel_size - 1));
        require(input.size() == n && kernel.size() == kn && history.size() == hn,
                ErrorCode::invalid_argument,
                "Convolution span shape mismatch");
        finite(input);
        finite(kernel);
        finite(history);
        ConvOutput out{
            std::vector<float>(n), std::vector<float>(n), std::vector<float>(history.begin(), history.end())};
        for (uint64_t t = 0; t < tokens; ++t) {
            for (uint64_t c = 0; c < channels; ++c) {
                const auto p = t * channels + c;
                const auto h = c * (kernel_size - 1);
                const auto w = c * kernel_size;
                float sum = 0;
                for (uint64_t j = 0; j + 1 < kernel_size; ++j) {
                    sum += out.history[h + j] * kernel[w + j];
                }
                sum += input[p] * kernel[w + kernel_size - 1];
                require(std::isfinite(sum), ErrorCode::numerical, "Convolution accumulator overflow");
                out.raw[p] = sum;
                if (math == PointwiseMath::stable) {
                    out.activated[p] = sum * sigmoid(sum);
                }
                for (uint64_t j = 0; j + 2 < kernel_size; ++j) {
                    out.history[h + j] = out.history[h + j + 1];
                }
                if (kernel_size > 1) {
                    out.history[h + kernel_size - 2] = input[p];
                }
            }
            if (math == PointwiseMath::arm_vector) {
                auto values = activate(std::span(out.raw).subspan(t * channels, channels), Activation::silu, math);
                if (!values) {
                    fail_owned(std::move(values).error());
                }
                std::copy(values->begin(), values->end(), out.activated.begin() + t * channels);
            }
        }
        return out;
    });
}

Result<std::vector<float>>
gdn_l2_norm(std::span<const float> input, uint64_t head_dim, float epsilon, RmsReduction reduction) {
    return attempt([&] {
        require(!input.empty() && head_dim && input.size() % head_dim == 0 && std::isfinite(epsilon) && epsilon > 0,
                ErrorCode::invalid_argument,
                "Invalid recurrent L2 shape or epsilon");
        finite(input);
        require(reduction == RmsReduction::f32 || reduction == RmsReduction::f64_sum,
                ErrorCode::invalid_argument,
                "Unknown recurrent norm reduction");
        std::vector<float> out(input.size());
        for (size_t start = 0; start < input.size(); start += head_dim) {
            if (reduction == RmsReduction::f64_sum) {
                auto normalized = rms_norm(
                    input.subspan(start, head_dim), {}, epsilon / static_cast<float>(head_dim), Gain::none, reduction);
                if (!normalized) {
                    fail_owned(std::move(normalized).error());
                }
                const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
                for (size_t d = 0; d < head_dim; ++d) {
                    out[start + d] = (*normalized)[d] * scale;
                }
                continue;
            }
            float sum = 0;
            for (uint64_t d = 0; d < head_dim; ++d) {
                sum += input[start + d] * input[start + d];
            }
            const float denom = sum + epsilon;
            require(std::isfinite(denom), ErrorCode::numerical, "Recurrent L2 norm overflow");
            const float scale = 1.0f / std::sqrt(denom);
            for (uint64_t d = 0; d < head_dim; ++d) {
                out[start + d] = input[start + d] * scale;
            }
        }
        finite(out);
        return out;
    });
}

Result<DeltaGates> delta_gates(std::span<const float> alpha, std::span<const float> beta_logits,
                               std::span<const float> dt_bias, std::span<const float> negative_a, PointwiseMath math) {
    return attempt([&] {
        require(math == PointwiseMath::stable || math == PointwiseMath::arm_vector,
                ErrorCode::invalid_argument,
                "Unknown recurrent gate math");
        require(!alpha.empty() && !dt_bias.empty() && alpha.size() == beta_logits.size() &&
                    negative_a.size() == dt_bias.size() && alpha.size() % dt_bias.size() == 0,
                ErrorCode::invalid_argument,
                "Recurrent gate shape mismatch");
        finite(alpha);
        finite(beta_logits);
        finite(dt_bias);
        finite(negative_a);
        require(std::ranges::all_of(negative_a, [](float a) { return a < 0; }),
                ErrorCode::invalid_argument,
                "GGUF recurrent A must already be negative exp(A_log)");
        DeltaGates out{std::vector<float>(alpha.size()), std::vector<float>(alpha.size())};
        if (math == PointwiseMath::arm_vector) {
            std::vector<float> biased(alpha.size());
            for (size_t i = 0; i < alpha.size(); ++i) {
                biased[i] = alpha[i] + dt_bias[i % dt_bias.size()];
            }
            auto softplus = activate(biased, Activation::softplus, math),
                 gates = activate(beta_logits, Activation::sigmoid, math);
            if (!softplus) {
                fail_owned(std::move(softplus).error());
            }
            if (!gates) {
                fail_owned(std::move(gates).error());
            }
            out.beta = std::move(*gates);
            for (size_t i = 0; i < alpha.size(); ++i) {
                out.log_decay[i] = negative_a[i % dt_bias.size()] * (*softplus)[i];
            }
            finite(out.log_decay);
            return out;
        }
        for (size_t i = 0; i < alpha.size(); ++i) {
            const auto h = i % dt_bias.size();
            const float x = alpha[i] + dt_bias[h];
            require(std::isfinite(x), ErrorCode::numerical, "Recurrent alpha bias overflow");
            const float softplus = std::max(x, 0.0f) + std::log1p(std::exp(-std::abs(x)));
            out.log_decay[i] = negative_a[h] * softplus;
            out.beta[i] = sigmoid(beta_logits[i]);
        }
        finite(out.log_decay);
        return out;
    });
}

Result<DeltaOutput> gated_delta(DeltaShape s, std::span<const float> q, std::span<const float> k,
                                std::span<const float> v, std::span<const float> log_decay, std::span<const float> beta,
                                std::span<const float> initial_state, DotReduction reduction) {
    return attempt([&] {
        require(reduction == DotReduction::sequential_f32 || reduction == DotReduction::arm_fma16,
                ErrorCode::invalid_argument,
                "Unknown recurrent dot reduction");
        require(s.tokens && s.key_heads && s.value_heads && s.head_dim && s.value_heads % s.key_heads == 0,
                ErrorCode::invalid_argument,
                "Invalid GatedDeltaNet dimensions");
        const auto qrow = checked_mul(s.key_heads, s.head_dim), vrow = checked_mul(s.value_heads, s.head_dim);
        const auto qn = count(checked_mul(s.tokens, qrow)), vn = count(checked_mul(s.tokens, vrow));
        const auto gn = count(checked_mul(s.tokens, s.value_heads));
        const auto sn = count(checked_mul(vrow, s.head_dim));
        require(q.size() == qn && k.size() == qn && v.size() == vn && log_decay.size() == gn && beta.size() == gn &&
                    initial_state.size() == sn,
                ErrorCode::invalid_argument,
                "GatedDeltaNet span shape mismatch");
        finite(q);
        finite(k);
        finite(v);
        finite(log_decay);
        finite(beta);
        finite(initial_state);
        for (size_t i = 0; i < gn; ++i) {
            require(log_decay[i] <= 0 && beta[i] >= 0 && beta[i] <= 1,
                    ErrorCode::invalid_argument,
                    "GatedDeltaNet decay or beta outside model domain");
        }
        DeltaOutput out{std::vector<float>(vn), std::vector<float>(initial_state.begin(), initial_state.end())};
        const float scale = 1.0f / std::sqrt(static_cast<float>(s.head_dim));
        for (uint64_t t = 0; t < s.tokens; ++t) {
            for (uint64_t h = 0; h < s.value_heads; ++h) {
                const auto key_head = s.grouped_value_heads ? h / (s.value_heads / s.key_heads) : h % s.key_heads;
                const auto qbase = t * qrow + key_head * s.head_dim;
                const auto vbase = t * vrow + h * s.head_dim;
                const auto sbase = h * s.head_dim * s.head_dim;
                const auto gate = t * s.value_heads + h;
                const float decay = std::exp(log_decay[gate]);
                for (uint64_t j = 0; j < s.head_dim; ++j) {
                    const auto row = sbase + j * s.head_dim;
                    if (reduction == DotReduction::arm_fma16) {
                        auto state_row = std::span(out.state).subspan(row, s.head_dim);
                        for (float& value : state_row) {
                            value *= decay;
                        }
                        const auto key = k.subspan(qbase, s.head_dim), query = q.subspan(qbase, s.head_dim);
                        const float prediction = detail::dot_unchecked(state_row, key, reduction);
                        const float delta = (v[vbase + j] - prediction) * beta[gate];
                        require(std::isfinite(delta), ErrorCode::numerical, "GatedDeltaNet residual overflow");
                        for (size_t i = 0; i < s.head_dim; ++i) {
                            state_row[i] = std::fma(key[i], delta, state_row[i]);
                        }
                        out.values[vbase + j] = detail::dot_unchecked(state_row, query, reduction) * scale;
                        continue;
                    }
                    float prediction = 0;
                    for (uint64_t i = 0; i < s.head_dim; ++i) {
                        out.state[row + i] *= decay;
                        prediction += out.state[row + i] * k[qbase + i];
                    }
                    const float delta = (v[vbase + j] - prediction) * beta[gate];
                    require(std::isfinite(delta), ErrorCode::numerical, "GatedDeltaNet residual overflow");
                    float output = 0;
                    for (uint64_t i = 0; i < s.head_dim; ++i) {
                        out.state[row + i] += delta * k[qbase + i];
                        output += out.state[row + i] * q[qbase + i];
                    }
                    out.values[vbase + j] = output * scale;
                }
            }
        }
        finite(out.state);
        finite(out.values);
        return out;
    });
}
} // namespace engine::cpu
