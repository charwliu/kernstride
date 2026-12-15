/**
 * @file
 * @brief 稳定 softmax top-k 路由、专家输出加权和与共享专家门控实现。
 */
#include <algorithm>
#include <cfenv>
#include <cmath>
#include <limits>
#include <numeric>
#include "../math/exp_internal.hpp"
#include "kernstride/moe_routing.hpp"

namespace engine::moe {
namespace {

    /**
     * @brief 校验 MoE 数值输入均为有限 F32。
     * @param values 待检查的输入视图。
     * @throws Failure 存在非有限值时抛出 numerical 错误。
     */
    void finite(std::span<const float> values) {
        require(std::all_of(values.begin(), values.end(), [](float x) { return std::isfinite(x); }),
                ErrorCode::numerical,
                "MoE input contains a non-finite value");
    }
} // namespace

Result<Selection> route(std::span<const float> logits, size_t top_k, RoutingMath math, WeightPolicy policy) {
    return route(logits, top_k, math, policy, ExpertOrder::probability_then_id);
}

Result<Selection>
route(std::span<const float> logits, size_t top_k, RoutingMath math, WeightPolicy policy, ExpertOrder order) {
    return attempt([&] {
        require(!logits.empty() && logits.size() <= 256 && top_k > 0 && top_k <= logits.size(),
                ErrorCode::invalid_argument,
                "MoE routing requires 1 <= top_k <= experts <= 256");
        require(math == RoutingMath::stable || math == RoutingMath::arm_vector,
                ErrorCode::invalid_argument,
                "Unknown routing math");
        require(math != RoutingMath::arm_vector || std::fegetround() == FE_TONEAREST,
                ErrorCode::unsupported,
                "ARM routing requires nearest-even rounding");
        require(policy == WeightPolicy::normalized_selected || policy == WeightPolicy::original_probability,
                ErrorCode::invalid_argument,
                "Unknown MoE weight policy");
        require(order == ExpertOrder::probability_then_id || order == ExpertOrder::llvm23_reference_argsort,
                ErrorCode::invalid_argument,
                "Unknown expert order policy");
        finite(logits);
        Selection out;
        out.probabilities.resize(logits.size());
        out.experts.resize(logits.size());
        std::iota(out.experts.begin(), out.experts.end(), uint32_t{0});
        const float maximum = *std::max_element(logits.begin(), logits.end());
        if (math == RoutingMath::stable) {
            double sum = 0;
            for (size_t i = 0; i < logits.size(); ++i) {
                // 以 double 做差，避免两个极端有限 F32 logit 相减溢出。
                const auto value =
                    static_cast<float>(std::exp(static_cast<double>(logits[i]) - static_cast<double>(maximum)));
                out.probabilities[i] = value;
                sum += value;
            }
            for (float& p : out.probabilities) {
                p = static_cast<float>(static_cast<double>(p) / sum);
            }
        } else {
            double sum = 0;
            size_t i = 0;
            for (; i + 3 < logits.size(); i += 4) {
                for (size_t j = 0; j < 4; ++j) {
                    out.probabilities[i + j] = math_detail::vector_exp(logits[i + j] - maximum);
                }
                const auto* p = out.probabilities.data() + i;
                sum += static_cast<double>((p[0] + p[1]) + (p[2] + p[3]));
            }
            for (; i < logits.size(); ++i) {
                out.probabilities[i] = std::exp(logits[i] - maximum);
                sum += static_cast<double>(out.probabilities[i]);
            }
            const auto inverse = static_cast<float>(1.0 / sum);
            for (float& p : out.probabilities) {
                p *= inverse;
            }
        }
        if (order == ExpertOrder::llvm23_reference_argsort) {
            // 参考对完整索引数组std::sort；不得换为partial_sort或增加次级编号比较。
            std::sort(out.experts.begin(), out.experts.end(), [&](uint32_t a, uint32_t b) {
                return out.probabilities[a] > out.probabilities[b];
            });
        } else {
            std::partial_sort(out.experts.begin(),
                              out.experts.begin() + static_cast<int32_t>(top_k),
                              out.experts.end(),
                              [&](uint32_t a, uint32_t b) {
                                  return out.probabilities[a] > out.probabilities[b] ||
                                         (out.probabilities[a] == out.probabilities[b] && a < b);
                              });
        }
        out.experts.resize(top_k);
        out.weights.reserve(top_k);
        float selected_sum = 0;
        if (math == RoutingMath::arm_vector) {
            double sum = 0;
            for (const auto i : out.experts) {
                sum += static_cast<double>(out.probabilities[i]);
            }
            selected_sum = static_cast<float>(sum);
        } else {
            for (const auto i : out.experts) {
                selected_sum += out.probabilities[i];
            }
        }
        // 专家数不超过 256 时，最大概率至少为 1/256，因此当前配置不会触发上游 2^-14 的分母下限。
        for (const auto i : out.experts) {
            out.weights.push_back(policy == WeightPolicy::original_probability ? out.probabilities[i]
                                                                               : out.probabilities[i] / selected_sum);
        }
        return out;
    });
}

Result<std::vector<float>> weighted_sum(std::span<const float> expert_outputs, std::span<const float> weights,
                                        size_t hidden, WeightPolicy policy) {
    return attempt([&] {
        require(hidden > 0 && !weights.empty() && weights.size() <= 256,
                ErrorCode::invalid_argument,
                "MoE aggregation requires nonempty dimensions and <=256 experts");
        require(hidden <= std::numeric_limits<size_t>::max() / weights.size() &&
                    expert_outputs.size() == hidden * weights.size(),
                ErrorCode::invalid_argument,
                "MoE expert output shape mismatch");
        require(policy == WeightPolicy::normalized_selected || policy == WeightPolicy::original_probability,
                ErrorCode::invalid_argument,
                "Unknown MoE weight policy");
        finite(expert_outputs);
        finite(weights);
        double total = 0;
        for (const float w : weights) {
            require(w >= 0 && w <= 1, ErrorCode::invalid_argument, "MoE weight outside [0,1]");
            total += w;
        }
        const double tolerance = static_cast<double>(weights.size()) * std::numeric_limits<float>::epsilon();
        require(policy == WeightPolicy::normalized_selected ? std::abs(total - 1.0) <= tolerance
                                                            : total <= 1.0 + tolerance,
                ErrorCode::invalid_argument,
                "MoE weights violate the selected probability policy");
        std::vector<float> out(hidden, 0.0f);
        for (size_t e = 0; e < weights.size(); ++e) {
            for (size_t d = 0; d < hidden; ++d) {
                out[d] += weights[e] * expert_outputs[e * hidden + d];
            }
        }
        finite(out);
        return out;
    });
}

Result<std::vector<float>> gated_shared(std::span<const float> shared_output, float gate_logit) {
    return attempt([&] {
        require(!shared_output.empty(), ErrorCode::invalid_argument, "Empty shared expert output");
        finite(shared_output);
        finite(std::span(&gate_logit, 1));
        // 对绝对值取负后求指数，使最大的正负有限 F32 输入也不会导致指数上溢。
        const float e = std::exp(-std::abs(gate_logit));
        const float gate = gate_logit >= 0 ? 1.0f / (1.0f + e) : e / (1.0f + e);
        std::vector<float> out(shared_output.size());
        for (size_t d = 0; d < out.size(); ++d) {
            out[d] = gate * shared_output[d];
        }
        return out;
    });
}
} // namespace engine::moe
