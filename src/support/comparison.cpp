/** @file
 * @brief 显式门限的完整F32比较和CPU F64词表诊断，不改变模型算术配置。
 */
#include <algorithm>
#include <bit>
#include <cfenv>
#include <cmath>
#include <limits>
#include <numeric>

#include "kernstride/comparison.hpp"

namespace engine::validation {
namespace {
    /**
     * @brief 检查完整逻辑形状、元素数及唯一轴名。
     * @param view 借用视图。
     */
    void validate(TensorView view) {
        require(!view.values.empty() && view.shape.size() == view.axes.size(),
                ErrorCode::invalid_argument,
                "Expected nonempty tensor and complete axes");
        uint64_t elements = 1;
        for (size_t i = 0; i < view.shape.size(); ++i) {
            require(view.shape[i] > 0 && !view.axes[i].empty() && view.axes[i].find('\0') == std::string_view::npos,
                    ErrorCode::invalid_argument,
                    "Expected positive shape and nonempty axis name");
            require(std::ranges::find(view.axes.first(i), view.axes[i]) == view.axes.first(i).end(),
                    ErrorCode::invalid_argument,
                    "Duplicate tensor axis name");
            elements = checked_mul(elements, view.shape[i]);
        }
        require(
            elements == view.values.size(), ErrorCode::invalid_argument, "Tensor shape and complete data size differ");
    }

    /**
     * @brief 检查显式策略，禁止非有限、负数或被忽略的门限字段。
     * @param policy 判定策略。
     */
    void validate(const Policy& policy) {
        require(policy.infinity == Infinity::reject || policy.infinity == Infinity::matching_masks,
                ErrorCode::invalid_argument,
                "Unknown infinity policy");
        if (policy.threshold) {
            const auto& t = *policy.threshold;
            require((t.mode == Mode::bitwise || t.mode == Mode::absolute_relative) && std::isfinite(t.atol) &&
                        std::isfinite(t.rtol) && t.atol >= 0 && t.rtol >= 0 &&
                        (t.mode != Mode::bitwise || (t.atol == 0 && t.rtol == 0)),
                    ErrorCode::invalid_argument,
                    "Invalid explicit comparison threshold");
        }
    }
} // namespace

Result<Report> compare(TensorView actual, TensorView reference, const Policy& policy) {
    return attempt([&] {
        require(std::fegetround() == FE_TONEAREST, ErrorCode::unsupported, "Comparison requires nearest-even");
        validate(actual);
        validate(reference);
        validate(policy);
        require(std::ranges::equal(actual.shape, reference.shape) && std::ranges::equal(actual.axes, reference.axes),
                ErrorCode::invalid_argument,
                "Actual/reference tensor shape or axes differ");
        Report out;
        out.elements = actual.values.size();
        out.status = policy.threshold ? Status::passed : Status::unverified;
        double square_sum = 0;
        for (size_t i = 0; i < out.elements; ++i) {
            const auto a = actual.values[i], r = reference.values[i];
            const bool same_bits = std::bit_cast<uint32_t>(a) == std::bit_cast<uint32_t>(r);
            if (!same_bits && !out.first_bit_difference) {
                out.first_bit_difference = i;
            }
            out.actual_nan += std::isnan(a);
            out.reference_nan += std::isnan(r);
            out.actual_infinity += std::isinf(a);
            out.reference_infinity += std::isinf(r);
            auto accepted = false;
            auto reason = Reason::nonfinite;
            if (std::isfinite(a) && std::isfinite(r)) {
                ++out.finite_pairs;
                const auto error = std::abs(static_cast<double>(a) - static_cast<double>(r));
                const auto relative = error / std::max(std::abs(static_cast<double>(r)),
                                                       static_cast<double>(std::numeric_limits<float>::min()));
                square_sum = std::fma(error, error, square_sum);
                if (!out.maximum_absolute_error || error > *out.maximum_absolute_error) {
                    out.maximum_absolute_error = error;
                    out.maximum_absolute_index = i;
                }
                out.maximum_relative_error = std::max(out.maximum_relative_error.value_or(0), relative);
                if (policy.threshold) {
                    const auto& t = *policy.threshold;
                    if (t.mode == Mode::bitwise) {
                        accepted = same_bits;
                        reason = Reason::bits;
                    } else {
                        const double relative_bound = t.rtol * std::abs(static_cast<double>(r));
                        const double bound = t.atol + relative_bound;
                        require(std::isfinite(relative_bound) && std::isfinite(bound),
                                ErrorCode::overflow,
                                "Explicit comparison threshold arithmetic overflow");
                        accepted = error <= bound;
                        reason = Reason::tolerance;
                    }
                }
            } else {
                accepted = policy.infinity == Infinity::matching_masks && std::isinf(a) && std::isinf(r) && same_bits;
            }
            if (policy.threshold && !accepted) {
                ++out.failed_elements;
                out.status = Status::failed;
                if (!out.first_failure) {
                    out.first_failure = Mismatch{i, reason};
                }
            }
        }
        if (out.finite_pairs) {
            out.rmse = std::sqrt(square_sum / static_cast<double>(out.finite_pairs));
        }
        return out;
    });
}

Result<std::vector<double>> log_softmax(std::span<const float> logits, bool allow_negative_infinity) {
    return attempt([&] {
        require(std::fegetround() == FE_TONEAREST, ErrorCode::unsupported, "Log-softmax requires nearest-even");
        require(!logits.empty(), ErrorCode::invalid_argument, "Expected complete nonempty vocabulary");
        double maximum = -std::numeric_limits<double>::infinity();
        for (const auto value : logits) {
            require(std::isfinite(value) ||
                        (allow_negative_infinity && value == -std::numeric_limits<float>::infinity()),
                    ErrorCode::numerical,
                    "Invalid vocabulary logit");
            maximum = std::max(maximum, static_cast<double>(value));
        }
        require(std::isfinite(maximum), ErrorCode::numerical, "Vocabulary contains only masked logits");
        // 保留一个精确的最大值项1，避免1+微小尾质量先舍入成1而把最高logprob伪成零。
        double tail = 0, correction = 0;
        auto anchor_skipped = false;
        for (const auto value : logits) {
            if (!anchor_skipped && static_cast<double>(value) == maximum) {
                anchor_skipped = true;
                continue;
            }
            const auto term = std::exp(static_cast<double>(value) - maximum);
            const auto total = tail + term;
            // 正项Neumaier补偿求和，完整词表中的弱项不因顺序或大尾部和而直接消失。
            correction += tail >= term ? (tail - total) + term : (term - total) + tail;
            tail = total;
        }
        const auto normalizer = std::log1p(tail + correction);
        std::vector<double> result;
        result.reserve(logits.size());
        for (const auto value : logits) {
            result.push_back((static_cast<double>(value) - maximum) - normalizer);
        }
        return result;
    });
}

Result<std::vector<Candidate>>
top_candidates(std::span<const float> logits, size_t count, bool allow_negative_infinity) {
    return attempt([&] {
        require(count > 0 && count <= logits.size(), ErrorCode::invalid_argument, "Invalid vocabulary candidate count");
        auto probability = log_softmax(logits, allow_negative_infinity);
        if (!probability) {
            fail_owned(std::move(probability).error());
        }
        std::vector<size_t> indices(logits.size());
        std::iota(indices.begin(), indices.end(), size_t{0});
        std::partial_sort(
            indices.begin(),
            indices.begin() + static_cast<std::vector<size_t>::difference_type>(count),
            indices.end(),
            [&](size_t a, size_t b) {
                return logits[a] > logits[b] || (logits[a] == logits[b] && a < b);
            });
        std::vector<Candidate> result;
        result.reserve(count);
        for (const auto index : std::span(indices).first(count)) {
            result.push_back({static_cast<uint64_t>(index), logits[index], (*probability)[index]});
        }
        return result;
    });
}
} // namespace engine::validation
