/**
 * @file
 * @brief 贪心选择、严格计数解析与不回写最终选择的生成循环。
 *
 */
#include <algorithm>
#include <charconv>
#include <cmath>

#include "kernstride/generation.hpp"

namespace engine {
namespace {
    /**
     * @brief 提取成功结果并保留原始错误。
     * @tparam T 值类型。
     * @param r 后端或算子结果。
     * @return 成功值。 */
    template <class T>
    T take(Result<T> r) {
        if (!r) {
            fail_owned(std::move(r).error());
        }
        return std::move(*r);
    }
} // namespace

std::string_view stop_reason_name(StopReason reason) noexcept {
    switch (reason) {
    case StopReason::eos:
        return "eos";
    case StopReason::max_tokens:
        return "max_tokens";
    case StopReason::context_limit:
        return "context_limit";
    }
    return "unknown";
}

Result<uint64_t> parse_positive_count(std::string_view text) {
    return attempt([&] {
        require(!text.empty() && std::ranges::all_of(text, [](char c) { return c >= '0' && c <= '9'; }),
                ErrorCode::invalid_argument,
                "Expected ASCII decimal positive integer");
        uint64_t value = 0;
        const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), value);
        require(ec == std::errc{} && end == text.data() + text.size() && value > 0,
                ErrorCode::invalid_argument,
                "Positive integer out of range");
        return value;
    });
}

Result<uint32_t> greedy_token(std::span<const float> logits) {
    return attempt([&] {
        require(!logits.empty() && logits.size() <= UINT32_MAX, ErrorCode::invalid_argument, "Invalid logits size");
        uint32_t selected = 0;
        for (size_t i = 0; i < logits.size(); ++i) {
            require(std::isfinite(logits[i]), ErrorCode::numerical, "Nonfinite generation logits");
            if (logits[i] > logits[selected]) {
                selected = static_cast<uint32_t>(i);
            }
        }
        return selected;
    });
}

Result<GenerationResult> generate_greedy(std::span<const uint32_t> prompt, const GenerationConfig& config,
                                         const GenerationConsumer& consume, const GenerationObserver& observe) {
    try {
        return attempt([&] {
            require(config.vocab_size > 0 && config.capacity > 0 && config.max_tokens > 0 && !prompt.empty() &&
                        prompt.size() <= config.capacity && static_cast<bool>(consume),
                    ErrorCode::invalid_argument,
                    "Invalid generation configuration/prompt");
            for (const auto id : prompt) {
                require(id < config.vocab_size, ErrorCode::invalid_argument, "Prompt ID out of range");
            }
            std::vector<uint32_t> eog(config.end_tokens.begin(), config.end_tokens.end());
            std::ranges::sort(eog);
            require(std::ranges::adjacent_find(eog) == eog.end(), ErrorCode::invalid_argument, "Duplicate EOG ID");
            for (const auto id : eog) {
                require(id < config.vocab_size, ErrorCode::invalid_argument, "EOG ID out of range");
            }
            GenerationResult result;
            const auto append = [&](uint32_t id, bool want_logits) {
                require(
                    result.consumed_count < config.capacity, ErrorCode::bounds, "Generation consume beyond capacity");
                auto step = take(consume(id, want_logits));
                const auto expected = checked_add(result.consumed_count, 1);
                require(step.next_position == expected,
                        ErrorCode::invalid_argument,
                        "Backend position mismatch; empty backend required");
                result.consumed_count = expected;
                if (want_logits) {
                    require(step.logits.size() == config.vocab_size,
                            ErrorCode::invalid_argument,
                            "Backend vocabulary size mismatch");
                }
                return step;
            };
            GenerationStep step;
            for (size_t i = 0; i < prompt.size(); ++i) {
                step = append(prompt[i], i == prompt.size() - 1);
            }
            for (;;) {
                const auto selected = take(greedy_token(step.logits));
                const bool is_eog = std::ranges::binary_search(eog, selected);
                result.selected_ids.push_back(selected);
                if (!is_eog) {
                    result.emitted_ids.push_back(selected);
                }
                std::optional<StopReason> stop;
                if (is_eog) {
                    stop = StopReason::eos;
                } else if (result.selected_ids.size() == config.max_tokens) {
                    stop = StopReason::max_tokens;
                } else if (result.consumed_count == config.capacity) {
                    stop = StopReason::context_limit;
                }
                if (observe) {
                    observe(
                        {result.selected_ids.size() - 1, selected, is_eog, result.consumed_count, stop, step.logits});
                }
                if (stop) {
                    result.stop = *stop;
                    require(result.consumed_count == checked_add(prompt.size(), result.selected_ids.size() - 1),
                            ErrorCode::invalid_argument,
                            "Generation accounting mismatch");
                    return result;
                }
                step = append(selected, true);
            }
        });
    }
    catch (const std::exception& e) {
        return unexpected_error(
            [&] { return Error{ErrorCode::io, std::string("Generation callback failed: ") + e.what()}; });
    }
    catch (...) {
        return unexpected_error(ErrorCode::io, "Generation callback threw unknown exception");
    }
}
} // namespace engine
