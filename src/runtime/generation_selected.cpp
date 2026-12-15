/**
 * @file
 * @brief 直接使用后端贪心ID的同步生成循环，保留完整停止和位置契约。 */
#include <algorithm>
#include <bit>

#include "kernstride/generation_selected.hpp"

namespace engine {
namespace {
    /**
     * @brief 提取成功值并保留后端原始错误。
     * @tparam T 成功类型。
     * @param result 后端返回值。
     * @return 成功值。 */
    template <class T>
    T take(Result<T> result) {
        if (!result) {
            fail_owned(std::move(result).error());
        }
        return std::move(*result);
    }
} // namespace

/**
 * @brief 共用完整停止语义与前置验证；两种prefix协议分别显式选择。
 * @param prompt 全提示。
 * @param config 限制。
 * @param consume 单步选择。
 * @param observe 通知。
 * @param prefix 旧单词元prefix。
 * @param batch 整块prefix。
 * @param rows 最大批宽。
 * @param tail 可选末批末行选择。
 * @return 原结果。 */
static Result<GenerationResult>
selected_impl(std::span<const uint32_t> prompt, const GenerationConfig& config,
              const SelectedGenerationConsumer& consume, const SelectedGenerationObserver& observe,
              const PrefixGenerationConsumer& prefix, const ChunkPrefixGenerationConsumer& batch, uint32_t rows,
              const ChunkTailGenerationConsumer& tail) {
    try {
        return attempt([&] {
            require(config.vocab_size && config.capacity && config.max_tokens && !prompt.empty() &&
                        prompt.size() <= config.capacity && bool(consume),
                    ErrorCode::invalid_argument,
                    "Invalid selected generation configuration/prompt");
            for (const auto id : prompt) {
                require(id < config.vocab_size, ErrorCode::invalid_argument, "Prompt ID out of range");
            }
            std::vector<uint32_t> eog(config.end_tokens.begin(), config.end_tokens.end());
            std::ranges::sort(eog);
            require(std::ranges::adjacent_find(eog) == eog.end(), ErrorCode::invalid_argument, "Duplicate EOG ID");
            for (const auto id : eog) {
                require(id < config.vocab_size, ErrorCode::invalid_argument, "EOG ID out of range");
            }
            require(!batch || rows == 1 || rows == 8 || (rows >= 32 && rows <= 4096 && std::has_single_bit(rows)),
                    ErrorCode::invalid_argument,
                    "Invalid prefix chunk width");
            GenerationResult result;
            const auto append = [&](uint32_t id, bool want_selection) {
                require(result.consumed_count < config.capacity,
                        ErrorCode::bounds,
                        "Selected generation consume beyond capacity");
                auto step = take(consume(id, want_selection));
                const auto expected = checked_add(result.consumed_count, 1);
                require(step.next_position == expected,
                        ErrorCode::invalid_argument,
                        "Backend position mismatch; empty backend required");
                if (want_selection) {
                    require(step.token < config.vocab_size,
                            ErrorCode::invalid_argument,
                            "Backend selected ID out of range");
                }
                result.consumed_count = expected;
                return step;
            };
            const size_t before_last = prompt.size() - 1;
            const size_t prefix_count = tail ? before_last / rows * rows : before_last;
            for (size_t i = 0; i < prefix_count;) {
                if (batch) {
                    const auto count = std::min<size_t>(rows, prefix_count - i);
                    const auto next = take(batch(prompt.subspan(i, count)));
                    require(next == checked_add(result.consumed_count, count),
                            ErrorCode::invalid_argument,
                            "Chunk prefix backend position mismatch; empty backend required");
                    result.consumed_count = next;
                    i += count;
                    continue;
                }
                if (prefix) {
                    const auto next = take(prefix(prompt[i]));
                    require(next == checked_add(result.consumed_count, 1),
                            ErrorCode::invalid_argument,
                            "Prefix backend position mismatch; empty backend required");
                    result.consumed_count = next;
                } else {
                    (void)append(prompt[i], false);
                }
                ++i;
            }
            SelectedGenerationStep step;
            if (tail) {
                step = take(tail(prompt.subspan(prefix_count)));
                require(step.next_position == prompt.size() && step.token < config.vocab_size,
                        ErrorCode::invalid_argument,
                        "Tail batch position or selected ID mismatch");
                result.consumed_count = step.next_position;
            } else {
                step = append(prompt.back(), true);
            }
            for (;;) {
                const auto selected = step.token;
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
                    observe({result.selected_ids.size() - 1, selected, is_eog, result.consumed_count, stop});
                }
                if (stop) {
                    result.stop = *stop;
                    require(result.consumed_count == checked_add(prompt.size(), result.selected_ids.size() - 1),
                            ErrorCode::invalid_argument,
                            "Selected generation accounting mismatch");
                    return result;
                }
                step = append(selected, true);
            }
        });
    }
    catch (const std::exception& e) {
        return unexpected_error(
            [&] { return Error{ErrorCode::io, std::string("Selected generation callback failed: ") + e.what()}; });
    }
    catch (...) {
        return unexpected_error(ErrorCode::io, "Selected generation callback threw unknown exception");
    }
}

Result<GenerationResult>
generate_greedy_selected(std::span<const uint32_t> prompt, const GenerationConfig& config,
                         const SelectedGenerationConsumer& consume, const SelectedGenerationObserver& observe,
                         const PrefixGenerationConsumer& prefix) {
    return selected_impl(prompt, config, consume, observe, prefix, {}, 1, {});
}

Result<GenerationResult>
generate_greedy_selected_chunked(std::span<const uint32_t> prompt, const GenerationConfig& config,
                                 const SelectedGenerationConsumer& consume,
                                 const ChunkPrefixGenerationConsumer& prefix_chunk, uint32_t chunk,
                                 const SelectedGenerationObserver& observe, const ChunkTailGenerationConsumer& tail) {
    if (!prefix_chunk) {
        return unexpected_error(ErrorCode::invalid_argument, "Chunk prefix callback required");
    }
    return selected_impl(prompt, config, consume, observe, {}, prefix_chunk, chunk, tail);
}
} // namespace engine
