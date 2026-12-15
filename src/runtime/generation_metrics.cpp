/**
 * @file
 * @brief 主机生成时钟、原控制器装饰及macOS进程账本；不改模型算术或设备提交。
 */
#include <chrono>
#include <cstddef>
#include <mach/mach.h>

#include "kernstride/generation_metrics.hpp"

namespace engine {
uint64_t generation_steady_nanoseconds() noexcept {
    static_assert(std::chrono::steady_clock::is_steady);
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

GenerationMemory generation_process_memory() noexcept {
    task_vm_info_data_t info{};
    auto count = TASK_VM_INFO_COUNT;
    const auto code = ::task_info(::mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info), &count);
    GenerationMemory result{code, count, {}, {}, {}};
    if (code != KERN_SUCCESS) {
        return result;
    }
    const auto available = static_cast<size_t>(count) * sizeof(natural_t);
    if (available >= offsetof(task_vm_info_data_t, resident_size_peak) + sizeof(info.resident_size_peak)) {
        result.resident_peak_bytes = info.resident_size_peak;
    }
    if (available >= offsetof(task_vm_info_data_t, phys_footprint) + sizeof(info.phys_footprint)) {
        result.footprint_current_bytes = info.phys_footprint;
    }
    if (available >=
            offsetof(task_vm_info_data_t, ledger_phys_footprint_peak) + sizeof(info.ledger_phys_footprint_peak) &&
        info.ledger_phys_footprint_peak >= 0) {
        result.footprint_peak_bytes = static_cast<uint64_t>(info.ledger_phys_footprint_peak);
    }
    return result;
}

GenerationMetrics::GenerationMetrics(Clock clock, Memory memory) : clock_(clock), memory_(memory) {
    require(clock_ && memory_, ErrorCode::invalid_argument, "Metrics needs clock and memory readers");
    request_start_ = last_ = clock_();
}

uint64_t GenerationMetrics::read() {
    if (failed_ || reading_) {
        failed_ = true;
        fail(ErrorCode::invalid_argument, "Generation metrics invalidated or reentered clock");
    }
    reading_ = true;
    const auto value = clock_(); // 读取器声明noexcept；返回后再检查其同步回调是否使计量失效。
    reading_ = false;
    try {
        require(!failed_, ErrorCode::invalid_argument, "Generation metrics invalidated during clock callback");
        require(value >= last_, ErrorCode::invalid_argument, "Generation metrics clock went backwards");
    }
    catch (...) {
        failed_ = true;
        throw;
    }
    last_ = value;
    return value;
}

template <class Consumer, class Observer, class Generate>
Result<GenerationResult>
GenerationMetrics::run(std::span<const uint32_t> prompt, const GenerationConfig& config, const Consumer& consume,
                       const Observer& observe, Generate generate, const PrefixGenerationConsumer& prefix) {
    const auto dispatch = [&](const Consumer& c, const Observer& o, const PrefixGenerationConsumer& p) {
        if constexpr (std::invocable<Generate,
                                     decltype(prompt),
                                     const GenerationConfig&,
                                     const Consumer&,
                                     const Observer&,
                                     const PrefixGenerationConsumer&>) {
            return generate(prompt, config, c, o, p);
        } else {
            return generate(prompt, config, c, o);
        }
    };
    // 外层attempt只转换计量自身的Failure/bad_alloc；内层Result直接移动，保留原后端错误而不重新复制。
    auto outer = attempt([&]() -> Result<GenerationResult> {
        require(!started_ && !closed_ && !failed_, ErrorCode::invalid_argument, "Metrics records only one generation");
        started_ = true;
        prompt_tokens_ = prompt.size();
        generation_start_ = read();
        if (!consume) {
            failed_ = true;
            return dispatch(consume, observe, prefix);
        }
        const Consumer measured_consume = [&](uint32_t token, bool want) {
            const auto begin = read();
            auto result = consume(token, want);
            if (result) {
                const auto elapsed = read() - begin;
                auto& total = consumed_ < prompt_tokens_ ? prefill_ns_ : decode_ns_;
                total = checked_add(total, elapsed);
                consumed_ = checked_add(consumed_, 1);
            }
            return result;
        };
        PrefixGenerationConsumer measured_prefix;
        if (prefix) {
            measured_prefix = [&](uint32_t token) {
                const auto begin = read();
                auto result = prefix(token);
                if (result) {
                    prefill_ns_ = checked_add(prefill_ns_, read() - begin);
                    consumed_ = checked_add(consumed_, 1);
                }
                return result;
            };
        }
        const Observer measured_observe = [&](const auto& selection) {
            const auto begin = read();
            require(selection.index == selected_ && selection.consumed_count == consumed_,
                    ErrorCode::invalid_argument,
                    "Metrics selection accounting differs");
            if (!first_) {
                first_ = begin;
            }
            selected_ = checked_add(selected_, 1);
            if (observe) {
                observe(selection);
            }
            observer_ns_ = checked_add(observer_ns_, read() - begin);
        };
        auto result = dispatch(measured_consume, measured_observe, measured_prefix);
        if (!result) {
            failed_ = true;
            return result;
        }
        generation_end_ = read();
        require(first_ && consumed_ == result->consumed_count && selected_ == result->selected_ids.size() &&
                    consumed_ == checked_add(prompt_tokens_, selected_ - 1),
                ErrorCode::invalid_argument,
                "Metrics complete generation accounting differs");
        emitted_ = result->emitted_ids.size();
        completed_ = true;
        return result;
    });
    if (!outer) {
        failed_ = true;
        return std::unexpected(std::move(outer).error());
    }
    return std::move(*outer);
}

Result<GenerationResult>
GenerationMetrics::logits(std::span<const uint32_t> prompt, const GenerationConfig& config,
                          const GenerationConsumer& consume, const GenerationObserver& observe) {
    return run(prompt, config, consume, observe, generate_greedy);
}

Result<GenerationResult>
GenerationMetrics::selected(std::span<const uint32_t> prompt, const GenerationConfig& config,
                            const SelectedGenerationConsumer& consume, const SelectedGenerationObserver& observe,
                            const PrefixGenerationConsumer& prefix) {
    return run(prompt, config, consume, observe, generate_greedy_selected, prefix);
}

Result<GenerationResult>
GenerationMetrics::selected_chunked(std::span<const uint32_t> prompt, const GenerationConfig& config,
                                    const SelectedGenerationConsumer& consume,
                                    const ChunkPrefixGenerationConsumer& prefix_chunk, uint32_t chunk,
                                    const SelectedGenerationObserver& observe,
                                    const ChunkTailGenerationConsumer& tail) {
    const auto dispatch = [&](std::span<const uint32_t> p,
                              const GenerationConfig& c,
                              const SelectedGenerationConsumer& step,
                              const SelectedGenerationObserver& o) {
        ChunkPrefixGenerationConsumer measured;
        if (prefix_chunk) {
            measured = [&](std::span<const uint32_t> tokens) {
                const auto begin = read();
                auto result = prefix_chunk(tokens);
                if (result) {
                    prefill_ns_ = checked_add(prefill_ns_, read() - begin);
                    consumed_ = checked_add(consumed_, tokens.size());
                }
                return result;
            };
        }
        ChunkTailGenerationConsumer measured_tail;
        if (tail) {
            measured_tail = [&](std::span<const uint32_t> tokens) {
                const auto begin = read();
                auto result = tail(tokens);
                if (result) {
                    prefill_ns_ = checked_add(prefill_ns_, read() - begin);
                    consumed_ = checked_add(consumed_, tokens.size());
                }
                return result;
            };
        }
        return generate_greedy_selected_chunked(p, c, step, measured, chunk, o, measured_tail);
    };
    return run(prompt, config, consume, observe, dispatch);
}
void GenerationMetrics::visible_output(uint64_t bytes) {
    if (!bytes) {
        return;
    }
    try {
        require(
            first_ && !failed_ && !closed_, ErrorCode::invalid_argument, "Visible output outside measured generation");
        if (!visible_) {
            visible_ = read();
        }
    }
    catch (...) {
        failed_ = true;
        throw;
    }
}

Result<json::Value> GenerationMetrics::finish(bool diagnostic_export) {
    return attempt([&] {
        require(completed_ && !failed_ && !closed_, ErrorCode::invalid_argument, "Cannot finish incomplete metrics");
        closed_ = true; // 在任何外部读取器之前占用唯一报告，失败也不重采样或重试。
        const auto close = read();
        const auto memory = memory_();
        require(!failed_, ErrorCode::invalid_argument, "Generation metrics invalidated during memory callback");
        using V = json::Value;
        const auto maybe = [](std::optional<uint64_t> value) { return value ? json::number(*value) : V{}; };
        const auto rate = [](uint64_t tokens, uint64_t ns) {
            return tokens && ns ? json::number(static_cast<double>(tokens) * 1e9 / static_cast<double>(ns)) : V{};
        };
        const auto decoded = consumed_ - prompt_tokens_;
        return V(V::Object{
            {"schema", V(std::string("engine-generation-metrics-v1"))},
            {"clock", V(std::string("std::chrono::steady_clock"))},
            {"time_unit", V(std::string("nanoseconds"))},
            {"cache_state", V(std::string("not_controlled"))},
            {"performance_acceptance", V(std::string("unverified"))},
            {"diagnostic_export", V(diagnostic_export)},
            {"prompt_tokens", json::number(prompt_tokens_)},
            {"decode_consumed_tokens", json::number(decoded)},
            {"selected_tokens_including_EOG", json::number(selected_)},
            {"emitted_tokens_excluding_EOG", json::number(emitted_)},
            {"setup_ns", json::number(generation_start_ - request_start_)},
            {"generation_wall_ns", json::number(generation_end_ - generation_start_)},
            {"decode_wall_ns", json::number(generation_end_ - *first_)},
            {"decode_wall_consumed_tokens_per_second", rate(decoded, generation_end_ - *first_)},
            {"prefill_until_first_selection_ns", json::number(*first_ - generation_start_)},
            {"request_to_first_selection_ns", json::number(*first_ - request_start_)},
            {"request_to_first_visible_bytes_ns", visible_ ? json::number(*visible_ - request_start_) : V{}},
            {"request_to_outputs_closed_ns", json::number(close - request_start_)},
            {"prefill_backend_ns", json::number(prefill_ns_)},
            {"decode_backend_ns", json::number(decode_ns_)},
            {"observer_ns", json::number(observer_ns_)},
            {"prefill_backend_tokens_per_second", rate(prompt_tokens_, prefill_ns_)},
            {"decode_backend_tokens_per_second", rate(decoded, decode_ns_)},
            {"process_memory_scope", V(std::string("process lifetime ledger as of outputs closed; not GPU total"))},
            {"memory_kernel_status", json::number(static_cast<int64_t>(memory.kernel_status))},
            {"memory_returned_words", json::number(static_cast<uint64_t>(memory.returned_words))},
            {"process_resident_peak_bytes", maybe(memory.resident_peak_bytes)},
            {"process_footprint_peak_bytes", maybe(memory.footprint_peak_bytes)},
            {"process_footprint_current_bytes", maybe(memory.footprint_current_bytes)}});
    });
}

Result<GenerationResult> generate_greedy_measured(std::span<const uint32_t> prompt, const GenerationConfig& config,
                                                  const GenerationConsumer& consume, const GenerationObserver& observe,
                                                  GenerationMetrics* metrics) {
    return metrics ? metrics->logits(prompt, config, consume, observe)
                   : generate_greedy(prompt, config, consume, observe);
}

Result<GenerationResult>
generate_greedy_selected_measured(std::span<const uint32_t> prompt, const GenerationConfig& config,
                                  const SelectedGenerationConsumer& consume, const SelectedGenerationObserver& observe,
                                  GenerationMetrics* metrics, const PrefixGenerationConsumer& prefix) {
    return metrics ? metrics->selected(prompt, config, consume, observe, prefix)
                   : generate_greedy_selected(prompt, config, consume, observe, prefix);
}
} // namespace engine
