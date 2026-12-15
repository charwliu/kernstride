/** @file
 * @brief 确定性时钟复核真实两种控制器的计量、停止、输出和错误契约；不加载模型或GPU。
 */
#include <array>
#include <cmath>
#include <print>
#include <stdexcept>
#include <tuple>
#include "kernstride/generation_metrics.hpp"

namespace {
using namespace engine;
uint64_t checks = 0;                              ///< 已通过的断言数。
uint64_t now = 100;                               ///< 可控纳秒时间，不依赖调度和睡眠。
uint64_t clock_calls = 0;                         ///< 读取次数，用于证明空计量指针不读钟。
uint64_t memory_calls = 0;                        ///< 账本采样次数。
GenerationMemory memory_value;                    ///< 模拟内核可用及缺失字段。
using ReaderHook = void (*)() noexcept;           ///< 一次性同步回调，只用于验证读取器重入。
ReaderHook clock_hook = nullptr;                  ///< 下次时钟读取时执行。
ReaderHook memory_hook = nullptr;                 ///< 下次账本读取时执行。
GenerationMetrics* active = nullptr;              ///< 重入目标，仅在当前串行用例内有效。
std::optional<Result<json::Value>> nested_report; ///< 嵌套finish的实际结果。
std::optional<Result<bool>> nested_visible;       ///< 嵌套可见通知的实际结果。
/** @brief 从注入读取器尝试生成第二份报告；不得逃出noexcept读取器。 */
void report_hook() noexcept {
    nested_report.emplace(active->finish());
}
/** @brief 从注入时钟尝试嵌套非零可见通知，并捕获指定异常。 */
void visible_hook() noexcept {
    nested_visible.emplace(attempt([] {
        active->visible_output(1);
        return true;
    }));
}
/** @brief 读取可控时间。 @return 当前模拟纳秒。 */
uint64_t clock_read() noexcept {
    ++clock_calls;
    if (auto hook = std::exchange(clock_hook, nullptr)) {
        hook();
    }
    return now;
}
/** @brief 读取可控账本。 @return 测试指定的原始状态及字段。 */
GenerationMemory memory_read() noexcept {
    ++memory_calls;
    if (auto hook = std::exchange(memory_hook, nullptr)) {
        hook();
    }
    return memory_value;
}
/** @brief 断言条件。 @param value 条件。 @param message 失败说明。 */
void check(bool value, std::string_view message) {
    require(value, ErrorCode::numerical, message);
    ++checks;
}
/** @brief 提取成功值。 @tparam T 类型。 @param value 原结果。 @return 拥有值。 */
template <class T>
T take(Result<T> value) {
    if (!value) {
        fail(value.error().code, value.error().message);
    }
    return std::move(*value);
}
/** @brief 检查JSON空字段。 @param value 字段。 @return 是否null。 */
bool null(const json::Value& value) {
    return std::holds_alternative<std::nullptr_t>(value.data);
}
/** @brief 一次生成的可比较行为，无词表借用寿命问题。 */
struct Run {
    GenerationResult result;                      ///< 真实控制器返回值。
    std::vector<std::pair<uint32_t, bool>> calls; ///< 后端输入与是否请求输出头。
    std::vector<std::tuple<uint64_t, uint32_t, bool, uint64_t, std::optional<StopReason>>> observations; ///< 选择事件。
};
/** @brief 调用实际控制器，后端每次20ns，观察每次12ns。
 * @param selected 是否使用设备ID控制器。 @param prompt 原提示。 @param config 原配置。
 * @param choices 后端选择序列。 @param metrics 可选记录器。 @param visible 是否在观察中显示。
 * @return 原结果及全部后端/观察调用。
 */
Run run(bool selected, std::span<const uint32_t> prompt, GenerationConfig config, std::span<const uint32_t> choices,
        GenerationMetrics* metrics, bool visible = true) {
    Run result;
    uint64_t position = 0, next = 0;
    const auto observe = [&](const auto& s) {
        result.observations.emplace_back(s.index, s.token, s.is_eog, s.consumed_count, s.stop);
        now += 5;
        if (metrics) {
            const auto reads = clock_calls;
            metrics->visible_output(0);
            check(reads == clock_calls, "Empty UTF-8/protocol fragment read clock");
            if (visible && !s.is_eog) {
                metrics->visible_output(3);
            }
        }
        now += 7;
    };
    const auto consume = [&](uint32_t id, bool want) {
        result.calls.emplace_back(id, want);
        now += 20;
        return SelectedGenerationStep{want ? choices[next++] : UINT32_MAX, ++position};
    };
    if (selected) {
        result.result = take(generate_greedy_selected_measured(prompt, config, consume, observe, metrics));
    } else {
        result.result = take(generate_greedy_measured(
            prompt,
            config,
            [&](uint32_t id, bool want) -> Result<GenerationStep> {
                const auto step = consume(id, want);
                std::vector<float> logits;
                if (want) {
                    logits.assign(config.vocab_size, -1);
                    logits[step.token] = 1;
                }
                return GenerationStep{std::move(logits), step.next_position};
            },
            observe,
            metrics));
    }
    return result;
}
/** @brief 两控制器在所有正常停止模式下与默认路径完整对照，并检查精确分段。
 * @param selected 是否使用设备ID模式。
 */
void normal(bool selected) {
    const std::array<uint32_t, 3> prompt{1, 2, 3};
    const std::array<uint32_t, 1> ends{9};
    const std::array<uint32_t, 3> choices{4, 5, 9};
    for (unsigned mode = 0; mode < 4; ++mode) {
        const GenerationConfig config{10, mode == 2 ? 4u : 5u, mode == 1 ? 2u : 3u, ends};
        const auto sequence = mode == 3 ? std::span(choices).subspan(2) : std::span(choices);
        now = 130;
        const auto before = clock_calls;
        const auto plain = run(selected, prompt, config, sequence, nullptr);
        check(clock_calls == before, "Default wrapper read metrics clock");
        now = 100;
        memory_value = {0, 99, 8192, 16384, 4096};
        GenerationMetrics metrics(clock_read, memory_read);
        now += 30;
        const auto measured = run(selected, prompt, config, sequence, &metrics);
        check(plain.calls == measured.calls && plain.observations == measured.observations &&
                  plain.result.selected_ids == measured.result.selected_ids &&
                  plain.result.emitted_ids == measured.result.emitted_ids &&
                  plain.result.consumed_count == measured.result.consumed_count &&
                  plain.result.stop == measured.result.stop,
              "Measurement changed calls, selected IDs or stop priority");
        const auto n = measured.result.selected_ids.size();
        check(measured.calls.size() == prompt.size() + n - 1, "Final selection was consumed");
        check(measured.calls[0].second == false && measured.calls[1].second == false &&
                  measured.calls[2].second == true,
              "State-only prefix changed");
        now += 11;
        const auto reads = memory_calls;
        const auto report = take(metrics.finish(mode == 1));
        check(memory_calls == reads + 1, "Memory sampled more than once or before close");
        check(report.at("prompt_tokens").u64() == 3 && report.at("decode_consumed_tokens").u64() == n - 1 &&
                  report.at("selected_tokens_including_EOG").u64() == n &&
                  report.at("emitted_tokens_excluding_EOG").u64() == measured.result.emitted_ids.size(),
              "Token/EOG denominator mismatch");
        check(report.at("setup_ns").u64() == 30 && report.at("prefill_backend_ns").u64() == 60 &&
                  report.at("decode_backend_ns").u64() == 20 * (n - 1) && report.at("observer_ns").u64() == 12 * n &&
                  report.at("generation_wall_ns").u64() == 60 + 20 * (n - 1) + 12 * n &&
                  report.at("decode_wall_ns").u64() == 20 * (n - 1) + 12 * n &&
                  report.at("prefill_until_first_selection_ns").u64() == 60 &&
                  report.at("request_to_first_selection_ns").u64() == 90 &&
                  report.at("request_to_outputs_closed_ns").u64() == now - 100,
              "Exact time partitions differ");
        check(mode == 3 ? null(report.at("request_to_first_visible_bytes_ns"))
                        : report.at("request_to_first_visible_bytes_ns").u64() == 95,
              "First selection confused with first visible output");
        check(std::abs(report.at("prefill_backend_tokens_per_second").real() - 50e6) < 1 &&
                  (n == 1 ? null(report.at("decode_backend_tokens_per_second"))
                          : std::abs(report.at("decode_backend_tokens_per_second").real() - 50e6) < 1),
              "Throughput counts EOG/final selection or uses wrong backend denominator");
        check(n == 1 ? null(report.at("decode_wall_consumed_tokens_per_second"))
                     : std::abs(report.at("decode_wall_consumed_tokens_per_second").real() -
                                double(n - 1) * 1e9 / double(20 * (n - 1) + 12 * n)) < 1,
              "Wall decode rate excluded output observer time");
        check(report.at("process_resident_peak_bytes").u64() == 8192 &&
                  report.at("process_footprint_peak_bytes").u64() == 16384 &&
                  report.at("process_footprint_current_bytes").u64() == 4096 &&
                  report.at("memory_kernel_status").real() == 0 && report.at("memory_returned_words").u64() == 99 &&
                  report.at("diagnostic_export").boolean() == (mode == 1) &&
                  report.at("cache_state").string() == "not_controlled" &&
                  report.at("performance_acceptance").string() == "unverified",
              "Memory/diagnostic/acceptance scope changed");
        check(bool(json::parse(json::dump(report))), "Metrics JSON does not roundtrip");
        check(!metrics.finish() && memory_calls == reads + 1, "Second finish sampled again");
        const auto refused = attempt([&] {
            metrics.visible_output(1);
            return true;
        });
        check(!refused && refused.error().code == ErrorCode::invalid_argument, "Output after close accepted");
    }
}
/** @brief 一次性记录器拒绝未开始输出/报告及二次生成，不再调用后端或采样。 */
void lifecycle() {
    now = 100;
    const auto reads = memory_calls;
    GenerationMetrics metrics(clock_read, memory_read);
    check(!metrics.finish() && memory_calls == reads, "Incomplete finish sampled memory");
    const std::array<uint32_t, 1> prompt{1};
    uint64_t calls = 0;
    const SelectedGenerationConsumer backend = [&](uint32_t, bool) -> Result<SelectedGenerationStep> {
        return SelectedGenerationStep{2, ++calls};
    };
    take(metrics.selected(prompt, {10, 1, 1, {}}, backend));
    const auto repeated = metrics.selected(prompt, {10, 1, 1, {}}, backend);
    check(!repeated && repeated.error().code == ErrorCode::invalid_argument && calls == 1 && !metrics.finish(),
          "Reused recorder ran backend or published success");
    GenerationMetrics early_metrics(clock_read, memory_read);
    const auto early = attempt([&] {
        early_metrics.visible_output(1);
        return true;
    });
    check(!early && early.error().code == ErrorCode::invalid_argument && !early_metrics.finish() &&
              !early_metrics.selected(prompt, {10, 1, 1, {}}, backend) && calls == 1,
          "Invalid early output did not terminate recorder");
    const auto invalid = attempt([&] {
        GenerationMetrics bad(nullptr, memory_read);
        return true;
    });
    check(!invalid && invalid.error().code == ErrorCode::invalid_argument, "Null clock accepted");
    const auto invalid_memory = attempt([&] {
        GenerationMetrics bad(clock_read, nullptr);
        return true;
    });
    check(!invalid_memory && invalid_memory.error().code == ErrorCode::invalid_argument, "Null memory reader accepted");
    now = 100;
    GenerationMetrics failed(clock_read, memory_read);
    const std::string detail(4096, 'z');
    const auto original =
        failed.selected(prompt, {10, 1, 1, {}}, [&](uint32_t, bool) -> Result<SelectedGenerationStep> {
            now = 0; // 后端错误优先于不存在的成功结束时间，不能被倒退时钟覆盖。
            return std::unexpected(Error{ErrorCode::io, detail});
        });
    check(!original && original.error().code == ErrorCode::io && original.error().message == detail && !failed.finish(),
          "Backend Result error replaced by measurement error");
}
/** @brief 外部读取器不能发布第二份报告；非零通知失败持久化，并终止回调重入后的消费。 */
void reentry() {
    const std::array<uint32_t, 1> prompt{1};
    const GenerationConfig config{10, 4, 3, {}};
    const std::array<uint32_t, 3> choices{2, 3, 4};
    for (bool via_clock : {false, true}) {
        now = 100;
        GenerationMetrics metrics(clock_read, memory_read);
        active = &metrics;
        nested_report.reset();
        run(true, prompt, config, choices, &metrics, false);
        const auto samples = memory_calls;
        (via_clock ? clock_hook : memory_hook) = report_hook;
        const auto report = metrics.finish();
        check(report && nested_report && !*nested_report &&
                  nested_report->error().code == ErrorCode::invalid_argument && memory_calls == samples + 1,
              "Reader reentry published two reports or sampled twice");
    }
    for (bool selected : {false, true}) {
        for (bool backend_site : {false, true}) {
            now = 100;
            GenerationMetrics metrics(clock_read, memory_read);
            uint64_t calls = 0, nested_calls = 0;
            bool attempted = false, rejected = false;
            const auto hook = [&] {
                if (!std::exchange(attempted, true)) {
                    auto nested =
                        metrics.selected(prompt, config, [&](uint32_t, bool) -> Result<SelectedGenerationStep> {
                            return SelectedGenerationStep{2, ++nested_calls};
                        });
                    rejected = !nested && nested.error().code == ErrorCode::invalid_argument;
                }
            };
            const auto observer = [&](const auto&) {
                if (!backend_site) {
                    hook();
                }
            };
            Result<GenerationResult> result;
            if (selected) {
                result = metrics.selected(
                    prompt,
                    config,
                    [&](uint32_t, bool) -> Result<SelectedGenerationStep> {
                        ++calls;
                        if (backend_site) {
                            hook();
                        }
                        return SelectedGenerationStep{2, calls};
                    },
                    observer);
            } else {
                result = metrics.logits(
                    prompt,
                    config,
                    [&](uint32_t, bool) -> Result<GenerationStep> {
                        ++calls;
                        if (backend_site) {
                            hook();
                        }
                        return GenerationStep{std::vector<float>(10, 1), calls};
                    },
                    observer);
            }
            const auto samples = memory_calls;
            check(rejected && !result && result.error().code == ErrorCode::invalid_argument && calls == 1 &&
                      nested_calls == 0 && !metrics.finish() && memory_calls == samples,
                  "Outer generation continued after rejected reentry");
        }
        now = 100;
        GenerationMetrics clock_failure(clock_read, memory_read);
        run(selected, prompt, config, choices, &clock_failure, false);
        now = 99;
        const auto notify = attempt([&] {
            clock_failure.visible_output(1);
            return true;
        });
        now = 200;
        const auto samples = memory_calls;
        check(!notify && notify.error().code == ErrorCode::invalid_argument && !clock_failure.finish() &&
                  memory_calls == samples,
              "Visible clock failure recovered into normal report");
    }
    now = 100;
    GenerationMetrics recursive_clock(clock_read, memory_read);
    active = &recursive_clock;
    nested_visible.reset();
    run(true, prompt, config, choices, &recursive_clock, false);
    clock_hook = visible_hook;
    const auto notify = attempt([&] {
        recursive_clock.visible_output(1);
        return true;
    });
    check(!notify && nested_visible && !*nested_visible && !recursive_clock.finish(),
          "Recursive clock notification produced a valid timestamp/report");
    active = nullptr;
}
/** @brief UTF-8尾部首次显示可晚于生成返回；零耗时/缺失账本不伪造吞吐或内存。 */
void deferred() {
    now = 100;
    memory_value = {5, 0, {}, {}, {}};
    GenerationMetrics metrics(clock_read, memory_read);
    uint64_t position = 0;
    const std::array<uint32_t, 1> prompt{1};
    take(metrics.selected(prompt, {10, 1, 1, {}}, [&](uint32_t, bool) -> Result<SelectedGenerationStep> {
        return SelectedGenerationStep{2, ++position};
    }));
    now += 19;
    metrics.visible_output(3);
    now += 2;
    const auto report = take(metrics.finish());
    check(report.at("request_to_first_visible_bytes_ns").u64() == 19 && report.at("generation_wall_ns").u64() == 0 &&
              null(report.at("prefill_backend_tokens_per_second")) &&
              null(report.at("decode_backend_tokens_per_second")),
          "Deferred visible output or zero-time rates wrong");
    check(report.at("memory_kernel_status").real() == 5 && null(report.at("process_resident_peak_bytes")) &&
              null(report.at("process_footprint_peak_bytes")) && null(report.at("process_footprint_current_bytes")),
          "Missing memory fields replaced by zero");
}
/** @brief 两入口错误类别/完整文本与原控制器一致，失败不产生成功计量。
 * @param selected 是否设备ID入口。
 */
void errors(bool selected) {
    const std::array<uint32_t, 1> prompt{1};
    const GenerationConfig config{10, 4, 3, {}};
    const std::string detail(4096, 'x');
    for (unsigned mode = 0; mode < 6; ++mode) {
        std::optional<Error> reference;
        for (bool measured : {false, true}) {
            now = 100;
            GenerationMetrics metrics(clock_read, memory_read);
            uint64_t calls = 0;
            const auto body = [&]() -> SelectedGenerationStep {
                ++calls;
                if (mode == 0) {
                    fail(ErrorCode::io, detail);
                }
                if (mode == 1) {
                    throw std::runtime_error("backend exception");
                }
                if (mode == 2) {
                    throw std::bad_alloc();
                }
                return {2, calls};
            };
            const auto observer = [&](const auto&) {
                if (mode == 3) {
                    throw std::runtime_error("observer exception");
                }
            };
            GenerationMetrics* recorder = measured ? &metrics : nullptr;
            auto c = config;
            if (mode == 5) {
                c.capacity = 0;
            }
            Result<GenerationResult> result;
            if (selected) {
                SelectedGenerationConsumer consumer;
                if (mode != 4) {
                    consumer = [&](uint32_t, bool) -> Result<SelectedGenerationStep> { return body(); };
                }
                result = generate_greedy_selected_measured(prompt, c, consumer, observer, recorder);
            } else {
                GenerationConsumer consumer;
                if (mode != 4) {
                    consumer = [&](uint32_t, bool) -> Result<GenerationStep> {
                        const auto step = body();
                        return GenerationStep{std::vector<float>(10, 1), step.next_position};
                    };
                }
                result = generate_greedy_measured(prompt, c, consumer, observer, recorder);
            }
            check(!result, "Failure unexpectedly succeeded");
            if (!reference) {
                reference = result.error();
            } else {
                check(result.error().code == reference->code && result.error().message == reference->message,
                      "Metrics changed error code/text");
            }
            check(calls == (mode >= 4 ? 0u : 1u), "Failure consumed additional inputs");
            if (measured) {
                check(!metrics.finish(), "Failed generation published normal metrics");
            }
        }
    }
    now = 100;
    GenerationMetrics backwards(clock_read, memory_read);
    now = 99;
    const auto bad = backwards.selected(
        prompt, config, [](uint32_t, bool) -> Result<SelectedGenerationStep> { return SelectedGenerationStep{1, 1}; });
    check(!bad && bad.error().code == ErrorCode::invalid_argument && !backwards.finish(), "Backwards clock accepted");
}
} // namespace
/** @brief 运行所有CPU计量契约，并采样本进程真实macOS账本。 @return 全通过为零。 */
int main() {
    try {
        normal(false);
        normal(true);
        deferred();
        lifecycle();
        reentry();
        errors(false);
        errors(true);
        const auto memory = generation_process_memory();
        check(memory.kernel_status == 0 && memory.returned_words > 0 && memory.resident_peak_bytes &&
                  memory.footprint_current_bytes && memory.footprint_peak_bytes &&
                  *memory.footprint_peak_bytes >= *memory.footprint_current_bytes,
              "Actual macOS self ledger unavailable/inconsistent");
        std::println("PASS {} generation metrics assertions; deterministic clocks, original controllers and actual "
                     "process ledger; no model/GPU",
                     checks);
        return 0;
    }
    catch (const std::exception& error) {
        std::println(stderr, "FAIL {}", error.what());
        return 1;
    }
}
