/** @file
 * @brief Boost.UT用确定性时钟验证真正prefix的计量及拒绝合同，不读取模型或设备。
 */
#include <array>
#include <boost/ut.hpp>
#include "kernstride/generation_metrics.hpp"
namespace {
using namespace engine;
using namespace boost::ut;
uint64_t now = 100;        ///< 当前测试的纯CPU时间。
uint64_t clock_reads = 0;  ///< 注入时钟读取次数。
uint64_t memory_reads = 0; ///< 注入进程账本读取次数。
/** @brief 单调读数，不隐式推进。 @return 当前纳秒。 */
uint64_t clock_value() noexcept {
    ++clock_reads;
    return now;
}
/** @brief 仅finish应调用。 @return 空可用字段。 */
GenerationMemory memory_value() noexcept {
    ++memory_reads;
    return {};
}
/** @brief 清空测试账本。 */
void clear() {
    now = 100;
    clock_reads = memory_reads = 0;
}
/** @brief 提取成功值。 @tparam T 类型。 @param r 实际结果。 @return 原值。 */
template <class T>
T take(Result<T> r) {
    expect(r.has_value()) << (r ? "" : r.error().message) << fatal;
    return std::move(*r);
}
suite<"prefix generation metrics CPU"> tests = [] {
    "prefix-and-tail-selected-account-prefill-decode-and-observer-exactly"_test = [] {
        clear();
        GenerationMetrics metrics(clock_value, memory_value);
        now += 5;
        const std::array<uint32_t, 3> prompt{1, 2, 3}, choices{4, 5, 9};
        const std::array<uint32_t, 1> eog{9};
        uint64_t position = 0;
        unsigned p = 0, s = 0;
        bool unwanted = false;
        const auto result = take(metrics.selected(
            prompt,
            {10, 8, 8, eog},
            [&](uint32_t, bool want) -> Result<SelectedGenerationStep> {
                unwanted |= !want;
                now += 20;
                return SelectedGenerationStep{choices[s++], ++position};
            },
            [&](const auto&) { now += 3; },
            [&](uint32_t) -> Result<uint64_t> {
                ++p;
                now += 7;
                return ++position;
            }));
        const auto report = take(metrics.finish());
        expect(p == 2 && s == 3 && !unwanted && result.consumed_count == 5 && memory_reads == 1) << fatal;
        for (const auto& [name, value] :
             std::initializer_list<std::pair<const char*, uint64_t>>{{"prompt_tokens", 3},
                                                                     {"decode_consumed_tokens", 2},
                                                                     {"selected_tokens_including_EOG", 3},
                                                                     {"emitted_tokens_excluding_EOG", 2},
                                                                     {"setup_ns", 5},
                                                                     {"generation_wall_ns", 83},
                                                                     {"prefill_until_first_selection_ns", 34},
                                                                     {"request_to_first_selection_ns", 39},
                                                                     {"prefill_backend_ns", 34},
                                                                     {"decode_backend_ns", 40},
                                                                     {"observer_ns", 9}}) {
            expect(report.at(name).u64() == value) << name << fatal;
        }
        expect(!metrics.finish() && memory_reads == 1) << "Metrics finish must remain single-use" << fatal;
    };
    "null-metrics-wrapper-uses-prefix-without-reading-clock"_test = [] {
        clear();
        const std::array<uint32_t, 2> prompt{1, 2};
        unsigned p = 0, s = 0;
        uint64_t position = 0;
        const auto r = take(generate_greedy_selected_measured(
            prompt,
            {10, 8, 1, {}},
            [&](uint32_t, bool) -> Result<SelectedGenerationStep> {
                ++s;
                return SelectedGenerationStep{4, ++position};
            },
            {},
            nullptr,
            [&](uint32_t) -> Result<uint64_t> {
                ++p;
                return ++position;
            }));
        expect(p == 1 && s == 1 && r.consumed_count == 2 && clock_reads == 0 && memory_reads == 0) << fatal;
    };
    "empty-prefix-default-metrics-path-remains-compatible"_test = [] {
        clear();
        GenerationMetrics metrics(clock_value, memory_value);
        const std::array<uint32_t, 3> prompt{1, 2, 3};
        std::vector<bool> wants;
        uint64_t position = 0;
        take(generate_greedy_selected_measured(
            prompt,
            {10, 8, 1, {}},
            [&](uint32_t, bool want) -> Result<SelectedGenerationStep> {
                wants.push_back(want);
                now += 20;
                return SelectedGenerationStep{want ? 4u : UINT32_MAX, ++position};
            },
            {},
            &metrics));
        const auto report = take(metrics.finish());
        expect(bool(wants == std::vector<bool>{false, false, true}) && report.at("prefill_backend_ns").u64() == 60 &&
               report.at("decode_consumed_tokens").u64() == 0 && report.at("decode_backend_ns").u64() == 0)
            << fatal;
    };
    "prefix-Result-error-retains-message-and-invalidates-normal-metrics"_test = [] {
        clear();
        GenerationMetrics metrics(clock_value, memory_value);
        const std::array<uint32_t, 2> prompt{1, 2};
        unsigned selected = 0;
        const auto r = metrics.selected(
            prompt,
            {10, 8, 1, {}},
            [&](uint32_t, bool) -> Result<SelectedGenerationStep> {
                ++selected;
                return SelectedGenerationStep{};
            },
            {},
            [](uint32_t) -> Result<uint64_t> {
                return std::unexpected(Error{ErrorCode::bounds, "prefix original sentinel"});
            });
        expect(!r && r.error().code == ErrorCode::bounds && r.error().message == "prefix original sentinel" &&
               selected == 0 && !metrics.finish() && memory_reads == 0)
            << fatal;
    };
    "prefix-position-mismatch-cannot-publish-successful-metrics"_test = [] {
        clear();
        GenerationMetrics metrics(clock_value, memory_value);
        const std::array<uint32_t, 2> prompt{1, 2};
        unsigned selected = 0;
        const auto r = metrics.selected(
            prompt,
            {10, 8, 1, {}},
            [&](uint32_t, bool) -> Result<SelectedGenerationStep> {
                ++selected;
                return SelectedGenerationStep{};
            },
            {},
            [](uint32_t) -> Result<uint64_t> {
                now += 7;
                return 0;
            });
        expect(!r && r.error().code == ErrorCode::invalid_argument && selected == 0 && !metrics.finish() &&
               memory_reads == 0)
            << fatal;
    };
    "prefix-clock-rollback-stops-before-tail-consumer"_test = [] {
        clear();
        GenerationMetrics metrics(clock_value, memory_value);
        const std::array<uint32_t, 2> prompt{1, 2};
        unsigned selected = 0;
        const auto r = metrics.selected(
            prompt,
            {10, 8, 1, {}},
            [&](uint32_t, bool) -> Result<SelectedGenerationStep> {
                ++selected;
                return SelectedGenerationStep{};
            },
            {},
            [](uint32_t) -> Result<uint64_t> {
                --now;
                return 1;
            });
        expect(!r && r.error().code == ErrorCode::invalid_argument && selected == 0 && !metrics.finish() &&
               memory_reads == 0)
            << fatal;
    };
};
} // namespace
/** @brief 仅运行CPU计量合同。 @return UT真实终态。 */
int main() {
    return boost::ut::cfg<>.run() ? 1 : 0;
}
