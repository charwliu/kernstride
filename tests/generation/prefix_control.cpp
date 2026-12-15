/** @file
 * @brief Boost.UT无输出头前缀控制；只调用CPU脚本后端，不构造词表或设备。
 */
#include <array>
#include <boost/ut.hpp>
#include <limits>
#include <stdexcept>
#include <tuple>
#include "kernstride/generation_selected.hpp"
namespace {
using namespace engine;
using namespace boost::ut;
/** @brief 安全提取成功值。 @tparam T 返回类型。 @param r 实际结果。 @return 原值。 */
template <class T>
T take(Result<T> r) {
    expect(r.has_value()) << (r ? "" : r.error().message) << fatal;
    return std::move(*r);
}
/** @brief 持久记录全部输入、选择和位置。 */
struct Run {
    std::vector<std::tuple<char, uint32_t, bool>> calls; ///< P为prefix，S为旧选择接口。
    std::vector<std::tuple<uint64_t, uint32_t, bool, uint64_t, std::optional<StopReason>>> seen; ///< 原选择事件。
    GenerationResult result;                                                                     ///< 完整正常结果。
};
/** @brief 对照默认空prefix与新真实prefix。 @param prompt 原提示。 @param config 原配置。
 * @param enabled 是否独立prefix。 @param choices 实际选择序列。 @return 全部观测。 */
Run drive(std::span<const uint32_t> prompt, const GenerationConfig& config, bool enabled,
          std::span<const uint32_t> choices) {
    Run run;
    uint64_t position = 0;
    size_t choice = 0;
    const SelectedGenerationConsumer selected = [&](uint32_t id, bool want) -> Result<SelectedGenerationStep> {
        run.calls.emplace_back('S', id, want);
        return SelectedGenerationStep{want ? choices[choice++] : UINT32_MAX, ++position};
    };
    PrefixGenerationConsumer prefix;
    if (enabled) {
        prefix = [&](uint32_t id) -> Result<uint64_t> {
            run.calls.emplace_back('P', id, false);
            return ++position;
        };
    }
    run.result = take(generate_greedy_selected(
        prompt,
        config,
        selected,
        [&](const auto& s) { run.seen.emplace_back(s.index, s.token, s.is_eog, s.consumed_count, s.stop); },
        prefix));
    return run;
}
suite<"selected prefix control CPU"> tests = [] {
    "prefix-only-before-final-prompt-and-final-selection-is-not-consumed"_test = [] {
        const std::array<uint32_t, 3> prompt{1, 2, 3}, choices{4, 5, 9};
        const std::array<uint32_t, 1> eog{9};
        const auto run = drive(prompt, {10, 8, 8, eog}, true, choices);
        const std::vector<std::tuple<char, uint32_t, bool>> expected{
            {'P', 1, false}, {'P', 2, false}, {'S', 3, true}, {'S', 4, true}, {'S', 5, true}};
        expect(bool(run.calls == expected) && bool(run.result.selected_ids == std::vector<uint32_t>{4, 5, 9}) &&
               bool(run.result.emitted_ids == std::vector<uint32_t>{4, 5}) && run.result.consumed_count == 5 &&
               run.result.stop == StopReason::eos)
            << fatal;
        expect(run.seen.size() == 3 && std::get<3>(run.seen.front()) == 3 && std::get<3>(run.seen.back()) == 5)
            << fatal;
    };
    "empty-prefix-preserves-old-consumer-and-observer-protocol"_test = [] {
        const std::array<uint32_t, 3> prompt{1, 2, 3}, choices{4, 5, 9};
        const std::array<uint32_t, 1> eog{9};
        const auto old = drive(prompt, {10, 8, 8, eog}, false, choices),
                   fresh = drive(prompt, {10, 8, 8, eog}, true, choices);
        expect(bool(old.seen == fresh.seen) && bool(old.result.selected_ids == fresh.result.selected_ids) &&
               bool(old.result.emitted_ids == fresh.result.emitted_ids) && old.result.stop == fresh.result.stop &&
               old.result.consumed_count == fresh.result.consumed_count)
            << fatal;
        expect(std::get<0>(old.calls[0]) == 'S' && !std::get<2>(old.calls[0]) && !std::get<2>(old.calls[1])) << fatal;
    };
    "one-token-prompt-never-calls-prefix"_test = [] {
        const std::array<uint32_t, 1> prompt{1}, choice{4};
        const auto run = drive(prompt, {10, 8, 1, {}}, true, choice);
        expect(run.calls.size() == 1 && std::get<0>(run.calls[0]) == 'S' && std::get<2>(run.calls[0]) &&
               run.result.consumed_count == 1)
            << fatal;
    };
    "prompt-EOG-is-consumed-and-stop-priority-remains-EOG-limit-capacity"_test = [] {
        const std::array<uint32_t, 3> prompt{9, 2, 3};
        const std::array<uint32_t, 1> eog{9}, ended{9}, ordinary{4};
        const auto a = drive(prompt, {10, 3, 1, eog}, true, ended), b = drive(prompt, {10, 3, 1, eog}, true, ordinary),
                   c = drive(prompt, {10, 3, 2, eog}, true, ordinary);
        expect(a.result.stop == StopReason::eos && b.result.stop == StopReason::max_tokens &&
               c.result.stop == StopReason::context_limit)
            << fatal;
        expect(a.calls.size() == 3 && std::get<0>(a.calls[0]) == 'P' && std::get<1>(a.calls[0]) == 9) << fatal;
    };
    "complete-preflight-before-either-backend"_test = [] {
        for (unsigned kind = 0; kind < 5; ++kind) {
            std::vector<uint32_t> prompt{1, 2, 3}, eog;
            GenerationConfig c{10, 8, 2, {}};
            if (kind == 0) {
                prompt.back() = 10;
            }
            if (kind == 1) {
                c.capacity = 2;
            }
            if (kind == 2) {
                c.max_tokens = 0;
            }
            if (kind == 3) {
                eog = {9, 9};
            }
            if (kind == 4) {
                eog = {10};
            }
            c.end_tokens = eog;
            unsigned p = 0, s = 0;
            auto r = generate_greedy_selected(
                prompt,
                c,
                [&](uint32_t, bool) -> Result<SelectedGenerationStep> {
                    ++s;
                    return SelectedGenerationStep{};
                },
                {},
                [&](uint32_t) -> Result<uint64_t> {
                    ++p;
                    return 1;
                });
            expect(!r && r.error().code == ErrorCode::invalid_argument && p == 0 && s == 0) << fatal;
        }
        unsigned calls = 0;
        const std::array<uint32_t, 2> prompt{1, 2};
        const auto r = generate_greedy_selected(prompt, {10, 8, 2, {}}, {}, {}, [&](uint32_t) -> Result<uint64_t> {
            ++calls;
            return 1;
        });
        expect(!r && calls == 0) << fatal;
    };
    "wrong-prefix-position-does-not-fall-back-or-continue"_test = [] {
        for (uint64_t next : {uint64_t{0}, uint64_t{2}, std::numeric_limits<uint64_t>::max()}) {
            unsigned p = 0, s = 0;
            const std::array<uint32_t, 3> prompt{1, 2, 3};
            const auto r = generate_greedy_selected(
                prompt,
                {10, 8, 2, {}},
                [&](uint32_t, bool) -> Result<SelectedGenerationStep> {
                    ++s;
                    return SelectedGenerationStep{};
                },
                {},
                [&](uint32_t) -> Result<uint64_t> {
                    ++p;
                    return next;
                });
            expect(!r && r.error().code == ErrorCode::invalid_argument && p == 1 && s == 0) << fatal;
        }
    };
    "tail-selected-position-must-continue-prefix-position"_test = [] {
        const std::array<uint32_t, 3> prompt{1, 2, 3};
        unsigned p = 0, s = 0, observed = 0;
        const auto r = generate_greedy_selected(
            prompt,
            {10, 8, 2, {}},
            [&](uint32_t, bool) -> Result<SelectedGenerationStep> {
                ++s;
                return SelectedGenerationStep{4, 1};
            },
            [&](const auto&) { ++observed; },
            [&](uint32_t) -> Result<uint64_t> { return ++p; });
        expect(!r && r.error().code == ErrorCode::invalid_argument && p == 2 && s == 1 && observed == 0) << fatal;
    };
    "prefix-original-Result-error-is-preserved"_test = [] {
        const std::array<uint32_t, 3> prompt{1, 2, 3};
        unsigned p = 0, s = 0;
        const std::string message("prefix\0sentinel", 15);
        const auto r = generate_greedy_selected(
            prompt,
            {10, 8, 2, {}},
            [&](uint32_t, bool) -> Result<SelectedGenerationStep> {
                ++s;
                return SelectedGenerationStep{};
            },
            {},
            [&](uint32_t) -> Result<uint64_t> {
                if (++p == 1) {
                    return 1;
                }
                return std::unexpected(Error{ErrorCode::resource_limit, message});
            });
        expect(!r && r.error().code == ErrorCode::resource_limit && r.error().message == message && p == 2 && s == 0)
            << fatal;
    };
    "prefix-exceptions-stop-before-selection"_test = [] {
        for (unsigned kind = 0; kind < 3; ++kind) {
            const std::array<uint32_t, 2> prompt{1, 2};
            unsigned s = 0;
            const auto r = generate_greedy_selected(
                prompt,
                {10, 8, 2, {}},
                [&](uint32_t, bool) -> Result<SelectedGenerationStep> {
                    ++s;
                    return SelectedGenerationStep{};
                },
                {},
                [&](uint32_t) -> Result<uint64_t> {
                    if (kind == 0) {
                        throw std::runtime_error("prefix exception");
                    }
                    if (kind == 1) {
                        throw std::bad_alloc();
                    }
                    throw 7;
                });
            expect(!r && s == 0 && r.error().code == (kind == 1 ? ErrorCode::resource_limit : ErrorCode::io)) << fatal;
        }
    };
    "observer-failure-after-prefix-does-not-consume-selected-token"_test = [] {
        const std::array<uint32_t, 2> prompt{1, 2};
        unsigned p = 0, s = 0;
        uint64_t position = 0;
        const auto r = generate_greedy_selected(
            prompt,
            {10, 8, 3, {}},
            [&](uint32_t, bool) -> Result<SelectedGenerationStep> {
                ++s;
                return SelectedGenerationStep{4, ++position};
            },
            [](const auto&) { throw std::runtime_error("observer sentinel"); },
            [&](uint32_t) -> Result<uint64_t> {
                ++p;
                return ++position;
            });
        expect(!r && r.error().code == ErrorCode::io && p == 1 && s == 1 && position == 2) << fatal;
    };
};
} // namespace
/** @brief 仅CPU控制器合同。 @return UT真实终态。 */
int main() {
    return boost::ut::cfg<>.run() ? 1 : 0;
}
