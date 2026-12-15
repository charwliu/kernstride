/** @file
 * @brief 真正span前缀的纯CPU控制与计量合同；不将脚本后端称为GPU batch证明。
 */
#include <algorithm>
#include <array>
#include <boost/ut.hpp>
#include "kernstride/generation_metrics.hpp"
#include "generation_request.hpp"
namespace {
using namespace engine;
using namespace boost::ut;
/** @brief 提取成功结果。 @tparam T 返回类型。 @param result 原结果。 @return 值。 */
template <class T>
T take(Result<T> result) {
    expect(result.has_value()) << (result ? "" : result.error().message) << fatal;
    return std::move(*result);
}
uint64_t test_now = 100; ///< 可注入函数指针时钟的确定性读数。
/** @brief 注册span边界、首错保留、停止及计账。 */
suite<"chunk prefix generation CPU"> tests = [] {
    "span-prefix-leaves-last-prompt-for-single-head-and-EOG-is-not-consumed"_test = [] {
        std::vector<uint32_t> prompt(19, 2);
        prompt[7] = 1;
        const std::array<uint32_t, 1> eog{1};
        uint64_t position = 0;
        unsigned selected = 0;
        std::vector<size_t> lengths;
        std::vector<uint32_t> seen;
        auto result = take(generate_greedy_selected_chunked(
            prompt,
            {10, 32, 8, eog},
            [&](uint32_t id, bool want) -> Result<SelectedGenerationStep> {
                expect(want && id == 2) << fatal;
                ++selected;
                return SelectedGenerationStep{1, ++position};
            },
            [&](auto tokens) -> Result<uint64_t> {
                lengths.push_back(tokens.size());
                seen.insert(seen.end(), tokens.begin(), tokens.end());
                position += tokens.size();
                return position;
            },
            8));
        expect(bool(lengths == std::vector<size_t>{8, 8, 2}) && selected == 1 && position == 19 &&
               result.consumed_count == 19 && result.stop == StopReason::eos && result.selected_ids.size() == 1 &&
               result.emitted_ids.empty())
            << fatal;
        expect(std::equal(seen.begin(), seen.end(), prompt.begin()) && seen.size() == 18) << fatal;
    };
    "whole-prompt-is-validated-before-first-chunk-and-all-empty-configs-refuse"_test = [] {
        std::array<uint32_t, 3> prompt{2, 2, 10};
        unsigned calls = 0;
        auto selected = [&](uint32_t, bool) -> Result<SelectedGenerationStep> {
            ++calls;
            return SelectedGenerationStep{0, 1};
        };
        auto chunk = [&](auto) -> Result<uint64_t> {
            ++calls;
            return 2;
        };
        expect(!generate_greedy_selected_chunked(prompt, {10, 4, 1, {}}, selected, chunk, 8) && calls == 0) << fatal;
        prompt.back() = 2;
        for (uint32_t width : {0u, 2u, 7u, 129u, 8192u}) {
            expect(!generate_greedy_selected_chunked(prompt, {10, 4, 1, {}}, selected, chunk, width) && calls == 0)
                << fatal;
        }
        expect(!generate_greedy_selected_chunked(prompt, {10, 4, 1, {}}, selected, {}, 8) && calls == 0) << fatal;
    };
    "wide-batch-keeps-the-final-seven-rows-in-the-tail"_test = [] {
        for (const uint32_t width : {256u, 512u, 1024u, 2048u, 4096u}) {
            const std::vector<uint32_t> prompt(width + 7, 2);
            uint64_t position = 0;
            unsigned prefixes = 0, tails = 0;
            const auto result = take(generate_greedy_selected_chunked(
                prompt,
                {10, width + 8, 1, {}},
                [](uint32_t, bool) -> Result<SelectedGenerationStep> {
                    return unexpected_error(ErrorCode::invalid_argument, "Unexpected scalar consume");
                },
                [&](std::span<const uint32_t> tokens) -> Result<uint64_t> {
                    expect(tokens.size() == width && position == 0) << fatal;
                    ++prefixes;
                    position += tokens.size();
                    return position;
                },
                width,
                {},
                [&](std::span<const uint32_t> tokens) -> Result<SelectedGenerationStep> {
                    expect(tokens.size() == 7 && position == width) << fatal;
                    ++tails;
                    position += tokens.size();
                    return SelectedGenerationStep{3, position};
                }));
            expect(prefixes == 1 && tails == 1 && result.consumed_count == prompt.size()) << fatal;
        }
    };
    "wrong-whole-chunk-position-or-backend-error-stops-before-head"_test = [] {
        const std::array<uint32_t, 4> prompt{2, 3, 4, 5};
        unsigned heads = 0, calls = 0;
        const auto head = [&](uint32_t, bool) -> Result<SelectedGenerationStep> {
            ++heads;
            return SelectedGenerationStep{1, 4};
        };
        auto wrong = generate_greedy_selected_chunked(
            prompt,
            {10, 8, 1, {}},
            head,
            [&](auto) -> Result<uint64_t> {
                ++calls;
                return 2;
            },
            8);
        expect(!wrong && wrong.error().code == ErrorCode::invalid_argument && heads == 0 && calls == 1) << fatal;
        calls = 0;
        auto error = generate_greedy_selected_chunked(
            prompt,
            {10, 8, 1, {}},
            head,
            [&](auto) -> Result<uint64_t> {
                ++calls;
                return unexpected_error(ErrorCode::io, "original batch failure");
            },
            8);
        expect(!error && error.error().code == ErrorCode::io && error.error().message == "original batch failure" &&
               heads == 0 && calls == 1)
            << fatal;
    };
    "one-token-prompt-never-calls-chunk-and-length-beats-capacity"_test = [] {
        const std::array<uint32_t, 1> prompt{2};
        unsigned chunks = 0;
        auto result = take(generate_greedy_selected_chunked(
            prompt,
            {10, 1, 1, {}},
            [](uint32_t, bool) -> Result<SelectedGenerationStep> { return SelectedGenerationStep{3, 1}; },
            [&](auto) -> Result<uint64_t> {
                ++chunks;
                return 1;
            },
            128));
        expect(chunks == 0 && result.stop == StopReason::max_tokens && result.consumed_count == 1) << fatal;
    };
    "batch-metrics-count-rows-and-one-clock-interval-per-call"_test = [] {
        test_now = 100;
        uint64_t position = 0;
        GenerationMetrics metrics([]() noexcept { return test_now; }, []() noexcept { return GenerationMemory{}; });
        const std::array<uint32_t, 10> prompt{2, 2, 2, 2, 2, 2, 2, 2, 2, 2};
        unsigned chunks = 0;
        auto result = take(metrics.selected_chunked(
            prompt,
            {10, 16, 1, {}},
            [&](uint32_t, bool) -> Result<SelectedGenerationStep> {
                test_now += 11;
                return SelectedGenerationStep{3, ++position};
            },
            [&](auto tokens) -> Result<uint64_t> {
                ++chunks;
                test_now += 7;
                position += tokens.size();
                return position;
            },
            8));
        auto report = take(metrics.finish());
        expect(result.consumed_count == 10 && chunks == 2 && report.at("prompt_tokens").u64() == 10 &&
               report.at("prefill_backend_ns").u64() == 25 && report.at("decode_backend_ns").u64() == 0)
            << fatal;
    };
    "tail-head-metrics-count-the-entire-last-chunk-before-decode"_test = [] {
        for (const size_t prompt_count : {1, 13, 32, 33, 128}) {
            std::vector<uint32_t> prompt;
            for (size_t i = 0; i < prompt_count; ++i) {
                prompt.push_back(static_cast<uint32_t>(i % 8));
            }
            test_now = 100;
            GenerationMetrics metrics([]() noexcept { return test_now; }, []() noexcept { return GenerationMemory{}; });
            uint64_t position = 0;
            uint32_t chunks = 0, tails = 0, decodes = 0;
            auto result = take(metrics.selected_chunked(
                prompt,
                {10, prompt_count + 1, 2, {}},
                [&](uint32_t id, bool want) -> Result<SelectedGenerationStep> {
                    expect(want && id == 8 && position == prompt_count) << fatal;
                    ++decodes;
                    test_now += 11;
                    return SelectedGenerationStep{9, ++position};
                },
                [&](std::span<const uint32_t> tokens) -> Result<uint64_t> {
                    expect(tokens.size() == 32 && std::ranges::equal(tokens, std::span(prompt).subspan(position, 32)))
                        << fatal;
                    ++chunks;
                    test_now += 7;
                    position += tokens.size();
                    return position;
                },
                32,
                {},
                [&](std::span<const uint32_t> tokens) -> Result<SelectedGenerationStep> {
                    expect(!tokens.empty() && tokens.size() <= 32 &&
                           std::ranges::equal(tokens, std::span(prompt).subspan(position)))
                        << fatal;
                    ++tails;
                    test_now += 13;
                    position += tokens.size();
                    return SelectedGenerationStep{8, position};
                }));
            const auto report = take(metrics.finish());
            expect(chunks + tails == (prompt_count + 31) / 32 && tails == 1 && decodes == 1 &&
                   result.consumed_count == prompt_count + 1 && result.stop == StopReason::max_tokens &&
                   report.at("prefill_backend_ns").u64() == chunks * 7 + 13 &&
                   report.at("decode_backend_ns").u64() == 11)
                << fatal;
        }
    };
    "invalid-tail-position-prevents-selection-and-decode"_test = [] {
        const std::array<uint32_t, 2> prompt{3, 4};
        unsigned calls = 0;
        const auto result = generate_greedy_selected_chunked(
            prompt,
            {10, 3, 2, {}},
            [&](uint32_t, bool) -> Result<SelectedGenerationStep> {
                ++calls;
                return SelectedGenerationStep{0, 1};
            },
            [&](std::span<const uint32_t>) -> Result<uint64_t> {
                ++calls;
                return 1;
            },
            32,
            [&](const SelectedGenerationSelection&) { ++calls; },
            [](std::span<const uint32_t>) -> Result<SelectedGenerationStep> { return SelectedGenerationStep{0, 1}; });
        expect(!result && result.error().code == ErrorCode::invalid_argument && calls == 0) << fatal;
    };
    "explicit-Tiny-batch-parser-keeps-defaults-and-rejects-conflicting-chunk"_test = [] {
        std::vector<std::string_view> args{"missing-model",
                                           "--output",
                                           "new-dir",
                                           "--prompt",
                                           "你好",
                                           "--backend",
                                           "metal-graph-batch"};
        auto request = take(cli::parse_generation_request(args));
        expect(request.backend == cli::GenerationBackend::metal_graph_batch && !request.prefill_chunk &&
               !request.device_experts)
            << fatal;
        args.insert(args.end(), {"--prefill-chunk", "8"});
        request = take(cli::parse_generation_request(args));
        expect(request.prefill_chunk == 8) << fatal;
        args[6] = "metal";
        expect(!cli::parse_generation_request(args)) << fatal;
        args[6] = "metal-graph-batch";
        args.back() = "2";
        expect(!cli::parse_generation_request(args)) << fatal;
    };
};
} // namespace
/** @brief 执行无模型无GPU的确定性控制用例。 @return UT结果。 */
int main() {
    return boost::ut::cfg<>.run() ? 1 : 0;
}
