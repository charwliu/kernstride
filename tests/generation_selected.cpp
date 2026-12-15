/** @file
 * @brief 设备ID生成控制的CPU契约，核对前置拒绝、停止优先级、位置、异常及最终ID未消费。
 * @details 同步使用旧generate_greedy作完整行为对照，不调用GPU或构造伪词表交给新接口。 */
#include <algorithm>
#include <array>
#include <boost/ut.hpp>
#include <fstream>
#include <print>
#include <stdexcept>

#include "kernstride/generation_selected.hpp"
#include "kernstride/json.hpp"

namespace {
using namespace engine;
/** @brief 失败计数。 */
uint64_t checks = 0;
/** @brief 记录无宏断言并保留原失败中止语义，避免控制器捕获异常后掩盖测试失败。
 * @param c 条件。 @param m 描述。 @param location 原检查位置。 */
void check(bool c, std::string_view m,
           const boost::ut::reflection::source_location& location = boost::ut::reflection::source_location::current()) {
    ++checks;
    boost::ut::expect(c, location) << m;
    require(c, ErrorCode::numerical, m);
}
/** @brief 提取成功。 @tparam T 类型。 @param r 结果。 @return 成功值。 */
template <class T>
T take(Result<T> r) {
    if (!r) {
        fail(r.error().code, r.error().message);
    }
    return std::move(*r);
}

/** @brief 观察的无词表公共字段。 */
struct Seen {
    /** @brief 当前选择序号。 */
    uint64_t index;
    /** @brief 选择的词元编号。 */
    uint32_t token;
    /** @brief 是否结束词元。 */
    bool eog;
    /** @brief 已消费词元数。 */
    uint64_t consumed;
    /** @brief 当前停止原因。 */
    std::optional<StopReason> stop;
    /** @brief 逐字段比较。 @param other 对照项。 @return 完全一致。 */
    bool operator==(const Seen& other) const = default;
};

/** @brief 与旧接口逐字段对照正常生成。 @param prompt 提示。 @param config 配置。 @param choices 选择循环。 */
void normal(const std::vector<uint32_t>& prompt, const GenerationConfig& config,
            const std::array<uint32_t, 4>& choices) {
    std::vector<uint32_t> a_inputs, b_inputs;
    std::vector<bool> a_want, b_want;
    std::vector<Seen> a_seen, b_seen;
    uint64_t ap = 0, bp = 0;
    size_t ai = 0, bi = 0;
    auto a = take(generate_greedy_selected(
        prompt,
        config,
        [&](uint32_t id, bool want) -> Result<SelectedGenerationStep> {
            a_inputs.push_back(id);
            a_want.push_back(want);
            return SelectedGenerationStep{want ? choices[(ai++) % 4] : UINT32_MAX, ++ap};
        },
        [&](const SelectedGenerationSelection& s) {
            a_seen.push_back({s.index, s.token, s.is_eog, s.consumed_count, s.stop});
        }));
    auto b = take(generate_greedy(
        prompt,
        config,
        [&](uint32_t id, bool want) -> Result<GenerationStep> {
            b_inputs.push_back(id);
            b_want.push_back(want);
            std::vector<float> logits;
            if (want) {
                const auto selected = choices[(bi++) % 4];
                logits.assign(config.vocab_size, -1);
                logits[selected] = 2;
                if (selected + 1 < config.vocab_size) {
                    logits.back() = 2;
                }
            }
            return GenerationStep{std::move(logits), ++bp};
        },
        [&](const GenerationSelection& s) {
            b_seen.push_back({s.index, s.token, s.is_eog, s.consumed_count, s.stop});
        }));
    check(a.selected_ids == b.selected_ids && a.emitted_ids == b.emitted_ids && a.consumed_count == b.consumed_count &&
              a.stop == b.stop,
          "Selected/old generation result differs");
    check(a_inputs == b_inputs && a_want == b_want && a_seen == b_seen, "Selected/old callback protocol differs");
    std::vector<uint32_t> expected = prompt;
    expected.insert(expected.end(), a.selected_ids.begin(), a.selected_ids.end() - 1);
    check(a_inputs == expected, "Final selected ID was consumed or continuation skipped");
    check(a.consumed_count == prompt.size() + a.selected_ids.size() - 1 && ap == a.consumed_count,
          "Selected exact consumed accounting");
    for (size_t i = 0; i < a_want.size(); ++i) {
        check(a_want[i] == (i >= prompt.size() - 1), "Non-tail prefix unexpectedly requests selection");
    }
    const auto last = a.selected_ids.back();
    const bool eog = std::ranges::find(config.end_tokens, last) != config.end_tokens.end();
    const auto expected_stop = eog                                          ? StopReason::eos
                               : a.selected_ids.size() == config.max_tokens ? StopReason::max_tokens
                                                                            : StopReason::context_limit;
    check(a.stop == expected_stop, "Selected EOG/max/capacity priority");
}

/** @brief 全部配置和提示在第一次后端/观察前拒绝。 @return 反例数。 */
uint64_t preflight() {
    uint64_t n = 0;
    const std::vector<uint32_t> valid_prompt{1, 2};
    const std::array<uint32_t, 2> dup{9, 9}, outside{9, 12};
    for (unsigned bad = 0; bad < 9; ++bad) {
        auto prompt = valid_prompt;
        GenerationConfig c{12, 4, 2, {}};
        if (bad == 0) {
            c.vocab_size = 0;
        }
        if (bad == 1) {
            c.capacity = 0;
        }
        if (bad == 2) {
            c.max_tokens = 0;
        }
        if (bad == 3) {
            prompt.clear();
        }
        if (bad == 4) {
            c.capacity = 1;
        }
        if (bad == 5) {
            prompt.back() = 12;
        }
        if (bad == 6) {
            c.end_tokens = dup;
        }
        if (bad == 7) {
            c.end_tokens = outside;
        }
        uint64_t called = 0, observed = 0;
        SelectedGenerationConsumer consumer = [&](uint32_t, bool) -> Result<SelectedGenerationStep> {
            ++called;
            return SelectedGenerationStep{1, called};
        };
        if (bad == 8) {
            consumer = {};
        }
        auto r = generate_greedy_selected(prompt, c, consumer, [&](const auto&) { ++observed; });
        check(!r && r.error().code == ErrorCode::invalid_argument && !called && !observed,
              "Selected frontend rejection had side effects");
        ++n;
    }
    return n;
}
/** @brief 后端及观察器异常不继续消费，保留已发生的副作用。 @return 反例数。 */
uint64_t failures() {
    uint64_t n = 0;
    const std::vector<uint32_t> prompt{1, 2};
    const GenerationConfig cfg{12, 6, 4, {}};
    for (unsigned kind = 0; kind < 9; ++kind) {
        uint64_t called = 0, observed = 0;
        auto r = generate_greedy_selected(
            prompt,
            cfg,
            [&](uint32_t, bool want) -> Result<SelectedGenerationStep> {
                ++called;
                if (kind == 0) {
                    return std::unexpected(Error{ErrorCode::unsupported, "backend sentinel"});
                }
                if (kind == 1) {
                    fail(ErrorCode::bounds, "backend Failure");
                }
                if (kind == 2) {
                    throw std::bad_alloc();
                }
                if (kind == 3) {
                    throw std::runtime_error("backend runtime_error");
                }
                if (kind == 4) {
                    throw 42;
                }
                if (kind == 5) {
                    return SelectedGenerationStep{1, 0};
                }
                if (kind == 6) {
                    return SelectedGenerationStep{1, called + 1};
                }
                if (kind == 7) {
                    return SelectedGenerationStep{want ? 12u : UINT32_MAX, called};
                }
                return SelectedGenerationStep{1, UINT64_MAX};
            },
            [&](const auto&) { ++observed; });
        const auto expected = kind == 0   ? ErrorCode::unsupported
                              : kind == 1 ? ErrorCode::bounds
                              : kind == 2 ? ErrorCode::resource_limit
                              : kind <= 4 ? ErrorCode::io
                                          : ErrorCode::invalid_argument;
        check(!r && r.error().code == expected && called == (kind == 7 ? 2u : 1u) && observed == 0,
              "Selected backend failure propagation/early stop");
        ++n;
    }
    for (unsigned kind = 0; kind < 4; ++kind) {
        for (bool terminal : {false, true}) {
            uint64_t called = 0, observed = 0;
            auto c = cfg;
            c.max_tokens = terminal ? 1 : 4;
            auto r = generate_greedy_selected(
                std::array<uint32_t, 1>{1},
                c,
                [&](uint32_t, bool) -> Result<SelectedGenerationStep> { return SelectedGenerationStep{2, ++called}; },
                [&](const SelectedGenerationSelection& s) {
                    ++observed;
                    check(bool(s.stop) == terminal, "Observer wrong terminal metadata");
                    if (kind == 0) {
                        fail(ErrorCode::bounds, "observer Failure");
                    }
                    if (kind == 1) {
                        throw std::bad_alloc();
                    }
                    if (kind == 2) {
                        throw std::runtime_error("observer runtime_error");
                    }
                    throw 42;
                });
            const auto expected = kind == 0 ? ErrorCode::bounds : kind == 1 ? ErrorCode::resource_limit : ErrorCode::io;
            check(!r && r.error().code == expected && called == 1 && observed == 1,
                  "Selected observer failure consumed final ID or hid error");
            ++n;
        }
    }
    // 一个非空后端只能在首回调暴露位置不符，控制层不假装回滚它。
    uint64_t pos = 5, calls = 0;
    auto r = generate_greedy_selected(
        std::array<uint32_t, 1>{1}, cfg, [&](uint32_t, bool) -> Result<SelectedGenerationStep> {
            ++calls;
            return SelectedGenerationStep{2, ++pos};
        });
    check(!r && r.error().code == ErrorCode::invalid_argument && calls == 1 && pos == 6,
          "Nonempty backend position contract or unwanted reset");
    ++n;
    return n;
}
} // namespace
/** @brief 执行CPU契约。 @param argc 参数数。 @param argv [NEW_REPORT]。 @return 成功0。 */
int main(int argc, char** argv) {
    try {
        check(argc == 1 || argc == 2, "Expected optional NEW_REPORT");
        std::ofstream report;
        if (argc == 2) {
            report.open(argv[1], std::ios::out | std::ios::noreplace);
            require(report.is_open(), ErrorCode::io, "Cannot exclusively create NEW_REPORT");
            report.exceptions(std::ios::badbit | std::ios::failbit);
        }
        using namespace boost::ut;
        uint64_t normal_cases = 0, before = 0, negative = 0;
        "selected generation matches full-logits controller"_test = [&] {
            const std::array<uint32_t, 1> eog1{0};
            const std::array<uint32_t, 2> eog2{9, 10};
            for (const auto& prompt : std::vector<std::vector<uint32_t>>{{1}, {1, 2}, {9, 1, 2}}) {
                for (unsigned eos = 0; eos < 3; ++eos) {
                    for (uint64_t extra : {0u, 1u, 2u, 5u}) {
                        for (uint64_t limit : {1u, 2u, 3u, 4u}) {
                            for (const auto& choices :
                                 std::array<std::array<uint32_t, 4>, 2>{{{9, 1, 2, 0}, {1, 2, 3, 9}}}) {
                                GenerationConfig c{12, prompt.size() + extra, limit, {}};
                                if (eos == 1) {
                                    c.end_tokens = eog1;
                                }
                                if (eos == 2) {
                                    c.end_tokens = eog2;
                                }
                                normal(prompt, c, choices);
                                ++normal_cases;
                            }
                        }
                    }
                }
            }
        };
        "invalid input is rejected before backend calls"_test = [&] { before = preflight(); };
        "backend and observer failures stop consumption"_test = [&] { negative = failures(); };
        if (cfg<>.run()) {
            return 1;
        }
        if (argc == 2) {
            report << json::dump(json::Value(json::Value::Object{
                          {"status", json::Value("SELECTED_GENERATION_CPU_CONTRACTS_AND_ORIGINAL_PARITY_PASSED")},
                          {"normal_cases", json::number(normal_cases)},
                          {"preflight_cases", json::number(before)},
                          {"failure_cases", json::number(negative)},
                          {"checks", json::number(checks)},
                          {"GPU_execution", json::Value(false)}}))
                   << '\n';
            report.close();
        }
        std::println("PASS selected generation CPU normal={} preflight={} callback/position faults={} checks={}",
                     normal_cases,
                     before,
                     negative,
                     checks);
        return 0;
    }
    catch (const std::exception& e) {
        std::println(stderr, "{}", e.what());
        return 1;
    }
}
