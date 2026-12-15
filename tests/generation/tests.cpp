/** @file
 * @brief 生成选择、停止优先级、回调失败和固定停止矩阵的独立验证。 */
#include <CommonCrypto/CommonDigest.h>
#include <array>
#include <cstdio>
#include <fstream>
#include <limits>
#include <print>
#include <stdexcept>
#include "kernstride/generation.hpp"
#include "kernstride/json.hpp"
namespace {
using namespace engine;
/** @brief 检查条件。 @param ok 条件。 @param message 错误信息。 */
void check(bool ok, std::string_view message) {
    if (!ok) {
        throw std::runtime_error(std::string(message));
    }
}
/** @brief 提取成功值。 @tparam T 类型。 @param r 结果。 @return 成功值。 */
template <class T>
T take(Result<T> r) {
    if (!r) {
        throw std::runtime_error(r.error().message);
    }
    return std::move(*r);
}
/** @brief 注入完整 logits，记录消费顺序并验证观察器时序的后端。 */
struct Backend {
    uint32_t vocab = 8;                     ///< 词表大小。
    std::vector<uint32_t> choices{2, 3, 7}; ///< 每次请求 logits 的选择。
    std::vector<uint32_t> consumed;         ///< 实际消费序列。
    size_t requested = 0;                   ///< 请求 logits 的次数。
    size_t observed = 0;                    ///< 观察次数。
    /** @brief 消费一个 ID。 @param id 输入 ID。 @param want 是否需要 logits。 @return 完整输出或测试失败。 */
    Result<GenerationStep> consume(uint32_t id, bool want) {
        consumed.push_back(id);
        std::vector<float> logits;
        if (want) {
            check(requested < choices.size(), "Unexpected extra logits request");
            logits.assign(vocab, -3.f);
            logits.at(choices[requested++]) = 2.f;
        }
        return GenerationStep{std::move(logits), consumed.size()};
    }
    /** @brief 验证每次选择时状态尚未回写。 @param s 选择信息。 */
    void observe(const GenerationSelection& s) {
        check(s.index == observed && s.token == choices.at(observed), "Observer selected ID/order");
        check(s.consumed_count == consumed.size() && s.logits.size() == vocab, "Observer state/logits");
        check(s.logits[s.token] == 2.f && requested == observed + 1, "Observer before next consumption");
        ++observed;
    }
    /** @brief 执行并核对全部消费和发射的序列。 @param prompt 输入。 @param c 配置。 @return 生成结果。 */
    Result<GenerationResult> run(std::span<const uint32_t> prompt, GenerationConfig c) {
        auto r = generate_greedy(
            prompt, c, [&](auto id, auto want) { return consume(id, want); }, [&](const auto& s) { observe(s); });
        if (r) {
            std::vector<uint32_t> expected(prompt.begin(), prompt.end());
            expected.insert(expected.end(), r->selected_ids.begin(), r->selected_ids.end() - 1);
            check(consumed == expected, "Final selection must never be consumed");
            check(observed == r->selected_ids.size() && requested == observed, "Exactly one observation per selection");
            check(r->consumed_count == prompt.size() + observed - 1, "P+N-1 accounting");
        }
        return r;
    }
};
/** @brief 验证计数解析、平局规则和完整 logits 的有限性。 */
void parsing() {
    check(take(parse_positive_count("18446744073709551615")) == UINT64_MAX, "Exact uint64 max");
    check(take(parse_positive_count("00012")) == 12, "Leading zeros");
    for (auto s : {"", "0", "-1", "+1", " 1", "1 ", "1x", "1\n", "１", "18446744073709551616"}) {
        auto r = parse_positive_count(s);
        check(!r && r.error().code == ErrorCode::invalid_argument, "Strict positive ASCII count");
    }
    check(take(greedy_token(std::array{-2.f, -1.f, -1.f})) == 1, "Tie selects lower ID");
    check(take(greedy_token(std::array{-0.f, 0.f})) == 0, "Signed-zero tie");
    check(!greedy_token({}), "Empty logits");
    for (float bad : {std::numeric_limits<float>::infinity(),
                      -std::numeric_limits<float>::infinity(),
                      std::numeric_limits<float>::quiet_NaN()}) {
        for (size_t i = 0; i < 3; ++i) {
            std::array values{3.f, 2.f, 1.f};
            values[i] = bad;
            auto r = greedy_token(values);
            check(!r && r.error().code == ErrorCode::numerical, "Validate even non-selected logits");
        }
    }
}
/** @brief 验证完整容量、停止优先级、提示内 EOG 和不限制通用容量。 */
void boundaries() {
    const std::array eog{7u};
    const std::array prompt{7u, 1u};
    for (uint64_t capacity : {2u, 3u, 5u, 4097u}) {
        for (uint64_t limit : {1u, 2u, 3u, 4u}) {
            Backend b;
            const auto r = take(b.run(prompt, {8, capacity, limit, eog}));
            const auto count = std::min({limit, capacity - 1, uint64_t(3)});
            const auto stop = count == 3       ? StopReason::eos
                              : count == limit ? StopReason::max_tokens
                                               : StopReason::context_limit;
            check(r.stop == stop && r.selected_ids.size() == count, "Stop priority/count");
            check(r.emitted_ids == std::vector<uint32_t>(b.choices.begin(), b.choices.begin() + count - (count == 3)),
                  "EOG excluded from emission");
        }
    }
    Backend simultaneous;
    simultaneous.choices = {7};
    auto r = take(simultaneous.run(std::array{1u}, {8, 1, 1, eog}));
    check(r.stop == StopReason::eos && r.emitted_ids.empty(), "EOG over capacity and token limit");
    Backend no_eog;
    no_eog.choices = {7};
    check(take(no_eog.run(std::array{1u}, {8, 1, UINT64_MAX, {}})).stop == StopReason::context_limit, "Empty EOG set");
}
/** @brief 验证全部配置和提示检查先于第一次后端副作用。 */
void preconditions() {
    size_t calls = 0;
    GenerationConsumer c = [&](uint32_t, bool) -> Result<GenerationStep> {
        ++calls;
        throw std::runtime_error("Must not call");
    };
    const auto reject = [&](std::span<const uint32_t> p, GenerationConfig config) {
        auto r = generate_greedy(p, config, c);
        check(!r && r.error().code == ErrorCode::invalid_argument && calls == 0, "Reject before consuming any prompt");
    };
    reject({}, {8, 2, 1, {}});
    reject(std::array{1u, 8u}, {8, 2, 1, {}});
    reject(std::array{1u, 2u}, {8, 1, 1, {}});
    reject(std::array{1u}, {0, 1, 1, {}});
    reject(std::array{1u}, {8, 0, 1, {}});
    reject(std::array{1u}, {8, 1, 0, {}});
    reject(std::array{1u}, {8, 1, 1, std::array{7u, 7u}});
    reject(std::array{1u}, {8, 1, 1, std::array{8u}});
    check(!generate_greedy(std::array{1u}, {8, 1, 1, {}}, {}), "Missing backend");
}
/** @brief 验证预填充、解码、观察器、位置及 logits 失败不会伪装为正常停止。 */
void failures() {
    for (size_t fail_at : {1u, 2u, 3u}) {
        for (int kind = 0; kind < 4; ++kind) {
            size_t calls = 0;
            const auto r =
                generate_greedy(std::array{0u, 1u}, {2, 8, 4, {}}, [&](uint32_t, bool) -> Result<GenerationStep> {
                    if (++calls == fail_at) {
                        if (kind == 0) {
                            return std::unexpected(Error{ErrorCode::numerical, "injected"});
                        }
                        if (kind == 1) {
                            throw std::runtime_error("injected");
                        }
                        if (kind == 2) {
                            throw std::bad_alloc();
                        }
                        throw 17;
                    }
                    return GenerationStep{{1.f, 0.f}, calls};
                });
            check(!r && calls == fail_at, "Stop immediately on backend failure");
            check(r.error().code == (kind == 0   ? ErrorCode::numerical
                                     : kind == 2 ? ErrorCode::resource_limit
                                                 : ErrorCode::io),
                  "Preserve failure category");
        }
    }
    for (int kind = 0; kind < 4; ++kind) {
        size_t calls = 0, observed = 0;
        auto r = generate_greedy(
            std::array{0u},
            {2, 4, 3, {}},
            [&](uint32_t, bool) -> Result<GenerationStep> {
                ++calls;
                if (kind == 0) {
                    return GenerationStep{{1.f}, calls};
                }
                if (kind == 1) {
                    return GenerationStep{{1.f, 0.f}, calls + 1};
                }
                if (kind == 2) {
                    return GenerationStep{{1.f, std::numeric_limits<float>::quiet_NaN()}, calls};
                }
                return GenerationStep{{1.f, 0.f}, calls};
            },
            [&](const auto&) {
                ++observed;
                fail(ErrorCode::bounds, "observer failure");
            });
        check(!r && calls == 1 && observed == size_t(kind == 3), "Bad output/observer stops before next consume");
        check(r.error().code == (kind < 2    ? ErrorCode::invalid_argument
                                 : kind == 2 ? ErrorCode::numerical
                                             : ErrorCode::bounds),
              "Output/observer error preserved");
    }
}
/** @brief 核验冻结外部矩阵身份并运行共享语义的 33 个场景。 @param path 矩阵路径。 */
void reference(const char* path) {
    std::ifstream in(path, std::ios::binary);
    check(bool(in), "Cannot open stop matrix");
    std::string bytes((std::istreambuf_iterator<char>(in)), {});
    check(bytes.size() < 1024 * 1024, "Matrix size budget");
    std::array<unsigned char, CC_SHA256_DIGEST_LENGTH> digest{};
    CC_SHA256(bytes.data(), static_cast<CC_LONG>(bytes.size()), digest.data());
    std::string hex;
    for (auto b : digest) {
        hex += "0123456789abcdef"[b >> 4];
        hex += "0123456789abcdef"[b & 15];
    }
    check(hex == "47be7bc3f964a41741d498da9d72a552654c1d1d4e93265f5a90f01f5566a737", "Stop matrix SHA-256 mismatch");
    const auto matrix = take(json::parse(bytes));
    size_t compared = 0, scoped = 0;
    for (const auto& row : matrix.at("cases").array()) {
        const auto name = row.at("case").string();
        if (name == "unsupported-capacity") {
            ++scoped;
            continue;
        } // 外部采集器专属上限，不是引擎全局限制。
        const bool qwen = row.at("model").string() == "qwen";
        const std::vector<uint32_t> eog = qwen ? std::vector<uint32_t>{248044, 248046, 248063, 248064, 248065}
                                               : std::vector<uint32_t>{200001, 200008};
        Backend b;
        b.vocab = qwen ? 248320 : 202048;
        b.choices.clear();
        for (const auto& v : row.at("injected_choices").array()) {
            b.choices.push_back(static_cast<uint32_t>(v.u64()));
        }
        std::vector<uint32_t> prompt(row.at("prompt_length").u64(), 1);
        const auto limit = parse_positive_count(row.at("max_tokens_text").string());
        auto r = limit ? b.run(prompt, {b.vocab, row.at("capacity").u64(), *limit, eog})
                       : Result<GenerationResult>(std::unexpected(limit.error()));
        if (row.at("stop_reason").string() == "InvalidArgument") {
            check(!r && r.error().code == ErrorCode::invalid_argument && b.consumed.empty(), name);
        } else {
            check(bool(r), name);
            check(stop_reason_name(r->stop) == row.at("stop_reason").string() &&
                      r->selected_ids.size() == row.at("selected_count").u64() &&
                      r->consumed_count == row.at("consumed_count").u64() &&
                      r->emitted_ids.size() == row.at("emitted_token_count").u64(),
                  name);
            check(r->selected_ids == b.choices, "Exact matrix selection sequence");
        }
        ++compared;
    }
    check(compared == 33 && scoped == 1, "Explicit matrix coverage");
    std::println(
        "Stop matrix: 33 shared cases PASS; 1 reference-only capacity restriction excluded (engine 4097 tested)");
}
} // namespace
/** @brief 运行单元与可选外部矩阵检查。 @param argc 参数数。 @param argv 可选矩阵路径。 @return 成功为零。 */
int main(int argc, char** argv) {
    try {
        check(argc <= 2, "Usage: ks_generation_tests [STOP_MATRIX]");
        parsing();
        boundaries();
        preconditions();
        failures();
        if (argc == 2) {
            reference(argv[1]);
        }
        std::println("Generation unit PASS");
        return 0;
    }
    catch (const std::exception& e) {
        std::println(stderr, "{}", e.what());
        return 1;
    }
}
