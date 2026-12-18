/** @file
 * @brief 统一生成参数的无I/O契约：模式隔离、计数边界、所有权和拒绝分类。
 */
#include <array>
#include <limits>
#include <print>
#include <vector>
#include "generation_request.hpp"
#include "../../src/model/qwen4_lookup.hpp"

namespace {
using namespace engine;
using namespace engine::cli;
uint64_t checks = 0; ///< 成功断言数。
/** @brief 检查必须成立的契约。 @param condition 条件。 @param message 失败描述。 */
void check(bool condition, std::string_view message) {
    require(condition, ErrorCode::numerical, message);
    ++checks;
}
/** @brief 要求参数在无I/O阶段按指定类别拒绝。 @param arguments 完整参数。 */
void reject(std::vector<std::string_view> arguments) {
    const auto result = parse_generation_request(arguments);
    check(!result && result.error().code == ErrorCode::invalid_argument, "Expected structured CLI argument refusal");
}
} // namespace
/** @brief 不读取模型/设备，检查统一入口的参数隔离。 @return 全通过为零。 */
int main() {
    try {
        std::string model = "模型目录", output = "新目录", prompt = " 你好\n ";
        const std::array<std::string_view, 8> cpu_args{"bench",
            model, "--output", output, "--prompt", prompt, "--backend", "cpu"};
        const auto owned = parse_generation_request(cpu_args);
        check(bool(owned), "Valid CPU request refused");
        model = output = prompt = "changed";
        check(owned->model == "模型目录" && owned->output == "新目录" && owned->prompt == " 你好\n ",
              "Request borrowed argv or changed raw bytes");
        check(owned->backend == GenerationBackend::cpu && owned->input_mode == InputMode::raw &&
                  owned->capacity == 4096 && owned->max_tokens == 32 && !owned->trace && !owned->metrics,
              "Default raw/count/trace policy differs");
        const std::array<std::string_view, 15> metal_args{"bench", "model",
                                                          "--output",
                                                          "out",
                                                          "--prompt",
                                                          "--literal-text",
                                                          "--input-mode",
                                                          "chat",
                                                          "--capacity",
                                                          "1",
                                                          "--max-tokens",
                                                          "18446744073709551615",
                                                          "--trace",
                                                          "--backend",
                                                          "metal"};
        const auto metal = parse_generation_request(metal_args);
        check(metal && metal->backend == GenerationBackend::metal && metal->input_mode == InputMode::chat &&
                  metal->trace && metal->capacity == 1 && metal->max_tokens == std::numeric_limits<uint64_t>::max() &&
                  metal->prompt == "--literal-text",
              "Explicit Metal/chat or full unsigned count changed");
        reject({"bench", "model", "--output", "out", "--prompt", "text", "--backend", "metal-graph-batch"});
        reject({"bench", "model", "--output", "out", "--prompt", "text", "--device-experts"});
        reject({"bench", "model", "--output", "out", "--prompt", "text", "--prefill-chunk", "8"});
        reject({"run", "model", "--current-date", "2026-12-12"});
        const std::array<std::string_view, 6> defaults{"bench",
            "model", "--output", "out", "--prompt", ""};
        const auto default_metal = parse_generation_request(defaults);
        check(default_metal && default_metal->backend == GenerationBackend::metal && default_metal->prompt.empty(),
              "Default backend changed or empty text was silently replaced");
        const auto dflash = parse_generation_request(
            std::array<std::string_view, 4>{"run", "model", "--draft-model", "draft"});
        check(dflash && dflash->draft_model == "draft" && !dflash->mtp,
              "DFlash2 requires only the draft model option");
        check(!dflash->learn_lookup && !dflash->verify_rows, "Lookup calibration must be opt-in");
        const auto calibrated = parse_generation_request(std::array<std::string_view, 7>{
            "run", "model", "--draft-model", "draft", "--verify-rows", "16", "--learn-lookup"});
        check(calibrated && calibrated->verify_rows == 16 && calibrated->learn_lookup, "DFlash2 tree options");
        reject({"run", "model", "--learn-lookup"});
        reject({"run", "model", "--verify-rows", "16"});
        reject({"run", "model", "--draft-model", "draft", "--verify-rows", "17"});
        using A = qwen4_lookup::LookupAgreement;
        qwen4_lookup::LookupAcceptance learner;
        const auto prior = learner.rate(3, 0, A::Top);
        const auto unknown = learner.rate(3, 0, A::Unknown);
        const auto rejected = learner.rate(3, 1, A::Absent);
        const auto deeper = learner.rate(3, 2, A::Top);
        learner.observe(3, std::array{A::Top, A::Absent, A::Top}, 1);
        check(learner.rate(3, 0, A::Top) == float((prior * 4.0 + 1) / 5.0) &&
                  learner.rate(3, 0, A::Unknown) == float((unknown * 4.0 + 1) / 5.0) &&
                  learner.rate(3, 1, A::Absent) == float(rejected * 4.0 / 5.0) &&
                  learner.rate(3, 2, A::Top) == deeper, "Lookup labels must stop at the first rejection");
        for (int i = 0; i < 4096; ++i) learner.observe(4, std::array{A::Unknown}, 1);
        check(learner.rate(3, 0, A::Top) == float((prior * 4.0 + 0.5) / 4.5),
              "Lookup history should halve after 4096 labels");
        reject({"run", "model", "--draft-model", "draft", "--mtp"});
        reject({"bench", "model", "--output", "out", "--prompt", "text", "--draft-model", "draft", "--trace"});
        reject({"run", "model", "--draft-model", "draft", "--backend", "cpu"});
        reject({"run", "model", "--splash-math"});
        reject({"run", "model", "--splash-moe", "fixed"});
        const auto bf16_kv = parse_generation_request(
            std::array<std::string_view, 4>{"run", "model", "--kv-format", "bf16"});
        const auto int8_kv = parse_generation_request(
            std::array<std::string_view, 4>{"run", "model", "--kv-format", "int8"});
        check(bf16_kv && bf16_kv->kv_format == Qwen4KvFormat::bf16, "BF16 KV option refused");
        check(int8_kv && int8_kv->kv_format == Qwen4KvFormat::int8, "INT8 KV option refused");
        reject({"run", "model", "--kv-format", "f16"});
        reject({"run", "model", "--backend", "cpu", "--kv-format", "int8"});
        reject({"run", "model", "--omlx-math"});
        reject({"run", "model", "--splash-hc"});
        const std::array<std::string_view, 2> chat_args{"run", "model"};
        const auto chat = parse_generation_request(chat_args);
        check(chat && chat->conversation && chat->input_mode == InputMode::chat && chat->model == "model" &&
                  chat->capacity == 4096 && chat->max_tokens == 256 && chat->output.empty(),
              "Interactive defaults or output isolation differ");
        const std::array<std::string_view, 8> chat_options{
            "run", "model", "--backend", "cpu", "--capacity", "128", "--max-tokens", "16"};
        const auto explicit_chat = parse_generation_request(chat_options);
        check(explicit_chat && explicit_chat->backend == GenerationBackend::cpu && explicit_chat->capacity == 128 &&
                  explicit_chat->max_tokens == 16,
              "Interactive model options were lost");
        reject({"chat", "model"});
        reject({"run", "--local"});
        reject({"run", "--local", "model"});
        reject({"run", "model", "--local"});
        reject({"run", "model", "--text", "hi", "there"});
        reject({"run", "model", "--video", "a.mp4", "--mtp"});
        reject({"run", "model", "--video-range-us", "0", "2"});
        reject({"run", "model", "--video", "a.mp4", "--video-range-us", "2", "2"});
        reject({"run", "model", "--video", "a.mp4", "--video-range-us", "-1", "2"});
        reject({"run", "model", "--video", "a.mp4", "--video-range-us", "1", "600000001"});
        reject({"run", "model", "--video", "a.mp4", "--video-range-us", "0", "2", "--video-range-us", "1", "2"});
        reject({"run", "model", "--video", "a.mp4", "--video-range-us", "", "2"});
        reject({"run", "model", "--video", "a.mp4", "--video-range-us", "1.5", "2"});
        reject({"run", "model", "--image", "a.png", "--video-range-us", "0", "2"});
        auto sliced = parse_generation_request(std::array<std::string_view, 9>{
            "run", "model", "--text", "a", "--video", "a.mp4", "--video-range-us", "0", "2000000"});
        check(sliced && sliced->video_ranges.at(1).second == 2000000 && !sliced->local_options, "Video range");
        auto words = parse_generation_request(std::array<std::string_view, 6>{"run","model","one","two","--","--three"});
        check(words && words->single_turn && words->prompt == "one two --three" && !words->local_options,
              "Prompt words or option terminator changed");
        auto local = parse_generation_request(std::array<std::string_view, 5>{"run","model","hello","--backend","metal"});
        check(local && local->local_options && local->single_turn && local->prompt == "hello", "Explicit defaults must run locally");
        auto media = parse_generation_request(std::array<std::string_view, 8>{"run","model","--text","a","--image","pic","--text","b"});
        check(media && media->parts.size()==3 && media->parts[1].second=="pic" && !media->local_options, "Media order");
        reject({"run", "model", "--output", "out"});
        reject({"run", "model", "--prompt", "text"});
        reject({"run", "model", "--input-mode", "raw"});
        reject({"run", "model", "--trace"});
        reject({"run", "model", "--metrics"});
        reject({"run", "model", "--runtime-diagnostics"});
        const std::array<std::string_view, 3> mtp_chat{"run", "model", "--mtp"};
        const auto mtp = parse_generation_request(mtp_chat);
        check(mtp && mtp->conversation && mtp->mtp && !chat->mtp, "MTP must be explicit in chat");
        reject({"run", "model", "--mtp", "--mtp"});
        reject({"run", "model", "--affine-mma"});
        reject({});
        reject({""});
        reject({"--help"});
        reject({"bench"});
        reject({"model", "--output", "out", "--prompt", "text"});
        const std::vector<std::string_view> base{"bench", "model", "--output", "out", "--prompt", "text", "--backend", "cpu"};
        auto measured = base;
        measured.insert(measured.end(), {"--metrics", "--trace"});
        const auto measurement = parse_generation_request(measured);
        check(measurement && measurement->metrics && measurement->trace, "Explicit metrics/trace not preserved");
        measured.push_back("--metrics");
        reject(measured);
        measured = base;
        measured.insert(measured.end(), {"--metrics", "true"});
        reject(measured);
        for (const auto flag :
             {"--prompt", "--output", "--backend", "--capacity", "--max-tokens", "--input-mode"}) {
            auto arguments = base;
            arguments.push_back(flag);
            reject(arguments);
        }
        for (const auto flag : {"--output",
                                "--prompt",
                                "--backend",
                                "--trace",
                                "--capacity",
                                "--max-tokens",
                                "--input-mode"}) {
            auto arguments = base;
            if (flag == std::string_view("--trace")) {
                arguments.insert(arguments.end(), {flag, flag});
            } else if (flag == std::string_view("--capacity") || flag == std::string_view("--max-tokens")) {
                arguments.insert(arguments.end(), {flag, "2", flag, "3"});
            } else {
                arguments.insert(arguments.end(), {flag, "value", flag, "value"});
            }
            reject(arguments);
        }
        for (const auto count : {"0", "-1", "+1", " 1", "1 ", "1x", "1.0", "18446744073709551616", "１", ""}) {
            for (const auto flag : {"--capacity", "--max-tokens"}) {
                auto arguments = base;
                arguments.insert(arguments.end(), {flag, count});
                reject(arguments);
            }
        }
        auto long_context = base;
        long_context.insert(long_context.end(), {"--capacity", "131072"});
        const auto accepted = parse_generation_request(long_context);
        check(accepted && accepted->capacity == 131072, "128K context must be accepted");
        for (const auto pair : {std::pair{"--capacity", "131073"},
                                {"--input-mode", "system"},
                                {"--metal-library", "lib"},
                                {"--unknown", "value"},
                                {"--output", ""}}) {
            auto arguments = base;
            arguments.insert(arguments.end(), {pair.first, pair.second});
            reject(arguments);
        }
        reject({"bench", "model", "--output", "out", "--prompt", "text", "--backend", "gpu"});
        reject({"bench", "model", "--output", "out", "--backend", "cpu"});
        reject({"bench", "model", "--prompt", "text", "--backend", "cpu"});
        std::string invalid_utf8("\xc0\x80", 2), nul("a\0b", 3), oversized(16 * 1024 * 1024 + 1, 'x');
        for (const auto& text : {invalid_utf8, nul, oversized}) {
            auto arguments = base;
            reject({"run", "model", text});
            reject({"run", "model", "--text", text});
            reject({"run", "model", "--image", "x.png", "--text", text});
            arguments[5] = text;
            reject(arguments);
        }
        reject({"run", "model", "--text", "\xc3", "--text", "\xa9"});
        const auto half = std::string_view(oversized).substr(0, 8 * 1024 * 1024);
        reject({"run", "model", half, half}); // The space between words also counts.
        reject({"run", "model", "--text", half, "--image", "x.png", "--text", half, "--text", "!"});
        check(bool(parse_generation_request(std::array<std::string_view, 8>{
                  "run", "model", "--text", half, "--image", "x.png", "--text", half})),
              "Exactly 16 MiB of ordered text should be accepted");
        std::println("PASS {} unified generation argument assertions; no filesystem/model/GPU", checks);
        return 0;
    }
    catch (const std::exception& error) {
        std::println(stderr, "FAIL {}", error.what());
        return 1;
    }
}
