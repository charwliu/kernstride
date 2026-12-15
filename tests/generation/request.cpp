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
        const std::array<std::string_view, 7> cpu_args{
            model, "--output", output, "--prompt", prompt, "--backend", "cpu"};
        const auto owned = parse_generation_request(cpu_args);
        check(bool(owned), "Valid CPU request refused");
        model = output = prompt = "changed";
        check(owned->model == "模型目录" && owned->output == "新目录" && owned->prompt == " 你好\n ",
              "Request borrowed argv or changed raw bytes");
        check(owned->backend == GenerationBackend::cpu && owned->input_mode == InputMode::raw &&
                  owned->capacity == 4096 && owned->max_tokens == 32 && !owned->trace && !owned->metrics,
              "Default raw/count/trace policy differs");
        const std::array<std::string_view, 14> metal_args{"model",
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
        reject({"model", "--output", "out", "--prompt", "text", "--backend", "metal-graph-batch"});
        reject({"model", "--output", "out", "--prompt", "text", "--device-experts"});
        reject({"model", "--output", "out", "--prompt", "text", "--prefill-chunk", "8"});
        reject({"chat", "model", "--current-date", "2026-12-12"});
        const std::array<std::string_view, 5> defaults{
            "model", "--output", "out", "--prompt", ""};
        const auto default_metal = parse_generation_request(defaults);
        check(default_metal && default_metal->backend == GenerationBackend::metal && default_metal->prompt.empty(),
              "Default backend changed or empty text was silently replaced");
        const auto dflash = parse_generation_request(
            std::array<std::string_view, 4>{"chat", "model", "--draft-model", "draft"});
        check(dflash && dflash->draft_model == "draft" && !dflash->mtp,
              "DFlash2 requires only the draft model option");
        check(!dflash->learn_lookup && !dflash->verify_rows, "Lookup calibration must be opt-in");
        const auto calibrated = parse_generation_request(std::array<std::string_view, 7>{
            "chat", "model", "--draft-model", "draft", "--verify-rows", "16", "--learn-lookup"});
        check(calibrated && calibrated->verify_rows == 16 && calibrated->learn_lookup, "DFlash2 tree options");
        reject({"chat", "model", "--learn-lookup"});
        reject({"chat", "model", "--verify-rows", "16"});
        reject({"chat", "model", "--draft-model", "draft", "--verify-rows", "17"});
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
        reject({"chat", "model", "--draft-model", "draft", "--mtp"});
        reject({"model", "--output", "out", "--prompt", "text", "--draft-model", "draft", "--trace"});
        reject({"chat", "model", "--draft-model", "draft", "--backend", "cpu"});
        reject({"chat", "model", "--splash-math"});
        reject({"chat", "model", "--splash-moe", "fixed"});
        const auto bf16_kv = parse_generation_request(
            std::array<std::string_view, 4>{"chat", "model", "--kv-format", "bf16"});
        const auto int8_kv = parse_generation_request(
            std::array<std::string_view, 4>{"chat", "model", "--kv-format", "int8"});
        check(bf16_kv && bf16_kv->kv_format == Qwen4KvFormat::bf16, "BF16 KV option refused");
        check(int8_kv && int8_kv->kv_format == Qwen4KvFormat::int8, "INT8 KV option refused");
        reject({"chat", "model", "--kv-format", "f16"});
        reject({"chat", "model", "--backend", "cpu", "--kv-format", "int8"});
        reject({"chat", "model", "--omlx-math"});
        reject({"chat", "model", "--splash-hc"});
        const std::array<std::string_view, 2> chat_args{"chat", "model"};
        const auto chat = parse_generation_request(chat_args);
        check(chat && chat->interactive && chat->input_mode == InputMode::chat && chat->model == "model" &&
                  chat->capacity == 4096 && chat->max_tokens == 256 && chat->output.empty(),
              "Interactive defaults or output isolation differ");
        const std::array<std::string_view, 8> chat_options{
            "chat", "model", "--backend", "cpu", "--capacity", "128", "--max-tokens", "16"};
        const auto explicit_chat = parse_generation_request(chat_options);
        check(explicit_chat && explicit_chat->backend == GenerationBackend::cpu && explicit_chat->capacity == 128 &&
                  explicit_chat->max_tokens == 16,
              "Interactive model options were lost");
        reject({"chat"});
        reject({"chat", "model", "--output", "out"});
        reject({"chat", "model", "--prompt", "text"});
        reject({"chat", "model", "--input-mode", "raw"});
        reject({"chat", "model", "--trace"});
        reject({"chat", "model", "--metrics"});
        reject({"chat", "model", "--runtime-diagnostics"});
        const std::array<std::string_view, 3> mtp_chat{"chat", "model", "--mtp"};
        const auto mtp = parse_generation_request(mtp_chat);
        check(mtp && mtp->interactive && mtp->mtp && !chat->mtp, "MTP must be explicit in chat");
        reject({"chat", "model", "--mtp", "--mtp"});
        reject({"chat", "model", "--affine-mma"});
        reject({});
        reject({""});
        reject({"--help"});
        const std::vector<std::string_view> base{"model", "--output", "out", "--prompt", "text", "--backend", "cpu"};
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
        reject({"model", "--output", "out", "--prompt", "text", "--backend", "gpu"});
        reject({"model", "--output", "out", "--backend", "cpu"});
        reject({"model", "--prompt", "text", "--backend", "cpu"});
        std::string invalid_utf8("\xc0\x80", 2), nul("a\0b", 3), oversized(16 * 1024 * 1024 + 1, 'x');
        for (const auto& text : {invalid_utf8, nul, oversized}) {
            auto arguments = base;
            arguments[4] = text;
            reject(arguments);
        }
        std::println("PASS {} unified generation argument assertions; no filesystem/model/GPU", checks);
        return 0;
    }
    catch (const std::exception& error) {
        std::println(stderr, "FAIL {}", error.what());
        return 1;
    }
}
