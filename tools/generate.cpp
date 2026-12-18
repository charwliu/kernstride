/** @file
 * @brief 按模型内容选择已有进程内生成实现，显式选择文本模式与后端。
 */
#ifdef KS_TEST_MODEL_LOCK
#include "../tests/generation/model_lock.hpp"
#endif
#include <array>
#include <csignal>
#include <cstdio>
#include <print>
#include "generation_entrypoints.hpp"
#include "generation_output.hpp"
#include "generation_request.hpp"
#include "kernstride/generation_metrics.hpp"
#include "kernstride/model_config.hpp"
#include "server/native.hpp"

namespace {
using namespace engine;
using namespace engine::cli;
/** @brief 当前构建是否包含共用Metal执行适配器，不创建GPU。 */
#if defined(ENGINE_HAS_METAL_PROJECTION) && defined(ENGINE_HAS_METAL_QUANTIZED_PROJECTION)
constexpr bool has_metal = true;
#else
constexpr bool has_metal = false;
#endif
/** @brief 提取成功结果。 @tparam T 值类型。 @param value 结果。 @return 拥有值。 */
template <class T>
T take(Result<T> value) {
    if (!value) {
        fail_owned(std::move(value).error());
    }
    return std::move(*value);
}
/** @brief 返回工具接线能力；不声称新入口已完成整模型数值验收。 @return JSON对象。 */
json::Value capabilities() {
    using V = json::Value;
    const auto backends = [] {
        V::Array values{V(std::string("cpu"))};
        if (has_metal) {
            values.emplace_back(std::string("metal"));
        }
        return V(std::move(values));
    };
    V::Array architectures;
    architectures.emplace_back(
        V::Object{{"architecture", V(std::string("qwen4exp"))},
                  {"model", V(std::string("Qwen4-35B-A3B"))},
                  {"backends", backends()},
                  {"weight_formats", V(V::Array{V(std::string("sharded-safetensors")), V(std::string("gguf-v3"))})},
                  {"mtp", V(std::string("sharded-safetensors"))},
                  {"affine_metal_kv_formats", V(V::Array{V(std::string("bf16")), V(std::string("int8"))})},
                  {"input_modes", V(V::Array{V(std::string("raw")), V(std::string("chat"))})},
                  {"unified_model_validation", V(std::string("unverified"))}});
    return V(V::Object{
        {"interface", V(std::string("engine-generate-v1"))},
        {"default_backend", V(std::string("metal"))},
        {"default_input_mode", V(std::string("raw"))},
        {"automatic_cpu_fallback", V(false)},
#ifdef ENGINE_HAS_METAL_PROJECTION
        {"qwen3_tts",
         V(V::Object{{"backend", V(std::string("metal-tensor"))},
                     {"variants", V(V::Array{V(std::string("custom_voice")), V(std::string("base"))})},
                     {"sample_rate", V(json::Number{"24000"})}})},
#endif
        {"speech",
         V(V::Object{{"backend", V(std::string("AppleSpeech"))},
                     {"tasks", V(V::Array{V(std::string("speech.recognize")), V(std::string("speech.synthesize"))})}})},
        {"architectures", V(std::move(architectures))}});
}
/** @brief 按完整结构识别架构后调用原生成实现，不启动子进程。
 * @param request 已检查参数。 @return 模型专用入口退出码。 */
int generate(GenerationRequest request) {
    std::optional<GenerationMetrics> recorder;
    if (request.metrics) {
        recorder.emplace();
    }
    auto* metrics = recorder ? &*recorder : nullptr;
    require(request.backend == GenerationBackend::cpu || has_metal,
            ErrorCode::unsupported,
            "This build does not include the Metal generation backend");
    if (!request.conversation) {
        cli_output::require_new_directory(request.output);
    }
    request.model = take(resolve_model_directory(request.model));
    if (!request.draft_model.empty()) {
        request.draft_model = take(resolve_model_directory(request.draft_model));
    }
    (void)take(inspect_model(request.model));
#ifdef KS_TEST_MODEL_LOCK
    std::optional<ks_test::ModelLock> model_lock;
    if (!request.conversation) {
        model_lock.emplace();
    }
#endif
    return request.conversation ? run_chat(request) : run_qwen4(request, metrics);
}
} // namespace
#ifdef ENGINE_HAS_METAL_PROJECTION
int image_command(int, char**);
#endif

int speech_command(int, char**);
/** @brief 验证请求并执行固定模型的单序列贪心生成。
 * @param argc 参数数。 @param argv 参数数组。 @return 成功零；参数错误二，执行/未支持一。 */
int main(int argc, char** argv) {
#ifdef ENGINE_HAS_METAL_PROJECTION
    if (argc == 2 && std::string_view(argv[1]) == "--qwen-tts-worker") {
        extern int qwen_tts_worker();
        return qwen_tts_worker();
    }
#endif
    if (argc > 1 && std::string_view(argv[1]) == "speech") {
        return speech_command(argc, argv);
    }
#ifdef ENGINE_HAS_METAL_PROJECTION
    if (argc > 1 && std::string_view(argv[1]) == "image") {
        return image_command(argc, argv);
    }
#endif
    constexpr std::string_view run_usage =
        "kernstride run MODEL [PROMPT ...] [--backend cpu|metal] [--capacity 1..131072] [--max-tokens N]\n"
        "                [--kv-format bf16|int8] [--mtp | --draft-model DIR [--verify-rows 4|8|16] [--learn-lookup]]\n"
        "kernstride run MODEL [--text TEXT | --image FILE | --video FILE [--video-range-us START END]] ...\n"
        "  Names use the running server when available. Paths and execution options run in-process.\n"
        "  Omit PROMPT in a terminal for multiple turns. Piped input forms one turn. Media needs a server.\n"
        "  Local defaults: Metal, capacity 4096, 256 tokens per turn. Use /reset, /exit or EOF.\n";
    constexpr std::string_view serve_usage =
        "kernstride serve [--mtp | --dflash2 [--verify-rows 4|8|16]] [--kv-format bf16|int8]\n"
        "                [--sessions 1..8] [--memory-mib N] [--device-memory-mib N] [--prefill-rows N]\n"
        "                [--cache-ram-mib N] [--cache-ssd-mib N] [--cache-global-mib N]\n"
        "                [--cache-write-mib N] [--cache-scope NAME]\n"
        "                [--feature-ram-mib N] [--feature-ssd-mib N] [--video] [--speech]\n"
        "                [--image-model [ID=]PATH] [--tts-model [ID=]PATH]\n"
        "                [--expert-cache-mib N [--overlap] [--expert-pipeline] [--expert-pack-dir DIR]]\n"
        "                [--warmup | --warmup-all] [--compile-memory-mib N] [--dispatch-log DIR]\n"
        "                [--capture-verification DIR [--capture-round N]]\n";
    constexpr std::string_view bench_usage =
        "kernstride bench MODEL_PATH --output NEW_DIR --prompt UTF8 [--input-mode raw|chat] [--backend "
        "cpu|metal]\n"
        "                [--capacity 1..131072] [--max-tokens N] [--trace] [--metrics]\n"
        "                [--kv-format bf16|int8] [--mtp | --draft-model DIR [--verify-rows 4|8|16] [--learn-lookup]]\n"
        "  Defaults: raw input, Metal backend, capacity 4096, max-tokens 32.\n"
        "  --metrics adds host timing and memory to the manifest.\n";
    constexpr std::string_view usage =
        "kernstride speech transcribe|synthesize --help\n"
#ifdef ENGINE_HAS_METAL_PROJECTION
        "kernstride image generate|edit MODEL_PATH --prompt UTF8 [--image FILE ...] --output NEW_DIR\n"
#endif
        "kernstride pack-experts MODEL_PATH --output DIR\n"
        "kernstride create MODEL [-f FILE] | pull MODEL | list | show MODEL | rm MODEL\n"
        "kernstride load MODEL | stop MODEL | ps [--json] | clear-cache\n"
        "kernstride launch codex [--model MODEL] [--config] [-- ARGS ...]\n"
        "kernstride --capabilities\n"
        "MODEL_PATH accepts a local path or an offline Hub ID (e.g. Synomancer/Qwen4-35B-A3B-oQ4e-mtp-bf16).\n"
        "Qwen4 oQ4e and AF8 use CPU-encoded Metal dispatch with BF16 KV by default.\n"
        "Qwen4 BF16 Safetensors and GGUF use Metal projection.\n"
        "--mtp enables draft verification with Safetensors that include the MTP head.\n"
        "--draft-model DIR enables Qwen4 DFlash2 with a local BF16 draft checkpoint.\n";
    try {
#ifdef ENGINE_HAS_METAL_PROJECTION
        if (const int code = cli::media_command(argc, argv); code >= 0) {
            return code;
        }
#endif
        const std::string_view cmd = argc > 1 ? argv[1] : "";
        const bool help = argc == 2 && cmd == "--help";
        const bool subhelp =
            argc == 3 && (cmd == "run" || cmd == "serve" || cmd == "bench") && std::string_view(argv[2]) == "--help";
        if (help || subhelp) {
            if (help) {
                std::print("{}\n{}\n{}\n{}", run_usage, bench_usage, serve_usage, usage);
            } else if (cmd == "bench") {
                std::print("{}", bench_usage);
            } else {
                std::print("{}", cmd == "serve" ? serve_usage : run_usage);
            }
            require(std::fflush(stdout) == 0, ErrorCode::io, "Help output failed");
            return 0;
        }
        if (const int code = server_command(argc, argv); code >= 0) {
            return code;
        }
        require(std::signal(SIGPIPE, SIG_IGN) != SIG_ERR, ErrorCode::io, "Cannot configure output handling");
        if (argc == 2 && std::string_view(argv[1]) == "--capabilities") {
            std::println("{}", json::dump(capabilities()));
            require(std::fflush(stdout) == 0, ErrorCode::io, "Capabilities output failed");
            return 0;
        }
        std::vector<std::string_view> arguments;
        for (int i = 1; i < argc; ++i) {
            arguments.emplace_back(argv[i]);
        }
        auto request = take(parse_generation_request(arguments));
        if (request.conversation) {
            if (request.parts.empty() && !isatty(STDIN_FILENO)) {
                std::array<char, 16384> chunk;
                bool separate = !request.prompt.empty();
                while (std::cin.read(chunk.data(), chunk.size()) || std::cin.gcount()) {
                    if (separate) {
                        request.prompt += '\n';
                    }
                    separate = false;
                    request.prompt.append(chunk.data(), static_cast<size_t>(std::cin.gcount()));
                    require(request.prompt.size() <= prompt_byte_limit,
                            ErrorCode::invalid_argument,
                            "Prompt exceeds 16 MiB");
                }
                require(std::cin.eof() && !std::cin.bad(), ErrorCode::io, "Cannot read prompt");
                request.single_turn = true;
                require(valid_prompt(request.prompt), ErrorCode::invalid_argument, prompt_error);
            }
            if (ks::run_on_server(request)) {
                return 0;
            }
        }
        return generate(std::move(request));
    }
    catch (const Failure& error) {
        try {
            std::println(stderr, "{}: {}", error_name(error.error.code), error.what());
            std::fflush(stderr);
        }
        catch (...) {
        }
        return error.error.code == ErrorCode::invalid_argument ? 2 : 1;
    }
    catch (const std::exception& error) {
        try {
            std::println(stderr, "{}", error.what());
            std::fflush(stderr);
        }
        catch (...) {
        }
        return 1;
    }
}
