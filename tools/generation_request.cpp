/**
 * @file
 * @brief 统一生成请求的参数、UTF-8、计数和后端组合验证。
 */
#include "generation_request.hpp"
#include <algorithm>
#include <charconv>
#include <set>
#include "kernstride/generation.hpp"
#include "kernstride/json.hpp"

namespace engine::cli {
Result<GenerationRequest> parse_generation_request(std::span<const std::string_view> arguments) {
    return attempt([&] {
        GenerationRequest request;
        if (!arguments.empty() && arguments.front() == "run") {
            request.conversation = true;
            request.input_mode = InputMode::chat;
            request.max_tokens = 256;
        } else {
            require(!arguments.empty() && arguments.front() == "bench", ErrorCode::invalid_argument, "Unknown command");
        }
        arguments = arguments.subspan(1);
        require(!arguments.empty() && !arguments.front().empty() && !arguments.front().starts_with("--"),
                ErrorCode::invalid_argument,
                "Expected MODEL_PATH");
        for (const auto argument : arguments) {
            require(argument.find('\0') == std::string_view::npos, ErrorCode::invalid_argument, "NUL in CLI argument");
        }
        request.model = arguments.front();
        std::set<std::string_view> seen;
        bool has_prompt = false, positional = false;
        size_t ordered_bytes = 0;
        for (size_t i = 1; i < arguments.size(); ++i) {
            const auto flag = arguments[i];
            if (request.conversation) {
                if (!positional && flag == "--") {
                    positional = true;
                    continue;
                }
                if (positional || !flag.starts_with("--")) {
                    const auto used = request.prompt.size() + (request.single_turn ? 1 : 0);
                    require(valid_prompt(flag, used), ErrorCode::invalid_argument, prompt_error);
                    if (request.single_turn) {
                        request.prompt += ' ';
                    }
                    request.prompt += flag;
                    request.single_turn = true;
                    continue;
                }
                if (flag == "--video-range-us") {
                    require(i + 2 < arguments.size() && !request.parts.empty() &&
                                request.parts.back().first == "--video" &&
                                !request.video_ranges.contains(request.parts.size() - 1),
                            ErrorCode::invalid_argument,
                            "Expected --video FILE --video-range-us START END");
                    auto timestamp = [&] {
                        auto value = arguments[++i];
                        uint64_t us = 0;
                        require(!value.empty(), ErrorCode::invalid_argument, "Missing video timestamp");
                        auto end = value.data() + value.size();
                        auto parsed = std::from_chars(value.data(), end, us);
                        require(parsed.ec == std::errc{} && parsed.ptr == end && us <= 600000000,
                                ErrorCode::invalid_argument,
                                "Invalid video timestamp");
                        return us;
                    };
                    auto start = timestamp();
                    auto end = timestamp();
                    require(start < end, ErrorCode::invalid_argument, "Empty video range");
                    request.video_ranges.emplace(request.parts.size() - 1, std::pair{start, end});
                    continue;
                }
                if (flag == "--text" || flag == "--image" || flag == "--video") {
                    require(i + 1 < arguments.size(), ErrorCode::invalid_argument, "Missing content value");
                    const auto value = arguments[++i];
                    if (flag == "--text") {
                        require(valid_prompt(value, ordered_bytes), ErrorCode::invalid_argument, prompt_error);
                        ordered_bytes += value.size();
                    }
                    request.parts.emplace_back(flag, value);
                    continue;
                }
                request.local_options = true;
            }
            require(seen.insert(flag).second, ErrorCode::invalid_argument, "Repeated generation option");
            require(!request.conversation || (flag != "--output" && flag != "--prompt" && flag != "--input-mode" &&
                                              flag != "--trace" && flag != "--metrics"),
                    ErrorCode::invalid_argument,
                    "Option applies only to one-shot generation");
            if (flag == "--learn-lookup") {
                request.learn_lookup = true;
                continue;
            }
            if (flag == "--mtp") {
                request.mtp = true;
                continue;
            }
            if (flag == "--trace" || flag == "--metrics") {
                if (flag == "--trace") {
                    request.trace = true;
                } else {
                    request.metrics = true;
                }
                continue;
            }
            require(flag == "--output" || flag == "--prompt" || flag == "--backend" || flag == "--input-mode" ||
                        flag == "--capacity" || flag == "--max-tokens" || flag == "--draft-model" ||
                        flag == "--verify-rows" || flag == "--kv-format",
                    ErrorCode::invalid_argument,
                    "Unknown generation option");
            require(i + 1 < arguments.size(), ErrorCode::invalid_argument, "Missing generation option value");
            const auto value = arguments[++i];
            if (flag == "--prompt") {
                require(valid_prompt(value), ErrorCode::invalid_argument, prompt_error);
                request.prompt = value;
                has_prompt = true;
            } else if (flag == "--verify-rows") {
                require(value == "4" || value == "8" || value == "16",
                        ErrorCode::invalid_argument,
                        "Expected DFlash2 verification rows 4|8|16");
                request.verify_rows = value == "4" ? 4u : value == "8" ? 8u : 16u;
            } else if (flag == "--draft-model") {
                require(!value.empty(), ErrorCode::invalid_argument, "Empty DFlash2 draft directory");
                request.draft_model = value;
            } else if (flag == "--kv-format") {
                require(
                    value == "bf16" || value == "int8", ErrorCode::invalid_argument, "Expected KV format bf16|int8");
                request.kv_format = value == "int8" ? Qwen4KvFormat::int8 : Qwen4KvFormat::bf16;
            } else if (flag == "--backend") {
                require(value == "cpu" || value == "metal", ErrorCode::invalid_argument, "Expected backend cpu|metal");
                request.backend = value == "cpu" ? GenerationBackend::cpu : GenerationBackend::metal;
            } else if (flag == "--input-mode") {
                require(value == "raw" || value == "chat", ErrorCode::invalid_argument, "Expected input mode raw|chat");
                request.input_mode = value == "raw" ? InputMode::raw : InputMode::chat;
            } else if (flag == "--capacity" || flag == "--max-tokens") {
                auto count = parse_positive_count(value);
                if (!count) {
                    fail_owned(std::move(count).error());
                }
                if (flag == "--capacity") {
                    require(*count <= 131072, ErrorCode::invalid_argument, "Generation capacity exceeds 131072");
                    request.capacity = *count;
                } else {
                    request.max_tokens = *count;
                }
            } else {
                require(!value.empty(), ErrorCode::invalid_argument, "Empty generation path");
                request.output = value;
            }
        }
        if (!request.parts.empty()) {
            require(!request.single_turn, ErrorCode::invalid_argument, "Use --text with ordered input");
            const bool media = std::ranges::any_of(request.parts, [](const auto& p) { return p.first != "--text"; });
            require(!media || !request.local_options, ErrorCode::invalid_argument, "Media requires server execution");
            if (!media) {
                for (const auto& part : request.parts) {
                    request.prompt += part.second;
                }
                request.parts.clear();
            }
            request.single_turn = true;
        }
        require(request.conversation || (has_prompt && !request.output.empty()),
                ErrorCode::invalid_argument,
                "Expected --prompt and --output");
        require(!request.kv_format || request.backend == GenerationBackend::metal,
                ErrorCode::invalid_argument,
                "KV format requires the Qwen4 Metal graph");
        require((!request.verify_rows && !request.learn_lookup) || !request.draft_model.empty(),
                ErrorCode::invalid_argument,
                "--verify-rows and --learn-lookup require --draft-model");
        require(request.draft_model.empty() ||
                    (!request.mtp && !request.trace && request.backend == GenerationBackend::metal),
                ErrorCode::invalid_argument,
                "DFlash2 requires Metal and exclusive token selection");
        return request;
    });
}
} // namespace engine::cli
