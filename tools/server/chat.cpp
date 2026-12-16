#include <array>
#include <boost/json.hpp>

#include "kernstride/inference.hpp"

namespace kernstride {
namespace {
    namespace j = boost::json;
    using O = j::object;
    using A = j::array;

    j::value field(const engine::json::Value& value) {
        return std::visit(
            [](const auto& item) -> j::value {
                using T = std::decay_t<decltype(item)>;
                if constexpr (std::is_same_v<T, engine::json::Number>) {
                    auto n = j::parse(item.text);
                    if (!n.is_number()) {
                        throw std::invalid_argument("Expected a JSON number");
                    }
                    return n;
                } else if constexpr (std::is_same_v<T, Fields>) {
                    O result;
                    for (const auto& [key, v] : item) {
                        result[key] = field(v);
                    }
                    return result;
                } else if constexpr (std::is_same_v<T, engine::json::Value::Array>) {
                    A result;
                    for (const auto& v : item) {
                        result.emplace_back(field(v));
                    }
                    return result;
                } else {
                    return j::value(item);
                }
            },
            value.data);
    }

    O part(const std::string& text) {
        return {{"type", "input_text"}, {"text", text}};
    }
    O part(const ImageInput& image) {
        constexpr std::array detail{"auto", "low", "high", "original"};
        return {{"type", "input_image"}, {"image_url", image.dataURL}, {"detail", detail.at(size_t(image.detail))}};
    }
    O part(const VideoInput& video) {
        constexpr std::array temporal{"auto", "paired"};
        O result{{"type", "input_video"},
                 {"video_data", video.dataURL},
                 {"temporal_mode", temporal.at(size_t(video.temporal))}};
        if (video.interval) {
            result["start_us"] = video.interval->startUs;
            result["end_us"] = video.interval->endUs;
        }
        return result;
    }
    O encodeItem(const Message& message) {
        constexpr std::array roles{"system", "user", "assistant", "developer"};
        A content;
        for (const auto& p : message.content) {
            content.emplace_back(std::visit([](const auto& v) { return part(v); }, p));
        }
        return {{"role", roles.at(size_t(message.role))}, {"content", content}};
    }
    O encodeItem(const ToolCall& call) {
        return {{"type", "function_call"},
                {"call_id", call.id},
                {"name", call.name},
                {"arguments", j::serialize(field(engine::json::Value(call.arguments)))}};
    }
    O encodeItem(const ToolResult& result) {
        return {{"type", "function_call_output"}, {"call_id", result.id}, {"output", result.output}};
    }
} // namespace

Result<std::string> ChatRequest::encode() const try {
    if (!std::isfinite(options.temperature) || !std::isfinite(options.topP)) {
        return std::unexpected(Error{400, "Non-finite sampling options"});
    }
    A history, functions;
    for (const auto& item : input) {
        history.emplace_back(std::visit([](const auto& v) { return encodeItem(v); }, item));
    }
    for (const auto& f : tools) {
        O tool{{"type", "function"},
               {"name", f.name},
               {"description", f.description},
               {"parameters", field(engine::json::Value(f.parameters))}};
        if (f.strict) {
            tool["strict"] = *f.strict;
        }
        functions.emplace_back(std::move(tool));
    }
    O body{{"input", std::move(history)},
           {"tools", std::move(functions)},
           {"temperature", options.temperature},
           {"top_p", options.topP},
           {"parallel_tool_calls", options.parallelTools}};
    if (options.maxOutputTokens) {
        body["max_output_tokens"] = *options.maxOutputTokens;
    }
    if (options.reasoning) {
        body["reasoning"] = O{{"effort", "medium"}};
    }
    if (auto named = std::get_if<std::string>(&options.toolChoice)) {
        body["tool_choice"] = O{{"type", "function"}, {"name", *named}};
    } else {
        constexpr std::array choices{"auto", "none", "required"};
        body["tool_choice"] = choices.at(size_t(std::get<ToolChoice>(options.toolChoice)));
    }
    return j::serialize(body);
}
catch (const std::exception& e) {
    return std::unexpected(Error{400, e.what()});
}
} // namespace kernstride
