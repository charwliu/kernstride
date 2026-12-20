#include <array>
#include <cmath>
#include <stdexcept>

#include "kernstride/inference.hpp"

namespace kernstride {
namespace {
    namespace json = engine::json;
    using V = json::Value;
    using O = V::Object;
    using A = V::Array;

    V stringValue(std::string_view value) {
        return V(std::string(value));
    }

    // Number is a public, manually constructible type. Validate its grammar
    // before dumping the fields while retaining the exact parsed lexeme.
    void checkNumbers(V& value) {
        if (auto* number = std::get_if<json::Number>(&value.data)) {
            auto parsed = json::parse(number->text);
            if (!parsed || !std::holds_alternative<json::Number>(parsed->data)) {
                throw std::invalid_argument("Expected a JSON number");
            }
            *number = std::get<json::Number>(std::move(parsed->data));
        } else if (auto* object = std::get_if<O>(&value.data)) {
            for (auto& [key, child] : *object) checkNumbers(child);
        } else if (auto* array = std::get_if<A>(&value.data)) {
            for (auto& child : *array) checkNumbers(child);
        }
    }

    V checkedFields(const Fields& fields) {
        V value(fields);
        checkNumbers(value);
        return value;
    }

    V part(const std::string& value) {
        return V(O{{"type", stringValue("input_text")}, {"text", V(value)}});
    }
    V part(const ImageInput& image) {
        constexpr std::array detail{"auto", "low", "high", "original"};
        return V(O{{"type", stringValue("input_image")}, {"image_url", V(image.dataURL)},
                   {"detail", stringValue(detail.at(size_t(image.detail)))}});
    }
    V part(const VideoInput& video) {
        constexpr std::array temporal{"auto", "paired"};
        O result{{"type", stringValue("input_video")},
                 {"video_data", V(video.dataURL)},
                 {"temporal_mode", stringValue(temporal.at(size_t(video.temporal)))}};
        if (video.interval) {
            result["start_us"] = json::number(video.interval->startUs);
            result["end_us"] = json::number(video.interval->endUs);
        }
        return V(std::move(result));
    }
    V encodeItem(const Message& message) {
        constexpr std::array roles{"system", "user", "assistant", "developer"};
        A content;
        for (const auto& p : message.content) {
            content.emplace_back(std::visit([](const auto& v) { return part(v); }, p));
        }
        return V(O{{"role", stringValue(roles.at(size_t(message.role)))}, {"content", V(std::move(content))}});
    }
    V encodeItem(const ToolCall& call) {
        return V(O{{"type", stringValue("function_call")},
                   {"call_id", V(call.id)},
                   {"name", V(call.name)},
                   {"arguments", V(json::dump(checkedFields(call.arguments)))}});
    }
    V encodeItem(const ToolResult& result) {
        return V(O{{"type", stringValue("function_call_output")}, {"call_id", V(result.id)}, {"output", V(result.output)}});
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
        O tool{{"type", stringValue("function")}, {"name", V(f.name)}, {"description", V(f.description)}};
        if (!f.parameters.empty()) {
            tool["parameters"] = checkedFields(f.parameters);
        }
        if (f.strict) {
            tool["strict"] = V(*f.strict);
        }
        functions.emplace_back(std::move(tool));
    }
    O body{{"input", V(std::move(history))},
           {"tools", V(std::move(functions))},
           {"temperature", json::number(options.temperature)},
           {"top_p", json::number(options.topP)},
           {"parallel_tool_calls", V(options.parallelTools)}};
    if (options.maxOutputTokens) {
        body["max_output_tokens"] = json::number(uint64_t(*options.maxOutputTokens));
    }
    if (options.reasoning) {
        body["reasoning"] = V(O{{"effort", stringValue("medium")}});
    }
    if (auto named = std::get_if<std::string>(&options.toolChoice)) {
        body["tool_choice"] = V(O{{"type", stringValue("function")}, {"name", V(*named)}});
    } else {
        constexpr std::array choices{"auto", "none", "required"};
        body["tool_choice"] = stringValue(choices.at(size_t(std::get<ToolChoice>(options.toolChoice))));
    }
    return json::dump(V(std::move(body)));
}
catch (const std::exception& e) {
    return std::unexpected(Error{400, e.what()});
}
} // namespace kernstride
