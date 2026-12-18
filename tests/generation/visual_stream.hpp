#pragma once
#include "response_audit.hpp"

namespace audit {
inline Responses visual_result(const j::object& obj, bool chat) {
    identity(obj, chat);
    Responses result;
    result.accounting = obj.at("usage");
    result.id = obj.at("id");
    result.model = obj.at("model");
    if (chat) {
        require(!obj.contains("error") && obj.at("object") == "chat.completion" &&
                obj.at("choices").as_array().size() == 1);
        const auto& choice = obj.at("choices").at(0);
        const auto& msg = choice.at("message").as_object();
        require(count(choice.at("index")) == 0 && msg.at("role") == "assistant" && !msg.contains("tool_calls"));
        result.status = choice.at("finish_reason").as_string();
        require(result.status == "stop" || result.status == "length");
        result.text = msg.at("content").as_string();
        usage(obj.at("usage").as_object(), true);
    } else {
        result.status = obj.at("status").as_string();
        terminal(obj, result.status);
        const auto& items = obj.at("output").as_array();
        require(items.size() <= 1);
        if (!items.empty()) {
            message(items.front(), result.status);
            const auto& content = items.front().at("content").as_array();
            require(content.size() == 1);
            result.text = content.front().at("text").as_string();
            part(content.front(), result.text);
            require(!result.text.empty());
        }
    }
    return result;
}

// Local server emits one JSON data line per event. Keep incomplete curl
// fragments buffered so cancellation only observes fully published events.
struct VisualStream {
    explicit VisualStream(bool chat) : chat(chat) {}
    bool chat, done = false;
    Responses response;
    std::string line, label, data;
    bool cr = false;
    size_t chunks = 0;

    void record() {
        require(!done && !data.empty());
        if (chat) {
            require(label.empty());
            if (data == "[DONE]") {
                require(!response.status.empty());
                done = true;
                return;
            }
            require(response.status.empty());
            auto frame = j::parse(data);
            auto& obj = frame.as_object();
            require(!obj.contains("error") && !obj.contains("type") && !obj.contains("sequence_number") &&
                    obj.at("object") == "chat.completion.chunk" && obj.at("choices").as_array().size() == 1);
            identity(obj, true);
            if (!chunks) {
                response.id = obj.at("id");
                response.model = obj.at("model");
                response.created = obj.at("created");
            }
            require(obj.at("id") == response.id && obj.at("model") == response.model &&
                    obj.at("created") == response.created);
            auto& choice = obj.at("choices").at(0);
            auto& delta = choice.at("delta").as_object();
            const auto& reason = choice.at("finish_reason");
            require(count(choice.at("index")) == 0 && !delta.contains("tool_calls"));
            if (!chunks++) {
                require(delta.at("role") == "assistant" && reason.is_null());
            } else {
                require(!delta.contains("role"));
            }
            if (!reason.is_null()) {
                require((reason == "stop" || reason == "length") && delta.empty());
                response.status = reason.as_string().c_str();
            } else if (auto content = delta.if_contains("content")) {
                const auto& s = content->as_string();
                response.text.append(s.data(), s.size());
            } else {
                require(chunks == 1);
            }
        } else {
            auto event = j::parse(data);
            require(event.at("type").as_string() == label);
            response.accept(event.as_object());
            done = !response.status.empty();
        }
    }

    void feed(std::string_view bytes, bool stop_at_delta = false) {
        for (char c : bytes) {
            require(!done && (!cr || c == '\n'));
            cr = c == '\r';
            if (cr) continue;
            if (c != '\n') {
                line += c;
            } else if (line.empty()) {
                record();
                data.clear();
                label.clear();
                if (stop_at_delta && !response.text.empty()) return;
            } else {
                if (!chat && line.starts_with("event: ") && label.empty() && data.empty()) {
                    label = line.substr(7);
                    require(!label.empty());
                } else {
                    require(line.starts_with("data: ") && data.empty() && line.size() > 6);
                    data = line.substr(6);
                }
                line.clear();
            }
        }
    }
};
} // namespace audit
