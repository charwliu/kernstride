#pragma once
#include <CoreFoundation/CFCharacterSet.h>
#include <algorithm>
#include <boost/locale/utf.hpp>
#include "kernstride/json.hpp"
#include "native.hpp"

namespace ks {
inline bool valid_response_id(const O& object, const char* key) {
    auto value = object.if_contains(key);
    if (!value || !value->is_string()) {
        return false;
    }
    const auto& id = value->as_string();
    return id.find_first_not_of(' ') != S::npos &&
           std::ranges::none_of(id, [](unsigned char c) { return c < 32 || c == 127; });
}

inline bool no_response_errors(const O& object) {
    return get(object, "error").is_null() && get(object, "incomplete_details").is_null();
}

inline bool response_envelope(const O& object, const S& model) {
    return get(object, "object") == "response" && get(object, "model") == V(model) && valid_response_id(object, "id") &&
           !object.contains("choices") && !object.contains("sequence_number") && !object.contains("response") &&
           !object.contains("type");
}

inline const A* completed_probe(const V& result, const S& model) {
    auto obj = result.if_object();
    if (!obj || !response_envelope(*obj, model) || get(*obj, "status") != "completed" || !no_response_errors(*obj)) {
        return nullptr;
    }
    auto output = obj->if_contains("output");
    if (!output || !output->is_array()) {
        return nullptr;
    }
    std::set<S> ids;
    for (const auto& item : output->as_array()) {
        auto o = item.if_object();
        if (!o || get(*o, "status") != "completed" || !no_response_errors(*o) || !valid_response_id(*o, "id") ||
            !ids.insert(field(*o, "id")).second) {
            return nullptr;
        }
        if (get(*o, "type") == "function_call" &&
            (!valid_response_id(*o, "call_id") || !ids.insert(field(*o, "call_id")).second)) {
            return nullptr;
        }
    }
    return output->if_array();
}

inline const V* probe_text(const O& message) {
    auto content = message.if_contains("content");
    if (get(message, "type") != "message" || get(message, "role") != "assistant" || !content || !content->is_array() ||
        content->as_array().size() != 1) {
        return nullptr;
    }
    auto part = content->as_array().front().if_object();
    if (!part || !no_response_errors(*part) || get(*part, "type") != "output_text" || !get(*part, "text").is_string()) {
        return nullptr;
    }
    try {
        validate_message_fields(message, "item");
        validate_output_part(*part);
    }
    catch (const Error&) {
        return nullptr;
    }
    return part->if_contains("text");
}

inline bool accepts_red_probe(const V& result, const S& model) {
    auto output = completed_probe(result, model);
    if (!output || output->size() != 1) {
        return false;
    }
    auto text = probe_text(output->front().as_object());
    auto usage = result.as_object().if_contains("usage");
    if (!text || !usage || !usage->is_object()) {
        return false;
    }
    auto tokens = get(usage->as_object(), "input_tokens");
    // Trim Unicode White_Space only at the edges of the answer.
    const auto& answer = text->as_string();
    const auto whitespace = CFCharacterSetGetPredefined(kCFCharacterSetWhitespaceAndNewline);
    auto first = answer.end(), last = answer.end();
    for (auto it = answer.begin(); it != answer.end();) {
        auto start = it;
        auto point = boost::locale::utf::utf_traits<char>::decode(it, answer.end());
        if (point > 0x10ffff) return false;
        // CoreFoundation also includes U+200B, which is a format character.
        if (point == 0x200b || !CFCharacterSetIsLongCharacterMember(whitespace, point)) {
            if (first == answer.end()) first = start;
            last = it;
        }
    }
    static const std::regex red(R"(red[.!]?)", std::regex::icase);
    return ((tokens.is_int64() && tokens.as_int64() > 64) || (tokens.is_uint64() && tokens.as_uint64() > 64)) &&
           std::regex_match(first, last, red);
}

// Treat Unicode letters, marks, numbers, connector punctuation and join controls
// as identifier characters on either side of an ASCII challenge.
inline bool contains_challenge(std::string_view text, std::string_view value) {
    auto word = [&](size_t offset) {
        while (offset && (static_cast<unsigned char>(text[offset]) & 0xc0) == 0x80) {
            --offset;
        }
        auto first = text.begin() + offset;
        auto c = boost::locale::utf::utf_traits<char>::decode(first, text.end());
        return CFCharacterSetIsLongCharacterMember(CFCharacterSetGetPredefined(kCFCharacterSetAlphaNumeric), c) ||
               c == '_' || c == 0x200c || c == 0x200d || c == 0x203f || c == 0x2040 || c == 0x2054 || c == 0xfe33 ||
               c == 0xfe34 || (c >= 0xfe4d && c <= 0xfe4f) || c == 0xff3f;
    };
    for (size_t i = text.find(value); i != text.npos; i = text.find(value, i + 1)) {
        auto end = i + value.size();
        if ((!i || !word(i - 1)) && (end == text.size() || !word(end))) {
            return true;
        }
    }
    return false;
}

// Never invoke a host tool. Only the synthetic tool result contains the challenge.
template <class Send>
bool probe_tools(const S& model, int mode, Send send) {
    check(mode >= 0 && mode <= 3, "invalid tool probe");
    const bool parallel = mode == 1;
    const S instruction = parallel
                              ? "Call readTaskStatus twice in parallel, once for task alpha and once for task beta. "
                                "Return both exact status values."
                              : "Call readTaskStatus exactly once for task test. Return the exact status received.";
    A history{O{{"role", "user"}, {"content", instruction}}};
    auto tool = j::parse(
        R"({"type":"function","name":"readTaskStatus","description":"Return the current status of a task","parameters":{"type":"object","properties":{"task":{"type":"string"}},"required":["task"],"additionalProperties":false},"strict":true})");
    O body{{"model", model},
           {"input", history},
           {"tools", A{tool}},
           {"temperature", 0},
           {"max_output_tokens", 256},
           {"parallel_tool_calls", parallel},
           {"tool_choice", "auto"}};
    if (mode == 2) {
        body["tool_choice"] = "required";
    }
    if (mode == 3) {
        auto other = tool;
        other.as_object()["name"] = "readOtherStatus";
        body.at("tools").as_array().emplace_back(other);
        body["tool_choice"] = O{{"type", "function"}, {"name", "readTaskStatus"}};
    }
    auto response = send(body);
    auto items = completed_probe(response, model);
    if (!items) {
        return false;
    }
    std::set<S> expected = parallel ? std::set<S>{"alpha", "beta"} : std::set<S>{"test"};
    A outputs;
    std::vector<S> challenges;
    for (const auto& item : *items) {
        const auto& call = item.as_object();
        if (get(call, "type") == "message") {
            // Replay the same assistant preamble a real continuation would see.
            if (&item != &items->front() || !probe_text(call)) {
                return false;
            }
            history.push_back(item);
            continue;
        }
        if (get(call, "type") != "function_call" || get(call, "name") != "readTaskStatus" ||
            !get(call, "namespace").is_null() || !get(call, "arguments").is_string()) {
            return false;
        }
        // The continuation replays the entire item, including null fields.
        try {
            keys(call, response_call_fields, "item.");
        }
        catch (const Error&) {
            return false;
        }
        auto encoded = field(call, "arguments");
        if (!engine::json::parse(encoded)) {
            return false;
        }
        boost::system::error_code ec;
        auto args = j::parse(encoded, ec, {}, precise_json_options);
        auto id = field(call, "call_id");
        if (ec || !args.is_object() || args.as_object().size() != 1 || !get(args.as_object(), "task").is_string() ||
            !expected.erase(field(args.as_object(), "task"))) {
            return false;
        }
        history.push_back(item);
        challenges.push_back("KS_" + sha(uid("probe_")).substr(0, 8));
        outputs.emplace_back(O{{"type", "function_call_output"}, {"call_id", id}, {"output", challenges.back()}});
    }
    if (!expected.empty()) {
        return false;
    }
    for (const auto& output : outputs) {
        history.push_back(output);
    }
    body["input"] = std::move(history);
    body["tool_choice"] = "none";
    auto resumed = send(body);
    auto messages = completed_probe(resumed, model);
    if (!messages || messages->size() != 1 || resumed.at("id") == response.at("id")) {
        return false;
    }
    auto answer = probe_text(messages->front().as_object());
    if (!answer) {
        return false;
    }
    auto text = str(*answer);
    for (const auto& value : challenges) {
        if (!contains_challenge(text, value)) {
            return false;
        }
    }
    return true;
}
} // namespace ks
