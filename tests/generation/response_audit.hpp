#pragma once
#include <boost/json.hpp>
#include <optional>
#include <stdexcept>
#include <string>

namespace audit {
namespace j = boost::json;
inline void require(bool ok) {
    if (!ok) {
        throw std::runtime_error("Unexpected language stream record");
    }
}

inline uint64_t count(const j::value& value) {
    require(value.is_uint64() || (value.is_int64() && value.as_int64() >= 0));
    return value.to_number<uint64_t>();
}

inline void identity(const j::object& r, bool chat) {
    require(!r.at("id").as_string().empty() && !r.at("model").as_string().empty());
    count(r.at(chat ? "created" : "created_at"));
}

inline void usage(const j::object& u, bool chat, std::optional<uint64_t> expected = {}) {
    auto input = count(u.at(chat ? "prompt_tokens" : "input_tokens"));
    auto output = count(u.at(chat ? "completion_tokens" : "output_tokens"));
    auto total = count(u.at("total_tokens"));
    require(input && output && total >= input && total - input == output && (!expected || input == *expected));
    require(count(u.at(chat ? "prompt_tokens_details" : "input_tokens_details").at("cached_tokens")) <= input);
    require(count(u.at(chat ? "completion_tokens_details" : "output_tokens_details").at("reasoning_tokens")) <= output);
}

inline void part(const j::value& p, std::string_view text) {
    require(p.at("type") == "output_text" && p.at("text").as_string() == text &&
            p.at("annotations").as_array().empty());
}

inline void message(const j::value& item, std::string_view status) {
    require(item.at("type") == "message" && item.at("role") == "assistant" && !item.at("id").as_string().empty() &&
            item.at("status").as_string() == status);
}

inline void terminal(const j::object& r, std::string_view status, std::optional<uint64_t> expected = {}) {
    require(r.at("object") == "response" && r.at("status").as_string() == status && r.at("error").is_null());
    require(status == "completed"
                ? r.at("incomplete_details").is_null()
                : status == "incomplete" && r.at("incomplete_details").at("reason") == "max_output_tokens");
    usage(r.at("usage").as_object(), false, expected);
}

// Follow Output::publish_text and Output::finish. Each closed item must reappear
// unchanged in the terminal output, including the no-visible-text case.
struct Responses {
    enum class Phase {
        idle,
        message,
        content,
        text_done,
        part_done,
        tool,
        arguments,
        tool_done
    };
    unsigned sequence = 0;
    j::value id, model, created, current, accounting;
    j::array output;
    std::string text, status, arguments;
    std::optional<uint64_t> expected_tokens;
    Phase phase = Phase::idle;
    bool allow_tools = false;

    void accept(const j::object& event) {
        require(status.empty() && count(event.at("sequence_number")) == sequence && !event.contains("choices") &&
                !event.contains("error"));
        const auto& type = event.at("type").as_string();
        const bool start = sequence < 2;
        if (start) {
            require(type == (sequence ? "response.in_progress" : "response.created"));
        }
        ++sequence;
        if (start || type == "response.completed" || type == "response.incomplete") {
            const auto& r = event.at("response").as_object();
            identity(r, false);
            if (sequence == 1) {
                id = r.at("id");
                model = r.at("model");
                created = r.at("created_at");
            }
            require(r.at("object") == "response" && r.at("id") == id && r.at("model") == model &&
                    r.at("created_at") == created && r.at("error").is_null());
            if (start) {
                require(r.at("status") == "in_progress" && r.at("output").as_array().empty() &&
                        r.at("incomplete_details").is_null() && r.at("usage").is_null());
                return;
            }
            const auto end = type == "response.completed" ? "completed" : "incomplete";
            terminal(r, end, expected_tokens);
            accounting = r.at("usage");
            require(phase == Phase::idle && r.at("output") == output);
            for (const auto& item : output) {
                require(item.at("status") == end);
            }
            status = end;
            return;
        }
        require(!event.contains("response") && count(event.at("output_index")) == output.size());
        if (type == "response.output_item.added") {
            require(phase == Phase::idle);
            current = event.at("item");
            if (current.at("type") == "message") {
                message(current, "in_progress");
                require(output.empty() && current.at("content").as_array().empty());
                phase = Phase::message;
            } else {
                require(allow_tools && current.at("type") == "function_call" && current.at("status") == "in_progress" &&
                        current.at("arguments") == "" && !current.at("name").as_string().empty() &&
                        !current.at("id").as_string().empty() && !current.at("call_id").as_string().empty());
                for (const auto& prior : output) {
                    require(prior.at("id") != current.at("id") &&
                            (prior.at("type") != "function_call" || prior.at("call_id") != current.at("call_id")));
                }
                arguments.clear();
                phase = Phase::tool;
            }
        } else if (type == "response.output_item.done") {
            require(phase == Phase::part_done || phase == Phase::tool_done);
            const auto& item = event.at("item");
            if (phase == Phase::part_done) {
                require(item.at("status") == "completed" || item.at("status") == "incomplete");
                current.at("status") = item.at("status");
            } else {
                current.at("status") = "completed";
            }
            require(item == current);
            output.push_back(item);
            phase = Phase::idle;
        } else {
            require(phase != Phase::idle && event.at("item_id") == current.at("id"));
            if (type == "response.function_call_arguments.delta") {
                require(phase == Phase::tool || phase == Phase::arguments);
                const auto& delta = event.at("delta").as_string();
                require(!delta.empty());
                arguments.append(delta.data(), delta.size());
                phase = Phase::arguments;
            } else if (type == "response.function_call_arguments.done") {
                require(phase == Phase::arguments && event.at("name") == current.at("name") &&
                        event.at("arguments").as_string() == arguments && j::parse(arguments).is_object());
                current.at("arguments") = arguments;
                phase = Phase::tool_done;
            } else {
                require(count(event.at("content_index")) == 0);
                if (type == "response.content_part.added") {
                    require(phase == Phase::message);
                    part(event.at("part"), "");
                    phase = Phase::content;
                } else if (type == "response.output_text.delta") {
                    const auto& delta = event.at("delta").as_string();
                    require(phase == Phase::content && !delta.empty());
                    text.append(delta.data(), delta.size());
                } else if (type == "response.output_text.done") {
                    require(phase == Phase::content && !text.empty() && event.at("text").as_string() == text);
                    phase = Phase::text_done;
                } else {
                    require(type == "response.content_part.done" && phase == Phase::text_done);
                    part(event.at("part"), text);
                    current.at("content") = j::array{event.at("part")};
                    phase = Phase::part_done;
                }
            }
        }
    }
};

template <class Stream>
std::string read_response(Stream& stream, uint64_t tokens, bool allow_tools = false) {
    Responses records;
    records.expected_tokens = tokens;
    records.allow_tools = allow_tools;
    for (;;) {
        auto next = stream.next();
        if (!next) {
            require(next.error().code == 410 && !records.status.empty());
            return records.text;
        }
        records.accept(j::parse(*next).as_object());
    }
}
} // namespace audit
