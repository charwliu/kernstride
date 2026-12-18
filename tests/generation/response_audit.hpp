#pragma once
#include <boost/json.hpp>
#include <optional>
#include <stdexcept>
#include <string>

namespace audit {
namespace j = boost::json;
inline void require(bool ok) {
    if (!ok) throw std::runtime_error("Unexpected language stream record");
}

// Both the embedded API and HTTP expose Output's ordered Responses events.
struct Responses {
    unsigned sequence = 0;
    j::value id, model, created;
    std::string text, status;
    std::optional<uint64_t> expected_tokens;

    void accept(const j::object& event) {
        require(status.empty() && event.at("sequence_number") == sequence &&
                !event.contains("choices") && !event.contains("error"));
        const auto& type = event.at("type").as_string();
        bool start = sequence < 2;
        if (start) require(type == (sequence ? "response.in_progress" : "response.created"));
        ++sequence;
        if (start || type == "response.completed" || type == "response.incomplete") {
            const auto& r = event.at("response").as_object();
            if (sequence == 1) {
                id = r.at("id");
                model = r.at("model");
                created = r.at("created_at");
                require(!id.as_string().empty() && !model.as_string().empty() && created.is_int64());
            }
            require(r.at("id") == id && r.at("model") == model && r.at("created_at") == created &&
                    r.at("error").is_null());
            if (start) {
                require(r.at("status") == "in_progress" && r.at("output").as_array().empty() &&
                        r.at("incomplete_details").is_null());
                return;
            }
            require(type == "response.completed" ? r.at("incomplete_details").is_null()
                                                  : r.at("incomplete_details").at("reason") == "max_output_tokens");
            if (expected_tokens) require(r.at("usage").at("input_tokens") == *expected_tokens);
            status = type == "response.completed" ? "completed" : "incomplete";
            require(r.at("status").as_string() == status);
            if (!text.empty()) {
                const auto& message = r.at("output").at(0);
                require(message.at("type") == "message" && message.at("status").as_string() == status &&
                        message.at("content").at(0).at("text").as_string() == text);
            }
            return;
        }
        require(!event.contains("response"));
        if (type == "response.output_text.delta") {
            const auto& delta = event.at("delta").as_string();
            require(!delta.empty());
            text.append(delta.data(), delta.size());
        } else if (type == "response.output_text.done") {
            require(event.at("text").as_string() == text);
        } else {
            require(type == "response.output_item.added" || type == "response.output_item.done" ||
                    type == "response.content_part.added" || type == "response.content_part.done" ||
                    type == "response.function_call_arguments.delta" || type == "response.function_call_arguments.done");
        }
    }
};

template <class Stream>
std::string read_response(Stream& stream, uint64_t tokens) {
    Responses records;
    records.expected_tokens = tokens;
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
