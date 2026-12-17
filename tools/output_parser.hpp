#pragma once
#include <string>
#include <string_view>

namespace engine::cli {
// Token boundaries need not coincide with control markers. Only confirmed
// visible text reaches the sink. Tool validation belongs to the caller.
struct OutputParser {
    struct Invalid {
        const char* message;
        const char* code = "invalid_model_output";
    };
    static constexpr std::string_view tool = "<tool_call>";
    bool thinking = false;
    std::string pending, raw;
    // Keep only lengths, never a copy of hidden text. The opening marker
    // supplied by the prompt is outside the generated token budget.
    std::size_t reasoning_bytes = 0, reasoning_markers = 0;
    bool saw_reasoning = thinking;

    void push(std::string_view piece, auto&& append) {
        if (!raw.empty()) {
            raw += piece;
            return;
        }
        pending += piece;
        constexpr std::string_view begin = "<think>", end = "</think>";
        while (!pending.empty()) {
            auto i = pending.find('<');
            if (i != 0) {
                if (!thinking) {
                    append(pending.substr(0, i));
                } else {
                    reasoning_bytes += i == std::string::npos ? pending.size() : i;
                }
                pending.erase(0, i);
            } else if (pending.starts_with(begin)) {
                if (thinking) {
                    throw Invalid{"Nested reasoning marker"};
                }
                ++reasoning_markers;
                saw_reasoning = true;
                thinking = true;
                pending.erase(0, begin.size());
            } else if (pending.starts_with(end)) {
                ++reasoning_markers;
                thinking = false;
                pending.erase(0, end.size());
            } else if (begin.starts_with(pending) || end.starts_with(pending)) {
                return;
            } else if (!thinking && pending.starts_with(tool)) {
                raw.swap(pending);
                return;
            } else if (!thinking && tool.starts_with(pending)) {
                return;
            } else {
                if (!thinking) {
                    append("<");
                } else {
                    ++reasoning_bytes;
                }
                pending.erase(0, 1);
            }
        }
    }

    void finish(bool stopped, auto&& append) {
        if (thinking && stopped) {
            throw Invalid{"Invalid reasoning segment"};
        }
        if (thinking) {
            pending.clear();
        }
        if (!pending.empty() && pending != "<") {
            if (tool.starts_with(pending)) {
                throw Invalid{"Truncated tool call", "invalid_tool_call"};
            }
            if (stopped) {
                throw Invalid{"Incomplete reasoning marker"};
            }
        }
        if (!stopped && !raw.empty()) {
            throw Invalid{"Truncated tool call", "invalid_tool_call"};
        }
        if (stopped && pending == "<") {
            append("<");
        }
        pending.clear();
    }
};
} // namespace engine::cli
