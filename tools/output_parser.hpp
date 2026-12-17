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
    std::size_t text_segments = 0, reasoning_segments = 0;
    bool saw_reasoning = thinking, segment_started = false;

    // A marker separates token runs. Transport boundaries and literal '<'
    // characters within one run do not start new segments.
    void content(std::size_t bytes) {
        if (!segment_started) {
            ++(thinking ? reasoning_segments : text_segments);
            segment_started = true;
        }
        if (thinking) {
            reasoning_bytes += bytes;
        }
    }

    void push(std::string_view piece, auto&& append) {
        push(piece, append, [](std::string_view, bool) {});
    }

    // An empty observation closes the current segment at a control marker.
    void push(std::string_view piece, auto&& append, auto&& observe) {
        if (!raw.empty()) {
            raw += piece;
            return;
        }
        pending += piece;
        constexpr std::string_view begin = "<think>", end = "</think>";
        while (!pending.empty()) {
            auto i = pending.find('<');
            if (i != 0) {
                const auto bytes = std::string_view(pending).substr(0, i);
                content(bytes.size());
                observe(bytes, thinking);
                if (!thinking) {
                    append(pending.substr(0, i));
                }
                pending.erase(0, i);
            } else if (pending.starts_with(begin)) {
                if (thinking) {
                    throw Invalid{"Nested reasoning marker"};
                }
                observe({}, thinking);
                segment_started = false;
                ++reasoning_markers;
                saw_reasoning = true;
                thinking = true;
                pending.erase(0, begin.size());
            } else if (pending.starts_with(end)) {
                observe({}, thinking);
                segment_started = false;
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
                content(1);
                observe("<", thinking);
                if (!thinking) {
                    append("<");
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
