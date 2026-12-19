#pragma once
#include <array>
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
    static constexpr std::string_view tool = "<tool_call>", tool_end = "</tool_call>";
    static constexpr std::string_view begin = "<think>", end = "</think>";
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
        scan(piece, [&](std::string_view bytes, bool hidden) {
            observe(bytes, hidden);
            if (!hidden) append(std::string(bytes));
        }, [&](std::string_view) { observe({}, thinking); });
    }

    void scan(std::string_view piece, auto&& observe, auto&& marker) {
        if (!raw.empty()) {
            raw += piece;
            return;
        }
        pending += piece;
        while (!pending.empty()) {
            auto i = pending.find('<');
            if (i != 0) {
                const auto bytes = std::string_view(pending).substr(0, i);
                content(bytes.size());
                observe(bytes, thinking);
                pending.erase(0, i);
            } else if (pending.starts_with(begin)) {
                if (thinking) {
                    throw Invalid{"Nested reasoning marker"};
                }
                marker(begin);
                segment_started = false;
                ++reasoning_markers;
                saw_reasoning = true;
                thinking = true;
                pending.erase(0, begin.size());
            } else if (pending.starts_with(end)) {
                if (!thinking) {
                    throw Invalid{"Unexpected reasoning end marker"};
                }
                marker(end);
                segment_started = false;
                ++reasoning_markers;
                thinking = false;
                pending.erase(0, end.size());
            } else if (begin.starts_with(pending) || end.starts_with(pending)) {
                return;
            } else if (!thinking && pending.starts_with(tool)) {
                raw.swap(pending);
                return;
            } else if (!thinking && pending.starts_with(tool_end)) {
                throw Invalid{"Unexpected tool end marker", "invalid_tool_call"};
            } else if (!thinking && (tool.starts_with(pending) || tool_end.starts_with(pending))) {
                return;
            } else {
                content(1);
                observe("<", thinking);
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
            const bool reasoning_prefix = begin.starts_with(pending) || end.starts_with(pending);
            if (!reasoning_prefix && (tool.starts_with(pending) || (stopped && tool_end.starts_with(pending)))) {
                throw Invalid{"Truncated tool call", "invalid_tool_call"};
            }
            if (stopped) {
                throw Invalid{"Incomplete output marker"};
            }
        }
        // A closing tag ends one call. EOS confirms the end of the group.
        if (!stopped && !raw.empty()) {
            throw Invalid{"Truncated tool call", "invalid_tool_call"};
        }
        if (stopped && pending == "<") {
            append("<");
        }
        pending.clear();
    }
};

// Count original token IDs before UTF-8 assembly. A delimiter may span tokens,
// and a token may also contain content on either side of a delimiter fragment.
class ReasoningCounter {
    OutputParser parser;
    // Only an incomplete marker can survive scan(). Keep one origin per byte.
    std::array<std::size_t, OutputParser::tool_end.size()> origins{};
    std::size_t serial = 0, last_hidden = 0;
    bool done = false;

    void include(std::size_t id) {
        if (id != last_hidden) {
            ++tokens;
            last_hidden = id;
        }
    }

public:
    std::size_t tokens = 0, empty = 0;

    explicit ReasoningCounter(bool thinking) : parser{thinking, {}, {}} {}

    void push(std::string_view bytes) {
        if (done) return;
        if (bytes.empty()) {
            if (parser.thinking) {
                ++tokens;
                ++empty;
            }
            return;
        }
        ++serial;
        const auto previous = parser.pending.size();
        std::size_t offset = 0;
        auto content = [&](std::string_view span, bool hidden) {
            const auto end = offset + span.size();
            if (hidden) {
                for (auto i = offset; i < end && i < previous; ++i) include(origins[i]);
                if (end > previous) include(serial);
            }
            offset = end;
        };
        try {
            parser.scan(bytes, content, [&](std::string_view marker) { offset += marker.size(); });
        } catch (const OutputParser::Invalid&) {
            // The receiving parser owns model output error classification.
            done = true;
            return;
        }
        if (!parser.raw.empty()) {
            done = true; // Everything following the first tool opener is tool data.
            parser.raw.clear();
            return;
        }
        for (std::size_t i = 0; i < parser.pending.size(); ++i) {
            origins[i] = offset + i < previous ? origins[offset + i] : serial;
        }
    }

    void finish() {
        if (!done && parser.thinking) {
            for (std::size_t i = 0; i < parser.pending.size(); ++i) include(origins[i]);
        }
        done = true;
    }
};
} // namespace engine::cli
