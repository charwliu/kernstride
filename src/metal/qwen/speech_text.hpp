#pragma once

#include <algorithm>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace engine::gpu {

inline std::string_view trimSpeechSpace(std::string_view text) {
    constexpr auto space = " \t\r\n";
    const auto first = text.find_first_not_of(space);
    if (first == text.npos) return {};
    return text.substr(first, text.find_last_not_of(space) - first + 1);
}

// Sentence segmentation can leave a quotation mark on one edge of a
// synthesis request. Remove only an unmatched edge, keeping punctuation,
// whitespace and balanced quotations in the text sent to the tokenizer.
inline std::optional<std::string> stripDanglingSpeechQuotes(std::string_view source) {
    const auto text = trimSpeechSpace(source);
    if (text.empty()) return std::nullopt;
    constexpr std::pair<std::string_view, std::string_view> pairs[] = {
        {"“", "”"}, {"‘", "’"}, {"「", "」"}, {"『", "』"}
    };
    auto isASCIILetter = [](char c) {
        return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
    };
    size_t left = 0, right = 0;
    for (auto [open, close] : pairs) {
        const bool starts = text.starts_with(open);
        const bool ends = text.ends_with(close);
        if (!starts && !ends) continue;
        size_t depth = 0;
        bool leadingPaired = false;
        bool trailingUnmatched = false;
        for (size_t cursor = 0; cursor < text.size();) {
            const auto nextOpen = text.find(open, cursor);
            const auto nextClose = text.find(close, cursor);
            if (nextOpen == text.npos && nextClose == text.npos) break;
            if (nextOpen < nextClose) {
                ++depth;
                cursor = nextOpen + open.size();
                continue;
            }
            cursor = nextClose + close.size();
            const bool afterLatinLetter = nextClose && isASCIILetter(text[nextClose - 1]);
            if (close == "’" && afterLatinLetter &&
                (cursor == text.size() ? depth == 0 : isASCIILetter(text[cursor]))) {
                continue; // A contraction or a final possessive apostrophe.
            }
            if (depth == 0) {
                trailingUnmatched = cursor == text.size();
            } else if (--depth == 0) {
                leadingPaired = true;
            }
        }
        if (starts && !leadingPaired) left = open.size();
        if (ends && trailingUnmatched) right = close.size();
    }
    if ((text.starts_with('"') || text.ends_with('"')) && std::ranges::count(text, '"') == 1) {
        if (text.starts_with('"')) left = 1;
        // A final straight double quote can also mark inches.
        else {
            const auto before = text.substr(0, text.size() - 1);
            constexpr std::string_view stops[] = {".", "?", "!", "。", "？", "！"};
            if (std::ranges::any_of(stops, [&](auto stop) { return before.ends_with(stop); })) right = 1;
        }
    }
    if ((!left && !right) || left + right >= text.size()) return std::nullopt;
    const auto offset = size_t(text.data() - source.data());
    std::string result(source.substr(0, offset));
    result.append(text.substr(left, text.size() - left - right));
    result.append(source.substr(offset + text.size()));
    return result;
}

} // namespace engine::gpu
