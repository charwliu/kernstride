#pragma once

#include <algorithm>
#include <iterator>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace engine::gpu {

inline constexpr unsigned speech_default_seed = 42;

// A straight apostrophe in an English contraction just before a comma can
// lead BF16 Vivian to insert a word. Keep the text and only vary its sampling.
inline bool usesContractionSeed(std::string_view text, std::string_view language,
                               std::string_view voice, bool packed) {
    if (packed || voice != "vivian" || language != "english") return false;

    const auto isLetter = [](char letter) {
        return (letter >= 'a' && letter <= 'z') || (letter >= 'A' && letter <= 'Z');
    };
    const auto lowercase = [](std::string_view word) {
        std::string result(word);
        for (auto& letter : result) {
            if (letter >= 'A' && letter <= 'Z') letter += 'a' - 'A';
        }
        return result;
    };
    for (auto comma = text.find(','); comma != text.npos; comma = text.find(',', comma + 1)) {
        auto suffixStart = comma;
        while (suffixStart && isLetter(text[suffixStart - 1])) --suffixStart;
        if (suffixStart == comma || suffixStart < 2 || text[suffixStart - 1] != '\'' ||
            !isLetter(text[suffixStart - 2])) continue;

        const auto suffix = lowercase(text.substr(suffixStart, comma - suffixStart));
        if (suffix == "t" && suffixStart >= 3 && (text[suffixStart - 2] == 'n' || text[suffixStart - 2] == 'N') &&
            isLetter(text[suffixStart - 3])) return true;
        if (suffix == "m" || suffix == "re" || suffix == "ve" || suffix == "ll" || suffix == "d") return true;
        if (suffix != "s") continue;

        // Restrict 's to familiar contractions so possessives keep the default.
        const auto apostrophe = suffixStart - 1;
        auto wordStart = apostrophe;
        while (wordStart && isLetter(text[wordStart - 1])) --wordStart;
        const auto stem = lowercase(text.substr(wordStart, apostrophe - wordStart));
        constexpr std::string_view stems[] = {
            "he", "she", "it", "that", "this", "there", "here", "who", "what", "where", "when", "why", "how", "let"
        };
        if (std::ranges::find(stems, stem) != std::end(stems)) return true;
    }
    return false;
}

inline unsigned speechSamplingSeed(std::string_view text, std::string_view language,
                                   std::string_view voice, bool packed, bool expandedStandaloneLetters) {
    if (!packed && language == "english" && voice == "vivian" &&
        (expandedStandaloneLetters || usesContractionSeed(text, language, voice, packed))) return 43;
    return speech_default_seed;
}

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

inline std::string prepareSpeechConditioning(std::string_view source, bool chinese) {
    const auto stripped = stripDanglingSpeechQuotes(source);
    const auto text = stripped ? std::string_view(*stripped) : source;
    if (!chinese || (text.find("…") == text.npos && text.find("⋯") == text.npos)) return std::string(text);

    constexpr auto horizontalSpace = " \t";
    constexpr std::string_view pauses[] = {"，", "。", "；", "、", "：", "！", "？", ",", ".", "!", "?", ";", ":", "\r", "\n"};
    constexpr std::string_view opening[] = {"“", "‘", "「", "『", "《", "〈", "（", "("};
    constexpr std::string_view closing[] = {"”", "’", "」", "』", "》", "〉", "）", ")"};
    const auto isEllipsis = [](std::string_view rest) { return rest.starts_with("…") || rest.starts_with("⋯"); };

    std::string result;
    result.reserve(text.size());
    for (size_t cursor = 0; cursor < text.size();) {
        if (!isEllipsis(text.substr(cursor))) {
            result.push_back(text[cursor++]);
            continue;
        }
        do { cursor += std::string_view("…").size(); } while (isEllipsis(text.substr(cursor)));
        const auto next = text.find_first_not_of(horizontalSpace, cursor);
        cursor = next == text.npos ? text.size() : next;
        const auto last = result.find_last_not_of(horizontalSpace);
        result.resize(last == result.npos ? 0 : last + 1);

        const std::string_view before(result), after = text.substr(cursor);
        const auto endsWith = [&](auto mark) { return before.ends_with(mark); };
        const auto startsWith = [&](auto mark) { return after.starts_with(mark); };
        if (!before.empty() && !after.empty() &&
            std::ranges::none_of(pauses, [&](auto mark) { return endsWith(mark) || startsWith(mark); }) &&
            std::ranges::none_of(opening, endsWith) && std::ranges::none_of(closing, startsWith)) {
            result.append("——");
        }
    }
    if (result.empty()) return std::string(text);
    return result;
}

inline constexpr size_t speech_segment_bytes = 768;

// Leave room for audio positions as well as text rows. A very long request can
// need several sentence-sized inputs even when it fits the transport byte limit.
inline size_t speechContextReserve(size_t bytes, size_t capacity) {
    return std::min(capacity, std::max<size_t>(512, bytes * 4));
}

inline std::vector<std::string_view> speechSegments(std::string_view text) {
    constexpr auto whitespace = " \t\r\n";
    constexpr std::string_view endings[] = {"。", "！", "？", ".", "!", "?"};
    constexpr std::string_view closings[] = {"”", "’", "」", "』", "》", "〉", "）", "\"", "'", ")", "]"};
    constexpr std::string_view pauses[] = {"，", "、", "；", "：", ",", ";", ":"};
    constexpr std::string_view titles[] = {"Mr", "Mrs", "Ms", "Dr", "Prof", "Sr", "Jr"};
    const auto continuation = [](char c) { return (static_cast<unsigned char>(c) & 0xc0) == 0x80; };
    const auto lengthOf = [](std::string_view rest, auto& marks) -> size_t {
        for (auto mark : marks) {
            if (rest.starts_with(mark)) return mark.size();
        }
        return 0;
    };
    const auto dialogueEnd = [](std::string_view rest) {
        constexpr std::string_view open = "“", close = "”";
        size_t pos = open.size(), depth = 1;
        while (depth) {
            const auto nextOpen = rest.find(open, pos), nextClose = rest.find(close, pos);
            if (nextClose == rest.npos) return rest.npos;
            if (nextOpen < nextClose) {
                ++depth;
                pos = nextOpen + open.size();
            } else {
                --depth;
                pos = nextClose + close.size();
            }
        }
        return pos;
    };
    std::vector<std::string_view> segments;
    while (!(text = trimSpeechSpace(text)).empty()) {
        size_t limit = std::min(text.size(), speech_segment_bytes);
        while (limit < text.size() && continuation(text[limit])) --limit;
        size_t split = 0, fallback = 0;
        for (size_t i = 0; i < limit;) {
            const auto rest = text.substr(i);
            if (rest.starts_with('\r') || rest.starts_with('\n')) {
                split = i;
                break;
            }
            if (rest.starts_with("“")) {
                const auto dialogue = dialogueEnd(rest);
                if (dialogue != rest.npos) {
                    size_t end = i + dialogue;
                    if (end <= limit) {
                        while (const auto mark = lengthOf(text.substr(end), endings)) {
                            if (end + mark > limit) break;
                            end += mark;
                        }
                        split = end;
                        break;
                    }
                    if (i) {
                        split = i;
                        break;
                    }
                }
            }
            if (const auto mark = lengthOf(rest, endings)) {
                size_t end = i + mark;
                while (const auto next = lengthOf(text.substr(end), endings)) end += next;
                const auto punctuationEnd = end;
                while (const auto close = lengthOf(text.substr(end), closings)) end += close;
                const bool separated = end == text.size() || std::string_view(whitespace).find(text[end]) != text.npos;
                bool abbreviation = false;
                if (rest.starts_with('.') && punctuationEnd == i + 1) {
                    const auto before = text.substr(0, i);
                    const auto space = before.find_last_of(whitespace);
                    const auto word = before.substr(space == text.npos ? 0 : space + 1);
                    abbreviation = std::ranges::find(titles, word) != std::end(titles) ||
                        (word.size() == 1 && word.front() >= 'A' && word.front() <= 'Z') ||
                        (i > 1 && text[i - 2] == '.');
                }
                // A period inside a decimal or initials is not a sentence boundary.
                // Keep an adjacent attribution with other types of closing quote.
                if (end <= limit && !abbreviation && (separated || (mark > 1 && end == punctuationEnd))) {
                    split = end;
                    break;
                }
                i = end;
                continue;
            }
            if (const auto pause = lengthOf(rest, pauses)) fallback = i + pause;
            if (rest.starts_with(' ') || rest.starts_with('\t')) fallback = i + 1;
            ++i;
            while (i < limit && continuation(text[i])) ++i;
        }
        if (!split) split = limit < text.size() && fallback > limit / 2 ? fallback : limit;
        segments.push_back(trimSpeechSpace(text.substr(0, split)));
        text.remove_prefix(split);
    }
    return segments;
}

} // namespace engine::gpu
