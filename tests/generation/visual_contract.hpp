#pragma once
#include <algorithm>
#include <cmath>
#include <regex>
#include <sstream>
#include <vector>
#include "visual_stream.hpp"

namespace audit {
struct VisualPlan {
    struct Span {
        int start, end, shift, height, width;
        bool operator==(const Span&) const = default;
    };
    std::vector<Span> spans;
    int input = 0, delta = 0;

    explicit VisualPlan(const std::string& log) {
        const std::regex plan("audit input=([0-9]+) delta=(-?[0-9]+)");
        const std::regex segment("audit visual start=([0-9]+) height=([0-9]+) width=([0-9]+) base=([0-9]+)");
        std::istringstream lines(log);
        int last = 0;
        for (std::string line; std::getline(lines, line);) {
            std::smatch m;
            if (line.starts_with("audit visual ")) {
                require(!input && std::regex_match(line, m, segment));
                int start = std::stoi(m[1]), h = std::stoi(m[2]), w = std::stoi(m[3]);
                require(start >= last && start <= 131072 && h && w && h <= (131072 - start) / w &&
                        std::stoi(m[4]) == start + delta);
                last = start + h * w;
                delta += std::max(h, w) - h * w;
                spans.push_back({start, last, delta, h, w});
            } else if (line.starts_with("audit input=")) {
                require(!input && std::regex_match(line, m, plan) && !spans.empty() && std::stoi(m[2]) == delta);
                input = std::stoi(m[1]);
                require(last < input && input <= 131072);
            }
        }
        require(input > 0);
    }
    int safe(int cursor) const {
        for (const auto& span : spans) {
            if (span.start < cursor && cursor < span.end) {
                return span.start;
            }
        }
        return cursor;
    }
    int offset(int cursor) const {
        int result = 0;
        for (auto s : spans) {
            if (cursor <= s.start) {
                break;
            }
            require(cursor >= s.end);
            result = s.shift;
        }
        return result;
    }
};

inline std::string visual_source(std::string prefix, const std::string& log, bool isolated) {
    const bool encoded = log.contains("vision encoded rows=");
    const bool hit = log.contains("vision hit rows=") || log.contains("vision ssd rows=");
    require(!isolated || (prefix == "cold" && encoded && !hit));
    if (prefix != "cold") {
        return prefix;
    }
    require(encoded || hit);
    return hit ? (encoded ? "mixed-features" : "feature-hit") : "cold";
}

inline std::string stage_timings(const std::string& log) {
    const bool encoded = log.contains("vision encoded rows=");
    std::string report;
    for (const auto* key : {"media_ms", "vit_ms", "suffix_prefill_ms"}) {
        const std::regex timing(std::string("(?:^|[ \n])") + key + "=([0-9]+[.][0-9]+)(?=[ \n]|$)");
        int count = 0;
        double total = 0;
        for (std::sregex_iterator it(log.begin(), log.end(), timing), end; it != end; ++it) {
            total += std::stod((*it)[1]);
            ++count;
        }
        const std::string name(key);
        const int expected = name == "media_ms" ? 1 + encoded : name == "vit_ms" ? int(encoded) : 1;
        require(count == expected && std::isfinite(total));
        report += " " + name + "=" + (count ? std::to_string(total) : "N/A");
    }
    return report;
}

inline bool visual_equivalent(bool tokens, bool bits, bool exact) {
    require(!exact || (tokens && bits));
    return tokens;
}

inline void visual_accounting(const Responses& response, bool chat, const std::string& log, int input, int cached,
                              int tokens, int budget, bool stopped, const std::string& request) {
    require(tokens > 0 && tokens <= budget && (stopped || tokens == budget));
    const std::regex summary(
        "audit input ([0-9]+) cached ([0-9]+) output ([0-9]+) response_id=([^ ]+) request_id=([^ ]+)");
    std::istringstream lines(log);
    bool found = false;
    constexpr std::string_view marker = " request_id=";
    for (std::string line; std::getline(lines, line);) {
        if (line.starts_with("audit input ")) {
            std::smatch m;
            require(!found && std::regex_match(line, m, summary) && std::stoi(m[1]) == input &&
                    std::stoi(m[2]) == cached && std::stoi(m[3]) == tokens && response.id.as_string() == m[4].str());
            found = true;
        }
        if (line.starts_with("audit input ") || line.starts_with("prefix cold ") || line.starts_with("prefix ram ") ||
            line.starts_with("prefix ssd ") || line.starts_with("prefix live ") ||
            line.starts_with("worker_first_token_ms ") || line.starts_with("worker_decode_ms ") ||
            line.starts_with("verification max_") || line.starts_with("decode=") || line.starts_with("proposed=")) {
            const auto pos = line.rfind(marker);
            require(pos != std::string::npos);
            const auto id = line.substr(pos + marker.size());
            require(!id.empty() && request == id);
        }
    }
    require(found);
    if (response.accounting.is_null()) {
        require(chat && response.sequence == 0);
        return;
    }
    auto& u = response.accounting;
    require(count(u.at(chat ? "prompt_tokens" : "input_tokens")) == uint64_t(input) &&
            count(u.at(chat ? "completion_tokens" : "output_tokens")) == uint64_t(tokens) &&
            count(u.at(chat ? "prompt_tokens_details" : "input_tokens_details").at("cached_tokens")) ==
                uint64_t(cached));
}
} // namespace audit
