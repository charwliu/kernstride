#pragma once
#include <algorithm>
#include <array>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <vector>
#include "response_audit.hpp"

namespace audit {
inline std::string visual_rounds(const std::string& log, const std::string& mode, int width, size_t tokens,
                                 bool stopped, const j::value* details = nullptr) {
    auto check = [](bool ok) {
        if (!ok) {
            throw std::runtime_error("Inconsistent visual verification trace");
        }
    };
    auto one = [&](const std::string& pattern) {
        const std::regex re(pattern);
        std::sregex_iterator it(log.begin(), log.end(), re), end;
        check(it != end);
        auto match = *it;
        check(++it == end);
        return match;
    };
    auto indices = [](const std::string& list) {
        std::vector<int> result;
        std::istringstream input(list);
        std::string part;
        while (std::getline(input, part, ',')) {
            result.push_back(std::stoi(part));
        }
        return result;
    };
    int physical = 0, valid = 0, depth = 0, hits = 0, proposed = 0, accepted = 0, verified = 0, rounds = 0,
        previous = 0, last_path = 0;
    const std::regex round(
        "audit round=([0-9]+) valid=([0-9]+) parents=([0-9,]+) accepted=([0-9,]+) physical=([0-9]+) depth=([0-9]+)");
    std::istringstream lines(log);
    int decoders = 0;
    std::vector<std::array<int, 3>> trees;
    const std::regex tree("audit tree physical=([0-9]+) valid=([0-9]+) committed=([0-9]+)");
    for (std::string line; std::getline(lines, line);) {
        if (line.starts_with("decode=")) {
            ++decoders;
        }
        if (line.starts_with("audit tree ")) {
            std::smatch t;
            check(mode == "dflash2" && std::regex_match(line, t, tree));
            trees.push_back({std::stoi(t[1]), std::stoi(t[2]), std::stoi(t[3])});
        }
        if (!line.contains("audit round=")) {
            continue;
        }
        std::smatch m;
        check(std::regex_match(line, m, round));
        auto parents = indices(m[3]), path = indices(m[4]);
        int n = std::stoi(m[2]), rows = std::stoi(m[5]);
        check(std::stoi(m[1]) > previous && n >= 1 && n <= rows && rows <= width && parents.size() == size_t(n) &&
              !parents.front() && !path.empty() && !path.front() && path.size() <= parents.size());
        previous = std::stoi(m[1]);
        std::vector<int> levels(n);
        for (int i = 1; i < n; ++i) {
            check(parents[i] < i);
            levels[i] = levels[parents[i]] + 1;
        }
        int d = *std::max_element(levels.begin(), levels.end());
        check(d == std::stoi(m[6]));
        for (size_t i = 1; i < path.size(); ++i) {
            check(path[i] > path[i - 1] && path[i] < n && parents[path[i]] == path[i - 1]);
        }
        physical = std::max(physical, rows);
        valid = std::max(valid, n);
        depth = std::max(depth, d);
        proposed += n - 1;
        last_path = int(path.size());
        if (mode == "dflash2") {
            check(trees.size() == size_t(rounds + 1) && trees.back() == std::array{rows, n, last_path});
        }
        verified += last_path;
        accepted += last_path - 1;
        hits += last_path > 1;
        ++rounds;
    }
    check(decoders == 1 && (mode != "dflash2" || trees.size() == size_t(rounds)) && previous <= int(tokens - 1) &&
          accepted <= proposed);
    auto gpu = one("audit verification_gpu_ns=([0-9]+) unavailable=([01]) peak_bytes=([0-9]+) matched_pair_end=([01])");
    if (gpu[4] == "1") {
        check(stopped && mode == "mtp" && last_path == 1 && accepted < proposed);
        ++hits;
        ++accepted;
    }
    auto shape = one("verification max_physical_rows=([0-9]+) max_valid_rows=([0-9]+) max_depth=([0-9]+)");
    auto stats = one("proposed=([0-9]+) accepted=([0-9]+) tree_rows=([0-9]+)");
    auto decode = one("decode=" + mode + " verified=([0-9]+) rounds=([0-9]+)");
    check(physical == std::stoi(shape[1]) && valid == std::stoi(shape[2]) && depth == std::stoi(shape[3]) &&
          proposed == std::stoi(stats[1]) && accepted == std::stoi(stats[2]) && physical == std::stoi(stats[3]) &&
          verified == std::stoi(decode[1]) && rounds == std::stoi(decode[2]) && size_t(verified) < tokens &&
          (!width || tokens < 3 || (physical == width && proposed > 0)));
    if (details) {
        auto matches = [&](const char* name, int value) { check(count(details->at(name)) == uint64_t(value)); };
        matches("draft_tokens", proposed);
        matches("accepted_draft_tokens", accepted);
        matches("rejected_draft_tokens", proposed - accepted);
        matches("verification_batches", rounds);
        matches("max_physical_rows", physical);
        matches("max_valid_rows", valid);
        matches("max_draft_depth", depth);
    }
    auto first = one("worker_first_token_ms ([0-9]+[.][0-9]+)");
    auto timing = one("worker_decode_ms ([0-9]+[.][0-9]+) tokens=([0-9]+)");
    check(std::stoull(timing[2]) == tokens - 1);
    auto ratio = [](double a, double b) { return b ? std::to_string(a / b) : "N/A"; };
    std::ostringstream out;
    out << stats[0] << " rounds=" << rounds << " verified=" << verified << " acceptance=" << ratio(accepted, proposed)
        << " max_valid_rows=" << valid << " max_depth=" << depth << " hit_rate=" << ratio(hits, rounds)
        << " first_ms=" << first[1] << " verification_gpu_ns=" << (rounds && gpu[2] == "0" ? gpu[1].str() : "N/A")
        << " decode_tok_s=" << ratio(1000.0 * (tokens - 1), std::stod(timing[1])) << " worker_peak_bytes=" << gpu[3];
    return out.str();
}
} // namespace audit
