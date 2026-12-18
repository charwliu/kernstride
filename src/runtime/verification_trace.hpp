#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>
namespace engine::runtime {
// Scope is a synchronous verify call on the worker thread. No device resource
// escapes that call. Rows are copied only for the explicitly requested round.
struct VerificationTrace {
    std::vector<uint32_t> tokens, parents, accepted;
    std::vector<float> logits;
    std::map<std::string, std::vector<std::byte>> shadow;
    static inline thread_local VerificationTrace* active = nullptr;
    struct Scope {
        explicit Scope(VerificationTrace* capture) {
            active = capture;
        }
        ~Scope() {
            active = nullptr;
        }
        Scope(const Scope&) = delete;
    };
    uint64_t gpu_ns = 0;
    bool unavailable = false;

    // Only a live verification call knows the remaining budget and stop set.
    void validate(uint32_t anchor, size_t budget, std::span<const uint32_t> eog) const {
        constexpr size_t vocab = 248320;
        if (tokens.empty() || tokens.size() > 16 || tokens.front() != anchor || parents.size() != tokens.size() ||
            parents.front() || accepted.empty() || accepted.front() || accepted.size() > budget ||
            logits.size() != tokens.size() * vocab ||
            !std::ranges::all_of(logits, [](float x) { return std::isfinite(x); })) {
            throw std::runtime_error("Invalid verification trace");
        }
        for (size_t i = 0; i < tokens.size(); ++i) {
            if (tokens[i] >= vocab || (i && parents[i] >= i)) {
                throw std::runtime_error("Invalid verification node");
            }
            for (size_t j = 1; j < i; ++j) {
                if (parents[i] == parents[j] && tokens[i] == tokens[j]) {
                    throw std::runtime_error("Duplicate verification sibling");
                }
            }
        }
        for (size_t i = 0; i < accepted.size(); ++i) {
            if (i + 1 == budget && i + 1 == accepted.size()) {
                break;
            }
            auto row = accepted[i];
            auto first = logits.begin() + row * vocab;
            auto token = uint32_t(std::max_element(first, first + vocab) - first);
            size_t child = row + 1;
            if (std::ranges::find(eog, token) == eog.end()) {
                while (child < tokens.size() && (parents[child] != row || tokens[child] != token)) {
                    ++child;
                }
            } else {
                child = tokens.size();
            }
            if (i + 1 < accepted.size() ? child == tokens.size() || accepted[i + 1] != child : child != tokens.size()) {
                throw std::runtime_error("Invalid greedy verification path");
            }
        }
    }
    void chain(std::span<const uint32_t> proposals, uint32_t committed) {
        tokens.insert(tokens.end(), proposals.begin(), proposals.end());
        for (uint32_t i = 0; i < tokens.size(); ++i) {
            parents.push_back(i ? i - 1 : 0);
        }
        for (uint32_t i = 0; i < committed; ++i) {
            accepted.push_back(i);
        }
    }
    void append(std::span<const std::byte> bytes) {
        if (bytes.size() % sizeof(float)) {
            throw std::runtime_error("Invalid verification logits length");
        }
        auto n = logits.size();
        logits.resize(n + bytes.size() / 4);
        std::memcpy(logits.data() + n, bytes.data(), bytes.size());
    }
};
} // namespace engine::runtime
