#pragma once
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
