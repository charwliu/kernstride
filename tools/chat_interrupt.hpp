#pragma once
#include <csignal>
#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <string>
#include "generation_request.hpp"

namespace engine::cli {
// Only interactive run owns SIGINT. Check the flag at transport or backend
// boundaries, never call into the runtime or terminal from the handler.
class ChatInterrupt {
    inline static volatile std::sig_atomic_t pending = 0;
    struct sigaction previous{};
    bool enabled;

public:
    explicit ChatInterrupt(bool interactive) : enabled(interactive) {
        if (!enabled) {
            return;
        }
        struct sigaction action{};
        sigemptyset(&action.sa_mask);
        action.sa_handler = [](int) { pending = 1; };
        pending = 0;
        if (sigaction(SIGINT, &action, &previous)) {
            throw std::runtime_error("Cannot install chat interrupt handler");
        }
    }
    ChatInterrupt(const ChatInterrupt&) = delete;
    ~ChatInterrupt() {
        if (enabled) {
            sigaction(SIGINT, &previous, nullptr);
        }
    }
    static bool requested() {
        return pending != 0;
    }
    static void clear() {
        pending = 0;
    }
    static bool read(std::string& line) {
        for (;;) {
            clear();
            std::cerr << "you> " << std::flush;
            if (!std::cerr) {
                throw std::runtime_error("Chat prompt output failed");
            }
            bool ok = bool(std::getline(std::cin, line));
            if (!requested()) {
                if (ok && line.ends_with('\r')) {
                    line.pop_back();
                }
                if (ok && !valid_prompt(line)) {
                    std::cerr << prompt_error << '\n';
                    continue;
                }
                return ok;
            }
            std::clearerr(stdin);
            std::cin.clear();
            std::cerr << '\n';
        }
    }
};
} // namespace engine::cli
