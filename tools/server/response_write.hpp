#pragma once
#include <cerrno>
#include <chrono>
#include <poll.h>
#include <string_view>
#include <sys/ioctl.h>
#include <sys/socket.h>

namespace ks {
struct ResponseClosed {};

// Allow one nonblocking attempt even at expiry so a pending upload can receive
// its shutdown error. Never start another wait or restart a partial response.
template <class CheckDrain>
void write_response(int fd, std::string_view data, CheckDrain check_drain) {
    using Clock = std::chrono::steady_clock;
    // Darwin can block a large AF_UNIX send despite MSG_DONTWAIT.
    int nonblocking = 1;
    if (ioctl(fd, FIONBIO, &nonblocking) < 0) {
        throw ResponseClosed{};
    }
    auto idle = Clock::now() + std::chrono::seconds(30);
    while (!data.empty()) {
        auto n = send(fd, data.data(), data.size(), MSG_DONTWAIT);
        if (n > 0) {
            data.remove_prefix(size_t(n));
            if (data.empty()) {
                return;
            }
            idle = Clock::now() + std::chrono::seconds(30);
        } else if (n == 0 || (errno != EINTR && errno != EAGAIN && errno != EWOULDBLOCK)) {
            throw ResponseClosed{};
        }
        check_drain();
        if (Clock::now() >= idle) {
            throw ResponseClosed{};
        }
        if (n < 0) {
            pollfd p{fd, POLLOUT, 0};
            if (poll(&p, 1, 100) < 0 && errno != EINTR) {
                throw ResponseClosed{};
            }
            check_drain();
        }
    }
}
} // namespace ks
