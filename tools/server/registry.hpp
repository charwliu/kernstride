#pragma once
#include <fcntl.h>
#include <sys/file.h>
#include "kernstride/json.hpp"
#include "native.hpp"

namespace ks {
inline S snapshot_url(const S& repo, const S& revision, const S& file) {
    return "https://huggingface.co/" + repo + "/resolve/" + revision + "/" + file;
}

// Multiple servers may serve the same media ID. A language registration must
// have exclusive ownership through the atomic rename, even across ports.
// Keep the inode stable across restarts. The kernel releases locks on exit.
class RegistrationLock {
    int fd;

public:
    RegistrationLock(const S& id, bool media) {
        fs::create_directories(opt.home);
        const auto file = opt.home / (".registration-" + sha(id));
        fd = open(file.c_str(), O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW, 0600);
        check(fd >= 0, "model registration lock", 503);
        if (flock(fd, (media ? LOCK_SH : LOCK_EX) | LOCK_NB)) {
            close(fd);
            throw Error("model id in use", 409);
        }
    }
    RegistrationLock(const RegistrationLock&) = delete;
    ~RegistrationLock() {
        close(fd);
    }
};

inline S decode_model_id(std::string_view encoded) {
    auto digit = [](char c) -> int {
        if (c >= '0' && c <= '9') {
            return c - '0';
        }
        if (c >= 'a' && c <= 'f') {
            return c - 'a' + 10;
        }
        if (c >= 'A' && c <= 'F') {
            return c - 'A' + 10;
        }
        throw Error("model id encoding");
    };
    S id;
    for (size_t i = 0; i < encoded.size(); ++i) {
        char c = encoded[i];
        if (c == '%') {
            check(encoded.size() - i >= 3, "model id encoding");
            c = static_cast<char>(16 * digit(encoded[i + 1]) + digit(encoded[i + 2]));
            i += 2;
        }
        check(static_cast<unsigned char>(c) >= 32 && c != 127, "model id encoding");
        id += c;
    }
    check(engine::json::valid_utf8(id), "model id encoding");
    return id;
}
} // namespace ks
