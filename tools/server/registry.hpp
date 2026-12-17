#pragma once
#include <boost/locale/utf.hpp>
#include <fcntl.h>
#include <sys/file.h>
#include "kernstride/json.hpp"
#include "native.hpp"

namespace ks {
inline S snapshot_url(const S& repo, const S& revision, const S& file) {
    return "https://huggingface.co/" + repo + "/resolve/" + revision + "/" + file;
}

// Media servers and profile publishers share a lock. Registration changes
// require exclusive ownership through the atomic rename or unlink.
// Keep the inode stable across restarts. The kernel releases locks on exit.
class RegistrationLock {
    int fd;

public:
    enum class Mode { shared, exclusive };
    RegistrationLock(const S& id, Mode mode) {
        fs::create_directories(opt.home);
        const auto file = opt.home / (".registration-" + sha(id));
        const bool shared = mode == Mode::shared;
        fd = open(file.c_str(), O_CREAT | (shared ? O_RDONLY : O_RDWR) | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK, 0600);
        check(fd >= 0, "model registration lock", 503);
        struct stat info{};
        if (fstat(fd, &info) || !S_ISREG(info.st_mode)) {
            close(fd);
            throw Error("model registration lock", 503);
        }
        if (flock(fd, (shared ? LOCK_SH : LOCK_EX) | LOCK_NB)) {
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
        id += c;
    }
    for (auto it = id.begin(); it != id.end();) {
        const auto point = boost::locale::utf::utf_traits<char>::decode(it, id.end());
        // Reject malformed UTF-8 and the Unicode Cc ranges (C0, DEL and C1).
        check(point <= 0x10ffff && point >= 0x20 && (point < 0x7f || point > 0x9f), "model id encoding");
    }
    return id;
}
} // namespace ks
