#pragma once
#include <cerrno>
#include <optional>
#include "native.hpp"

namespace ks {
// Pin the control socket identity across related HTTP and management requests.
// A new service on the same port must not inherit an existing conversation.
struct ControlSocket {
    dev_t device;
    ino_t inode;

    static std::optional<ControlSocket> current() {
        struct stat info{};
        if (lstat(opt.admin.c_str(), &info)) {
            check(errno == ENOENT, "Cannot inspect KernStride control socket");
            return std::nullopt;
        }
        if (!S_ISSOCK(info.st_mode) || info.st_uid != geteuid()) {
            return std::nullopt;
        }
        return ControlSocket{info.st_dev, info.st_ino};
    }
    static ControlSocket required() {
        const auto socket = current();
        check(socket.has_value(), "No matching KernStride control socket");
        return *socket;
    }
    bool matches() const {
        const auto socket = current();
        return socket && device == socket->device && inode == socket->inode;
    }
    void verify() const {
        check(matches(), "KernStride control socket changed");
    }
};
inline bool same_control_user(int fd) {
    uid_t uid;
    gid_t gid;
    return getpeereid(fd, &uid, &gid) == 0 && uid == geteuid();
}
} // namespace ks
