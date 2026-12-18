#pragma once

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

namespace ks_test {
// One inode across checkouts, build trees, TMPDIRs and Codex sessions. Never
// unlink it: queued processes must continue to contend on the same inode.
class ModelLock {
    int fd_;

    [[noreturn]] static void failed() {
        std::perror("Kernstride real-model test lock");
        std::exit(EXIT_FAILURE);
    }

public:
    enum class Lifetime { process, server_tree };

    explicit ModelLock(Lifetime lifetime = Lifetime::process) {
        char path[128];
        std::snprintf(path, sizeof(path), "/private/tmp/kernstride-real-model-%u.lock", geteuid());
        // A server can outlive a killed audit driver. Keep its copy locked
        // through exec until the last process serving this test exits.
        int flags = O_CREAT | O_RDWR | O_NOFOLLOW | O_NONBLOCK;
        if (lifetime == Lifetime::process) {
            flags |= O_CLOEXEC;
        }
        fd_ = ::open(path, flags, 0600);
        struct stat info{};
        if (fd_ < 0 || ::fstat(fd_, &info) < 0) {
            failed();
        }
        if (!S_ISREG(info.st_mode) || info.st_uid != geteuid() || info.st_nlink != 1) {
            errno = EACCES;
            failed();
        }
        if (::flock(fd_, LOCK_EX | LOCK_NB) == 0) {
            return;
        }
        if (errno != EWOULDBLOCK && errno != EINTR) {
            failed();
        }
        std::fprintf(stderr, "Waiting for Kernstride real-model test lock: %s\n", path);
        while (::flock(fd_, LOCK_EX) < 0) {
            if (errno != EINTR) {
                failed();
            }
        }
    }
    ModelLock(const ModelLock&) = delete;
    ModelLock& operator=(const ModelLock&) = delete;
    ~ModelLock() { ::close(fd_); }
};
} // namespace ks_test
