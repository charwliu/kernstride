#pragma once
#include <CommonCrypto/CommonDigest.h>
#include <array>
#include <bitset>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <span>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include "kernstride/error.hpp"

namespace engine::gpu::detail {
// One sparse file per checkpoint, layer and projection. An incomplete record
// never passes its digest. The authoritative safetensors are always read-only.
class ExpertPackCache {
    int fd = -1;
    std::string key;
    using Hash = std::array<uint8_t, CC_SHA256_DIGEST_LENGTH>;
    static constexpr size_t header = 256 * sizeof(Hash);
    // One worker retains at most one checkpoint's validation stamps. No weights
    // are retained. A new inode, timestamp, extent or identity invalidates them.
    struct Verified {
        std::string key;
        struct stat stamp;
        std::bitset<256> ids;
    };
    static inline std::mutex mutex;
    static inline std::array<Verified, 120> verified{};
    unsigned index;
    struct stat initial{};
    std::bitset<256> trusted, checked;
    bool direct = false;
    static bool same(const struct stat& a, const struct stat& b) {
        return a.st_dev == b.st_dev && a.st_ino == b.st_ino && a.st_size == b.st_size &&
               a.st_mtimespec.tv_sec == b.st_mtimespec.tv_sec && a.st_mtimespec.tv_nsec == b.st_mtimespec.tv_nsec &&
               a.st_ctimespec.tv_sec == b.st_ctimespec.tv_sec && a.st_ctimespec.tv_nsec == b.st_ctimespec.tv_nsec;
    }

    Hash digest(std::span<const uint8_t> bytes, unsigned id) const {
        Hash hash{};
        CC_SHA256(bytes.data(), static_cast<CC_LONG>(bytes.size()), hash.data());
        auto identity = key + "-" + std::to_string(id);
        identity.append(reinterpret_cast<const char*>(hash.data()), hash.size());
        CC_SHA256(identity.data(), static_cast<CC_LONG>(identity.size()), hash.data());
        return hash;
    }
    bool transfer(uint8_t* data, size_t size, off_t offset, bool write) const {
        while (size) {
            auto n = write ? pwrite(fd, data, size, offset) : pread(fd, data, size, offset);
            if (n < 0 && errno == EINTR) {
                continue;
            }
            if (n <= 0) {
                return false;
            }
            size -= n;
            data += n;
            offset += n;
        }
        return true;
    }

public:
    ExpertPackCache(unsigned layer, unsigned projection, unsigned bits, size_t stride) : index(layer * 3 + projection) {
        auto dir = std::getenv("KS_WORKER_PACK_DIR");
        if (!dir) {
            return;
        }
        require(layer < 40 && projection < 3, ErrorCode::bounds, "Expert pack projection");
        const char* identity = std::getenv("KS_WORKER_PACK_ID");
        require(identity && std::strlen(identity) == 64 && std::strspn(identity, "0123456789abcdef") == 64,
                ErrorCode::invalid_argument,
                "Expert pack identity");
        key = std::string("ks-expert-v1-") + identity + "-" + std::to_string(layer) + "-" + std::to_string(projection) +
              "-" + std::to_string(bits) + "-" + std::to_string(stride);
        fd = open((std::string(dir) + "/" + key).c_str(), O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK, 0600);
        struct stat st{};
        if (fd < 0 || fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_uid != getuid() || st.st_nlink != 1 ||
            (st.st_mode & 077)) {
            if (fd >= 0) {
                close(fd);
            }
            fail(ErrorCode::io, "Unsafe or inaccessible expert pack file");
        }
        initial = st;
        std::lock_guard lock(mutex);
        const auto& prior = verified[index];
        if (prior.key == key && same(initial, prior.stamp)) {
            trusted = prior.ids;
        }
    }
    ExpertPackCache(const ExpertPackCache&) = delete;
    ~ExpertPackCache() {
        if (fd >= 0) {
            close(fd);
        }
    }
    bool enabled() const {
        return fd >= 0;
    }
    bool read(unsigned id, std::span<uint8_t> out) {
        Hash saved{};
        const bool ok = enabled() && transfer(saved.data(), saved.size(), id * sizeof(Hash), false) &&
                        saved != Hash{} && transfer(out.data(), out.size(), header + id * out.size(), false) &&
                        digest(out, id) == saved;
        if (ok) {
            checked.set(id);
        }
        return ok;
    }
    template <class Miss>
    bool read_direct(std::span<const Miss> misses, std::span<std::byte> dest, size_t count, size_t stride) {
        if (!enabled()) {
            return false;
        }
        for (auto [id, slot] : misses) {
            if (id >= 256 || slot >= dest.size() / stride || !trusted.test(id)) {
                return false;
            }
        }
        auto* base = reinterpret_cast<uint8_t*>(dest.data());
        auto* metadata = base + (dest.size() / stride) * count;
        for (auto [id, slot] : misses) {
            const auto offset = header + stride * id;
            require(transfer(base + slot * count, count, offset, false) &&
                        transfer(metadata + slot * (stride - count), stride - count, offset + count, false),
                    ErrorCode::io,
                    "Short prepacked expert read");
        }
        direct = true;
        return true;
    }
    void finish() {
        if (!enabled()) {
            return;
        }
        struct stat after{};
        if (fstat(fd, &after) || !same(initial, after)) {
            require(!direct, ErrorCode::io, "Changed prepacked expert data");
            return;
        }
        if (checked.any()) {
            std::lock_guard lock(mutex);
            verified[index] = {key, after, trusted | checked};
        }
    }
    void store(unsigned id, std::span<uint8_t> data) const {
        auto hash = digest(data, id);
        require(transfer(data.data(), data.size(), header + id * data.size(), true) &&
                    transfer(hash.data(), hash.size(), id * sizeof(Hash), true),
                ErrorCode::io,
                "Write expert pack cache");
    }
};
} // namespace engine::gpu::detail
