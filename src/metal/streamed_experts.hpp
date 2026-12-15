#pragma once
#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <future>
#include <chrono>
#include "../runtime/worker_memory.hpp"
#include <span>
#include <vector>
#include <fcntl.h>
#include <sys/stat.h>
#include <libproc.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>
#include "kernstride/container.hpp"
#include "kernels/QuantFormat.h"
#include "expert_pack_cache.hpp"

namespace engine::gpu::detail {
// The device turn extends from routing through the last GPU consumer. Touch
// every hit before selecting victims so the entire working set stays pinned.
struct ExpertBank {
    static constexpr unsigned keys = 40 * 256;
    unsigned slots = 0;
    struct Entry {
        uint32_t key, owner, prev, next;
    };
    struct Directory {
        uint64_t valid;
        char identity[64];
        uint32_t capacity, oldest;
        Entry entries[keys];
        uint32_t lookup[keys];
        void reset(unsigned n) {
            capacity = n;
            oldest = 0;
            std::fill_n(lookup, keys, UINT32_MAX);
            for (unsigned i = 0; i < n; ++i) {
                entries[i] = {UINT32_MAX, 0, (i + n - 1) % n, (i + 1) % n};
            }
        }
        void touch(unsigned i) {
            auto& s = entries[i];
            if (i == oldest) {
                oldest = s.next;
                return;
            }
            entries[s.prev].next = s.next;
            entries[s.next].prev = s.prev;
            s.next = oldest;
            s.prev = entries[oldest].prev;
            entries[s.prev].next = i;
            entries[oldest].prev = i;
        }
        unsigned replace(unsigned key) {
            const auto i = oldest;
            auto& victim = entries[i];
            if (victim.key != UINT32_MAX) {
                lookup[victim.key] = UINT32_MAX;
            }
            victim.key = key;
            victim.owner = getpid();
            lookup[key] = i;
            touch(i);
            return i;
        }
    };
    Directory& directory() const {
        auto& m = runtime::memory;
        auto* p = m.expert_base() + m.data->expert_size;
        require(slots && slots <= keys && sizeof(Directory) <= 40 * size_t(getpagesize()),
                ErrorCode::bounds,
                "Expert directory");
        auto& d = *reinterpret_cast<Directory*>(p);
        const auto* id = std::getenv("KS_WORKER_ID");
        require(id && std::strlen(id) == 64, ErrorCode::invalid_argument, "Expert identity");
        // A crash, short read or failed pack leaves the entire directory invalid.
        if (!std::atomic_ref(d.valid).exchange(0) || d.capacity != slots || std::memcmp(d.identity, id, 64)) {
            d.reset(slots);
            std::memcpy(d.identity, id, 64);
        }
        return d;
    }
    struct Source {
        const Tensor* tensor{};
        struct stat identity{};
        void bind(const Tensor* t) {
            tensor = t;
            require(!stat(t->owner->path().c_str(), &identity) && S_ISREG(identity.st_mode) &&
                        uint64_t(identity.st_size) == t->owner->size(),
                    ErrorCode::io,
                    "Expert shard identity");
        }
        void verify(int fd) const {
            struct stat s{};
            require(!fstat(fd, &s) && s.st_dev == identity.st_dev && s.st_ino == identity.st_ino &&
                        s.st_size == identity.st_size && s.st_mtimespec.tv_sec == identity.st_mtimespec.tv_sec &&
                        s.st_mtimespec.tv_nsec == identity.st_mtimespec.tv_nsec &&
                        s.st_ctimespec.tv_sec == identity.st_ctimespec.tv_sec &&
                        s.st_ctimespec.tv_nsec == identity.st_ctimespec.tv_nsec,
                    ErrorCode::io,
                    "Expert shard changed");
        }
    };
    using Matrices = std::array<Source, 3>;
    using Planes = std::array<std::span<std::byte>, 3>;
    struct Miss {
        unsigned expert, slot;
    };
    static void read_exact(int fd, uint8_t* out, uint64_t n, uint64_t off) {
        while (n) {
            auto got = pread(fd, out, n, off);
            if (got < 0 && errno == EINTR) {
                continue;
            }
            require(got > 0, ErrorCode::io, "Short expert read");
            n -= got;
            out += got;
            off += got;
        }
    }
    static size_t pack(const Source& source, std::span<std::byte> dest, std::span<const Miss> misses, unsigned layer,
                       unsigned projection) {
        const auto& t = *source.tensor;
        const auto& q = *t.affine;
        const auto rows = uint32_t(t.shape[1]), cols = uint32_t(t.shape[0]);
        const auto count = t.bytes / 256, coeff = q.scales.bytes / 256;
        const auto stride = count + 2 * coeff;
        require(stride && dest.size() % stride == 0 && (q.bits == 4 || q.bits == 8) && q.group_size == 64 &&
                    t.owner == q.scales.owner && t.owner == q.biases.owner,
                ErrorCode::unsupported,
                "Affine expert shard");
        int fd = open(t.owner->path().c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
        require(fd >= 0, ErrorCode::io, "Open routed expert");
        struct Close {
            int fd;
            ~Close() {
                close(fd);
            }
        } closeFile{fd};
        source.verify(fd);
        ExpertPackCache cache(layer, projection, q.bits, stride);
        if (cache.read_direct(misses, dest, count, stride)) {
            cache.finish();
            source.verify(fd);
            return misses.size();
        }
        size_t hits = 0;
        auto read = [&](uint8_t* out, uint64_t n, uint64_t off) {
            require(off <= t.owner->size() && n <= t.owner->size() - off, ErrorCode::bounds, "Expert read extent");
            read_exact(fd, out, n, off);
        };
        constexpr size_t batch = 4;
        const bool pipeline = std::getenv("KS_WORKER_EXPERT_PIPELINE") && misses.size() > batch;
        struct Stage {
            std::vector<uint8_t> bytes;
            std::array<bool, batch> packed{};
        };
        Stage stages[2];
        const size_t width = pipeline ? batch : 1;
        for (size_t k = 0; k < (pipeline ? 2u : 1u); ++k) {
            stages[k].bytes.resize(stride * width);
        }
        auto fetch = [&](size_t begin, Stage& stage) {
            for (size_t i = 0; i < width && begin + i < misses.size(); ++i) {
                auto [id, slot] = misses[begin + i];
                require(id < 256 && slot < dest.size() / stride, ErrorCode::bounds, "Expert slot");
                auto data = std::span(stage.bytes).subspan(i * stride, stride);
                stage.packed[i] = cache.read(id, data);
                if (stage.packed[i]) {
                    continue;
                }
                read(data.data(), count, t.offset + id * count);
                read(data.data() + count, coeff, q.scales.offset + id * coeff);
                read(data.data() + count + coeff, coeff, q.biases.offset + id * coeff);
            }
        };
        auto install = [&](Miss miss, std::span<uint8_t> data, bool packed) {
            auto [id, slot] = miss;
            auto* codes = dest.data() + slot * count;
            auto* meta = dest.data() + (dest.size() / stride) * count + slot * 2 * coeff;
            if (packed) {
                std::memcpy(codes, data.data(), count);
                std::memcpy(meta, data.data() + count, 2 * coeff);
                ++hits;
                return;
            }
            for (unsigned r = 0; r < rows; ++r) {
                for (unsigned g = 0; g < cols / 32; ++g) {
                    auto src = data.data() + (r * (cols / 32) + g) * 4 * q.bits;
                    auto dst = codes + quant_tile_index(r, g, cols / 32) * 4 * q.bits;
                    if (q.bits == 8) {
                        for (unsigned c = 0; c < 4; ++c) {
                            std::memcpy(dst + 8 * c, src + 4 * c, 4);
                            std::memcpy(dst + 8 * c + 4, src + 16 + 4 * c, 4);
                        }
                        continue;
                    }
                    for (unsigned c = 0; c < 4; ++c) {
                        uint32_t word = 0;
                        for (unsigned i = 0; i < 4; ++i) {
                            uint32_t v = src[2 * c + (i & 1) + (i / 2) * 8];
                            word |= ((v & 15u) | ((v >> 4) << 16)) << (4 * i);
                        }
                        std::memcpy(dst + c * 4, &word, 4);
                    }
                }
                for (unsigned g = 0; g < cols / 64; ++g) {
                    auto src = data.data() + count + 2 * (r * (cols / 64) + g);
                    auto dst = meta + 4 * quant_tile_index(r, g, cols / 64);
                    std::memcpy(dst, src, 2);
                    std::memcpy(dst + 2, src + coeff, 2);
                }
            }
            if (cache.enabled()) {
                source.verify(fd);
                std::memcpy(data.data(), codes, count);
                std::memcpy(data.data() + count, meta, 2 * coeff);
                cache.store(id, data);
            }
        };
        fetch(0, stages[0]);
        for (size_t start = 0, k = 0; start < misses.size(); start += width) {
            std::future<void> next;
            if (pipeline && start + width < misses.size()) {
                next = std::async(std::launch::async, fetch, start + width, std::ref(stages[1 - k]));
            }
            auto& stage = stages[k];
            for (size_t i = 0; i < width && start + i < misses.size(); ++i) {
                install(misses[start + i], std::span(stage.bytes).subspan(i * stride, stride), stage.packed[i]);
            }
            if (pipeline) {
                if (next.valid()) {
                    next.get();
                }
                k = 1 - k;
            } else if (start + width < misses.size()) {
                fetch(start + width, stage);
            }
        }
        cache.finish();
        source.verify(fd);
        return hits;
    }
    std::future<void>
    load(unsigned layer, Matrices weights, std::span<uint32_t> ids, Planes planes, std::span<std::byte> missing) {
        require(layer < 40 && missing.size() == 256 * sizeof(uint32_t), ErrorCode::bounds, "Expert slot map");
        std::array<bool, 256> needed{};
        std::array<uint32_t, 256> map{};
        for (auto id : ids) {
            require(id < 256, ErrorCode::numerical, "Invalid expert id");
            needed[id] = true;
        }
        require(std::ranges::count(needed, true) <= slots, ErrorCode::resource_limit, "Expert working set");
        auto& d = directory();
        uint64_t hits = 0, shared = 0, evicted = 0;
        auto& m = runtime::memory;
        for (unsigned id = 0; id < 256; ++id) {
            if (needed[id]) {
                const auto slot = d.lookup[layer * 256 + id];
                if (slot == UINT32_MAX) {
                    continue;
                }
                ++hits;
                shared += d.entries[slot].owner != uint32_t(getpid());
                d.touch(slot);
                map[id] = slot;
            }
        }
        std::vector<Miss> misses;
        for (unsigned id = 0; id < 256; ++id) {
            if (needed[id] && d.lookup[layer * 256 + id] == UINT32_MAX) {
                evicted += d.entries[d.oldest].key != UINT32_MAX;
                const auto slot = d.replace(layer * 256 + id);
                misses.push_back({id, slot});
                map[id] = slot | 0x80000000u;
            }
        }
        // Group by logical IDs first. Only the partition kernel substitutes
        // physical weight offsets, keeping tile shapes and route order intact.
        std::memcpy(missing.data(), map.data(), sizeof(map));
        {
            runtime::WorkerMemory::Lease lock(m, 0);
            auto& stats = m.data->experts[m.slot];
            stats.hits += hits;
            stats.shared_hits += shared;
            stats.evictions += evicted;
            stats.misses += misses.size();
        }
        if (misses.empty()) {
            std::atomic_ref(d.valid).store(1);
            return {};
        }
        auto policy = std::getenv("KS_WORKER_OVERLAP") ? std::launch::async : std::launch::deferred;
        return std::async(
            policy, [&d, weights, planes, capacity = slots, misses = std::move(misses), layer] {
                rusage_info_v4 before{}, after{};
                const bool sampled =
                    proc_pid_rusage(getpid(), RUSAGE_INFO_V4, reinterpret_cast<rusage_info_t*>(&before)) == 0;
                m.load_start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
                std::array<size_t, 3> packed{};
                auto run = [&](unsigned i) { packed[i] = pack(weights[i], planes[i], misses, layer, i); };
                auto gate = std::async(std::launch::async, run, 0);
                auto up = std::async(std::launch::async, run, 1);
#ifdef KS_TEST_EXPERT_IO
                // Only the dedicated fixture reads one byte at EOF, after both
                // sibling planes have been replaced. Never modify the checkpoint.
                const auto* trigger = std::getenv("KS_TEST_SHORT_EXPERT_READ");
                if (layer == 20 && trigger && !access(trigger, F_OK)) {
                    gate.get();
                    up.get();
                    const auto& owner = weights[2].tensor->owner;
                    auto file = std::unique_ptr<FILE, decltype(&fclose)>(fopen(owner->path().c_str(), "rb"), fclose);
                    require(bool(file), ErrorCode::io, "Expert fixture open");
                    uint8_t out = 0;
                    std::fprintf(stderr, "expert EOF fixture layer=20\n");
                    read_exact(fileno(file.get()), &out, 1, owner->size());
                    fail(ErrorCode::io, "Expected expert EOF");
                }
#endif
                run(2);
                gate.get();
                up.get();
                m.load_end = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
                const bool measured =
                    sampled &&
                    proc_pid_rusage(getpid(), RUSAGE_INFO_V4, reinterpret_cast<rusage_info_t*>(&after)) == 0 &&
                    after.ri_diskio_bytesread >= before.ri_diskio_bytesread;
                std::atomic_ref(d.valid).store(1);
                runtime::WorkerMemory::Lease lock(m, 0);
                auto& stats = m.data->experts[m.slot];
                for (const auto& plane : planes) {
                    stats.reads += misses.size() * (plane.size() / capacity);
                }
                stats.pack_hits += packed[0] + packed[1] + packed[2];
                stats.load_ns += m.load_end - m.load_start;
                if (measured)
                    stats.disk_bytes += after.ri_diskio_bytesread - before.ri_diskio_bytesread;
                else
                    ++stats.disk_unavailable;
                uint64_t scratch = 0;
                for (const auto& plane : planes)
                    scratch += plane.size() / capacity;
                if (std::getenv("KS_WORKER_EXPERT_PIPELINE") && misses.size() > 4)
                    scratch *= 8;
                stats.peak_staging = std::max(stats.peak_staging, scratch);
            });
    }
};
} // namespace engine::gpu::detail
