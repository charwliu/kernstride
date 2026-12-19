#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <chrono>
#include <thread>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>

namespace engine::runtime {
// Inherited descriptors only. The shared backing and lock file have no name by
// the time a worker is spawned. No pointers are stored in the shared mapping.
struct WorkerMemory {
    struct Allocation {
        uint64_t host, planned, current, peak, denied, decode_device;
        // A transport failure only needs the owning worker's denial, not a
        // consistent budget snapshot. Slot reuse still requires the ledger
        // and happens only after the old transport has been retired.
        static_assert(std::atomic_ref<uint64_t>::is_always_lock_free);
        void record_denial(uint64_t bytes) {
            std::atomic_ref(denied).store(bytes, std::memory_order_release);
        }
        uint64_t denial() {
            return std::atomic_ref(denied).load(std::memory_order_acquire);
        }
        uint64_t device() const {
            return std::max(planned, current) + decode_device;
        }
        uint64_t charge() const {
            return host + device();
        }
    };
    struct Snapshot {
        uint64_t offset, bytes, age, tokens;
        char identity[64];
        char manifest[64];
    };
    // A single lock-free store keeps the last command and its width together
    // even if the resident process exits without sending a reply.
    enum class Command : uint32_t {
        none,
        pin,
        resume,
        encode,
        prefix,
        save,
        select,
        decode,
        pair,
        adaptive
    };
    struct Progress {
        Command command;
        uint32_t width;
        const char* stage() const {
            switch (command) {
            case Command::pin:
                return "pin";
            case Command::resume:
                return "restore";
            case Command::encode:
                return "vision";
            case Command::prefix:
            case Command::save:
            case Command::select:
                return "prefill";
            case Command::decode:
                return "decode";
            case Command::pair:
            case Command::adaptive:
                return "verify";
            default:
                return "";
            }
        }
        const char* name() const {
            switch (command) {
            case Command::pin:
                return "cache.pin";
            case Command::resume:
                return "cache.resume";
            case Command::encode:
                return "vision.encode";
            case Command::prefix:
                return "consume_prefix";
            case Command::save:
                return "cache.save";
            case Command::select:
            case Command::decode:
                return "select";
            case Command::pair:
                return "verify_next";
            case Command::adaptive:
                return "verify_adaptive";
            default:
                return "";
            }
        }
    };
    static_assert(std::atomic<Progress>::is_always_lock_free);
    struct Header {
        std::atomic<Progress> progress[8]{};
        uint64_t budget, device_limit, capacity, cursor, serial;
        static_assert(std::atomic<uint64_t>::is_always_lock_free);
        std::atomic<uint64_t> hits{0};
        uint64_t preview_host, preview_device, preview_denials;
        // Slots 0..7 are language workers, 8 is image, 9 is offline speech.
        // Slot 10 is a single service-wide, page-aligned expert pool.
        Allocation workers[11];
        uint64_t expert_offset, expert_size;
        struct Stats {
            uint64_t hits, misses, evictions, reads, load_ns, wait_ns, shared_hits;
            uint64_t pack_hits;
            uint64_t disk_bytes, disk_unavailable, gpu_ns, overlap_ns, gpu_unavailable, peak_staging;
        };
        Stats experts[8];
        Snapshot entries[32];
        uint64_t media_charge() const {
            return workers[8].charge() + workers[9].charge() + preview_host + preview_device;
        }
        bool can_reserve(uint64_t extra, uint64_t device) const {
            if (extra > budget || reserved() > budget - extra || device > device_limit) {
                return false;
            }
            if (!device) {
                return true;
            }
            return device_reserved() <= device_limit - device;
        }
        uint64_t device_reserved() const {
            uint64_t used = preview_device;
            for (const auto& w : workers) {
                used += w.device();
            }
            return used;
        }
        uint64_t reserved() const {
            uint64_t total = capacity + sizeof(Header) + preview_host + preview_device;
            for (auto& w : workers) {
                total += w.charge();
            }
            return total;
        }
    };
    int fd = -1, lock = -1;
    size_t size = 0, slot = 0;
    Header* data = nullptr;
    // Snapshot selection may charge the ledger while holding the RAM ring.
    // Keep the two process-local locks distinct, with ring before ledger.
    std::mutex local[2];
    // Single-flight worker. Publish the load interval to the submitting
    // thread through the staging future, never through the shared directory.
    uint64_t load_start = 0, load_end = 0;
    std::atomic<uint64_t> mapped_experts{0};
    uint64_t exclusive(uint64_t n) const {
        return n - std::min(n, mapped_experts.load());
    }
    uint64_t (*measure)() = nullptr;
    void executing(Command command, uint32_t width = 0) noexcept {
        if (data && slot < 8) {
            data->progress[slot].store({command, width}, std::memory_order_relaxed);
        }
    }
    // The graph may split a prefix or pad a verification window.
    void dispatched_width(uint32_t width) noexcept {
        if (!data || slot >= 8) {
            return;
        }
        auto& record = data->progress[slot];
        auto op = record.load(std::memory_order_relaxed);
        if (op.width != width && (op.command == Command::prefix || op.command == Command::adaptive)) {
            executing(op.command, width);
        }
    }
    void sample() {
        if (!data || !measure) {
            return;
        }
        Lease ledger(*this, 0);
        auto& w = data->workers[slot];
        w.current = exclusive(measure());
        w.peak = std::max(w.peak, w.current);
        if (!fits(w.current)) {
            w.record_denial(w.current);
            throw std::runtime_error("Metal device budget");
        }
    }
    WorkerMemory() = default;
    WorkerMemory(const WorkerMemory&) = delete;
    ~WorkerMemory() {
        if (data) {
            munmap(data, size);
        }
        if (fd >= 0) {
            close(fd);
        }
        if (lock >= 0) {
            close(lock);
        }
    }
    struct Lease {
        WorkerMemory& owner;
        std::unique_lock<std::mutex> guard;
        off_t region;
        Lease(WorkerMemory& m, off_t area, std::try_to_lock_t) :
            owner(m), guard(m.local[area], std::try_to_lock), region(area) {
            if (guard && !lock_region({}, false)) guard.unlock();
        }
        explicit operator bool() const { return guard.owns_lock(); }
        Lease(WorkerMemory& m, off_t area, const std::function<void()>& check = {}) :
            owner(m), guard(m.local[area], std::defer_lock), region(area) {
            constexpr auto interval = std::chrono::milliseconds(10);
            if (check) {
                while (!guard.try_lock()) {
                    check();
                    std::this_thread::sleep_for(interval);
                }
                check();
            } else {
                guard.lock();
            }
            lock_region(check, true);
        }
    private:
        bool lock_region(const std::function<void()>& check, bool wait) {
            struct flock f{};
            f.l_type = F_WRLCK;
            f.l_whence = SEEK_SET;
            f.l_start = region;
            f.l_len = 1;
            while (fcntl(owner.lock, check || !wait ? F_SETLK : F_SETLKW, &f) < 0) {
                if (errno == EACCES || errno == EAGAIN) {
                    if (!wait) return false;
                    if (!check) throw std::runtime_error("worker memory lock");
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
                } else if (errno != EINTR) {
                    throw std::runtime_error("worker memory lock");
                }
                if (check) check();
            }
            return true;
        }
    public:
        ~Lease() {
            if (!guard) return;
            struct flock f{};
            f.l_type = F_UNLCK;
            f.l_whence = SEEK_SET;
            f.l_start = region;
            f.l_len = 1;
            while (fcntl(owner.lock, F_SETLK, &f) < 0 && errno == EINTR) {
            }
        }
    };
    void map() {
        struct stat st{};
        if (fstat(fd, &st) || st.st_size < off_t(sizeof(Header))) {
            throw std::runtime_error("worker memory size");
        }
        size = size_t(st.st_size);
        auto p = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (p == MAP_FAILED) {
            throw std::runtime_error("worker memory map");
        }
        data = static_cast<Header*>(p);
    }
    static uint64_t expert_padding(uint64_t capacity) {
        const auto page = uint64_t(getpagesize());
        // Capacity can come from an untrusted runtime report. Reduce before adding the header.
        return (page - (sizeof(Header) + capacity % page) % page) % page;
    }
    static uint64_t expert_directory_bytes() {
        return 40 * uint64_t(getpagesize());
    }
    void create(std::string directory, uint64_t limit, uint64_t device, uint64_t capacity, uint64_t experts = 0) {
        // Keep partially initialized descriptors local so a failed setup can be retried.
        WorkerMemory backing;
        std::string name = "/ks" + std::to_string(getpid()) + "-" + std::to_string(arc4random());
        backing.fd = shm_open(name.c_str(), O_CREAT | O_RDWR | O_EXCL, 0600);
        if (backing.fd < 0 && (errno == EACCES || errno == EPERM)) {
            // App Sandbox can deny the POSIX namespace while allowing a file
            // in the process's temporary directory. Workers inherit the same fd.
            std::string file = directory + "/.ks-memory-XXXXXX";
            backing.fd = mkstemp(file.data());
            if (backing.fd < 0 || unlink(file.c_str())) {
                throw std::runtime_error("worker shared memory backing file");
            }
        } else if (backing.fd < 0 || shm_unlink(name.c_str())) {
            throw std::runtime_error("worker shared memory");
        }
        directory += "/.ks-lock-XXXXXX";
        backing.lock = mkstemp(directory.data());
        if (backing.lock < 0 || unlink(directory.c_str())) {
            throw std::runtime_error("worker lock");
        }
        if (limit <= sizeof(Header)) {
            throw std::runtime_error("Worker memory budget");
        }
        if (capacity >= limit - sizeof(Header)) {
            capacity = 0;
        }
        const auto padding = expert_padding(capacity);
        const auto offset = sizeof(Header) + capacity + padding;
        const auto meta = experts ? expert_directory_bytes() : 0;
        if (experts && (experts > device || offset + experts + meta > limit)) {
            throw std::runtime_error("expert memory budget");
        }
        if (ftruncate(backing.fd, off_t(experts ? offset + experts + meta : sizeof(Header) + capacity))) {
            throw std::runtime_error("worker memory capacity");
        }
        backing.map();
        fd = std::exchange(backing.fd, -1);
        lock = std::exchange(backing.lock, -1);
        data = std::exchange(backing.data, nullptr);
        size = backing.size;
        new (data) Header{};
        data->budget = limit;
        data->device_limit = std::min(limit, device);
        data->capacity = capacity;
        data->expert_offset = offset;
        data->expert_size = experts;
        data->workers[10].planned = experts;
        data->workers[10].host = experts ? meta + padding : 0;
    }
    std::byte* expert_base() const {
        if (!data || !data->expert_size || data->expert_offset > size ||
            data->expert_size + expert_directory_bytes() > size - data->expert_offset) {
            throw std::runtime_error("invalid expert mapping");
        }
        return reinterpret_cast<std::byte*>(data) + data->expert_offset;
    }
    void attach(bool speech = false) {
        const char* value = std::getenv("KS_WORKER_SHARED");
        if (!value) {
            return;
        }
        fd = std::stoi(value);
        if (!std::getenv("KS_WORKER_LOCK") || !std::getenv("KS_WORKER_SLOT")) {
            throw std::runtime_error("Missing worker memory descriptors");
        }
        lock = std::stoi(std::getenv("KS_WORKER_LOCK"));
        slot = std::stoul(std::getenv("KS_WORKER_SLOT"));
        map();
        if ((speech ? slot != 9 : slot >= 8) || data->capacity > size - sizeof(Header)) {
            throw std::runtime_error("worker memory layout");
        }
    }
    std::byte* payload() {
        return reinterpret_cast<std::byte*>(data + 1);
    }
    // Called with the ledger lease held. Preserve the other workers' pending
    // reservations until their first request has completed.
    bool fits(uint64_t next) const {
        auto& h = *data;
        // Replace only this worker's own device estimate. The concurrent
        // media process keeps its reservation even for the same slot.
        const auto& w = h.workers[slot];
        const auto own = std::max(w.current, w.planned);
        const auto others = h.device_reserved() - own;
        const auto base = h.reserved() - own;
        return others <= h.device_limit && next <= h.device_limit - others && base <= h.budget &&
               next <= h.budget - base;
    }
};
inline WorkerMemory memory;
// Cross-process compute quantum. Never hold the accounting lock, wait for
// client I/O, or retain the turn between progress events. POSIX releases the
// region automatically if a worker exits.
struct DeviceTurn {
    // POSIX record locks belong to the process. Serialize local threads
    // and only release the kernel lock when the outermost turn ends.
    // In-process image execution cannot be killed like a child worker.
    // Its request supplies a check for waits on both kinds of lock.
    struct WaitControl {
        inline static thread_local std::function<void()> check;
        std::function<void()> previous;
        explicit WaitControl(std::function<void()> fn) : previous(std::exchange(check, std::move(fn))) {}
        WaitControl(const WaitControl&) = delete;
        ~WaitControl() { check = std::move(previous); }
    };
    inline static std::recursive_timed_mutex local;
    inline static unsigned depth = 0;
    std::unique_lock<std::recursive_timed_mutex> guard{local, std::defer_lock};
    int fd;
    DeviceTurn(const DeviceTurn&) = delete;
    explicit DeviceTurn(int descriptor = memory.lock) : fd(descriptor) {
        if (fd < 0) return;
        const auto& check = WaitControl::check;
        constexpr auto interval = std::chrono::milliseconds(10);
        if (check) {
            while (!guard.try_lock_for(interval)) check();
            check();
        } else {
            guard.lock();
        }
        if (depth) {
            ++depth;
            return;
        }
        struct flock f{};
        f.l_type = F_WRLCK;
        f.l_whence = SEEK_SET;
        f.l_start = 2;
        f.l_len = 1;
        while (fcntl(fd, check ? F_SETLK : F_SETLKW, &f) < 0) {
            if (check && (errno == EACCES || errno == EAGAIN)) {
                std::this_thread::sleep_for(interval);
            } else if (errno != EINTR) {
                throw std::runtime_error("device scheduling");
            }
            if (check) check();
        }
        ++depth;
    }
    ~DeviceTurn() {
        if (fd < 0 || --depth) {
            return;
        }
        struct flock f{};
        f.l_type = F_UNLCK;
        f.l_whence = SEEK_SET;
        f.l_start = 2;
        f.l_len = 1;
        while (fcntl(fd, F_SETLK, &f) < 0 && errno == EINTR) {
        }
    }
};
} // namespace engine::runtime
