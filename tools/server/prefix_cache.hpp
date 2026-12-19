#pragma once
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <format>
#include <fstream>
#include <future>
#include <optional>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#include "../../src/runtime/worker_memory.hpp"
#include "cache_name.hpp"
#include "kernstride/comparison_fixture.hpp"
#include "kernstride/json.hpp"
#include "kernstride/qwen4_model.hpp"
#include "server_limits.hpp"

namespace engine::cli {

// Server-wide RAM ring and a bounded per-worker SSD writer. No GPU buffers
// or session references cross the worker boundary.
class PrefixCache {
    friend struct PrefixCacheTest;
    using Path = std::filesystem::path;
    using Clock = std::chrono::steady_clock;
    using V = json::Value;
    struct Entry {
        std::vector<uint32_t> ids;
        Qwen4State blocks;
        std::string media;
        size_t bytes = 0;
        std::string checksum{};
    };
    using Image = std::shared_ptr<const Entry>;
    struct File {
        Path path;
        uint64_t bytes;
        std::filesystem::file_time_type time;
    };
    struct Lock {
        int fd;
        explicit Lock(const Path& root) : fd(::open((root / ".lock").c_str(), O_CREAT | O_RDWR | O_NOFOLLOW, 0600)) {
            if (fd >= 0 && flock(fd, LOCK_EX) != 0) {
                ::close(fd);
                fd = -1;
            }
        }
        ~Lock() {
            if (fd >= 0) {
                ::close(fd);
            }
        }
    };
    static constexpr uint64_t MiB = 1ull << 20;
    static constexpr uint64_t image_limit = ks::snapshot_limit;
    static constexpr uint64_t free_floor = 1024 * MiB;
    static std::string env(const char* name, const char* fallback = "") {
        const auto value = std::getenv(name);
        return value ? value : fallback;
    }
    const Path root = env("KS_WORKER_CACHE");
    const std::string identity = env("KS_WORKER_ID");
    const uint64_t memory = std::stoull(env("KS_WORKER_RAM", "512")) * MiB;
    const uint64_t quota = std::stoull(env("KS_WORKER_DISK", "0")) * MiB;
    const uint64_t global = std::stoull(env("KS_WORKER_GLOBAL", "0")) * MiB;
    const uint64_t feature_memory = std::stoull(env("KS_WORKER_FEATURE_RAM", "128")) * MiB;
    const uint64_t feature_quota = std::stoull(env("KS_WORKER_FEATURE_DISK", "0")) * MiB;
    const uint64_t write_budget = std::stoull(env("KS_WORKER_WRITE_MIB", "8192")) * MiB;
    std::future<void> writer;

public:
    // The worker and its final asynchronous publication share this request's counters.
    // The last owner reports them without waiting on the writer at the generation boundary.
    struct Writes {
        explicit Writes(std::string id) : request(std::move(id)) {
        }
        std::string request;
        std::atomic<uint64_t> bytes{}, ns{}, published{}, failed{}, skipped{};
        ~Writes() {
            std::fprintf(stderr,
                         "cache ssd_write_bytes=%llu ssd_write_ms=%.3f ssd_write_success=%llu "
                         "ssd_write_failed=%llu ssd_write_skipped=%llu request_id=%s\n",
                         bytes.load(),
                         ns.load() / 1e6,
                         published.load(),
                         failed.load(),
                         skipped.load(),
                         request.c_str());
        }
    };
    using WriteLog = std::shared_ptr<Writes>;
    WriteLog track_writes(const std::string& id) const {
        return enabled() ? std::make_shared<Writes>(id) : nullptr;
    }

private:
    struct WriteAttempt {
        Writes& log;
        Clock::time_point start = Clock::now();
        std::atomic<uint64_t>* outcome = &log.failed;
        ~WriteAttempt() {
            ++*outcome;
            log.ns += std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
        }
        bool put(int fd, const void* data, size_t n) {
            auto ptr = static_cast<const char*>(data);
            while (n) {
                const auto count = ::write(fd, ptr, std::min<size_t>(n, 8 * MiB));
                if (count <= 0) {
                    return false;
                }
                log.bytes += count;
                n -= count;
                ptr += count;
            }
            return true;
        }
    };

    struct Segment {
        size_t start, end;
        std::string descriptor;
        size_t height, width;
    };
    std::vector<Segment> segments;
    // One independently computed feature digest per consumed segment. A live
    // continuation retains its prefix, while a restored lease supplies its own.
    std::string feature_hashes;
    size_t hash_bytes(size_t cursor) const {
        return 64 * std::ranges::count_if(segments, [&](const auto& s) { return s.end <= cursor; });
    }
    bool matches_media(size_t cursor, const std::string& saved) const {
        const auto base = media_id(cursor);
        return base != "partial" && saved.size() == base.size() + hash_bytes(cursor) && saved.starts_with(base);
    }
    // Validate the actual position manifest before giving any block to the GPU.
    bool matches_plan(const Entry& e) const {
        if (safe_boundary(e.ids.size()) != e.ids.size() || !matches_media(e.ids.size(), e.media) || e.blocks.empty() ||
            e.blocks.back().name != "qwen4.position.v1") {
            return false;
        }
        try {
            const auto& bytes = e.blocks.back().data;
            auto plan = json::parse({reinterpret_cast<const char*>(bytes.data()), bytes.size()});
            if (!plan) {
                fail_owned(std::move(plan).error());
            }
            const auto& a = plan->array();
            if (a.size() != 3 || a[0].u64() != e.ids.size()) {
                return false;
            }
            const auto& spans = a[2].array();
            auto hashes = std::string_view(e.media).substr(e.media.size() - hash_bytes(e.ids.size()));
            size_t index = 0;
            int64_t delta = 0;
            for (const auto& s : segments) {
                if (s.start >= e.ids.size()) {
                    break;
                }
                const auto& row = spans.at(index++).array();
                if (row.size() != 4 || row[0].u64() != s.start || row[1].u64() != s.height || row[2].u64() != s.width ||
                    row[3].string().size() != 64 || row[3].string() != hashes.substr((index - 1) * 64, 64) ||
                    row[3].string().find_first_not_of("0123456789abcdef") != std::string::npos) {
                    return false;
                }
                delta += int64_t(std::max(s.height, s.width)) - int64_t(s.end - s.start);
            }
            return index == spans.size() && json::dump(a[1]) == std::to_string(delta);
        }
        catch (const Failure& error) {
            if (error.error.code != ErrorCode::invalid_format) {
                throw;
            }
            return false;
        }
        catch (const std::out_of_range&) {
            return false;
        }
    }
    std::string media_id(size_t cursor) const {
        std::string key;
        for (const auto& s : segments) {
            if (cursor <= s.start) {
                break;
            }
            if (cursor < s.end) {
                return "partial";
            }
            key += s.descriptor;
        }
        return key;
    }
    static std::string image_key(std::span<const std::byte> ids, const std::string& media) {
        const auto key = digest(ids) + media;
        return digest(std::as_bytes(std::span(key)));
    }
    bool enabled() const {
        return quota && !root.empty() && identity.size() == 64;
    }

    static std::string digest(std::span<const std::byte> bytes) {
        auto hash = validation::content_sha256(bytes);
        if (!hash) {
            fail_owned(std::move(hash).error());
        }
        return std::move(*hash);
    }

    static void remember_time(const Path& path) {
        std::error_code ec;
        std::filesystem::last_write_time(path, std::filesystem::file_time_type::clock::now(), ec);
    }

    // A writer invalidates every overlapping record before changing its bytes.
    // A worker killed during publication therefore leaves only cache misses.
    void share(const Entry& e) const {
        auto& m = runtime::memory;
        V::Array blocks;
        for (auto& b : e.blocks) {
            blocks.emplace_back(V::Array{V(b.name), json::number(uint64_t(b.data.size())), V(digest(b.data))});
        }
        auto metadata = json::dump(V(V::Array{
            V(e.media), V(std::move(blocks)), V(image_key(std::as_bytes(std::span(e.ids)), e.media)), V(identity)}));
        const auto manifest = digest(std::as_bytes(std::span(metadata)));
        const uint64_t length = metadata.size(), bytes = sizeof(length) + length + e.bytes;
        if (bytes > m.data->capacity || identity.size() != 64) {
            return;
        }
        runtime::WorkerMemory::Lease lease(m, 1);
        auto& h = *m.data;
        auto start = bytes <= h.capacity - h.cursor ? h.cursor : 0;
        auto* target = &h.entries[0];
        for (auto& r : h.entries) {
            if (r.offset < start + bytes && start < r.offset + r.bytes) {
                r = {};
            }
            if (!r.bytes || r.age < target->age) {
                target = &r;
            }
        }
        target->bytes = 0;
        auto* out = m.payload() + start;
        auto put = [&](const void* ptr, size_t n) {
            std::memcpy(out, ptr, n);
            out += n;
        };
        put(&length, sizeof length);
        put(metadata.data(), length);
        put(e.ids.data(), 4 * e.ids.size());
        for (auto& b : e.blocks) {
            put(b.data.data(), b.data.size());
        }
        target->offset = start;
        target->tokens = e.ids.size();
        target->age = ++h.serial;
        std::memcpy(target->identity, identity.data(), 64);
        std::memcpy(target->manifest, manifest.data(), 64);
        h.cursor = start + bytes;
        std::atomic_ref(target->bytes).store(bytes, std::memory_order_release);
    }
    struct RestoreCharge {
        uint64_t included = std::stoull(env("KS_WORKER_RESTORE_BYTES", "0"));
        uint64_t extra = 0;
        bool reserve(uint64_t bytes) {
            auto& m = runtime::memory;
            if (!m.data) {
                return true;
            }
            const auto needed = bytes > included ? bytes - included : 0;
            if (needed == extra) {
                return true;
            }
            runtime::WorkerMemory::Lease guard(m, 0);
            auto& h = *m.data;
            if (needed > extra && (needed - extra > h.budget || h.reserved() > h.budget - (needed - extra))) {
                return false;
            }
            auto& host = h.workers[m.slot].host;
            host = host - extra + needed;
            extra = needed;
            return true;
        }
        ~RestoreCharge() {
            if (extra) {
                reserve(0);
            }
        }
    };
    Image shared_match(std::span<const uint32_t> prompt, size_t floor, RestoreCharge* charge = nullptr) const {
        auto& m = runtime::memory;
        if (!m.data || !m.data->capacity || identity.size() != 64) {
            return {};
        }
        runtime::WorkerMemory::Lease lease(m, 1);
        auto& h = *m.data;
        std::vector<runtime::WorkerMemory::Snapshot*> choices;
        for (auto& r : h.entries) {
            if (std::atomic_ref(r.bytes).load(std::memory_order_acquire) && r.tokens > floor &&
                r.tokens < prompt.size() && !std::memcmp(r.identity, identity.data(), 64)) {
                choices.push_back(&r);
            }
        }
        std::ranges::sort(choices, [](auto* a, auto* b) { return a->tokens > b->tokens; });
        for (auto* r : choices) {
            try {
                expect(r->offset <= h.capacity && r->bytes <= h.capacity - r->offset);
                auto* ptr = m.payload() + r->offset;
                size_t left = r->bytes;
                auto take = [&](size_t n) {
                    expect(n <= left);
                    auto* p = ptr;
                    left -= n;
                    ptr += n;
                    return p;
                };
                uint64_t length;
                std::memcpy(&length, take(8), 8);
                auto* header = take(length);
                expect(length <= MiB && digest({header, length}) == std::string_view(r->manifest, 64));
                if (std::memcmp(take(r->tokens * 4), prompt.data(), r->tokens * 4)) {
                    continue;
                }
                auto parsed = json::parse(std::string_view(reinterpret_cast<const char*>(header), length));
                expect(bool(parsed));
                const auto& a = parsed->array();
                expect(a.size() == 4 && a[3].string() == identity);
                if (safe_boundary(r->tokens) != r->tokens || !matches_media(r->tokens, a.at(0).string())) {
                    continue;
                }
                expect(a[2].string() == image_key(std::as_bytes(prompt.first(r->tokens)), a[0].string()));
                if (charge && !charge->reserve(left + 4 * r->tokens)) {
                    continue;
                }
                auto entry = std::make_shared<Entry>();
                entry->ids.assign(prompt.begin(), prompt.begin() + r->tokens);
                entry->checksum.assign(r->manifest, 64);
                entry->media = a[0].string();
                entry->bytes = r->tokens * 4;
                for (auto& part : a.at(1).array()) {
                    auto n = part.array().at(1).u64();
                    auto* p = take(n);
                    expect(part.array().at(2).string() == digest({p, n}));
                    entry->blocks.push_back({part.array().at(0).string(), {p, p + n}});
                    entry->bytes += n;
                }
                expect(!left);
                // A text-only prefix must also carry an empty span list and zero delta.
                expect(matches_plan(*entry));
                r->age = ++h.serial;
                return entry;
            }
            catch (const std::bad_alloc&) {
                throw;
            }
            catch (...) {
                // The lock still protects the slot. Keep looking at shorter prefixes.
                std::atomic_ref(r->bytes).store(0, std::memory_order_release);
            }
        }
        return {};
    }
    void remember(const Image& entry) const noexcept {
        if (memory && runtime::memory.data) {
            try {
                share(*entry);
            }
            catch (...) { /* cache publication is optional */
            }
        }
    }

    std::optional<File> cache_file(const Path& path, bool all) const {
        const auto name = path.filename().string();
        if (!cache_filename(name) || (!all && (!name.ends_with(".ksp") || !name.starts_with(identity)))) {
            return {};
        }
        struct stat st{};
        if (lstat(path.c_str(), &st) || !S_ISREG(st.st_mode) || st.st_uid != getuid() || (st.st_mode & 077) ||
            st.st_nlink != 1) {
            return {};
        }
        return File{path, uint64_t(st.st_size), std::filesystem::last_write_time(path)};
    }
    std::vector<File> files(bool all) const {
        std::vector<File> result;
        for (const auto& f : std::filesystem::directory_iterator(root)) {
            if (auto file = cache_file(f.path(), all)) {
                result.push_back(std::move(*file));
            }
        }
        return result;
    }

    // Both writers hold the directory lock through planning, publication and eviction.
    // The request counter includes partial writes even when publication failed.
    std::optional<std::vector<Path>> reserve(uint64_t bytes, bool vision, const Writes& log) const {
        const auto limit = vision ? feature_quota : quota;
        if (bytes > limit || bytes > global || bytes > write_budget || log.bytes.load() > write_budget - bytes ||
            std::filesystem::space(root).available < bytes + free_floor) {
            return std::nullopt;
        }
        auto entries = files(true);
        std::ranges::sort(entries, {}, &File::time);
        const auto own = [&](const File& f) {
            return f.path.filename().string().starts_with(identity) && (f.path.extension() == ".ksv") == vision;
        };
        uint64_t total = bytes, local = bytes;
        for (const auto& file : entries) {
            total += file.bytes;
            if (own(file)) {
                local += file.bytes;
            }
        }
        std::vector<Path> victims;
        for (auto& file : entries) {
            if (local <= limit) {
                break;
            }
            if (own(file)) {
                local -= file.bytes;
                total -= file.bytes;
                victims.push_back(std::move(file.path));
                file.bytes = 0;
            }
        }
        for (auto& file : entries) {
            if (total <= global) {
                break;
            }
            if (file.bytes) {
                total -= file.bytes;
                victims.push_back(std::move(file.path));
            }
        }
        return victims;
    }

    template <class Write>
    void store(const Path& target, uint64_t bytes, bool vision, WriteAttempt& attempt, Write write) const {
        Lock lock(root);
        if (lock.fd < 0) {
            return;
        }
        // Replace only an owned, single-link regular file with overly broad
        // permissions. Never follow a symlink or chmod the existing inode.
        struct stat st{};
        if (!lstat(target.c_str(), &st)) {
            if (!S_ISREG(st.st_mode) || st.st_uid != getuid() || st.st_nlink != 1 || !(st.st_mode & 077)) {
                attempt.outcome = &attempt.log.skipped;
                return;
            }
        } else if (errno != ENOENT) {
            return;
        }
        auto victims = reserve(bytes, vision, attempt.log);
        if (!victims) {
            attempt.outcome = &attempt.log.skipped;
            return;
        }
        const auto tmp = root / (".writing-" + std::to_string(getpid()));
        const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
        if (fd < 0) {
            return;
        }
        const bool ok = ::fchmod(fd, 0600) == 0 && write(fd) && ::fsync(fd) == 0;
        if (::close(fd) || !ok || ::rename(tmp.c_str(), target.c_str())) {
            ::unlink(tmp.c_str());
            return;
        }
        for (const auto& path : *victims) {
            if (::unlink(path.c_str()) && errno != ENOENT) {
                ::unlink(target.c_str());
                return;
            }
        }
        attempt.outcome = &attempt.log.published;
    }

    // The manifest hashes each block independently. Its own SHA covers labels,
    // ordered lengths, layout version, model/configuration identity and token digest.
    void publish(const Entry& entry, Writes& log) const {
        WriteAttempt attempt{log};
        const auto ids = std::as_bytes(std::span(entry.ids));
        const auto key = image_key(ids, entry.media);
        V::Array parts;
        for (const auto& block : entry.blocks) {
            parts.emplace_back(
                V::Array{V(block.name), json::number(uint64_t(block.data.size())), V(digest(block.data))});
        }
        const auto header = json::dump(V(V::Array{V(std::string("KS-PREFIX-2")),
                                                  V(identity),
                                                  json::number(uint64_t(entry.ids.size())),
                                                  V(key),
                                                  V(std::move(parts)),
                                                  V(entry.media)}));
        const auto checksum = digest(std::as_bytes(std::span(header)));
        const uint64_t length = header.size();
        const auto bytes = entry.bytes + 8 + 64 + length;
        const auto target = root / (identity + "-" + key + ".ksp");
        store(target, bytes, false, attempt, [&](int fd) {
            bool ok = attempt.put(fd, &length, sizeof(length)) && attempt.put(fd, checksum.data(), 64) &&
                      attempt.put(fd, header.data(), length) && attempt.put(fd, ids.data(), ids.size());
            for (const auto& block : entry.blocks) {
                ok = ok && attempt.put(fd, block.data.data(), block.data.size());
            }
            return ok;
        });
        if (attempt.outcome != &log.published) {
            return;
        }
        std::fprintf(stderr,
                     "prefix published tokens=%zu bytes=%llu ms=%.2f request_id=%s\n",
                     entry.ids.size(),
                     static_cast<unsigned long long>(bytes),
                     std::chrono::duration<double, std::milli>(Clock::now() - attempt.start).count(),
                     log.request.c_str());
    }

    struct Candidate {
        File file;
        size_t position;
        std::streamoff offset;
        uint64_t staging;
        V manifest;
        std::string checksum;
    };

    static void expect(bool ok) {
        if (!ok) {
            fail(ErrorCode::invalid_format, "Invalid prefix image");
        }
    }

    struct Timer {
        double& total;
        Clock::time_point start = Clock::now();
        ~Timer() {
            total += std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        }
    };
    void read_ssd(std::ifstream& in, char* data, size_t bytes, bool vision = false) {
        Timer timer{vision ? metrics.feature_read_ms : metrics.read_ms};
        auto& count = vision ? metrics.feature_read_bytes : metrics.read_bytes;
        try {
            in.read(data, bytes);
        }
        catch (...) {
            count += in.gcount();
            throw;
        }
        count += in.gcount();
    }
    std::string verify_digest(std::span<const std::byte> data, bool vision = false) {
        Timer timer{vision ? metrics.feature_verify_ms : metrics.verify_ms};
        return digest(data);
    }

    // Called under the cache lock. Validate the entire prefix before reading any payload.
    void inspect(const File& file, std::span<const uint32_t> prompt, size_t floor, RestoreCharge& charge,
                 uint64_t retained, std::optional<Candidate>& best) {
        if (file.bytes > quota || file.bytes > global) {
            return;
        }
        expect(file.bytes >= 72);
        std::ifstream in(file.path, std::ios::binary);
        in.exceptions(std::ios::badbit | std::ios::failbit);
        uint64_t n;
        read_ssd(in, reinterpret_cast<char*>(&n), 8);
        expect(n && n <= MiB && n <= file.bytes - 72 && file.bytes <= image_limit + 2 * MiB);
        // Bound the parsed tree as well as the serialized header. Only the
        // current best candidate and the manifest being inspected coexist.
        constexpr size_t nodes = 4 * 1024 + 8;
        const uint64_t staging = 4096 + 4 * n + std::min<uint64_t>(nodes, n) * 4 * sizeof(V);
        retained += best ? best->staging : 0;
        if (!charge.reserve(retained + staging)) {
            return;
        }
        std::string checksum(64, 0), header(n, 0);
        read_ssd(in, checksum.data(), 64);
        read_ssd(in, header.data(), n);
        expect(checksum == verify_digest(std::as_bytes(std::span(header))));
        auto parsed = json::parse(header, {MiB, nodes, 8});
        if (!parsed) {
            fail_owned(std::move(parsed).error());
        }
        const auto& h = parsed->array();
        expect(h.size() == 6 && h[0].string() == "KS-PREFIX-2" && h[1].string() == identity);
        const auto cursor = h[2].u64();
        expect(cursor && cursor < 131072 && h[4].array().size() <= 1024);
        if (cursor <= floor || cursor >= prompt.size() || (best && cursor <= best->position)) {
            return;
        }
        if (safe_boundary(cursor) != cursor || !matches_media(cursor, h[5].string())) {
            return;
        }
        expect(cursor * 4 <= file.bytes - 72 - n);
        if (!charge.reserve(retained + staging + cursor * 4)) {
            return;
        }
        std::vector<uint32_t> ids(cursor);
        read_ssd(in, reinterpret_cast<char*>(ids.data()), cursor * 4);
        expect(h[3].string() == image_key(std::as_bytes(std::span(ids)), h[5].string()));
        expect(file.path.filename() == identity + "-" + h[3].string() + ".ksp");
        if (!std::ranges::starts_with(prompt, ids)) {
            return;
        }
        best = Candidate{file, cursor, in.tellg(), staging, std::move(*parsed), std::move(checksum)};
    }

    Image load(const Candidate& c, std::span<const uint32_t> prompt) {
        auto entry = std::make_shared<Entry>();
        entry->checksum = c.checksum;
        entry->ids.assign(prompt.begin(), prompt.begin() + c.position);
        entry->media = c.manifest.array()[5].string();
        entry->bytes = c.position * 4;
        std::ifstream in(c.file.path, std::ios::binary);
        in.exceptions(std::ios::badbit | std::ios::failbit);
        in.seekg(c.offset);
        auto left = c.file.bytes - static_cast<uint64_t>(c.offset);
        for (const auto& part : c.manifest.array()[4].array()) {
            const auto& p = part.array();
            expect(p.size() == 3);
            const auto size = p[1].u64();
            expect(size && size <= left && size <= 256 * MiB && size + entry->bytes <= image_limit);
            Qwen4StateBlock block{p[0].string(), std::vector<std::byte>(size)};
            read_ssd(in, reinterpret_cast<char*>(block.data.data()), size);
            expect(verify_digest(block.data) == p[2].string());
            entry->blocks.push_back(std::move(block));
            entry->bytes += size;
            left -= size;
        }
        expect(!left);
        return entry;
    }

public:
    struct Metrics {
        double pin_ms = 0, read_ms = 0, verify_ms = 0, upload_ms = 0;
        double feature_read_ms = 0, feature_verify_ms = 0;
        uint64_t read_bytes = 0, feature_read_bytes = 0;
    } metrics;
    static bool finite_features(std::span<const float> values) {
        return std::ranges::all_of(values, [](float x) { return std::isfinite(x); });
    }
    std::string audit_limits() const {
        return std::format(
            "ram={} disk={} feature_ram={} feature_disk={}", memory, quota, feature_memory, feature_quota);
    }
    uint64_t feature_budget() const {
        return feature_memory;
    }
    // Content address includes both the worker identity and the canonical raster descriptor.
    std::vector<float> feature(const std::string& key, size_t values) {
        if (!enabled() || !feature_quota || values > 2048 * 1024) {
            return {};
        }
        try {
            const auto tag = identity + "-" + digest(std::as_bytes(std::span(key)));
            const auto path = root / (tag + ".ksv");
            Lock lock(root);
            struct stat st{};
            if (lock.fd < 0 || lstat(path.c_str(), &st) || !S_ISREG(st.st_mode) || st.st_uid != getuid() ||
                (st.st_mode & 077) || st.st_nlink != 1) {
                return {};
            }
            const auto bytes = uint64_t(st.st_size);
            if (bytes > feature_quota || bytes > global) {
                return {};
            }
            std::string header(tag.size() + 64, 0);
            if (bytes == header.size() + values * sizeof(float)) {
                std::ifstream in(path, std::ios::binary);
                std::vector<float> data(values);
                read_ssd(in, header.data(), header.size(), true);
                if (in) {
                    read_ssd(in, reinterpret_cast<char*>(data.data()), values * sizeof(float), true);
                }
                if (!in) {
                    return {}; // I/O failure is not evidence of corruption.
                }
                if (header == tag + verify_digest(std::as_bytes(std::span(data)), true) && finite_features(data)) {
                    remember_time(path);
                    return data;
                }
            }
            std::filesystem::remove(path);
        }
        catch (...) {
        }
        return {};
    }
    void save_feature(const std::string& key, std::span<const float> data, const WriteLog& log) const noexcept {
        if (!log || !feature_quota) {
            return;
        }
        if (data.size_bytes() > write_budget || log->bytes > write_budget - data.size_bytes() ||
            !finite_features(data)) {
            ++log->skipped;
            return;
        }
        WriteAttempt attempt{*log};
        try {
            const auto tag = identity + "-" + digest(std::as_bytes(std::span(key)));
            const auto header = tag + digest(std::as_bytes(data));
            const auto path = root / (tag + ".ksv");
            store(path, header.size() + data.size_bytes(), true, attempt, [&](int fd) {
                return attempt.put(fd, header.data(), header.size()) && attempt.put(fd, data.data(), data.size_bytes());
            });
        }
        catch (...) {
        }
    }
    void bind_features(std::span<const Qwen4VisualSpan> spans, size_t cursor) {
        const auto retained = hash_bytes(cursor);
        expect(spans.size() == segments.size() && retained <= feature_hashes.size());
        feature_hashes.resize(retained);
        for (const auto& span : spans.subspan(retained / 64)) {
            expect(!span.features.empty());
            feature_hashes += digest(std::as_bytes(std::span(span.features)));
        }
    }
    void begin_media() {
        metrics = {};
        segments.clear();
    }
    void add_media(size_t start, size_t h, size_t w, const std::string& identity) {
        expect(h && w && h <= 1024 && w <= 1024 && h * w <= 1024 && start <= 131072 - h * w &&
               (segments.empty() || segments.back().end <= start));
        segments.push_back({start,
                            start + h * w,
                            "media-v3/" + std::to_string(start) + "/" + std::to_string(start + h * w) + "/" +
                                std::to_string(h) + "/" + std::to_string(w) + "/" +
                                std::to_string(int64_t(std::max(h, w)) - int64_t(h * w)) + "/" + identity + ";",
                            h,
                            w});
    }
    std::string media_identity(size_t cursor = SIZE_MAX) const {
        return media_id(cursor);
    }
    size_t safe_boundary(size_t row) const {
        for (const auto& seg : segments) {
            if (row > seg.start && row < seg.end) {
                return seg.start;
            }
        }
        return row;
    }
    enum class Snapshot {
        skip,
        periodic,
        final
    };
    static Snapshot snapshot_at(size_t position, size_t target, size_t total, size_t final_safe) {
        if (position < ks::minimum_snapshot_tokens) {
            return Snapshot::skip;
        }
        if (position == final_safe) {
            return Snapshot::final;
        }
        // The held-back head token counts towards the remaining prompt.
        return target < total && total - target >= 2048 ? Snapshot::periodic : Snapshot::skip;
    }
    bool writer_ready(Snapshot kind) {
        if (!writer.valid()) {
            return true;
        }
        // Bound staging to one image without dropping the last safe snapshot.
        if (kind == Snapshot::final) {
            writer.wait();
            return true;
        }
        return writer.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
    }
    ~PrefixCache() {
        if (writer.valid()) {
            writer.wait();
        }
    }
    void save(Qwen4Session& session, const std::vector<uint32_t>& ids, const WriteLog& log, Snapshot kind) noexcept {
        if (kind == Snapshot::skip || !session.uses_metal_graph() || ids.empty() || (!memory && !log) ||
            session.prefill_position() != ids.size()) {
            return;
        }
        bool write = bool(log);
        try {
            const auto media = media_id(ids.size());
            if (media == "partial") {
                return;
            }
            write = log && writer_ready(kind) && log->bytes < write_budget;
            if (log && !write) {
                ++log->skipped;
            }
            if (!write && !memory) {
                return;
            }
            const auto budget = std::min(image_limit, write ? std::max(memory, quota) : memory);
            if (budget <= ids.size() * sizeof(uint32_t)) {
                if (write) {
                    ++log->skipped;
                }
                return;
            }
            auto blocks = session.checkpoint(budget - ids.size() * sizeof(uint32_t));
            if (!blocks) {
                if (write) {
                    if (blocks.error().code == ErrorCode::resource_limit) {
                        ++log->skipped;
                    } else {
                        ++log->failed;
                    }
                }
                return;
            }
            auto image = std::make_shared<Entry>();
            image->ids = ids;
            image->media = media + feature_hashes.substr(0, hash_bytes(ids.size()));
            image->blocks = std::move(*blocks);
            image->bytes = ids.size() * 4;
            for (const auto& block : image->blocks) {
                image->bytes += block.data.size();
            }
            if (!media.empty()) {
                expect(matches_plan(*image));
            }
            remember(image);
            if (write && image->bytes <= quota && image->bytes <= image_limit) {
                writer = std::async(std::launch::async, [this, image, owner = log]() mutable {
                    auto active = std::move(owner);
                    try {
                        publish(*image, *active);
                    }
                    catch (...) { /* optional cache */
                    }
                });
            } else if (write) {
                ++log->skipped;
            }
        }
        catch (...) {
            if (write) {
                ++log->failed;
            }
        }
    }

    // A snapshot stops at P-1 at the latest: the last prompt token must still
    // produce fresh logits. The live cursor may instead have a stored greedy result.
    // Own the selected image without holding the shared or disk lock.
    struct Lease {
        std::unique_ptr<RestoreCharge> charge;
        Image image;
        std::string source;
        size_t position;
        size_t bytes() const {
            return image ? image->bytes : 0;
        }
    };
    Lease pin(std::span<const uint32_t> prompt, size_t floor) {
        Timer timer{metrics.pin_ms};
        auto charge = std::make_unique<RestoreCharge>();
        Image shared;
        try {
            shared = shared_match(prompt, floor, charge.get());
        }
        catch (const std::exception&) {
            shared.reset();
        }
        const auto found = shared ? shared->ids.size() : floor;
        if (enabled() && found + 1 < prompt.size()) {
            try {
                Lock lock(root);
                const auto retained = shared ? shared->bytes : 0;
                // On a failed load rescan below that position. This keeps memory
                // independent of directory size without losing shorter fallbacks.
                auto ceiling = prompt.size();
                while (lock.fd >= 0 && ceiling > found + 1) {
                    std::optional<Candidate> best;
                    for (const auto& item : std::filesystem::directory_iterator(root)) {
                        const auto file = cache_file(item.path(), false);
                        if (!file) {
                            continue;
                        }
                        try {
                            inspect(*file, prompt.first(ceiling), found, *charge, retained, best);
                        }
                        catch (const Failure& error) {
                            if (error.error.code == ErrorCode::invalid_format) {
                                ::unlink(file->path.c_str());
                            }
                        }
                        catch (const std::ios_base::failure&) {
                            // Transient read failures do not establish corruption.
                        }
                    }
                    if (!best) {
                        break;
                    }
                    ceiling = best->position;
                    try {
                        const auto offset = uint64_t(best->offset);
                        expect(offset <= best->file.bytes);
                        const auto bytes = best->file.bytes - offset + 4 * best->position;
                        if (!charge->reserve(retained + best->staging + bytes)) {
                            continue;
                        }
                        const auto image = load(*best, prompt);
                        expect(matches_plan(*image));
                        remember_time(best->file.path);
                        best.reset();
                        shared.reset();
                        charge->reserve(image->bytes);
                        return {std::move(charge), image, "ssd", image->ids.size()};
                    }
                    catch (const Failure& error) {
                        if (error.error.code == ErrorCode::invalid_format) {
                            ::unlink(best->file.path.c_str());
                        }
                    }
                    catch (const std::ios_base::failure&) {
                        // Try a shorter snapshot without discarding this one.
                    }
                }
            }
            catch (const std::filesystem::filesystem_error&) {
            }
            catch (const std::bad_alloc&) {
            }
        }
        if (shared) {
            charge->reserve(shared->bytes);
            return {std::move(charge), shared, "ram", shared->ids.size()};
        }
        return {nullptr, nullptr, floor ? "live" : "cold", floor};
    }
    // Layout rejection leaves the session untouched. Reconsider only snapshots
    // strictly between its validated live cursor and the rejected position.
    Lease retry(std::span<const uint32_t> prompt, size_t rejected, size_t live) {
        require(live < rejected && rejected <= prompt.size(), ErrorCode::invalid_format, "Invalid prefix retry");
        return pin(prompt.first(rejected), live);
    }
    // A lease outlives the lookup lock. The same key can already hold a replacement.
    void discard(const Lease& lease) const {
        if (!lease.image) {
            return;
        }
        const auto& image = *lease.image;
        if (lease.source == "ram") {
            auto& m = runtime::memory;
            runtime::WorkerMemory::Lease lock(m, 1);
            for (auto& r : m.data->entries) {
                if (r.bytes && std::string_view(r.manifest, 64) == image.checksum) {
                    std::atomic_ref(r.bytes).store(0, std::memory_order_release);
                }
            }
        } else if (lease.source == "ssd") {
            const auto key = image_key(std::as_bytes(std::span(image.ids)), image.media);
            const auto file = root / (identity + "-" + key + ".ksp");
            Lock lock(root);
            if (lock.fd < 0) {
                return;
            }
            std::ifstream in(file, std::ios::binary);
            std::string checksum(64, 0);
            if (in.seekg(8).read(checksum.data(), 64) && checksum == image.checksum) {
                ::unlink(file.c_str());
            }
        }
    }
    std::string resume(Qwen4Session& session, const Lease& lease, std::vector<uint32_t>& committed) {
        if (const auto& image = lease.image) {
            committed.reserve(image->ids.size());
            auto restored = [&] {
                // Host publication and hit accounting may block on the RAM ring.
                runtime::DeviceTurn turn;
                Timer timer{metrics.upload_ms};
                return session.restore(image->ids, image->blocks);
            }();
            if (!restored) {
                if (restored.error().code == ErrorCode::invalid_format) {
                    return "invalid";
                }
                fail_owned(std::move(restored).error());
            }
            committed = image->ids;
            feature_hashes = image->media.substr(image->media.size() - hash_bytes(committed.size()));
            if (lease.source == "ssd") {
                remember(image);
            } else {
                runtime::WorkerMemory::Lease lock(runtime::memory, 1);
                ++runtime::memory.data->hits;
            }
            return lease.source;
        }
        if (lease.source == "live") {
            return "live";
        }
        runtime::DeviceTurn turn;
        if (auto reset = session.reset(); !reset) {
            fail_owned(std::move(reset).error());
        }
        committed.clear();
        return "cold";
    }
};
} // namespace engine::cli
