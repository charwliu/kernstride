#include <boost/asio.hpp>
#include <boost/beast/core/flat_buffer.hpp>
#include <boost/beast/http.hpp>
#include <charconv>
#include <cmath>
#include <condition_variable>
#include <crt_externs.h>
#include <deque>
#include <mutex>
#include <poll.h>
#include <semaphore>
#include <signal.h>
#include <spawn.h>
#include <sys/file.h>
#include <sys/ioctl.h>
#include <sys/wait.h>
#include <thread>

#include "../../src/runtime/worker_memory.hpp"

#include "admission.hpp"
#include "cache_name.hpp"
#include "control_socket.hpp"
#include "kernstride/json.hpp"
#include "media_endpoints.hpp"
#include "model.hpp"
#include "native.hpp"
#include "response_write.hpp"
#include "video_plan.hpp"
namespace ks {
namespace net = boost::asio;
namespace http = boost::beast::http;
using Socket = net::ip::tcp::socket;
using Local = net::local::stream_protocol;
namespace {
    uint64_t registration_count(const V& value) {
        check(value.is_uint64() || (value.is_int64() && value.as_int64() >= 0), "count");
        return value.to_number<uint64_t>();
    }

    S registration_text(const V& value) {
        const auto& text = value.as_string();
        check(!text.empty() && text.find('\0') == j::string::npos, "text");
        return S(text);
    }

    void validate_descriptor(const O& entry, bool gguf) {
        const auto& desc = entry.at("descriptor").as_object();
        constexpr engine::Qwen4MoeConfig config{};
        check(desc.at("architecture") == "qwen4exp" && registration_count(desc.at("context")) == config.context &&
                  registration_count(desc.at("layers")) == config.layers &&
                  registration_count(desc.at("hidden")) == config.hidden &&
                  registration_count(desc.at("vocabulary")) == config.vocab &&
                  registration_count(entry.at("context")) <= 131072 && matches_descriptor(entry, desc),
              "descriptor");
        const auto bits = registration_count(desc.at("bits"));
        const auto group = registration_count(desc.at("group_size"));
        const bool affine = !gguf && bits != 16;
        check(desc.at("mtp").is_bool() && desc.at("metal_graph").as_bool() == affine &&
                  desc.at("dflash2_backend").as_bool() == affine,
              "capabilities");
        if (gguf) {
            check(!bits && !group && !desc.at("mtp").as_bool(), "GGUF");
        } else {
            check(desc.at("format") == "sharded-safetensors", "format");
            check(affine ? (bits == 4 || bits == 5 || bits == 6 || bits == 8) &&
                               (group == 32 || group == 64 || group == 128)
                         : group == 0,
                  "quantization");
        }
    }

    void validate_manifest(const O& manifest, const P& path, bool gguf) {
        const auto& files = manifest.at("files").as_array();
        const auto& draft = manifest.at("draft").as_array();
        const auto& root = manifest.at("draft_root");
        check(draft.empty() ? root == "" : P(registration_text(root)).is_absolute(), "draft root");
        check(!files.empty(), "files");
        auto present = [&](const char* name, bool allow_empty = false) {
            return std::ranges::any_of(files, [&](const V& row) {
                return row.at(0) == name && (allow_empty || registration_count(row.at(1)) > 0);
            });
        };
        const auto dirs = engine::cli::artifact_directories(present("model_index.json", true));
        bool shard = false;
        for (const auto* list : {&files, &draft}) {
            S previous;
            for (const auto& file : *list) {
                const auto& row = file.as_array();
                check(row.size() == 3, "artifact");
                const auto name = registration_text(row[0]);
                const P relative(name);
                check(previous < name && relative.is_relative() && relative.lexically_normal().string() == name &&
                          name != "." && name != ".." && relative.has_filename(),
                      "artifact name");
                previous = name;
                const auto bytes = registration_count(row[1]);
                const auto& hash = row[2].as_string();
                check(hash.size() == 64 && hash.find_first_not_of("0123456789abcdef") == j::string::npos, "digest");
                if (gguf) {
                    check(files.size() == 1 && draft.empty() && relative == path.filename() && bytes, "GGUF file");
                } else {
                    const auto dir = relative.parent_path().string();
                    check(std::ranges::find(dirs, dir) != dirs.end() && (dir == "dflash2") == (list == &draft) &&
                              engine::cli::is_model_artifact(relative),
                          "artifact path");
                    shard |= dir.empty() && relative.extension() == ".safetensors" && bytes;
                }
            }
        }
        if (!gguf) {
            check(shard && present("config.json") && present("model.safetensors.index.json"), "weights");
            check(present("tiktoken.model", true) ? present("tiktoken.model") && present("tokenizer_config.json")
                                                  : present("tokenizer-compat/tokenizer.json"),
                  "tokenizer");
        }
    }

} // namespace

bool valid_registration(const O& entry) {
    try {
        registration_count(entry.at("created"));
        const auto& revision = entry.at("revision").as_string();
        check(revision.size() == 36 && revision.starts_with("rev_") &&
                  revision.find_first_not_of("0123456789abcdef", 4) == j::string::npos,
              "revision");
        const P path(registration_text(entry.at("path")));
        check(path.is_absolute(), "path");
        const bool gguf = entry.at("descriptor").at("format") == "gguf-v3";
        validate_descriptor(entry, gguf);
        validate_manifest(entry.at("manifest").as_object(), path, gguf);
        return true;
    }
    catch (const std::exception&) {
        return false;
    }
}

namespace {
    void validate_http_registration(const O& entry) {
        if (!valid_registration(entry)) {
            throw Error("invalid model registration", 503, "invalid_registration");
        }
    }

    // Check the snapshot before capability selection can misreport a missing model as bad media input.
    O registration_for_load(const S& name) {
        auto entry = registered_model(name);
        validate_http_registration(entry);
        const P path = field(entry, "path");
        std::error_code ec;
        const bool present = entry.at("bits") == "GGUF"
                                 ? fs::is_regular_file(path, ec)
                                 : fs::is_regular_file(path / "config.json", ec) &&
                                       fs::is_regular_file(path / "model.safetensors.index.json", ec);
        if (!present) {
            throw Error("model snapshot unavailable", 503, "invalid_registration");
        }
        if (!canonical_checkpoint(path)) {
            throw Error("registered checkpoint changed", 503, "invalid_registration");
        }
        return entry;
    }

    static_assert(std::atomic<bool>::is_always_lock_free);
    std::atomic<bool> stopping = false;
    auto shutdown_deadline() {
        static const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        return end;
    }
    void check_drain(AdmissionClock::time_point now = AdmissionClock::now()) {
        if (stopping && now >= shutdown_deadline()) {
            throw Error("shutdown", 503, "shutdown");
        }
    }
    void check_accepting() {
        if (stopping) {
            throw Error("shutdown", 503, "shutdown");
        }
    }
    void send_response(int fd, std::string_view data) {
        write_response(fd, data, [] {
            if (stopping && AdmissionClock::now() >= shutdown_deadline()) {
                throw ResponseClosed{};
            }
        });
    }
    void check_text_deadline(AdmissionClock::time_point end) {
        if (AdmissionClock::now() >= end) throw Error("session service timeout", 504, "service_timeout");
    }
    struct Child {
        const char* failure_code = "execution_aborted";
        AdmissionClock::time_point deadline = AdmissionClock::time_point::max();
        AdmissionClock::time_point worker_deadline = AdmissionClock::time_point::max();
        std::function<bool()> cancelled;
        // Abnormal termination bypasses graceful EOF shutdown. Preserve a
        // more specific protocol or resource diagnostic unless overridden.
        void abort_worker(const char* code = nullptr) {
            if (code) failure_code = code;
            if (pid > 0) {
                kill(pid, SIGKILL);
                wait_for_exit();
            }
            close();
        }
        template <class Deliver>
        void deliver_response(Deliver deliver) {
            try {
                deliver();
            }
            catch (const Error& e) {
                // Encoding probes can interrupt a response outside worker I/O.
                if (e.code == "service_timeout") abort_worker("service_timeout");
                if (e.status == 499 || e.code == "shutdown") abort_worker("cancelled");
                throw;
            }
            catch (const ResponseClosed&) {
                // The consumer disappeared while writing HTTP, outside worker I/O.
                abort_worker("cancelled");
                throw;
            }
        }
        void check_cancelled() const {
            if (cancelled && cancelled()) throw Error("cancelled", 499, "cancelled");
            check_drain();
        }
        void check_service(bool can_drop = false) {
            // HTTP probes throw on disconnect or shutdown. Embedded probes
            // signal cancellation by returning true. Both must abort blocked I/O.
            try {
                check_cancelled();
            }
            catch (const Error& e) {
                // The embedded epoch probe reports a session reset as 409.
                if ((e.status == 499 && !can_drop) || e.status == 409 || e.code == "shutdown") {
                    abort_worker("cancelled");
                }
                throw;
            }
            const auto now = AdmissionClock::now();
            if (worker_deadline < deadline && now >= worker_deadline) {
                abort_worker("worker_timeout");
                throw Error("media worker timeout", 503, failure_code);
            }
            if (now >= deadline) {
                abort_worker("service_timeout");
                throw Error("session service timeout", 504, "service_timeout");
            }
        }
        int fd = -1;
        pid_t pid = -1;
        S pending;
        bool awaiting_command = false;
        int slot = -1;
        // A worker may report an explicit failure before closing its transport.
        void check_device_denial() {
            if (slot < 0) {
                return;
            }
            auto& memory = engine::runtime::memory;
            if (memory.data->workers[slot].denial()) {
                failure_code = "device_memory_limit";
                throw Error("device memory budget", 503, failure_code);
            }
        }
        // Called only by the transport owner, or under the admission lock while idle.
        bool reap_exited() {
            if (pid <= 0) {
                return false;
            }
            pid_t result;
            do {
                result = waitpid(pid, nullptr, WNOHANG);
            }
            while (result < 0 && errno == EINTR);
            if (result != pid && !(result < 0 && errno == ECHILD)) {
                return false;
            }
            pid = -1;
            close();
            return true;
        }
        ~Child() {
            close();
        }
        void close() {
            if (fd >= 0) {
                ::close(fd);
            }
            fd = -1;
            pending.clear();
            awaiting_command = false;
            if (pid <= 0) {
                return;
            }
            for (int i = 0; i < 600; i++) {
                auto r = waitpid(pid, nullptr, WNOHANG);
                if (r == pid || (r < 0 && errno == ECHILD)) {
                    pid = -1;
                    return;
                }
                usleep(10000);
            }
            kill(pid, SIGKILL);
            wait_for_exit();
        }
        void wait_for_exit() {
            while (waitpid(pid, nullptr, 0) < 0 && errno == EINTR) {}
            pid = -1;
        }
        void start(std::vector<S> args, std::map<S, S> vars = {}, const S& executable = opt.exe) {
            args.insert(args.begin(), executable);
            std::vector<S> envs;
            for (char** p = *_NSGetEnviron(); *p; ++p) {
                if (!std::string_view(*p).starts_with("KS_WORKER_")) {
                    envs.emplace_back(*p);
                }
            }
            for (auto& [k, v] : vars) {
                envs.push_back("KS_WORKER_" + k + "=" + v);
            }
            auto argv = [](auto& v) {
                std::vector<char*> a;
                for (auto& x : v) {
                    a.push_back(x.data());
                }
                a.push_back(nullptr);
                return a;
            };
            auto a = argv(args), e = argv(envs);
            int f[2];
            check(!socketpair(AF_UNIX, SOCK_STREAM, 0, f), "socketpair", 503);
            int no_pipe = 1;
            setsockopt(f[0], SOL_SOCKET, SO_NOSIGPIPE, &no_pipe, sizeof no_pipe);
            posix_spawn_file_actions_t act;
            posix_spawn_file_actions_init(&act);
            posix_spawn_file_actions_adddup2(&act, f[1], 0);
            posix_spawn_file_actions_adddup2(&act, f[1], 1);
            posix_spawn_file_actions_addinherit_np(&act, 2);
            if (vars.contains("SHARED")) {
                slot = std::stoi(vars.at("SLOT"));
                auto& shared = engine::runtime::memory;
                posix_spawn_file_actions_addinherit_np(&act, shared.fd);
            }
            if (vars.contains("LOCK")) {
                posix_spawn_file_actions_addinherit_np(&act, engine::runtime::memory.lock);
            }
            posix_spawnattr_t attr;
            posix_spawnattr_init(&attr);
            posix_spawnattr_setflags(&attr, POSIX_SPAWN_CLOEXEC_DEFAULT);
            pid_t child = -1;
            int err = posix_spawn(&child, executable.c_str(), &act, &attr, a.data(), e.data());
            posix_spawnattr_destroy(&attr);
            posix_spawn_file_actions_destroy(&act);
            ::close(f[1]);
            fd = f[0];
            check(!err, "worker unavailable", 503);
            pid = child;
        }
        void send(S s, const std::atomic<bool>* cancel = nullptr, bool initial_begin = false) {
            if (awaiting_command) {
                // Catch unsolicited bytes that arrived before the next command.
                require_quiet();
            }
            s += '\n';
            // Darwin can block large AF_UNIX writes even with MSG_DONTWAIT.
            // Only the parent endpoint changes mode. Reads already poll first.
            int nonblocking = 1;
            check(ioctl(fd, FIONBIO, &nonblocking) == 0, "worker send", 503);
            auto idle = AdmissionClock::now() + std::chrono::minutes(10);
            for (size_t i = 0; i < s.size();) {
                check_service(initial_begin && i == 0);
                if (cancel && *cancel) {
                    throw Error("cancelled", 499, "cancelled");
                }
                const auto now = AdmissionClock::now();
                if (now >= idle) {
                    abort_worker("worker_timeout");
                    throw Error("worker timeout", 503, failure_code);
                }
                auto n = ::send(fd, s.data() + i, s.size() - i, MSG_DONTWAIT);
                if (n < 0 && errno == EINTR) {
                    continue;
                }
                if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
                    pollfd p{fd, POLLOUT, 0};
                    auto left = std::chrono::ceil<std::chrono::milliseconds>(std::min(deadline, idle) - now);
                    auto rc = poll(&p, 1, int(std::clamp<int64_t>(left.count(), 0, 100)));
                    check(rc >= 0 || errno == EINTR, "worker send", 503);
                    continue;
                }
                if (n <= 0) {
                    failure_code = "worker_write";
                    throw Error("worker write", 503, failure_code);
                }
                awaiting_command = false;
                i += n;
                idle = AdmissionClock::now() + std::chrono::minutes(10);
            }
        }
        [[noreturn]] void worker_read_failed() {
            check_device_denial();
            failure_code = "worker_exit";
            throw Error("worker read", 503, failure_code);
        }
        S line(int ms = 600000, const std::atomic<bool>* cancel = nullptr) {
            using Clock = std::chrono::steady_clock;
            auto until = std::min({deadline, worker_deadline, Clock::now() + std::chrono::milliseconds(ms)});
            constexpr size_t limit = 1 << 20; // Payload bytes, excluding LF.
            size_t scanned = 0;
            while (true) {
                check_service();
                if (cancel && *cancel) {
                    throw Error("cancelled", 499);
                }
                auto end = pending.find('\n', scanned);
                require_reply((end == S::npos ? pending.size() : end) <= limit);
                if (end != S::npos) {
                    auto s = pending.substr(0, end);
                    pending.erase(0, end + 1);
                    return s;
                }
                pollfd p{fd, POLLIN, 0};
                if (stopping) {
                    until = std::min(until, shutdown_deadline());
                }
                auto left = std::chrono::ceil<std::chrono::milliseconds>(until - Clock::now()).count();
                auto rc = poll(&p, 1, int(std::clamp<int64_t>(left, 0, 250)));
                const bool interrupted = rc < 0 && errno == EINTR;
                check_service();
                if (interrupted) {
                    continue;
                }
                if (!rc && Clock::now() < until) {
                    continue;
                }
                if (rc <= 0) {
                    abort_worker("worker_timeout");
                    throw Error("worker timeout", 503, failure_code);
                }
                char b[8192];
                scanned = pending.size();
                auto n = ::read(fd, b, std::min(sizeof b, limit + 1 - scanned));
                if (n < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) {
                    continue;
                }
                if (n <= 0 && slot >= 0) {
                    worker_read_failed();
                }
                check(n > 0, "worker read", 503);
                pending.append(b, n);
            }
        }
        // A one-shot media worker must both close its reply stream and exit.
        // EOF alone is insufficient (the worker can shut down its write side).
        void finish_media(int expected) {
            require_reply(pid > 0 && pending.empty());
            worker_deadline = std::min(worker_deadline, AdmissionClock::now() + std::chrono::seconds(6));
            for (;;) {
                check_service();
                int status = 0;
                const auto result = waitpid(pid, &status, WNOHANG);
                if (result < 0 && errno == EINTR) {
                    continue;
                }
                if (result == pid || (result < 0 && errno == ECHILD)) {
                    pid = -1;
                }
                require_reply(result >= 0);
                char extra;
                ssize_t n;
                do {
                    n = recv(fd, &extra, 1, MSG_DONTWAIT);
                }
                while (n < 0 && errno == EINTR);
                if (result > 0) {
                    check_service();
                    require_reply(n == 0 && WIFEXITED(status) && WEXITSTATUS(status) == expected);
                    return;
                }
                require_reply(n == 0 || (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)));
                usleep(2000);
            }
        }
        void require_reply(bool valid) {
            if (!valid) {
                failure_code = "invalid_worker_reply";
                throw Error("invalid worker reply", 503, failure_code);
            }
        }
        uint64_t reply_count(const V& value) {
            require_reply(value.is_uint64() || (value.is_int64() && value.as_int64() >= 0));
            return value.to_number<uint64_t>();
        }
        enum class ReplyPhase { startup, request };
        V receive(ReplyPhase phase = ReplyPhase::request) {
            return parse_reply(line(), phase);
        }
        V parse_reply(const S& raw, ReplyPhase phase) {
            boost::system::error_code ec;
            auto v = j::parse(raw, ec);
            // Only containers can hide duplicate keys during Boost.JSON parsing.
            require_reply(!ec);
            if (v.is_object() || v.is_array()) {
                auto parsed = engine::json::parse(raw);
                require_reply(bool(parsed));
                if (v.is_object() && v.as_object().contains("restore_ms")) {
                    // A negative duration can underflow to zero during binary64 conversion.
                    const auto& duration = v.at("restore_ms");
                    const auto* exact = parsed->find("restore_ms");
                    const auto* number = exact ? std::get_if<engine::json::Number>(&exact->data) : nullptr;
                    require_reply(number && decimal_order(number->text, 0) >= 0 && duration.is_number() &&
                                  std::isfinite(duration.to_number<double>()));
                }
            }
            if (v.is_object() && v.as_object().contains("worker_failure")) {
                require_reply(v.as_object().size() == 1 && v.at("worker_failure") == true);
                check_device_denial();
                // Before ready the worker reports initialization failure with false.
                require_reply(phase == ReplyPhase::request);
                failure_code = "worker_execution_failed";
                throw Error("worker execution failed", 503, failure_code);
            }
            return v;
        }
        void require_quiet() {
            require_reply(pending.empty());
            char extra;
            ssize_t n;
            do {
                n = recv(fd, &extra, 1, MSG_DONTWAIT | MSG_PEEK);
            } while (n < 0 && errno == EINTR);
            if (n == 0 || (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK)) {
                worker_read_failed();
            }
            require_reply(n < 0); // Even a partial extra line belongs to no request.
        }
        void await_command() {
            require_quiet();
            awaiting_command = true;
        }
        A resolve_media(Media& media, const S& scope, const A* missing = nullptr) {
            try {
                return media.resolve(scope, missing, {deadline, cancelled});
            }
            catch (const Error& e) {
                // The language worker is waiting for a command while the media
                // worker or the host verifies pixels. Record the same interruption.
                if (e.code == "service_timeout") abort_worker("service_timeout");
                if (e.status == 499 || e.status == 409 || e.code == "shutdown") abort_worker("cancelled");
                throw;
            }
        }
        void drop_prefix() {
            send("drop");
            const auto raw = line(1000);
            if (raw != "dropped") {
                // Only the bare acknowledgement succeeds. Decode explicit JSON
                // failures with the same device-denial precedence as generation.
                parse_reply(raw, ReplyPhase::request);
                require_reply(false);
            }
            await_command();
        }
        V generation_part(bool prefill) {
            auto part = receive();
            require_reply((part.is_string() && !part.as_string().empty()) || part.is_array() ||
                          (prefill && part.is_null()));
            if (part.is_null() || part.is_array()) await_command();
            return part;
        }
    };
    struct Lock {
        int fd = -1;
        explicit Lock(P path) {
            fs::create_directories(path);
            struct stat st{};
            check(!lstat(path.c_str(), &st) && S_ISDIR(st.st_mode) && st.st_uid == getuid() && !(st.st_mode & 077),
                  "cache permissions");
            fd = open((path / ".lock").c_str(), O_WRONLY | O_CREAT | O_NOFOLLOW, 0600);
            check(fd >= 0, "cache lock", 503);
            try {
                for (;;) {
                    check_drain();
                    if (!flock(fd, LOCK_EX | LOCK_NB)) break;
                    if (errno == EINTR) continue;
                    check(errno == EWOULDBLOCK, "cache lock", 503);
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
                }
            }
            catch (...) {
                ::close(fd);
                throw;
            }
        }
        ~Lock() {
            ::close(fd);
        }
    };
    P cache() {
        return opt.home / "prefix-v1";
    }
    void clean(bool all) {
        Lock l(cache());
        std::regex match(R"(\.writing-\d+)");
        for (auto& f : fs::directory_iterator(cache())) {
            check_drain();
            const auto name = f.path().filename().string();
            if (std::regex_match(name, match) || (all && engine::cli::cache_filename(name))) {
                fs::remove(f);
            }
        }
    }
    // Format a whole line before writing so concurrent requests cannot mix fields.
    template <class... Fields>
    void diagnostic(const S& id, const Fields&... fields) noexcept try {
        std::ostringstream line;
        (line << ... << fields);
        std::fprintf(stderr, "%s request_id=%s\n", line.str().c_str(), id.c_str());
    }
    catch (...) {
        // Diagnostic allocation failures must not interrupt lease cleanup.
    }
#include "runtime.hpp"
    void pin_prefix(Runtime::Permit& permit, Request& r, const PreparedRequest& prepared, const Model& model) {
        auto& child = permit.begin();
        permit.greedy_request = r.temperature == 0;
        child.send(prepared.payload);
        const auto ready = child.receive();
        child.require_reply(ready.is_array() && ready.as_array().size() == 2 &&
                            child.reply_count(ready.at(0)) == uint64_t(prepared.tokens));
        const auto live = child.reply_count(ready.at(1));
        child.require_reply(!live || (r.media.jobs.empty() && permit.valid_live(live, prepared.tokens)));
        child.await_command();
        permit.live_floor = live;
        permit.visual = prepared.visual;
        const auto& scope = model.digest;
        if (r.media.jobs.empty()) {
            child.send("go");
        } else {
            const auto media_start = AdmissionClock::now();
            if (std::getenv("KS_VISION_AUDIT_DIR")) {
                std::fprintf(stderr, "audit media_begin\n");
            }
            auto patches = child.resolve_media(r.media, scope);
            if (std::getenv("KS_VISION_AUDIT_DIR")) {
                std::fprintf(stderr,
                             "audit media_ms=%.3f\n",
                             std::chrono::duration<double, std::milli>(AdmissionClock::now() - media_start).count());
                for (const auto& job : r.media.jobs) {
                    if (job.args.at(3) == "video") {
                        std::fprintf(stderr,
                                     "audit video times=%s slots=%s overlap=%d\n",
                                     serialize(job.plan.at(2)).c_str(),
                                     serialize(job.plan.at(4)).c_str(),
                                     int(job.plan.at(3).as_bool()));
                    }
                }
            }
            // Cold inputs acquire their verified patch digests during the first decode.
            // Keep the original scope and previously pinned digests for activate() to verify.
            for (size_t i = 0; i < permit.media.digests.size(); ++i) {
                auto& pinned = permit.media.digests[i];
                if (pinned.empty()) {
                    pinned = r.media.jobs.at(i).patches;
                }
            }
            check(patches.size() == permit.visual.size(), "visual group count", 503);
            for (size_t i = 0; i < patches.size(); ++i) {
                permit.visual[i].feature += str(patches[i]);
            }
            child.send(serialize(patches));
        }
        permit.pin(child.receive(), prepared.tokens);
    }
    V prepare_prefix(Runtime::Permit& permit, Request& r, const Model& model) {
        auto& child = permit.activate();
        const auto& scope = model.digest;
        auto prefix = child.receive();
        while (prefix.is_array()) {
            permit.pin(prefix, permit.slot.pinned_position, true);
            permit.activate();
            prefix = child.receive();
        }
        child.require_reply(prefix.is_object());
        if (auto* needed = prefix.as_object().if_contains("decode")) {
            child.require_reply(needed->is_array() && prefix.as_object().size() == 1);
            const auto& groups = permit.visual;
            const auto& indices = needed->as_array();
            child.require_reply(!indices.empty() && indices.size() <= groups.size());
            // Match the worker's first occurrence per feature in the unrestored suffix.
            // A later copy is invalid even when its earlier index was not requested.
            std::set<std::string_view> seen;
            size_t next = 0;
            for (const auto& index : indices) {
                const auto i = child.reply_count(index);
                child.require_reply(i >= next && i < groups.size() && groups[i].start >= permit.slot.pinned_position);
                for (; next < i; ++next) {
                    if (groups[next].start >= permit.slot.pinned_position) seen.insert(groups[next].feature);
                }
                child.require_reply(seen.insert(groups[i].feature).second);
                next = i + 1;
            }
            child.await_command();
            const auto media_start = AdmissionClock::now();
            child.resolve_media(r.media, scope, &needed->as_array());
            if (std::getenv("KS_VISION_AUDIT_DIR")) {
                std::fprintf(stderr,
                             "audit media_ms=%.3f\n",
                             std::chrono::duration<double, std::milli>(AdmissionClock::now() - media_start).count());
            }
            child.send("go");
            prefix = child.receive();
        }
        child.require_reply(prefix.is_object() && prefix.as_object().size() == 3 &&
                            get(prefix.as_object(), "source") == V(permit.slot.pinned_source) &&
                            child.reply_count(get(prefix.as_object(), "cached")) == permit.slot.pinned_position &&
                            get(prefix.as_object(), "restore_ms").is_number());
        return prefix;
    }
    // Never wait for worker exit on the HTTP or control socket accept path.
    std::jthread start_idle_reaper() {
        return std::jthread([](std::stop_token stop) {
            std::mutex mutex;
            std::condition_variable_any wake;
            std::unique_lock lock(mutex);
            while (!stop.stop_requested() && !stopping) {
                runtime.status(true);
                wake.wait_for(lock, stop, std::chrono::milliseconds(500), [] { return false; });
            }
        });
    }
    void stop(int) {
        stopping = 1;
    }
    void timeout(int fd, int seconds) {
        timeval tv{seconds, 0};
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
    }
    // Requests use an inactivity timeout. Replies have one absolute deadline,
    // even when the peer keeps sending fragments without completing the line.
    S management_line(Local::socket& socket, size_t limit, AdmissionClock::time_point deadline) {
        const bool request = deadline == AdmissionClock::time_point::max();
        auto end_time = request ? AdmissionClock::now() + std::chrono::seconds(30) : deadline;
        auto remaining = [&] {
            if (request) {
                check_drain();
            }
            auto left = end_time - AdmissionClock::now();
            check(left > AdmissionClock::duration::zero(),
                  request ? "management timeout" : "management response timeout");
            return std::chrono::ceil<std::chrono::milliseconds>(left);
        };
        S line;
        while (line.size() < limit) {
            auto wait = std::min(remaining(), std::chrono::milliseconds(100));
            pollfd p{socket.native_handle(), POLLIN, 0};
            int ready = poll(&p, 1, int(wait.count()));
            if (!ready || (ready < 0 && errno == EINTR)) {
                continue;
            }
            check(ready > 0, "management read");
            char data[4096];
            auto size = recv(p.fd, data, std::min(sizeof(data), limit - line.size()), MSG_DONTWAIT);
            if (size < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) {
                continue;
            }
            check(size > 0, "management read");
            std::string_view chunk(data, size);
            auto end = chunk.find('\n');
            line.append(chunk.substr(0, end));
            if (end != S::npos) {
                remaining();
                return line;
            }
            if (request) {
                end_time = AdmissionClock::now() + std::chrono::seconds(30);
            }
        }
        throw Error(request ? "management request too long" : "management response too long");
    }
    bool valid_management_request(const V& args) {
        if (!args.is_array() || args.as_array().size() != 2 || !args.at(0).is_string() || !args.at(1).is_string()) {
            return false;
        }
        const auto& op = args.at(0).as_string();
        const auto& name = args.at(1).as_string();
        if (op == "ps" || op == "runtime" || op == "clear") {
            return name.empty();
        }
        return (op == "load" || op == "stop" || op == "capabilities") && !name.empty() &&
               name.find('\0') == j::string::npos;
    }
    void manage(Local::socket s, MediaEndpoints& media, V a) {
        V result;
        try {
            auto op = str(a.at(0));
            if ((op == "load" || op == "stop") && media.registry.contains(str(a.at(1)))) {
                auto id = str(a.at(1));
                if (op == "load") {
                    media.load(id);
                    result = media.status();
                } else {
                    // Capture the acknowledgement under the model lock. A new request may reload it immediately.
                    auto stopped = media.stop(id);
                    result = media.status();
                    result.at(id) = std::move(stopped);
                }
            } else if (op == "load" || op == "capabilities") {
                auto model = Model::resolve(registration_for_load(str(a.at(1))));
                auto permit = runtime.admit(model);
                permit.begin();
                permit.healthy = true;
                result = model->entry;
                if (op == "capabilities") {
                    auto& m = model->entry;
                    result = capability_profile(m, model->digest, opt.mode, opt.kv, opt.rows, vision_artifacts_supported(m), opt.video);
                }
            } else if (op == "clear") {
                runtime.release({}, true);
            } else if (op == "stop") {
                auto name = str(a.at(1));
                check(!name.empty(), "model");
                runtime.release(name);
            } else if (op == "runtime") {
                result = runtime.report();
                result.as_object()["media_models"] = media.status();
            } else if (op == "ps") {
                result = runtime.status();
            } else {
                throw Error("invalid management request");
            }
        }
        catch (...) {
            result = O{{"error", "model not available"}};
        }
        send_response(s.native_handle(), serialize(result) + "\n");
    }
    bool local_host(std::string_view authority) {
        const auto colon = authority.find(':');
        const auto host = authority.substr(0, colon);
        if (host != "127.0.0.1" && !boost::beast::iequals(host, "localhost")) {
            return false;
        }
        if (colon == std::string_view::npos) {
            return true;
        }
        unsigned port = 0;
        const auto end = authority.data() + authority.size();
        auto [ptr, ec] = std::from_chars(authority.data() + colon + 1, end, port);
        return ec == std::errc{} && ptr == end && port > 0 && port <= 65535;
    }
    // Keep the 30 s inactivity timeout, but never block shutdown on an unfinished upload.
    void read_request(Socket& socket, boost::beast::flat_buffer& buffer,
                      http::request_parser<http::string_body>& parser, bool header) {
        parser.eager(!header);
        auto idle = AdmissionClock::now() + std::chrono::seconds(30);
        const char* field = header ? "headers" : "body";
        while (header ? !parser.is_header_done() : !parser.is_done()) {
            check_drain();
            if (buffer.size()) {
                boost::system::error_code ec;
                buffer.consume(parser.put(buffer.data(), ec));
                if (ec == http::error::body_limit) {
                    throw Error("body", 413);
                }
                if (!ec) {
                    continue;
                }
                check(ec == http::error::need_more, field);
            }
            pollfd p{socket.native_handle(), POLLIN, 0};
            check(AdmissionClock::now() < idle, field);
            int ready = poll(&p, 1, 100);
            if (ready < 0 && errno == EINTR) {
                continue;
            }
            check(ready >= 0, field);
            if (ready) {
                boost::system::error_code ec;
                auto n = socket.read_some(buffer.prepare(8192), ec);
                check(!ec && n, field);
                buffer.commit(n);
                idle = AdmissionClock::now() + std::chrono::seconds(30);
            }
        }
    }
    template <class F>
    auto probe_io(F operation) {
        for (;;) {
            auto result = operation();
            if (result >= 0 || errno != EINTR) return result;
            check_drain();
        }
    }
    // Preserve the cancellation status through worker cleanup, but never
    // attempt a second write to a peer already known to have disconnected.
    struct ClientDisconnected : Error {
        ClientDisconnected() : Error("disconnected", 499, "cancelled") {}
    };
    void check_client(int fd) {
        check_drain();
        pollfd p{fd, POLLIN, 0};
        auto ready = probe_io([&] { return poll(&p, 1, 0); });
        if (!ready) return;
        if (ready > 0 && !(p.revents & (POLLERR | POLLHUP | POLLNVAL))) {
            // A subsequent HTTP request may already be queued. Never consume its bytes.
            char byte;
            auto n = probe_io([&] { return recv(fd, &byte, 1, MSG_PEEK | MSG_DONTWAIT); });
            if (n > 0 || (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK))) return;
        }
        throw ClientDisconnected{};
    }
    S text_frame(const Output& output, const O& data, AdmissionClock::time_point deadline,
                 const std::function<void()>& connected = {}) {
        auto probe = [&] {
            if (connected) connected();
            if (!output.terminal) check_text_deadline(deadline);
        };
        auto frame = output.r.chat ? serialize_checked(data, probe, "data: ") + "\n\n" : MediaEndpoints::sse(data, probe);
        // Failure events and usage after a committed Chat finish_reason must still go out.
        if (!output.terminal) check_text_deadline(deadline);
        return frame;
    }
    void handle(Socket s, MediaEndpoints& media) {
        const auto request_id = uid("req_");
        const auto request_header = "X-Request-ID: " + request_id + "\r\n";
        timeout(s.native_handle(), 30);
        bool streaming = false, chat = false, media_stream = false;
        auto write = [&](const S& x) { send_response(s.native_handle(), x); };
        auto deadline = AdmissionClock::time_point::max();
        auto connected = [fd = s.native_handle()] { check_client(fd); };
        auto reply = [&](O data, int status = 200) {
            auto body = status == 200 ? serialize_checked(data, [&] {
                connected();
                check_text_deadline(deadline);
            }) : serialize(data);
            auto response = "HTTP/1.1 " + std::to_string(status) + (status == 200 ? " OK" : " Error") +
                            "\r\n" + request_header + "Connection: close\r\nContent-Type: application/json\r\nContent-Length: " +
                            std::to_string(body.size()) + "\r\n\r\n" + body;
            if (status == 200) check_text_deadline(deadline);
            write(response);
        };
        std::optional<Request> request;
        std::optional<Output> output;
        auto event = [&](O data) {
            if (streaming) {
                write(output ? text_frame(*output, data, deadline, connected) : MediaEndpoints::sse(data));
            }
        };
        auto fail = [&](const Error& e) {
            diagnostic(request_id, "request failed status=", e.status, " code=", e.code);
            O error{{"code", e.code},
                    {"type", e.status >= 500 ? "server_error" : "invalid_request_error"},
                    {"message", e.param},
                    {"param", e.param}};
            if (!streaming) {
                reply({{"error", error}}, e.status);
            } else if (media_stream) {
                event({{"type", "error"}, {"error", error}});
            } else if (output) {
                output->failed(std::move(error));
            }
        };
        try {
            boost::beast::flat_buffer buffer;
            http::request_parser<http::string_body> parser;
            // Pause at the header boundary. Beast otherwise rejects Content-Length
            // before we can check the host, credentials and route.
            parser.body_limit(boost::none);
            parser.header_limit(65536);
            read_request(s, buffer, parser, true);
            auto& req = parser.get();
            check(req.count(http::field::host) == 1 && local_host(req[http::field::host]) &&
                      !req.count(http::field::origin),
                  "host",
                  403);
            if (!opt.key.empty() && (req.count(http::field::authorization) != 1 ||
                                     sha(S(req[http::field::authorization])) != sha("Bearer " + opt.key))) {
                throw Error("API key", 401, "invalid_api_key");
            }
            auto check_upload_headers = [&] {
                check(req.count(http::field::content_type) <= 1, "Content-Type");
                const auto count = req.count(http::field::expect);
                check(!count || (count == 1 && boost::beast::iequals(req[http::field::expect], "100-continue")),
                      "Expect",
                      417);
                return count != 0;
            };
            S path(req.target());
            path = path.substr(0, path.find('?'));
            if (req.method() == http::verb::get) {
                const S prefix = "/v1/models/";
                const auto id =
                    path.starts_with(prefix) ? decode_model_id(std::string_view(path).substr(prefix.size())) : S{};
                check(!id.empty() || path == "/v1/models", "endpoint", 404);
                check(parser.content_length().value_or(0) <= requestBodyLimit, "body", 413);
                check_upload_headers();
                auto media_model = [&](const S& name) {
                    return O{{"object", "model"},
                             {"id", name},
                             {"owned_by", "kernstride"},
                             {"created", 0},
                             {"endpoints", media.endpoints(name)}};
                };
                auto text_model = [](const S& name, const O& entry) {
                    validate_http_registration(entry);
                    return O{{"object", "model"}, {"id", name}, {"owned_by", "kernstride"}, {"created", entry.at("created")}};
                };
                if (!id.empty()) {
                    if (media.registry.contains(id)) {
                        check(!has_registration(id), "duplicate model id", 409);
                        reply(media_model(id));
                    } else {
                        reply(text_model(id, registered_model(id)));
                    }
                    return;
                }
                A list;
                auto registry = models();
                for (const auto& name : media.names()) {
                    check(!registry.contains(name), "duplicate model id", 409);
                    list.emplace_back(media_model(name));
                }
                for (auto& [name, m] : registry) {
                    list.emplace_back(text_model(S(name), m.as_object()));
                }
                reply({{"object", "list"}, {"data", list}});
                return;
            }
            chat = path == "/v1/chat/completions";
            const bool video = opt.video && path == "/kernstride/v1/responses";
            const bool media_request = MediaEndpoints::matches(path);
            check(req.method() == http::verb::post &&
                      (media_request ? media.enabled(path) : (video || chat || path == "/v1/responses")),
                  "endpoint",
                  404);

            check(parser.content_length().value_or(0) <= requestBodyLimit, "body", 413);
            parser.body_limit(requestBodyLimit);
            // Finish route and header validation before inviting a client to upload its body.
            S target;
            if (!media_request) {
                constexpr auto session = "X-KernStride-Session";
                check(req.count(session) <= 1 && req[session].size() <= 128, session);
                target = req[session];
            }
            auto limit = [&](const char* key, unsigned maximum, unsigned fallback) {
                check(req.count(key) <= 1, key);
                return req.count(key) ? request_limit(req[key], maximum, key) : std::chrono::milliseconds(fallback);
            };
            auto wait = limit("X-KernStride-Queue-Ms", 120000, 120000);
            auto service = limit("X-KernStride-Service-Ms", 3600000, 0);
            check(!req.count(http::field::transfer_encoding) && parser.content_length().value_or(0) > 0, "body");
            const bool expect = check_upload_headers();
            S boundary;
            if (media_request && req.count(http::field::content_type)) {
                boundary = MediaEndpoints::upload_boundary(S(req[http::field::content_type]));
            }
            if (expect) {
                write("HTTP/1.1 100 Continue\r\n\r\n");
            }
            read_request(s, buffer, parser, false);
            connected();
            if (media_request) {
                auto input = media.parse_body(boundary, req.body(), connected);
                if (auto stream = input.if_contains("stream")) {
                    check(stream->is_bool(), "stream");
                    media_stream = stream->as_bool();
                }
                auto emit = [&](const S& frame) {
                    if (!streaming) {
                        write(
                            "HTTP/1.1 200 OK\r\n" + request_header +
                            "Content-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n" + frame);
                        streaming = true;
                    } else {
                        write(frame);
                    }
                };
                auto [mime, data] = media.handle(path, input, {connected, emit, wait, service, media_stream});
                if (media_stream) {
                    emit(data);
                    return;
                }
                write("HTTP/1.1 200 OK\r\n" + request_header + "Connection: close\r\nContent-Type: " + mime +
                      "\r\nContent-Length: " + std::to_string(data.size()) + "\r\n\r\n");
                write(data);
                return;
            }
            auto body = Request::parse_body(req.body(), "body", connected);
            std::shared_ptr<const Model> descriptor;
            auto resolve = [&](const S& name, const S& first_media) {
                // A failed vision probe cannot distinguish a damaged snapshot from a text-only model.
                descriptor = Model::resolve(registration_for_load(name), connected);
                return request_profile(descriptor->entry, first_media);
            };
            MediaControl probe;
            probe.cancelled = [&] {
                connected();
                return false;
            };
            auto& r = request.emplace(body, chat, video, image_grid::VisionProfile{}, probe, resolve);
            const auto& model = r.model;
            const auto prepared = descriptor->prepare(r, probe);
            for (unsigned attempt = 0;; ++attempt) {
                bool replayable = false;
                try {
                    connected();
                    auto permit = runtime.admit(descriptor,
                                                target.empty() ? S{} : sha(target),
                                                connected,
                                                r.media.workspace(),
                                                wait,
                                                request_id,
                                                deadline);
                    if (service.count()) {
                        deadline = std::min(deadline, permit.started + service);
                        permit.slot.child.deadline = deadline;
                    }
                    permit.slot.child.cancelled = [&] {
                        connected();
                        return false;
                    };
                    permit.media = r.media.pin(descriptor->digest);
                    connected();
                    pin_prefix(permit, r, prepared, *descriptor);
                    permit.slot.child.check_service(true);
                    replayable = r.temperature == 0 && r.media.jobs.empty() && opt.capture.empty() &&
                                 !std::getenv("KS_VISION_AUDIT");
                    auto& child = permit.slot.child;
                    const int tokens = prepared.tokens;
                    auto prefix = prepare_prefix(permit, r, *descriptor);
                    int cached = Output::cached_count(prefix, tokens);
                    diagnostic(request_id,
                               "prefix ",
                               field(prefix.as_object(), "source"),
                               " ",
                               cached,
                               " restore_ms ",
                               prefix.at("restore_ms"));
                    // Hold back SSE headers until prefill succeeds. No external calls or
                    // user-visible events have been issued before this boundary.
                    V part;
                    for (;;) {
                        part = permit.generation_part();
                        child.check_service();
                        if (!part.is_null()) {
                            break;
                        }
                        child.send("go");
                    }
                    replayable = false;
                    auto& out = output.emplace(Output{r, event, tokens, cached, &descriptor->tokenizer});
                    out.probe = [&child] { child.check_service(); };
                    child.check_service();
                    child.deliver_response([&] {
                        if (r.stream) {
                            write(
                                "HTTP/1.1 200 OK\r\n" + request_header +
                                "Content-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n");
                            streaming = true;
                        }
                        out.start();
                        while (true) {
                            child.check_service();
                            if (part.is_array()) {
                                auto response = out.finish_worker(part.as_array(), prepared.budget, permit.next);
                                diagnostic(request_id,
                                           model,
                                           " input ",
                                           tokens,
                                           " cached ",
                                           cached,
                                           " output ",
                                           part.at(0),
                                           " response_id=",
                                           out.id);
                                if (!streaming) {
                                    reply(response);
                                } else if (chat) {
                                    write("data: [DONE]\n\n");
                                }
                                break;
                            }
                            out.push(str(part));
                            part = permit.generation_part();
                        }
                    });
                    permit.healthy = true;
                    break;
                }
                catch (const Error& e) {
                    if (attempt || !replayable || streaming || e.status != 503 ||
                        std::string_view(e.what()) != "worker read" || stopping) {
                        throw;
                    }
                    if (!descriptor->unchanged([&] {
                            connected();
                            check_text_deadline(deadline);
                        })) throw;
                    diagnostic(request_id, "prefill recovery model=", descriptor->digest, " attempt=1");
                }
            }
        }
        catch (const ResponseClosed&) {
            return;
        }
        catch (const ClientDisconnected&) {
            diagnostic(request_id, "request disconnected status=499 code=cancelled");
        }
        catch (const Error& e) {
            fail(e);
        }
        catch (...) {
            fail(Error("Malformed request"));
        }
    }
} // namespace
void preview_released() {
    std::lock_guard lock(runtime.mutex);
    runtime.queue.released();
    runtime.changed.notify_all();
}
// The image and video workers emit different positional records. Validate the
// complete record before using any field to budget memory or render a prompt.
static bool valid_media_plan(const A& plan, const std::vector<S>& args) {
    auto integer = [](const V& v, int64_t min, int64_t max) {
        return v.is_int64() && v.as_int64() >= min && v.as_int64() <= max;
    };
    if (args.size() < 6 || plan.size() < 4 || !integer(plan[0], 1, 8192) || !integer(plan[1], 1, 8192) ||
        !plan[2].is_array()) {
        return false;
    }
    const auto w = plan[0].as_int64(), h = plan[1].as_int64();
    const auto& times = plan[2].as_array();
    if (w * h > 16777216 || std::max(w, h) > 64 * std::min(w, h) || times.empty() ||
        times.size() > MediaLimits::sampledFrames) {
        return false;
    }
    if (args[3] == "image") {
        const bool preview = args.back() == "statistics";
        if (plan.size() != (preview ? 5 : 4) || times.size() != 1 || !integer(times[0], 0, 0) ||
            !integer(plan[3], 0, 8)) {
            return false;
        }
        if (!preview) {
            return true;
        }
        const auto* stats = plan[4].if_array();
        const auto extent = std::min<int64_t>(1024, std::max(w, h));
        if (!stats || stats->size() != 5 || !integer(stats->front(), 1, extent * extent) ||
            !std::ranges::all_of(*stats, [&](const V& n) { return integer(n, 0, stats->front().as_int64()); })) {
            return false;
        }
        // image_statistics: strong edges imply contrast. Contrast and Laplacian
        // responses may overlap each other, but neither can occur on flat pixels.
        const auto nonflat = stats->front().as_int64() - stats->back().as_int64();
        const auto contrast = (*stats)[1].as_int64();
        return (*stats)[2].as_int64() <= contrast && contrast <= nonflat && (*stats)[3].as_int64() <= nonflat;
    }
    if (args[3] != "video" || args.size() < 7 || plan.size() != 12 || !plan[3].is_bool() ||
        !integer(plan[11], 1, 16777216 + 8192) ||
        (plan[9] != "sdr-v1" && plan[9] != "hdr-to-sdr-v1") || !plan[4].is_array() ||
        plan[4].as_array().size() != times.size() || !integer(plan[5], INT32_MIN, INT32_MAX) ||
        plan[5].as_int64() == 0 || !integer(plan[10], 1, 72000) || !plan[6].is_array() ||
        plan[6].as_array().size() != 6 ||
        !std::ranges::all_of(plan[6].as_array(),
                             [](const V& n) { return n.is_number() && std::isfinite(n.to_number<double>()); }) ||
        !integer(plan[7], 0, MediaLimits::videoDurationUs) || !integer(plan[8], 1, MediaLimits::videoDurationUs)) {
        return false;
    }
    // CGAffineTransform stores [a,b,c,d,tx,ty]. Translation cannot restore
    // a collapsed axis. Reflections and rotations are both valid.
    const auto& transform = plan[6].as_array();
    // Compare both rounded products directly. A fused multiply-subtract can
    // leave a nonzero residual even when the two columns are identical.
    const double ad = transform[0].to_number<double>() * transform[3].to_number<double>();
    const double bc = transform[1].to_number<double>() * transform[2].to_number<double>();
    if (ad == bc || !std::isfinite(ad - bc)) return false;
    const auto start = plan[7].as_int64(), end = plan[8].as_int64();
    const auto& frames = plan[4].as_array();
    const bool overlap = plan[3].as_bool();
    const auto samples = overlap ? (times.size() + 1) / 2 : times.size();
    const auto source = size_t(plan[10].as_int64());
    const auto max_groups = size_t(33554432 / (w * h));
    if (start >= end || samples != std::min(source, video_sample_limit(end - start)) ||
        args[4] != std::to_string(start) ||
        (args[5] != "-1" && args[5] != std::to_string(end)) ||
        (overlap && (samples != source || times.size() < 3 || times.size() % 2 == 0)) ||
        (times.size() + 1) / 2 > max_groups) {
        return false;
    }
    std::vector<int64_t> pts;
    for (size_t i = 0; i < times.size(); ++i) {
        if (!integer(times[i], start, end - 1) || !integer(frames[i], 0, 71999) ||
            (i && times[i].as_int64() < times[i - 1].as_int64())) {
            return false;
        }
        if (overlap && i && i % 2 == 0) {
            if (times[i] != times[i - 1] || frames[i] != frames[i - 1]) return false;
        } else {
            pts.push_back(times[i].as_int64());
        }
    }
    // Only an interval with all frames selected can use overlapping windows. Reapply the
    // worker's exact spacing and raster rules to the unexpanded timestamps.
    return samples < source || video_slots(pts, end - start, args[6] == "paired", max_groups).size() == times.size();
}
A media_plan(const std::vector<S>& args, const MediaControl& control, uint64_t device) {
    Child p;
    p.deadline = control.deadline;
    p.worker_deadline = AdmissionClock::now() + control.worker_timeout;
    p.cancelled = control.cancelled;
    p.check_service();
    S result;
    try {
        std::map<S, S> vars;
        if (device) {
            vars["MEDIA_DEVICE"] = std::to_string(device);
            // The media process uses its own reservation, not the language
            // worker's accounting slot. Only share the scheduling lock.
            if (engine::runtime::memory.lock >= 0)
                vars["LOCK"] = std::to_string(engine::runtime::memory.lock);
        }
        p.start(args, vars);
        result = p.line();
        p.finish_media(result == "media_device_limit" ? 3 : result == "media_limit" || result == "media_invalid" ? 2 : 0);
    }
    catch (const Error& e) {
        p.abort_worker();
        // A timeout or shutdown does not invalidate a verified raster.
        if (e.status == 503 && e.code != "shutdown" && e.code != "worker_timeout") {
            throw Error("media worker unavailable", 503, "media_worker_failed");
        }
        throw;
    }
    check_device_budget(result != "media_device_limit");
    check(result != "media_limit", "media size", 413);
    check(result != "media_invalid", "media decode");
    boost::system::error_code ec;
    auto plan = j::parse(result, ec);
    if (ec || !plan.is_array() || !valid_media_plan(plan.as_array(), args)) {
        throw Error("media worker reply", 503, "media_worker_failed");
    }
    return std::move(plan.as_array());
}
namespace {
    // Check signs and exact zero before binary64 conversion can erase a nonzero duration.
    // The CLI checks the complete report shape, types and finite values.
    void check_runtime_durations(const engine::json::Value& report, const S& error) {
        using Json = engine::json::Value;
        auto resource = [&](const Json& entry, bool language) {
            if (!std::holds_alternative<Json::Object>(entry.data)) return;
            for (std::string_view key : {"queue_ms", "memory_wait_ms", "execution_ms"}) {
                if (!language && key == "execution_ms") continue;
                const auto* value = entry.find(key);
                const auto* number = value ? std::get_if<engine::json::Number>(&value->data) : nullptr;
                if (!number) continue;
                const auto sign = decimal_order(number->text, 0);
                check(sign >= 0, error);
                if (key != "execution_ms" || !sign) continue;
                // Admission resets the timer. Unloading can retain the last duration,
                // and a replacement pin can fail after activation.
                auto text = [&](std::string_view field) -> std::string_view {
                    const auto* v = entry.find(field);
                    check(v && std::holds_alternative<S>(v->data), error);
                    return v->string();
                };
                const auto* busy = entry.find("busy");
                const auto failure = text("failure");
                check(busy && std::holds_alternative<bool>(busy->data) &&
                          (!busy->boolean() || text("phase") == "unloading") &&
                          !worker_startup(failure) && failure != "ready", error);
            }
        };
        if (!std::holds_alternative<Json::Object>(report.data)) return;
        if (auto sessions = report.find("sessions"); sessions && std::holds_alternative<Json::Array>(sessions->data)) {
            for (const auto& session : sessions->array()) resource(session, true);
        }
        if (auto media = report.find("media"); media && std::holds_alternative<Json::Object>(media->data)) {
            for (auto key : {"image", "speech"}) {
                if (auto entry = media->find(key)) resource(*entry, false);
            }
        }
    }

    bool valid_media_status(const O& models) {
        for (const auto& [id, value] : models) {
            const auto* entry = value.if_object();
            if (!valid_media_id(id) || !entry) {
                return false;
            }
            const auto* architecture = entry->if_contains("architecture");
            const auto* loaded = entry->if_contains("loaded");
            const auto* busy = entry->if_contains("busy");
            if (!architecture || !loaded || !loaded->is_bool() || !busy || !busy->is_bool()) {
                return false;
            }
            if (id == "apple-speech" ? *architecture != "system"
                                     : *architecture != "Qwen3-TTS" && *architecture != "Qwen-Image-2.1") {
                return false;
            }
        }
        return true;
    }

    bool valid_model_reply(const V& reply, const S& name, bool load) {
        if (reply.is_null()) {
            return !load; // Language stop has no payload.
        }
        const auto* object = reply.if_object();
        if (!object) {
            return false;
        }
        const auto* id = object->if_contains("id");
        if (id && id->is_string()) {
            // Language load returns the registration. A media model named "id" maps to an object.
            return load && *id == V(name) && (valid_alias(name) || engine::is_hub_model_id(name)) &&
                   !object->contains("error") && valid_registration(*object);
        }
        const auto* target = object->if_contains(name);
        // Only the stop target is captured under the model lock. Other entries can be loading.
        return target && valid_media_status(*object) && target->at("loaded").as_bool() == load &&
               (load || !target->at("busy").as_bool());
    }
} // namespace

V control(S op, S name) {
    net::io_context ctx;
    Local::socket s(ctx);
    const auto identity = ControlSocket::required();
    s.connect(Local::endpoint(opt.admin.string()));
    check(same_control_user(s.native_handle()), "KernStride control socket user mismatch");
    identity.verify();
    net::write(s, net::buffer(serialize(A{op, name}) + "\n"));
    // A runtime report or registration manifest can exceed the request limit.
    const auto timeout = (op == "ps" || op == "runtime") ? std::chrono::seconds(30) : std::chrono::hours(1);
    const auto line = management_line(s, engine::json::Limits{}.max_bytes + 1, AdmissionClock::now() + timeout);
    identity.verify();
    const S error = op == "ps" || op == "runtime" ? "invalid model status" : "invalid management response";
    {
        auto parsed = engine::json::parse(line);
        check(bool(parsed), error);
        if (op == "runtime") check_runtime_durations(*parsed, error);
    }
    boost::system::error_code ec;
    auto v = j::parse(line, ec);
    check(!ec, error);
    const auto* failure = v.is_object() ? v.as_object().if_contains("error") : nullptr;
    if (op == "load" || op == "stop") {
        // The media status map may contain a model literally named "error".
        check(!failure || failure->is_object(), "management");
        check(valid_model_reply(v, name, op == "load"), error);
        return v;
    }
    check(!failure, "management");
    if (op == "clear") {
        check(v.is_null(), error);
    } else if (op == "runtime") {
        check(v.is_object(), error);
        const auto& report = v.as_object();
        const auto sessions = report.if_contains("sessions");
        const auto media = report.if_contains("media");
        const auto models = report.if_contains("media_models");
        check(sessions && sessions->is_array() && sessions->as_array().size() <= max_language_sessions && media &&
                  media->is_object() && models && models->is_object() && valid_media_status(models->as_object()),
              error);
    }
    return v;
}
int serve() {
    umask(077);
    fs::create_directories(opt.home);
    struct stat st{};
    check(!lstat(opt.home.c_str(), &st) && S_ISDIR(st.st_mode) && st.st_uid == getuid() && !(st.st_mode & 022), "home");
    net::io_context ctx;
    net::ip::tcp::acceptor http(ctx, {net::ip::address_v4::loopback(), static_cast<unsigned short>(opt.port)});
    const Local::endpoint endpoint(opt.admin.string());
    if (fs::exists(fs::symlink_status(opt.admin))) {
        const auto previous = ControlSocket::required();
        // Reclaim a stale socket only when no listener accepts connections.
        Local::socket probe(ctx, Local());
        probe.native_non_blocking(true);
        check(::connect(probe.native_handle(), endpoint.data(), endpoint.size()) == -1 && errno == ECONNREFUSED,
              "KernStride control socket in use");
        previous.verify();
        check(unlink(opt.admin.c_str()) == 0, "Cannot remove stale control socket");
    }
    auto& shared = engine::runtime::memory;
    shared.create(opt.home.string(),
                  budget(),
                  opt.device_memory ? uint64_t(opt.device_memory) << 20 : budget(),
                  uint64_t(opt.ram) << 20,
                  uint64_t(opt.expert_mib) << 20);
    shared.slot = 8;
    MediaEndpoints media;
    for (size_t i = 0; i < runtime.slots.size(); ++i) {
        runtime.slots[i].index = i;
    }
    if (opt.disk) {
        clean(false);
    }
    Local::acceptor admin(ctx, endpoint);
    const auto bound = ControlSocket::required();
    signal(SIGTERM, stop);
    signal(SIGINT, stop);
    std::cerr << "KernStride http://" << opt.host << "/v1\n";
    net::thread_pool pool(8), admin_pool(1), queries(2);
    std::counting_semaphore<8> slots(8);
    auto reaper = start_idle_reaper();
    while (!stopping) {
        pollfd p[] = {{http.native_handle(), POLLIN, 0}, {admin.native_handle(), POLLIN, 0}};
        if (poll(p, 2, 500) > 0) {
            if (p[0].revents & POLLIN) {
                auto socket = http.accept();
                if (!slots.try_acquire()) {
                    const auto id = uid("req_");
                    diagnostic(id, "request failed status=429 code=queue_full");
                    const auto busy =
                        "HTTP/1.0 429 Busy\r\nX-Request-ID: " + id +
                        "\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n{\"error\":{\"code\":\"queue_full\",\"message\":\"queue full\",\"type\":\"server_error\",\"param\":null}}"s;
                    // The accept loop must never wait for a rejected client.
                    boost::system::error_code ec;
                    socket.non_blocking(true, ec);
                    if (!ec) {
                        socket.write_some(net::buffer(busy), ec);
                    }
                } else {
                    net::post(pool, [x = std::move(socket), &slots, &media]() mutable {
                        try {
                            handle(std::move(x), media);
                        }
                        catch (...) {
                        }
                        slots.release();
                    });
                }
            }
            if (p[1].revents & POLLIN) {
                auto s = admin.accept();
                if (!same_control_user(s.native_handle())) {
                    continue;
                }
                net::post(queries, [x = std::move(s), &media, &admin_pool]() mutable {
                    try {
                        timeout(x.native_handle(), 30);
                        boost::system::error_code ec;
                        auto args = j::parse(management_line(x, 65536, AdmissionClock::time_point::max()), ec);
                        if (ec || !valid_management_request(args)) {
                            send_response(x.native_handle(),
                                          serialize(O{{"error", "invalid management request"}}) + "\n");
                            return;
                        }
                        auto op = str(args.at(0));
                        if (op == "ps" || op == "runtime") {
                            manage(std::move(x), media, std::move(args));
                        } else {
                            net::post(admin_pool, [y = std::move(x), &media, a = std::move(args)]() mutable {
                                try {
                                    manage(std::move(y), media, std::move(a));
                                }
                                catch (...) {
                                }
                            });
                        }
                    }
                    catch (...) {
                    }
                });
            }
        }
    }
    (void)shutdown_deadline(); // Start the shared grace period even if no worker is polling yet.
    if (bound.matches()) {
        unlink(opt.admin.c_str());
    }
    reaper.request_stop();
    pool.join();
    queries.join();
    admin_pool.join();
    reaper.join();
    runtime.release();
    return 0;
}
} // namespace ks

#include "embedded.hpp"

namespace ks {
namespace {
    void reap_idle_speech(const SharedMemory::Lease* ledger) {
        using Speech = embedded::QwenSpeech;
        if (!runtime.media_busy[1] && Speech::resident && Speech::resident->worker.reap_exited()) {
            Speech::release_reservation(*ledger);
        }
    }
    bool evict_idle_speech(std::unique_lock<std::timed_mutex>& lock, std::optional<AdmissionQueue::Ticket> ticket) {
        using Speech = embedded::QwenSpeech;
        // All admission paths hold runtime.mutex.
        if (runtime.media_busy[1] || !Speech::resident) {
            return false;
        }
        Speech::evict(lock, ticket);
        return true;
    }
} // namespace
} // namespace ks
