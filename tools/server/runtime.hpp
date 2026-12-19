// Included after the private worker transport. Each slot owns one process and
// one writable history. Only the lease holder may access the transport.
#pragma once

using SharedMemory = engine::runtime::WorkerMemory;
auto& shared_memory = engine::runtime::memory;
void reap_idle_speech(const SharedMemory::Lease* ledger);
enum class Eviction {
    language,
    speech
};
bool evict_idle_speech(std::unique_lock<std::timed_mutex>& lock, std::optional<AdmissionQueue::Ticket> ticket = {});
struct Resident {
    size_t index = 0;
    uint64_t denied = 0;
    Child child{};
    std::shared_ptr<const Model> model{};
    bool busy = false;
    // A resident can die between admission and begin(). Its replacement may
    // be warming with no retry event. Accessed under the admission mutex.
    bool resident_on_admission = false;
    // A reset can race with startup before the lease is published. Keep the
    // slot exclusive until its owner unwinds, but never restore its target.
    bool discard_on_release = false;
    std::atomic<const char*> phase{"idle"};
    std::atomic<unsigned> retries{0};
    struct Retry {
        const char* stage = "";
        const char* reason = "";
    };
    std::atomic<Retry> retry{};
    S failure{}, target{};
    SharedMemory::Progress failed_command{};
    const char* failure_code = "";
    // Keep only scalar diagnostics after closing a failed worker.
    S identity{}, label{};
    uint64_t capacity = 0;
    uint64_t committed = 0, pinned_position = 0, pinned_bytes = 0;
    bool has_greedy_selection = false;
    S pinned_source{};
    double queue_ms = 0, memory_ms = 0, execution_ms = 0;
    uint64_t generation = 0;
    std::chrono::steady_clock::time_point last{};
    V idle_seconds() const {
        if (busy || !model) {
            return nullptr;
        }
        return std::max<int64_t>(
            0,
            std::chrono::ceil<std::chrono::seconds>(last + language_idle_timeout - std::chrono::steady_clock::now())
                .count());
    }
    void close(const SharedMemory::Lease* ledger = nullptr) {
        child.close();
        if (shared_memory.data) {
            std::optional<SharedMemory::Lease> acquired;
            if (!ledger) acquired.emplace(shared_memory, 0);
            auto& w = shared_memory.data->workers[index];
            denied = w.denial();
            w = {};
        }
        model.reset();
        target.clear();
        committed = 0;
        has_greedy_selection = false;
        phase = "idle";
        ++generation;
    }
    void open(const S& request_id) {
        retries = 0;
        retry.store({});
        for (;;) {
            try {
                open_once();
                return;
            }
            catch (const Error& e) {
                // No request payload has crossed the transport yet. Never
                // replay generation or retry model, budget or protocol errors.
                const std::string_view reason(e.what());
                const bool transient = e.status == 503 && (reason == "worker read" || reason == "worker unavailable" ||
                                                           reason == "worker timeout");
                if (!transient) throw;
                check_accepting();
                if (!model->unchanged([&] { child.check_service(); })) throw;
                check_accepting();
                if (retries >= 2) {
                    child.failure_code = "worker_recovery_exhausted";
                    throw Error("worker startup failed", 503, child.failure_code);
                }
                // A status query must not combine a previous spawn failure with a new warmup stage.
                const Retry event{phase.load(), reason == "worker read"      ? "worker_exit"
                                                : reason == "worker timeout" ? "worker_timeout"
                                                                             : "spawn"};
                retry.store(event);
                phase = "recovering";
                child.abort_worker();
                {
                    SharedMemory::Lease ledger(shared_memory, 0);
                    auto& w = shared_memory.data->workers[index];
                    w.current = 0;
                    w.record_denial(0);
                }
                auto delay = std::chrono::milliseconds(100 << retries.load());
                const auto until = std::min(child.deadline, std::chrono::steady_clock::now() + delay);
                for (;;) {
                    child.check_service();
                    check_accepting();
                    const auto now = std::chrono::steady_clock::now();
                    if (now >= until) break;
                    std::this_thread::sleep_until(std::min(until, now + std::chrono::milliseconds(20)));
                }
                // Count a retry only when entering the next startup attempt.
                ++retries;
                diagnostic(request_id,
                           "recovery model=",
                           model->digest,
                           " slot=",
                           index,
                           " stage=",
                           event.stage,
                           " reason=",
                           event.reason,
                           " attempt=",
                           retries.load(),
                           " delay_ms=",
                           delay.count());
            }
        }
    }
    void open_once() {
        auto& m = model->entry;
        auto root = field(m, "path");
        check(model->unchanged([&] { child.check_service(); }), "model changed", 503);
        if (child.pid > 0) {
            pid_t result;
            do {
                result = waitpid(child.pid, nullptr, WNOHANG);
            }
            while (result < 0 && errno == EINTR);
            if (!result) {
                return;
            }
            check(result == child.pid || errno == ECHILD, "worker status", 503);
            child.pid = -1;
            SharedMemory::Lease ledger(shared_memory, 0);
            auto& w = shared_memory.data->workers[index];
            w.planned = std::max(w.current, w.planned);
            w.current = 0;
            w.record_denial(0);
        }
        phase = child.fd >= 0 || retries ? "recovering" : "loading";
        child.close();
        std::map<S, S> vars{{"DRAFT", opt.mode},
                            {"KV", opt.kv},
                            {"ROWS", std::to_string(opt.rows)},
                            {"RAM", std::to_string(effective_ram_bytes() >> 20)},
                            {"RESTORE_BYTES", std::to_string(model->restore_budget)},
                            {"FEATURE_RAM", std::to_string(opt.features)}};
        {
            vars["SHARED"] = std::to_string(shared_memory.fd);
            vars["LOCK"] = std::to_string(shared_memory.lock);
            vars["SLOT"] = std::to_string(index);
            if (opt.compile_mib) {
                vars["COMPILE_MIB"] = std::to_string(opt.compile_mib);
            }
            if (auto cap = expert_rows(m)) {
                vars["PREFILL_ROWS"] = std::to_string(cap);
            }
            if (opt.expert_mib) {
                vars["EXPERT_SLOTS"] = std::to_string(expert_slots(m));
                if (opt.expert_pipeline) {
                    vars["EXPERT_PIPELINE"] = "1";
                }
                if (!opt.expert_pack.empty()) {
                    vars["PACK_DIR"] = opt.expert_pack.string();
                    vars["PACK_ID"] = sha(serialize(m.at("manifest")));
                }
            }
            if (opt.warmup) {
                vars["WARMUP"] = "1";
            }
            if (opt.overlap) {
                vars["OVERLAP"] = "1";
            }
            if (!opt.plans.empty()) {
                vars["PLANS"] = opt.plans.string();
            }
            if (!opt.capture.empty()) {
                vars["CAPTURE"] = opt.capture.string();
                vars["ROUND"] = std::to_string(opt.capture_round);
                vars["ENGINE"] = engine_identity();
                vars["PROFILE"] = sha(serialize(m.at("manifest")));
                A weights;
                for (auto& f : m.at("manifest").at("files").as_array()) {
                    if (str(f.at(0)).ends_with(".safetensors")) {
                        weights.emplace_back(O{{"filename", f.at(0)}, {"bytes", f.at(1)}, {"sha256", f.at(2)}});
                    }
                }
                vars["WEIGHTS"] = serialize(O{{"files", weights}});
            }

            A manifest{3,
                       getuid(),
                       opt.scope,
                       sha(opt.key),
                       m.at("context"),
                       opt.mode,
                       opt.rows,
                       opt.kv,
                       model->digest,
                       expert_rows(m),
                       engine_identity()};
            vars["ID"] = sha(serialize(manifest));
        }
        if (opt.disk) {
            vars["CACHE"] = cache();
            vars["DISK"] = std::to_string(opt.disk);
            vars["GLOBAL"] = std::to_string(opt.global);
            vars["WRITE_MIB"] = std::to_string(opt.write_mib);
            vars["FEATURE_DISK"] = std::to_string(opt.visual_disk);
        }
        check(hash_file(opt.exe, [&] { child.check_service(); }) == engine_identity(), "executable changed", 503);
        shared_memory.data->progress[index].store({});
        child.failure_code = "execution_aborted";
        child.start({"--resident-worker", root, serialize(m.at("context"))}, vars);
        phase = "warming";
        auto receive = [&] {
            auto reply = child.receive(Child::ReplyPhase::startup);
            if (reply == false) {
                child.check_device_denial();
                child.failure_code = "worker_initialization_failed";
                throw Error("worker initialization failed", 503, child.failure_code);
            }
            return reply;
        };
        auto message = receive();
        if (opt.compile_mib) {
            child.require_reply(message == "compiling");
            phase = "compiling";
            message = receive();
        }
        // Native sessions can lack a Metal graph. Draft sessions require one.
        if (opt.warmup && (opt.mode != "native" || message != "ready")) {
            const auto context = m.at("context").to_number<uint64_t>();
            // Only the worker knows whether the graph supports batched prefill.
            if (message == "prefill") {
                child.require_reply(context > warmup_reserve(opt.mode, opt.rows));
                phase = "warming_prefill";
                message = receive();
            }
            child.require_reply(message == "decode");
            phase = "warming_decode";
            message = receive();
            if (opt.mode != "native" && context >= minimum_verify_context) {
                child.require_reply(message == "verify");
                phase = "warming_verify";
                message = receive();
            }
        }
        child.require_reply(message == "ready");
        child.await_command();
        check(model->unchanged([&] { child.check_service(); }), "model changed", 503);
    }
};
struct Runtime {
    using Clock = std::chrono::steady_clock;
    std::timed_mutex mutex;
    std::condition_variable_any changed;

    // Only the initial wait is abandonable. Once enqueued, the owner must
    // reacquire this lock to retire its ticket and any outstanding reservation.
    auto admission_lock(Clock::time_point end, const std::function<void()>& validate) {
        std::unique_lock lock(mutex, std::defer_lock);
        while (!lock.try_lock_until(std::min(end, Clock::now() + std::chrono::milliseconds(20)))) {
            validate();
        }
        return lock;
    }
    std::array<Resident, max_language_sessions> slots;
    AdmissionQueue queue;
    bool draining = false, clearing_cache = false;
    bool media_busy[2]{};
    bool verifying_media[2]{};
    double media_queue_ms[2]{}, media_memory_ms[2]{};
    // Cleanup cannot be cancelled. Keep the slot busy and charged while yielding
    // the admission mutex. No thread may reuse it until both locks are held.
    void cleanup_ledger(std::unique_lock<std::timed_mutex>& lock, std::optional<SharedMemory::Lease>& ledger) {
        while (!ledger.emplace(shared_memory, 0, std::try_to_lock)) {
            changed.wait_for(lock, std::chrono::milliseconds(10));
        }
    }
    void reap_exited(const SharedMemory::Lease* ledger) {
        for (auto& slot : slots) {
            if (slot.model && !slot.busy && slot.child.reap_exited()) {
                slot.close(ledger);
                queue.released();
                changed.notify_all();
            }
        }
        reap_idle_speech(ledger);
    }
    bool unavailable(const S& digest, const S& target) const {
        if (digest == "@speech") {
            return media_busy[1] || verifying_media[1];
        }
        if (digest == "@image") {
            return media_busy[0] || verifying_media[0];
        }
        if (clearing_cache) return true;
        auto active = std::span(slots).first(opt.sessions);
        return std::ranges::all_of(active, [](const auto& s) { return s.busy; }) ||
               (!target.empty() && std::ranges::any_of(active, [&](const auto& s) {
                   return s.busy && s.target == target && s.model->digest == digest;
               }));
    }
    struct LedgerBusy {};
    void wait_ledger(std::unique_lock<std::timed_mutex>& lock, AdmissionQueue::Ticket id, Clock::duration& memory) {
        const auto start = Clock::now();
        changed.wait_until(lock, std::min(id->expiry, start + std::chrono::milliseconds(10)));
        memory += Clock::now() - start;
    }
    // Zero wait preserves the nonblocking embedded one-shot API.
    template <class Reserve>
    void admit_media(bool speech, std::chrono::milliseconds wait, const std::function<void()>& connected,
                     Reserve reserve) {
        const auto start = Clock::now(), end = wait.count() ? start + wait : Clock::time_point::max();
        const S name = speech ? "@speech" : "@image";
        Clock::duration memory{};
        const std::function<void()> validate = [&] {
            connected();
            check_accepting();
            AdmissionDeadline{end, Clock::time_point::max()}.check_at(Clock::now());
        };
        auto lock = admission_lock(end, validate);
        struct RetryAdmission {};
        const auto verify_model = [&](const std::function<void()>& verify) {
            // Keep this modality’s turn while unrelated queues use the admission mutex.
            verifying_media[speech] = true;
            changed.notify_all();
            lock.unlock();
            std::exception_ptr failure;
            try {
                verify();
            }
            catch (...) {
                failure = std::current_exception();
            }
            lock.lock();
            verifying_media[speech] = false;
            validate();
            if (failure) {
                std::rethrow_exception(failure);
            }
            if (draining || media_busy[speech]) {
                throw RetryAdmission{};
            }
        };
        const auto id = queue.push(name, name, end);
        const auto evict = [&](Eviction target) {
            validate();
            const bool freed = target == Eviction::speech ? evict_idle_speech(lock, id) : evict_language(lock, id);
            validate();
            if (draining || media_busy[speech]) {
                throw RetryAdmission{};
            }
            return freed;
        };
        try {
            for (;;) {
                validate();
                const auto now = Clock::now();
                bool pressure = queue.backing_off(id, now);
                if (!draining &&
                    queue.eligible(id, now, [&](auto& model, auto& target) { return unavailable(model, target); })) {
                    try {
                        {
                            SharedMemory::Lease ledger(shared_memory, 0, std::try_to_lock);
                            if (!ledger) throw LedgerBusy{};
                            reap_exited(&ledger);
                        }
                        // Evicting idle workers can block. Validate again at the ledger commit.
                        reserve(validate, verify_model, evict);
                        media_busy[speech] = true;
                        media_memory_ms[speech] = std::chrono::duration<double, std::milli>(memory).count();
                        media_queue_ms[speech] =
                            std::chrono::duration<double, std::milli>(Clock::now() - start - memory).count();
                        queue.grant(id);
                        changed.notify_all();
                        return;
                    }
                    catch (const LedgerBusy&) {
                        if (!wait.count()) throw Error("media busy", 429);
                        wait_ledger(lock, id, memory);
                        continue;
                    }
                    catch (const RetryAdmission&) {
                        continue;
                    }
                    catch (const Error& e) {
                        if (!wait.count() || e.code != "memory_busy") {
                            throw;
                        }
                        pressure = true;
                        queue.pressure(id, Clock::now());
                        changed.notify_all();
                    }
                }
                if (!wait.count()) {
                    throw Error("media busy", 429);
                }
                const auto before = Clock::now();
                changed.wait_until(lock, queue.wake_at(id, before));
                if (pressure) {
                    memory += Clock::now() - before;
                }
            }
        }
        catch (...) {
            queue.cancel(id);
            changed.notify_all();
            throw;
        }
    }
    // Keep ownership and the ledger charge until the process has exited.
    // Only the transport is accessed without the admission mutex.
    void stop_worker(Resident& slot, std::unique_lock<std::timed_mutex>& lock,
                     std::optional<AdmissionQueue::Ticket> ticket = {}) {
        slot.busy = true;
        slot.discard_on_release = true;
        slot.phase = "unloading";
        if (ticket) {
            (*ticket)->reclaiming = true;
        }
        changed.notify_all();
        if (slot.child.pid > 0) {
            lock.unlock();
            slot.child.close();
            lock.lock();
        }
    }
    void close_idle(Resident& slot, std::unique_lock<std::timed_mutex>& lock,
                    std::optional<AdmissionQueue::Ticket> ticket = {}) {
        stop_worker(slot, lock, ticket);
        std::optional<SharedMemory::Lease> ledger;
        cleanup_ledger(lock, ledger);
        if (ticket) (*ticket)->reclaiming = false;
        slot.close(&*ledger);
        slot.discard_on_release = false;
        slot.busy = false;
        queue.released();
        changed.notify_all();
    }
    bool evict_language(std::unique_lock<std::timed_mutex>& lock, std::optional<AdmissionQueue::Ticket> ticket = {},
                        const Resident* keep = nullptr) {
        auto idle = std::ranges::find_if(slots, [keep](const auto& s) { return &s != keep && s.model && !s.busy; });
        if (idle == slots.end()) {
            return false;
        }
        close_idle(*idle, lock, ticket);
        return true;
    }
    struct Permit {
        Runtime& owner;
        Resident& slot;
        const uint64_t generation;
        Clock::time_point expiry;
        bool consumed = false, healthy = false;
        const uint64_t position;
        uint64_t next, temporary = 0;
        const uint64_t admitted_device;
        Media::Lease media;
        Clock::time_point started = Clock::now(), activated{};
        const S request_id;
        Permit(Runtime& o, Resident& s, uint64_t bytes, S id, uint64_t device = 0) :
            owner(o), slot(s), generation(s.generation), expiry(Clock::now() + std::chrono::seconds(60)),
            position(s.committed), next(position), temporary(bytes), admitted_device(device),
            request_id(std::move(id)) {
        }
        Permit(const Permit&) = delete;
        Child& begin() {
            check(!consumed && generation == slot.generation && position == slot.committed && Clock::now() < expiry,
                  "expired permit",
                  503);
            // The request does not own the resident transport until consumed.
            media.verify(slot.model->digest, [&] {
                slot.child.check_cancelled();
                check_text_deadline(slot.child.deadline);
            });
            check_text_deadline(slot.child.deadline);
            consumed = true;
            const auto previous = slot.child.pid;
            slot.open(request_id);
            if (previous != slot.child.pid) {
                next = 0;
            }
            slot.child.check_service();
            slot.phase = "ready";
            return slot.child;
        }
        bool pinned = false, extra_restore = false;
        bool greedy_request = false;
        uint64_t live_floor = 0, prompt_tokens = 0, prefill_left = 0;
        std::vector<PreparedRequest::VisualSpan> visual;
        bool valid_live(uint64_t at, uint64_t limit) const {
            // A full hit skips the last prompt token and needs its saved greedy selection.
            return at && at == next &&
                   (at < limit || (at == limit && greedy_request && slot.has_greedy_selection &&
                                   !std::getenv("KS_VISION_AUDIT")));
        }
        void pin(const V& reply, uint64_t limit, bool replacement = false) {
            auto& child = slot.child;
            child.require_reply(reply.is_array() && reply.as_array().size() == 3 && reply.at(2).is_string());
            const auto at = child.reply_count(reply.at(0)), bytes = child.reply_count(reply.at(1));
            auto source = str(reply.at(2));
            const auto capacity =
                source == "ram" ? effective_ram_bytes() : uint64_t(std::min(opt.disk, opt.global)) << 20;
            if (replacement) {
                child.require_reply((slot.pinned_source == "ram" || slot.pinned_source == "ssd") && at < limit);
            }
            // The live cursor remains available after an incompatible snapshot.
            // No recovery point may split a visual group.
            child.require_reply(std::ranges::none_of(visual, [at](const auto& span) {
                return span.start < at && at < span.end;
            }));
            // Snapshots contain one uint32_t per token and nonempty state blocks.
            const bool fits_snapshot = bytes && at <= (bytes - 1) / sizeof(uint32_t) &&
                                       bytes <= std::min(capacity, snapshot_limit);
            child.require_reply((source == "cold" && !live_floor && !at && !bytes) ||
                                (source == "live" && !bytes && valid_live(at, limit) &&
                                 (at == live_floor || !visual.empty())) ||
                                ((source == "ram" || source == "ssd") && at > live_floor && at < limit && fits_snapshot));
            child.await_command();
            std::lock_guard lock(owner.mutex);
            check(generation == slot.generation && slot.committed == position, "stale prefix lease", 409);
            if (!replacement) prompt_tokens = limit;
            // Each continuation follows a nonempty block and leaves at least one
            // prefill token plus the final input token for selection.
            const auto remaining = prompt_tokens - at;
            prefill_left = remaining > 2 ? remaining - 2 : 0;
            slot.pinned_source = std::move(source);
            slot.pinned_position = at;
            slot.pinned_bytes = bytes;
            // The worker has already reserved the payload before copying it.
            extra_restore |= bytes > slot.model->restore_budget;
            pinned = true;
            expiry = Clock::now() + std::chrono::seconds(60);
        }
        V generation_part() {
            auto part = slot.child.generation_part(prefill_left > 0);
            prefill_left = part.is_null() ? prefill_left - 1 : 0;
            return part;
        }
        Child& activate() {
            check(pinned && generation == slot.generation && slot.committed == position && Clock::now() < expiry,
                  "expired prefix lease",
                  409);
            const bool initial = activated == Clock::time_point{};
            auto probe = [&] { slot.child.check_service(initial); };
            media.verify(slot.model->digest, probe);
            check(slot.model->unchanged(probe), "model changed", 409);
            pinned = false;
            const auto start = Clock::now();
            try {
                slot.child.send("begin " + request_id, nullptr, initial);
            }
            catch (const Error& e) {
                // Only an untouched first command can still be replaced with drop.
                pinned = initial && e.status == 499 && slot.child.awaiting_command;
                throw;
            }
            if (initial) activated = start;
            return slot.child;
        }
        ~Permit() {
            slot.child.cancelled = {};
            if (pinned && activated == Clock::time_point{}) {
                try {
                    slot.child.drop_prefix();
                    healthy = true;
                }
                catch (...) {
                }
            }
            slot.child.deadline = Clock::time_point::max();
            if (consumed && !healthy) {
                slot.child.abort_worker();
            }
            std::unique_lock lock(owner.mutex);
            bool released = temporary != 0 || extra_restore;
            std::optional<SharedMemory::Lease> ledger;
            if (!slot.discard_on_release) owner.cleanup_ledger(lock, ledger);
            // A reset may have arrived while waiting for the ledger.
            if (slot.discard_on_release) {
                ledger.reset();
                owner.stop_worker(slot, lock);
                owner.cleanup_ledger(lock, ledger);
                slot.discard_on_release = false;
                slot.close(&*ledger);
            } else if (consumed && !healthy) {
                slot.failed_command = shared_memory.data->progress[slot.index].load();
                slot.failure = slot.phase.load();
                if (slot.failure == "ready" && *slot.failed_command.stage()) {
                    slot.failure = slot.failed_command.stage();
                }
                slot.failure_code = slot.child.failure_code;
                slot.close(&*ledger);
                slot.phase = "failed";
                ledger.reset();
                diagnostic(request_id,
                           "worker failure model=",
                           slot.identity,
                           " stage=",
                           slot.failure,
                           " command=",
                           slot.failed_command.name(),
                           " batch_width=",
                           slot.failed_command.width,
                           " code=",
                           slot.failure_code);
            } else if (healthy) {
                slot.committed = next;
                // Dropping an unactivated permit leaves the resident selection intact.
                if (!next || activated != Clock::time_point{}) {
                    slot.has_greedy_selection = next && greedy_request;
                }
                slot.denied = 0;
                {
                    auto& w = shared_memory.data->workers[slot.index];
                    w.host -= temporary - w.decode_device;
                    w.decode_device = 0;
                    if (w.current) {
                        w.planned = 0;
                    }
                    released |= std::max(w.current, w.planned) < admitted_device;
                }
                shared_memory.data->progress[slot.index].store({});
                slot.failure.clear();
                slot.phase = "idle";
            } else if (slot.child.pid <= 0) {
                slot.close(&*ledger);
            } else {
                auto& w = shared_memory.data->workers[slot.index];
                w.host -= temporary - w.decode_device;
                w.decode_device = 0;
                slot.phase = "idle";
            }
            ledger.reset();
            slot.last = Clock::now();
            slot.execution_ms = activated == Clock::time_point{}
                                    ? 0
                                    : std::chrono::duration<double, std::milli>(slot.last - activated).count();
            diagnostic(request_id, "execution_ms ", slot.execution_ms);
            slot.busy = false;
            if (!slot.model || released) {
                owner.queue.released();
            }
            slot.pinned_bytes = slot.pinned_position = 0;
            slot.pinned_source.clear();
            owner.changed.notify_all();
        }
    };
    Permit admit(std::shared_ptr<const Model> model, S target = {}, std::function<void()> connected = {},
                 Media::Workspace workspace = {}, std::chrono::milliseconds wait = std::chrono::seconds(120),
                 S request_id = uid("req_"), Clock::time_point service = Clock::time_point::max()) {
        const auto start = Clock::now();
        const uint64_t temporary = workspace.total;
        const AdmissionDeadline limits{start + wait, service};
        limits.check_at(start);
        auto& h = *shared_memory.data;
        // The expert pool is permanent. Use the same ceiling for a cold
        // admission and for deciding when to discard an oversized warm slot.
        const auto maximum = h.budget - h.capacity - sizeof(h) - h.workers[10].charge();
        check(workspace.device <= temporary && temporary <= maximum, "media memory budget", 503);
        const auto device_limit = h.device_limit - h.expert_size;
        check_device_budget(workspace.device <= device_limit);
        const auto cold_device = model->bytes - model->host;
        const auto available_device = device_limit - workspace.device;

        auto label = field(model->entry, "id");
        auto identity = model->digest;
        const auto capacity = model->entry.at("context").to_number<uint64_t>();
        const auto validate = [&] {
            if (connected) {
                connected();
            }
            check_accepting();
            limits.check_at(Clock::now());
        };
        auto lock = admission_lock(limits.expiry(), validate);
        const auto id = queue.push(model->digest, target, limits.expiry(), label);
        bool queued = true;
        Clock::duration memory_wait{};
        auto wait_for_memory = [&] {
            const auto before = Clock::now();
            queue.pressure(id, before);
            changed.notify_all();
            changed.wait_until(lock, queue.wake_at(id, before));
            memory_wait += Clock::now() - before;
        };
        auto busy = [&](const S& digest, const S& session) { return unavailable(digest, session); };
        try {
            for (;;) {
                validate();
                auto now = Clock::now();
                for (auto& s : slots) {
                    if (!s.busy || s.discard_on_release || s.model->digest != model->digest) {
                        continue;
                    }
                    // Cleanup publishes recovering before the first retry is counted.
                    const std::string_view phase = s.phase.load();
                    if (phase != "ready" && (s.resident_on_admission || phase == "recovering" || s.retries)) {
                        throw Error("worker recovering", 503, "worker_recovering");
                    }
                }
                if (!draining && queue.eligible(id, now, busy)) {
                    Resident* selected = nullptr;
                    uint64_t live = 0;
                    std::array<uint64_t, max_language_sessions> charge{}, devices{};
                    {
                        SharedMemory::Lease ledger(shared_memory, 0, std::try_to_lock);
                        if (!ledger) {
                            wait_ledger(lock, id, memory_wait);
                            continue;
                        }
                        reap_exited(&ledger);
                        live = h.media_charge();
                        for (size_t i = 0; i < 8; ++i) {
                            charge[i] = h.workers[i].charge();
                            devices[i] = h.workers[i].device();
                        }
                    }
                    for (int i = 0; i < opt.sessions; i++) {
                        auto& s = slots[i];
                        if (s.busy) {
                            live += charge[s.index];
                        } else if (!selected || (!s.model && selected->model && selected->model != model) ||
                                   (s.model == model &&
                                    (selected->model != model || (s.target == target && selected->target != target)))) {
                            selected = &s;
                        }
                    }
                    // A warm slot uses its measured allocation. Check the cold
                    // estimate only when loading or replacing a resident.
                    const bool warm = selected && selected->model == model;
                    auto requested = warm ? charge[selected->index] : model->bytes;
                    if (selected && (!warm || requested > maximum - temporary ||
                                     devices[selected->index] > available_device)) {
                        check(model->bytes <= maximum - temporary, "media memory budget", 503);
                        check_device_budget(cold_device <= available_device);
                        if (warm) {
                            validate();
                            close_idle(*selected, lock, id);
                            continue;
                        }
                    }
                    requested += temporary;
                    if (selected && (live > maximum || requested > maximum - live)) {
                        validate();
                        if (evict_idle_speech(lock, id)) {
                            continue;
                        }
                    }
                    if (selected && live <= maximum && requested <= maximum - live) {
                        // Evict at most one worker per pass. Other admissions may have
                        // changed every slot and the available budget while we waited.
                        Resident* victim = selected->model && selected->model != model ? selected : nullptr;
                        auto available = maximum - live - requested;
                        for (auto& s : slots) {
                            if (!victim && &s != selected && !s.busy && s.model) {
                                if (charge[s.index] > available) {
                                    victim = &s;
                                    break;
                                }
                                available -= charge[s.index];
                            }
                        }
                        if (victim) {
                            validate();
                            close_idle(*victim, lock, id);
                            continue;
                        }
                        if (!warm || workspace.device) {
                            bool shortage;
                            {
                                SharedMemory::Lease ledger(shared_memory, 0, std::try_to_lock);
                                if (!ledger) {
                                    wait_ledger(lock, id, memory_wait);
                                    continue;
                                }
                                const auto device = workspace.device + (warm ? 0 : cold_device);
                                shortage = h.device_reserved() > h.device_limit - device;
                            }
                            if (shortage) {
                                validate();
                                if (!evict_idle_speech(lock, id) && !evict_language(lock, id, selected)) {
                                    wait_for_memory();
                                }
                                continue;
                            }
                        }
                        // A preview or another task can claim memory between snapshots.
                        // Recheck atomically, then release the ledger before waiting.
                        uint64_t admitted_device = 0;
                        bool reserved = false;
                        {
                            SharedMemory::Lease ledger(shared_memory, 0, std::try_to_lock);
                            if (!ledger) {
                                wait_ledger(lock, id, memory_wait);
                                continue;
                            }
                            validate();
                            const auto extra = selected->model ? temporary : requested;
                            const auto device = warm ? 0 : cold_device;
                            if (h.can_reserve(extra, device + workspace.device)) {
                                auto& w = h.workers[selected->index];
                                if (!selected->model) {
                                    h.experts[selected->index] = {};
                                    w.host = model->host;
                                    w.planned = device;
                                }
                                admitted_device = std::max(w.planned, w.current);
                                w.host += temporary - workspace.device;
                                w.decode_device = workspace.device;
                                reserved = true;
                            }
                        }
                        if (!reserved) {
                            wait_for_memory();
                            continue;
                        }
                        selected->failure.clear();
                        selected->failure_code = "";
                        selected->child.failure_code = "execution_aborted";
                        h.progress[selected->index].store({});
                        selected->label = std::move(label);
                        selected->identity = std::move(identity);
                        selected->capacity = capacity;
                        selected->model = std::move(model);
                        selected->target = std::move(target);
                        selected->retries = 0;
                        selected->retry.store({});
                        selected->failed_command = {};
                        selected->resident_on_admission = selected->child.pid > 0;
                        selected->phase = selected->resident_on_admission ? "ready" : "loading";
                        selected->busy = true;
                        selected->pinned_bytes = selected->pinned_position = 0;
                        selected->pinned_source.clear();
                        selected->execution_ms = 0;
                        selected->memory_ms = std::chrono::duration<double, std::milli>(memory_wait).count();
                        selected->queue_ms =
                            std::chrono::duration<double, std::milli>(Clock::now() - start - memory_wait).count();
                        ++selected->generation;
                        queue.grant(id);
                        queued = false;
                        changed.notify_all();
                        diagnostic(request_id,
                                   "session ",
                                   selected - slots.data(),
                                   " generation ",
                                   selected->generation,
                                   " reserved_bytes ",
                                   selected->model->bytes,
                                   " queue_ms ",
                                   selected->queue_ms,
                                   " memory_wait_ms ",
                                   selected->memory_ms);
                        return Permit(*this, *selected, temporary, std::move(request_id), admitted_device);
                    }
                }
                const bool waiting_memory =
                    !draining && queue.eligible(id, now, busy) &&
                    std::ranges::any_of(std::span(slots).first(opt.sessions), [](const auto& s) { return !s.busy; });
                const auto t = Clock::now();
                if (waiting_memory) {
                    queue.pressure(id, t);
                    changed.notify_all();
                }
                const bool pressure = waiting_memory || queue.backing_off(id, t);
                changed.wait_until(lock, queue.wake_at(id, t));
                if (pressure) {
                    memory_wait += Clock::now() - t;
                }
            }
        }
        catch (...) {
            if (queued) {
                queue.cancel(id);
            }
            changed.notify_all();
            throw;
        }
    }
    void release(S name = {}, bool clear = false) {
        std::unique_lock lock(mutex);
        auto matches = [&](const Resident& s) { return s.model && (name.empty() || s.label == name); };
        draining = name.empty();
        queue.drain(name);
        changed.notify_all();
        for (auto& s : slots) {
            changed.wait(lock, [&] { return !matches(s) || !s.busy; });
            if (matches(s)) {
                close_idle(s, lock);
            }
        }
        draining = false;
        queue.drain({});
        changed.notify_all();
        if (clear) {
            // Keep language workers out while clearing every cache tier.
            // RAM publication and disk locks must not stall status or media.
            clearing_cache = true;
            lock.unlock();
            std::exception_ptr failure;
            try {
                {
                    SharedMemory::Lease ram(shared_memory, 1, [] { check_drain(); });
                    for (auto& e : shared_memory.data->entries) {
                        e = {};
                    }
                    shared_memory.data->cursor = 0;
                }
                Media::clear();
                clean(true);
            }
            catch (...) {
                failure = std::current_exception();
            }
            lock.lock();
            clearing_cache = false;
            changed.notify_all();
            if (failure) std::rethrow_exception(failure);
        }
    }
    // Device allocations hold the ledger. Never wait for it under the admission
    // mutex, or wait for the mutex with the opposite lock order.
    template <class Read>
    V snapshot(Read read) {
        for (;;) {
            {
                SharedMemory::Lease ledger(shared_memory, 0, [] { check_drain(); });
                std::unique_lock lock(mutex, std::try_to_lock);
                if (lock) {
                    reap_exited(&ledger);
                    return read();
                }
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    V report() {
        return snapshot([this] { return report_locked(); });
    }
    V report_locked() {
        A sessions;
        const auto hits = shared_memory.data->hits.load(std::memory_order_relaxed);
        auto& h = *shared_memory.data;
        uint64_t reserved = h.reserved(), device = 0;
        for (auto& s : slots) {
            if (!s.model && s.failure.empty()) {
                continue;
            }
            auto& w = h.workers[s.index];
            auto charge = w.charge();
            auto stats = h.experts[s.index];
            auto progress = s.failure.empty() ? h.progress[s.index].load() : s.failed_command;
            const char* phase = s.phase.load();
            if (std::string_view(phase) == "ready" && *progress.stage()) {
                phase = progress.stage();
            }
            device += w.current;
            const auto attempts = s.retries.load();
            const auto event = s.retry.load();
            sessions.emplace_back(O{{"slot", &s - slots.data()},
                                    {"generation", s.generation},
                                    {"expert_slots", s.model ? expert_slots(s.model->entry) : 0u},
                                    {"prefill_row_limit", s.model ? expert_rows(s.model->entry) : 0u},
                                    {"expert_hits", stats.hits},
                                    {"expert_misses", stats.misses},
                                    {"expert_evictions", stats.evictions},
                                    {"expert_cross_session_hits", stats.shared_hits},
                                    {"expert_read_bytes", stats.reads},
                                    {"expert_packed_planes", stats.pack_hits},
                                    {"expert_load_ns", stats.load_ns},
                                    {"expert_worker_disk_bytes", stats.disk_bytes},
                                    {"expert_disk_unavailable", stats.disk_unavailable},
                                    {"expert_independent_gpu_ns", stats.gpu_ns},
                                    {"expert_overlap_ns", stats.overlap_ns},
                                    {"expert_gpu_unavailable", stats.gpu_unavailable},
                                    {"expert_staging_bound", stats.peak_staging},
                                    {"expert_wait_ns", stats.wait_ns},
                                    {"position", s.committed},
                                    {"pinned_source", s.pinned_source},
                                    {"pinned_position", s.pinned_position},
                                    {"pinned_bytes", s.pinned_bytes},
                                    {"queue_ms", s.queue_ms},
                                    {"memory_wait_ms", s.memory_ms},
                                    {"execution_ms", s.execution_ms},
                                    {"busy", s.busy},
                                    {"phase", phase},
                                    {"command", progress.name()},
                                    {"batch_width", progress.width},
                                    {"failure_code", s.failure_code},
                                    {"failure", s.failure},
                                    {"recovery_attempts", attempts},
                                    {"recovery_stage", event.stage},
                                    {"recovery_reason", event.reason},
                                    {"reserved_bytes", charge},
                                    {"device_bytes", w.current},
                                    {"device_peak_bytes", w.peak},
                                    {"denied_bytes", s.model ? w.denial() : s.denied},
                                    {"identity", s.identity},
                                    {"model", s.label},
                                    {"capacity", s.capacity},
                                    {"idle_unload_seconds", s.idle_seconds()}});
        }
        O media;
        for (size_t i : {8, 9}) {
            auto& w = h.workers[i];
            device += w.current;
            media[i == 8 ? "image" : "speech"] = O{{"queue_ms", media_queue_ms[i - 8]},
                                                   {"memory_wait_ms", media_memory_ms[i - 8]},
                                                   {"reserved_bytes", w.charge()},
                                                   {"device_bytes", w.current},
                                                   {"device_peak_bytes", w.peak},
                                                   {"denied_bytes", w.denial()}};
        }
        return O{{"sessions", sessions},
                 {"media", media},
                 {"queued", queue.size()},
                 {"admission_policy", "session_round_robin"},
                 {"device_bytes", device},
                 {"preview_host_bytes", h.preview_host},
                 {"preview_device_bytes", h.preview_device},
                 {"preview_denials", h.preview_denials},
                 {"device_limit_bytes", h.device_limit},
                 {"shared_ram_bytes", h.capacity},
                 {"shared_expert_bytes", h.expert_size},
                 {"ram_hits", hits},
                 {"budget_bytes", budget()},
                 {"reserved_bytes", reserved},
                 {"mode", opt.mode},
                 {"kv_format", opt.kv}};
    }
    V status(bool expire = false) {
        if (!expire) return snapshot([this] { return status_locked(); });
        std::unique_lock lock(mutex);
        {
            SharedMemory::Lease ledger(shared_memory, 0, std::try_to_lock);
            if (ledger) reap_exited(&ledger);
        }
        for (auto& s : slots) {
            if (s.model && !s.busy && Clock::now() - s.last >= language_idle_timeout) {
                close_idle(s, lock);
            }
        }
        return O{};
    }
    V status_locked() {
        O result;
        for (auto& s : slots) {
            if (s.model) {
                auto& m = s.model->entry;
                auto& w = shared_memory.data->workers[s.index];
                result[std::to_string(s.index)] = O{{"id", s.label},
                                                    {"path", m.at("path")},
                                                    {"context", m.at("context")},
                                                    {"bits", m.at("bits")},
                                                    {"reserved_bytes", w.charge()},
                                                    {"device_bytes", w.current},
                                                    {"idle_unload_seconds", s.idle_seconds()}};
            }
        }
        return result;
    }
};
Runtime runtime;
