// Exercise private slot transitions without adding test hooks to the server ABI.
#include "../../tools/server/http.cpp"

using namespace ks;

template <class F>
static void expect_error(int status, const S& code, F action) {
    try {
        action();
    } catch (const Error& e) {
        check(e.status == status && e.code == code, code + " expected, got " + std::to_string(e.status) + " " + e.code);
        return;
    }
    throw Error("expected " + code);
}

static void worker_errors() {
    Child worker;
    worker.slot = 0;
    auto& denied = shared_memory.data->workers[0].denied;
    for (auto bytes : {0, 4096}) {
        denied = bytes;
        worker.pending = R"({"worker_failure":true})" "\n";
        expect_error(503, bytes ? "device_memory_limit" : "worker_execution_failed", [&] { worker.receive(); });
        check(worker.failure_code == S(bytes ? "device_memory_limit" : "worker_execution_failed"), "diagnostic code");
    }
    denied = 0;
    worker.slot = 9;
    auto& speech = shared_memory.data->workers[9];
    for (auto bytes : {4096, 0}) {
        speech.denied = bytes;
        worker.pending = R"({"type":"speech.error","message":"failure"})" "\n";
        expect_error(bytes ? 503 : 422, bytes ? "device_memory_limit" : "invalid_request", [&] {
            embedded::speech_event(worker);
        });
    }
    expect_error(503, "device_memory_limit", [] {
        MediaEndpoints::checked(embedded::boundary<int>([] { check_device_budget(false); return 1; }));
    });
    expect_error(400, "invalid_request", [] { MediaEndpoints::checked(ks_next(nullptr)); });
}

#ifdef ENGINE_HAS_METAL_PROJECTION
static void image_failures(const KSModel& model) {
    using namespace std::chrono_literals;
    using Plan = engine::image::Plan;
    auto plan = std::make_shared<Plan>();
    plan->bytes = 4096;
    plan->verify = [] {};
    auto run = [&](MediaEndpoints::Transfer transfer) {
        auto request = std::make_unique<KSPrepared>();
        request->image = plan;
        MediaEndpoints::run(request.release(), transfer);
    };
    const MediaEndpoints::Transfer transfer{[] {}, {}, 1s, 0ms, false};
    auto& image = shared_memory.data->workers[8];
    auto released = [&] {
        check(!runtime.media_busy[0] && !runtime.verifying_image && !image.charge() && !image.denied && !runtime.queue.size(),
              "image reservation leaked");
    };
    shared_memory.slot = 8;
    plan->execute = [](auto) -> engine::image::Result {
        shared_memory.measure = []() -> uint64_t { return 17ULL << 30; };
        shared_memory.sample();
        throw Error("device overrun went undetected");
    };
    expect_error(503, "device_memory_limit", [&] { run(transfer); });
    shared_memory.measure = nullptr;
    released();

    plan->verify = [] {
        if (runtime.media_busy[0]) {
            std::this_thread::sleep_for(40ms);
            throw Error("changed", 409, "model_changed");
        }
    };
    expect_error(504, "service_timeout", [&] { run({[] {}, {}, 1s, 5ms, false}); });
    expect_error(409, "model_changed", [&] { run(transfer); });
    released();

    // Simulate the previous image task releasing its slot after the snapshot changes.
    runtime.media_busy[0] = true;
    int polls = 0;
    bool stale = false;
    plan->verify = [&] {
        if (stale) {
            check(!image.charge(), "stale model reserved before verification");
            throw Error("changed", 409, "model_changed");
        }
    };
    auto probe = [&] {
        if (++polls == 2) {
            stale = true;
            runtime.media_busy[0] = false;
        }
    };
    expect_error(409, "model_changed", [&] { run({probe, {}, 1s, 0ms, false}); });
    released();

    // Both successful and failed verification must yield to an expired queue deadline.
    auto& h = *shared_memory.data;
    auto& slot = runtime.slots[0];
    slot.model = model.model;
    h.workers[0].planned = h.device_limit - 1024;
    for (bool changed : {true, false}) {
        plan->verify = [changed] {
            std::this_thread::sleep_for(40ms);
            if (changed) {
                throw Error("changed", 409, "model_changed");
            }
        };
        expect_error(429, "queue_timeout", [&] { run({[] {}, {}, 5ms, 0ms, false}); });
        check(slot.model == model.model && h.workers[0].planned == h.device_limit - 1024,
              "expired image evicted language slot");
        released();
    }
    h.workers[0] = {};
    slot.model.reset();

    // Keep the image turn, but allow speech to acquire its independent slot.
    std::binary_semaphore entered{0}, admitted{0};
    std::jthread speech([&] {
        if (!entered.try_acquire_for(2s)) {
            return;
        }
        runtime.admit_media(true, 0ms, [] {}, [&](const auto& validate, const auto&) {
            validate();
            check(runtime.unavailable("@image", ""), "concurrent image verification");
        });
        std::lock_guard guard(runtime.mutex);
        runtime.media_busy[1] = false;
        admitted.release();
    });
    plan->verify = [&] {
        entered.release();
        check(admitted.try_acquire_for(2s), "speech blocked by image verification");
        throw Error("changed", 409, "model_changed");
    };
    expect_error(409, "model_changed", [&] { run({[] {}, {}, 5s, 0ms, false}); });
    speech.join();
    released();

    // Hold the worker at the final identity check until cancellation wins.
    std::binary_semaphore verifying{0};
    bool published = false;
    plan->verify = [] {};
    plan->execute = [&](engine::image::Callbacks callbacks) -> engine::image::Result {
        verifying.release();
        const auto until = AdmissionClock::now() + 2s;
        while (!callbacks.cancelled() && AdmissionClock::now() < until) {
            std::this_thread::sleep_for(1ms);
        }
        callbacks.begin_publish();
        published = true;
        return {};
    };
    KSGeneration generation{};
    runtime.admit_media(false, 0ms, [] {}, [&](const auto& validate, const auto& verify_image) {
        generation.image = std::make_unique<embedded::ImageTask>(plan, validate, verify_image);
    });
    std::jthread cancel([&] {
        if (verifying.try_acquire_for(2s)) {
            ks_cancel(&generation);
        }
    });
    auto result = ks_next(&generation);
    cancel.join();
    check(!result && ks_error_code() == 499 && !published, "cancelled image was published");
    released();
}
#endif

// Reserve real CustomVoice plans, simulating completion without launching a GPU worker.
static void speech_release(const ks::P& root) {
    using namespace ks;
    using namespace std::chrono_literals;
    auto speech = std::make_shared<embedded::QwenSpeech>(root, object(root / "config.json"), "");
    auto plan = std::make_shared<embedded::SpeechPlan>("", KS_SPEECH_SYNTHESIZE, "test", "en", "", 1, "", speech);
    auto reserve = [&] {
        std::unique_ptr<embedded::SpeechTask> task;
        runtime.admit_media(true, 0ms, [] {}, [&](const auto& validate, const auto&) {
            task = std::make_unique<embedded::SpeechTask>(plan, validate);
        });
        {
            std::lock_guard lock(runtime.mutex);
            check(!evict_idle_speech(), "evicted active speech");
        }
        return task;
    };
    const O pcm{{"type", "speech.audio"}, {"format", "pcm_s16le"}, {"channels", 1},
                {"sample_rate", 24000}, {"start_frame", 0}, {"frames", 1}, {"audio", "AAA="}};
    for (const auto& [key, value] : O{{"channels", 2}, {"sample_rate", 0}, {"format", "float32"},
                                      {"start_frame", 1}, {"frames", 1.5}, {"audio", "AAB="}}) {
        auto bad = pcm;
        bad[key] = value;
        Child worker;
        worker.pending = serialize(bad) + "\n";
        KSGeneration generation{};
        generation.speech = reserve();
        generation.speech->output = &worker;
        expect_error(503, "invalid_speech_audio", [&] { MediaEndpoints::checked(ks_next(&generation)); });
        check(!runtime.media_busy[1] && !shared_memory.data->workers[9].charge(), "invalid audio leaked reservation");
    }
    auto complete = [&] {
        Child worker;
        worker.pending = serialize(pcm) + "\n" +
                         R"({"type":"speech.completed","sample_rate":24000,"channels":1,"frames":1})" "\n";
        auto task = reserve();
        task->output = &worker;
        check(j::parse(task->next()) == pcm, "valid PCM event");
        check(j::parse(task->next()).at("type") == "speech.completed", "speech completion");
    };
    auto& worker = shared_memory.data->workers[9];
    for (bool unload : {false, true}) {
        complete();
        complete(); // Reuse an already resident slot.
        check(worker.charge() && embedded::QwenSpeech::resident == speech.get(), "speech residency");
        if (!unload) {
            auto other = std::make_shared<embedded::QwenSpeech>(root, object(root / "config.json"), "");
            auto replacement = std::make_shared<embedded::SpeechPlan>(
                "", KS_SPEECH_SYNTHESIZE, "test", "en", "", 1, "", other);
            auto& limit = shared_memory.data->device_limit;
            const auto previous = limit;
            const auto charge = worker.charge();
            limit = 1;
            expect_error(503, "device_memory_limit", [&] {
                runtime.admit_media(true, 0ms, [] {}, [&](const auto& validate, const auto&) {
                    embedded::SpeechTask task(replacement, validate);
                });
            });
            limit = previous;
            check(embedded::QwenSpeech::resident == speech.get() && worker.charge() == charge,
                  "hard budget denial evicted resident speech");
        }
        const auto now = AdmissionClock::now();
        auto ticket = runtime.queue.push("other", "wait", now + 50ms);
        runtime.queue.pressure(ticket, now);
        if (unload) {
            plan.reset();
            speech.reset();
        } else {
            std::lock_guard lock(runtime.mutex);
            check(evict_idle_speech(), "idle speech eviction");
        }
        check(!worker.charge() && !embedded::QwenSpeech::resident, "speech charge retained");
        check(!runtime.queue.backing_off(ticket, now + 1ms), unload ? "speech unload retry" : "speech eviction retry");
        runtime.queue.cancel(ticket);
    }
}

int main(int argc, char** argv) try {
    using namespace ks;
    using namespace std::chrono_literals;
    if (argc == 4 && S(argv[1]) == "--resident-worker") {
        return 1; // Simulate a worker exiting before the ready handshake.
    }
    check(argc == 2 || argc == 3, "usage: ks_runtime_release MODEL_DIR [CUSTOM_VOICE_DIR]");
    auto tokenizer = engine::QwenTokenizer::load(argv[1]);
    check(bool(tokenizer), "tokenizer");
    opt.expert_mib = 0;
    shared_memory.create(fs::temp_directory_path().string(), 16ULL << 30, 16ULL << 30, 0);
    worker_errors();
    stopping = true;
    const auto end = shutdown_deadline();
    check_drain(end - 1ms);
    expect_error(503, "shutdown", [&] { check_drain(end); });
    for (bool speech : {false, true}) {
        try {
            runtime.admit_media(speech, 0ms, [] {}, [](const auto&, const auto&) {});
            throw Error("accepted media during shutdown");
        } catch (const Error& e) {
            check(e.status == 503 && S(e.what()) == "shutdown", "shutdown admission");
        }
    }
    stopping = false;
    KSModel model{};
    model.model = std::make_shared<Model>(Model{O{{"context", 4096}}, {}, std::move(*tokenizer), 0, 0, 0, "fixture"});
    auto& slot = runtime.slots[0];
#ifdef ENGINE_HAS_METAL_PROJECTION
    image_failures(model);
#endif
    auto install = [&] {
        slot.model = model.model;
        slot.label = "test";
        slot.target = embedded::key(*model.model, "s");
        slot.last = AdmissionClock::now() - language_idle_timeout;
        slot.failure.clear();
    };
    for (std::string_view action : {"unrelated", "stop", "expiry", "reset", "evict"}) {
        install();
        const auto now = AdmissionClock::now();
        auto ticket = runtime.queue.push("other", "wait", now + 50ms);
        runtime.queue.pressure(ticket, now);
        if (action == "expiry") {
            runtime.status(true);
        } else if (action == "reset") {
            check(ks_reset(&model, "s"), "session reset");
        } else if (action == "evict") {
            std::lock_guard lock(runtime.mutex);
            check(runtime.evict_language(), "eviction");
        } else {
            runtime.release(action == "stop" ? "test" : "other");
        }
        // Use a logical clock so scheduling latency cannot mask a missed retry.
        const bool unrelated = action == "unrelated";
        check(bool(slot.model) == unrelated && runtime.queue.backing_off(ticket, now + 1ms) == unrelated,
              "unexpected release state: " + S(action));
        runtime.queue.cancel(ticket);
    }
    install();
    auto denied = [] { return runtime.report().at("sessions").at(0).at("denied_bytes").to_number<uint64_t>(); };
    shared_memory.data->workers[0].denied = 4096;
    check(denied() == 4096, "live device denial");
    slot.failure = "warming";
    slot.close();
    check(denied() == 4096, "failure diagnostics");
    install();
    check(!denied(), "stale device denial on reuse");
    runtime.release();
    opt.exe = fs::canonical(argv[0]).string();
    auto fixture = std::make_shared<Model>(*model.model);
    fixture->entry["path"] = argv[1];
    fixture->entry["manifest"] = O{{"draft", A{}}};
    fixture->files = inventory(argv[1]);
    slot.model = fixture;
    slot.identity = fixture->digest;
    slot.busy = true;
    expect_error(503, "worker_recovery_exhausted", [&] {
        Runtime::Permit permit(runtime, slot, 0, "retry-audit");
        permit.begin();
    });
    const auto report = runtime.report();
    const auto& failed = report.at("sessions").at(0);
    check(failed.at("failure_code") == "worker_recovery_exhausted" && failed.at("recovery_attempts") == 2 &&
              failed.at("recovery_reason") == "worker_exit", "recovery diagnostics");
    if (argc == 3) {
        speech_release(argv[2]);
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
