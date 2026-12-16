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

// Reserve real CustomVoice plans, simulating completion without launching a GPU worker.
static void speech_release(const ks::P& root) {
    using namespace ks;
    using namespace std::chrono_literals;
    auto speech = std::make_shared<embedded::QwenSpeech>(root, object(root / "config.json"), "");
    auto plan = std::make_shared<embedded::SpeechPlan>("", KS_SPEECH_SYNTHESIZE, "test", "en", "", 1, "", speech);
    auto reserve = [&] {
        std::unique_ptr<embedded::SpeechTask> task;
        runtime.admit_media(true, 0ms, [] {}, [&](const auto& validate) {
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
            runtime.admit_media(speech, 0ms, [] {}, [](const auto&) {});
            throw Error("accepted media during shutdown");
        } catch (const Error& e) {
            check(e.status == 503 && S(e.what()) == "shutdown", "shutdown admission");
        }
    }
    stopping = false;
    KSModel model{};
    model.model = std::make_shared<Model>(Model{O{{"context", 4096}}, {}, std::move(*tokenizer), 0, 0, 0, "fixture"});
    auto& slot = runtime.slots[0];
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
