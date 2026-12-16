// Exercise private slot transitions without adding test hooks to the server ABI.
#include "../../tools/server/http.cpp"

// Reserve real CustomVoice plans, simulating completion without launching a GPU worker.
static void speech_release(const ks::P& root) {
    using namespace ks;
    using namespace std::chrono_literals;
    auto speech = std::make_shared<embedded::QwenSpeech>(root, object(root / "config.json"), "");
    auto plan = std::make_shared<embedded::SpeechPlan>("", KS_SPEECH_SYNTHESIZE, "test", "en", "", 1, "", speech);
    auto complete = [&] {
        std::unique_ptr<embedded::SpeechTask> task;
        runtime.admit_media(true, 0ms, [] {}, [&](const auto& validate) {
            task = std::make_unique<embedded::SpeechTask>(plan, validate);
        });
        {
            std::lock_guard lock(runtime.mutex);
            check(!evict_idle_speech(), "evicted active speech");
        }
        task->finish(true);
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
    check(argc == 2 || argc == 3, "usage: ks_runtime_release MODEL_DIR [CUSTOM_VOICE_DIR]");
    auto tokenizer = engine::QwenTokenizer::load(argv[1]);
    check(bool(tokenizer), "tokenizer");
    opt.expert_mib = 0;
    shared_memory.create(fs::temp_directory_path().string(), 16ULL << 30, 16ULL << 30, 0);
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
    if (argc == 3) {
        speech_release(argv[2]);
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
