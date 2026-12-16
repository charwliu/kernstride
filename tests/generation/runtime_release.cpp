// Exercise private slot transitions without adding test hooks to the server ABI.
#include "../../tools/server/http.cpp"

int main(int argc, char** argv) try {
    using namespace ks;
    using namespace std::chrono_literals;
    check(argc == 2, "usage: ks_runtime_release MODEL_DIR");
    auto tokenizer = engine::QwenTokenizer::load(argv[1]);
    check(bool(tokenizer), "tokenizer");
    opt.expert_mib = 0;
    shared_memory.create(fs::temp_directory_path().string(), 64 << 20, 64 << 20, 0);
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
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
