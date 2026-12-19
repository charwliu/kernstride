#pragma once
#include "../../src/metal/qwen/image_runtime.hpp"
#include "../image_interrupt.hpp"

namespace embedded {
using namespace ks;
inline engine::image::Plan prepare_image(const engine::image::Model& model, KSTask task, const KSImageRequest& r,
                                         const std::function<void()>& probe = {}) {
    bool edit = task == KS_IMAGE_EDIT;
    check((edit || task == KS_IMAGE_GENERATE) && r.output && r.prompt && r.image_count <= 8 && r.sigma_count <= 1001 &&
              (edit ? r.image_count && r.images : r.image_count == 0) && (!r.sigma_count || r.sigmas),
          "invalid image request");
    kernstride::ImageEditingRequest q;
    q.output = r.output;
    q.prompt = r.prompt;
    if (r.negative_prompt) {
        q.negative_prompt = r.negative_prompt;
    }
    if (r.noise_f32) {
        q.noise_f32 = r.noise_f32;
    }
    q.width = r.width;
    q.height = r.height;
    q.steps = r.steps;
    q.seed = r.seed;
    q.guidance = r.guidance;
    q.rgba = r.rgba != 0;
    q.reference_resolution = r.reference_resolution;
    if (r.sigma_count) {
        q.sigmas.assign(r.sigmas, r.sigmas + r.sigma_count);
    }
    for (size_t i = 0; i < r.image_count; ++i) {
        check(r.images[i], "image path");
        q.images.emplace_back(r.images[i]);
    }
    return model.prepare(std::move(q), edit, probe);
}

// Keep image execution single-flight. Progress is a rendezvous, so cancelling
// after step N prevents step N+1 and the final atomic publication.
struct ImageTask {

    std::shared_ptr<const engine::image::Plan> plan;
    AdmissionClock::time_point service_end = AdmissionClock::time_point::max();
    enum class State {
        running,
        cancelled,
        publishing
    };
    std::atomic<State> state{State::running};
    bool cancelled() const {
        return state.load() == State::cancelled || engine::cli::image_interrupted;
    }
    std::mutex advance;
    std::binary_semaphore ready{0}, resume{0};
    bool finished = false, paused = false, owns = false;
    S event;
    std::exception_ptr error;
    std::jthread worker;
    template <class Verify, class Evict>
    ImageTask(std::shared_ptr<const engine::image::Plan> p, const std::function<void()>& validate,
              const Verify& verify_model, const Evict& evict) : plan(std::move(p)) {
        // Runtime::admit_media holds the admission mutex.
        for (;;) {
            // Waiting for a slot or evicting a worker can invalidate the snapshot.
            // Check its inventory outside the ledger lock, before charging this task.
            verify_model([&] { plan->verify(validate); });
            {
                SharedMemory::Lease lock(shared_memory, 0, std::try_to_lock);
                if (!lock) throw Runtime::LedgerBusy{};
                auto& h = *shared_memory.data;
                auto& image = h.workers[8];
                check(!image.planned, "image task busy", 429);
                check_device_budget(plan->bytes <= h.device_limit - h.expert_size);
                check(plan->bytes <= h.budget - sizeof(h) - h.capacity - h.workers[10].charge(),
                      "image memory budget",
                      503);
                if (h.can_reserve(plan->bytes, plan->bytes)) {
                    validate();
                    image.planned = plan->bytes;
                    owns = true;
                    return;
                }
            }
            validate();
            // Closing a worker takes the accounting lock independently.
            if (!evict(Eviction::speech) && !evict(Eviction::language)) {
                throw Error("image memory budget", 503, "memory_busy");
            }
        }
    }
    bool release() {
        if (owns) {
            std::unique_lock admission(runtime.mutex);
            std::optional<SharedMemory::Lease> ledger;
            runtime.cleanup_ledger(admission, ledger);
            auto& slot = shared_memory.data->workers[8];
            const bool denied = slot.denial() != 0;
            slot = {};
            owns = false;
            runtime.media_busy[0] = false;
            runtime.queue.released();
            runtime.changed.notify_all();
            return denied;
        }
        return false;
    }
    ~ImageTask() {
        cancel();
    }
    void cancel() {
        // A pending next() may be waiting for a device step. Signal before
        // taking its lock, then drain any outstanding progress rendezvous.
        auto expected = State::running;
        state.compare_exchange_strong(expected, State::cancelled);
        std::lock_guard guard(advance);
        drain();
    }
    // Caller holds advance. Always wake a producer waiting for the next pull.
    void drain() {
        if (paused) {
            paused = false;
            resume.release();
        }
        if (worker.joinable()) {
            worker.join();
        }
        release();
    }
    void check_running() const {
        check_media_deadline(service_end);
        check(!cancelled(), "cancelled", 499);
    }
    void run() noexcept {
        try {
            engine::runtime::DeviceTurn::WaitControl waiting([this] { check_running(); });
            plan->verify([this] { check_running(); });
            check_running();
            auto result =
                plan->execute({[this] {
                                   check_media_deadline(service_end);
                                   return cancelled();
                               },
                               [this](unsigned i, unsigned n) {
                                   check_running();
                                   event = serialize(O{{"type", "image.progress"}, {"completed", i}, {"total", n}});
                                   ready.release();
                                   resume.acquire();
                                   check_running();
                               },
                               [this] {
                                   check_media_deadline(service_end);
                                   // Once publication wins this race, cancellation only waits for it.
                                   auto expected = State::running;
                                   check(state.compare_exchange_strong(expected, State::publishing) &&
                                             !engine::cli::image_interrupted,
                                         "cancelled",
                                         499);
                               }});
            event = serialize(O{{"type", "image.completed"},
                                {"png", result.png.string()},
                                {"manifest", result.manifest.string()},
                                {"width", result.width},
                                {"height", result.height},
                                {"rgba", result.rgba},
                                {"input_tokens", plan->tokens}});
        }
        catch (...) {
            error = std::current_exception();
        }
        finished = true;
        ready.release();
    }
    const char* next() {
        std::lock_guard guard(advance);
        check(!cancelled(), "cancelled", 499);
        check(!finished, "finished", 410);
        if (!worker.joinable()) {
            worker = std::jthread([this] { run(); });
        } else {
            paused = false;
            resume.release();
        }
        ready.acquire();
        paused = !finished;
        if (paused) {
            // Cancellation can win between the producer check and this pull.
            try {
                check_running();
            }
            catch (...) {
                state.store(State::cancelled);
                drain();
                throw;
            }
        } else {
            worker.join();
            const bool denied = release();
            if (error) {
                check(!cancelled(), "cancelled", 499);
                check_device_budget(!denied);
                std::rethrow_exception(error);
            }
        }
        return event.c_str();
    }
};
} // namespace embedded
