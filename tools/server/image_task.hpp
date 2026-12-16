#pragma once
#include "../../src/metal/qwen/image_runtime.hpp"

namespace embedded {
using namespace ks;
inline engine::image::Plan prepare_image(const engine::image::Model& model, KSTask task, const KSImageRequest& r) {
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
    return model.prepare(std::move(q), edit);
}

// Keep image execution single-flight. Progress is a rendezvous, so cancelling
// after step N prevents step N+1 and the final atomic publication.
struct ImageTask {

    std::shared_ptr<const engine::image::Plan> plan;
    std::chrono::steady_clock::time_point expiry = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    std::atomic<bool> cancelled = false;
    std::mutex advance;
    std::binary_semaphore ready{0}, resume{0};
    bool finished = false, paused = false, owns = false;
    S event;
    std::exception_ptr error;
    std::jthread worker;
    ImageTask(std::shared_ptr<const engine::image::Plan> p, const std::function<void()>& validate) :
        plan(std::move(p)) {
        // Runtime::admit_media holds the admission mutex.
        for (;;) {
            {
                SharedMemory::Lease lock(shared_memory, 0);
                auto& h = *shared_memory.data;
                auto& image = h.workers[8];
                check(!image.planned, "image task busy", 429);
                check_device_budget(plan->bytes <= h.device_limit - h.expert_size);
                check(plan->bytes <= h.budget - sizeof(h) - h.capacity - h.workers[10].charge(),
                      "image memory budget",
                      503);
                uint64_t used = h.preview_device;
                for (auto& w : h.workers) {
                    used += std::max(w.current, w.planned);
                }
                if (h.reserved() <= h.budget - plan->bytes && used <= h.device_limit - plan->bytes) {
                    validate();
                    image.planned = plan->bytes;
                    owns = true;
                    return;
                }
            }
            // Closing a worker takes the accounting lock independently.
            if (!evict_idle_speech() && !runtime.evict_language()) {
                throw Error("image memory budget", 503, "memory_busy");
            }
        }
    }
    void release() {
        if (owns) {
            std::lock_guard admission(runtime.mutex);
            runtime.media_busy[0] = false;
            runtime.queue.released();
            SharedMemory::Lease lock(shared_memory, 0);
            shared_memory.data->workers[8] = {};
            owns = false;
            runtime.changed.notify_all();
        }
    }
    ~ImageTask() {
        cancel();
    }
    void cancel() {
        // A pending next() may be waiting for a device step. Signal before
        // taking its lock, then drain any outstanding progress rendezvous.
        cancelled = true;
        std::lock_guard guard(advance);
        if (paused) {
            paused = false;
            resume.release();
        }
        if (worker.joinable()) {
            worker.join();
        }
        release();
    }
    void run() noexcept {
        try {
            plan->verify();
            auto result =
                plan->execute({[this] { return cancelled.load(); },
                               [this](unsigned i, unsigned n) {
                                   event = serialize(O{{"type", "image.progress"}, {"completed", i}, {"total", n}});
                                   ready.release();
                                   resume.acquire();
                                   check(!cancelled, "cancelled", 499);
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
        check(!cancelled, "cancelled", 499);
        check(!finished, "finished", 410);
        if (!worker.joinable()) {
            worker = std::jthread([this] { run(); });
        } else {
            paused = false;
            resume.release();
        }
        ready.acquire();
        paused = !finished;
        if (finished) {
            worker.join();
            release();
            if (error) {
                check(!cancelled, "cancelled", 499);
                std::rethrow_exception(error);
            }
        }
        return event.c_str();
    }
};
} // namespace embedded
