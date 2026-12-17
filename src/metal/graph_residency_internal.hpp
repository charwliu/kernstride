/** @file @brief Keep graph allocations resident between direct submissions.
 * Policy adapted from Splash 90755113 runtime/metal/Residency.hpp and
 * runtime/AwakeClock.hpp; see kernels/LICENSE.Splash and NOTICE.Splash.md.
 */
#pragma once
#include <Metal/Metal.hpp>
#include <chrono>
#include <condition_variable>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <system_error>
#include <thread>
#include <time.h>
#include "device_budget.hpp"
#include "kernstride/error.hpp"

namespace engine::gpu::detail {
/** @brief One context-wide set, requested off the encoding thread every 500 ms.
 * Never attach this set to a queue: that would make every command wait for
 * all model allocations, including allocations it does not read.
 */
class GraphResidency final {
    NS::SharedPtr<MTL::ResidencySet> set_;
    NS::SharedPtr<MTL::CommandQueue> kick_queue_;
    NS::SharedPtr<MTL::Buffer> kick_target_;
    std::mutex mutex_;
    std::condition_variable_any wake_;
    std::map<const MTL::Buffer*, size_t> references_;
    uint64_t last_use_ = 0;
    const uint64_t keep_alive_;
    bool held_ = false;
    std::jthread heartbeat_;

    static uint64_t now() noexcept {
        return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    }
    void use_locked() {
        last_use_ = now();
        if (!held_) {
            held_ = true;
            set_->requestResidency();
            wake_.notify_all();
        }
    }
    void remove_locked(const MTL::Buffer* buffer) noexcept {
        const auto it = references_.find(buffer);
        if (it == references_.end()) {
            return;
        }
        if (--it->second == 0) {
            set_->removeAllocation(buffer);
            references_.erase(it);
        }
    }
    // Metal applies endResidency at the next GPU operation. A separate
    // control queue releases idle memory without touching model state.
    void apply_end_locked() noexcept {
        const auto command = NS::RetainPtr(kick_queue_->commandBuffer());
        if (!command || !command->retainedReferences()) {
            return;
        }
        auto* blit = command->blitCommandEncoder();
        if (!blit) {
            return;
        }
        blit->fillBuffer(kick_target_.get(), NS::Range::Make(0, 4), 0);
        blit->endEncoding();
        command->commit();
    }
    void beat(std::stop_token stop) {
        std::unique_lock lock(mutex_);
        while (!stop.stop_requested()) {
            wake_.wait(lock, stop, [&] { return held_; });
            if (stop.stop_requested()) {
                break;
            }
            const auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
            if (now() - last_use_ >= keep_alive_) {
                held_ = false;
                set_->endResidency();
                apply_end_locked();
            } else {
                set_->requestResidency();
                wake_.wait_for(lock, stop, std::chrono::milliseconds(500), [] { return false; });
            }
        }
    }

public:
    explicit GraphResidency(MTL::Device* device, std::chrono::nanoseconds keep_alive = std::chrono::seconds(600)) :
        keep_alive_(static_cast<uint64_t>(keep_alive.count())) {
        require(device && keep_alive.count() > 0, ErrorCode::invalid_argument, "Graph residency lifetime");
        const auto descriptor = NS::TransferPtr(MTL::ResidencySetDescriptor::alloc()->init());
        descriptor->setInitialCapacity(1024);
        NS::Error* error = nullptr;
        set_ = NS::TransferPtr(device->newResidencySet(descriptor.get(), &error));
        kick_queue_ = NS::TransferPtr(device->newCommandQueue());
        kick_target_ = NS::TransferPtr(
            budgeted_buffer(device, 4, [&] { return device->newBuffer(4, MTL::ResourceStorageModePrivate); }));
        require(set_ && !error && kick_queue_ && kick_target_,
                ErrorCode::resource_limit,
                "Metal graph residency allocation");
        try {
            heartbeat_ = std::jthread([this](std::stop_token stop) { beat(stop); });
        }
        catch (const std::system_error&) {
            fail(ErrorCode::resource_limit, "Metal graph residency heartbeat thread");
        }
    }
    GraphResidency(const GraphResidency&) = delete;
    GraphResidency& operator=(const GraphResidency&) = delete;
    ~GraphResidency() {
        heartbeat_.request_stop();
        wake_.notify_all();
        if (heartbeat_.joinable()) {
            heartbeat_.join();
        }
        if (held_) {
            set_->endResidency(); // Destruction must not start GPU work.
        }
    }
    /** @brief Register unique graph buffers, reference-counted across plans. */
    void retain(std::span<const MTL::Buffer* const> buffers) {
        std::lock_guard lock(mutex_);
        size_t retained = 0;
        try {
            for (const auto* buffer : buffers) {
                auto [it, first] = references_.try_emplace(buffer, 0);
                ++it->second;
                ++retained;
                if (first) {
                    set_->addAllocation(buffer);
                }
            }
        }
        catch (...) {
            for (size_t i = 0; i < retained; ++i) {
                remove_locked(buffers[i]);
            }
            set_->commit();
            throw;
        }
        set_->commit();
        use_locked();
    }
    /** @brief Remove before graph buffers or their NoCopy mappings are freed. */
    void release(std::span<const MTL::Buffer* const> buffers) noexcept {
        std::lock_guard lock(mutex_);
        for (const auto* buffer : buffers) {
            remove_locked(buffer);
        }
        set_->commit();
    }
    void use() {
        std::lock_guard lock(mutex_);
        use_locked();
    }
    size_t allocation_count() {
        std::lock_guard lock(mutex_);
        return references_.size();
    }
    bool requested() {
        std::lock_guard lock(mutex_);
        return held_;
    }
    static std::shared_ptr<GraphResidency> create(MTL::Device* device) {
        if (__builtin_available(macOS 15.0, *)) {
            return std::make_shared<GraphResidency>(device);
        }
        return {};
    }
};
} // namespace engine::gpu::detail
