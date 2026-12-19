#pragma once
#include <Metal/Metal.hpp>
#include "../runtime/worker_memory.hpp"

namespace engine::gpu {
// Serialize check + allocation + reconciliation across the server's workers.
// The driver counter includes retained/in-flight resources and counts reused
// buffers only once. Standalone tools keep the original allocation path.
struct DeviceBudgetExceeded : std::runtime_error {
    DeviceBudgetExceeded() : std::runtime_error("Metal device budget") {}
};
template <bool signal_denial = false, class Allocate>
MTL::Buffer* budgeted_buffer(MTL::Device* device, uint64_t length, Allocate allocate) {
    auto& m = runtime::memory;
    if (!m.data) {
        return allocate();
    }
    runtime::WorkerMemory::Lease ledger(m, 0);
    if (!m.measure) {
        m.measure = []() -> uint64_t {
            auto current = NS::TransferPtr(MTL::CreateSystemDefaultDevice());
            if (!current) {
                throw std::runtime_error("Metal allocation counter unavailable");
            }
            return current->currentAllocatedSize();
        };
    }
    auto& w = m.data->workers[m.slot];
    w.current = m.exclusive(device->currentAllocatedSize());
    w.peak = std::max(w.peak, w.current);
    if (length > UINT64_MAX - w.current || !m.fits(w.current + length)) {
        w.denied = length;
        if constexpr (signal_denial) throw DeviceBudgetExceeded{};
        return nullptr;
    }
    auto* result = allocate();
    w.current = m.exclusive(device->currentAllocatedSize());
    w.peak = std::max(w.peak, w.current);
    if (result && !m.fits(w.current)) {
        w.denied = result->allocatedSize();
        result->release();
        w.current = m.exclusive(device->currentAllocatedSize());
        if constexpr (signal_denial) throw DeviceBudgetExceeded{};
        return nullptr;
    }
    return result;
}
} // namespace engine::gpu
