/** @file @brief SDK residency reference counts, idle release and owner lifetime. */
#include <algorithm>
#include <array>
#include <cstring>
#include <iostream>
#include "../../src/metal/graph_residency_internal.hpp"
using namespace engine;
void check_graph_residency() {
    if (__builtin_available(macOS 15.0, *)) {
        const auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        const auto device = NS::TransferPtr(MTL::CreateSystemDefaultDevice());
        require(bool(device), ErrorCode::unsupported, "Metal residency test device");
        const auto a = NS::TransferPtr(device->newBuffer(16, MTL::ResourceStorageModeShared));
        const auto b = NS::TransferPtr(device->newBuffer(32, MTL::ResourceStorageModeShared));
        require(a && b, ErrorCode::resource_limit, "Metal residency test buffers");
        std::memset(a->contents(), 0xa5, 16);
        std::memset(b->contents(), 0x5a, 32);
        auto residency = std::make_shared<gpu::detail::GraphResidency>(device.get(), std::chrono::milliseconds(30));
        const std::array<const MTL::Buffer*, 2> first{a.get(), b.get()};
        const std::array<const MTL::Buffer*, 1> second{a.get()};
        residency->retain(first);
        residency->retain(second);
        require(residency->allocation_count() == 2 && residency->requested(), ErrorCode::numerical,
                "Residency did not retain shared graph allocations");
        residency->release(first);
        require(residency->allocation_count() == 1, ErrorCode::numerical,
                "Residency removed another graph's shared allocation");
        for (uint32_t i = 0; i < 300 && residency->requested(); ++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        require(!residency->requested(), ErrorCode::numerical, "Idle graph residency did not expire");
        residency->use();
        require(residency->requested(), ErrorCode::numerical, "Residency did not resume after idle");
        residency->release(second);
        require(residency->allocation_count() == 0, ErrorCode::numerical, "Graph residency leaked allocations");
        residency.reset(); // A held heartbeat must stop before its owners are freed.
        require(std::ranges::all_of(std::span(static_cast<const uint8_t*>(a->contents()), 16),
                                   [](auto value) { return value == 0xa5; }) &&
                    std::ranges::all_of(std::span(static_cast<const uint8_t*>(b->contents()), 32),
                                       [](auto value) { return value == 0x5a; }),
                ErrorCode::numerical, "Residency release changed model buffer contents");
    }
}


int main() {
    try {
        check_graph_residency();
        std::cout << "Metal graph residency ownership and idle release verified\n";
        return 0;
    } catch (const Failure& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
