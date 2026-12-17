/** @file @brief Shared lowering for tiled causal scaled dot-product attention. */
#pragma once

#include <bit>
#include <cmath>
#include <format>
#include <optional>
#include "kernstride/graph.hpp"

namespace engine::gpu::detail {

struct CausalSdpaShape {
    uint32_t tokens, heads, kv_heads, width, capacity;
    float scale;
};

enum class CausalSdpaMath {
    online,
    ordered_bf16_probabilities
};

// Bound threadgroup storage for the ordered 1K prefill path.
inline constexpr uint32_t ordered_sdpa_capacity = 1152;
inline constexpr uint32_t ordered_sdpa_kv_tile = 16;

/** @brief Build a fused SDPA kernel for contiguous F32 Q/O.
 * Online SDPA reads F16 K/V. Ordered SDPA reads packed BF16 K/V from the Metal Tensor builder.
 * Without pending bindings, position indexes the first query in the populated KV cache.
 * With pending bindings, the cache holds the prefix and pending K/V starts at position.
 */
inline graph::Kernel causal_sdpa_f16_kernel(CausalSdpaShape shape, std::array<graph::Binding, 6> buffers,
                                            std::optional<std::array<graph::Binding, 2>> pending = {},
                                            CausalSdpaMath math = CausalSdpaMath::online) {
    const auto [tokens, heads, kv_heads, width, capacity, scale] = shape;
    const bool ordered = math == CausalSdpaMath::ordered_bf16_probabilities;
    const auto q_bytes = checked_mul(uint64_t{tokens} * heads, uint64_t{width} * sizeof(float));
    const auto kv_stride = uint64_t{kv_heads} * width * sizeof(uint16_t);
    const uint64_t kv_rows =
        ordered ? ((uint64_t{capacity} + ordered_sdpa_kv_tile - 1) / ordered_sdpa_kv_tile) * ordered_sdpa_kv_tile
                : capacity;
    require(tokens && heads && kv_heads && heads % kv_heads == 0 && width && width <= 256 && width % 32 == 0 &&
                std::isfinite(scale) && scale > 0 && capacity &&
                (pending ? tokens <= UINT32_MAX - capacity : tokens <= capacity) && q_bytes == buffers[0].bytes &&
                q_bytes == buffers[4].bytes && buffers[1].bytes == buffers[2].bytes &&
                buffers[1].bytes >= checked_mul(kv_rows, kv_stride) && buffers[3].bytes == sizeof(uint32_t) &&
                buffers[5].bytes == sizeof(uint32_t) &&
                (!pending ||
                 ((*pending)[0].bytes == checked_mul(tokens, kv_stride) && (*pending)[1].bytes == (*pending)[0].bytes)),
            ErrorCode::invalid_argument,
            "Metal Tensor causal SDPA shape");
    require(!ordered || (!pending && width == 256 && capacity <= ordered_sdpa_capacity),
            ErrorCode::unsupported,
            "Ordered tiled SDPA requires a populated 256-wide cache of at most 1152 positions");
    std::vector<graph::Binding> bindings(buffers.begin(), buffers.end());
    for (uint32_t i = 0; i < buffers.size(); ++i) {
        bindings[i].index = i;
    }
    if (pending) {
        (*pending)[0].index = 7;
        (*pending)[1].index = 8;
        bindings.insert(bindings.end(), pending->begin(), pending->end());
    }
    const std::array words{tokens, heads, kv_heads, width, capacity, std::bit_cast<uint32_t>(scale)};
    const auto params = std::as_bytes(std::span(words));
    const auto function = ordered ? "tensor_causal_sdpa_ordered_packed_1152"
                                  : std::format("tensor_causal_sdpa_f16_d{}{}", width, pending ? "_pending" : "");
    const uint32_t query_tile = ordered ? 8 : 32;
    return {function,
            std::move(bindings),
            {{6, {params.begin(), params.end()}}},
            {heads, (tokens - 1) / query_tile + 1, 1},
            {128, 1, 1},
            {}};
}

} // namespace engine::gpu::detail
