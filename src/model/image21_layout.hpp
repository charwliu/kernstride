#pragma once
#include "kernstride/container.hpp"

namespace engine::image21 {
inline constexpr auto layout_key = "kernstride_mlp_layout";
inline constexpr auto layout_name = "panel32-v1";

inline constexpr auto mma_key = "kernstride_dit_layout";
inline constexpr auto mma_name = "dot32-mma-v1";

template <class F>
void for_mma(F fn) {
    for (unsigned i = 0; i < 32; ++i) {
        auto block = "transformer_blocks." + std::to_string(i) + ".";
        for (auto name : {"to_q", "to_k", "to_v", "to_out.0"}) {
            fn(block + "attn." + name, 4096u, 4096u);
        }
        fn(block + "img_mlp.gate_layer", 12288u, 4096u);
        fn(block + "img_mlp.proj", 12288u, 4096u);
        fn(block + "img_mlp.out", 4096u, 12288u);
    }
}
inline std::vector<uint64_t> mma_shape(unsigned n, unsigned k) {
    return {n / 8, k / 256, 32, 8, 8};
}

template <class F>
void for_panels(bool q4, F fn) {
    for (unsigned i = 0; i < 32; ++i) {
        auto base = "transformer_blocks." + std::to_string(i) + ".img_mlp.";
        fn(base + "gate_layer", 12288u, 4096u);
        fn(base + "proj", 12288u, 4096u);
        if (!q4) {
            fn(base + "out", 4096u, 12288u);
        }
    }
}
inline std::vector<uint64_t> panel_shape(bool q4, unsigned n, unsigned k) {
    if (q4) {
        return {n / 32, k / 128, 64, 9};
    }
    return {n / 32, k, 32};
}
} // namespace engine::image21
