#pragma once
#include <algorithm>
#include <span>
#include "tensor_image.hpp"

namespace engine::gpu {
enum class PatchOrder {
    CTHW,
    THWC
};

// Patch columns must match the raster produced by the caller. Reorder the
// weights once at load time, never the activation rows during inference.
struct PatchLayout {
    PatchOrder source, raster;
    static constexpr unsigned columns = 3 * 2 * 16 * 16;
    static std::vector<uint64_t> shape(PatchOrder order) {
        return order == PatchOrder::CTHW ? std::vector<uint64_t>{1152, 3, 2, 16, 16}
                                         : std::vector<uint64_t>{1152, 2, 16, 16, 3};
    }
    void pack(std::span<const std::byte> input, std::span<uint16_t> output) const {
        ensure(input.size() == output.size_bytes() && output.size() == 1152 * columns, "Patch weight extent");
        if (source == raster) {
            std::memcpy(output.data(), input.data(), input.size());
            return;
        }
        for (size_t row = 0; row < output.size(); row += columns) {
            for (unsigned c = 0; c < 3; ++c) {
                for (unsigned p = 0; p < 512; ++p) {
                    const auto a = row + c * 512 + p, b = row + p * 3 + c;
                    const auto i = source == PatchOrder::CTHW ? a : b;
                    const auto j = raster == PatchOrder::CTHW ? a : b;
                    std::memcpy(&output[j], input.data() + i * 2, 2);
                }
            }
        }
    }
};

struct PatchGrid {
    Buffer patches;
    unsigned width, height;
    PatchOrder order;
};

template <size_t Taps>
struct ViTConfig {
    std::string prefix;
    PatchLayout layout;
    unsigned output;
    std::array<unsigned, Taps> deepstack;
    bool packed_positions = false;
};

// One command buffer for all segments. Slot zero is the final merger, followed
// by independent outputs in tap order. The caller owns the checkpoint and any
// NoCopy mappings until batch() completes.
template <size_t Taps, class Weights>
std::array<ImageTensor::View, 1 + Taps>
encode_vit(ImageTensor& t, Weights& weights, const ViTConfig<Taps>& cfg, std::span<const PatchGrid> grids) {
    using View = ImageTensor::View;
    using Segment = std::array<unsigned, 4>;
    constexpr unsigned d = 1152, merged = 4 * d, ff = 4304, depth = 27;
    ensure(!grids.empty() && cfg.output && cfg.output <= merged && !(cfg.output % 16), "ViT configuration");
    unsigned previous = 0;
    for (auto tap : cfg.deepstack) {
        ensure(tap >= previous && tap < depth, "ViT taps must be distinct and ordered");
        previous = tap + 1;
    }
    unsigned n = 0, longest = 0;
    for (const auto& [patches, w, h, order] : grids) {
        ensure(order == cfg.layout.raster && w && h && !(w % 2) && !(h % 2) && uint64_t(w) * h <= 8192 - n &&
                   patches.get() && patches->length() >= size_t(w) * h * PatchLayout::columns * 2,
               "ViT patch grid");
        n += w * h;
        longest = std::max(longest, w * h);
    }
    ensure(longest * sizeof(float) <= t.device->maxThreadgroupMemoryLength(), "ViT attention scratch");
    std::array<View, 1 + Taps> result;
    t.batch([&] {
        auto segments = t.buffer(n * sizeof(Segment));
        auto x = t.temp(n * d * 2), norm = t.temp(n * d * 2);
        const auto patch = cfg.prefix + "patch_embed.proj.";
        auto kernel = weights.get(patch + "weight", PatchLayout::shape(cfg.layout.raster));
        auto bias = weights.get(patch + "bias", {d});
        const auto position = cfg.prefix + "pos_embed";
        auto table = cfg.packed_positions ? t.gather_q4(weights.projection(position, d, 2304), d, 2304)
                                          : weights.get(position + ".weight", {2304, d});
        unsigned offset = 0;
        for (const auto& grid : grids) {
            const auto w = grid.width, h = grid.height;
            const unsigned rows = w * h;
            const auto bytes = size_t(offset) * d * 2;
            std::fill_n(static_cast<Segment*>(segments->contents()) + offset, rows, Segment{offset, rows, w, h});
            t.linear(grid.patches, kernel, bias, x, rows, PatchLayout::columns, d, 0, {}, bytes);
            // Keep grid extents uniform to preserve interpolation rounding under Metal fast math.
            t.run("grid_position", {table, x}, {w, h, d, 48}, rows * d, 128, 0, bytes);
            offset += rows;
        }
        auto normalize = [&](const std::string& key, unsigned width) {
            t.run("normalize",
                  {x, weights.get(key + ".weight", {width}), weights.get(key + ".bias", {width}), norm},
                  {width},
                  n * d / width * 32,
                  32);
        };
        // QKV, expanded MLP and merger intermediates have disjoint lifetimes.
        // Reuse one BF16 workspace. Packed projections retain their arena leases.
        View workspace;
        auto project = [&](const std::string& key,
                           View input,
                           unsigned rows,
                           unsigned k,
                           unsigned m,
                           unsigned activation,
                           View residual = {},
                           bool keep = false) {
            if constexpr (requires { weights.observe(key, input, rows, k); }) {
                weights.observe(key, input, rows, k);
            }
            const auto& weight = weights.projection(key, k, m);
            auto b = weights.get(key + ".bias", {m});
            if (weight.scales || keep) {
                return t.project_weight(input, weight, rows, k, m, activation, b, residual);
            }
            if (!residual && !workspace) {
                workspace = t.temp(n * ff * 2);
            }
            auto output = residual ? residual : workspace;
            t.linear(input,
                     weight.view,
                     b,
                     output,
                     rows,
                     k,
                     m,
                     activation,
                     residual ? *residual.storage : Buffer{},
                     0,
                     weight.offset);
            return output;
        };
        auto merge = [&](const std::string& prefix, unsigned width) {
            normalize(prefix + "norm", width);
            auto a = project(prefix + "linear_fc1", norm, n / 4, merged, merged, 2);
            return project(prefix + "linear_fc2", a, n / 4, merged, cfg.output, 0, {}, true);
        };
        size_t tap = 0;
        for (unsigned i = 0; i < depth; ++i) {
            const auto p = cfg.prefix + "blocks." + std::to_string(i) + ".";
            normalize(p + "norm1", d);
            auto qkv = project(p + "attn.qkv", norm, n, d, 3 * d, 0);
            t.run("spatial_rotary", {qkv, segments}, {0, 0, d, 72}, n * d);
            t.run("full_attention", {qkv, norm, segments}, {n, 16, d, 72}, n * 16 * 32, 32, longest * 4);
            x = project(p + "attn.proj", norm, n, d, d, 0, x);
            normalize(p + "norm2", d);
            auto hidden = project(p + "mlp.linear_fc1", norm, n, d, ff, 1);
            x = project(p + "mlp.linear_fc2", hidden, n, ff, d, 0, x);
            if (tap < Taps && i == cfg.deepstack[tap]) {
                result[1 + tap] = merge(cfg.prefix + "deepstack_merger_list." + std::to_string(tap) + ".", merged);
                ++tap;
            }
        }
        result[0] = merge(cfg.prefix + "merger.", d);
    });
    return result;
}
} // namespace engine::gpu
