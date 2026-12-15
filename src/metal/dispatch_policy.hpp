#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string_view>
#include <unistd.h>
#include "kernels/Gguf.h"
#include "kernstride/graph.hpp"
namespace engine::gpu::detail {
struct DispatchPolicy {
    std::string_view gpu;
    uint32_t cores;
    constexpr bool apple9_register() const {
        return gpu.starts_with("Apple M4");
    }
    constexpr bool short_register(uint32_t rows, uint32_t maximum, bool tree) const {
        return rows && rows <= maximum && (rows == 1 || tree) && apple9_register();
    }
    static constexpr bool sparse(uint32_t history, uint32_t rows, uint32_t block = 4, uint32_t count = 512) {
        return (uint64_t(history) + rows) / block > count;
    }
    constexpr uint32_t tiled_apple9_register_splits(uint32_t rows, uint32_t columns) const {
        const uint64_t tiles = rows / GGUF_TILE_COLUMNS;
        constexpr std::array tiers{std::array{4u, 256u, 8u}, std::array{32u, 1024u, 8u}, std::array{3u, 512u, 16u}};
        uint32_t splits = 1;
        while ((columns / 32) % (2 * splits) == 0 && std::ranges::any_of(tiers, [&](auto tier) {
                   return splits < tier[2] && tiles * splits < uint64_t{tier[0]} * cores &&
                          columns / (2 * splits) >= tier[1];
               })) {
            splits *= 2;
        }
        return splits;
    }

    constexpr uint32_t tiled_column_splits(uint32_t rows, uint32_t columns, uint32_t bits16) const {
        const uint32_t tiles = rows / GGUF_COLUMN_COLUMNS;
        uint32_t splits = 1;
        while (splits < 8 && uint64_t{tiles} * splits * bits16 < uint64_t{72} * cores &&
               columns / (2 * splits) >= 512 && (columns / 32) % (2 * splits) == 0) {
            splits *= 2;
        }
        return splits;
    }

    constexpr uint32_t staged_splits(uint64_t grid, uint32_t columns) const {
        // KernelCalibration's Apple9 staged tiers: {4,256,8}, {32, 1024,8}.
        uint32_t splits = 1;
        while ((columns / 32) % (2 * splits) == 0 && splits < 8 &&
               ((grid * splits < 4ull * cores && columns / (2 * splits) >= 256) ||
                (grid * splits < 32ull * cores && columns / (2 * splits) >= 1024))) {
            splits *= 2;
        }
        return splits;
    }
    constexpr bool
    narrow_prefill(uint32_t family, uint32_t rows, uint32_t columns, uint32_t projected, bool low) const {
        const uint32_t row_tiles = (rows - 1) / GGUF_PREFILL_ROWS + 1;
        // On large GPUs, double the grid width when the regular tile supplies
        // fewer than two threadgroups per core. The fused SiLU uses the same MMA.
        const bool large = (family == 9 && cores > 20) || (family == 10 && cores >= 32);
        const bool underfilled = uint64_t{row_tiles} * (projected / GGUF_TILE_COLUMNS) < 2u * cores;
        // On M4 Max, full wide Q8 tiles also benefit from stepping K by 128
        // instead of 64. This halves the number of staging iterations.
        const bool wide_prefill = family == 9 && cores == 40 && !low && rows >= 1024 && rows % GGUF_PREFILL_ROWS == 0 &&
                                  columns >= 2048 && projected >= 2048;
        return large && columns % GGUF_PREFILL_NARROW_STEP == 0 && (underfilled || wide_prefill);
    }
    static void use(const graph::Key& key, uint32_t history, uint32_t rows, uint32_t active) {
        auto root = std::getenv("KS_WORKER_PLANS");
        if (!root) {
            return;
        }
        auto path = std::string(root) + "/dispatch-" + std::to_string(getpid()) + ".tsv";
        auto f = std::fopen(path.c_str(), "a");
        if (!f) {
            throw std::runtime_error("dispatch log unavailable");
        }
        std::fprintf(f, "use\t%s\t%u\t%u\t%u\n", key.execution_profile.c_str(), history, rows, active);
        if (std::fclose(f)) {
            throw std::runtime_error("dispatch log write");
        }
    }
    // A private per-worker trace. No prompts, addresses or buffer contents.
    void record(const graph::Description& desc) const {
        auto root = std::getenv("KS_WORKER_PLANS");
        if (!root) {
            return;
        }
        auto path = std::string(root) + "/dispatch-" + std::to_string(getpid()) + ".tsv";
        auto f = std::fopen(path.c_str(), "a");
        if (!f) {
            throw std::runtime_error("dispatch log unavailable");
        }
        std::fprintf(f,
                     "plan\t%.*s\t%u\t%s\t%s\t%llu\n",
                     int(gpu.size()),
                     gpu.data(),
                     cores,
                     desc.key.execution_profile.c_str(),
                     desc.key.math_profile.c_str(),
                     (unsigned long long)desc.key.capacity);
        size_t index = 0;
        for (auto& node : desc.nodes) {
            if (auto* k = std::get_if<graph::Kernel>(&node.operation)) {
                auto g = k->groups, t = k->threads;
                std::fprintf(f,
                             "%zu\t%s\t%u,%u,%u\t%u,%u,%u\t%s\t%s\n",
                             index,
                             k->function.c_str(),
                             g[0],
                             g[1],
                             g[2],
                             t[0],
                             t[1],
                             t[2],
                             k->indirect ? "indirect" : "direct",
                             k->concurrent ? "concurrent" : "serial");
            }
            ++index;
        }
        if (std::fclose(f)) {
            throw std::runtime_error("dispatch log write");
        }
    }
};
} // namespace engine::gpu::detail
