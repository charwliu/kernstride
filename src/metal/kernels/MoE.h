#pragma once

// Expert grid and tile ABI adapted from the corresponding Splash header.
#include "Gguf.h"

struct MoeTileDescriptor {
    uint32_t expert;
    uint32_t rows;
    uint32_t first_row;
};

inline uint32_t moe_matmul_rows(uint32_t rows, uint32_t tile_rows) {
    const uint32_t matmul = rows <= 8 ? 8u : rows <= 16 ? 16u : rows <= 32 ? 32u : tile_rows;
    return matmul < tile_rows ? matmul : tile_rows;
}

template <typename Tiles>
inline bool moe_column_tile(Tiles tiles, uint32_t t) {
    return tiles[t].rows <= GGUF_COLUMN_ROWS && (t == 0 || tiles[t - 1].expert != tiles[t].expert);
}

#define MOE_NARROW_ROWS 16u
#define MOE_TILES_ALL 0u

struct MoeTileCount {
    uint32_t tiles;
    uint32_t resident;
    uint32_t gate_up_grid[3];
    uint32_t down_grid[3];
    uint32_t resident_gate_up_grid[3];
    uint32_t resident_down_grid[3];
    uint32_t loaded_gate_up_grid[3];
    uint32_t loaded_down_grid[3];
    uint32_t chained_grid[3];
};

struct MoeGgufGateUpParams {
    uint32_t input_size;
    uint32_t output_size; // per expert
    uint32_t experts;
    uint32_t gate_routed_format;
    uint32_t gate_shared_format;
    uint32_t up_routed_format;
    uint32_t up_shared_format;
    uint32_t floor_slots;
    uint32_t chunk_slots;
    uint32_t tiles; // MOE_TILES_*
    uint32_t input_rows;
    uint32_t routes_per_row;
};

struct MoeAffineDownParams {
    uint32_t output_size;
    uint32_t input_size;
    uint32_t experts;
    uint32_t routed_format;
    uint32_t shared_format;
};

static_assert(sizeof(MoeTileDescriptor) == 12);
static_assert(sizeof(MoeTileCount) == 92);
static_assert(sizeof(MoeGgufGateUpParams) == 48);
static_assert(sizeof(MoeAffineDownParams) == 20);
