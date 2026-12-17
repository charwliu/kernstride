// Adapted from Splash runtime/metal/kernels/shared/moe_gguf.metal.
#pragma clang fp reassociate(off)
#include "kernels/moe_gguf_expert_tile.h"
#include "kernels/split_reduce.h"

// Specialize the staged walk and the out-of-line column dot together.
template <class Routed>
struct ExpertFormats {
    template <class Body>
    void operator()(uint format, Body body) const {
        if (format == GGUF_FMT_AF8G128) {
            body(FmtAF8G128());
        } else {
            body(Routed());
        }
    }
};

struct MoeSiluGate {
    static float value(float up, float gate) {
        return up * tiled_silu(gate);
    }
};
// The input rows of a column tile's live rows: its grouped rows, or a narrow step's rows in place
// (moe_expert_gguf_gate_up).
struct MoeColumnRows {
    device bfloat* row[GGUF_COLUMN_ROWS];
};
// The gate/up pass's column tile (moe_column_tile): a simdgroup's sums of its 32 columns over groups [g_begin, g_end)
// of K, out of line: inlined in every format, it grew the 32-row kernel until a 10-core M4 (Apple9) under shader
// validation summed one element of the staged accumulator wrongly, the same kernel right without validation.
template <class Formats>
__attribute__((noinline)) void
moe_gate_up_column(MoeColumnRows x, uint rows, uint K, MoeGgufSegment s, uint column, uint g_begin, uint g_end,
                   threadgroup half2* table, thread float (&sums)[GGUF_COLUMN_ROWS]) {
    Formats()(s.format, [&](auto f) {
        column_dot_rows<decltype(f), GGUF_COLUMN_ROWS>(
            [&](uint r) { return x.row[r]; }, rows, K, s.w0, s.w1, s.meta, column, g_begin, g_end, table, sums);
    });
}
// A gate/up simdgroup's staged tile of R rows in format F over steps [step_begin, step_end) of K
// (moe_expert_gguf_gate_up), out of line as the column tile is, parking its sums in `park`, its stage, which its
// loop no longer reads: times `scale` as bf16 where it sums all of K, as they are in fp32 where it sums a partition
// (Partial). Inlined in the pass, a 10-core M4 (Apple9) under shader validation summed one element of the shared
// expert's staged accumulator wrongly once the pass decoded its formats alone (moe_formats).
template <class F, ushort R, bool Partial>
__attribute__((noinline)) void
moe_gate_up_staged(device bfloat* x, MoeGgufSegment s, float scale, uint K, uint origin, threadgroup half* my,
                   threadgroup half2* table, uint simd_lane, uint step_begin, uint step_end) {
    auto acc = staged_accumulator<R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(x, K, my);
    gguf_zero(acc);
    staged_accumulate<F, R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(
        x, s.w0, s.w1, s.meta, K, origin, my, table, simd_lane, step_begin, step_end, step_begin, acc);
    if constexpr (Partial) {
        gguf_elements(acc, [&](uint row, uint column, float v) {
            reinterpret_cast<threadgroup float*>(my)[row * GGUF_STAGED_COLUMNS + column] = v;
        });
    } else {
        gguf_elements(acc, [&](uint row, uint column, float v) {
            reinterpret_cast<threadgroup bfloat*>(my)[row * GGUF_STAGED_COLUMNS + column] = bfloat(v * scale);
        });
    }
}
// The gate and up passes in one over a tile's K partitions (Partitions, MoeConfig::gateUpPartitions, downPartitions):
// threadgroup (x, y) runs 2 * Partitions simdgroups on the same 32 columns of tile y, simdgroup s the gate (s % 2 == 0)
// or the up of partition s / 2 of K (moe_partition_first), each in its own stage. One partition: the gate simdgroup
// parks bf16 of its sums times its scale in its stage (`gate`), and the up simdgroup writes Activation::value of its
// own and the gate's. More: every simdgroup parks its fp32 sums in its stage, and after a barrier the partition-0 gate
// simdgroup parks bf16 of the partitions' sum in order times its scale past the sums it read (`gate`, a stage's
// second half), and after another the partition-0 up simdgroup writes the activation of its partitions' sum.
template <ushort Rows, ushort Tables, uint Shared, class Activation, ushort Partitions, class Formats>
inline void
moe_expert_gguf_gate_up(device bfloat* input, device const MoeTileDescriptor* tiles, device const uint* tile_count,
                        device uchar* grw, device uchar* grm, device uchar* urw, device uchar* urm, device uchar* gsw,
                        device uchar* gsm, device uchar* usw, device uchar* usm, device bfloat* output,
                        device const uint* grouped_routes, constant MoeGgufGateUpParams& p, uint2 group, uint simd_lane,
                        uint simd_group, threadgroup half* stage, threadgroup half2* tl) {
    const uint t = group.y;
    if (t >= tile_count[0]) {
        return;
    }
    const MoeTileDescriptor tile = tiles[t];
    const bool up = simd_group % 2 == 1;
    const uint partition = simd_group / 2;
    const auto gs = affine_expert_segment(tile.expert,
                                          p.experts,
                                          p.input_size,
                                          p.output_size,
                                          grw,
                                          grm,
                                          gsw,
                                          gsm,
                                          p.gate_routed_format,
                                          p.gate_shared_format);
    const auto us = affine_expert_segment(tile.expert,
                                          p.experts,
                                          p.input_size,
                                          p.output_size,
                                          urw,
                                          urm,
                                          usw,
                                          usm,
                                          p.up_routed_format,
                                          p.up_shared_format);
    const uint thread_index = simd_group * 32 + simd_lane;
    bool tables = false;
    Formats()(gs.format, [&](auto f) {
        tables |= quant_pair_entries<decltype(f)>(tl, thread_index, Partitions * GGUF_STAGED_THREADS);
    });
    if constexpr (Tables == 2) {
        Formats()(us.format, [&](auto f) {
            tables |= quant_pair_entries<decltype(f)>(
                tl + kQuantPairTableEntries, thread_index, Partitions * GGUF_STAGED_THREADS);
        });
    }
    if (tables) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const MoeGgufSegment s = up ? us : gs;
    const float scale = 1.f;
    threadgroup half2* table = tl + (Tables == 2 && up ? kQuantPairTableEntries : 0);
    const uint K = p.input_size, N = p.output_size;
    const uint steps = K / GGUF_STAGED_STEP, first = moe_partition_first(steps, partition, Partitions),
               last = moe_partition_first(steps, partition + 1, Partitions);
    // The input row of the tile's live row `row`: of its grouped row, or a narrow step's row of its route in place.
    const auto input_row = [&](uint row) -> uint {
        return p.input_rows ? grouped_routes[tile.first_row + row] / p.routes_per_row : tile.first_row + row;
    };
    const ulong out = ulong(tile.first_row) * N;
    const uint origin = group.x * GGUF_STAGED_COLUMNS;
    threadgroup half* my = stage + simd_group * kStagedSimdgroupStage;
    threadgroup bfloat* gate =
        reinterpret_cast<threadgroup bfloat*>(stage + (Partitions > 1 ? kStagedSimdgroupStage / 2 : 0));
    // The tile's live rows, live row `row` at sum row at(row): the gate's sums times its scale parked as bf16, then
    // the up's activation written.
    const auto finish = [&](uint rows, auto sum, auto at) {
        if (partition == 0 && !up) {
            for (uint row = 0; row < rows; ++row) {
                gate[at(row) * GGUF_STAGED_COLUMNS + simd_lane] = bfloat(sum(at(row)) * scale);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (partition == 0 && up) {
            for (uint row = 0; row < rows; ++row) {
                output[out + ulong(row) * N + origin + simd_lane] = bfloat(Activation::value(
                    float(bfloat(sum(at(row)) * scale)), float(gate[at(row) * GGUF_STAGED_COLUMNS + simd_lane])));
            }
        }
    };
    const auto parked = [&](uint row) { return moe_partition_total<Partitions>(stage, up ? 1 : 0, row, simd_lane); };
    if ((p.input_rows && tile.rows <= GGUF_COLUMN_ROWS) || moe_column_tile(tiles, t)) {
        MoeColumnRows x;
        for (uint row = 0; row < GGUF_COLUMN_ROWS; ++row) {
            x.row[row] = input + ulong(input_row(min(row, tile.rows - 1))) * K;
        }
        float sums[GGUF_COLUMN_ROWS];
        moe_gate_up_column<Formats>(x, tile.rows, K, s, origin + simd_lane, first, last, table, sums);
        if constexpr (Partitions > 1) {
            for (uint row = 0; row < tile.rows; ++row) {
                reinterpret_cast<threadgroup float*>(my)[row * GGUF_STAGED_COLUMNS + simd_lane] = sums[row];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            finish(tile.rows, parked, [](uint row) { return row; });
        } else {
            finish(tile.rows, [&](uint row) { return sums[row]; }, [](uint row) { return row; });
        }
        return;
    }
    // The staged tile's matmul runs the tile's grouped rows, or a narrow step's input rows, all of them in one 8- or
    // 16-row matmul, of which the up simdgroup stores its routes' rows: a row's sums are the same bits on every tile's
    // matmul (moe_live_rows).
    device bfloat* x = input + (p.input_rows ? 0 : ulong(tile.first_row) * K);
    const auto at = [&](uint row) { return p.input_rows ? input_row(row) : row; };
    const auto run = [&](auto rows) {
        constexpr ushort R = decltype(rows)::value;
        static_assert(R * GGUF_STAGED_COLUMNS * sizeof(bfloat) <= kStagedSimdgroupStage * sizeof(half),
                      "the gate fits a stage");
        Formats()(s.format, [&](auto f) {
            moe_gate_up_staged<decltype(f), R, (Partitions > 1)>(
                x, s, scale, K, origin, my, table, simd_lane, first, last);
        });
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if constexpr (Partitions > 1) {
            static_assert(R * GGUF_STAGED_COLUMNS * (sizeof(float) + sizeof(bfloat)) <=
                              kStagedSimdgroupStage * sizeof(half),
                          "a partition's sums and the gate fit a stage");
            finish(tile.rows, parked, at);
        } else if (up) {
            // Each simdgroup parked bf16 of its sums times its scale in its stage: the gate's is `gate`.
            threadgroup bfloat* park = reinterpret_cast<threadgroup bfloat*>(my);
            for (uint row = 0; row < tile.rows; ++row) {
                output[out + ulong(row) * N + origin + simd_lane] =
                    bfloat(Activation::value(float(park[at(row) * GGUF_STAGED_COLUMNS + simd_lane]),
                                             float(gate[at(row) * GGUF_STAGED_COLUMNS + simd_lane])));
            }
        }
    };
    if (p.input_rows) {
        moe_live_rows<(Rows > MOE_NARROW_ROWS ? Rows : MOE_NARROW_ROWS)>(p.input_rows, run);
    } else {
        moe_live_rows<Rows>(tile.rows, run);
    }
}

// M8 experts share the 16-column packed planes with Column and prefill.
// Restart the dot at every K32 boundary, then add in order as column_dot_rows
// does. A continuous multiply_accumulate would change the rounding points.
template <class Store>
inline void
moe_q8_mpp_r8(device bfloat* input, MoeGgufSegment s, uint width, uint column, threadgroup half* stage, Store store) {
    constexpr int M = 8, N = 32, K = 32;
    const uint groups = width / K, span = s.format == GGUF_FMT_AF8G128 ? 4 : 2;
    auto a = tensor(input, dextents<int, 2>{int(width), M}, array<int, 2>{1, int(width)});
    tensor<threadgroup half, extents<int, K, N>, tensor_inline> b(stage, extents<int, K, N>{});
    constexpr auto desc = matmul2d_descriptor(M, N, K, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<1>> op;
    auto lhs = a.slice<K, M>(0, 0);
    auto dot = op.template get_destination_cooperative_tensor<decltype(lhs), decltype(b), float>();
    float acc[M * N / 32] = {};
    const auto meta = reinterpret_cast<device uint*>(s.meta);
    uint sb = 0;
    for (uint g = 0; g < groups; ++g) {
        if (g % span == 0) {
            sb = meta[quant_tile_index(column, g / span, groups / span)];
        }
        auto codes = FmtAF8G64::load(s.w0 + quant_tile_index(column, g, groups) * K, nullptr);
        dequant32<FmtAF8G64, true>(codes, sb, 0, nullptr, stage + (column % N) * K);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        auto left = a.slice<K, M>(g * K, 0);
        op.run(left, b, dot);
        for (uint j = 0; j < dot.get_capacity(); ++j) {
            acc[j] += dot[j];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint j = 0; j < dot.get_capacity(); ++j) {
        auto xy = dot.get_multidimensional_index(j);
        store(xy[1], xy[0], acc[j]);
    }
}

template <class Formats>
inline void moe_column_gate(device bfloat* input, device bfloat* output, MoeTileDescriptor tile, MoeGgufSegment segment,
                            device const uint* routes, constant MoeGgufGateUpParams& p, uint col, uint lane, uint simd,
                            threadgroup bfloat (*gate)[32], threadgroup half2* unused) {
    float sums[GGUF_COLUMN_ROWS];
    const auto row_at = [&](uint r) {
        return input + ulong(routes[tile.first_row + r] / p.routes_per_row) * p.input_size;
    };
    device const bfloat* x0 = row_at(0);
    device const bfloat* x1 = tile.rows > 1 ? row_at(1) : x0;
    Formats()(segment.format, [&](auto f) {
        column_dot_rows<decltype(f), GGUF_COLUMN_ROWS, QuantWideCodes<decltype(f)>::value>(
            [&](uint r) { return r ? x1 : x0; },
            tile.rows,
            p.input_size,
            segment.w0,
            segment.w1,
            segment.meta,
            col,
            0,
            p.input_size / 32,
            unused,
            sums);
    });
    if (!simd) {
        for (uint r = 0; r < tile.rows; ++r) {
            gate[r][lane] = bfloat(sums[r]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd) {
        for (uint r = 0; r < tile.rows; ++r) {
            output[ulong(tile.first_row + r) * p.output_size + col] =
                bfloat(MoeSiluGate::value(float(bfloat(sums[r])), float(gate[r][lane])));
        }
    }
}

template <class Formats, bool Mpp>
kernel void
tensor_affine_column_moe_gate(device bfloat* input [[buffer(0)]], device const MoeTileDescriptor* tiles [[buffer(1)]],
                              device const uint* count [[buffer(2)]], device uchar* grw [[buffer(3)]],
                              device uchar* grm [[buffer(4)]], device uchar* urw [[buffer(5)]],
                              device uchar* urm [[buffer(6)]], device uchar* gsw [[buffer(7)]],
                              device uchar* gsm [[buffer(8)]], device uchar* usw [[buffer(9)]],
                              device uchar* usm [[buffer(10)]], device bfloat* output [[buffer(11)]],
                              device const uint* routes [[buffer(12)]], constant MoeGgufGateUpParams& p [[buffer(13)]],
                              uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                              uint simd [[simdgroup_index_in_threadgroup]]) {
    if (group.y >= count[0]) {
        return;
    }
    const auto tile = tiles[group.y];
    const auto segment = affine_expert_segment(tile.expert,
                                               p.experts,
                                               p.input_size,
                                               p.output_size,
                                               simd ? urw : grw,
                                               simd ? urm : grm,
                                               simd ? usw : gsw,
                                               simd ? usm : gsm,
                                               simd ? p.up_routed_format : p.gate_routed_format,
                                               simd ? p.up_shared_format : p.gate_shared_format);
    const uint col = group.x * 32 + lane;
    threadgroup bfloat gate[Mpp ? 8 : GGUF_COLUMN_ROWS][32];
    if constexpr (Mpp) {
        threadgroup half stage[2][32 * 32];
        if (tile.rows > GGUF_COLUMN_ROWS) {
            // The eight original rows need no gather. Only scatter the rows
            // assigned to this expert, in the grouping pass's route order.
            threadgroup bfloat up[8][32];
            moe_q8_mpp_r8(input, segment, p.input_size, col, stage[simd], [&](uint r, uint c, float sum) {
                if (simd) {
                    up[r][c] = bfloat(sum);
                } else {
                    gate[r][c] = bfloat(sum);
                }
            });
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint r = simd; r < tile.rows; r += 2) {
                uint src = routes[tile.first_row + r] / p.routes_per_row;
                output[ulong(tile.first_row + r) * p.output_size + col] =
                    bfloat(MoeSiluGate::value(float(up[src][lane]), float(gate[src][lane])));
            }
            return;
        }
    }
    threadgroup half2 unused[1];
    moe_column_gate<Formats>(input, output, tile, segment, routes, p, col, lane, simd, gate, unused);
}
template [[host_name("tensor_affine_column_moe_gate_q4")]]
kernel void
tensor_affine_column_moe_gate<ExpertFormats<FmtAF4G64>, false>(device bfloat*, device const MoeTileDescriptor*,
                                                               device const uint*, device uchar*, device uchar*,
                                                               device uchar*, device uchar*, device uchar*,
                                                               device uchar*, device uchar*, device uchar*,
                                                               device bfloat*, device const uint*,
                                                               constant MoeGgufGateUpParams&, uint2, uint, uint);
template [[host_name("tensor_affine_column_moe_gate_q8")]]
kernel void
tensor_affine_column_moe_gate<ExpertFormats<FmtAF8G64>, false>(device bfloat*, device const MoeTileDescriptor*,
                                                               device const uint*, device uchar*, device uchar*,
                                                               device uchar*, device uchar*, device uchar*,
                                                               device uchar*, device uchar*, device uchar*,
                                                               device bfloat*, device const uint*,
                                                               constant MoeGgufGateUpParams&, uint2, uint, uint);
template [[host_name("tensor_affine_mpp_moe_gate_q8")]]
kernel void
tensor_affine_column_moe_gate<ExpertFormats<FmtAF8G64>, true>(device bfloat*, device const MoeTileDescriptor*,
                                                              device const uint*, device uchar*, device uchar*,
                                                              device uchar*, device uchar*, device uchar*,
                                                              device uchar*, device uchar*, device uchar*,
                                                              device bfloat*, device const uint*,
                                                              constant MoeGgufGateUpParams&, uint2, uint, uint);

template <class Formats>
inline void moe_column_down(device bfloat* input, device bfloat* output, MoeTileDescriptor tile, MoeGgufSegment segment,
                            constant MoeAffineDownParams& p, uint col, threadgroup half2* unused) {
    float sums[GGUF_COLUMN_ROWS];
    Formats()(segment.format, [&](auto f) {
        column_dot_rows<decltype(f), GGUF_COLUMN_ROWS, QuantWideCodes<decltype(f)>::value>(
            [&](uint r) { return input + ulong(tile.first_row + r) * p.input_size; },
            tile.rows,
            p.input_size,
            segment.w0,
            segment.w1,
            segment.meta,
            col,
            0,
            p.input_size / 32,
            unused,
            sums);
    });
    for (uint r = 0; r < tile.rows; ++r) {
        output[ulong(tile.first_row + r) * p.output_size + col] = bfloat(sums[r]);
    }
}

template <class Formats, bool Mpp>
kernel void
tensor_affine_column_moe_down(device bfloat* input [[buffer(0)]], device const MoeTileDescriptor* tiles [[buffer(1)]],
                              device const uint* count [[buffer(2)]], device uchar* rw [[buffer(3)]],
                              device uchar* rm [[buffer(4)]], device uchar* sw [[buffer(5)]],
                              device uchar* sm [[buffer(6)]], device bfloat* output [[buffer(7)]],
                              constant MoeAffineDownParams& p [[buffer(8)]],
                              uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                              uint simd [[simdgroup_index_in_threadgroup]]) {
    if (group.y >= count[0]) {
        return;
    }
    const auto tile = tiles[group.y];
    const auto segment = affine_expert_segment(
        tile.expert, p.experts, p.input_size, p.output_size, rw, rm, sw, sm, p.routed_format, p.shared_format);
    const uint col = group.x * 64 + simd * 32 + lane;
    if constexpr (Mpp) {
        threadgroup half stage[2][32 * 32];
        if (tile.rows > GGUF_COLUMN_ROWS) {
            moe_q8_mpp_r8(input + ulong(tile.first_row) * p.input_size,
                          segment,
                          p.input_size,
                          col,
                          stage[simd],
                          [&](uint r, uint c, float sum) {
                              if (r < tile.rows) {
                                  output[ulong(tile.first_row + r) * p.output_size + col - lane + c] = bfloat(sum);
                              }
                          });
            return;
        }
    }
    threadgroup half2 unused[1];
    moe_column_down<Formats>(input, output, tile, segment, p, col, unused);
}
template [[host_name("tensor_affine_column_moe_down_q4")]]
kernel void
tensor_affine_column_moe_down<ExpertFormats<FmtAF4G64>, false>(device bfloat*, device const MoeTileDescriptor*,
                                                               device const uint*, device uchar*, device uchar*,
                                                               device uchar*, device uchar*, device bfloat*,
                                                               constant MoeAffineDownParams&, uint2, uint, uint);
template [[host_name("tensor_affine_column_moe_down_q8")]]
kernel void
tensor_affine_column_moe_down<ExpertFormats<FmtAF8G64>, false>(device bfloat*, device const MoeTileDescriptor*,
                                                               device const uint*, device uchar*, device uchar*,
                                                               device uchar*, device uchar*, device bfloat*,
                                                               constant MoeAffineDownParams&, uint2, uint, uint);
template [[host_name("tensor_affine_mpp_moe_down_q8")]]
kernel void
tensor_affine_column_moe_down<ExpertFormats<FmtAF8G64>, true>(device bfloat*, device const MoeTileDescriptor*,
                                                              device const uint*, device uchar*, device uchar*,
                                                              device uchar*, device uchar*, device bfloat*,
                                                              constant MoeAffineDownParams&, uint2, uint, uint);

// Adapted from Splash moe_expert_gguf_chained. A down group either observes
// its ready flag or hands its column back to the last gate/up producer.
// The second exchange owns the column, even if all consumers ran first.
template <class Formats>
kernel void tensor_affine_column_moe_chained(
    device bfloat* input [[buffer(0)]], device const MoeTileDescriptor* tiles [[buffer(1)]],
    device const uint* count [[buffer(2)]], device uchar* grw [[buffer(3)]], device uchar* grm [[buffer(4)]],
    device uchar* urw [[buffer(5)]], device uchar* urm [[buffer(6)]], device uchar* gsw [[buffer(7)]],
    device uchar* gsm [[buffer(8)]], device uchar* usw [[buffer(9)]], device uchar* usm [[buffer(10)]],
    device bfloat* active [[buffer(11)]], device const uint* routes [[buffer(12)]], device uchar* drw [[buffer(13)]],
    device uchar* drm [[buffer(14)]], device uchar* dsw [[buffer(15)]], device uchar* dsm [[buffer(16)]],
    device bfloat* output [[buffer(17)]], device atomic_uint* counters [[buffer(18)]],
    constant MoeGgufGateUpParams& p [[buffer(19)]], constant MoeAffineDownParams& d [[buffer(20)]],
    uint i [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
    constexpr uint ready = 1, delegated = 2;
    const uint gates = p.output_size / 32, downs = d.output_size / 64, producers = gates * count[0];
    const uint y = i < producers ? i / gates : (i - producers) / downs;
    const auto tile = tiles[y];
    device atomic_uint* state = counters + y * (1 + downs);
    threadgroup uint arrival[1], marks[64];
    threadgroup bfloat gate[GGUF_COLUMN_ROWS][32];
    threadgroup half2 unused[1];
    const auto down = [&](uint x) {
        const auto segment = affine_expert_segment(
            tile.expert, d.experts, d.input_size, d.output_size, drw, drm, dsw, dsm, d.routed_format, d.shared_format);
        moe_column_down<Formats>(active, output, tile, segment, d, x * 64 + tid, unused);
    };
    if (i < producers) {
        const auto segment = affine_expert_segment(tile.expert,
                                                   p.experts,
                                                   p.input_size,
                                                   p.output_size,
                                                   simd ? urw : grw,
                                                   simd ? urm : grm,
                                                   simd ? usw : gsw,
                                                   simd ? usm : gsm,
                                                   simd ? p.up_routed_format : p.gate_routed_format,
                                                   simd ? p.up_shared_format : p.gate_shared_format);
        moe_column_gate<Formats>(
            input, active, tile, segment, routes, p, i % gates * 32 + lane, lane, simd, gate, unused);
        if (!split_arrive_last(state, gates, tid, arrival)) {
            return;
        }
        if (tid < downs) {
            marks[tid] = atomic_exchange_explicit(state + 1 + tid, ready, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint x = 0; x < downs; ++x) {
            if (marks[x] == delegated) {
                down(x);
            }
        }
        return;
    }
    const uint x = (i - producers) % downs;
    if (!tid) {
        auto mark = state + 1 + x;
        uint poll = 0;
        while (poll < 4096 && atomic_load_explicit(mark, memory_order_relaxed) != ready) {
            ++poll;
        }
        arrival[0] = poll < 4096 || atomic_exchange_explicit(mark, delegated, memory_order_relaxed) == ready;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!arrival[0]) {
        return;
    }
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    down(x);
}

#define CHAINED_MOE(Name, Format)                                                                                      \
    template [[host_name(#Name)]]                                                                                      \
    kernel void tensor_affine_column_moe_chained<ExpertFormats<Format>>(device bfloat*,                                \
                                                                        device const MoeTileDescriptor*,               \
                                                                        device const uint*,                            \
                                                                        device uchar*,                                 \
                                                                        device uchar*,                                 \
                                                                        device uchar*,                                 \
                                                                        device uchar*,                                 \
                                                                        device uchar*,                                 \
                                                                        device uchar*,                                 \
                                                                        device uchar*,                                 \
                                                                        device uchar*,                                 \
                                                                        device bfloat*,                                \
                                                                        device const uint*,                            \
                                                                        device uchar*,                                 \
                                                                        device uchar*,                                 \
                                                                        device uchar*,                                 \
                                                                        device uchar*,                                 \
                                                                        device bfloat*,                                \
                                                                        device atomic_uint*,                           \
                                                                        constant MoeGgufGateUpParams&,                 \
                                                                        constant MoeAffineDownParams&,                 \
                                                                        uint,                                          \
                                                                        uint,                                          \
                                                                        uint,                                          \
                                                                        uint);
CHAINED_MOE(tensor_affine_column_moe_chained_q4, FmtAF4G64)
CHAINED_MOE(tensor_affine_column_moe_chained_q8, FmtAF8G64)
#undef CHAINED_MOE

template <class Formats>
kernel void
tensor_affine_short_moe_gate(device bfloat* input [[buffer(0)]], device const MoeTileDescriptor* tiles [[buffer(1)]],
                             device const uint* count [[buffer(2)]], device uchar* grw [[buffer(3)]],
                             device uchar* grm [[buffer(4)]], device uchar* urw [[buffer(5)]],
                             device uchar* urm [[buffer(6)]], device uchar* gsw [[buffer(7)]],
                             device uchar* gsm [[buffer(8)]], device uchar* usw [[buffer(9)]],
                             device uchar* usm [[buffer(10)]], device bfloat* output [[buffer(11)]],
                             device const uint* routes [[buffer(12)]], constant MoeGgufGateUpParams& p [[buffer(13)]],
                             uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                             uint simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup half stage[kStagedStages];
    threadgroup half2 table[kQuantPairTableEntries];
    moe_expert_gguf_gate_up<8, 1, 1, MoeSiluGate, 1, Formats>(input,
                                                              tiles,
                                                              count,
                                                              grw,
                                                              grm,
                                                              urw,
                                                              urm,
                                                              gsw,
                                                              gsm,
                                                              usw,
                                                              usm,
                                                              output,
                                                              routes,
                                                              p,
                                                              group,
                                                              lane,
                                                              simd,
                                                              stage,
                                                              table);
}
template [[host_name("tensor_affine_short_moe_gate")]]
kernel void
tensor_affine_short_moe_gate<ShortAffineExpertFormats>(device bfloat*, device const MoeTileDescriptor*,
                                                       device const uint*, device uchar*, device uchar*, device uchar*,
                                                       device uchar*, device uchar*, device uchar*, device uchar*,
                                                       device uchar*, device bfloat*, device const uint*,
                                                       constant MoeGgufGateUpParams&, uint2, uint, uint);

template [[host_name("tensor_affine_short_moe_gate_q4")]]
kernel void
tensor_affine_short_moe_gate<ExpertFormats<FmtAF4G64>>(device bfloat*, device const MoeTileDescriptor*,
                                                       device const uint*, device uchar*, device uchar*, device uchar*,
                                                       device uchar*, device uchar*, device uchar*, device uchar*,
                                                       device uchar*, device bfloat*, device const uint*,
                                                       constant MoeGgufGateUpParams&, uint2, uint, uint);

template [[host_name("tensor_affine_short_moe_gate_q8")]]
kernel void
tensor_affine_short_moe_gate<ExpertFormats<FmtAF8G64>>(device bfloat*, device const MoeTileDescriptor*,
                                                       device const uint*, device uchar*, device uchar*, device uchar*,
                                                       device uchar*, device uchar*, device uchar*, device uchar*,
                                                       device uchar*, device bfloat*, device const uint*,
                                                       constant MoeGgufGateUpParams&, uint2, uint, uint);

template <class Formats>
kernel void
tensor_affine_short_moe_down(device bfloat* input [[buffer(0)]], device const MoeTileDescriptor* tiles [[buffer(1)]],
                             device const uint* count [[buffer(2)]], device uchar* rw [[buffer(3)]],
                             device uchar* rm [[buffer(4)]], device uchar* sw [[buffer(5)]],
                             device uchar* sm [[buffer(6)]], device bfloat* output [[buffer(7)]],
                             constant MoeAffineDownParams& p [[buffer(8)]],
                             uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                             uint simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup half stage[kStagedStages];
    threadgroup half2 table[kQuantPairTableEntries];
    moe_gguf_expert_tile<8, 1, 2, 1>(
        input,
        tiles,
        count,
        rw,
        rm,
        sw,
        sm,
        p,
        group,
        lane,
        simd,
        stage,
        table,
        [&](ulong offset, float value) { output[offset] = bfloat(value); },
        Formats{},
        true);
}
template [[host_name("tensor_affine_short_moe_down")]]
kernel void tensor_affine_short_moe_down<ShortAffineExpertFormats>(device bfloat*, device const MoeTileDescriptor*,
                                                                   device const uint*, device uchar*, device uchar*,
                                                                   device uchar*, device uchar*, device bfloat*,
                                                                   constant MoeAffineDownParams&, uint2, uint, uint);

template [[host_name("tensor_affine_short_moe_down_q4")]]
kernel void tensor_affine_short_moe_down<ExpertFormats<FmtAF4G64>>(device bfloat*, device const MoeTileDescriptor*,
                                                                   device const uint*, device uchar*, device uchar*,
                                                                   device uchar*, device uchar*, device bfloat*,
                                                                   constant MoeAffineDownParams&, uint2, uint, uint);

template [[host_name("tensor_affine_short_moe_down_q8")]]
kernel void tensor_affine_short_moe_down<ExpertFormats<FmtAF8G64>>(device bfloat*, device const MoeTileDescriptor*,
                                                                   device const uint*, device uchar*, device uchar*,
                                                                   device uchar*, device uchar*, device bfloat*,
                                                                   constant MoeAffineDownParams&, uint2, uint, uint);


// Repack a 32-column group into the same 16-output-column planes as Splash.
kernel void
tensor_repack_affine_expert_planes(device const uchar* codes [[buffer(0)]], device const uchar* scales [[buffer(1)]],
                                   device const uchar* biases [[buffer(2)]], device uchar* packed [[buffer(3)]],
                                   constant uint4& p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    const uint groups = p.y / 32;
    if (i >= p.x * groups) {
        return;
    }
    const uint row = i / groups, g = i % groups;
    const uint group_bytes = 4 * p.z, meta_groups = p.w / 32;
    const ulong source = ulong(i) * group_bytes;
    device uint* out = reinterpret_cast<device uint*>(packed + quant_tile_index(row, g, groups) * group_bytes);
    if (p.z == 4) {
        uint4 v = 0;
        for (uint e = 0; e < 32; ++e) {
            const uint code = (codes[source + e / 2] >> (4 * (e % 2))) & 15u;
            const uint slot = quant_slot(e);
            v[slot / 8] |= code << (16 * (slot % 2) + 4 * ((slot % 8) / 2));
        }
        *reinterpret_cast<device uint4*>(out) = v;
    } else {
        // Interleave each pair of 16-byte halves in four-byte runs. The raw
        // safetensors view need not be aligned to a vector boundary.
        auto src = reinterpret_cast<device const packed_uchar4*>(codes + source);
        auto dst = reinterpret_cast<device uchar4*>(out);
        for (uint c = 0; c < 4; ++c) {
            dst[2 * c] = src[c];
            dst[2 * c + 1] = src[c + 4];
        }
    }
    if (g % meta_groups == 0) {
        const uint blocks = groups / meta_groups, block = g / meta_groups;
        const ulong j = 2 * (ulong(row) * blocks + block);
        const uint meta =
            uint(scales[j]) | (uint(scales[j + 1]) << 8) | (uint(biases[j]) << 16) | (uint(biases[j + 1]) << 24);
        auto destination = reinterpret_cast<device uint*>(packed + ulong(p.x) * groups * group_bytes);
        destination[quant_tile_index(row, block, blocks)] = meta;
    }
}

// The first lane for each expert publishes its descriptors. Keep the
// original token/slot order inside a tile and a final shared-expert range.
kernel void
tensor_group_short_affine_experts(device const uint* ids [[buffer(0)]], device MoeTileDescriptor* tiles [[buffer(1)]],
                                  device MoeTileCount* count [[buffer(2)]], device uint* grouped [[buffer(3)]],
                                  device uint* inverse [[buffer(4)]], device atomic_uint* status [[buffer(5)]],
                                  constant uint4& p [[buffer(6)]], constant uint& limit [[buffer(7)]],
                                  constant uint& chained [[buffer(8)]], uint lane [[thread_index_in_simdgroup]]) {
    const uint slots = p.y, rows = p.x, routes = rows * slots, experts = p.z;
    // One bit per route preserves token/slot order, including repeated experts.
    // One SIMD group owns all four words per expert (16 rows x 8 slots).
    threadgroup atomic_uint masks[256 * 4];
    const uint words = (routes + 31) / 32;
    for (uint i = lane; i < experts * words; i += 32) {
        atomic_store_explicit(masks + i, 0u, memory_order_relaxed);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint index = lane; index < routes; index += 32) {
        const uint id = ids[index];
        if (id < experts) {
            atomic_fetch_or_explicit(masks + id * words + index / 32, 1u << lane, memory_order_relaxed);
        } else {
            inverse[index / slots * (slots + 1) + index % slots] = UINT_MAX;
            atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    uint base = 0, row_base = 0;
    for (uint begin = 0; begin < routes; begin += 32) {
        const uint index = begin + lane;
        const uint id = index < routes ? ids[index] : UINT_MAX;
        uint live = 0, first_index = UINT_MAX;
        uint bits[4];
        for (uint w = 0; w < words; ++w) {
            bits[w] = id < experts ? atomic_load_explicit(masks + id * words + w, memory_order_relaxed) : 0;
            live += popcount(bits[w]);
            if (bits[w]) {
                first_index = min(first_index, w * 32 + ctz(bits[w]));
            }
        }
        const uint extent = index == first_index ? live : 0;
        const uint n = (extent + limit - 1) / limit;
        const uint tile = base + simd_prefix_exclusive_sum(n);
        const uint first = row_base + simd_prefix_exclusive_sum(extent);
        if (extent) {
            for (uint j = 0; j < n; ++j) {
                tiles[tile + j] = {id, min(limit, live - j * limit), first + j * limit};
            }
            uint offset = first;
            for (uint w = 0; w < words; ++w) {
                for (uint mask = bits[w]; mask; mask &= mask - 1) {
                    const uint r = w * 32 + ctz(mask);
                    const uint route = r / slots * (slots + 1) + r % slots;
                    grouped[offset] = route;
                    inverse[route] = offset++;
                }
            }
        }
        base += simd_sum(n);
        row_base += simd_sum(extent);
    }
    if (lane < rows) {
        const uint route = lane * (slots + 1) + slots;
        grouped[routes + lane] = route;
        inverse[route] = routes + lane;
    }
    const uint live_tiles = base + (rows + limit - 1) / limit;
    if (chained) {
        auto state = reinterpret_cast<device uint*>(count + 1);
        for (uint i = lane; i < live_tiles * (1 + (p.w & 65535u)); i += 32) {
            state[i] = 0;
        }
    }
    if (!lane) {
        for (uint r = 0; r < rows; r += limit) {
            tiles[base++] = {experts, min(limit, rows - r), routes + r};
        }
        *count = MoeTileCount{base,
                              base,
                              {p.w >> 16, base, 1},
                              {p.w & 65535u, base, 1},
                              {},
                              {},
                              {},
                              {},
                              {base * ((p.w >> 16) + (p.w & 65535u)), 1, 1}};
    }
}

// Separate complete tiles without changing their original row offsets. Multiple
// tiles of one expert stay adjacent so column/MMA selection is unchanged.
kernel void
tensor_partition_expert_tiles(device const MoeTileDescriptor* src [[buffer(0)]],
                              device const MoeTileCount& grid [[buffer(1)]], device const uint* slot_map [[buffer(2)]],
                              device MoeTileDescriptor* resident [[buffer(3)]],
                              device MoeTileCount* ready [[buffer(4)]], device MoeTileDescriptor* loaded [[buffer(5)]],
                              device MoeTileCount* pending [[buffer(6)]], constant uint& chained [[buffer(7)]],
                              uint tid [[thread_index_in_threadgroup]]) {
    const uint gates = grid.gate_up_grid[0], downs = grid.down_grid[0];
    if (chained) {
        for (uint i = tid; i < grid.tiles * (1 + downs); i += 32) {
            reinterpret_cast<device uint*>(ready + 1)[i] = 0;
            reinterpret_cast<device uint*>(pending + 1)[i] = 0;
        }
    }
    if (tid) {
        return;
    }
    uint hits = 0, misses = 0;
    for (uint i = 0; i < grid.tiles; ++i) {
        auto t = src[i];
        if (t.expert == 256) {
            resident[hits++] = t;
            continue;
        }
        const uint entry = slot_map[t.expert];
        const uint slot = entry & 0x7fffffffu;
        // Keep 256 reserved for the shared expert in every downstream kernel.
        t.expert = slot + uint(slot >= 256);
        if (entry >> 31) {
            loaded[misses++] = t;
        } else {
            resident[hits++] = t;
        }
    }
    *ready =
        MoeTileCount{hits, hits, {gates, hits, 1}, {downs, hits, 1}, {}, {}, {}, {}, {hits * (gates + downs), 1, 1}};
    *pending = MoeTileCount{
        misses, misses, {gates, misses, 1}, {downs, misses, 1}, {}, {}, {}, {}, {misses * (gates + downs), 1, 1}};
}

// Convert the batched router's compact descriptors to the staged expert ABI
// and append the shared expert's tiles to the same two GPU grids.
kernel void
tensor_tiled_prefill_moe_grid(const device uint4* sorted [[buffer(0)]], device MoeTileDescriptor* tiles [[buffer(1)]],
                              device MoeTileCount& count [[buffer(2)]], constant uint4& p [[buffer(3)]],
                              constant uint& tile_rows [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    const uint routed = sorted[0].x;
    const uint shared = (p.x - 1) / tile_rows + 1;
    if (i < routed) {
        const uint4 tile = sorted[i + 1];
        tiles[i] = {tile.x, tile.z, tile.y};
    } else if (i < routed + shared) {
        const uint row = (i - routed) * tile_rows;
        tiles[i] = {p.y, min(tile_rows, p.x - row), p.z + row};
    }
    if (i == 0) {
        const uint total = routed + shared;
        count = MoeTileCount{total, total, {p.w >> 16, total, 1}, {p.w & 65535u, total, 1}, {}, {}, {}, {}, {}};
    }
}

kernel void
tensor_tiled_prefill_moe_gather(const device uint4* input [[buffer(0)]], const device uint* indices [[buffer(1)]],
                                device uint4* output [[buffer(2)]], constant uint4& p [[buffer(3)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
    // Copy eight BF16 values per lane, including zero padding for the last expert tile.
    const uint row = group.y, column = group.x * 128 + tid, stride = p.x / 8;
    if (column >= stride) {
        return;
    }
    const uint source = row < p.z ? indices[row] / p.y : row - p.z;
    output[ulong(row) * stride + column] = source < p.w ? input[ulong(source) * stride + column] : uint4(0);
}

template <class Formats>
kernel void
tensor_tiled_prefill_moe_gate(device bfloat* input [[buffer(0)]], device const MoeTileDescriptor* tiles [[buffer(1)]],
                              device const uint* count [[buffer(2)]], device uchar* grw [[buffer(3)]],
                              device uchar* grm [[buffer(4)]], device uchar* urw [[buffer(5)]],
                              device uchar* urm [[buffer(6)]], device uchar* gsw [[buffer(7)]],
                              device uchar* gsm [[buffer(8)]], device uchar* usw [[buffer(9)]],
                              device uchar* usm [[buffer(10)]], device bfloat* output [[buffer(11)]],
                              device const uint* routes [[buffer(12)]], constant MoeGgufGateUpParams& p [[buffer(13)]],
                              uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                              uint simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup half stage[kStagedStages];
    threadgroup half2 table[1];
    moe_expert_gguf_gate_up<32, 1, 1, MoeSiluGate, 1, Formats>(input,
                                                               tiles,
                                                               count,
                                                               grw,
                                                               grm,
                                                               urw,
                                                               urm,
                                                               gsw,
                                                               gsm,
                                                               usw,
                                                               usm,
                                                               output,
                                                               routes,
                                                               p,
                                                               group,
                                                               lane,
                                                               simd,
                                                               stage,
                                                               table);
}
template [[host_name("tensor_tiled_prefill_moe_gate")]]
kernel void
tensor_tiled_prefill_moe_gate<ShortAffineExpertFormats>(device bfloat*, device const MoeTileDescriptor*,
                                                        device const uint*, device uchar*, device uchar*, device uchar*,
                                                        device uchar*, device uchar*, device uchar*, device uchar*,
                                                        device uchar*, device bfloat*, device const uint*,
                                                        constant MoeGgufGateUpParams&, uint2, uint, uint);

template [[host_name("tensor_tiled_prefill_moe_gate_q4")]]
kernel void
tensor_tiled_prefill_moe_gate<ExpertFormats<FmtAF4G64>>(device bfloat*, device const MoeTileDescriptor*,
                                                        device const uint*, device uchar*, device uchar*, device uchar*,
                                                        device uchar*, device uchar*, device uchar*, device uchar*,
                                                        device uchar*, device bfloat*, device const uint*,
                                                        constant MoeGgufGateUpParams&, uint2, uint, uint);

template [[host_name("tensor_tiled_prefill_moe_gate_q8")]]
kernel void
tensor_tiled_prefill_moe_gate<ExpertFormats<FmtAF8G64>>(device bfloat*, device const MoeTileDescriptor*,
                                                        device const uint*, device uchar*, device uchar*, device uchar*,
                                                        device uchar*, device uchar*, device uchar*, device uchar*,
                                                        device uchar*, device bfloat*, device const uint*,
                                                        constant MoeGgufGateUpParams&, uint2, uint, uint);


template <class Formats>
kernel void
tensor_tiled_prefill_moe_down(device bfloat* input [[buffer(0)]], device const MoeTileDescriptor* tiles [[buffer(1)]],
                              device const uint* count [[buffer(2)]], device uchar* rw [[buffer(3)]],
                              device uchar* rm [[buffer(4)]], device uchar* sw [[buffer(5)]],
                              device uchar* sm [[buffer(6)]], device bfloat* out [[buffer(7)]],
                              constant MoeAffineDownParams& p [[buffer(8)]],
                              uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                              uint simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup half stage[kStagedStages];
    threadgroup half2 table[1];
    moe_gguf_expert_tile<32, 1, 2, 1>(
        input,
        tiles,
        count,
        rw,
        rm,
        sw,
        sm,
        p,
        group,
        lane,
        simd,
        stage,
        table,
        [&](ulong offset, float value) { out[offset] = bfloat(value); },
        Formats{});
}
template [[host_name("tensor_tiled_prefill_moe_down")]]
kernel void tensor_tiled_prefill_moe_down<ShortAffineExpertFormats>(device bfloat*, device const MoeTileDescriptor*,
                                                                    device const uint*, device uchar*, device uchar*,
                                                                    device uchar*, device uchar*, device bfloat*,
                                                                    constant MoeAffineDownParams&, uint2, uint, uint);

template [[host_name("tensor_tiled_prefill_moe_down_q4")]]
kernel void tensor_tiled_prefill_moe_down<ExpertFormats<FmtAF4G64>>(device bfloat*, device const MoeTileDescriptor*,
                                                                    device const uint*, device uchar*, device uchar*,
                                                                    device uchar*, device uchar*, device bfloat*,
                                                                    constant MoeAffineDownParams&, uint2, uint, uint);

template [[host_name("tensor_tiled_prefill_moe_down_q8")]]
kernel void tensor_tiled_prefill_moe_down<ExpertFormats<FmtAF8G64>>(device bfloat*, device const MoeTileDescriptor*,
                                                                    device const uint*, device uchar*, device uchar*,
                                                                    device uchar*, device uchar*, device bfloat*,
                                                                    constant MoeAffineDownParams&, uint2, uint, uint);

kernel void tensor_pad_expert_rows(device const bfloat* src [[buffer(0)]], device bfloat* dst [[buffer(1)]],
                                   constant uint2& shape [[buffer(2)]], uint2 i [[thread_position_in_grid]]) {
    const ulong at = ulong(i.y) * shape.x + i.x;
    dst[at] = i.y < shape.y ? src[at] : bfloat(0.f);
}
