// Adapted from Splash runtime/metal/kernels/decode/draft.metal.
// One causal Qwen4 lane, with the same 128-token BF16 ring tiles and
// FP32 score/probability matrix products as the reference.
#pragma once

namespace tiled_draft {
constant constexpr uint QueryRows = 8, HeadDim = 128, GroupRows = 32, Window = 2048, KvHeads = 2, Heads = 16,
                        Groups = 4, Splits = 4;

template <class Input>
inline void normalize_rotate(const device Input* source, const device bfloat* gain, const device float2* phases,
                             device bfloat* destination, threadgroup float* sums, threadgroup bfloat* normalized,
                             uint tid, uint lane, uint sg) {
#pragma clang fp reassociate(off)
    const float element = tid < HeadDim ? float(source[tid]) : 0.0f;
    const float square = simd_sum(element * element);
    if (lane == 0) {
        sums[sg] = square;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float total = 0.0f;
        for (uint i = 0; i < 8; ++i) {
            total += sums[i];
        }
        sums[0] = rsqrt(total / HeadDim + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < HeadDim) {
        normalized[tid] = bfloat(element * sums[0] * float(gain[tid]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < HeadDim / 2) {
        const float a = float(normalized[tid]), b = float(normalized[tid + HeadDim / 2]);
        const float2 pair = phases[tid];
        destination[tid] = bfloat(a * pair.x - b * pair.y);
        destination[tid + HeadDim / 2] = bfloat(b * pair.x + a * pair.y);
    }
}

inline void
draft_attention_split_phase(device bfloat* queries, device bfloat* keys, device bfloat* values,
                            device bfloat* query_keys, device bfloat* query_values, device float* partial,
                            uint value_stride, uint cache_length, uint split, uint splits,
                            threadgroup float* score_storage, threadgroup float* row_max, threadgroup float* row_sum,
                            threadgroup float* previous_scale, uint thread_index, uint lane, uint simd_group) {
    constexpr ushort M = GroupRows, N = 128, D = HeadDim, TileK = 64;
    constexpr uint Rows = QueryRows, Ring = Window;
    uint common_start = cache_length >= Ring - 1 ? cache_length - (Ring - 1) : 0;
    uint old_count = cache_length - common_start;
    uint physical_start = common_start % Ring;
    // Live tiles: [0, wrapped) when the window wraps, then [resume, tail_end);
    // a tile the wrap and the tail both touch is visited once.
    uint physical_end = physical_start + old_count;
    uint wrapped = physical_end > Ring ? (physical_end - Ring + N - 1) / N : 0;
    uint tail_end = (min(physical_end, Ring) + N - 1) / N;
    uint resume = max(physical_start / N, wrapped);
    uint live_tiles = wrapped + tail_end - resume;
    // A split with no tile that is not the last one has nothing to add: it
    // leaves only row maxima of -inf, which the reduce skips, instead of
    // loading Q and storing a zero accumulator at short contexts.
    if (split >= live_tiles && split + 1 != splits) {
        if (thread_index < M) {
            partial[M * D + thread_index] = -INFINITY;
        }
        return;
    }
    auto qt = tensor(queries, dextents<int, 2>{D, M}, array<int, 2>{1, D});
    constexpr auto qk_descriptor = matmul2d_descriptor(M, N, TileK, false, true, false);
    matmul2d<qk_descriptor, execution_simdgroups<8>> qk;
    auto q0 = qt.slice<TileK, M>(0, 0);
    auto pt = tensor(score_storage, dextents<int, 2>{N, M}, array<int, 2>{1, N});
    auto p0 = pt.slice<TileK, M>(0, 0);
    auto first_v = tensor(values, dextents<int, 2>{N, D}, array<int, 2>{1, int(value_stride)});
    auto first_v0 = first_v.slice<TileK, D>(0, 0);
    constexpr auto pv_descriptor = matmul2d_descriptor(M, D, TileK, false, true, false);
    matmul2d<pv_descriptor, execution_simdgroups<8>> pv;
    auto running = pv.template get_destination_cooperative_tensor<decltype(p0), decltype(first_v0), float>();
    for (ushort i = 0; i < running.get_capacity(); ++i) {
        running[i] = 0.0f;
    }
    if (thread_index < M) {
        row_max[thread_index] = -INFINITY;
        row_sum[thread_index] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint tile = split; tile < live_tiles; tile += splits) {
        uint slot = (tile < wrapped ? tile : resume + tile - wrapped) * N;
        auto kt = tensor(keys + slot * D, dextents<int, 2>{D, N}, array<int, 2>{1, D});
        auto k0 = kt.slice<TileK, N>(0, 0);
        auto scores = qk.template get_destination_cooperative_tensor<decltype(q0), decltype(k0), float>();
        for (ushort i = 0; i < scores.get_capacity(); ++i) {
            scores[i] = 0.0f;
        }
        for (ushort chunk = 0; chunk < D / TileK; ++chunk) {
            auto qs = qt.slice<TileK, M>(chunk * TileK, 0);
            auto ks = kt.slice<TileK, N>(chunk * TileK, 0);
            auto partial_scores = qk.template get_destination_cooperative_tensor<decltype(qs), decltype(ks), float>();
            qk.run(qs, ks, partial_scores);
            for (ushort i = 0; i < scores.get_capacity(); ++i) {
                scores[i] += partial_scores[i];
            }
        }
        scores.store(pt.slice<N, M>(0, 0));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (ushort batch = 0; batch < M; batch += 8) {
            ushort matrix_row = batch + simd_group;
            uint proposal_row = matrix_row % Rows;
            uint query_position = cache_length + proposal_row;
            uint row_start = query_position >= Ring - 1 ? query_position - (Ring - 1) : 0;
            uint hidden_prefix = row_start - common_start;
            float local_scores[4];
            float tile_max = -INFINITY;
            for (ushort i = 0; i < 4; ++i) {
                uint column = lane + i * 32;
                uint key = slot + column;
                uint logical_key = key >= physical_start ? key - physical_start : key + Ring - physical_start;
                bool valid = logical_key < old_count && logical_key >= hidden_prefix;
                float score = score_storage[matrix_row * N + column] * 0.08838834765f;
                local_scores[i] = valid ? score : -INFINITY;
                tile_max = max(tile_max, local_scores[i]);
            }
            tile_max = simd_max(tile_max);
            float next_max = max(row_max[matrix_row], tile_max);
            // A row with no visible key so far keeps its running state instead of
            // scaling it by exp(-inf - -inf).
            bool empty = next_max == -INFINITY;
            float scale = empty ? 1.0f : fast::exp(row_max[matrix_row] - next_max);
            float tile_sum = 0.0f;
            for (ushort i = 0; i < 4; ++i) {
                local_scores[i] = empty ? 0.0f : fast::exp(local_scores[i] - next_max);
                tile_sum += local_scores[i];
            }
            tile_sum = simd_sum(tile_sum);
            if (lane == 0) {
                previous_scale[matrix_row] = scale;
                row_sum[matrix_row] = row_sum[matrix_row] * scale + tile_sum;
                row_max[matrix_row] = next_max;
            }
            for (ushort i = 0; i < 4; ++i) {
                uint column = lane + i * 32;
                score_storage[matrix_row * N + column] = local_scores[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto vt = tensor(values + slot, dextents<int, 2>{N, D}, array<int, 2>{1, int(value_stride)});
        auto v0 = vt.slice<TileK, D>(0, 0);
        auto partial_output = pv.template get_destination_cooperative_tensor<decltype(p0), decltype(v0), float>();
        for (ushort i = 0; i < partial_output.get_capacity(); ++i) {
            partial_output[i] = 0.0f;
        }
        for (ushort chunk = 0; chunk < N / TileK; ++chunk) {
            auto ps = pt.slice<TileK, M>(chunk * TileK, 0);
            auto vs = vt.slice<TileK, D>(chunk * TileK, 0);
            auto partial_values = pv.template get_destination_cooperative_tensor<decltype(ps), decltype(vs), float>();
            pv.run(ps, vs, partial_values);
            for (ushort i = 0; i < partial_output.get_capacity(); ++i) {
                partial_output[i] += partial_values[i];
            }
        }
        for (ushort i = 0; i < running.get_capacity(); ++i) {
            auto index = running.get_multidimensional_index(i);
            running[i] = running[i] * previous_scale[index[1]] + partial_output[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (split + 1 == splits) {
        // Persistent query K/V contains exactly eight rows.  The K=16 padding
        // required by the MPP value product exists only in threadgroup memory.
        constexpr ushort CurrentN = Rows;
        constexpr ushort CurrentValueTile = 16;
        threadgroup float* current_raw_scores = score_storage + M * CurrentValueTile;
        threadgroup bfloat* current_values =
            reinterpret_cast<threadgroup bfloat*>(score_storage + M * CurrentValueTile + M * CurrentN);
        auto current_scores = tensor(current_raw_scores, dextents<int, 2>{CurrentN, M}, array<int, 2>{1, CurrentN});
        constexpr auto current_qk_descriptor = matmul2d_descriptor(M, CurrentN, TileK, false, true, false);
        matmul2d<current_qk_descriptor, execution_simdgroups<8>> current_qk;
        auto current_kt = tensor(query_keys, dextents<int, 2>{D, CurrentN}, array<int, 2>{1, D});
        auto current_k0 = current_kt.slice<TileK, CurrentN>(0, 0);
        auto current =
            current_qk.template get_destination_cooperative_tensor<decltype(q0), decltype(current_k0), float>();
        for (ushort i = 0; i < current.get_capacity(); ++i) {
            current[i] = 0.0f;
        }
        for (ushort chunk = 0; chunk < D / TileK; ++chunk) {
            auto qs = qt.slice<TileK, M>(chunk * TileK, 0);
            auto ks = current_kt.slice<TileK, CurrentN>(chunk * TileK, 0);
            auto partial_scores =
                current_qk.template get_destination_cooperative_tensor<decltype(qs), decltype(ks), float>();
            current_qk.run(qs, ks, partial_scores);
            for (ushort i = 0; i < current.get_capacity(); ++i) {
                current[i] += partial_scores[i];
            }
        }
        current.store(current_scores.slice<CurrentN, M>(0, 0));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (ushort batch = 0; batch < M; batch += 8) {
            ushort matrix_row = batch + simd_group;
            const bool visible = lane < CurrentN && lane <= matrix_row % Rows;
            float score = visible ? current_raw_scores[matrix_row * CurrentN + lane] * 0.08838834765f : -INFINITY;
            float tile_max = simd_max(score);
            float next_max = max(row_max[matrix_row], tile_max);
            float scale = fast::exp(row_max[matrix_row] - next_max);
            float probability = fast::exp(score - next_max);
            float tile_sum = simd_sum(probability);
            if (lane == 0) {
                previous_scale[matrix_row] = scale;
                row_sum[matrix_row] = row_sum[matrix_row] * scale + tile_sum;
                row_max[matrix_row] = next_max;
            }
            if (lane < CurrentValueTile) {
                score_storage[matrix_row * CurrentValueTile + lane] = lane < CurrentN ? probability : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto current_probabilities =
            tensor(score_storage, dextents<int, 2>{CurrentValueTile, M}, array<int, 2>{1, CurrentValueTile});
        auto current_p0 = current_probabilities.slice<CurrentValueTile, M>(0, 0);
        for (uint index = thread_index; index < D * CurrentValueTile; index += 256) {
            uint dimension = index / CurrentValueTile;
            uint token = index % CurrentValueTile;
            current_values[index] = token < CurrentN ? query_values[dimension * CurrentN + token] : bfloat(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto current_vt =
            tensor(current_values, dextents<int, 2>{CurrentValueTile, D}, array<int, 2>{1, int(CurrentValueTile)});
        auto current_v0 = current_vt.slice<CurrentValueTile, D>(0, 0);
        constexpr auto current_pv_descriptor = matmul2d_descriptor(M, D, CurrentValueTile, false, true, false);
        matmul2d<current_pv_descriptor, execution_simdgroups<8>> current_pv;
        auto current_output =
            current_pv.template get_destination_cooperative_tensor<decltype(current_p0), decltype(current_v0), float>();
        current_pv.run(current_p0, current_v0, current_output);
        for (ushort i = 0; i < running.get_capacity(); ++i) {
            auto index = running.get_multidimensional_index(i);
            running[i] = running[i] * previous_scale[index[1]] + current_output[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto accumulator = tensor(partial, dextents<int, 2>{D, M}, array<int, 2>{1, D});
    running.store(accumulator.slice<D, M>(0, 0));
    if (thread_index < M) {
        partial[M * D + thread_index] = row_max[thread_index];
        partial[M * D + M + thread_index] = row_sum[thread_index];
    }
}

// Fixed-order combine of one (lane, query group) pair's split partials into
// the normalized bf16 rows, so the result does not depend on which split
// finished first or on how many lanes ran. The group's 32 rows are its four
// query heads' eight proposal rows; each goes to its place in the lane's
// [proposal row][query head][dim] rows of QHeads query heads, the output
// projection's input, which take the place of the grouped query rows the
// splits have read.
template <uint QHeads>
inline void draft_attention_reduce_phase(device const float* partials, device float* output, uint query_group,
                                         uint splits, uint thread_index) {
    constexpr uint M = GroupRows, D = HeadDim, Rows = QueryRows, Stride = M * D + 2 * M;
    constexpr uint Chunk = D / 8;
    uint row = thread_index / 8;
    uint dim = (thread_index % 8) * Chunk;
    float maximum = -INFINITY;
    for (uint split = 0; split < splits; ++split) {
        maximum = max(maximum, partials[split * Stride + M * D + row]);
    }
    float total = 0.0f;
    float accumulated[Chunk];
    for (uint i = 0; i < Chunk; ++i) {
        accumulated[i] = 0.0f;
    }
    for (uint split = 0; split < splits; ++split) {
        device const float* partial = partials + split * Stride;
        float split_max = partial[M * D + row];
        // A split with no visible key contributes nothing rather than
        // exp(-inf - max) times an all-zero accumulator.
        if (split_max == -INFINITY) {
            continue;
        }
        float scale = fast::exp(split_max - maximum);
        total += scale * partial[M * D + M + row];
        for (uint i = 0; i < Chunk; ++i) {
            accumulated[i] += scale * partial[row * D + dim + i];
        }
    }
    uint proposal_row = row % Rows;
    uint query_head = query_group * (M / Rows) + row / Rows;
    device float* destination = output + (proposal_row * QHeads + query_head) * D + dim;
    for (uint i = 0; i < Chunk; ++i) {
        destination[i] = float(bfloat(accumulated[i] / total));
    }
}


} // namespace tiled_draft

kernel void tensor_tiled_draft_rope(const device float* frequency [[buffer(0)]], const device uint& first [[buffer(1)]],
                                    device float2* phases [[buffer(2)]], constant uint& count [[buffer(3)]],
                                    uint element [[thread_position_in_grid]]) {
    constexpr uint pairs = tiled_draft::HeadDim / 2;
    if (element < count * pairs) {
        const float angle = float(first + element / pairs) * frequency[element % pairs];
        phases[element] = float2(cos(angle), sin(angle));
    }
}

template <class Input>
kernel void draft_prepare(const device Input* qkv [[buffer(0)]], const device bfloat* q_gain [[buffer(1)]],
                          const device bfloat* k_gain [[buffer(2)]], const device float2* phases [[buffer(3)]],
                          device bfloat* queries [[buffer(4)]], device bfloat* keys [[buffer(5)]],
                          device bfloat* values [[buffer(6)]], uint task [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
    using namespace tiled_draft;
    constexpr uint QWidth = Heads * HeadDim, KWidth = KvHeads * HeadDim, Stride = QWidth + 2 * KWidth;
    threadgroup float sums[8];
    threadgroup bfloat normalized[HeadDim];
    const uint element = task * 256 + tid;
    if (element < QueryRows * KWidth) {
        const uint row = element / KWidth, offset = element % KWidth;
        values[offset * QueryRows + row] = bfloat(qkv[row * Stride + QWidth + KWidth + offset]);
    }
    const bool query = task < QueryRows * Heads;
    const uint local = query ? task : task - QueryRows * Heads;
    const uint width = query ? Heads : KvHeads;
    const uint row = local / width, head = local % width;
    const auto source = qkv + row * Stride + (query ? 0 : QWidth) + head * HeadDim;
    const auto destination = (query ? queries : keys) + (head * QueryRows + row) * HeadDim;
    normalize_rotate(
        source, query ? q_gain : k_gain, phases + row * (HeadDim / 2), destination, sums, normalized, tid, lane, sg);
}

template [[host_name("tensor_tiled_draft_prepare")]]
kernel void draft_prepare<float>(const device float*, const device bfloat*, const device bfloat*, const device float2*,
                                 device bfloat*, device bfloat*, device bfloat*, uint, uint, uint, uint);
template [[host_name("tensor_tiled_draft_prepare_bf16")]]
kernel void
draft_prepare<bfloat>(const device bfloat*, const device bfloat*, const device bfloat*, const device float2*,
                      device bfloat*, device bfloat*, device bfloat*, uint, uint, uint, uint);

template <class Input>
kernel void draft_context(const device Input* kv [[buffer(0)]], const device bfloat* gain [[buffer(1)]],
                          const device float2* phases [[buffer(2)]], const device uint& first [[buffer(3)]],
                          const device uint& committed [[buffer(4)]], device bfloat* keys [[buffer(5)]],
                          device bfloat* values [[buffer(6)]], constant uint4& params [[buffer(7)]],
                          uint2 task [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    using namespace tiled_draft;
    constexpr uint KWidth = KvHeads * HeadDim;
    const uint count = params.z ? committed : params.y, position = first + task.y;
    if (position >= params.x || task.y >= count || count - task.y > Window) {
        return;
    }
    threadgroup float sums[8];
    threadgroup bfloat normalized[HeadDim];
    const uint slot = position % Window;
    const auto source = kv + 2 * KWidth * task.y + task.x * HeadDim;
    if (tid < HeadDim) {
        values[(ulong(task.x) * HeadDim + tid) * Window + slot] = bfloat(source[KWidth + tid]);
    }
    normalize_rotate(source,
                     gain,
                     phases + task.y * (HeadDim / 2),
                     keys + (ulong(task.x) * Window + slot) * HeadDim,
                     sums,
                     normalized,
                     tid,
                     lane,
                     sg);
}

template [[host_name("tensor_tiled_draft_context")]]
kernel void
draft_context<float>(const device float*, const device bfloat*, const device float2*, const device uint&,
                     const device uint&, device bfloat*, device bfloat*, constant uint4&, uint2, uint, uint, uint);
template [[host_name("tensor_tiled_draft_context_bf16")]]
kernel void
draft_context<bfloat>(const device bfloat*, const device bfloat*, const device float2*, const device uint&,
                      const device uint&, device bfloat*, device bfloat*, constant uint4&, uint2, uint, uint, uint);

kernel void
tensor_tiled_draft_causal_attention(device bfloat* queries [[buffer(0)]], device bfloat* keys [[buffer(1)]],
                                    device bfloat* values [[buffer(2)]], device bfloat* tail_keys [[buffer(3)]],
                                    device bfloat* tail_values [[buffer(4)]], const device uint& first [[buffer(5)]],
                                    device float* partials [[buffer(6)]], constant uint& value_stride [[buffer(7)]],
                                    uint2 group [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]]) {
    using namespace tiled_draft;
    constexpr uint Scratch = GroupRows * 128, KvSize = Window * HeadDim;
    constexpr uint Partial = GroupRows * (HeadDim + 2);
    threadgroup float work[Scratch + 3 * GroupRows];
    const uint head = group.x / (Groups / KvHeads);
    draft_attention_split_phase(queries + group.x * GroupRows * HeadDim,
                                keys + head * KvSize,
                                values + head * KvSize,
                                tail_keys + head * QueryRows * HeadDim,
                                tail_values + head * QueryRows * HeadDim,
                                partials + (group.x * Splits + group.y) * Partial,
                                value_stride,
                                first,
                                group.y,
                                Splits,
                                work,
                                work + Scratch,
                                work + Scratch + GroupRows,
                                work + Scratch + 2 * GroupRows,
                                tid,
                                lane,
                                sg);
}

kernel void
tensor_tiled_draft_attention_reduce(device const float* partials [[buffer(0)]], device float* out [[buffer(1)]],
                                    uint group [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]]) {
    using namespace tiled_draft;
    draft_attention_reduce_phase<Heads>(partials + group * Splits * GroupRows * (HeadDim + 2), out, group, Splits, tid);
}
