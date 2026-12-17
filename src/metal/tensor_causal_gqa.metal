/** @file @brief Batched causal attention over a contiguous Metal Tensor KV cache. */

struct TensorCausalGqaShape {
    uint tokens, heads, kv_heads, width, history;
};

inline void tensor_causal_gqa_clear(thread simdgroup_float8x8 (&product)[2][2]) {
#pragma unroll
    for (uint m = 0; m < 2; ++m) {
#pragma unroll
        for (uint n = 0; n < 2; ++n) {
            product[m][n] = make_filled_simdgroup_matrix<float, 8>(0.f);
        }
    }
}

template <bool Transposed>
inline void tensor_causal_gqa_multiply(thread simdgroup_float8x8 (&product)[2][2], const threadgroup bfloat* a,
                                       const threadgroup bfloat* b, uint pitch, uint inner, uint n_start) {
    using Fragment = simdgroup_matrix<bfloat, 8, 8>;
    for (uint k = 0; k < inner; k += 8) {
        Fragment lhs[2], rhs[2];
#pragma unroll
        for (uint i = 0; i < 2; ++i) {
            simdgroup_load(lhs[i], a + i * 8 * pitch + k, pitch);
            const uint n = n_start + i * 8;
            simdgroup_load(rhs[i], b + (Transposed ? n * pitch + k : k * pitch + n), pitch, ulong2(0), Transposed);
        }
#pragma unroll
        for (uint m = 0; m < 2; ++m) {
#pragma unroll
            for (uint n = 0; n < 2; ++n) {
                simdgroup_multiply_accumulate(product[m][n], lhs[m], rhs[n], product[m][n]);
            }
        }
    }
}

template <typename CacheVector>
inline void tensor_causal_gqa_qk(const device float4* queries, const device CacheVector* keys, uint first,
                                 device float* scores, constant TensorCausalGqaShape& p, threadgroup bfloat* q,
                                 threadgroup bfloat* k, uint3 tile, uint tid) {
    const uint q_start = tile.y * 16, k_start = tile.x * 32;
    if (first >= p.history || p.tokens > p.history - first || k_start >= first + min(p.tokens, q_start + 16)) {
        return;
    }
    const uint pitch = p.width + 8, head = tile.z, kv_head = head / (p.heads / p.kv_heads);
    const uint vectors = p.width / 4;
    for (uint j = tid; j < 32 * vectors; j += 64) {
        const uint row = j / vectors, d = j % vectors;
        bfloat4 key = bfloat4(0);
        if (k_start + row < first + p.tokens) {
            key = bfloat4(float4(keys[(ulong(k_start + row) * p.kv_heads + kv_head) * vectors + d]));
        }
        *reinterpret_cast<threadgroup bfloat4*>(k + row * pitch + d * 4) = key;
        if (row < 16) {
            bfloat4 query = bfloat4(0);
            if (q_start + row < p.tokens) {
                query = bfloat4(queries[(ulong(q_start + row) * p.heads + head) * vectors + d]);
            }
            *reinterpret_cast<threadgroup bfloat4*>(q + row * pitch + d * 4) = query;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 product[2][2];
    const uint n_start = (tid / 32) * 16;
    tensor_causal_gqa_clear(product);
    tensor_causal_gqa_multiply<true>(product, q, k, pitch, p.width, n_start);
    const uint2 lane = tensor_mma_result_coordinates(tid % 32);
    const float scale = rsqrt(float(p.width));
#pragma unroll
    for (uint m = 0; m < 2; ++m) {
        const uint query = q_start + m * 8 + lane.y;
        if (query >= p.tokens) {
            continue;
        }
        device float* row = scores + (ulong(query) * p.heads + head) * p.history;
#pragma unroll
        for (uint n = 0; n < 2; ++n) {
            const uint key = k_start + n_start + n * 8 + lane.x;
            if (key <= first + query) {
                row[key] = float(bfloat(product[m][n].thread_elements()[0] * scale));
            }
            if (key + 1 <= first + query) {
                row[key + 1] = float(bfloat(product[m][n].thread_elements()[1] * scale));
            }
        }
    }
}

#define TENSOR_CAUSAL_GQA_QK(Name, CacheVector)                                                                        \
    kernel void Name(const device float4* queries [[buffer(0)]],                                                       \
                     const device CacheVector* keys [[buffer(1)]],                                                     \
                     constant uint& first [[buffer(2)]],                                                               \
                     device float* scores [[buffer(3)]],                                                               \
                     constant TensorCausalGqaShape& p [[buffer(4)]],                                                   \
                     uint3 tile [[threadgroup_position_in_grid]],                                                      \
                     uint tid [[thread_index_in_threadgroup]]) {                                                       \
        threadgroup bfloat q[16 * 264], k[32 * 264];                                                                   \
        tensor_causal_gqa_qk(queries, keys, first, scores, p, q, k, tile, tid);                                        \
    }
TENSOR_CAUSAL_GQA_QK(tensor_causal_gqa_qk_f16, half4)
TENSOR_CAUSAL_GQA_QK(tensor_causal_gqa_qk_bf16, bfloat4)
#undef TENSOR_CAUSAL_GQA_QK

kernel void
tensor_causal_gqa_softmax_f32(device float* scores [[buffer(0)]], constant uint& first [[buffer(1)]],
                              device atomic_uint* status [[buffer(2)]], constant TensorCausalGqaShape& p [[buffer(3)]],
                              uint2 tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    if (first >= p.history || p.tokens > p.history - first) {
        if (!lane) {
            atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
        }
        return;
    }
    device float* row = scores + (ulong(tile.y) * p.heads + tile.x) * p.history;
    const uint visible = first + tile.y + 1;
    float maximum = -INFINITY, sum = 0;
    for (uint column = lane; column < visible; column += 32) {
        maximum = max(maximum, row[column]);
    }
    maximum = simd_max(maximum);
    for (uint column = lane; column < visible; column += 32) {
        const float weight = fast::exp(row[column] - maximum);
        sum += weight;
        row[column] = weight;
    }
    const float inverse_sum = 1.f / simd_sum(sum);
    for (uint column = lane; column < visible; column += 32) {
        row[column] *= inverse_sum;
    }
}

template <typename CacheVector>
inline void tensor_causal_gqa_pv(const device float* scores, const device CacheVector* values, uint first,
                                 device float* output, device atomic_uint* status, constant TensorCausalGqaShape& p,
                                 threadgroup bfloat* a, threadgroup bfloat* b, uint3 tile, uint tid) {
    if (first >= p.history || p.tokens > p.history - first) {
        return;
    }
    constexpr uint depth = 32, pitch = 40;
    const uint q_start = tile.y * 16, d_start = tile.x * 32, head = tile.z;
    const uint kv_head = head / (p.heads / p.kv_heads), vectors = p.width / 4;
    const uint limit = first + min(q_start + 16, p.tokens);
    const uint n_start = (tid / 32) * 16;
    simdgroup_float8x8 product[2][2];
    tensor_causal_gqa_clear(product);
    for (uint base = 0; base < limit; base += depth) {
#pragma unroll
        for (uint j = tid; j < 16 * depth / 4; j += 64) {
            const uint query = q_start + j / 8, column = (j % 8) * 4;
            float4 weights = 0.f;
            if (query < p.tokens) {
                const uint visible = first + query + 1;
                const device float* row = scores + (ulong(query) * p.heads + head) * p.history;
#pragma unroll
                for (uint i = 0; i < 4; ++i) {
                    const uint key = base + column + i;
                    if (key < visible) {
                        weights[i] = row[key];
                    }
                }
            }
            *reinterpret_cast<threadgroup bfloat4*>(a + (j / 8) * pitch + column) = bfloat4(weights);
        }
#pragma unroll
        for (uint j = tid; j < depth * 8; j += 64) {
            const uint key = base + j / 8, column = j % 8;
            bfloat4 value = bfloat4(0);
            if (key < limit) {
                value = bfloat4(float4(values[(ulong(key) * p.kv_heads + kv_head) * vectors + d_start / 4 + column]));
            }
            *reinterpret_cast<threadgroup bfloat4*>(b + (j / 8) * pitch + column * 4) = value;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tensor_causal_gqa_multiply<false>(product, a, b, pitch, depth, n_start);
        if (base + depth < limit) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    const uint2 lane = tensor_mma_result_coordinates(tid % 32);
#pragma unroll
    for (uint m = 0; m < 2; ++m) {
        const uint query = q_start + m * 8 + lane.y;
        if (query >= p.tokens) {
            continue;
        }
        device float2* row = reinterpret_cast<device float2*>(output + (ulong(query) * p.heads + head) * p.width);
#pragma unroll
        for (uint n = 0; n < 2; ++n) {
            const float2 result(product[m][n].thread_elements()[0], product[m][n].thread_elements()[1]);
            tensor_graph_check(result.x, status);
            tensor_graph_check(result.y, status);
            row[(d_start + n_start + n * 8 + lane.x) / 2] = result;
        }
    }
}

#define TENSOR_CAUSAL_GQA_PV(Name, CacheVector)                                                                        \
    kernel void Name(const device float* scores [[buffer(0)]],                                                         \
                     const device CacheVector* values [[buffer(1)]],                                                   \
                     constant uint& first [[buffer(2)]],                                                               \
                     device float* output [[buffer(3)]],                                                               \
                     device atomic_uint* status [[buffer(4)]],                                                         \
                     constant TensorCausalGqaShape& p [[buffer(5)]],                                                   \
                     uint3 tile [[threadgroup_position_in_grid]],                                                      \
                     uint tid [[thread_index_in_threadgroup]]) {                                                       \
        threadgroup bfloat a[16 * 40], b[32 * 40];                                                                     \
        tensor_causal_gqa_pv(scores, values, first, output, status, p, a, b, tile, tid);                               \
    }
TENSOR_CAUSAL_GQA_PV(tensor_causal_gqa_pv_f16, half4)
TENSOR_CAUSAL_GQA_PV(tensor_causal_gqa_pv_bf16, bfloat4)
#undef TENSOR_CAUSAL_GQA_PV

struct TensorCausalSdpaShape {
    uint tokens, heads, kv_heads, width, capacity;
    float scale;
};

// Four lanes own the eight columns of one 8x8 matrix row.
inline float tensor_sdpa_row_max(float value) {
    value = max(value, simd_shuffle_xor(value, 1));
    return max(value, simd_shuffle_xor(value, 8));
}

inline float tensor_sdpa_row_sum(float value) {
    value += simd_shuffle_xor(value, 1);
    return value + simd_shuffle_xor(value, 8);
}

template <bool Pending, uint Width, uint KeyRows, uint Threads>
inline void tensor_sdpa_load_kv(const device half4* cache, const device half4* pending, threadgroup bfloat* tile,
                                uint base, uint limit, uint first, uint head, uint heads, uint tid) {
    constexpr uint vectors = Width / 4, pitch = Width + 8;
    for (uint j = tid; j < KeyRows * vectors; j += Threads) {
        const uint row = j / vectors, col = j % vectors, pos = base + row;
        bfloat4 value(0);
        if (pos < limit) {
            const bool append = Pending && pos >= first;
            const auto source = append ? pending : cache;
            const uint index = append ? pos - first : pos;
            value = bfloat4(float4(source[(ulong(index) * heads + head) * vectors + col]));
        }
        *reinterpret_cast<threadgroup bfloat4*>(tile + row * pitch + col * 4) = value;
    }
}

// Each SIMD group owns eight query rows and keeps all of their output in registers.
template <bool Pending, uint Width, uint QueryRows, uint KeyRows>
inline void tensor_causal_sdpa_f16(const device float4* queries, const device half4* keys, const device half4* values,
                                   const device half4* pending_keys, const device half4* pending_values, uint first,
                                   device float* output, device atomic_uint* status, TensorCausalSdpaShape p,
                                   uint2 group, uint tid, threadgroup bfloat* q, threadgroup bfloat* kv) {
    constexpr uint threads = QueryRows / 8 * 32, vectors = Width / 4, pitch = Width + 8;
    constexpr uint key_tiles = KeyRows / 8, value_tiles = Width / 8;
    using Bf16Tile = simdgroup_matrix<bfloat, 8, 8>;

    if (first > p.capacity || (!Pending && p.tokens > p.capacity - first)) {
        if (tid == 0) {
            atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
        }
        return;
    }
    const uint head = group.x, kv_head = head / (p.heads / p.kv_heads);
    const uint q_start = group.y * QueryRows;
    const uint valid_queries = min(QueryRows, p.tokens - q_start);
    const uint limit = first + q_start + valid_queries;
    const uint simd = tid / 32;
    const auto lane = tensor_mma_result_coordinates(tid % 32);
    const uint query = simd * 8 + lane.y;
    const uint visible = first + q_start + query + 1;
    for (uint j = tid; j < QueryRows * vectors; j += threads) {
        const uint row = j / vectors, col = j % vectors;
        bfloat4 value(0);
        if (row < valid_queries) {
            value = bfloat4(queries[(ulong(q_start + row) * p.heads + head) * vectors + col]);
        }
        *reinterpret_cast<threadgroup bfloat4*>(q + row * pitch + col * 4) = value;
    }

    simdgroup_float8x8 result[value_tiles];
#pragma unroll
    for (uint d = 0; d < value_tiles; ++d) {
        result[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    }
    float maximum = -INFINITY, mass = 0.f;
    for (uint base = 0; base < limit; base += KeyRows) {
        tensor_sdpa_load_kv<Pending, Width, KeyRows, threads>(
            keys, pending_keys, kv, base, limit, first, kv_head, p.kv_heads, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 scores[key_tiles];
#pragma unroll
        for (uint n = 0; n < key_tiles; ++n) {
            scores[n] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
        }
        for (uint d = 0; d < Width; d += 8) {
            Bf16Tile lhs;
            simdgroup_load(lhs, q + simd * 8 * pitch + d, pitch);
#pragma unroll
            for (uint n = 0; n < key_tiles; ++n) {
                Bf16Tile rhs;
                simdgroup_load(rhs, kv + n * 8 * pitch + d, pitch, ulong2(0), true);
                simdgroup_multiply_accumulate(scores[n], lhs, rhs, scores[n]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        Bf16Tile probability[key_tiles];
        float2 logits[key_tiles];
        float new_max = maximum;
#pragma unroll
        for (uint n = 0; n < key_tiles; ++n) {
            const uint key = base + n * 8 + lane.x;
            const float2 dots(scores[n].thread_elements()[0], scores[n].thread_elements()[1]);
            const bool valid = query < valid_queries;
            logits[n] = select(float2(-INFINITY),
                               float2(bfloat2(dots * p.scale)),
                               bool2(valid && key < visible, valid && key + 1 < visible));
            new_max = max(new_max, max(logits[n].x, logits[n].y));
        }
        new_max = tensor_sdpa_row_max(new_max);
        const float shift = query < valid_queries ? new_max : 0.f;
        const float keep = fast::exp(maximum - shift);
        float tile_mass = 0.f;
#pragma unroll
        for (uint n = 0; n < key_tiles; ++n) {
            const float2 weight = fast::exp(logits[n] - shift);
            tile_mass += weight.x + weight.y;
            probability[n].thread_elements()[0] = bfloat(weight.x);
            probability[n].thread_elements()[1] = bfloat(weight.y);
        }
        mass = mass * keep + tensor_sdpa_row_sum(tile_mass);
        maximum = new_max;

        tensor_sdpa_load_kv<Pending, Width, KeyRows, threads>(
            values, pending_values, kv, base, limit, first, kv_head, p.kv_heads, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
        for (uint d = 0; d < value_tiles; ++d) {
            result[d].thread_elements()[0] *= keep;
            result[d].thread_elements()[1] *= keep;
#pragma unroll
            for (uint n = 0; n < key_tiles; ++n) {
                Bf16Tile rhs;
                simdgroup_load(rhs, kv + n * 8 * pitch + d * 8, pitch);
                simdgroup_multiply_accumulate(result[d], probability[n], rhs, result[d]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (query < valid_queries) {
        const float inverse = 1.f / mass;
        auto out = output + (ulong(q_start + query) * p.heads + head) * Width;
#pragma unroll
        for (uint d = 0; d < value_tiles; ++d) {
            const float2 value = float2(result[d].thread_elements()[0], result[d].thread_elements()[1]) * inverse;
            tensor_graph_check(value.x, status);
            tensor_graph_check(value.y, status);
            out[d * 8 + lane.x] = value.x;
            out[d * 8 + lane.x + 1] = value.y;
        }
    }
}

#define TENSOR_CAUSAL_SDPA(Name, Width, Q, K)                                                                          \
    kernel void Name(const device float4* q [[buffer(0)]],                                                             \
                     const device half4* k [[buffer(1)]],                                                              \
                     const device half4* v [[buffer(2)]],                                                              \
                     const device uint& first [[buffer(3)]],                                                           \
                     device float* out [[buffer(4)]],                                                                  \
                     device atomic_uint* status [[buffer(5)]],                                                         \
                     constant TensorCausalSdpaShape& p [[buffer(6)]],                                                  \
                     uint2 group [[threadgroup_position_in_grid]],                                                     \
                     uint tid [[thread_index_in_threadgroup]]) {                                                       \
        alignas(8) threadgroup bfloat queries[Q * (Width + 8)], kv[K * (Width + 8)];                                   \
        tensor_causal_sdpa_f16<false, Width, Q, K>(                                                                    \
            q, k, v, nullptr, nullptr, first, out, status, p, group, tid, queries, kv);                                \
    }                                                                                                                  \
    kernel void Name##_pending(const device float4* q [[buffer(0)]],                                                   \
                               const device half4* k [[buffer(1)]],                                                    \
                               const device half4* v [[buffer(2)]],                                                    \
                               const device uint& first [[buffer(3)]],                                                 \
                               device float* out [[buffer(4)]],                                                        \
                               device atomic_uint* status [[buffer(5)]],                                               \
                               constant TensorCausalSdpaShape& p [[buffer(6)]],                                        \
                               const device half4* pk [[buffer(7)]],                                                   \
                               const device half4* pv [[buffer(8)]],                                                   \
                               uint2 group [[threadgroup_position_in_grid]],                                           \
                               uint tid [[thread_index_in_threadgroup]]) {                                             \
        alignas(8) threadgroup bfloat queries[Q * (Width + 8)], kv[K * (Width + 8)];                                   \
        tensor_causal_sdpa_f16<true, Width, Q, K>(q, k, v, pk, pv, first, out, status, p, group, tid, queries, kv);    \
    }
TENSOR_CAUSAL_SDPA(tensor_causal_sdpa_f16_d32, 32, 32, 16)
TENSOR_CAUSAL_SDPA(tensor_causal_sdpa_f16_d64, 64, 32, 16)
TENSOR_CAUSAL_SDPA(tensor_causal_sdpa_f16_d96, 96, 32, 16)
TENSOR_CAUSAL_SDPA(tensor_causal_sdpa_f16_d128, 128, 32, 16)
TENSOR_CAUSAL_SDPA(tensor_causal_sdpa_f16_d160, 160, 32, 16)
TENSOR_CAUSAL_SDPA(tensor_causal_sdpa_f16_d192, 192, 32, 16)
TENSOR_CAUSAL_SDPA(tensor_causal_sdpa_f16_d224, 224, 32, 16)
TENSOR_CAUSAL_SDPA(tensor_causal_sdpa_f16_d256, 256, 32, 16)
#undef TENSOR_CAUSAL_SDPA

// Pack the causal triangle of an eight-row tile into threadgroup memory.
inline uint tensor_ordered_sdpa_row(uint row, uint first_visible) {
    return row * first_visible + row * (row ? row - 1 : 0) / 2;
}

constant constexpr uint tensor_ordered_sdpa_kv_tile = 16;

template <bool CausalEdge, uint OutputTiles>
inline void tensor_ordered_sdpa_pv_tile(thread simdgroup_float8x8 (&result)[OutputTiles], const threadgroup bfloat* row,
                                        const device bfloat2* value_lane, uint tile, uint2 lane, uint value_stride,
                                        uint valid, uint visible, uint limit) {
    using Matrix = simdgroup_matrix<bfloat, 8, 8>;
    const uint col = tile + lane.x;
    const uint y = tile + lane.y;
    Matrix probability;
    if constexpr (CausalEdge) {
        probability.thread_elements()[0] = lane.y < valid && col < visible ? row[col] : bfloat(0.f);
        probability.thread_elements()[1] = lane.y < valid && col + 1 < visible ? row[col + 1] : bfloat(0.f);
    } else {
        probability.thread_elements()[0] = row[col];
        probability.thread_elements()[1] = row[col + 1];
    }
#pragma unroll
    for (uint d = 0; d < OutputTiles; ++d) {
        bfloat2 value(bfloat(0.f));
        if (!CausalEdge || y < limit) {
            value = value_lane[ulong(y) * value_stride + d * 4];
        }
        Matrix rhs;
        rhs.thread_elements()[0] = value.x;
        rhs.thread_elements()[1] = value.y;
        simdgroup_multiply_accumulate(result[d], probability, rhs, result[d]);
    }
}

inline void
tensor_ordered_sdpa_f16(const device float2* queries, const device bfloat2* keys, const device bfloat2* values,
                        uint first, device float2* output, device atomic_uint* status, TensorCausalSdpaShape p,
                        uint2 group, uint tid, threadgroup bfloat* scores) {
    constexpr uint width = 256, tiles = 4, key_tiles = 2;
    if (first >= p.capacity || p.tokens > p.capacity - first) {
        if (tid == 0) {
            atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
        }
        return;
    }
    const uint q_start = group.y * 8, head = group.x, kv_head = head / (p.heads / p.kv_heads);
    const uint valid = min(8u, p.tokens - q_start), first_visible = first + q_start + 1;
    const uint limit = first + q_start + valid, simd = tid / 32, index = tid % 32;
    const auto lane = tensor_mma_result_coordinates(index);
    using Matrix = simdgroup_matrix<bfloat, 8, 8>;

    {
        Matrix q[width / 8];
#pragma unroll
        for (uint d = 0; d < width / 8; ++d) {
            float2 row(0.f);
            if (lane.y < valid) {
                row = queries[(ulong(q_start + lane.y) * p.heads + head) * (width / 2) + d * 4 + lane.x / 2];
            }
            q[d].thread_elements()[0] = bfloat(row.x);
            q[d].thread_elements()[1] = bfloat(row.y);
        }
        for (uint tile = simd * key_tiles * 8; tile < limit; tile += tiles * key_tiles * 8) {
            simdgroup_float8x8 product[key_tiles];
#pragma unroll
            for (uint n = 0; n < key_tiles; ++n) {
                product[n] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
            }
#pragma unroll
            for (uint d = 0; d < width / 8; ++d) {
                const uint column = d * 8 + lane.y;
#pragma unroll
                for (uint n = 0; n < key_tiles; ++n) {
                    const uint key = tile + n * 8 + lane.x;
                    constexpr uint key_pairs = tensor_ordered_sdpa_kv_tile / 2;
                    const uint block = key / tensor_ordered_sdpa_kv_tile;
                    const uint offset = key % tensor_ordered_sdpa_kv_tile / 2;
                    const auto pair =
                        keys[((ulong(block) * p.kv_heads + kv_head) * width + column) * key_pairs + offset];
                    Matrix rhs;
                    rhs.thread_elements()[0] = pair.x;
                    rhs.thread_elements()[1] = pair.y;
                    simdgroup_multiply_accumulate(product[n], q[d], rhs, product[n]);
                }
            }
            if (lane.y < valid) {
                const auto dst = scores + tensor_ordered_sdpa_row(lane.y, first_visible);
                const uint visible = first_visible + lane.y;
#pragma unroll
                for (uint n = 0; n < key_tiles; ++n) {
                    const uint key = tile + n * 8 + lane.x;
                    if (key < visible) {
                        dst[key] = bfloat(product[n].thread_elements()[0] * p.scale);
                    }
                    if (key + 1 < visible) {
                        dst[key + 1] = bfloat(product[n].thread_elements()[1] * p.scale);
                    }
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint row = simd; row < valid; row += tiles) {
        const uint visible = first_visible + row;
        auto weights = scores + tensor_ordered_sdpa_row(row, first_visible);
        float maximum = -INFINITY, sum = 0.f;
        for (uint i = index; i < visible; i += 32) {
            maximum = max(maximum, float(weights[i]));
        }
        maximum = simd_max(maximum);
        for (uint i = index; i < visible; i += 32) {
            sum += fast::exp(float(weights[i]) - maximum);
        }
        const float inverse = 1.f / simd_sum(sum);
        for (uint i = index; i < visible; i += 32) {
            weights[i] = bfloat(fast::exp(float(weights[i]) - maximum) * inverse);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr uint columns_per_simd = width / tiles, output_tiles = columns_per_simd / 8;
    simdgroup_float8x8 result[output_tiles];
#pragma unroll
    for (uint d = 0; d < output_tiles; ++d) {
        result[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    }
    // Every key before this boundary is visible to all eight rows. The last query block
    // can have fewer than eight rows, in which case the masked loop handles the whole block.
    const uint full_tiles_end = valid == 8 ? first_visible & ~7u : 0;
    const uint visible = first_visible + lane.y;
    const auto row = scores + tensor_ordered_sdpa_row(lane.y, first_visible);
    const auto value_lane = values + (ulong(kv_head) * width + simd * columns_per_simd + lane.x) / 2;
    const uint value_stride = p.kv_heads * (width / 2);
    for (uint tile = 0; tile < full_tiles_end; tile += 8) {
        tensor_ordered_sdpa_pv_tile<false>(result, row, value_lane, tile, lane, value_stride, valid, visible, limit);
    }
    for (uint tile = full_tiles_end; tile < limit; tile += 8) {
        tensor_ordered_sdpa_pv_tile<true>(result, row, value_lane, tile, lane, value_stride, valid, visible, limit);
    }
    if (lane.y < valid) {
        const auto dst = output + (ulong(q_start + lane.y) * p.heads + head) * (width / 2);
#pragma unroll
        for (uint d = 0; d < output_tiles; ++d) {
            const float2 value(result[d].thread_elements()[0], result[d].thread_elements()[1]);
            tensor_graph_check(value.x, status);
            tensor_graph_check(value.y, status);
            dst[(simd * columns_per_simd + d * 8 + lane.x) / 2] = value;
        }
    }
}

// Convert K/V once for all query tiles and heads sharing the same cache head.
// Store K as [token block, KV head, column, token within block] for vector loads along the QK reduction tiles.
template <bool Int8, typename CacheVector>
inline void tensor_causal_sdpa_pack_kv_impl(
    const device CacheVector* keys, const device CacheVector* values, uint first, device bfloat2* packed_keys,
    device bfloat2* packed_values, TensorCausalSdpaShape p, const device float* key_scales,
    const device float* value_scales,
    threadgroup bfloat (&key_tile)[tensor_ordered_sdpa_kv_tile][tensor_ordered_sdpa_kv_tile + 1], uint3 group,
    uint tid) {
    if (first >= p.capacity || p.tokens > p.capacity - first) {
        return;
    }
    constexpr uint tile_width = tensor_ordered_sdpa_kv_tile;
    const uint visible = first + p.tokens;
    const uint block_start = group.y * tile_width;
    if (block_start >= visible) {
        return;
    }
    const uint position = tid / (tile_width / 2), pair = tid % (tile_width / 2);
    const uint token = block_start + position;
    const uint column = group.x * tile_width / 2 + pair;
    const auto entry = ulong(token) * p.kv_heads + group.z;
    const auto source = entry * (p.width / 2) + column;
    float2 k = 0.f, v = 0.f;
    if (token < visible) {
        k = float2(keys[source]);
        v = float2(values[source]);
        if constexpr (Int8) {
            k *= key_scales[entry];
            v *= value_scales[entry];
        }
    }
    const bfloat2 key = bfloat2(k);
    packed_values[source] = bfloat2(v);
    key_tile[position][2 * pair] = key.x;
    key_tile[position][2 * pair + 1] = key.y;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const auto key_column = (ulong(group.y) * p.kv_heads + group.z) * p.width + group.x * tile_width + position;
    const auto destination = key_column * (tile_width / 2) + pair;
    packed_keys[destination] = bfloat2(key_tile[2 * pair][position], key_tile[2 * pair + 1][position]);
}

kernel void
tensor_causal_sdpa_pack_kv(const device half2* keys [[buffer(0)]], const device half2* values [[buffer(1)]],
                           constant uint& first [[buffer(2)]], device bfloat2* packed_keys [[buffer(3)]],
                           device bfloat2* packed_values [[buffer(4)]], constant TensorCausalSdpaShape& p [[buffer(5)]],
                           uint3 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat key_tile[tensor_ordered_sdpa_kv_tile][tensor_ordered_sdpa_kv_tile + 1];
    tensor_causal_sdpa_pack_kv_impl<false>(
        keys, values, first, packed_keys, packed_values, p, nullptr, nullptr, key_tile, group, tid);
}

kernel void
tensor_causal_sdpa_pack_bf16_kv(const device bfloat2* keys [[buffer(0)]], const device bfloat2* values [[buffer(1)]],
                                constant uint& first [[buffer(2)]], device bfloat2* packed_keys [[buffer(3)]],
                                device bfloat2* packed_values [[buffer(4)]],
                                constant TensorCausalSdpaShape& p [[buffer(5)]],
                                uint3 group [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat key_tile[tensor_ordered_sdpa_kv_tile][tensor_ordered_sdpa_kv_tile + 1];
    tensor_causal_sdpa_pack_kv_impl<false>(
        keys, values, first, packed_keys, packed_values, p, nullptr, nullptr, key_tile, group, tid);
}

kernel void tensor_causal_sdpa_pack_int8_kv(
    const device char2* keys [[buffer(0)]], const device char2* values [[buffer(1)]],
    constant uint& first [[buffer(2)]], device bfloat2* packed_keys [[buffer(3)]],
    device bfloat2* packed_values [[buffer(4)]], const device float* key_scales [[buffer(5)]],
    const device float* value_scales [[buffer(6)]], constant TensorCausalSdpaShape& p [[buffer(7)]],
    uint3 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat key_tile[tensor_ordered_sdpa_kv_tile][tensor_ordered_sdpa_kv_tile + 1];
    tensor_causal_sdpa_pack_kv_impl<true>(
        keys, values, first, packed_keys, packed_values, p, key_scales, value_scales, key_tile, group, tid);
}

kernel void
tensor_causal_sdpa_ordered_packed_1152(const device float2* q [[buffer(0)]], const device bfloat2* k [[buffer(1)]],
                                       const device bfloat2* v [[buffer(2)]], const device uint& first [[buffer(3)]],
                                       device float2* out [[buffer(4)]], device atomic_uint* status [[buffer(5)]],
                                       constant TensorCausalSdpaShape& p [[buffer(6)]],
                                       uint2 group [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat scores[1152 * 8];
    tensor_ordered_sdpa_f16(q, k, v, first, out, status, p, group, tid, scores);
}
