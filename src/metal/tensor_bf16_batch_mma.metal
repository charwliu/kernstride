// BF16 operands, F32 accumulators and BF16 outputs for packet-driven tensor graphs.
// Included by tensor_bf16_batch.metal with the row packet helpers in scope.
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_tensor>
#include "tensor_simd_mma.metal"

#include "tensor_expert_grouping.metal"


struct __attribute__((packed)) BfNativeWeightScalar {
    ushort word;
};
static_assert(alignof(BfNativeWeightScalar) == 1 && sizeof(BfNativeWeightScalar) == 2);

inline bfloat bf_native_weight_scalar(const device uchar* w, uint index) {
    return as_type<bfloat>(reinterpret_cast<const device BfNativeWeightScalar*>(w + 2 * index)->word);
}

// Metal Performance Primitives require aligned BF16 operands. The host selects
// a SIMD kernel with packed loads for odd-byte Safetensors spans.
template <uint M, uint K>
inline void bf_native_tensor_dense(const device uchar* weights, device bfloat* activation, device bfloat* output,
                                   const device uint* packet, device atomic_uint* status, uint4 p, uint2 group) {
    using namespace mpp::tensor_ops;
    constexpr uint N = 32;
    constexpr auto descriptor = matmul2d_descriptor(M, N, K, false, true, false);
    const uint token = group.y * M, row = group.x * N, count = bf_count(packet, p.x);
    if (token >= count) {
        return;
    }
    using Left = tensor<device bfloat, extents<int, K, M>, tensor_inline>;
    using Right = tensor<device bfloat, extents<int, K, N>, tensor_inline>;
    Left a(activation + token * K, extents<int, K, M>{});
    auto w = reinterpret_cast<device bfloat*>(const_cast<device uchar*>(weights));
    Right b(w + row * K, extents<int, K, N>{});
    matmul2d<descriptor, execution_simdgroups<4>> op;
    auto result = op.template get_destination_cooperative_tensor<Left, Right, float>();
    op.run(a, b, result);
    for (uint i = 0; i < result.get_capacity(); ++i) {
        if (!result.is_valid_element(i)) {
            continue;
        }
        const auto xy = result.get_multidimensional_index(i);
        if (token + xy[1] >= count) {
            continue;
        }
        const bfloat value = bfloat(result[i]);
        bf_check((as_type<ushort>(value) & 0x7f80u) != 0x7f80u, status);
        output[(token + xy[1]) * p.z + row + xy[0]] = value;
    }
}

kernel void bf_native_dense_32x32_k2048(const device uchar* weights [[buffer(0)]],
                                        device bfloat* activation [[buffer(1)]], device bfloat* output [[buffer(2)]],
                                        BF_PACKET, uint2 group [[threadgroup_position_in_grid]]) {
    bf_native_tensor_dense<32, 2048>(weights, activation, output, packet, status, p, group);
}

kernel void
bf_native_dense_tensor_64x32_k2048(const device uchar* weights [[buffer(0)]], device bfloat* activation [[buffer(1)]],
                                   device bfloat* output [[buffer(2)]], BF_PACKET,
                                   uint2 group [[threadgroup_position_in_grid]]) {
    bf_native_tensor_dense<64, 2048>(weights, activation, output, packet, status, p, group);
}

kernel void
bf_native_dense_tensor_64x32_k4096(const device uchar* weights [[buffer(0)]], device bfloat* activation [[buffer(1)]],
                                   device bfloat* output [[buffer(2)]], BF_PACKET,
                                   uint2 group [[threadgroup_position_in_grid]]) {
    bf_native_tensor_dense<64, 4096>(weights, activation, output, packet, status, p, group);
}

template <uint M, uint N, uint K, uint Chunk, bool RegisterLoad = false>
inline void bf_native_simd_dense(const device uchar* weights, const device bfloat* activation, device bfloat* out,
                                 const device uint* packet, device atomic_uint* status, uint4 p, uint2 group, uint lane,
                                 threadgroup bfloat* shared_a, threadgroup bfloat* shared_b) {
    constexpr uint Block = 8, Threads = 128, Pitch = Chunk + 8;
    constexpr uint MA = M / (2 * Block), NB = N / (2 * Block);
    const uint token = group.y * M, column = group.x * N, count = bf_count(packet, p.x);
    if (token >= count) {
        return;
    }
    const uint simd = lane / 32, in_simd = lane % 32;
    const uint quadrant_a = (simd / 2) * M / 2, quadrant_b = (simd % 2) * N / 2;
    tensor_simd_mma::F32Fragment sums[MA][NB];
    tensor_simd_mma::clear(sums);

    const uint2 position = tensor_simd_mma::result_coordinates(in_simd);
    const uint x = position.x, y = position.y;

    if constexpr (RegisterLoad) {
        for (uint step = 0; step < K; step += Block) {
            simdgroup_matrix<bfloat, Block, Block> a[MA], b[NB];
#pragma unroll
            for (uint i = 0; i < MA; ++i) {
                const uint index = (token + quadrant_a + i * Block + y) * K + step + x;
                const bfloat2 v = *reinterpret_cast<const device bfloat2*>(activation + index);
                a[i].thread_elements()[0] = v.x;
                a[i].thread_elements()[1] = v.y;
            }
#pragma unroll
            for (uint j = 0; j < NB; ++j) {
                const uint index = (column + quadrant_b + j * Block + x) * K + step + y;
                b[j].thread_elements()[0] = bf_native_weight_scalar(weights, index);
                b[j].thread_elements()[1] = bf_native_weight_scalar(weights, index + K);
            }
            tensor_simd_mma::add(sums, a, b);
        }
    } else {
        for (uint base = 0; base < K; base += Chunk) {
            // Four adjacent BF16 words per thread. The packed load is legal
            // for the original Safetensors base, including odd-byte offsets.
            for (uint i = lane * 4; i < M * Chunk; i += Threads * 4) {
                const uint r = i / Chunk, c = i % Chunk;
                *reinterpret_cast<threadgroup bfloat4*>(shared_a + r * Pitch + c) =
                    *reinterpret_cast<const device bfloat4*>(activation + (token + r) * K + base + c);
            }
            for (uint i = lane * 4; i < N * Chunk; i += Threads * 4) {
                const uint r = i / Chunk, c = i % Chunk;
                const uint pos = (column + r) * K + base + c;
                const auto raw = reinterpret_cast<const device TensorBf16WeightPair*>(weights + 2 * pos);
                *reinterpret_cast<threadgroup bfloat4*>(shared_b + r * Pitch + c) =
                    as_type<bfloat4>(uint2(raw[0].word, raw[1].word));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
            for (uint step = 0; step < Chunk; step += Block) {
                simdgroup_matrix<bfloat, Block, Block> a[MA], b[NB];
#pragma unroll
                for (uint i = 0; i < MA; ++i) {
                    simdgroup_load(a[i], shared_a + (quadrant_a + i * Block) * Pitch + step, Pitch);
                }
#pragma unroll
                for (uint j = 0; j < NB; ++j) {
                    simdgroup_load(b[j], shared_b + (quadrant_b + j * Block) * Pitch + step, Pitch, ulong2(0), true);
                }
                tensor_simd_mma::add(sums, a, b);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

#pragma unroll
    for (uint i = 0; i < MA; ++i) {
        const uint t = token + quadrant_a + i * Block + y;
        if (t >= count) {
            continue;
        }
#pragma unroll
        for (uint j = 0; j < NB; ++j) {
            const uint r = column + quadrant_b + j * Block + x;
            const float2 values = sums[i][j].result();
            const bfloat2 v(bfloat(values.x), bfloat(values.y));
            const uint2 bits(as_type<ushort>(v.x), as_type<ushort>(v.y));
            bf_check(all((bits & 0x7f80u) != 0x7f80u), status);
            *reinterpret_cast<device bfloat2*>(out + t * p.z + r) = v;
        }
    }
}

kernel void
bf_native_dense_regs_32x32_k512(const device uchar* weights [[buffer(0)]],
                                const device bfloat* activation [[buffer(1)]], device bfloat* output [[buffer(2)]],
                                BF_PACKET, uint2 group [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_threadgroup]]) {
    bf_native_simd_dense<32, 32, 512, 32, true>(
        weights, activation, output, packet, status, p, group, lane, nullptr, nullptr);
}

kernel void
bf_native_dense_regs_32x32_k2048(const device uchar* weights [[buffer(0)]],
                                 const device bfloat* activation [[buffer(1)]], device bfloat* output [[buffer(2)]],
                                 BF_PACKET, uint2 group [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_threadgroup]]) {
    bf_native_simd_dense<32, 32, 2048, 32, true>(
        weights, activation, output, packet, status, p, group, lane, nullptr, nullptr);
}

kernel void
bf_native_dense_regs_32x32_k4096(const device uchar* weights [[buffer(0)]],
                                 const device bfloat* activation [[buffer(1)]], device bfloat* output [[buffer(2)]],
                                 BF_PACKET, uint2 group [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_threadgroup]]) {
    bf_native_simd_dense<32, 32, 4096, 32, true>(
        weights, activation, output, packet, status, p, group, lane, nullptr, nullptr);
}

kernel void
bf_native_dense_64x32_k512(const device uchar* w [[buffer(0)]], device bfloat* x [[buffer(1)]],
                           device bfloat* y [[buffer(2)]], BF_PACKET, uint2 group [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_threadgroup]]) {
    threadgroup bfloat a[64 * 40], b[32 * 40];
    bf_native_simd_dense<64, 32, 512, 32>(w, x, y, packet, status, p, group, lane, a, b);
}

kernel void
bf_native_dense_64x32_k2048(const device uchar* w [[buffer(0)]], device bfloat* x [[buffer(1)]],
                            device bfloat* y [[buffer(2)]], BF_PACKET, uint2 group [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_threadgroup]]) {
    threadgroup bfloat a[64 * (32 + 8)], b[32 * (32 + 8)];
    bf_native_simd_dense<64, 32, 2048, 32>(w, x, y, packet, status, p, group, lane, a, b);
}

kernel void
bf_native_dense_64x32_k4096(const device uchar* w [[buffer(0)]], device bfloat* x [[buffer(1)]],
                            device bfloat* y [[buffer(2)]], BF_PACKET, uint2 group [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_threadgroup]]) {
    threadgroup bfloat a[64 * (32 + 8)], b[32 * (32 + 8)];
    bf_native_simd_dense<64, 32, 4096, 32>(w, x, y, packet, status, p, group, lane, a, b);
}

template <uint M, uint N, uint K, uint Chunk>
inline void bf_native_simd_short_panel(const device uchar* weights, const device bfloat* activation, device float* out,
                                       const device uint* packet, device atomic_uint* status, uint4 p, uint3 group,
                                       uint lane, threadgroup bfloat* shared_a, threadgroup bfloat* shared_b) {
    constexpr uint Block = 8, Threads = 128, Pitch = Chunk + 8;
    constexpr uint MA = M / (2 * Block), NB = N / (2 * Block);
    const uint token = group.y * M, column = group.x * N, count = bf_count(packet, p.x);
    if (token >= count) {
        return;
    }
    const uint simd = lane / 32, in_simd = lane % 32;
    const uint quadrant_a = (simd / 2) * M / 2, quadrant_b = (simd % 2) * N / 2;
    simdgroup_float8x8 sums[MA][NB];
#pragma unroll
    for (uint i = 0; i < MA; ++i) {
#pragma unroll
        for (uint j = 0; j < NB; ++j) {
            sums[i][j] = make_filled_simdgroup_matrix<float, Block>(0.f);
        }
    }

    const uint first = group.z * (K / 2);
    for (uint base = first; base < first + K / 2; base += Chunk) {
        // Four adjacent BF16 words per thread. The packed load is legal
        // for the original Safetensors base, including odd-byte offsets.
        for (uint i = lane * 4; i < M * Chunk; i += Threads * 4) {
            const uint r = i / Chunk, c = i % Chunk;
            *reinterpret_cast<threadgroup bfloat4*>(shared_a + r * Pitch + c) =
                *reinterpret_cast<const device bfloat4*>(activation + (token + r) * K + base + c);
        }
        for (uint i = lane * 4; i < N * Chunk; i += Threads * 4) {
            const uint r = i / Chunk, c = i % Chunk;
            const uint pos = (column + r) * K + base + c;
            const auto raw = reinterpret_cast<const device TensorBf16WeightPair*>(weights + 2 * pos);
            *reinterpret_cast<threadgroup bfloat4*>(shared_b + r * Pitch + c) =
                as_type<bfloat4>(uint2(raw[0].word, raw[1].word));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
        for (uint step = 0; step < Chunk; step += Block) {
            simdgroup_matrix<bfloat, Block, Block> a[MA], b[NB];
#pragma unroll
            for (uint i = 0; i < MA; ++i) {
                simdgroup_load(a[i], shared_a + (quadrant_a + i * Block) * Pitch + step, Pitch);
            }
#pragma unroll
            for (uint j = 0; j < NB; ++j) {
                simdgroup_load(b[j], shared_b + (quadrant_b + j * Block) * Pitch + step, Pitch, ulong2(0), true);
            }
#pragma unroll
            for (uint i = 0; i < MA; ++i) {
#pragma unroll
                for (uint j = 0; j < NB; ++j) {
                    simdgroup_multiply_accumulate(sums[i][j], a[i], b[j], sums[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint y = ((in_simd / 4) & 4) + ((in_simd / 2) % 4);
    const uint x = ((in_simd / 4) & 2) * 2 + (in_simd % 2) * 2;
#pragma unroll
    for (uint i = 0; i < MA; ++i) {
        const uint t = token + quadrant_a + i * Block + y;
        if (t >= count) {
            continue;
        }
#pragma unroll
        for (uint j = 0; j < NB; ++j) {
            const uint r = column + quadrant_b + j * Block + x;
            const auto values = float2(sums[i][j].thread_elements()[0], sums[i][j].thread_elements()[1]);
            *reinterpret_cast<device float2*>(out + (group.z * p.x + t) * p.z + r) = values;
        }
    }
}

kernel void
bf_native_splitk_4096(const device uchar* w [[buffer(0)]], device bfloat* x [[buffer(1)]],
                      device float* y [[buffer(2)]], BF_PACKET, uint3 group [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_threadgroup]]) {
    threadgroup bfloat a[32 * 40], b[32 * 40];
    bf_native_simd_short_panel<32, 32, 4096, 32>(w, x, y, packet, status, p, group, lane, a, b);
}

kernel void bf_native_splitk_merge(const device float* planes [[buffer(0)]], device bfloat* y [[buffer(1)]], BF_PACKET,
                                   uint index [[thread_position_in_grid]]) {
    if (index >= bf_count(packet, p.x) * p.z) {
        return;
    }
    const float x = planes[index], z = planes[p.x * p.z + index];
    const bfloat value = bfloat((0.0f + x) + z);
    y[index] = value;
    bf_check(isfinite(x) && isfinite(z) && (as_type<ushort>(value) & 0x7f80u) != 0x7f80u, status);
}

inline bfloat bf_native_swiglu(bfloat gate, bfloat up) {
    const bfloat silu = bfloat(gate * bf_native_sigmoid(gate));
    return bfloat(silu * up);
}

kernel void
bf_native_attention_split(const device bfloat* in [[buffer(0)]], device bfloat* q [[buffer(1)]],
                          device bfloat* gate [[buffer(2)]], BF_PACKET, uint2 i [[thread_position_in_grid]]) {
    if (i.y >= bf_count(packet, p.x)) {
        return;
    }
    const uint j = i.y * 4096 + i.x, src = i.y * 8192 + i.x / 256 * 512 + i.x % 256;
    q[j] = in[src];
    gate[j] = in[src + 256];
}

kernel void bf_native_attention_value_f16(const device bfloat* in [[buffer(0)]], device ushort* cache [[buffer(1)]],
                                          BF_PACKET, uint2 i [[thread_position_in_grid]]) {
    if (i.y >= bf_count(packet, p.x)) {
        return;
    }
    bool valid = true;
    cache[packet[2 * i.y + 1] * 512 + i.x] = ushort(half_dot_input(as_type<uint>(float(in[i.y * 512 + i.x])), valid));
    bf_check(valid, status);
}

kernel void
bf_native_attention_gate(const device bfloat* gate [[buffer(0)]], const device bfloat* attended [[buffer(1)]],
                         device bfloat* y [[buffer(2)]], BF_PACKET, uint i [[thread_position_in_grid]]) {
    if (i >= p.x * 4096) {
        return;
    }
    if (i >= bf_count(packet, p.x) * 4096) {
        y[i] = bfloat(0);
        return;
    }
    const bfloat value = bfloat(bf_native_sigmoid(gate[i]) * attended[i]);
    y[i] = value;
    bf_check((as_type<ushort>(value) & 0x7f80u) != 0x7f80u, status);
}

template <typename T>
inline bfloat4 bf_native_attention_load4(const device T* ptr) {
    const auto value = *reinterpret_cast<const device vec<T, 4>*>(ptr);
    if constexpr (is_same_v<T, bfloat>) {
        return value;
    }
    return bfloat4(float4(value));
}

template <uint M, uint N, bool Scores, typename Kv>
inline void bf_native_attention_matmul(const device bfloat* first, const device Kv* second, device bfloat* output,
                                       const device uint* packet, device atomic_uint* status, uint width, uint padded,
                                       uint3 g, uint tid, threadgroup bfloat* a, threadgroup bfloat* b) {
    constexpr uint Dim = 256, Chunk = 32, Block = 8, AStride = 40, BStride = Scores ? 40 : N + 8;
    constexpr uint TM = M / 16, TN = N / 16, Threads = 128;
    const uint token = g.y * M, column = g.x * N, head = g.z, kv_head = head / 8, count = bf_count(packet, width);
    if (token >= count) {
        return;
    }
    const uint history = packet[1], maximum = history + min(count, token + M);
    if (Scores && column >= maximum) {
        return;
    }
    const uint k_end = Scores ? Dim : (maximum + Chunk - 1) / Chunk * Chunk;
    const uint wg = tid / 32, lane = tid % 32;
    const uint first_row = (wg / 2) * M / 2, first_col = (wg % 2) * N / 2;
    simdgroup_float8x8 accum[TM][TN];
#pragma unroll
    for (uint m = 0; m < TM; ++m) {
#pragma unroll
        for (uint n = 0; n < TN; ++n) {
            accum[m][n] = make_filled_simdgroup_matrix<float, Block>(0.f);
        }
    }
    for (uint base = 0; base < k_end; base += Chunk) {
        for (uint i = tid * 4; i < M * Chunk; i += Threads * 4) {
            const uint row = i / Chunk, k = i % Chunk, t = token + row;
            bfloat4 v = bfloat4(bfloat(0));
            if (t < count) {
                if constexpr (Scores) {
                    const uint index = (t * 16 + head) * Dim + base + k;
                    v = bfloat4(float4(*reinterpret_cast<const device bfloat4*>(first + index)) * 0.0625f);
                } else {
                    const uint index = (t * 16 + head) * padded + base + k;
                    v = *reinterpret_cast<const device bfloat4*>(first + index);
                }
            }
            *reinterpret_cast<threadgroup bfloat4*>(a + row * AStride + k) = v;
        }
        if constexpr (Scores) {
            for (uint i = tid * 4; i < N * Chunk; i += Threads * 4) {
                const uint row = i / Chunk, k = i % Chunk, t = column + row;
                bfloat4 v = bfloat4(bfloat(0));
                if (t < maximum) {
                    v = bf_native_attention_load4(second + (t * 2 + kv_head) * Dim + base + k);
                }
                *reinterpret_cast<threadgroup bfloat4*>(b + row * BStride + k) = v;
            }
        } else {
            for (uint i = tid * 4; i < Chunk * N; i += Threads * 4) {
                const uint k = i / N, n = i % N, t = base + k;
                bfloat4 v = bfloat4(bfloat(0));
                if (t < maximum) {
                    v = bf_native_attention_load4(second + (t * 2 + kv_head) * Dim + column + n);
                }
                *reinterpret_cast<threadgroup bfloat4*>(b + k * BStride + n) = v;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
        for (uint step = 0; step < Chunk; step += Block) {
            simdgroup_matrix<bfloat, Block, Block> lhs[TM], rhs[TN];
#pragma unroll
            for (uint m = 0; m < TM; ++m) {
                simdgroup_load(lhs[m], a + (first_row + m * Block) * AStride + step, AStride);
            }
#pragma unroll
            for (uint n = 0; n < TN; ++n) {
                const uint axis = first_col + n * Block;
                const uint source = Scores ? axis * BStride + step : step * BStride + axis;
                simdgroup_load(rhs[n], b + source, BStride, ulong2(0), Scores);
            }
#pragma unroll
            for (uint m = 0; m < TM; ++m) {
#pragma unroll
                for (uint n = 0; n < TN; ++n) {
                    simdgroup_multiply_accumulate(accum[m][n], lhs[m], rhs[n], accum[m][n]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint row = ((lane / 4) & 4) + ((lane / 2) % 4), col = ((lane / 4) & 2) * 2 + (lane % 2) * 2;
#pragma unroll
    for (uint m = 0; m < TM; ++m) {
        const uint t = token + first_row + m * Block + row;
        if (t >= count) {
            continue;
        }
#pragma unroll
        for (uint n = 0; n < TN; ++n) {
            const uint c = column + first_col + n * Block + col;
            const float2 v(accum[m][n].thread_elements()[0], accum[m][n].thread_elements()[1]);
            bool valid = true;
#pragma unroll
            for (uint i = 0; i < 2; ++i) {
                if (Scores && c + i > history + t) {
                    continue;
                }
                const bfloat value = bfloat(v[i]);
                valid &= (as_type<ushort>(value) & 0x7f80u) != 0x7f80u;
                output[(t * 16 + head) * (Scores ? padded : Dim) + c + i] = value;
            }
            bf_check(valid, status);
        }
    }
}

kernel void
bf_native_attention_softmax(const device bfloat* input [[buffer(0)]], device bfloat* output [[buffer(1)]], BF_PACKET,
                            uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                            uint2 size [[threads_per_threadgroup]]) {
    if (group.y >= bf_count(packet, p.x)) {
        return;
    }
    const uint cutoff = packet[1] + group.y + 1, padded = p.y;
    const uint start = (group.y * 16 + group.x) * padded;
    const uint lane = tid % 32, sid = tid / 32, sgroups = size.x / 32;
    threadgroup float maxima[32], totals[32];
    float values[4];
    float maximum = -INFINITY;
#pragma unroll
    for (uint i = 0; i < 4; ++i) {
        const uint k = tid * 4 + i;
        values[i] = k < cutoff ? float(input[start + k]) : -INFINITY;
        maximum = max(maximum, values[i]);
    }
    const float local_max = simd_max(maximum);
    if (lane == 0) {
        maxima[sid] = local_max;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sid == 0) {
        const float peak = simd_max(lane < sgroups ? maxima[lane] : -INFINITY);
        if (lane == 0) {
            maxima[0] = peak;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0;
#pragma unroll
    for (uint i = 0; i < 4; ++i) {
        values[i] = metal::fast::exp(values[i] - maxima[0]);
        sum += values[i];
    }
    const float local_sum = simd_sum(sum);
    if (lane == 0) {
        totals[sid] = local_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sid == 0) {
        const float total = simd_sum(lane < sgroups ? totals[lane] : 0.0f);
        if (lane == 0) {
            totals[0] = 1.0f / total;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (uint i = 0; i < 4; ++i) {
        const uint k = tid * 4 + i;
        if (k < padded) {
            const bfloat value = bfloat(values[i] * totals[0]);
            output[start + k] = value;
            bf_check((as_type<ushort>(value) & 0x7f80u) != 0x7f80u, status);
        }
    }
}

kernel void bf_native_f16kv_qk(const device bfloat* q [[buffer(0)]], const device half* k [[buffer(1)]],
                               device bfloat* y [[buffer(2)]], BF_PACKET, uint3 g [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat a[32 * 40], b[64 * 40];
    bf_native_attention_matmul<32, 64, true>(q, k, y, packet, status, p.x, p.y, g, tid, a, b);
}

kernel void bf_native_f16kv_pv(const device bfloat* p0 [[buffer(0)]], const device half* v [[buffer(1)]],
                               device bfloat* y [[buffer(2)]], BF_PACKET, uint3 g [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat a[32 * 40], b[32 * 72];
    bf_native_attention_matmul<32, 64, false>(p0, v, y, packet, status, p.x, p.y, g, tid, a, b);
}

kernel void
bf_native_attention_pack_kv(const device half4* keys [[buffer(0)]], const device half4* values [[buffer(1)]],
                            device bfloat4* packed_keys [[buffer(2)]], device bfloat4* packed_values [[buffer(3)]],
                            BF_PACKET, uint i [[thread_position_in_grid]]) {
    constexpr uint Half4PerToken = 128, Half4PerHead = 64;
    const uint count = packet[1] + bf_count(packet, p.x);
    const uint token = i / Half4PerToken;
    if (token >= p.y) {
        return;
    }
    const uint head = (i % Half4PerToken) / Half4PerHead;
    const bool active = token < count;
    packed_keys[(head * p.y + token) * Half4PerHead + i % Half4PerHead] =
        active ? bfloat4(float4(keys[i])) : bfloat4(bfloat(0));
    packed_values[i] = active ? bfloat4(float4(values[i])) : bfloat4(bfloat(0));
}

kernel void bf_native_attention_tensor_qk(device bfloat* q [[buffer(0)]], device bfloat* k [[buffer(1)]],
                                          device bfloat* out [[buffer(2)]], BF_PACKET,
                                          uint3 group [[threadgroup_position_in_grid]]) {
    const uint width = p.x, padded = p.y;
    using namespace mpp::tensor_ops;
    constexpr uint M = 32, N = 32, K = 256;
    const uint token = group.y * M, column = group.x * N, h = group.z;
    const uint count = bf_count(packet, width), history = packet[1];
    if (token >= count || column >= history + min(count, token + M)) {
        return;
    }
    constexpr auto desc = matmul2d_descriptor(M, N, K, false, true, false);
    using A = tensor<device bfloat, extents<int, K, M>, tensor_inline>;
    using B = tensor<device bfloat, extents<int, K, N>, tensor_inline>;
    A a(q + (h * width + token) * K, extents<int, K, M>{});
    B b(k + ((h / 8) * padded + column) * K, extents<int, K, N>{});
    matmul2d<desc, execution_simdgroups<4>> op;
    auto dst = op.template get_destination_cooperative_tensor<A, B, float>();
    op.run(a, b, dst);
    for (uint i = 0; i < dst.get_capacity(); ++i) {
        if (!dst.is_valid_element(i)) {
            continue;
        }
        const auto xy = dst.get_multidimensional_index(i);
        const uint t = token + xy[1], c = column + xy[0];
        if (t >= count || c > history + t) {
            continue;
        }
        const bfloat score = bfloat(dst[i]);
        bf_check((as_type<ushort>(score) & 0x7f80u) != 0x7f80u, status);
        out[(t * 16 + h) * padded + c] = score;
    }
}

template <uint N>
inline void
bf_native_tensor_pv(device bfloat* probs, device bfloat* values, device bfloat* out, const device uint* packet,
                    device atomic_uint* status, uint width, uint padded, uint3 group) {
    using namespace mpp::tensor_ops;
    constexpr uint M = 32, Dim = 256;
    const uint token = group.y * M, col = group.x * N, head = group.z;
    const uint count = bf_count(packet, width);
    if (token >= count) {
        return;
    }
    const uint valid = packet[1] + min(count, token + M);
    // Match the SIMD kernel's final 32-wide panel. The packed cache
    // contains zeros after the active tokens.
    const uint length = (valid + 31u) & ~31u;
    constexpr auto desc = matmul2d_descriptor(M, N, dynamic_length_v<int>, false, false, false);
    using AS = extents<int, dynamic_extent, M>;
    using BS = extents<int, N, dynamic_extent>;
    using A = tensor<device bfloat, AS, tensor_inline>;
    using B = tensor<device bfloat, BS, tensor_inline>;
    A a(probs + (token * 16 + head) * padded, AS(int(length)), array<int, 2>{1, int(16 * padded)});
    B b(values + (head / 8) * Dim + col, BS(int(length)), array<int, 2>{1, 512});
    matmul2d<desc, execution_simdgroups<4>> op;
    auto dst = op.template get_destination_cooperative_tensor<A, B, float>();
    op.run(a, b, dst);
    for (uint i = 0; i < dst.get_capacity(); ++i) {
        if (!dst.is_valid_element(i)) {
            continue;
        }
        const auto xy = dst.get_multidimensional_index(i);
        const uint t = token + xy[1];
        if (t >= count) {
            continue;
        }
        const bfloat value = bfloat(dst[i]);
        out[(t * 16 + head) * Dim + col + xy[0]] = value;
        bf_check((as_type<ushort>(value) & 0x7f80u) != 0x7f80u, status);
    }
}


kernel void bf_native_attention_tensor_pv_32x32(device bfloat* probs [[buffer(0)]], device bfloat* values [[buffer(1)]],
                                                device bfloat* out [[buffer(2)]], BF_PACKET,
                                                uint3 group [[threadgroup_position_in_grid]],
                                                uint lane [[thread_index_in_threadgroup]]) {
    if ((packet[1] & 31u) == 0) {
        bf_native_tensor_pv<32>(probs, values, out, packet, status, p.x, p.y, group);
    } else {
        // With an unaligned history, a panel can end before the last
        // packed KV row. Keep the per-tile tail mask in the SIMD path.
        threadgroup bfloat a[32 * 40], b[32 * (32 + 8)];
        bf_native_attention_matmul<32, 32, false>(probs, values, out, packet, status, p.x, p.y, group, lane, a, b);
    }
}

kernel void bf_native_attention_tensor_pv_32x64(device bfloat* probs [[buffer(0)]], device bfloat* values [[buffer(1)]],
                                                device bfloat* out [[buffer(2)]], BF_PACKET,
                                                uint3 group [[threadgroup_position_in_grid]],
                                                uint lane [[thread_index_in_threadgroup]]) {
    if ((packet[1] & 31u) == 0) {
        bf_native_tensor_pv<64>(probs, values, out, packet, status, p.x, p.y, group);
    } else {
        // With an unaligned history, a panel can end before the last
        // packed KV row. Keep the per-tile tail mask in the SIMD path.
        threadgroup bfloat a[32 * 40], b[32 * (64 + 8)];
        bf_native_attention_matmul<32, 64, false>(probs, values, out, packet, status, p.x, p.y, group, lane, a, b);
    }
}


kernel void
bf_native_gdn_qk_norm(const device bfloat* mixed [[buffer(0)]], device bfloat* q [[buffer(1)]],
                      device bfloat* k [[buffer(2)]], device bfloat* v [[buffer(3)]], BF_PACKET,
                      uint2 group [[threadgroup_position_in_grid]], uint local [[thread_index_in_threadgroup]]) {
    const uint token = group.y;
    if (token >= bf_count(packet, p.x)) {
        return;
    }
    constexpr uint dim = 128, heads = 16, channels = 64;
    const uint head = group.x * 2 + local / 32, lane = local % 32;
    const device bfloat* input = mixed + (token * channels + head) * dim;
    if (head >= 2 * heads) {
        device bfloat* output = v + (token * 32 + head - 2 * heads) * dim;
        for (uint i = lane; i < dim; i += 32) {
            output[i] = input[i];
        }
        return;
    }
    float values[4], sum = 0;
    for (uint i = 0; i < 4; ++i) {
        values[i] = float(input[4 * lane + i]);
        sum += values[i] * values[i];
    }
    const float scale = metal::precise::rsqrt(simd_sum(sum) / dim + 1e-6f);
    const float head_scale = head < heads ? 0.0078125f : float(bfloat(0.08838834765f));
    device bfloat* output = (head < heads ? q : k) + (token * heads + head % heads) * dim;
    bool valid = isfinite(scale) && scale > 0.0f;
    for (uint i = 0; i < 4; ++i) {
        const bfloat result = bfloat(float(bfloat(values[i] * scale)) * head_scale);
        output[4 * lane + i] = result;
        valid &= (as_type<ushort>(result) & 0x7f80u) != 0x7f80u;
    }
    bf_check(valid, status);
}

template <typename Beta>
inline void
bf_gdn_native_bfloat(const device bfloat* q, const device bfloat* k, const device bfloat* v, const device float* decay,
                     const device Beta* beta, const device float* old, device bfloat* y, device float* state_out,
                     const device uint* packet, device atomic_uint* status, uint width, uint2 group, uint lane) {
    constexpr uint D = 128, QHeads = 16, VHeads = 32, Slice = 32, HeadStride = VHeads * D;
    const uint value = group.x * 8 + lane / 4, head = group.y, component = (lane % 4) * Slice;
    const uint qi = (head / 2) * D + component;
    const uint output = head * D + value;
    const uint state_base = output * D + component;
    float state[Slice];
#pragma unroll
    for (uint i = 0; i < Slice; ++i) {
        state[i] = old[state_base + i];
    }
    bool valid = true;
    for (uint t = 0; t < bf_count(packet, width); ++t) {
        const float g = decay[t * VHeads + head];
        const auto source = t * QHeads * D + qi;
        float recurrence[8];
#pragma unroll
        for (uint part = 0; part < 8; ++part) {
            float sum = 0;
#pragma unroll
            for (uint p = 0; p < 4; ++p) {
                const auto c = part * 4 + p;
                state[c] *= g;
                sum = fma(state[c], float(k[source + c]), sum);
            }
            recurrence[part] = sum;
        }
        float memory = ((recurrence[0] + recurrence[1]) + (recurrence[2] + recurrence[3])) +
                       ((recurrence[4] + recurrence[5]) + (recurrence[6] + recurrence[7]));
        memory += simd_shuffle_xor(memory, 1);
        memory += simd_shuffle_xor(memory, 2);
        const float delta = (float(v[t * HeadStride + output]) - memory) * float(bfloat(beta[t * VHeads + head]));
#pragma unroll
        for (uint part = 0; part < 8; ++part) {
            float sum = 0;
#pragma unroll
            for (uint p = 0; p < 4; ++p) {
                const auto c = part * 4 + p;
                state[c] = fma(float(k[source + c]), delta, state[c]);
                sum = fma(state[c], float(q[source + c]), sum);
            }
            recurrence[part] = sum;
        }
        float out = ((recurrence[0] + recurrence[1]) + (recurrence[2] + recurrence[3])) +
                    ((recurrence[4] + recurrence[5]) + (recurrence[6] + recurrence[7]));
        out += simd_shuffle_xor(out, 1);
        out += simd_shuffle_xor(out, 2);
        if (lane % 4 == 0) {
            const bfloat result = bfloat(out);
            valid &= (as_type<ushort>(result) & 0x7f80u) != 0x7f80u;
            y[t * HeadStride + output] = result;
        }
    }
#pragma unroll
    for (uint i = 0; i < Slice; ++i) {
        valid &= isfinite(state[i]);
        state_out[state_base + i] = state[i];
    }
    bf_check(valid, status);
}

kernel void bf_mlx_gdn_delta(const device bfloat* q [[buffer(0)]], const device bfloat* k [[buffer(1)]],
                             const device bfloat* v [[buffer(2)]], const device float* g [[buffer(3)]],
                             const device bfloat* b [[buffer(4)]], const device float* s [[buffer(5)]],
                             device bfloat* y [[buffer(6)]], device float* next [[buffer(7)]], BF_PACKET,
                             uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    bf_gdn_native_bfloat(q, k, v, g, b, s, y, next, packet, status, p.x, group, lane);
}

using BfNativeExpertRecord = tensor_expert_grouping::Record;

struct BfNativeExpertBlock {
    ushort slots[32];
    ushort expert, live;
};
static_assert(sizeof(BfNativeExpertBlock) == 68);

struct BfNativeExpertGroup64 {
    uint packed;
    ushort expert;
    ushort live;
    ushort slots[64];
};
static_assert(sizeof(BfNativeExpertGroup64) == 136);

// Greedily pack full expert groups from largest to smallest. Only the last
// eight-slot group of each expert may contain padding.

kernel void
bf_native_expert_records(const device uint* ids [[buffer(0)]], device BfNativeExpertRecord* records [[buffer(1)]],
                         device uint2* counts [[buffer(2)]], BF_PACKET, uint lane [[thread_index_in_threadgroup]]) {
    constexpr ushort End = 0xffffu;
    threadgroup atomic_uint heads[256];
    threadgroup ushort next[8192];
    threadgroup uint2 prefix[8], total;
    atomic_store_explicit(heads + lane, End, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = lane; i < bf_count(packet, p.x) * 8; i += 256) {
        const uint expert = ids[i];
        if (expert >= 256) {
            bf_check(false, status);
        } else {
            next[i] = ushort(atomic_exchange_explicit(heads + expert, i, memory_order_relaxed));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint slot = atomic_load_explicit(heads + lane, memory_order_relaxed);
    const uint slots = tensor_expert_grouping::count(slot, End, next);
    const uint2 sizes = tensor_expert_grouping::sizes(slots);
    const uint2 inside(simd_prefix_exclusive_sum(sizes.x), simd_prefix_exclusive_sum(sizes.y));
    const uint2 totals(simd_sum(sizes.x), simd_sum(sizes.y));
    if (lane % 32 == 0) {
        prefix[lane / 32] = totals;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint2 offset = inside;
    for (uint i = 0; i < lane / 32; ++i) {
        offset += prefix[i];
    }
    if (lane == 0) {
        total = 0;
        for (uint i = 0; i < 8; ++i) {
            total += prefix[i];
        }
        *counts = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = 0; i < sizes.x; ++i) {
        device BfNativeExpertRecord& record = records[offset.x + i];
        record.expert = ushort(lane);
        record.live = tensor_expert_grouping::full_slots;
        slot = tensor_expert_grouping::append(record.slots, next, slot, tensor_expert_grouping::full_slots);
    }
    for (uint i = 0; i < sizes.y; ++i) {
        device BfNativeExpertRecord& record = records[total.x + offset.y + i];
        const uint together = min(tensor_expert_grouping::tail_slots,
                                  slots % tensor_expert_grouping::full_slots - tensor_expert_grouping::tail_slots * i);
        record.expert = ushort(lane);
        record.live = ushort(together);
        slot = tensor_expert_grouping::append(record.slots, next, slot, together);
    }
}

kernel void
bf_native_expert_blocks(const device uint* ids [[buffer(0)]], device BfNativeExpertBlock* blocks [[buffer(1)]],
                        device uint4* count [[buffer(2)]], BF_PACKET, uint lane [[thread_index_in_threadgroup]]) {
    constexpr ushort End = 0xffffu;
    threadgroup atomic_uint heads[256];
    threadgroup ushort next[8192];
    threadgroup uint3 prefixes[8], sizes;
    atomic_store_explicit(heads + lane, End, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint live = bf_count(packet, p.x) * 8;
    for (uint i = lane; i < live; i += 256) {
        const uint expert = ids[i];
        if (expert < 256) {
            next[i] = ushort(atomic_exchange_explicit(heads + expert, i, memory_order_relaxed));
        } else {
            bf_check(false, status);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ushort slot = ushort(atomic_load_explicit(heads + lane, memory_order_relaxed));
    uint rows = 0;
    for (ushort i = slot; i != End; i = next[i]) {
        ++rows;
    }
    const uint3 local(rows / 32, (rows % 32) / 16, ((rows % 16) + 7) / 8);
    uint3 offset(
        simd_prefix_exclusive_sum(local.x), simd_prefix_exclusive_sum(local.y), simd_prefix_exclusive_sum(local.z));
    const uint3 total(simd_sum(local.x), simd_sum(local.y), simd_sum(local.z));
    if (lane % 32 == 0) {
        prefixes[lane / 32] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < lane / 32; ++i) {
        offset += prefixes[i];
    }
    if (lane == 0) {
        sizes = 0;
        for (uint i = 0; i < 8; ++i) {
            sizes += prefixes[i];
        }
        *count = uint4(sizes, 0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint first = 0;
    uint remaining = rows;
    for (uint category = 0; category < 3; ++category) {
        const uint capacity = 32 >> category;
        for (uint block = 0; block < local[category]; ++block) {
            device BfNativeExpertBlock& dst = blocks[first + offset[category] + block];
            const uint active = min(remaining, capacity);
            dst.expert = ushort(lane);
            dst.live = ushort(active);
            remaining -= active;
            for (uint i = 0; i < active; ++i) {
                dst.slots[i] = slot;
                slot = next[slot];
            }
        }
        first += sizes[category];
    }
}

kernel void
bf_native_expert_groups64(const device uint* ids [[buffer(0)]], device BfNativeExpertGroup64* records [[buffer(1)]],
                          device uint* count [[buffer(2)]], device ushort* next [[buffer(3)]], BF_PACKET,
                          uint expert [[thread_index_in_threadgroup]]) {
    constexpr ushort End = 0xffffu;
    threadgroup atomic_uint heads[256];
    threadgroup uint2 totals[8];
    atomic_store_explicit(heads + expert, End, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint live = bf_count(packet, p.x) * 8;
    for (uint i = expert; i < live; i += 256) {
        const uint id = ids[i];
        if (id < 256) {
            next[i] = ushort(atomic_exchange_explicit(heads + id, i, memory_order_relaxed));
        } else {
            bf_check(false, status);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    ushort slot = ushort(atomic_load_explicit(heads + expert, memory_order_relaxed));
    uint rows = 0;
    for (ushort i = slot; i != End; i = next[i]) {
        ++rows;
    }

    // Give each expert one contiguous record range and one contiguous activation
    // range. Only that expert's final eight-slot group can need padding.
    const uint groups = rows / 64 + popcount((rows % 64) >> 4) + ((rows % 16) + 7) / 8;
    const uint padded_rows = (rows + 7u) & ~7u;
    uint2 offset(simd_prefix_exclusive_sum(groups), simd_prefix_exclusive_sum(padded_rows));
    const uint2 total(simd_sum(groups), simd_sum(padded_rows));
    if (expert % 32 == 0) {
        totals[expert / 32] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < expert / 32; ++i) {
        offset += totals[i];
    }
    if (expert == 0) {
        uint total_groups = 0;
        for (uint i = 0; i < 8; ++i) {
            total_groups += totals[i].x;
        }
        *count = total_groups;
    }

    while (rows) {
        const uint tile = clamp(1u << (31u - clz(rows)), 8u, 64u);
        const uint active = min(rows, tile);
        device auto& record = records[offset.x++];
        record.packed = offset.y;
        record.expert = ushort(expert);
        record.live = ushort(active);
        for (uint i = 0; i < active; ++i) {
            record.slots[i] = slot;
            slot = next[slot];
        }
        rows -= active;
        offset.y += tile;
    }
}

template <uint M, uint N, bool Gate, uint Threads, uint Chunk, bool RegisterLoad = false>
inline void
bf_native_expert_matrix(const device uchar* first, const device uchar* second, const device bfloat* input,
                        device bfloat* output, const device ushort* slots, uint expert, uint live,
                        device atomic_uint* status, uint packed, uint column, uint lane, threadgroup bfloat* tile_a,
                        threadgroup bfloat* tile_b, threadgroup bfloat* tile_up) {
    constexpr uint Pitch = Chunk + 8, Block = 8;
    constexpr uint K = Gate ? 2048 : 512, Out = Gate ? 512 : 2048;
    constexpr uint RowTeams = RegisterLoad && M >= 32 ? 4 : M >= 16 && Threads >= 64 ? 2 : 1;
    constexpr uint AvailableColumns = Threads / 32 / RowTeams;
    constexpr uint ColumnTeams = RegisterLoad && AvailableColumns > N / Block ? N / Block : AvailableColumns;
    if constexpr (RegisterLoad) {
        if (lane / 32 >= RowTeams * ColumnTeams) {
            return;
        }
    }
    constexpr uint TM = M / (RowTeams * Block), TN = N / (ColumnTeams * Block);
    const ulong offset = 2 * ulong(expert) * Out * K;
    first += offset;
    if constexpr (Gate) {
        second += offset;
    }
    const uint simd = lane / 32, in_simd = lane % 32;
    const uint a_row = (simd / ColumnTeams) * TM * Block, b_row = (simd % ColumnTeams) * TN * Block;
    tensor_simd_mma::F32Fragment sum[TM][TN], up[TM][TN];
    tensor_simd_mma::clear<Gate>(sum, up);

    const uint2 position = tensor_simd_mma::result_coordinates(in_simd);
    const uint x = position.x, y = position.y;

    if constexpr (RegisterLoad) {
        // Each lane reads its own BF16 fragment directly from the NoCopy
        // weights and activation rows. K still advances in 8-wide steps.
        uint row_base[TM];
        bool row_live[TM];
#pragma unroll
        for (uint i = 0; i < TM; ++i) {
            const uint row = a_row + i * Block + y;
            row_live[i] = row < live;
            row_base[i] = row_live[i] ? (Gate ? slots[row] / 8 : packed + row) * K + x : 0;
        }
        for (uint step = 0; step < K; step += Block) {
            simdgroup_matrix<bfloat, Block, Block> a[TM], b[TN], u[TN];
#pragma unroll
            for (uint i = 0; i < TM; ++i) {
                const bfloat2 v = row_live[i] ? *reinterpret_cast<const device bfloat2*>(input + row_base[i] + step)
                                              : bfloat2(bfloat(0));
                a[i].thread_elements()[0] = v.x;
                a[i].thread_elements()[1] = v.y;
            }
#pragma unroll
            for (uint j = 0; j < TN; ++j) {
                const uint index = (column + b_row + j * Block + x) * K + step + y;
                b[j].thread_elements()[0] = bf_native_weight_scalar(first, index);
                b[j].thread_elements()[1] = bf_native_weight_scalar(first, index + K);
                if constexpr (Gate) {
                    u[j].thread_elements()[0] = bf_native_weight_scalar(second, index);
                    u[j].thread_elements()[1] = bf_native_weight_scalar(second, index + K);
                }
            }
            tensor_simd_mma::add<Gate>(sum, a, b, up, u);
        }
    } else {
        for (uint base = 0; base < K; base += Chunk) {
            for (uint i = lane * 4; i < M * Chunk; i += Threads * 4) {
                const uint r = i / Chunk, c = i % Chunk;
                bfloat4 a = bfloat4(bfloat(0));
                if (r < live) {
                    uint row = packed + r;
                    if constexpr (Gate) {
                        row = slots[r] / 8;
                    }
                    a = *reinterpret_cast<const device bfloat4*>(input + row * K + base + c);
                }
                *reinterpret_cast<threadgroup bfloat4*>(tile_a + r * Pitch + c) = a;
            }
            for (uint i = lane * 4; i < N * Chunk; i += Threads * 4) {
                const uint r = i / Chunk, c = i % Chunk, index = (column + r) * K + base + c;
                const auto bytes = reinterpret_cast<const device TensorBf16WeightPair*>(first + 2 * index);
                *reinterpret_cast<threadgroup bfloat4*>(tile_b + r * Pitch + c) =
                    as_type<bfloat4>(uint2(bytes[0].word, bytes[1].word));
                if constexpr (Gate) {
                    const auto up_bytes = reinterpret_cast<const device TensorBf16WeightPair*>(second + 2 * index);
                    *reinterpret_cast<threadgroup bfloat4*>(tile_up + r * Pitch + c) =
                        as_type<bfloat4>(uint2(up_bytes[0].word, up_bytes[1].word));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
            for (uint step = 0; step < Chunk; step += Block) {
                simdgroup_matrix<bfloat, Block, Block> a[TM], b[TN], u[TN];
#pragma unroll
                for (uint i = 0; i < TM; ++i) {
                    simdgroup_load(a[i], tile_a + (a_row + i * Block) * Pitch + step, Pitch);
                }
#pragma unroll
                for (uint j = 0; j < TN; ++j) {
                    const uint index = (b_row + j * Block) * Pitch + step;
                    simdgroup_load(b[j], tile_b + index, Pitch, ulong2(0), true);
                    if constexpr (Gate) {
                        simdgroup_load(u[j], tile_up + index, Pitch, ulong2(0), true);
                    }
                }
                tensor_simd_mma::add<Gate>(sum, a, b, up, u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

#pragma unroll
    for (uint i = 0; i < TM; ++i) {
        const uint t = a_row + i * Block + y;
        if (t >= live) {
            continue;
        }
        const uint dst = Gate ? packed + t : slots[t];
#pragma unroll
        for (uint j = 0; j < TN; ++j) {
            const uint r = column + b_row + j * Block + x;
            const float2 values = sum[i][j].result();
            bfloat2 v(bfloat(values.x), bfloat(values.y));
            bool valid = all((as_type<ushort2>(v) & ushort2(0x7f80u)) != ushort2(0x7f80u));
            if constexpr (Gate) {
                const float2 up_values = up[i][j].result();
                const bfloat2 uv(bfloat(up_values.x), bfloat(up_values.y));
                valid &= all((as_type<ushort2>(uv) & ushort2(0x7f80u)) != ushort2(0x7f80u));
                v = bfloat2(bf_native_swiglu(v.x, uv.x), bf_native_swiglu(v.y, uv.y));
                valid &= all((as_type<ushort2>(v) & ushort2(0x7f80u)) != ushort2(0x7f80u));
            }
            bf_check(valid, status);
            *reinterpret_cast<device bfloat2*>(output + dst * Out + r) = v;
        }
    }
}

kernel void
bf_native_expert_gate_16_128_32_64(const device uchar* first [[buffer(0)]], const device uchar* second [[buffer(1)]],
                                   const device bfloat* input [[buffer(2)]],
                                   const device BfNativeExpertRecord* storage [[buffer(3)]],
                                   const device uint2* counts [[buffer(4)]], device bfloat* output [[buffer(5)]],
                                   BF_PACKET, uint2 g [[threadgroup_position_in_grid]],
                                   uint lane [[thread_index_in_threadgroup]]) {
    const auto size = *counts;
    const uint full = size.x;
    const uint medium = 0u;
    const uint tail = size.y;
    if (g.y >= full + medium + tail) {
        return;
    }
    const device BfNativeExpertRecord& block = storage[g.y];
    threadgroup bfloat a[16 * (64 + 8)], b[32 * (64 + 8)], up[32 * (64 + 8)];
    const uint column = g.x * 32;
    if (g.y < full) {
        bf_native_expert_matrix<16, 32, true, 128, 64>(first,
                                                       second,
                                                       input,
                                                       output,
                                                       block.slots,
                                                       block.expert,
                                                       block.live,
                                                       status,
                                                       g.y * 16,
                                                       column,
                                                       lane,
                                                       a,
                                                       b,
                                                       up);
    } else {
        bf_native_expert_matrix<8, 32, true, 128, 64>(first,
                                                      second,
                                                      input,
                                                      output,
                                                      block.slots,
                                                      block.expert,
                                                      block.live,
                                                      status,
                                                      full * 16 + (g.y - full) * 8,
                                                      column,
                                                      lane,
                                                      a,
                                                      b,
                                                      up);
    }
}

kernel void
bf_native_expert_down_16_128_32_64(const device uchar* first [[buffer(0)]],

                                   const device bfloat* input [[buffer(1)]],
                                   const device BfNativeExpertRecord* storage [[buffer(2)]],
                                   const device uint2* counts [[buffer(3)]], device bfloat* output [[buffer(4)]],
                                   BF_PACKET, uint2 g [[threadgroup_position_in_grid]],
                                   uint lane [[thread_index_in_threadgroup]]) {
    const auto size = *counts;
    const uint full = size.x;
    const uint medium = 0u;
    const uint tail = size.y;
    if (g.y >= full + medium + tail) {
        return;
    }
    const device BfNativeExpertRecord& block = storage[g.y];
    threadgroup bfloat a[16 * (64 + 8)], b[64 * (64 + 8)], up[1 * (64 + 8)];
    const uint column = g.x * 64;
    if (g.y < full) {
        bf_native_expert_matrix<16, 64, false, 128, 64>(first,
                                                        first,
                                                        input,
                                                        output,
                                                        block.slots,
                                                        block.expert,
                                                        block.live,
                                                        status,
                                                        g.y * 16,
                                                        column,
                                                        lane,
                                                        a,
                                                        b,
                                                        up);
    } else {
        bf_native_expert_matrix<8, 64, false, 128, 64>(first,
                                                       first,
                                                       input,
                                                       output,
                                                       block.slots,
                                                       block.expert,
                                                       block.live,
                                                       status,
                                                       full * 16 + (g.y - full) * 8,
                                                       column,
                                                       lane,
                                                       a,
                                                       b,
                                                       up);
    }
}

kernel void
bf_native_expert_gate_32_128_32_32(const device uchar* first [[buffer(0)]], const device uchar* second [[buffer(1)]],
                                   const device bfloat* input [[buffer(2)]],
                                   const device BfNativeExpertBlock* storage [[buffer(3)]],
                                   const device uint4* counts [[buffer(4)]], device bfloat* output [[buffer(5)]],
                                   BF_PACKET, uint2 g [[threadgroup_position_in_grid]],
                                   uint lane [[thread_index_in_threadgroup]]) {
    const auto size = *counts;
    const uint full = size.x;
    const uint medium = size.y;
    const uint tail = size.z;
    if (g.y >= full + medium + tail) {
        return;
    }
    const device BfNativeExpertBlock& block = storage[g.y];
    threadgroup bfloat a[32 * (32 + 8)], b[32 * (32 + 8)], up[32 * (32 + 8)];
    const uint column = g.x * 32;
    if (g.y < full) {
        bf_native_expert_matrix<32, 32, true, 128, 32>(first,
                                                       second,
                                                       input,
                                                       output,
                                                       block.slots,
                                                       block.expert,
                                                       block.live,
                                                       status,
                                                       g.y * 32,
                                                       column,
                                                       lane,
                                                       a,
                                                       b,
                                                       up);
    } else if (g.y < full + medium) {
        bf_native_expert_matrix<16, 32, true, 128, 32>(first,
                                                       second,
                                                       input,
                                                       output,
                                                       block.slots,
                                                       block.expert,
                                                       block.live,
                                                       status,
                                                       full * 32 + (g.y - full) * 16,
                                                       column,
                                                       lane,
                                                       a,
                                                       b,
                                                       up);
    } else {
        bf_native_expert_matrix<8, 32, true, 128, 32>(first,
                                                      second,
                                                      input,
                                                      output,
                                                      block.slots,
                                                      block.expert,
                                                      block.live,
                                                      status,
                                                      full * 32 + medium * 16 + (g.y - full - medium) * 8,
                                                      column,
                                                      lane,
                                                      a,
                                                      b,
                                                      up);
    }
}

kernel void
bf_native_expert_down_32_128_32_32(const device uchar* first [[buffer(0)]],

                                   const device bfloat* input [[buffer(1)]],
                                   const device BfNativeExpertBlock* storage [[buffer(2)]],
                                   const device uint4* counts [[buffer(3)]], device bfloat* output [[buffer(4)]],
                                   BF_PACKET, uint2 g [[threadgroup_position_in_grid]],
                                   uint lane [[thread_index_in_threadgroup]]) {
    const auto size = *counts;
    const uint full = size.x;
    const uint medium = size.y;
    const uint tail = size.z;
    if (g.y >= full + medium + tail) {
        return;
    }
    const device BfNativeExpertBlock& block = storage[g.y];
    threadgroup bfloat a[32 * (32 + 8)], b[64 * (32 + 8)], up[1 * (32 + 8)];
    const uint column = g.x * 64;
    if (g.y < full) {
        bf_native_expert_matrix<32, 64, false, 128, 32>(first,
                                                        first,
                                                        input,
                                                        output,
                                                        block.slots,
                                                        block.expert,
                                                        block.live,
                                                        status,
                                                        g.y * 32,
                                                        column,
                                                        lane,
                                                        a,
                                                        b,
                                                        up);
    } else if (g.y < full + medium) {
        bf_native_expert_matrix<16, 64, false, 128, 32>(first,
                                                        first,
                                                        input,
                                                        output,
                                                        block.slots,
                                                        block.expert,
                                                        block.live,
                                                        status,
                                                        full * 32 + (g.y - full) * 16,
                                                        column,
                                                        lane,
                                                        a,
                                                        b,
                                                        up);
    } else {
        bf_native_expert_matrix<8, 64, false, 128, 32>(first,
                                                       first,
                                                       input,
                                                       output,
                                                       block.slots,
                                                       block.expert,
                                                       block.live,
                                                       status,
                                                       full * 32 + medium * 16 + (g.y - full - medium) * 8,
                                                       column,
                                                       lane,
                                                       a,
                                                       b,
                                                       up);
    }
}

template <bool Gate>
inline void
bf_native_expert_project64(const device uchar* first, const device uchar* second, const device bfloat* input,
                           device bfloat* output, const device BfNativeExpertGroup64* records, const device uint* count,
                           device atomic_uint* status, uint2 group, uint lane) {
    if (group.y >= *count) {
        return;
    }
    const device auto& r = records[group.y];
    constexpr uint Columns = 32, Threads = 256;
    const uint column = group.x * Columns;
    if (r.live == 64) {
        bf_native_expert_matrix<64, Columns, Gate, Threads, 32, true>(first,
                                                                      second,
                                                                      input,
                                                                      output,
                                                                      r.slots,
                                                                      r.expert,
                                                                      r.live,
                                                                      status,
                                                                      r.packed,
                                                                      column,
                                                                      lane,
                                                                      nullptr,
                                                                      nullptr,
                                                                      nullptr);
    } else if (r.live == 32) {
        bf_native_expert_matrix<32, Columns, Gate, Threads, 32, true>(first,
                                                                      second,
                                                                      input,
                                                                      output,
                                                                      r.slots,
                                                                      r.expert,
                                                                      r.live,
                                                                      status,
                                                                      r.packed,
                                                                      column,
                                                                      lane,
                                                                      nullptr,
                                                                      nullptr,
                                                                      nullptr);
    } else if (r.live == 16) {
        bf_native_expert_matrix<16, Columns, Gate, Threads, 32, true>(first,
                                                                      second,
                                                                      input,
                                                                      output,
                                                                      r.slots,
                                                                      r.expert,
                                                                      r.live,
                                                                      status,
                                                                      r.packed,
                                                                      column,
                                                                      lane,
                                                                      nullptr,
                                                                      nullptr,
                                                                      nullptr);
    } else {
        bf_native_expert_matrix<8, Columns, Gate, Threads, 32, true>(first,
                                                                     second,
                                                                     input,
                                                                     output,
                                                                     r.slots,
                                                                     r.expert,
                                                                     r.live,
                                                                     status,
                                                                     r.packed,
                                                                     column,
                                                                     lane,
                                                                     nullptr,
                                                                     nullptr,
                                                                     nullptr);
    }
}

kernel void
bf_native_expert_gate64(const device uchar* first [[buffer(0)]], const device uchar* second [[buffer(1)]],
                        const device bfloat* input [[buffer(2)]],
                        const device BfNativeExpertGroup64* records [[buffer(3)]],
                        const device uint* count [[buffer(4)]], device bfloat* output [[buffer(5)]], BF_PACKET,
                        uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    bf_native_expert_project64<true>(first, second, input, output, records, count, status, group, lane);
}

kernel void
bf_native_expert_down_regs32(const device uchar* first [[buffer(0)]], const device bfloat* input [[buffer(1)]],
                             const device BfNativeExpertGroup64* records [[buffer(2)]],
                             const device uint* count [[buffer(3)]], device bfloat* output [[buffer(4)]], BF_PACKET,
                             uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    bf_native_expert_project64<false>(first, first, input, output, records, count, status, group, lane);
}

template <uint M, uint N>
inline void
bf_native_expert_down_tensor_tile(device bfloat* first, device bfloat* input, device bfloat* output,
                                  const device BfNativeExpertGroup64& record, device atomic_uint* status, uint column) {
    using namespace mpp::tensor_ops;
    constexpr uint K = 512, Out = 2048;
    constexpr auto descriptor = matmul2d_descriptor(M, N, K, false, true, false);
    using Left = tensor<device bfloat, extents<int, K, M>, tensor_inline>;
    using Right = tensor<device bfloat, extents<int, K, N>, tensor_inline>;
    Left a(input + record.packed * K, extents<int, K, M>{});
    Right b(first + (uint(record.expert) * Out + column) * K, extents<int, K, N>{});
    matmul2d<descriptor, execution_simdgroups<4>> op;
    auto result = op.template get_destination_cooperative_tensor<Left, Right, float>();
    op.run(a, b, result);
    for (uint i = 0; i < result.get_capacity(); ++i) {
        if (!result.is_valid_element(i)) {
            continue;
        }
        const auto xy = result.get_multidimensional_index(i);
        if (xy[1] >= record.live) {
            continue;
        }
        const bfloat value = bfloat(result[i]);
        bf_check((as_type<ushort>(value) & 0x7f80u) != 0x7f80u, status);
        output[uint(record.slots[xy[1]]) * Out + column + xy[0]] = value;
    }
}

template <uint N>
inline void bf_native_expert_down_tensor(device bfloat* w, device bfloat* input, device bfloat* out,
                                         const device BfNativeExpertGroup64* groups, const device uint* count,
                                         device atomic_uint* status, uint2 group) {
    if (group.y >= *count) {
        return;
    }
    const device auto& r = groups[group.y];
    const uint column = group.x * N;
    if (r.live == 64) {
        bf_native_expert_down_tensor_tile<64, N>(w, input, out, r, status, column);
    } else if (r.live == 32) {
        bf_native_expert_down_tensor_tile<32, N>(w, input, out, r, status, column);
    } else if (r.live == 16) {
        bf_native_expert_down_tensor_tile<16, N>(w, input, out, r, status, column);
    } else {
        bf_native_expert_down_tensor_tile<8, N>(w, input, out, r, status, column);
    }
}


kernel void bf_native_expert_down_tensor32(device bfloat* w [[buffer(0)]], device bfloat* input [[buffer(1)]],
                                           const device BfNativeExpertGroup64* groups [[buffer(2)]],
                                           const device uint* count [[buffer(3)]], device bfloat* out [[buffer(4)]],
                                           BF_PACKET, uint2 group [[threadgroup_position_in_grid]]) {
    bf_native_expert_down_tensor<32>(w, input, out, groups, count, status, group);
}

kernel void bf_native_expert_down_tensor64(device bfloat* w [[buffer(0)]], device bfloat* input [[buffer(1)]],
                                           const device BfNativeExpertGroup64* groups [[buffer(2)]],
                                           const device uint* count [[buffer(3)]], device bfloat* out [[buffer(4)]],
                                           BF_PACKET, uint2 group [[threadgroup_position_in_grid]]) {
    bf_native_expert_down_tensor<64>(w, input, out, groups, count, status, group);
}
kernel void bf_native_shared_swiglu(const device bfloat* gate [[buffer(0)]], const device bfloat* up [[buffer(1)]],
                                    device bfloat* out [[buffer(2)]], BF_PACKET, uint i [[thread_position_in_grid]]) {
    if (i >= p.x * 512) {
        return;
    }
    if (i >= bf_count(packet, p.x) * 512) {
        out[i] = bfloat(0);
        return;
    }
    const bfloat v = bf_native_swiglu(gate[i], up[i]);
    out[i] = v;
    bf_check((as_type<ushort>(v) & 0x7f80u) != 0x7f80u, status);
}
