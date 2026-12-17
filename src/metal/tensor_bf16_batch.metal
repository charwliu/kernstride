// Device row packets carry token IDs, positions and the live batch count.
// The same ABI supports a single row and layer-major batches.
inline float bf_weight(const device uchar* bytes, ulong i) {
    return dense_weight_value<DenseWeightStorage::bf16>(bytes, i, 1);
}
#define BF_PACKET                                                                                                      \
    const device uint *packet [[buffer(15)]], device atomic_uint *status [[buffer(16)]]                                \
                                              ,                                                                        \
        constant uint4 &p [[buffer(17)]]
inline uint bf_count(const device uint* packet, uint width) {
    return width == 1 ? 1 : packet[2 * width];
}
inline void bf_check(bool valid, device atomic_uint* status) {
    if (!valid) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
    }
}
// Convert the two packed BF16 words directly to F32. This leaves the
// NoCopy view, including its byte alignment, and the F32 FMA chains intact.
inline float2 bf_load_native_pair(const device uchar* weights, uint i) {
    const uint word = reinterpret_cast<const device TensorBf16WeightPair*>(weights + 2 * i)->word;
    return float2(as_type<bfloat2>(word));
}

inline bfloat bf_native_sigmoid(bfloat gate) {
    // Match the BF16 sigmoid's rounded exponential, denominator and
    // reciprocal before computing the positive branch.
    const float g = float(gate);
    const bfloat exponent = bfloat(metal::precise::exp(metal::abs(g)));
    const bfloat denominator = bfloat(1.0f + float(exponent));
    const bfloat tail = bfloat(1.0f / float(denominator));
    return g < 0.0f ? tail : bfloat(1.0f - float(tail));
}

// Match the BF16 logaddexp(x, 0) stages used by the GDN decay gate.
inline bfloat bf_mlx_softplus(bfloat x) {
    const float value = float(x);
    const float exponential = float(bfloat(metal::exp(-abs(value))));
    const float denominator = 1.0f + exponential;
    const float log1p =
        denominator == 1.0f ? exponential : exponential * (metal::log(denominator) / (denominator - 1.0f));
    return bfloat(max(value, 0.0f) + float(bfloat(log1p)));
}

inline uint bf_gdn_log_scale(const device uchar* weights, uint head) {
    return uint(weights[4 * head]) | uint(weights[4 * head + 1]) << 8 | uint(weights[4 * head + 2]) << 16 |
           uint(weights[4 * head + 3]) << 24;
}

inline void
bf_mlx_gdn_gate_values(bfloat alpha, bfloat beta, const device uchar* bias, const device uchar* log_scales, uint head,
                       device uint& decay_out, device bfloat& beta_out, device atomic_uint* status) {
    const bfloat a = bfloat(float(alpha) + bf_weight(bias, head));
    const float log_scale = as_type<float>(bf_gdn_log_scale(log_scales, head));
    const float power = -metal::precise::exp(log_scale) * float(bf_mlx_softplus(a));
    const uint decay = as_type<uint>(metal::precise::exp(power));
    const bfloat b = bf_native_sigmoid(beta);
    decay_out = decay;
    beta_out = b;
    bf_check(isfinite(float(a)) && isfinite(float(beta)) && rms_finite(decay) && isfinite(float(b)), status);
}

template <uint Tokens, uint Rows, typename T, typename Beta>
inline void
bf_gdn_gate_projection(const device uchar* wa, const device uchar* wb, const device T* x, const device uchar* bias,
                       const device uchar* a_log, device uint* decay, device Beta* beta, const device uint* packet,
                       device atomic_uint* status, uint4 p, uint2 g, uint local, threadgroup float2* projected) {
    constexpr uint K = 2048, N = 32;
    const uint count = bf_count(packet, p.x), start = g.y * Tokens;
    if (start >= count) {
        return;
    }
    const uint row = g.x * Rows + local / 16, lane = local % 16;
    const device uchar* weight_a = wa + 2 * row * K;
    const device uchar* weight_b = wb + 2 * row * K;
    const device vec<T, 2>* input[Tokens];
#pragma clang loop unroll(full)
    for (uint t = 0; t < Tokens; ++t) {
        input[t] = reinterpret_cast<const device vec<T, 2>*>(x + min(start + t, count - 1) * K);
    }
    float2 la[Tokens] = {}, ha[Tokens] = {}, lb[Tokens] = {}, hb[Tokens] = {};
    for (uint i = 2 * lane; i < K; i += 64) {
        const float2 a0 = tensor_bf16_load_pair(weight_a, i), a1 = tensor_bf16_load_pair(weight_a, i + 32);
        const float2 b0 = tensor_bf16_load_pair(weight_b, i), b1 = tensor_bf16_load_pair(weight_b, i + 32);
#pragma clang loop unroll(full)
        for (uint t = 0; t < Tokens; ++t) {
            const float2 in0 = float2(input[t][i / 2]), in1 = float2(input[t][i / 2 + 16]);
            la[t] = fma(a0, in0, la[t]);
            ha[t] = fma(a1, in1, ha[t]);
            lb[t] = fma(b0, in0, lb[t]);
            hb[t] = fma(b1, in1, hb[t]);
        }
    }
#pragma clang loop unroll(full)
    for (uint t = 0; t < Tokens; ++t) {
        const float2 value = float2(tensor_fma64_pair_fold(la[t], ha[t]), tensor_fma64_pair_fold(lb[t], hb[t]));
        if (lane == 0) {
            projected[t * Rows + local / 16] = value;
        }
    }
    // Hand the reduced projections to adjacent threads for scalar gate math.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint token = start + local / Rows;
    if (local < Rows * Tokens && token < count) {
        const uint head = g.x * Rows + local % Rows;
        const float2 value = projected[local];
        if (!all(isfinite(value))) {
            bf_check(false, status);
            return;
        }
        const uint offset = token * N + head;
        bf_mlx_gdn_gate_values(
            bfloat(value.x), bfloat(value.y), bias, a_log, head, decay[offset], beta[offset], status);
    }
}
// The four-token grid has sufficient groups to process one token per group on short batches.
#define BF_GDN_GATE(Name, Tokens, Rows, T, Beta)                                                                       \
    kernel void Name(const device uchar* wa [[buffer(0)]],                                                             \
                     const device uchar* wb [[buffer(1)]],                                                             \
                     const device T* x [[buffer(2)]],                                                                  \
                     const device uchar* bias [[buffer(3)]],                                                           \
                     const device uchar* a_log [[buffer(4)]],                                                          \
                     device uint* decay [[buffer(5)]],                                                                 \
                     device Beta* beta [[buffer(6)]],                                                                  \
                     BF_PACKET,                                                                                        \
                     uint2 g [[threadgroup_position_in_grid]],                                                         \
                     uint local [[thread_index_in_threadgroup]]) {                                                     \
        threadgroup float2 projected[Tokens * Rows];                                                                   \
        if constexpr (Tokens == 4) {                                                                                   \
            if (bf_count(packet, p.x) <= (p.x + 3) / 4) {                                                              \
                bf_gdn_gate_projection<1, Rows>(                                                                       \
                    wa, wb, x, bias, a_log, decay, beta, packet, status, p, g, local, projected);                      \
                return;                                                                                                \
            }                                                                                                          \
        }                                                                                                              \
        bf_gdn_gate_projection<Tokens, Rows>(                                                                          \
            wa, wb, x, bias, a_log, decay, beta, packet, status, p, g, local, projected);                              \
    }
BF_GDN_GATE(bf_mlx_gdn_gate_scalar, 1, 2, bfloat, bfloat)
BF_GDN_GATE(bf_mlx_gdn_gate_batch, 4, 4, bfloat, bfloat)
#undef BF_GDN_GATE

#include "tensor_bf16_batch_mma.metal"

#include "tensor_bf16_batch_activation.metal"

#undef BF_PACKET

// BF16 and F32 have the same exponent in their high 16 bits. Byte loads also
// cover unaligned Safetensors views without inspecting a neighbour or page padding.
kernel void bf_collect_status(const device atomic_uint* flags [[buffer(0)]], device uint* result [[buffer(1)]],
                              constant uint& count [[buffer(2)]], uint lane [[thread_index_in_threadgroup]]) {
    threadgroup uint partial[32];
    uint value = 0;
    for (uint i = lane; i < count; i += 32) {
        value |= atomic_load_explicit(flags + i, memory_order_relaxed);
    }
    partial[lane] = value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
        for (uint i = 1; i < 32; ++i) {
            value |= partial[i];
        }
        result[0] = value;
    }
}

kernel void bf_validate_weights(const device uchar* bytes [[buffer(0)]], device atomic_uint* range [[buffer(1)]],
                                constant ulong* params [[buffer(2)]], uint tid [[thread_position_in_grid]],
                                uint stride [[threads_per_grid]]) {
    const ulong width = params[1], count = params[2];
    const device uchar* hi = bytes + params[0] + width - 2;
    bool invalid = false;
    for (ulong i = tid; i < count; i += stride) {
        const ushort word = ushort(hi[i * width]) | (ushort(hi[i * width + 1]) << 8);
        invalid |= (word & 0x7f80u) == 0x7f80u;
    }
    if (invalid) {
        atomic_store_explicit(range + 1, 0u, memory_order_relaxed);
    }
}
