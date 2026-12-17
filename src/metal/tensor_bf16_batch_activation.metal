// MLX-style BF16 activation rounding for packet-driven tensor graphs.
// Included after the shared BF16 and native MMA helpers.
inline bool bf_mlx_finite(bfloat x) {
    return (as_type<ushort>(x) & 0x7f80u) != 0x7f80u;
}

kernel void bf_mlx_embedding(const device uchar* weight [[buffer(0)]], device bfloat* output [[buffer(1)]], BF_PACKET,
                             uint2 i [[thread_position_in_grid]]) {
    if (i.y < bf_count(packet, p.x)) {
        output[i.y * 2048 + i.x] = bf_native_weight_scalar(weight, packet[2 * i.y] * 2048 + i.x);
    }
}

// Two output rows per SIMD group. BF16 operands are widened only in registers.
template <typename Out>
inline void
bf_mlx_matvec(const device uchar* weights, const device bfloat* input, const device uint* ids, device Out* output,
              const device uint* packet, device atomic_uint* status, uint4 p, uint3 group, uint local, bool head) {
    const uint row = group.x * 8 + local / 16;
    const uint count = bf_count(packet, p.x), columns = p.y, rows = p.z;
    if (row >= rows || group.y >= count) {
        return;
    }
    const uint slot = group.z, token = group.y;
    const bool expert = p.w != 0;
    const uint eid = expert ? ids[token * 8 + slot] : 0;
    if (eid >= 256) {
        bf_check(false, status);
        return;
    }
    weights += 2 * (ulong(eid) * rows + row) * columns;
    const uint input_row = head ? 0 : p.w == 2 ? token * 8 + slot : token;
    const auto x = reinterpret_cast<const device bfloat2*>(input + input_row * columns);
    const uint lane = local % 16;
    float2 lo(0), hi(0);
    for (uint i = 2 * lane; i < columns; i += 64) {
        lo = fma(bf_load_native_pair(weights, i), float2(x[i / 2]), lo);
        hi = fma(bf_load_native_pair(weights, i + 32), float2(x[i / 2 + 16]), hi);
    }
    const float sum = tensor_fma64_pair_fold(lo, hi);
    if (lane == 0) {
        const bfloat value = bfloat(sum);
        output[(group.y * (expert ? 8 : 1) + slot) * rows + row] = Out(value);
        bf_check(bf_mlx_finite(value), status);
    }
}

kernel void
bf_mlx_projection(const device uchar* weights [[buffer(0)]], const device bfloat* input [[buffer(1)]],
                  const device uint* ids [[buffer(2)]], device bfloat* output [[buffer(3)]], BF_PACKET,
                  uint3 group [[threadgroup_position_in_grid]], uint local [[thread_index_in_threadgroup]]) {
    bf_mlx_matvec(weights, input, ids, output, packet, status, p, group, local, false);
}

kernel void bf_mlx_head(const device uchar* weights [[buffer(0)]], const device bfloat* input [[buffer(1)]],
                        const device uint* ids [[buffer(2)]], device float* output [[buffer(3)]], BF_PACKET,
                        uint3 group [[threadgroup_position_in_grid]], uint local [[thread_index_in_threadgroup]]) {
    bf_mlx_matvec(weights, input, ids, output, packet, status, p, group, local, true);
}

#define BF_MLX_GEMM(K)                                                                                                 \
    kernel void bf_mlx_gemm16_k##K(const device uchar* w [[buffer(0)]],                                                \
                                   const device bfloat* x [[buffer(1)]],                                               \
                                   device bfloat* y [[buffer(2)]],                                                     \
                                   BF_PACKET,                                                                          \
                                   uint2 g [[threadgroup_position_in_grid]],                                           \
                                   uint t [[thread_index_in_threadgroup]]) {                                           \
        bf_native_simd_dense<16, 32, K, 32, true>(w, x, y, packet, status, p, g, t, nullptr, nullptr);                 \
    }
BF_MLX_GEMM(512)
BF_MLX_GEMM(2048)
BF_MLX_GEMM(4096)
#undef BF_MLX_GEMM

template <bool Residual>
inline void
bf_mlx_norm(const device bfloat* x, const device bfloat* branch, const device uchar* gain, device bfloat* residual,
            device bfloat* output, const device uint* packet, device atomic_uint* status, uint4 p, uint2 group,
            uint local, uint threads, threadgroup float* sums, threadgroup float& scale) {
    const uint n = p.y, count = bf_count(packet, p.x);
    const uint token = p.w ? count - 1 : group.y;
    const uint offset = (token * p.z + group.x) * n + local * 4;
    const bool live = token < count;
    bfloat values[4];
    float sum = 0.0f;
    for (uint j = 0; j < 4; ++j) {
        const uint i = offset + j;
        bfloat value = live ? x[i] : bfloat(0);
        if constexpr (Residual) {
            if (live) {
                value = bfloat(float(value) + float(branch[i]));
                residual[i] = value;
            }
        }
        values[j] = value;
        const float f = float(value);
        sum += f * f;
    }
    sum = simd_sum(sum);
    const uint lane = local % 32;
    if (lane == 0) {
        sums[local / 32] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (local < 32) {
        const float total = simd_sum(lane < threads / 32 ? sums[lane] : 0.0f);
        if (lane == 0) {
            scale = metal::precise::rsqrt(total / n + 1e-6f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint destination = p.w ? local * 4 : offset;
    bool valid = isfinite(scale) && scale > 0.0f;
    for (uint j = 0; j < 4; ++j) {
        const bfloat normalized = bfloat(float(values[j]) * scale);
        const bfloat y = bfloat(float(normalized) * bf_weight(gain, local * 4 + j));
        output[destination + j] = y;
        valid &= bf_mlx_finite(y) && bf_mlx_finite(values[j]);
    }
    bf_check(valid, status);
}

kernel void bf_mlx_rms(const device bfloat* input [[buffer(0)]], const device uchar* gain [[buffer(1)]],
                       device bfloat* output [[buffer(2)]], BF_PACKET, uint2 group [[threadgroup_position_in_grid]],
                       uint local [[thread_index_in_threadgroup]], uint2 size [[threads_per_threadgroup]]) {
    threadgroup float sums[16], scale;
    bf_mlx_norm<false>(input, nullptr, gain, nullptr, output, packet, status, p, group, local, size.x, sums, scale);
}

kernel void
bf_mlx_residual_rms(const device bfloat* input [[buffer(0)]], const device bfloat* branch [[buffer(1)]],
                    const device uchar* gain [[buffer(2)]], device bfloat* residual [[buffer(3)]],
                    device bfloat* output [[buffer(4)]], BF_PACKET, uint2 group [[threadgroup_position_in_grid]],
                    uint local [[thread_index_in_threadgroup]], uint2 size [[threads_per_threadgroup]]) {
    threadgroup float sums[16], scale;
    bf_mlx_norm<true>(input, branch, gain, residual, output, packet, status, p, group, local, size.x, sums, scale);
}

// The 128-wide gated RMS uses the same four adjacent values per lane as
// MLX RMSNorm. The normalized value and gain product round before SiLU.
kernel void bf_mlx_gdn_rms(const device bfloat* input [[buffer(0)]], const device bfloat* gate [[buffer(1)]],
                           const device uchar* gain [[buffer(2)]], device bfloat* output [[buffer(3)]], BF_PACKET,
                           uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint head_width = 128;
    const uint column = lane * 4, start = (group.y * 32 + group.x) * head_width + column;
    if (group.y >= bf_count(packet, p.x)) {
        for (uint i = 0; i < 4; ++i) {
            output[start + i] = bfloat(0);
        }
        return;
    }
    float values[4], sum = 0;
    for (uint i = 0; i < 4; ++i) {
        values[i] = float(input[start + i]);
        sum += values[i] * values[i];
    }
    const float scale = metal::precise::rsqrt(simd_sum(sum) / head_width + 1e-6f);
    bool valid = isfinite(scale) && scale > 0.0f;
    for (uint i = 0; i < 4; ++i) {
        const float unit = float(bfloat(values[i] * scale));
        const float normalized = float(bfloat(unit * bf_weight(gain, column + i)));
        const float z = float(gate[start + i]);
        const float tail = 1.0f / (1.0f + metal::precise::exp(abs(z)));
        const float silu = z * (z < 0.0f ? tail : 1.0f - tail);
        const bfloat y = bfloat(normalized * silu);
        output[start + i] = y;
        valid &= bf_mlx_finite(y);
    }
    bf_check(valid, status);
}

kernel void bf_mlx_rope(const device bfloat* x [[buffer(0)]], const device float* phase [[buffer(1)]],
                        device ushort* y [[buffer(2)]], BF_PACKET, uint2 i [[thread_position_in_grid]]) {
    const bool key = p.z != 0, packed = p.w != 0;
    const uint c = i.x % 256;
    const uint dst = packed ? ((i.x / 256) * p.x + i.y) * 256 + c : i.y * p.y + i.x;
    if (i.y >= bf_count(packet, p.x)) {
        if (packed) {
            y[dst] = 0;
        }
        return;
    }
    const uint pos = packet[2 * i.y + 1], j = i.y * p.y + i.x;
    bfloat value = x[j];
    if (c < 64) {
        const uint pair = j - c + c % 32;
        const float a = float(x[pair]), b = float(x[pair + 32]);
        const float co = phase[pos * 64 + c % 32], si = phase[pos * 64 + c % 32 + 32];
        value = bfloat(c < 32 ? fma(a, co, -b * si) : fma(a, si, b * co));
    }
    bool valid = bf_mlx_finite(value);
    if (key) {
        y[pos * p.y + i.x] = ushort(half_dot_input(as_type<uint>(float(value)), valid));
    } else {
        y[dst] = as_type<ushort>(packed ? bfloat(float(value) * 0.0625f) : value);
    }
    bf_check(valid, status);
}

kernel void
bf_mlx_gdn_finalize_gate(const device bfloat* alpha [[buffer(0)]], const device bfloat* beta [[buffer(1)]],
                         const device uchar* bias [[buffer(2)]], const device uchar* log_scales [[buffer(3)]],
                         device uint* decay_out [[buffer(4)]], device bfloat* beta_out [[buffer(5)]], BF_PACKET,
                         uint i [[thread_position_in_grid]]) {
    constexpr uint heads = 32;
    if (i >= bf_count(packet, p.x) * heads) {
        return;
    }
    const uint head = i % heads;
    bf_mlx_gdn_gate_values(alpha[i], beta[i], bias, log_scales, head, decay_out[i], beta_out[i], status);
}

kernel void bf_mlx_gdn_conv(const device bfloat* input [[buffer(0)]], const device uchar* weights [[buffer(1)]],
                            const device bfloat* old [[buffer(2)]], device bfloat* output [[buffer(3)]],
                            device bfloat* next [[buffer(4)]], BF_PACKET, uint2 i [[thread_position_in_grid]]) {
    constexpr uint channels = 8192;
    const uint count = bf_count(packet, p.x), token = i.y, c = i.x;
    if (token >= count) {
        return;
    }
    bfloat values[4];
    float sum = 0;
    for (uint t = 0; t < 4; ++t) {
        const uint row = token + t;
        values[t] = row < 3 ? old[c * 3 + row] : input[(row - 3) * channels + c];
        sum = fma(float(values[t]), bf_weight(weights, 4 * c + t), sum);
    }
    const bfloat conv = bfloat(sum);
    const bfloat result = bfloat(float(conv) * float(bf_native_sigmoid(conv)));
    output[token * channels + c] = result;
    if (token + 1 == count) {
        next[c * 3] = values[1];
        next[c * 3 + 1] = values[2];
        next[c * 3 + 2] = values[3];
    }
    bf_check(bf_mlx_finite(conv) && bf_mlx_finite(result), status);
}

kernel void bf_mlx_expert_swiglu(const device bfloat* gate [[buffer(0)]], const device bfloat* up [[buffer(1)]],
                                 device bfloat* output [[buffer(2)]], BF_PACKET, uint i [[thread_position_in_grid]]) {
    const bfloat result = bf_native_swiglu(gate[i], up[i]);
    output[i] = result;
    bf_check(bf_mlx_finite(result), status);
}

kernel void bf_mlx_route(const device bfloat* logits [[buffer(0)]], device bfloat* weights [[buffer(1)]],
                         device uint* ids [[buffer(2)]], BF_PACKET, uint token [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
    if (token >= bf_count(packet, p.x)) {
        return;
    }
    // Match the two 128-value softmax partials with one SIMD group.
    constexpr uint half_row = 128;
    const uint column = 4 * lane;
    const device bfloat* row = logits + token * 256 + column;
    const auto low = float4(*reinterpret_cast<const device bfloat4*>(row));
    const auto high = float4(*reinterpret_cast<const device bfloat4*>(row + half_row));
    const float4 maxima = max(low, high);
    const float peak = simd_max(max(max(maxima.x, maxima.y), max(maxima.z, maxima.w)));
    const float4 lo_exp = metal::fast::exp(low - peak), hi_exp = metal::fast::exp(high - peak);
    const float lo_sum = simd_sum(((lo_exp.x + lo_exp.y) + lo_exp.z) + lo_exp.w);
    const float hi_sum = simd_sum(((hi_exp.x + hi_exp.y) + hi_exp.z) + hi_exp.w);
    const float inverse = 1.0f / (lo_sum + hi_sum);
    bool valid = all(isfinite(low)) && all(isfinite(high));
    uint candidates[8];
    for (uint i = 0; i < 4; ++i) {
        const uint lo = as_type<ushort>(bfloat(lo_exp[i] * inverse));
        const uint hi = as_type<ushort>(bfloat(hi_exp[i] * inverse));
        candidates[i] = 1 + ((lo << 8) | (column + i));
        candidates[i + 4] = 1 + ((hi << 8) | (half_row + column + i));
    }
    float selected = 0;
    for (uint slot = 0; slot < 8; ++slot) {
        uint best = 0;
        for (uint i = 0; i < 8; ++i) {
            best = max(best, candidates[i]);
        }
        best = simd_max(best);
        const uint expert = (best - 1) & 255u;
        if ((expert % half_row) / 4 == lane) {
            candidates[(expert / half_row) * 4 + expert % 4] = 0;
        }
        const float probability = float(as_type<bfloat>(ushort((best - 1) >> 8)));
        // The GPU reference takes the last eight entries of an ascending sort.
        if (lane == 7 - slot) {
            ids[token * 8 + lane] = expert;
            selected = probability;
        }
    }
    // MLX reduces the selected probability row in ascending slot order.
    bfloat total = bfloat(0);
    for (uint slot = 0; slot < 8; ++slot) {
        total = bfloat(float(total) + simd_broadcast(selected, slot));
    }
    if (lane < 8) {
        const bfloat weight = bfloat(selected / float(total));
        weights[token * 8 + lane] = weight;
        valid &= bf_mlx_finite(weight);
    }
    bf_check(valid, status);
}

kernel void
bf_mlx_moe_residual(const device bfloat4* expert [[buffer(0)]], const device bfloat* weights [[buffer(1)]],
                    const device bfloat4* shared [[buffer(2)]], const device bfloat* logit [[buffer(3)]],
                    const device bfloat4* residual [[buffer(4)]], device bfloat4* output [[buffer(5)]], BF_PACKET,
                    uint2 i [[thread_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    const uint token = i.y;
    if (token >= bf_count(packet, p.x)) {
        return;
    }
    threadgroup bfloat gate;
    if (lane == 0) {
        gate = bf_native_sigmoid(logit[token]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr uint n = 2048 / 4;
    const uint index = token * n + i.x;
    // The eight-term column reduction rounds every sum to BF16.
    bfloat4 routed(bfloat(0));
    for (uint slot = 0; slot < 8; ++slot) {
        const bfloat4 weighted =
            bfloat4(float(weights[token * 8 + slot]) * float4(expert[(token * 8 + slot) * n + i.x]));
        routed = bfloat4(float4(routed) + float4(weighted));
    }
    const auto shared_y = bfloat4(float(gate) * float4(shared[index]));
    const auto moe = bfloat4(float4(routed) + float4(shared_y));
    const auto out = bfloat4(float4(residual[index]) + float4(moe));
    output[index] = out;
    bf_check(all(isfinite(float4(out))), status);
}
