/** @file @brief Row transforms, streaming state, and depthwise convolutions for Metal Tensor. */

// [row, width] + [row, streams, width] without materializing the repeated operand.
kernel void tensor_broadcast_add_f32(const device float* input [[buffer(0)]],
                                     const device float* residual [[buffer(1)]], device float* output [[buffer(2)]],
                                     constant uint2& shape [[buffer(3)]], uint2 i [[thread_position_in_grid]]) {
    if (i.x >= shape.y) {
        return;
    }
    const ulong offset = ulong(i.y) * shape.y + i.x;
    output[offset] = input[ulong(i.y) * shape.x + i.x % shape.x] + residual[offset];
}

kernel void
tensor_prefix_fill_bf16_rounded_f32(const device float* first [[buffer(0)]], const device uchar* fill [[buffer(1)]],
                                    device float* output [[buffer(2)]], constant uint2& p [[buffer(3)]],
                                    uint2 i [[thread_position_in_grid]]) {
    if (i.x >= p.x) {
        return;
    }
    const float value = !i.y  ? first[i.x]
                        : p.y ? reinterpret_cast<const device float*>(fill)[i.x]
                              : tensor_graph_bf16(fill, i.x);
    output[ulong(i.y) * p.x + i.x] = float(bfloat(value));
}

// Keep only the newest capacity rows. Earlier rows may alias those slots on wrap.
kernel void tensor_ring_write_rows(const device uint* input [[buffer(0)]], device uint* history [[buffer(1)]],
                                   const device uint& position [[buffer(2)]], const device uint& count [[buffer(3)]],
                                   const device uint* path [[buffer(4)]], constant uint4& p [[buffer(5)]],
                                   uint2 i [[thread_position_in_grid]]) {
    const uint committed = p.w ? min(count, p.z) : p.z;
    const uint retained = min(committed, p.y);
    if (i.x >= p.x || i.y >= retained) {
        return;
    }
    const uint row = committed - retained + i.y;
    const uint source = p.w == 2 ? path[row] : row;
    if (source < p.z) {
        history[((ulong(position) + row) % p.y) * p.x + i.x] = input[ulong(source) * p.x + i.x];
    }
}

// Binary rollback uses count=0/1. For a window the first row is always accepted,
// and saved[k] contains the state after k+1 rows. Full acceptance needs no copy.
kernel void tensor_restore_prefix(device uint* state [[buffer(0)]], const device uint* saved [[buffer(1)]],
                                  const device uint& count [[buffer(2)]], constant uint4& p [[buffer(3)]],
                                  uint i [[thread_position_in_grid]]) {
    if (count < p.w || count >= p.z) {
        return;
    }
    const device uint* row = saved + ulong(count - p.w) * p.x;
    for (ulong j = i; j < p.x; j += p.y) {
        state[j] = row[j];
    }
}

// Per-channel base [stage, tap, width] plus dynamic [row, stage, tap, width/16].
// Stage one adds the residual before the single BF16 writeback.
template <class Input, class Dynamic, uint V>
kernel void tensor_dynamic_conv2(const device Input* input [[buffer(0)]], const device Dynamic* dynamic [[buffer(1)]],
                                 const device bfloat* base [[buffer(2)]], const device float* residual [[buffer(3)]],
                                 device float* output [[buffer(4)]], constant uint2& p [[buffer(5)]],
                                 uint2 i [[thread_position_in_grid]]) {
    // A vector never crosses a 16-channel coefficient group.
    using Value = metal::conditional_t<V == 4, float4, float>;
    using Base = metal::conditional_t<V == 4, bfloat4, bfloat>;
    const uint width = p.x / V, finish = p.y, groups = p.x / 16;
    if (i.x >= width) {
        return;
    }
    const ulong offset = ulong(i.y) * width + i.x;
    const ulong d = (4ul * i.y + 2 * finish) * groups + i.x / (16 / V);
    const ulong b = 2ul * finish * width + i.x;
    const auto weights = reinterpret_cast<const device Base*>(base);
    Value result = Value(input[offset]) * (Value(weights[b]) + float(dynamic[d]));
    if (i.y) {
        result += Value(input[offset - width]) * (Value(weights[b + width]) + float(dynamic[d + groups]));
    }
    if (finish) {
        result += reinterpret_cast<const device Value*>(residual)[offset];
    }
    reinterpret_cast<device Value*>(output)[offset] = Value(Base(result));
}

#define TENSOR_CONV2(Name, X, D, V)                                                                                    \
    template [[host_name(#Name)]]                                                                                      \
    kernel void tensor_dynamic_conv2<X, D, V>(const device X*,                                                         \
                                              const device D*,                                                         \
                                              const device bfloat*,                                                    \
                                              const device float*,                                                     \
                                              device float*,                                                           \
                                              constant uint2&,                                                         \
                                              uint2);
TENSOR_CONV2(tensor_dynamic_conv2_f32, float, float, 1)
TENSOR_CONV2(tensor_dynamic_conv2_f32_bf16, float, bfloat, 1)
TENSOR_CONV2(tensor_dynamic_conv2_bf16, bfloat, bfloat, 1)
TENSOR_CONV2(tensor_dynamic_conv2_f32x4, float4, float, 4)
TENSOR_CONV2(tensor_dynamic_conv2_f32x4_bf16, float4, bfloat, 4)
TENSOR_CONV2(tensor_dynamic_conv2_bf16x4, bfloat4, bfloat, 4)
#undef TENSOR_CONV2

// Four-tap causal depthwise convolution. Preserve the three incoming samples
// before mutating history when the caller needs a speculative checkpoint.
template <bool Save>
kernel void tensor_conv4_silu(const device float* x [[buffer(0)]], const device uchar* w [[buffer(1)]],
                              device float* history [[buffer(2)]], device float* output [[buffer(3)]],
                              device float* saved [[buffer(4)]], constant uint2& p [[buffer(5)]],
                              uint i [[thread_position_in_grid]]) {
    if (i >= p.x) {
        return;
    }
    device float* h = history + 3ul * i;
    float a = h[0], b = h[1], c = h[2];
    if constexpr (Save) {
        for (uint j = 0; j < 3; ++j) {
            saved[3ul * i + j] = h[j];
        }
    }
    const ulong k = 4ul * i;
    const float w0 = tensor_graph_bf16(w, k), w1 = tensor_graph_bf16(w, k + 1);
    const float w2 = tensor_graph_bf16(w, k + 2), w3 = tensor_graph_bf16(w, k + 3);
    for (uint t = 0; t < p.y; ++t) {
        const ulong j = ulong(t) * p.x + i;
        const float value = x[j];
        float sum = 0.f;
        sum += a * w0;
        sum += b * w1;
        sum += c * w2;
        sum += value * w3;
        output[j] = sum * tensor_graph_sigmoid(sum);
        a = b;
        b = c;
        c = value;
    }
    h[0] = a;
    h[1] = b;
    h[2] = c;
}

template [[host_name("tensor_conv4_silu_f32")]]
kernel void tensor_conv4_silu<false>(const device float*, const device uchar*, device float*, device float*,
                                     device float*, constant uint2&, uint);
template [[host_name("tensor_conv4_silu_checkpoint_f32")]]
kernel void tensor_conv4_silu<true>(const device float*, const device uchar*, device float*, device float*,
                                    device float*, constant uint2&, uint);

kernel void
tensor_conv4_restore_prefix(const device float* input [[buffer(0)]], const device float* prior [[buffer(1)]],
                            device float* history [[buffer(2)]], const device uint& count [[buffer(3)]],
                            constant uint2& p [[buffer(4)]], uint col [[thread_position_in_grid]]) {
    if (col >= p.x || count >= p.y) {
        return;
    }
    for (uint j = 0; j < 3; ++j) {
        const ulong step = ulong(count) + j;
        history[3ul * col + j] = step < 3 ? prior[3ul * col + step] : input[(step - 3) * p.x + col];
    }
}

kernel void tensor_l2_heads_f32(const device float* x [[buffer(0)]], device float* output [[buffer(1)]],
                                constant uint4& p [[buffer(2)]], uint2 grid [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]]) {
    x += ulong(grid.y) * p.x + grid.x * p.z;
    output += ulong(grid.y) * p.y + grid.x * p.z;
    float squares = 0.f;
    for (uint i = lane; i < p.z; i += 32) {
        squares += x[i] * x[i];
    }
    const float scale = 1.f / sqrt(simd_sum(squares) + 1e-6f);
    for (uint i = lane; i < p.z; i += 32) {
        output[i] = x[i] * scale;
    }
}

kernel void tensor_gdn_finish_gates_f32(const device float* alpha [[buffer(0)]], const device float* beta [[buffer(1)]],
                                        const device uchar* bias [[buffer(2)]], const device uchar* decay [[buffer(3)]],
                                        device float2* gates [[buffer(4)]], device atomic_uint* status [[buffer(5)]],
                                        constant uint& heads [[buffer(6)]], uint2 i [[thread_position_in_grid]]) {
    if (i.x >= heads) {
        return;
    }
    const ulong row = ulong(i.y) * heads + i.x;
    const float x = alpha[row] + tensor_graph_bf16(bias, i.x);
    gates[row] = tensor_gdn_shifted_gates_f32(x, beta[row], tensor_graph_bf16(decay, i.x));
    tensor_graph_check(x, status);
    tensor_graph_check(beta[row], status);
}

kernel void
tensor_gdn_project_gates_f32(const device uchar* alpha [[buffer(0)]], const device uchar* beta [[buffer(1)]],
                             const device float* input [[buffer(2)]], const device uchar* bias [[buffer(3)]],
                             const device uchar* decay [[buffer(4)]], device float2* gates [[buffer(5)]],
                             device atomic_uint* status [[buffer(6)]], constant uint2& p [[buffer(7)]],
                             uint2 group [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    const uint head = group.x * 4 + simd;
    if (head >= p.y) {
        return;
    }
    input += ulong(group.y) * p.x;
    const ulong offset = 2ul * p.x * head;
    const float a = tensor_bf16_simd_dot<0, false>(alpha + offset, input, p.x, 0, lane);
    const float b = tensor_bf16_simd_dot<0, false>(beta + offset, input, p.x, 0, lane);
    if (!lane) {
        const float x = a + tensor_graph_bf16(bias, head);
        gates[ulong(group.y) * p.y + head] = tensor_gdn_shifted_gates_f32(x, b, tensor_graph_bf16(decay, head));
        tensor_graph_check(x, status);
        tensor_graph_check(b, status);
    }
}

inline float tensor_stream_injection_f32(float gate, uint streams) {
    return streams == 4 ? tensor_hc_injection(gate) : 2.f * tensor_graph_sigmoid(gate / float(streams));
}

// FP32 residual, one SIMD per stream. Do not introduce a BF16 branch writeback.
kernel void
tensor_stream_inject_norm_f32(device float* residual [[buffer(0)]], const device float* branch [[buffer(1)]],
                              const device float* gate [[buffer(2)]], const device uchar* gain [[buffer(3)]],
                              device float* normalized [[buffer(4)]], device atomic_uint* status [[buffer(5)]],
                              constant uint2& p [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
    const ulong stream = ulong(group.y) * p.x + group.x;
    const float injection = tensor_stream_injection_f32(gate[stream], p.x);
    float squares = 0.f;
    for (uint j = lane; j < p.y; j += 32) {
        const ulong i = stream * p.y + j;
        const float value = residual[i] + branch[ulong(group.y) * p.y + j] * injection;
        residual[i] = value;
        squares += value * value;
        tensor_graph_check(value, status);
    }
    const float scale = 1.f / sqrt(simd_sum(squares) / float(p.y) + 1e-6f);
    for (uint j = lane; j < p.y; j += 32) {
        const ulong i = stream * p.y + j;
        normalized[i] = (residual[i] * scale) * (1.f + tensor_graph_bf16(gain, group.x * p.y + j));
    }
}

kernel void
tensor_moe_stream_residual_f32(const device float* experts [[buffer(0)]], const device float* weights [[buffer(1)]],
                               const device float* shared [[buffer(2)]], const device float* gate [[buffer(3)]],
                               const device float* inject [[buffer(4)]], device float* residual [[buffer(5)]],
                               device atomic_uint* status [[buffer(6)]], constant uint4& p [[buffer(7)]],
                               uint i [[thread_position_in_grid]]) {
    if (i >= p.x) {
        return;
    }
    const float branch = tensor_graph_expert_value(experts, weights, shared, gate[0], p.x, p.y, i);
    for (uint s = 0; s < p.z; ++s) {
        const ulong j = ulong(s) * p.x + i;
        const float result = residual[j] + branch * tensor_stream_injection_f32(inject[s], p.z);
        residual[j] = result;
        tensor_graph_check(result, status);
    }
}

kernel void tensor_select_state(const device uint* first [[buffer(0)]], const device uint* second [[buffer(1)]],
                                const device uint& choice [[buffer(2)]], device uint* output [[buffer(3)]],
                                constant uint2& p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.x) {
        return;
    }
    if (!p.y) {
        output[i] = choice ? second[i] : first[i];
    } else {
        output[i] = first[ulong(clamp(choice, 1u, p.y) - 1) * p.x + i];
    }
}

inline bool tensor_score_precedes(float a, uint ai, float b, uint bi) {
    return a > b || (a == b && ai < bi);
}

// Bitonic ordering for score/index pairs, with earlier indices winning ties.
template <uint Size, uint Threads>
inline void tensor_sort_scores_desc(threadgroup float* keys, threadgroup uint* ids, uint lane) {
    static_assert(Size && !(Size & (Size - 1)) && Threads);
    for (uint width = 2; width <= Size; width *= 2) {
        for (uint stride = width / 2; stride != 0; stride /= 2) {
            for (uint i = lane; i < Size; i += Threads) {
                const uint j = i ^ stride;
                if (j > i && (tensor_score_precedes(keys[j], ids[j], keys[i], ids[i]) == ((i & width) == 0))) {
                    const float score = keys[i];
                    const uint id = ids[i];
                    keys[i] = keys[j];
                    keys[j] = score;
                    ids[i] = ids[j];
                    ids[j] = id;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

struct TensorCandidate {
    float score;
    uint token;
};

inline bool tensor_candidate_precedes(TensorCandidate a, TensorCandidate b) {
    return tensor_score_precedes(a.score, a.token, b.score, b.token);
}

inline void
tensor_top16(thread TensorCandidate* values, device TensorCandidate* output, threadgroup TensorCandidate* best_simd,
             threadgroup TensorCandidate& chosen, uint tid, uint lane, uint simd) {
    constexpr uint items = 16;
    for (uint j = 0; j < 16; ++j) {
        TensorCandidate local{-INFINITY, UINT_MAX};
        uint pick = 0;
        for (uint i = 0; i < items; ++i) {
            if (tensor_candidate_precedes(values[i], local)) {
                local = values[i];
                pick = i;
            }
        }
        const float high = simd_max(local.score);
        const uint token = simd_min(local.score == high ? local.token : UINT_MAX);
        if (lane == 0) {
            best_simd[simd] = {high, token};
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            chosen = best_simd[0];
            for (uint i = 1; i < 4; ++i) {
                if (tensor_candidate_precedes(best_simd[i], chosen)) {
                    chosen = best_simd[i];
                }
            }
            output[j] = chosen;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (chosen.token == local.token) {
            values[pick] = {-INFINITY, UINT_MAX};
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void tensor_top16_shard(const device float* logits [[buffer(0)]], const device float* special [[buffer(1)]],
                               device TensorCandidate* partial [[buffer(2)]], constant uint4& p [[buffer(3)]],
                               uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup TensorCandidate best_simd[4], chosen;
    TensorCandidate values[16];
    for (uint i = 0; i < 16; ++i) {
        const uint column = group.x * 2048 + tid + i * 128;
        if (column < p.x) {
            values[i] = {logits[group.y * p.x + column], column};
        } else if (column - p.x < p.y) {
            const uint index = column - p.x;
            values[i] = {special[group.y * p.y + index], p.w + index};
        } else {
            values[i] = {-INFINITY, UINT_MAX};
        }
    }
    tensor_top16(values, partial + (group.y * p.z + group.x) * 16, best_simd, chosen, tid, lane, simd);
}
