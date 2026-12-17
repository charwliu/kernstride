/** @file @brief Reusable floating-point tensor kernels for Metal command graphs. */

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_simdgroup_matrix>

#include "kernels/gguf_sgmatrix.h"
#include "kernels/split_reduce.h"

inline float tensor_graph_bf16(const device uchar* x, ulong index) {
    return dense_weight_value<DenseWeightStorage::bf16>(x, index, 1);
}

inline float tensor_graph_sigmoid(float x) {
    const float e = exp(-abs(x));
    return x >= 0.f ? 1.f / (1.f + e) : e / (1.f + e);
}

inline void tensor_graph_check(float value, device atomic_uint* status) {
    if (!isfinite(value)) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
    }
}

template <bool RoundBf16>
inline void tensor_repeat_row_f32_impl(const device float* input, device float* output, uint2 shape, uint3 index) {
    const uint width = shape.x, repeats = shape.y;
    if (index.x < width) {
        const float value = input[ulong(index.z) * width + index.x];
        output[(ulong(index.z) * repeats + index.y) * width + index.x] = RoundBf16 ? float(bfloat(value)) : value;
    }
}

kernel void tensor_repeat_row_f32(const device float* input [[buffer(0)]], device float* output [[buffer(1)]],
                                  constant uint2& shape [[buffer(2)]], uint3 index [[thread_position_in_grid]]) {
    tensor_repeat_row_f32_impl<false>(input, output, shape, index);
}

kernel void
tensor_repeat_row_bf16_rounded_f32(const device float* input [[buffer(0)]], device float* output [[buffer(1)]],
                                   constant uint2& shape [[buffer(2)]], uint3 index [[thread_position_in_grid]]) {
    tensor_repeat_row_f32_impl<true>(input, output, shape, index);
}

// Each physical lane holds four adjacent lanes of the original 16-lane dot.
// Reduce them with the same grouping before applying the recurrent update.
inline float tensor_gdn_reduce_state_dot(float4 partial) {
    const float4 pair = partial + simd_shuffle_xor(partial, 2);
    const float4 sum = pair + simd_shuffle_xor(pair, 1);
    return (sum.x + sum.y) + (sum.z + sum.w);
}

template <class Input>
struct TensorGdnProjectedRow {
    const device Input* qkv;
    const device Input* z;
    const device Input* alpha;
    const device Input* beta;
    device float* output{};
};

using TensorGdnRow = TensorGdnProjectedRow<float>;

template <class T>
struct TensorGdnReplayStorage {
    device T* keys;
    device T* values;
    device float2* gates;
};

// Keep the Qwen4 BF16 materialization points between the FP32 reductions.
inline float tensor_gdn_bf16_round(float value) {
    return float(bfloat(value));
}

inline float tensor_gdn_precise_sigmoid(float value) {
    const float negative = 1.f / (1.f + precise::exp(abs(value)));
    return value < 0.f ? negative : 1.f - negative;
}

inline float tensor_bf16_sigmoid(float x) {
    const float exponential = tensor_gdn_bf16_round(precise::exp(abs(x)));
    const float denominator = tensor_gdn_bf16_round(1.f + exponential);
    const float negative = tensor_gdn_bf16_round(1.f / denominator);
    return tensor_gdn_bf16_round(x < 0.f ? negative : 1.f - negative);
}

inline float tensor_gdn_bf16_convolved(float sum) {
    const float value = tensor_gdn_bf16_round(sum);
    return tensor_gdn_bf16_round(value * tensor_bf16_sigmoid(value));
}

inline float tensor_gdn_bf16_l2(float partial) {
    for (uint offset = 16; offset; offset /= 2) {
        partial += simd_shuffle_xor(partial, offset);
    }
    const float sum = tensor_gdn_bf16_round(tensor_gdn_bf16_round(partial) + float(bfloat(1e-6f)));
    return tensor_gdn_bf16_round(precise::rsqrt(sum));
}

inline float2 tensor_gdn_shifted_gates_f32(float a, float b, float log_decay) {
    const float e = exp(-abs(a));
    const float softplus = max(a, 0.f) + (e < 0.001f ? e - e * e * (0.5f - e / 3.f) : log(1.f + e));
    return float2(exp(-exp(log_decay) * softplus), tensor_graph_sigmoid(b));
}

inline float2 tensor_gdn_bf16_gates(float alpha, float beta, float bias, float log_decay) {
    const float shifted = tensor_gdn_bf16_round(alpha + bias);
    const float exponential = tensor_gdn_bf16_round(precise::exp(-abs(shifted)));
    const float sum = 1.f + exponential;
    const float logarithm = sum == 1.f ? exponential : exponential * (precise::log(sum) / (sum - 1.f));
    const float softplus = tensor_gdn_bf16_round(max(shifted, 0.f) + tensor_gdn_bf16_round(logarithm));
    return float2(precise::exp(-(precise::exp(log_decay) * softplus)), tensor_bf16_sigmoid(beta));
}

inline float tensor_gate_sigmoid_fp32(float x) {
    return 1.f / (1.f + fast::exp2(-1.44269504089f * x));
}

inline float tensor_gdn_silu_bf16(float sum) {
    const float x = float(bfloat(sum));
    return float(bfloat(x / (1.f + fast::exp2(-1.44269504089f * x))));
}

inline float2 tensor_tiled_gdn_gates(float alpha, float beta, float bias, float decay_scale) {
    const float shifted = float(bfloat(float(bfloat(alpha)) + bias));
    const float softplus = float(
        bfloat(max(shifted, 0.f) + fast::log2(1.f + fast::exp2(-1.44269504089f * abs(shifted))) * 0.69314718056f));
    return float2(fast::exp(decay_scale * softplus), float(bfloat(tensor_gate_sigmoid_fp32(float(bfloat(beta))))));
}

inline float2 tensor_gdn_gates_fp32(float alpha, float beta, float bias, float log_decay) {
    return tensor_tiled_gdn_gates(alpha, beta, bias, -precise::exp(log_decay));
}

template <bool Fp32 = false>
inline void
tensor_gdn_prefill_qkv_bf16_impl(const device float* qkv, const device float* history, const device uchar* weights,
                                 device bfloat* output, uint2 p, uint2 group, uint lane) {
    const uint col = group.x * 128;
    float value[4];
    float squares = 0.f;
    for (uint i = 0; i < 4; ++i) {
        const uint channel = col + (Fp32 ? i * 32 + lane : lane * 4 + i);
        float sum = 0.f;
        for (uint tap = 0; tap < 4; ++tap) {
            const uint step = group.y + tap;
            const float sample = step < 3 ? history[3 * channel + step] : qkv[ulong(step - 3) * p.y + channel];
            sum += float(bfloat(sample)) * tensor_graph_bf16(weights, 4 * channel + tap);
        }
        value[i] = Fp32 ? tensor_gdn_silu_bf16(sum) : tensor_gdn_bf16_convolved(sum);
        if constexpr (Fp32) {
            squares += simd_sum(value[i] * value[i]);
        } else {
            squares = float(bfloat(squares + float(bfloat(value[i] * value[i]))));
        }
    }
    const float inverse =
        group.x < 2 * p.x ? (Fp32 ? rsqrt(squares / 128.f + 1e-6f) : tensor_gdn_bf16_l2(squares)) : 1.f;
    const float query_scale = float(bfloat(0x1.6a09e6p-4f));
    for (uint i = 0; i < 4; ++i) {
        const float normalized = float(bfloat(value[i] * inverse));
        const uint channel = col + (Fp32 ? i * 32 + lane : lane * 4 + i);
        const float scale = Fp32 ? (group.x < p.x       ? 0.0078125f
                                    : group.x < 2 * p.x ? 0.08838834765f
                                                        : 1.f)
                                 : (group.x < p.x ? query_scale : 1.f);
        output[ulong(group.y) * p.y + channel] = bfloat(normalized * scale);
    }
}

kernel void tensor_gdn_prep_bf16(const device float* qkv [[buffer(0)]], const device float* history [[buffer(1)]],
                                 const device uchar* weights [[buffer(2)]], device bfloat* output [[buffer(3)]],
                                 const device float* alpha [[buffer(4)]], const device float* beta [[buffer(5)]],
                                 const device uchar* bias [[buffer(6)]], const device uchar* log_decay [[buffer(7)]],
                                 device float2* gates [[buffer(8)]], device atomic_uint* status [[buffer(9)]],
                                 constant uint4& p [[buffer(10)]], uint2 group [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    if (p.w) {
        tensor_gdn_prefill_qkv_bf16_impl<true>(qkv, history, weights, output, p.xy, group, lane);
    } else {
        tensor_gdn_prefill_qkv_bf16_impl(qkv, history, weights, output, p.xy, group, lane);
    }
    if (group.x == 0) {
        for (uint head = lane; head < p.z; head += 32) {
            const ulong offset = ulong(group.y) * p.z + head;
            const float a = float(bfloat(alpha[offset])), b = float(bfloat(beta[offset]));
            const float dt = tensor_graph_bf16(bias, head), log_a = tensor_graph_bf16(log_decay, head);
            gates[offset] = p.w ? tensor_gdn_gates_fp32(a, b, dt, log_a) : tensor_gdn_bf16_gates(a, b, dt, log_a);
            tensor_graph_check(a, status);
            tensor_graph_check(b, status);
        }
    }
}

kernel void tensor_gdn_scan_bf16(const device bfloat4* qkv [[buffer(0)]], const device float2* gates [[buffer(1)]],
                                 device float4* banks [[buffer(2)]], device float* output [[buffer(3)]],
                                 device atomic_uint* status [[buffer(4)]], const device uint* active [[buffer(5)]],
                                 const device float* projected [[buffer(6)]], device float* history [[buffer(7)]],
                                 constant uint& tokens [[buffer(8)]], uint2 group [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint block = 12;
    // Each group handles 16 value rows, eight lanes per register-resident state row.
    const uint lane = tid % 8, local_row = tid / 8, head = group.y;
    // Preparation has consumed the previous convolution tail. The scan can
    // commit the next one without a separate launch or a cross-group hazard.
    if (tid < 32) {
        const uint channel = head * 256 + group.x * 32 + tid;
        for (uint i = 0; i < 3; ++i) {
            history[3 * channel + i] = projected[(tokens - 3 + i) * 8192 + channel];
        }
    }
    const uint row = head * 128 + group.x * 16 + local_row;
    const uint q_base = (head / 2) * 32;
    const auto memory = banks + active[head] * (4096 * 32);
    float4 state[4];
    for (uint d = 0; d < 4; ++d) {
        state[d] = memory[row * 32 + d * 8 + lane];
    }
    threadgroup bfloat4 q[block * 32], k[block * 32], v[block * 4];
    threadgroup float2 step_gate[block];
    threadgroup float result[block * 16];
    for (uint start = 0; start < tokens; start += block) {
        const uint count = min(block, tokens - start);
#pragma unroll
        for (uint i = tid; i < block * 32; i += 128) {
            const uint t = i / 32, col = i % 32;
            if (t < count) {
                const uint src = (start + t) * 2048 + q_base + col;
                q[i] = qkv[src];
                k[i] = qkv[src + 512];
            }
        }
        if (tid < count * 4) {
            v[tid] = qkv[(start + tid / 4) * 2048 + 1024 + head * 32 + group.x * 4 + tid % 4];
        }
        if (tid < count) {
            step_gate[tid] = gates[(start + tid) * 32 + head];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float4 next_key[4];
#pragma unroll
        for (uint d = 0; d < 4; ++d) {
            next_key[d] = float4(k[d * 8 + lane]);
        }
        float2 next_gate = step_gate[0];
        float next_value = float(v[local_row / 4][local_row % 4]);
#pragma unroll
        for (uint t = 0; t < block; ++t) {
            if (t >= count) {
                break;
            }
            float4 key[4];
#pragma unroll
            for (uint d = 0; d < 4; ++d) {
                key[d] = next_key[d];
            }
            const float2 gate = next_gate;
            const float value = next_value;
            if (t + 1 < count) {
#pragma unroll
                for (uint d = 0; d < 4; ++d) {
                    next_key[d] = float4(k[(t + 1) * 32 + d * 8 + lane]);
                }
                next_gate = step_gate[t + 1];
                next_value = float(v[(t + 1) * 4 + local_row / 4][local_row % 4]);
            }
            float2 dot_key = 0.f;
#pragma unroll
            for (uint d = 0; d < 4; ++d) {
                state[d] *= gate.x;
                dot_key = fma(state[d].xy, key[d].xy, dot_key);
                dot_key = fma(state[d].zw, key[d].zw, dot_key);
            }
            float prediction = dot_key.x + dot_key.y;
            prediction += simd_shuffle_xor(prediction, 4);
            prediction += simd_shuffle_xor(prediction, 2);
            prediction += simd_shuffle_xor(prediction, 1);
            const float delta = (value - prediction) * gate.y;
            float2 dot_query = 0.f;
#pragma unroll
            for (uint d = 0; d < 4; ++d) {
                const float4 query = float4(q[t * 32 + d * 8 + lane]);
                state[d] = fma(key[d], float4(delta), state[d]);
                dot_query = fma(state[d].xy, query.xy, dot_query);
                dot_query = fma(state[d].zw, query.zw, dot_query);
            }
            float y = dot_query.x + dot_query.y;
            y += simd_shuffle_xor(y, 4);
            y += simd_shuffle_xor(y, 2);
            y += simd_shuffle_xor(y, 1);
            if (!lane) {
                result[t * 16 + local_row] = float(bfloat(y));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < count * 16; i += 128) {
            const float value = result[i];
            tensor_graph_check(value, status);
            output[(start + i / 16) * 4096 + head * 128 + group.x * 16 + i % 16] = value;
        }
        if (start + block < tokens) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
#pragma unroll
    for (uint d = 0; d < 4; ++d) {
        if (!all(isfinite(state[d]))) {
            atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
        }
        memory[row * 32 + d * 8 + lane] = state[d];
    }
}

kernel void tensor_gdn_output_gate_bf16(const device float* delta [[buffer(0)]], const device float* z [[buffer(1)]],
                                        const device uchar* gain [[buffer(2)]], device bfloat* output [[buffer(3)]],
                                        constant uint& fp32 [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                                        uint lane [[thread_index_in_simdgroup]]) {
    const ulong base = ulong(row) * 128;
    float values[4];
    float squares = 0.f;
    for (uint i = 0; i < 4; ++i) {
        const uint d = fp32 ? i * 32 + lane : lane * 4 + i;
        values[i] = float(bfloat(delta[base + d]));
        squares += fp32 ? simd_sum(values[i] * values[i]) : values[i] * values[i];
    }
    const float inverse = fp32 ? rsqrt(squares / 128.f + 1e-6f) : precise::rsqrt(simd_sum(squares) / 128.f + 1e-6f);
    for (uint i = 0; i < 4; ++i) {
        const uint d = fp32 ? i * 32 + lane : lane * 4 + i;
        const float scaled = values[i] * inverse;
        const float normed = float(bfloat((fp32 ? scaled : float(bfloat(scaled))) * tensor_graph_bf16(gain, d)));
        const float gate = float(bfloat(z[base + d]));
        output[base + d] = bfloat(normed * (fp32 ? tensor_gate_sigmoid_fp32(gate) : tensor_gdn_precise_sigmoid(gate)));
    }
}

// Preserve the ordered arithmetic policy of the following tensor helpers.
#pragma clang fp reassociate(off)

inline float tensor_gdn_dot4(float4 x, float4 y) {
    return fma(x.w, y.w, fma(x.z, y.z, fma(x.y, y.y, x.x * y.x)));
}

inline float tensor_gdn_reduce_bf16_state_dot(const thread float (&part)[8]) {
    float sum = ((part[0] + part[1]) + (part[2] + part[3])) + ((part[4] + part[5]) + (part[6] + part[7]));
    sum += simd_shuffle_xor(sum, 1);
    sum += simd_shuffle_xor(sum, 2);
    return sum;
}

template <bool Bf16>
inline void
tensor_gdn_update_state(thread float4 (&state)[8], const thread float4 (&key)[8], float input, float2 gate) {
    float prediction;
    if constexpr (Bf16) {
        float partial[8];
#pragma unroll
        for (uint i = 0; i < 8; ++i) {
            state[i] *= gate.x;
            partial[i] = tensor_gdn_dot4(state[i], key[i]);
        }
        prediction = tensor_gdn_reduce_bf16_state_dot(partial);
    } else {
        float4 partial = 0.f;
#pragma unroll
        for (uint i = 0; i < 8; ++i) {
            state[i] *= gate.x;
            partial = fma(state[i], key[i], partial);
        }
        prediction = tensor_gdn_reduce_state_dot(partial);
    }
    const float delta = (input - prediction) * gate.y;
#pragma unroll
    for (uint i = 0; i < 8; ++i) {
        state[i] = fma(key[i], float4(delta), state[i]);
    }
}

inline void tensor_gdn_fold_tape(thread float4 (&state)[8], const device float* keys, const device float* values,
                                 const device float2* gates, uint query_heads, uint value_heads, uint head, uint row,
                                 uint lane_offset, uint keep) {
    const uint key_head = head / (value_heads / query_heads);
    for (uint step = 0; step < keep; ++step) {
        const auto key_row =
            reinterpret_cast<const device float4*>(keys) + (step * query_heads + key_head) * 32 + lane_offset;
        float4 key[8];
#pragma unroll
        for (uint i = 0; i < 8; ++i) {
            key[i] = key_row[i];
        }
        tensor_gdn_update_state<true>(
            state, key, values[(step * value_heads + head) * 128 + row], gates[step * value_heads + head]);
    }
}

inline void tensor_tiled_gdn_update_lane(thread float4& state, float4 key, float value, float2 gate) {
#pragma clang fp contract(fast) reassociate(on)
    float prediction = 0.f;
    for (uint i = 0; i < 4; ++i) {
        state[i] *= gate.x;
        prediction += state[i] * key[i];
    }
    const float difference = (value - simd_sum(prediction)) * gate.y;
    for (uint i = 0; i < 4; ++i) {
        state[i] += key[i] * difference;
    }
}

struct TensorGdnPending {
    bfloat4 keys[32];
    bfloat values[128];
    float2 gates;
};

template <class T>
inline void
tensor_tiled_gdn_fold_lane(thread float4& state, const device T* keys, const device T* values,
                           const device float2* gates, uint3 heads, uint head, uint row, uint lane, uint keep,
                           uint path = 0, threadgroup const TensorGdnPending* pending = nullptr) {
    if (pending) {
        for (uint i = 0; i < keep; ++i) {
            tensor_tiled_gdn_update_lane(
                state, float4(pending[i].keys[lane]), float(pending[i].values[row]), pending[i].gates);
        }
        return;
    }
    const uint key_head = head / heads.y;
    for (uint i = 0; i < keep; ++i) {
        const uint step = path ? ctz(path) : i;
        path &= path - 1;
        const auto key = reinterpret_cast<const device vec<T, 4>*>(keys) + (step * heads.x + key_head) * 32;
        tensor_tiled_gdn_update_lane(
            state, float4(key[lane]), float(values[(step * heads.z + head) * 128 + row]), gates[step * heads.z + head]);
    }
}

// A Splash decode chain assigns one SIMD group to each recurrent state row.
template <uint Steps>
inline void tensor_tiled_gdn_decode_scan(threadgroup float (&qkv)[Steps][3][128], threadgroup float2 (&gates)[Steps],
                                         threadgroup float (&delta)[Steps][128], const device float4* initial,
                                         device float4* memory, uint steps, uint head, uint simd, uint lane,
                                         device atomic_uint* status) {
    bool valid = true;
    for (uint row = simd; row < 128; row += 16) {
        const uint offset = (head * 128 + row) * 32 + lane;
        float4 state = initial[offset];
        for (uint step = 0; step < steps; ++step) {
            const auto key = reinterpret_cast<threadgroup const float4*>(qkv[step][1])[lane];
            tensor_tiled_gdn_update_lane(state, key, qkv[step][2][row], gates[step]);
            const auto query = reinterpret_cast<threadgroup const float4*>(qkv[step][0])[lane];
            const float output = simd_sum(tensor_gdn_dot4(state, query));
            if (lane == 0) {
                delta[step][row] = float(bfloat(output));
            }
        }
        memory[offset] = state;
        valid &= all(isfinite(state));
    }
    if (!valid) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
    }
}

// A retained chain publishes the committed state, then advances a register
// copy through its rows solely for their outputs. This is also the chain
// branch of the native tree entry; accepting a tape never stores speculative
// state in the committed bank.
template <uint Steps, class Delta, class T>
inline void
tensor_tiled_gdn_retained_chain(threadgroup float (&qkv)[Steps][3][128], threadgroup float2 (&gates)[Steps],
                                threadgroup Delta (&delta)[Steps][128], const device float4* initial,
                                device float4* memory, const device T* retained_keys, const device T* retained_values,
                                const device float2* retained_gates, uint3 heads, uint head, uint simd, uint lane,
                                uint steps, uint keep, device atomic_uint* status, uint pending_path = 0,
                                threadgroup const TensorGdnPending* pending = nullptr) {
    for (uint row = simd; row < 128; row += 16) {
        const uint offset = (head * 128 + row) * 32 + lane;
        float4 state = initial[offset];
        tensor_tiled_gdn_fold_lane(
            state, retained_keys, retained_values, retained_gates, heads, head, row, lane, keep, pending_path, pending);
        memory[offset] = state;
        if (!all(isfinite(state))) {
            atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
        }
        for (uint step = 0; step < steps; ++step) {
            const auto key = reinterpret_cast<threadgroup const float4*>(qkv[step][1])[lane];
            tensor_tiled_gdn_update_lane(state, key, qkv[step][2][row], gates[step]);
            const auto query = reinterpret_cast<threadgroup const float4*>(qkv[step][0])[lane];
            const float result = simd_sum(tensor_gdn_dot4(state, query));
            if (!lane) {
                delta[step][row] = Delta(bfloat(result));
            }
        }
    }
}

// Two alternating slots keep all physical rows until acceptance. Each slot
// starts with the FP32 convolution history immediately before those rows.
struct TensorGdnTreeSlot {
    device float* history;
    device bfloat* inputs;
    TensorGdnReplayStorage<bfloat> replay;
};

inline TensorGdnTreeSlot tensor_gdn_tree_slot(device float* storage, uint q, uint v, uint bank) {
    const uint channels = (2 * q + v) * 128;
    constexpr uint rows = 16;
    const uint inputs = rows * channels / 2, keys = rows * q * 64, values = rows * v * 64;
    auto history = storage + bank * (3 * channels + inputs + keys + values + rows * v * 2);
    auto projected = history + 3 * channels;
    auto k = projected + inputs;
    return {history,
            reinterpret_cast<device bfloat*>(projected),
            {reinterpret_cast<device bfloat*>(k),
             reinterpret_cast<device bfloat*>(k + keys),
             reinterpret_cast<device float2*>(k + keys + values)}};
}

// The three most recent accepted inputs, in temporal order. For shorter
// paths the leading taps come from the history saved before the prior tree.
inline float3 tensor_gdn_tree_history(TensorGdnTreeSlot previous, uint path, uint channels, uint d) {
    const uint count = popcount(path);
    float3 result;
    for (int tap = 2; tap >= 0; --tap) {
        if (path) {
            const uint slot = 31 - clz(path);
            result[tap] = float(previous.inputs[slot * channels + d]);
            path ^= 1u << slot;
        } else {
            result[tap] = previous.history[d * 3 + tap + count];
        }
    }
    return result;
}

template <uint Steps, bool Bf16, bool Fp32, class Input>
inline float tensor_gdn_convolve_channel(const thread TensorGdnProjectedRow<Input> (&rows)[Steps],
                                         const device float* history, const device uchar* weights, uint channel,
                                         uint step, const device uint4* tree, float3 carry, bool use_carry) {
    const uint depth = tree ? tree[step].z : step;
    float sum = 0.f;
    for (uint tap = 0; tap < 3; ++tap) {
        const uint source = tap + depth;
        uint row = step;
        if (tree && source >= 3) {
            for (uint n = tap; n < 3; ++n) {
                row = tree[row].y;
            }
        }
        const float x = source < 3 ? (use_carry ? carry[source] : history[channel * 3 + source])
                                   : float(rows[tree ? row : source - 3].qkv[channel]);
        sum += (Bf16 ? tensor_gdn_bf16_round(x) : x) * tensor_graph_bf16(weights, channel * 4 + tap);
    }
    const float x = rows[step].qkv[channel];
    sum += (Bf16 ? tensor_gdn_bf16_round(x) : x) * tensor_graph_bf16(weights, channel * 4 + 3);
    return Fp32 ? tensor_gdn_silu_bf16(sum) : Bf16 ? tensor_gdn_bf16_convolved(sum) : sum * tensor_graph_sigmoid(sum);
}

// A threadgroup owns one value head. Its normalized Q/K, convolved V,
// recurrent outputs, and gates stay in threadgroup memory.
template <uint Steps, bool Bf16 = false, bool Fp32 = false, bool Retained = false, bool Table16 = false,
          bool Tree = false, bool SimdScan = false, class Input, class Decay, class Delta, class T = float>
inline void
tensor_gdn_verify(const thread TensorGdnProjectedRow<Input> (&rows)[Steps], const device uchar* conv,
                  const device float* history, const device uchar* dt, const device Decay* decay_weights,
                  const device uchar* norm, const device float4* initial, device float4* memory,
                  device atomic_uint* status, uint4 p, uint head, uint simd, uint lane,
                  threadgroup float (&qkv)[Steps][3][128], threadgroup Delta (&delta)[Steps][128],
                  threadgroup float2 (&gates)[Steps], TensorGdnReplayStorage<T> replay, uint steps = Steps,
                  const device T* retained_keys = nullptr, const device T* retained_values = nullptr,
                  const device float2* retained_gates = nullptr, uint keep = 0, device bfloat* table = nullptr,
                  device float* sums = nullptr, const device uint4* tree = nullptr, bool plain = false,
                  uint pending_path = 0, device bfloat* next_inputs = nullptr, TensorGdnTreeSlot previous = {},
                  device float* next_history = nullptr, threadgroup TensorGdnPending* pending = nullptr) {
    const uint key_head = head / p.y, q_width = p.x * 128;
    if (pending && simd < keep) {
        uint mask = pending_path;
        for (uint i = 0; i < simd; ++i) {
            mask &= mask - 1;
        }
        const uint slot = ctz(mask);
        threadgroup auto& item = pending[simd];
        item.keys[lane] = reinterpret_cast<const device bfloat4*>(retained_keys)[(slot * p.x + key_head) * 32 + lane];
        for (uint d = lane; d < 128; d += 32) {
            item.values[d] = bfloat(retained_values[(slot * p.z + head) * 128 + d]);
        }
        if (!lane) {
            item.gates = retained_gates[slot * p.z + head];
        }
    }
    for (uint job = simd; job < steps * 3; job += 16) {
        const uint step = job / 3, part = job % 3;
        const uint base = part == 2 ? 2 * q_width + head * 128 : part * q_width + key_head * 128;
        float samples[4], squares = 0.f;
#pragma unroll
        for (uint i = 0; i < 4; ++i) {
            const uint d = Bf16 && !Fp32 ? lane * 4 + i : lane + i * 32;
            if (next_inputs && (part == 2 || head % p.y == 0)) {
                next_inputs[step * (2 * q_width + p.z * 128) + base + d] = bfloat(rows[step].qkv[base + d]);
            }
            float3 carry = 0;
            if (next_history && tree[step].z < 3) {
                const uint c = base + d;
                carry = pending_path ? tensor_gdn_tree_history(previous, pending_path, (2 * p.x + p.z) * 128, c)
                                     : float3(history[3 * c], history[3 * c + 1], history[3 * c + 2]);
                if (!step && (part == 2 || head % p.y == 0)) {
                    for (uint t = 0; t < 3; ++t) {
                        next_history[3 * c + t] = carry[t];
                    }
                }
            }
            samples[i] = tensor_gdn_convolve_channel<Steps, Bf16, Fp32>(
                rows, history, conv, base + d, step, Tree ? tree : nullptr, carry, next_history != nullptr);
            if constexpr (Fp32) {
                squares += simd_sum(samples[i] * samples[i]);
            } else if constexpr (Bf16) {
                squares = tensor_gdn_bf16_round(squares + tensor_gdn_bf16_round(samples[i] * samples[i]));
            } else {
                squares += samples[i] * samples[i];
            }
        }
        const float factor = part < 2 ? (Fp32   ? rsqrt(squares / 128.f + 1e-6f)
                                         : Bf16 ? tensor_gdn_bf16_l2(squares)
                                                : 1.f / sqrt(simd_sum(squares) + 1e-6f))
                                      : 1.f;
#pragma unroll
        for (uint i = 0; i < 4; ++i) {
            const uint d = Bf16 && !Fp32 ? lane * 4 + i : lane + i * 32;
            float value = samples[i] * factor;
            if constexpr (Bf16) {
                value = tensor_gdn_bf16_round(value);
                if constexpr (Fp32) {
                    if (part < 2) {
                        value = tensor_gdn_bf16_round(value * (part == 0 ? 0.0078125f : 0.08838834765f));
                    }
                } else if (part == 0) {
                    value = tensor_gdn_bf16_round(value * float(bfloat(0x1.6a09e6p-4f)));
                }
            }
            qkv[step][part][d] = value;
            if (Retained || step + 1 < steps) {
                if (part == 2) {
                    replay.values[(step * p.z + head) * 128 + d] = T(value);
                } else if (part == 1 && head % p.y == 0) {
                    replay.keys[step * q_width + key_head * 128 + d] = T(value);
                }
            }
        }
    }
    if (simd == 0 && lane < steps) {
        const float alpha = rows[lane].alpha[head];
        const float bias = tensor_graph_bf16(dt, head);
        const float a = alpha + bias;
        const float b = rows[lane].beta[head];
        if constexpr (is_same_v<Decay, float>) {
            static_assert(Fp32);
            gates[lane] = tensor_tiled_gdn_gates(alpha, b, bias, decay_weights[head]);
        } else {
            const float log_decay = tensor_graph_bf16(decay_weights, head);
            if constexpr (Fp32) {
                gates[lane] = tensor_gdn_gates_fp32(alpha, b, bias, log_decay);
            } else if constexpr (Bf16) {
                gates[lane] =
                    tensor_gdn_bf16_gates(tensor_gdn_bf16_round(alpha), tensor_gdn_bf16_round(b), bias, log_decay);
            } else {
                gates[lane] = tensor_gdn_shifted_gates_f32(a, b, log_decay);
            }
        }
        if (Retained || lane + 1 < steps) {
            replay.gates[lane * p.z + head] = gates[lane];
        }
        tensor_graph_check(a, status);
        tensor_graph_check(b, status);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if constexpr (SimdScan) {
        static_assert(!Retained && !Tree);
        tensor_tiled_gdn_decode_scan(qkv, gates, delta, initial, memory, steps, head, simd, lane, status);
    } else if constexpr (Tree) {
        static_assert(Retained && Bf16 && Fp32);
        // Each row starts from its parent's FP32 state. Keep a single live
        // state on chains, and only save parent states when a sibling needs them.
        const bool chain =
            simd_all(lane >= steps || (tree[min(lane, steps - 1)].x & ((2u << lane) - 1u)) == ((2u << lane) - 1u));
        if (chain) {
            tensor_tiled_gdn_retained_chain(qkv,
                                            gates,
                                            delta,
                                            initial,
                                            memory,
                                            retained_keys,
                                            retained_values,
                                            retained_gates,
                                            p.xyz,
                                            head,
                                            simd,
                                            lane,
                                            steps,
                                            keep,
                                            status,
                                            pending_path,
                                            pending);
        } else {
            for (uint row = simd; row < 128; row += 16) {
                const uint offset = (head * 128 + row) * 32 + lane;
                float4 committed = initial[offset];
                tensor_tiled_gdn_fold_lane(committed,
                                           retained_keys,
                                           retained_values,
                                           retained_gates,
                                           p.xyz,
                                           head,
                                           row,
                                           lane,
                                           keep,
                                           pending_path,
                                           pending);
                memory[offset] = committed;
                if (!all(isfinite(committed))) {
                    atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
                }
                float4 path[Steps];
                for (uint step = 0; step < steps; ++step) {
                    float4 state = tree[step].z ? path[tree[step].y] : committed;
                    const auto key = reinterpret_cast<threadgroup const float4*>(qkv[step][1])[lane];
                    tensor_tiled_gdn_update_lane(state, key, qkv[step][2][row], gates[step]);
                    path[step] = state;
                    const auto query = reinterpret_cast<threadgroup const float4*>(qkv[step][0])[lane];
                    const float reduced = simd_sum(tensor_gdn_dot4(state, query));
                    if (!lane) {
                        delta[step][row] = Delta(bfloat(reduced));
                    }
                }
            }
        }
    } else if constexpr (Retained && Bf16 && Fp32) {
        tensor_tiled_gdn_retained_chain(qkv,
                                        gates,
                                        delta,
                                        initial,
                                        memory,
                                        retained_keys,
                                        retained_values,
                                        retained_gates,
                                        p.xyz,
                                        head,
                                        simd,
                                        lane,
                                        steps,
                                        keep,
                                        status,
                                        pending_path,
                                        pending);
    } else {
        const uint row = simd * 8 + lane / 4, component = lane % 4;
        constexpr uint stride = Bf16 ? 1 : 4;
        const uint lane_offset = Bf16 ? component * 8 : component;
        const uint offset = (head * 128 + row) * 32 + lane_offset;
        float4 state[8];
#pragma unroll
        for (uint i = 0; i < 8; ++i) {
            state[i] = initial[offset + i * stride];
        }
        if constexpr (Retained) {
            static_assert(Bf16 && Fp32);
            tensor_gdn_fold_tape(
                state, retained_keys, retained_values, retained_gates, p.x, p.z, head, row, lane_offset, keep);
#pragma unroll
            for (uint i = 0; i < 8; ++i) {
                memory[offset + i * stride] = state[i];
            }
        }
        bool valid = true;
#pragma unroll
        for (uint step = 0; step < steps; ++step) {
            const auto query = reinterpret_cast<threadgroup const float4*>(qkv[step][0]) + lane_offset;
            const auto prepared_key = reinterpret_cast<threadgroup const float4*>(qkv[step][1]) + lane_offset;
            float4 key[8];
#pragma unroll
            for (uint i = 0; i < 8; ++i) {
                key[i] = prepared_key[i * stride];
            }
            tensor_gdn_update_state<Bf16>(state, key, qkv[step][2][row], gates[step]);
            float result;
            if constexpr (Bf16) {
                float partial[8];
#pragma unroll
                for (uint i = 0; i < 8; ++i) {
                    valid &= all(isfinite(state[i]));
                    partial[i] = tensor_gdn_dot4(state[i], query[i]);
                }
                result = tensor_gdn_bf16_round(tensor_gdn_reduce_bf16_state_dot(partial));
            } else {
                float4 partial = 0.f;
#pragma unroll
                for (uint i = 0; i < 8; ++i) {
                    valid &= all(isfinite(state[i]));
                    partial = fma(state[i], query[i * stride], partial);
                }
                result = tensor_gdn_reduce_state_dot(partial) * 0x1.6a09e6p-4f;
            }
            if (component == 0) {
                delta[step][row] = result;
            }
        }
        if constexpr (!Retained) {
#pragma unroll
            for (uint i = 0; i < 8; ++i) {
                memory[offset + i * stride] = state[i];
            }
        }
        if (!valid) {
            atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd < steps) {
        const auto gate = rows[simd].z + head * 128;
        auto out = Table16 ? nullptr : rows[simd].output + head * 128;
        float squares = 0.f;
        for (uint i = 0; i < 4; ++i) {
            const uint d = Bf16 && !Fp32 ? lane * 4 + i : lane + i * 32;
            const float value = delta[simd][d];
            squares += Fp32 ? simd_sum(value * value) : value * value;
        }
        const float mean_eps = (Fp32 ? squares : simd_sum(squares)) / 128.f + 1e-6f;
        const float factor = Fp32 ? rsqrt(mean_eps) : Bf16 ? precise::rsqrt(mean_eps) : 1.f / sqrt(mean_eps);
        for (uint i = 0; i < 4; ++i) {
            const uint d = Bf16 && !Fp32 ? lane * 4 + i : lane + i * 32;
            const float weight = tensor_graph_bf16(norm, d), scaled = delta[simd][d] * factor;
            if constexpr (Fp32) {
                const float normalized = float(bfloat(scaled * weight));
                const float gated = float(bfloat(normalized * tensor_gate_sigmoid_fp32(float(bfloat(gate[d])))));
                if constexpr (Table16) {
                    delta[simd][d] = Delta(gated);
                } else {
                    out[d] = gated;
                }
            } else if constexpr (Bf16) {
                const float normalized = tensor_gdn_bf16_round(tensor_gdn_bf16_round(scaled) * weight);
                out[d] = tensor_gdn_bf16_round(normalized * tensor_gdn_precise_sigmoid(tensor_gdn_bf16_round(gate[d])));
            } else {
                out[d] = (scaled * weight) * tensor_graph_sigmoid(gate[d]);
            }
        }
    }
    if constexpr (Table16) {
        static_assert(Bf16 && Fp32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (plain) {
            device bfloat* output = table;
            for (uint i = simd * 32 + lane; i < steps * 128; i += 512) {
                output[(i / 128 * p.z + head) * 128 + i % 128] = bfloat(delta[i / 128][i % 128]);
            }
            return;
        }
        if (simd < 8) {
            for (uint span = 0; span < 2; ++span) {
                const uint col = span * 64 + 2 * lane;
                const bfloat a = simd < steps ? bfloat(delta[simd][col]) : bfloat(0);
                const bfloat b = simd < steps ? bfloat(delta[simd][col + 1]) : bfloat(0);
                gguf_sg::Table16::write(table, sums, p.z * 128, head * 2 + span, simd, lane, a, b);
            }
        }
    }
}

template <bool Bf16, uint FixedWidth = 0, bool Fp32 = false, class Decay = uchar>
kernel void
tensor_gdn_verify_packed(const device float* projected [[buffer(0)]], const device float* z [[buffer(1)]],
                         const device float* alpha [[buffer(2)]], const device float* beta [[buffer(3)]],
                         const device uchar* conv [[buffer(4)]], const device float* history [[buffer(5)]],
                         const device uchar* dt [[buffer(6)]], const device Decay* log_decay [[buffer(7)]],
                         const device uchar* norm [[buffer(8)]], device float4* banks [[buffer(9)]],
                         const device uint* active [[buffer(10)]], device atomic_uint* status [[buffer(11)]],
                         device float* out [[buffer(12)]], device float* keys [[buffer(13)]],
                         device float* values [[buffer(14)]], device float2* replay_gates [[buffer(15)]],
                         constant uint4& p [[buffer(16)]], uint head [[threadgroup_position_in_grid]],
                         uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint max_steps = FixedWidth ? FixedWidth : 9;
    const uint steps = FixedWidth ? FixedWidth : p.w;
    const uint channels = (2 * p.x + p.z) * 128, stride = p.z * 128;
    TensorGdnRow rows[max_steps];
    for (uint t = 0; t < steps; ++t) {
        rows[t] = {projected + t * channels, z + t * stride, alpha + t * p.z, beta + t * p.z, out + t * stride};
    }
    alignas(16) threadgroup float qkv[max_steps][3][128];
    threadgroup float delta[max_steps][128];
    threadgroup float2 gates[max_steps];
    const uint bank = active[head], bank_size = p.z * 128 * 32;
    tensor_gdn_verify<max_steps, Bf16, Fp32, false, false, false, is_same_v<Decay, float>>(rows,
                                                                                           conv,
                                                                                           history,
                                                                                           dt,
                                                                                           log_decay,
                                                                                           norm,
                                                                                           banks + bank * bank_size,
                                                                                           banks +
                                                                                               (bank ^ 1) * bank_size,
                                                                                           status,
                                                                                           p,
                                                                                           head,
                                                                                           simd,
                                                                                           lane,
                                                                                           qkv,
                                                                                           delta,
                                                                                           gates,
                                                                                           {keys, values, replay_gates},
                                                                                           steps);
}

template [[host_name("tensor_gdn_verify_packed_bf16")]]
kernel void
tensor_gdn_verify_packed<true>(const device float*, const device float*, const device float*, const device float*,
                               const device uchar*, const device float*, const device uchar*, const device uchar*,
                               const device uchar*, device float4*, const device uint*, device atomic_uint*,
                               device float*, device float*, device float*, device float2*, constant uint4&, uint, uint,
                               uint);
template [[host_name("tensor_gdn_verify_packed_f32")]]
kernel void
tensor_gdn_verify_packed<false>(const device float*, const device float*, const device float*, const device float*,
                                const device uchar*, const device float*, const device uchar*, const device uchar*,
                                const device uchar*, device float4*, const device uint*, device atomic_uint*,
                                device float*, device float*, device float*, device float2*, constant uint4&, uint,
                                uint, uint);
template [[host_name("tensor_gdn_verify_four_bf16")]]
kernel void
tensor_gdn_verify_packed<true, 4>(const device float*, const device float*, const device float*, const device float*,
                                  const device uchar*, const device float*, const device uchar*, const device uchar*,
                                  const device uchar*, device float4*, const device uint*, device atomic_uint*,
                                  device float*, device float*, device float*, device float2*, constant uint4&, uint,
                                  uint, uint);

template [[host_name("tensor_gdn_verify_packed_fp32_norm")]]
kernel void
tensor_gdn_verify_packed<true, 0, true>(const device float*, const device float*, const device float*,
                                        const device float*, const device uchar*, const device float*,
                                        const device uchar*, const device uchar*, const device uchar*, device float4*,
                                        const device uint*, device atomic_uint*, device float*, device float*,
                                        device float*, device float2*, constant uint4&, uint, uint, uint);

template [[host_name("tensor_tiled_gdn_verify_packed")]]
kernel void
tensor_gdn_verify_packed<true, 0, true, float>(const device float*, const device float*, const device float*,
                                               const device float*, const device uchar*, const device float*,
                                               const device uchar*, const device float*, const device uchar*,
                                               device float4*, const device uint*, device atomic_uint*, device float*,
                                               device float*, device float*, device float2*, constant uint4&, uint,
                                               uint, uint);

kernel void
tensor_gdn_verify_four_retained(const device float* projected [[buffer(0)]], const device float* z [[buffer(1)]],
                                const device float* alpha [[buffer(2)]], const device float* beta [[buffer(3)]],
                                const device uchar* conv [[buffer(4)]], const device float* history [[buffer(5)]],
                                const device uchar* dt [[buffer(6)]], const device uchar* log_decay [[buffer(7)]],
                                const device uchar* norm [[buffer(8)]], device float4* banks [[buffer(9)]],
                                const device uint* active [[buffer(10)]], device atomic_uint* status [[buffer(11)]],
                                device float* out [[buffer(12)]], device float* keys [[buffer(13)]],
                                device float* values [[buffer(14)]], device float2* gates [[buffer(15)]],
                                const device float* retained_keys [[buffer(16)]],
                                const device float* retained_values [[buffer(17)]],
                                const device float2* retained_gates [[buffer(18)]],
                                const device uint& retained [[buffer(19)]], constant uint4& p [[buffer(20)]],
                                uint head [[threadgroup_position_in_grid]],
                                uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint rows = 4;
    const uint channels = (2 * p.x + p.z) * 128, stride = p.z * 128;
    TensorGdnRow inputs[rows];
    for (uint t = 0; t < rows; ++t) {
        inputs[t] = {projected + t * channels, z + t * stride, alpha + t * p.z, beta + t * p.z, out + t * stride};
    }
    alignas(16) threadgroup float qkv[rows][3][128];
    threadgroup float delta[rows][128];
    threadgroup float2 coefficients[rows];
    auto memory = banks + active[head] * p.z * 128 * 32;
    tensor_gdn_verify<rows, true, true, true>(inputs,
                                              conv,
                                              history,
                                              dt,
                                              log_decay,
                                              norm,
                                              memory,
                                              memory,
                                              status,
                                              p,
                                              head,
                                              simd,
                                              lane,
                                              qkv,
                                              delta,
                                              coefficients,
                                              {keys, values, gates},
                                              rows,
                                              retained_keys,
                                              retained_values,
                                              retained_gates,
                                              min(retained, rows));
}

template <bool Retained, bool Tree, class Input, uint rows = 8>
kernel void
tensor_gdn_verify_short_table16(const device Input* projected [[buffer(0)]], const device Input* z [[buffer(1)]],
                                const device Input* alpha [[buffer(2)]], const device Input* beta [[buffer(3)]],
                                const device uchar* conv [[buffer(4)]], const device float* history [[buffer(5)]],
                                const device uchar* dt [[buffer(6)]], const device float* decay [[buffer(7)]],
                                const device uchar* norm [[buffer(8)]], device float4* banks [[buffer(9)]],
                                const device uint* active [[buffer(10)]], device atomic_uint* status [[buffer(11)]],
                                device bfloat* table [[buffer(12)]], device float* sums [[buffer(13)]],
                                device float* keys [[buffer(14)]], device float* values [[buffer(15)]],
                                device float2* gates [[buffer(16)]], const device float* kept_keys [[buffer(17)]],
                                const device float* kept_values [[buffer(18)]],
                                const device float2* kept_gates [[buffer(19)]], const device uint* keep [[buffer(20)]],
                                const device uint4* tree [[buffer(21)]], constant uint4& p [[buffer(22)]],
                                constant uint& plain [[buffer(23)]], uint head [[threadgroup_position_in_grid]],
                                uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    // Recurrent results and gated outputs are already rounded to BF16.
    // Compact the wide scratch to stay below 32 KiB per threadgroup.
    using Scratch = metal::conditional_t<rows == 16, bfloat, float>;
    const uint channels = (2 * p.x + p.z) * 128, stride = p.z * 128;
    TensorGdnProjectedRow<Input> inputs[rows];
    for (uint t = 0; t < p.w; ++t) {
        if constexpr (is_same_v<Input, bfloat>) {
            const auto row = projected + ulong(t) * ((channels + stride + 2 * p.z + 255u) & ~255u);
            inputs[t] = {row, row + channels, row + channels + stride + p.z, row + channels + stride, nullptr};
        } else {
            inputs[t] = {projected + t * channels, z + t * stride, alpha + t * p.z, beta + t * p.z, nullptr};
        }
    }
    alignas(16) threadgroup float qkv[rows][3][128];
    threadgroup Scratch delta[rows][128];
    threadgroup float2 coefficients[rows];
    const uint bank = active[head], bank_size = p.z * 128 * 32;
    auto memory = banks + bank * bank_size;
    auto destination = Retained ? memory : banks + (bank ^ 1) * bank_size;
    tensor_gdn_verify<rows, true, true, Retained, true, Tree, !Retained>(inputs,
                                                                         conv,
                                                                         history,
                                                                         dt,
                                                                         decay,
                                                                         norm,
                                                                         memory,
                                                                         destination,
                                                                         status,
                                                                         p,
                                                                         head,
                                                                         simd,
                                                                         lane,
                                                                         qkv,
                                                                         delta,
                                                                         coefficients,
                                                                         {keys, values, gates},
                                                                         p.w,
                                                                         kept_keys,
                                                                         kept_values,
                                                                         kept_gates,
                                                                         Retained ? min(*keep, Tree ? 16u : rows) : 0,
                                                                         table,
                                                                         sums,
                                                                         tree,
                                                                         plain != 0);
}

#define TENSOR_GDN_TABLE16_SIGNATURE(Input)                                                                            \
    (const device Input*,                                                                                              \
     const device Input*,                                                                                              \
     const device Input*,                                                                                              \
     const device Input*,                                                                                              \
     const device uchar*,                                                                                              \
     const device float*,                                                                                              \
     const device uchar*,                                                                                              \
     const device float*,                                                                                              \
     const device uchar*,                                                                                              \
     device float4*,                                                                                                   \
     const device uint*,                                                                                               \
     device atomic_uint*,                                                                                              \
     device bfloat*,                                                                                                   \
     device float*,                                                                                                    \
     device float*,                                                                                                    \
     device float*,                                                                                                    \
     device float2*,                                                                                                   \
     const device float*,                                                                                              \
     const device float*,                                                                                              \
     const device float2*,                                                                                             \
     const device uint*,                                                                                               \
     const device uint4*,                                                                                              \
     constant uint4&,                                                                                                  \
     constant uint&,                                                                                                   \
     uint,                                                                                                             \
     uint,                                                                                                             \
     uint)
template [[host_name("tensor_gdn_verify_short_table16")]]
kernel void tensor_gdn_verify_short_table16<false, false, float> TENSOR_GDN_TABLE16_SIGNATURE(float);
template [[host_name("tensor_gdn_verify_short_retained_table16")]]
kernel void tensor_gdn_verify_short_table16<true, false, float> TENSOR_GDN_TABLE16_SIGNATURE(float);
template [[host_name("tensor_gdn_verify_tree_table16")]]
kernel void tensor_gdn_verify_short_table16<true, true, float> TENSOR_GDN_TABLE16_SIGNATURE(float);
template [[host_name("tensor_gdn_verify_short_table16_bf16")]]
kernel void tensor_gdn_verify_short_table16<false, false, bfloat>
    TENSOR_GDN_TABLE16_SIGNATURE(bfloat);
template [[host_name("tensor_gdn_verify_short_retained_table16_bf16")]]
kernel void tensor_gdn_verify_short_table16<true, false, bfloat>
    TENSOR_GDN_TABLE16_SIGNATURE(bfloat);
template [[host_name("tensor_gdn_verify_tree_table16_bf16")]]
kernel void tensor_gdn_verify_short_table16<true, true, bfloat>
    TENSOR_GDN_TABLE16_SIGNATURE(bfloat);
template [[host_name("tensor_gdn_verify_tree_table16_r16_bf16")]]
kernel void tensor_gdn_verify_short_table16<true, true, bfloat, 16>
    TENSOR_GDN_TABLE16_SIGNATURE(bfloat);
#undef TENSOR_GDN_TABLE16_SIGNATURE

template <uint Rows>
kernel void
tensor_gdn_tree_tape(const device bfloat* projected [[buffer(0)]], const device uchar* conv [[buffer(1)]],
                     const device float* history [[buffer(2)]], const device uchar* dt [[buffer(3)]],
                     const device float* decay [[buffer(4)]], const device uchar* norm [[buffer(5)]],
                     device float4* banks [[buffer(6)]], const device uint* active [[buffer(7)]],
                     device atomic_uint* status [[buffer(8)]], device bfloat* output [[buffer(9)]],
                     device float* storage [[buffer(10)]], const device uint& decision [[buffer(11)]],
                     const device uint4* tree [[buffer(12)]], constant uint4& p [[buffer(13)]],
                     uint head [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
    const uint path = decision & 65535u, bank = decision >> 31;
    const auto prev = tensor_gdn_tree_slot(storage, p.x, p.z, bank);
    const auto next = tensor_gdn_tree_slot(storage, p.x, p.z, bank ^ 1);
    const uint channels = (2 * p.x + p.z) * 128, stride = p.z * 128;
    // All heads sharing Q/K must read the same history. Keep the history
    // local to each group while the designated writer saves the next carry.
    TensorGdnProjectedRow<bfloat> inputs[Rows];
    for (uint t = 0; t < p.w; ++t) {
        const auto row = projected + ulong(t) * ((channels + stride + 2 * p.z + 255u) & ~255u);
        inputs[t] = {row, row + channels, row + channels + stride + p.z, row + channels + stride, nullptr};
    }
    using Scratch = metal::conditional_t<Rows == 16, bfloat, float>;
    alignas(16) threadgroup float qkv[Rows][3][128];
    threadgroup Scratch delta[Rows][128];
    threadgroup float2 gates[Rows];
    auto memory = banks + active[head] * p.z * 128 * 32;
    // Only the narrow specialization has room to stage the preceding path.
    threadgroup TensorGdnPending pending[Rows == 8 ? 16 : 1];
    tensor_gdn_verify<Rows, true, true, true, true, true>(inputs,
                                                          conv,
                                                          history,
                                                          dt,
                                                          decay,
                                                          norm,
                                                          memory,
                                                          memory,
                                                          status,
                                                          p,
                                                          head,
                                                          simd,
                                                          lane,
                                                          qkv,
                                                          delta,
                                                          gates,
                                                          next.replay,
                                                          p.w,
                                                          prev.replay.keys,
                                                          prev.replay.values,
                                                          prev.replay.gates,
                                                          popcount(path),
                                                          output,
                                                          nullptr,
                                                          tree,
                                                          true,
                                                          path,
                                                          next.inputs,
                                                          prev,
                                                          next.history,
                                                          Rows == 8 ? pending : nullptr);
}

#define TENSOR_GDN_TREE_TAPE_SIGNATURE                                                                                 \
    (const device bfloat*,                                                                                             \
     const device uchar*,                                                                                              \
     const device float*,                                                                                              \
     const device uchar*,                                                                                              \
     const device float*,                                                                                              \
     const device uchar*,                                                                                              \
     device float4*,                                                                                                   \
     const device uint*,                                                                                               \
     device atomic_uint*,                                                                                              \
     device bfloat*,                                                                                                   \
     device float*,                                                                                                    \
     const device uint&,                                                                                               \
     const device uint4*,                                                                                              \
     constant uint4&,                                                                                                  \
     uint,                                                                                                             \
     uint,                                                                                                             \
     uint)
template [[host_name("tensor_gdn_tree_tape_8")]]
kernel void tensor_gdn_tree_tape<8>
    TENSOR_GDN_TREE_TAPE_SIGNATURE;
template [[host_name("tensor_gdn_tree_tape_16")]]
kernel void tensor_gdn_tree_tape<16>
    TENSOR_GDN_TREE_TAPE_SIGNATURE;
#undef TENSOR_GDN_TREE_TAPE_SIGNATURE

kernel void
tensor_gdn_materialize_tree(device float* storage [[buffer(0)]], const device uint& decision [[buffer(1)]],
                            device float* history [[buffer(2)]], device float4* banks [[buffer(3)]],
                            const device uint* active [[buffer(4)]], device atomic_uint* status [[buffer(5)]],
                            constant uint3& p [[buffer(6)]], uint head [[threadgroup_position_in_grid]],
                            uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint path = decision & 65535u;
    if (!path) {
        return;
    }
    const auto slot = tensor_gdn_tree_slot(storage, p.x, p.z, decision >> 31);
    const uint channels = (2 * p.x + p.z) * 128;
    for (uint d = head * 512 + sg * 32 + lane; d < channels; d += p.z * 512) {
        const float3 carry = tensor_gdn_tree_history(slot, path, channels, d);
        for (uint t = 0; t < 3; ++t) {
            history[3 * d + t] = carry[t];
        }
    }
    auto memory = banks + (active[head] * p.z + head) * 128 * 32;
    for (uint row = sg; row < 128; row += 16) {
        const uint offset = row * 32 + lane;
        float4 state = memory[offset];
        tensor_tiled_gdn_fold_lane(
            state, slot.replay.keys, slot.replay.values, slot.replay.gates, p, head, row, lane, popcount(path), path);
        if (!all(isfinite(state))) {
            atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
        }
        memory[offset] = state;
    }
}

kernel void tensor_gdn_verify_pair_f32(
    const device float* qkv0 [[buffer(0)]], const device float* z0 [[buffer(1)]], const device float* a0 [[buffer(2)]],
    const device float* b0 [[buffer(3)]], device float* y0 [[buffer(4)]], const device float* qkv1 [[buffer(5)]],
    const device float* z1 [[buffer(6)]], const device float* a1 [[buffer(7)]], const device float* b1 [[buffer(8)]],
    device float* y1 [[buffer(9)]], const device uchar* conv [[buffer(10)]], const device float* history [[buffer(11)]],
    const device uchar* dt [[buffer(12)]], const device uchar* log_decay [[buffer(13)]],
    const device uchar* norm [[buffer(14)]], device float4* banks [[buffer(15)]],
    const device uint* active [[buffer(16)]], device atomic_uint* status [[buffer(17)]],
    device float* keys [[buffer(18)]], device float* values [[buffer(19)]], device float2* replay_gates [[buffer(20)]],
    constant uint4& p [[buffer(21)]], uint head [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float qkv[2][3][128];
    threadgroup float delta[2][128];
    threadgroup float2 gates[2];
    const TensorGdnRow rows[]{{qkv0, z0, a0, b0, y0}, {qkv1, z1, a1, b1, y1}};
    const uint bank = active[head], bank_size = p.z * 128 * 32;
    if (p.w) {
        tensor_gdn_verify<2, true>(rows,
                                   conv,
                                   history,
                                   dt,
                                   log_decay,
                                   norm,
                                   banks + bank * bank_size,
                                   banks + (bank ^ 1) * bank_size,
                                   status,
                                   p,
                                   head,
                                   simd,
                                   lane,
                                   qkv,
                                   delta,
                                   gates,
                                   {keys, values, replay_gates});
    } else {
        tensor_gdn_verify<2>(rows,
                             conv,
                             history,
                             dt,
                             log_decay,
                             norm,
                             banks + bank * bank_size,
                             banks + (bank ^ 1) * bank_size,
                             status,
                             p,
                             head,
                             simd,
                             lane,
                             qkv,
                             delta,
                             gates,
                             {keys, values, replay_gates});
    }
}

kernel void
tensor_gdn_verify_three_f32(const device float* projected [[buffer(0)]], const device float* z [[buffer(1)]],
                            const device float* alpha [[buffer(2)]], const device float* beta [[buffer(3)]],
                            const device uchar* conv [[buffer(4)]], const device float* history [[buffer(5)]],
                            const device uchar* dt [[buffer(6)]], const device uchar* log_decay [[buffer(7)]],
                            const device uchar* norm [[buffer(8)]], device float4* banks [[buffer(9)]],
                            const device uint* active [[buffer(10)]], device atomic_uint* status [[buffer(11)]],
                            device float* out [[buffer(12)]], device float* keys_out [[buffer(13)]],
                            device float* v_out [[buffer(14)]], device float2* gates_out [[buffer(15)]],
                            constant uint4& p [[buffer(16)]], uint head [[threadgroup_position_in_grid]],
                            uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint stride = (2 * p.x + p.z) * 128, values = p.z * 128;
    const TensorGdnRow rows[]{
        {projected, z, alpha, beta, out},
        {projected + stride, z + values, alpha + p.z, beta + p.z, out + values},
        {projected + 2 * stride, z + 2 * values, alpha + 2 * p.z, beta + 2 * p.z, out + 2 * values}};
    alignas(16) threadgroup float qkv[3][3][128];
    threadgroup float delta[3][128];
    threadgroup float2 gates[3];
    const uint bank = active[head], bank_size = p.z * 128 * 32;
    if (p.w) {
        tensor_gdn_verify<3, true>(rows,
                                   conv,
                                   history,
                                   dt,
                                   log_decay,
                                   norm,
                                   banks + bank * bank_size,
                                   banks + (bank ^ 1) * bank_size,
                                   status,
                                   p,
                                   head,
                                   simd,
                                   lane,
                                   qkv,
                                   delta,
                                   gates,
                                   {keys_out, v_out, gates_out});
    } else {
        tensor_gdn_verify<3>(rows,
                             conv,
                             history,
                             dt,
                             log_decay,
                             norm,
                             banks + bank * bank_size,
                             banks + (bank ^ 1) * bank_size,
                             status,
                             p,
                             head,
                             simd,
                             lane,
                             qkv,
                             delta,
                             gates,
                             {keys_out, v_out, gates_out});
    }
}

template <bool Bf16, bool Fp32 = false, class Decay = uchar, bool SimdScan = false>
kernel void
tensor_gdn_decode_row(const device float* projected [[buffer(0)]], const device float* z [[buffer(1)]],
                      const device float* alpha [[buffer(2)]], const device float* beta [[buffer(3)]],
                      const device uchar* conv [[buffer(4)]], const device float* history [[buffer(5)]],
                      const device uchar* dt [[buffer(6)]], const device Decay* decay [[buffer(7)]],
                      const device uchar* norm [[buffer(8)]], device float4* banks [[buffer(9)]],
                      const device uint* active [[buffer(10)]], device atomic_uint* status [[buffer(11)]],
                      device float* out [[buffer(12)]], constant uint4& p [[buffer(13)]],
                      uint head [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    const TensorGdnRow rows[]{{projected, z, alpha, beta, out}};
    alignas(16) threadgroup float qkv[1][3][128];
    threadgroup float delta[1][128];
    threadgroup float2 gates[1];
    auto memory = banks + active[head] * p.z * 128 * 32;
    tensor_gdn_verify<1, Bf16, Fp32, false, false, false, SimdScan>(rows,
                                                                    conv,
                                                                    history,
                                                                    dt,
                                                                    decay,
                                                                    norm,
                                                                    memory,
                                                                    memory,
                                                                    status,
                                                                    p,
                                                                    head,
                                                                    simd,
                                                                    lane,
                                                                    qkv,
                                                                    delta,
                                                                    gates,
                                                                    {nullptr, nullptr, nullptr});
}

template [[host_name("tensor_gdn_decode_bf16")]]
kernel void
tensor_gdn_decode_row<true>(const device float*, const device float*, const device float*, const device float*,
                            const device uchar*, const device float*, const device uchar*, const device uchar*,
                            const device uchar*, device float4*, const device uint*, device atomic_uint*, device float*,
                            constant uint4&, uint, uint, uint);
template [[host_name("tensor_gdn_decode_f32")]]
kernel void
tensor_gdn_decode_row<false>(const device float*, const device float*, const device float*, const device float*,
                             const device uchar*, const device float*, const device uchar*, const device uchar*,
                             const device uchar*, device float4*, const device uint*, device atomic_uint*,
                             device float*, constant uint4&, uint, uint, uint);

template [[host_name("tensor_gdn_decode_fp32_norm")]]
kernel void
tensor_gdn_decode_row<true, true>(const device float*, const device float*, const device float*, const device float*,
                                  const device uchar*, const device float*, const device uchar*, const device uchar*,
                                  const device uchar*, device float4*, const device uint*, device atomic_uint*,
                                  device float*, constant uint4&, uint, uint, uint);

template [[host_name("tensor_tiled_gdn_decode")]]
kernel void tensor_gdn_decode_row<true, true, float>(const device float*, const device float*, const device float*,
                                                     const device float*, const device uchar*, const device float*,
                                                     const device uchar*, const device float*, const device uchar*,
                                                     device float4*, const device uint*, device atomic_uint*,
                                                     device float*, constant uint4&, uint, uint, uint);
template [[host_name("tensor_tiled_gdn_decode_simd")]]
kernel void
tensor_gdn_decode_row<true, true, float, true>(const device float*, const device float*, const device float*,
                                               const device float*, const device uchar*, const device float*,
                                               const device uchar*, const device float*, const device uchar*,
                                               device float4*, const device uint*, device atomic_uint*, device float*,
                                               constant uint4&, uint, uint, uint);

template <bool Bf16>
kernel void tensor_gdn_commit_history_row(const device float* qkv [[buffer(0)]], device float* history [[buffer(1)]],
                                          constant uint& channels [[buffer(2)]], uint col [[thread_position_in_grid]]) {
    if (col < channels) {
        auto h = history + 3 * col;
        h[0] = h[1];
        h[1] = h[2];
        h[2] = Bf16 ? tensor_gdn_bf16_round(qkv[col]) : qkv[col];
    }
}

template [[host_name("tensor_gdn_commit_history_bf16")]]
kernel void tensor_gdn_commit_history_row<true>(const device float*, device float*, constant uint&, uint);
template [[host_name("tensor_gdn_commit_history_f32")]]
kernel void tensor_gdn_commit_history_row<false>(const device float*, device float*, constant uint&, uint);

template <bool Bf16>
inline void
tensor_gdn_commit_partial(const device float4* keys, const device float* values, const device float2* gates,
                          device float4* memory, device atomic_uint* status, uint4 p, uint head, uint tid, uint keep) {
    constexpr uint stride = Bf16 ? 1 : 4;
    const uint row = tid / 4, component = tid % 4;
    const uint lane_offset = Bf16 ? component * 8 : component;
    const uint vector_row = head * 128 + row;
    memory += vector_row * 32 + lane_offset;
    const uint key_head = head / (p.y / p.x);
    float4 state[8];
#pragma unroll
    for (uint i = 0; i < 8; ++i) {
        state[i] = memory[i * stride];
    }
    for (uint step = 0; step < keep; ++step) {
        const auto prepared = keys + (step * p.x + key_head) * 32 + lane_offset;
        float4 key[8];
#pragma unroll
        for (uint i = 0; i < 8; ++i) {
            key[i] = prepared[i * stride];
        }
        tensor_gdn_update_state<Bf16>(state, key, values[step * p.y * 128 + vector_row], gates[step * p.y + head]);
    }
    bool valid = true;
#pragma unroll
    for (uint i = 0; i < 8; ++i) {
        valid &= all(isfinite(state[i]));
        memory[i * stride] = state[i];
    }
    if (!valid) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
    }
}

// A threadgroup owns both the recurrent state and the bank selector of one head.
kernel void tensor_gdn_commit_f32(const device float* qkv0 [[buffer(0)]], const device float* qkv1 [[buffer(1)]],
                                  const device float* qkv2 [[buffer(2)]], const device float4* keys [[buffer(3)]],
                                  const device float* values [[buffer(4)]], const device float2* gates [[buffer(5)]],
                                  device float* history [[buffer(6)]], device float4* banks [[buffer(7)]],
                                  device uint* active [[buffer(8)]], const device uint& decision [[buffer(9)]],
                                  device atomic_uint* status [[buffer(10)]], constant uint4& p [[buffer(11)]],
                                  constant uint& bf16 [[buffer(12)]], uint head [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
    const uint keep = min(decision + p.w, p.z);
    if (!keep) {
        return;
    }
    if (keep == p.z) {
        if (tid == 0) {
            active[head] ^= 1;
        }
    } else {
        const uint bank_size = p.y * 128 * 32;
        auto memory = banks + active[head] * bank_size;
        if (bf16) {
            tensor_gdn_commit_partial<true>(keys, values, gates, memory, status, p, head, tid, keep);
        } else {
            tensor_gdn_commit_partial<false>(keys, values, gates, memory, status, p, head, tid, keep);
        }
    }

    const uint channels = (2 * p.x + p.y) * 128;
    const device float* projected[]{qkv0, qkv1, qkv2};
    for (uint col = head * 256 + tid; tid < 256 && col < channels; col += p.y * 256) {
        auto h = history + col * 3;
        for (uint tap = 0; tap < 3; ++tap) {
            const uint source = keep + tap;
            const float value = source < 3 ? h[source] : projected[source - 3][col];
            h[tap] = bf16 ? tensor_gdn_bf16_round(value) : value;
        }
    }
}

template <bool Bf16, class Input, bool SimdScan = false>
kernel void
tensor_gdn_commit_packed(const device Input* qkv [[buffer(0)]], const device float4* keys [[buffer(1)]],
                         const device float* values [[buffer(2)]], const device float2* gates [[buffer(3)]],
                         device float* history [[buffer(4)]], device float4* banks [[buffer(5)]],
                         device uint* active [[buffer(6)]], const device uint& decision [[buffer(7)]],
                         device atomic_uint* status [[buffer(8)]], constant uint4& p [[buffer(9)]],
                         uint head [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
    const uint keep = min(decision + p.w, p.z);
    if (!keep) {
        return;
    }
    if (keep == p.z) {
        if (tid == 0) {
            active[head] ^= 1;
        }
    } else {
        auto memory = banks + active[head] * p.y * 128 * 32;
        if constexpr (SimdScan) {
            bool valid = true;
            for (uint row = simd; row < 128; row += 16) {
                auto address = memory + (head * 128 + row) * 32 + lane;
                float4 state = *address;
                tensor_tiled_gdn_fold_lane(state,
                                           reinterpret_cast<const device float*>(keys),
                                           values,
                                           gates,
                                           uint3(p.x, p.y / p.x, p.y),
                                           head,
                                           row,
                                           lane,
                                           keep);
                valid &= all(isfinite(state));
                *address = state;
            }
            if (!valid) {
                atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
            }
        } else {
            tensor_gdn_commit_partial<Bf16>(keys, values, gates, memory, status, p, head, tid, keep);
        }
    }
    const uint channels = (2 * p.x + p.y) * 128;
    const uint row_stride = is_same_v<Input, bfloat> ? ((channels + p.y * 130 + 255u) & ~255u) : channels;
    for (uint col = head * 256 + tid; tid < 256 && col < channels; col += p.y * 256) {
        auto h = history + col * 3;
        for (uint tap = 0; tap < 3; ++tap) {
            const uint source = keep + tap;
            const float value = source < 3 ? h[source] : float(qkv[(source - 3) * row_stride + col]);
            h[tap] = Bf16 ? tensor_gdn_bf16_round(value) : value;
        }
    }
}

template [[host_name("tensor_gdn_commit_packed_bf16")]]
kernel void
tensor_gdn_commit_packed<true, float>(const device float*, const device float4*, const device float*,
                                      const device float2*, device float*, device float4*, device uint*,
                                      const device uint&, device atomic_uint*, constant uint4&, uint, uint, uint, uint);
template [[host_name("tensor_gdn_commit_packed_f32")]]
kernel void tensor_gdn_commit_packed<false, float>(const device float*, const device float4*, const device float*,
                                                   const device float2*, device float*, device float4*, device uint*,
                                                   const device uint&, device atomic_uint*, constant uint4&, uint, uint,
                                                   uint, uint);

template [[host_name("tensor_gdn_commit_fused_bf16")]]
kernel void tensor_gdn_commit_packed<true, bfloat, true>(const device bfloat*, const device float4*,
                                                         const device float*, const device float2*, device float*,
                                                         device float4*, device uint*, const device uint&,
                                                         device atomic_uint*, constant uint4&, uint, uint, uint, uint);
template [[host_name("tensor_tiled_gdn_commit_packed")]]
kernel void tensor_gdn_commit_packed<true, float, true>(const device float*, const device float4*, const device float*,
                                                        const device float2*, device float*, device float4*,
                                                        device uint*, const device uint&, device atomic_uint*,
                                                        constant uint4&, uint, uint, uint, uint);

template <class Input>
kernel void
tensor_gdn_publish_retained(const device Input* qkv [[buffer(0)]], const device float* keys [[buffer(1)]],
                            const device float* values [[buffer(2)]], const device float2* gates [[buffer(3)]],
                            device float* history [[buffer(4)]], device float* retained_keys [[buffer(5)]],
                            device float* retained_values [[buffer(6)]], device float2* retained_gates [[buffer(7)]],
                            device uint& retained [[buffer(8)]], const device uint& committed [[buffer(9)]],
                            const device uint* path [[buffer(10)]], constant uint4& p [[buffer(11)]],
                            uint2 i [[thread_position_in_grid]]) {
    const uint row_stride = is_same_v<Input, bfloat> ? ((p.x + p.y + 2 * (p.y / 128) + 255u) & ~255u) : p.x;
    const uint keep = min(committed, p.z);
    if (all(i == 0)) {
        retained = keep;
    }
    if (i.y < keep) {
        const uint row = p.w ? path[i.y] : i.y;
        const uint keys_width = (p.x - p.y) / 2;
        if (i.x < keys_width) {
            retained_keys[i.y * keys_width + i.x] = keys[row * keys_width + i.x];
        }
        if (i.x < p.y) {
            retained_values[i.y * p.y + i.x] = values[row * p.y + i.x];
        }
        const uint heads = p.y / 128;
        if (i.x < heads) {
            retained_gates[i.y * heads + i.x] = gates[row * heads + i.x];
        }
    }
    if (i.y == 0 && i.x < p.x) {
        const auto h = history + 3 * i.x;
        for (uint tap = 0; tap < 3; ++tap) {
            const uint source = keep + tap;
            const float x =
                source < 3 ? h[source] : float(qkv[ulong(p.w ? path[source - 3] : source - 3) * row_stride + i.x]);
            h[tap] = tensor_gdn_bf16_round(x);
        }
    }
}

#define TENSOR_GDN_RETAINED_SIGNATURE(Input)                                                                           \
    (const device Input*,                                                                                              \
     const device float*,                                                                                              \
     const device float*,                                                                                              \
     const device float2*,                                                                                             \
     device float*,                                                                                                    \
     device float*,                                                                                                    \
     device float*,                                                                                                    \
     device float2*,                                                                                                   \
     device uint&,                                                                                                     \
     const device uint&,                                                                                               \
     const device uint*,                                                                                               \
     constant uint4&,                                                                                                  \
     uint2)
template [[host_name("tensor_gdn_publish_retained")]]
kernel void tensor_gdn_publish_retained<float> TENSOR_GDN_RETAINED_SIGNATURE(float);
template [[host_name("tensor_gdn_publish_retained_bf16")]]
kernel void tensor_gdn_publish_retained<bfloat>
    TENSOR_GDN_RETAINED_SIGNATURE(bfloat);
#undef TENSOR_GDN_RETAINED_SIGNATURE

kernel void
tensor_gdn_fold_retained(const device float* keys [[buffer(0)]], const device float* values [[buffer(1)]],
                         const device float2* gates [[buffer(2)]], device float4* banks [[buffer(3)]],
                         const device uint* active [[buffer(4)]], const device uint& retained [[buffer(5)]],
                         device atomic_uint* status [[buffer(6)]], constant uint3& p [[buffer(7)]],
                         uint head [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint keep = min(retained, p.z);
    if (keep == 0) {
        return;
    }
    bool valid = true;
    const uint row = tid / 4, offset = (tid % 4) * 8;
    auto memory = banks + ((active[head] * p.y + head) * 128 + row) * 32 + offset;
    float4 state[8];
    for (uint i = 0; i < 8; ++i) {
        state[i] = memory[i];
    }
    tensor_gdn_fold_tape(state, keys, values, gates, p.x, p.y, head, row, offset, keep);
    for (uint i = 0; i < 8; ++i) {
        valid &= all(isfinite(state[i]));
        memory[i] = state[i];
    }
    if (!valid) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
    }
}


kernel void
tensor_tiled_gdn_fold_retained(const device float* keys [[buffer(0)]], const device float* values [[buffer(1)]],
                               const device float2* gates [[buffer(2)]], device float4* banks [[buffer(3)]],
                               const device uint* active [[buffer(4)]], const device uint& retained [[buffer(5)]],
                               device atomic_uint* status [[buffer(6)]], constant uint3& p [[buffer(7)]],
                               uint head [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    const uint keep = min(retained, p.z);
    if (!keep) {
        return;
    }
    auto memory = banks + (active[head] * p.y + head) * 128 * 32;
    const uint3 heads(p.x, p.y / p.x, p.y);
    for (uint row = sg; row < 128; row += 16) {
        const uint offset = row * 32 + lane;
        float4 state = memory[offset];
        tensor_tiled_gdn_fold_lane(state, keys, values, gates, heads, head, row, lane, keep);
        if (!all(isfinite(state))) {
            atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
        }
        memory[offset] = state;
    }
}

// A SIMD lane owns two adjacent columns of an 8×8 accumulator.
inline uint2 tensor_mma_result_coordinates(uint lane) {
    return uint2(((lane / 4) & 2) * 2 + (lane % 2) * 2, ((lane / 4) & 4) + (lane / 2) % 4);
}

#include "tensor_causal_gqa.metal"

struct TensorBf16ExpertParams {
    uint rows, columns, slots, experts;
    uint separate_inputs, blocked, aligned_weight, reserved;
};

struct TensorAffineParams {
    uint rows, columns, group_size, tokens, slots, experts, per_slot_input, format, routed, scaled_silu;
};

struct __attribute__((packed)) TensorAffineWord {
    uint value;
};

inline float tensor_affine_coefficient(const device uchar* data, ulong index, uint format) {
    if (format == 0) {
        return tensor_graph_bf16(data, index);
    }
    if (format == 1) {
        return float(as_type<half>(ushort(data[2 * index] | (uint(data[2 * index + 1]) << 8))));
    }
    return as_type<float>(reinterpret_cast<const device TensorAffineWord*>(data)[index].value);
}

inline float tensor_affine_row_value(const device uchar* codes, const device uchar* scales, const device uchar* biases,
                                     uint row, uint column, uint4 shape, uint format) {
    const uint bits = shape.w, stride = shape.y * bits / 8;
    const uint bit = column * bits, shift = bit % 8;
    const auto word = codes + ulong(row) * stride + bit / 8;
    uint packed = word[0];
    if (shift + bits > 8) {
        packed |= uint(word[1]) << 8;
    }
    const uint code = (packed >> shift) & ((1u << bits) - 1);
    const ulong i = ulong(row) * (shape.y / shape.z) + column / shape.z;
    return fma(float(code), tensor_affine_coefficient(scales, i, format), tensor_affine_coefficient(biases, i, format));
}

kernel void
tensor_gather_affine_rows_f32(const device uchar* codes [[buffer(0)]], const device uchar* scales [[buffer(1)]],
                              const device uchar* biases [[buffer(2)]], const device uint* indices [[buffer(3)]],
                              device float* output [[buffer(4)]], device atomic_uint* status [[buffer(5)]],
                              constant uint4& shape [[buffer(6)]], constant uint& format [[buffer(7)]],
                              uint2 i [[thread_position_in_grid]]) {
    if (i.x >= shape.y) {
        return;
    }
    const uint row = indices[i.y];
    const float value = row < shape.x ? tensor_affine_row_value(codes, scales, biases, row, i.x, shape, format) : NAN;
    output[ulong(i.y) * shape.y + i.x] = value;
    tensor_graph_check(value, status);
}

// Each source buffer supplies the shards backed by one mapped byte range.
kernel void
tensor_gather_sharded_affine_f32(const device uchar* bytes [[buffer(0)]], const device ulong4* shards [[buffer(1)]],
                                 const device uint* indices [[buffer(2)]], device float* output [[buffer(3)]],
                                 device atomic_uint* status [[buffer(4)]], constant uint4& shape [[buffer(5)]],
                                 constant uint2& source [[buffer(6)]], constant float& scale [[buffer(7)]],
                                 uint2 i [[thread_position_in_grid]]) {
    if (i.x >= shape.y) {
        return;
    }
    const uint global_row = indices[i.y], shard = global_row / shape.x;
    if (shard >= source.y) {
        if (source.x == 0 && i.x == 0) {
            tensor_graph_check(NAN, status);
        }
        return;
    }
    const ulong4 entry = shards[shard];
    if (entry.w != source.x) {
        return;
    }
    const float value = tensor_affine_row_value(
                            bytes + entry.x, bytes + entry.y, bytes + entry.z, global_row % shape.x, i.x, shape, 0) *
                        scale;
    output[ulong(i.y) * shape.y + i.x] = value;
    tensor_graph_check(value, status);
}

template <uint Bits>
inline void tensor_affine_codes(const device uchar* source, thread float4& first, thread float4& second) {
    const uint low = reinterpret_cast<const device TensorAffineWord*>(source)->value;
    uint high = 0;
    if constexpr (Bits == 8) {
        high = reinterpret_cast<const device TensorAffineWord*>(source + 4)->value;
    } else if constexpr (Bits == 5 || Bits == 6) {
        high = source[4];
        if constexpr (Bits == 6) {
            high |= uint(source[5]) << 8;
        }
    }
    constexpr uint mask = (1u << Bits) - 1;
    first = float4((uint4(low) >> uint4(0, Bits, 2 * Bits, 3 * Bits)) & mask);
    if constexpr (Bits == 4) {
        second = float4((uint4(low) >> uint4(16, 20, 24, 28)) & mask);
    } else if constexpr (Bits == 5) {
        second = float4((uint4(low) >> uint4(20, 25, 30, 0)) & mask);
        second.z = float(((low >> 30) | (high << 2)) & mask);
        second.w = float((high >> 3) & mask);
    } else if constexpr (Bits == 6) {
        second =
            float4((low >> 24) & mask, ((low >> 30) | (high << 2)) & mask, (high >> 4) & mask, (high >> 10) & mask);
    } else {
        second = float4((uint4(high) >> uint4(0, 8, 16, 24)) & mask);
    }
}

template <uint Bits>
inline void
tensor_affine_dequantize16_bf16(const device uchar* source, float4 scale, float4 bias, threadgroup bfloat4* target) {
#pragma unroll
    for (uint i = 0; i < 2; ++i) {
        float4 low, high;
        tensor_affine_codes<Bits>(source + i * Bits, low, high);
        target[i * 2] = bfloat4(fma(scale, low, bias));
        target[i * 2 + 1] = bfloat4(fma(scale, high, bias));
    }
}

template <uint Batches>
struct TensorAffineBatch {
    const device float4* x[Batches];
    device float* y[Batches];
};

inline float tensor_graph_swiglu_value(float gate, float up) {
    return up * (gate * tensor_graph_sigmoid(gate));
}

struct TensorAffineWeights {
    const device uchar* words;
    const device uchar* scales;
    const device uchar* biases;
};

template <typename T>
inline T tensor_select_row(T row0, T row1, T row2, uint token) {
    return token == 0 ? row0 : token == 1 ? row1 : row2;
}

template <typename T>
inline T tensor_select_row(T row0, T row1, T row2, T row3, uint token) {
    return token < 2 ? (token == 0 ? row0 : row1) : (token == 2 ? row2 : row3);
}

inline float tensor_affine_bf16_swiglu(float gate, float up) {
    gate = float(bfloat(gate));
    const float activated = float(bfloat(gate * tensor_bf16_sigmoid(gate)));
    return float(bfloat(activated * float(bfloat(up))));
}

// Cache the activation and its sum across both affine projections. Each dot
// retains the block order and SIMD reduction used by tensor_affine_rows.
template <uint Bits, uint Batches>
inline void
tensor_affine_swiglu_rows(TensorAffineWeights gate, TensorAffineWeights up, const thread TensorAffineBatch<Batches>& io,
                          device atomic_uint* status, constant TensorAffineParams& p, uint row, uint expert, uint lane,
                          bool bf16_activations = false) {
    constexpr uint rows = 2;
    if (row >= p.rows) {
        return;
    }
    if (expert >= p.experts) {
        if (lane == 0) {
            atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
        }
        return;
    }
    const uint stride = p.columns / 8 * Bits, groups = p.columns / p.group_size;
    const uint shift = ctz(p.group_size);
    const ulong weight_row = ulong(expert) * p.rows + row;
    const auto gate_words = gate.words + weight_row * stride;
    const auto up_words = up.words + weight_row * stride;
    float gate_sums[rows][Batches] = {}, up_sums[rows][Batches] = {};
    for (uint block = lane; block < p.columns / 8; block += 32) {
        const uint group = (block * 8) >> shift;
        float4 first[Batches], second[Batches];
        float input_sum[Batches];
        for (uint t = 0; t < Batches; ++t) {
            first[t] = io.x[t][block * 2];
            second[t] = io.x[t][block * 2 + 1];
            input_sum[t] = dot(first[t] + second[t], float4(1.f));
        }
        for (uint r = 0; r < rows && row + r < p.rows; ++r) {
            const uint offset = r * stride + block * Bits;
            const ulong i = (weight_row + r) * groups + group;
            float4 g0, g1, u0, u1;
            tensor_affine_codes<Bits>(gate_words + offset, g0, g1);
            tensor_affine_codes<Bits>(up_words + offset, u0, u1);
            const float gs = tensor_affine_coefficient(gate.scales, i, p.format);
            const float gb = tensor_affine_coefficient(gate.biases, i, p.format);
            const float us = tensor_affine_coefficient(up.scales, i, p.format);
            const float ub = tensor_affine_coefficient(up.biases, i, p.format);
            for (uint t = 0; t < Batches; ++t) {
                const float gc = dot(g0, first[t]) + dot(g1, second[t]);
                const float uc = dot(u0, first[t]) + dot(u1, second[t]);
                gate_sums[r][t] += fma(gs, gc, gb * input_sum[t]);
                up_sums[r][t] += fma(us, uc, ub * input_sum[t]);
            }
        }
    }
    for (uint r = 0; r < rows && row + r < p.rows; ++r) {
        for (uint t = 0; t < Batches; ++t) {
            const float g = simd_sum(gate_sums[r][t]), u = simd_sum(up_sums[r][t]);
            if (lane == 0) {
                tensor_graph_check(g, status);
                tensor_graph_check(u, status);
                io.y[t][row + r] = bf16_activations ? tensor_affine_bf16_swiglu(g, u) : tensor_graph_swiglu_value(g, u);
            }
        }
    }
}

template <uint Bits, uint Batches, bool Split = false, bool Gathered = Batches == 8,
          uint RowsPerSimd = Batches == 8 ? 2 : 4>
inline void tensor_affine_rows(const device uchar* packed, const device uchar* scales, const device uchar* biases,
                               const device float4* x, device float* output, device atomic_uint* status,
                               constant TensorAffineParams& p, uint row, uint expert, uint lane,
                               const device float4* x1 = nullptr, device float* y1 = nullptr,
                               const thread TensorAffineBatch<Batches>* wide = nullptr, uint active = Batches) {
    constexpr uint rows_per_simd = RowsPerSimd;
    if (row >= p.rows) {
        return;
    }
    if (expert >= p.experts) {
        if (lane == 0) {
            atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
        }
        return;
    }
    const ulong weight_row = ulong(expert) * p.rows + row;
    const uint stride = p.columns / 8 * Bits, groups = p.columns / p.group_size;
    const uint shift = ctz(p.group_size);
    const auto w = packed + weight_row * stride;
    const auto coeff = weight_row * groups;
    float sums[rows_per_simd][Batches] = {};
    for (uint block = lane; block < p.columns / 8; block += 32) {
        const uint group = (block * 8) >> shift;
        float4 first[Batches], second[Batches];
        float input_sum[Batches];
        for (uint t = 0; t < Batches; ++t) {
            const auto row_input = Gathered ? wide->x[t] : Split && t ? x1 : x + t * (p.columns / 4);
            first[t] = row_input[block * 2];
            second[t] = row_input[block * 2 + 1];
            input_sum[t] = dot(first[t] + second[t], float4(1.f));
        }
        for (uint r = 0; r < rows_per_simd; ++r) {
            if (row + r >= p.rows) {
                break;
            }
            float4 q0, q1;
            tensor_affine_codes<Bits>(w + r * stride + block * Bits, q0, q1);
            const auto index = coeff + r * groups + group;
            const float scale = tensor_affine_coefficient(scales, index, p.format);
            const float bias = tensor_affine_coefficient(biases, index, p.format);
            for (uint t = 0; t < Batches; ++t) {
                const float codes = dot(q0, first[t]) + dot(q1, second[t]);
                sums[r][t] += fma(scale, codes, bias * input_sum[t]);
            }
        }
    }
    for (uint r = 0; r < rows_per_simd && row + r < p.rows; ++r) {
        for (uint t = 0; t < Batches; ++t) {
            float value = simd_sum(sums[r][t]);
            if (lane == 0 && t < active) {
                tensor_graph_check(value, status);
                if (p.scaled_silu) {
                    value *= 0.25f;
                    value *= tensor_graph_sigmoid(value);
                }
                if constexpr (Gathered) {
                    wide->y[t][row + r] = value;
                } else if (Split && t) {
                    y1[row + r] = value;
                } else {
                    output[t * p.rows + row + r] = value;
                }
            }
        }
    }
}

template <uint Bits, uint Batches, bool Routed, bool Split = false>
inline void tensor_affine_project(const device uchar* packed, const device uchar* scales, const device uchar* biases,
                                  const device float4* inputs, device float* output, device atomic_uint* status,
                                  const device uint* ids, constant TensorAffineParams& p, uint3 grid, uint simd,
                                  uint lane, const device float4* x1 = nullptr, device float* y1 = nullptr) {
    const uint row = (grid.x * 4 + simd) * 4;
    const uint slot = grid.y * p.slots + grid.z;
    const uint expert = Routed ? ids[slot] : 0;
    const auto x = inputs + (Routed ? (p.per_slot_input ? slot : grid.y) * (p.columns / 4) : 0);
    auto y = output + (Routed ? slot * p.rows : 0);
    tensor_affine_rows<Bits, Batches, Split>(packed, scales, biases, x, y, status, p, row, expert, lane, x1, y1);
}

template <uint Bits>
inline void tensor_affine_project_rows(const device uchar* w, const device uchar* s, const device uchar* b,
                                       const device float4* x, device float* y, device atomic_uint* status,
                                       constant TensorAffineParams& p, uint2 group, uint simd, uint lane) {
    const uint row = (group.x * 4 + simd) * 4;
    const uint token = group.y * 4, stride = p.columns / 4;
    x += ulong(token) * stride;
    y += ulong(token) * p.rows;
    const uint remaining = p.tokens - token;
    if (remaining >= 4) {
        tensor_affine_rows<Bits, 4>(w, s, b, x, y, status, p, row, 0, lane);
    } else {
        for (uint i = 0; i < remaining; ++i) {
            tensor_affine_rows<Bits, 1>(w, s, b, x + i * stride, y + i * p.rows, status, p, row, 0, lane);
        }
    }
}

#define TENSOR_AFFINE_PROJECT_ROWS(Bits)                                                                               \
    kernel void tensor_affine_project_rows_q##Bits(const device uchar* w [[buffer(0)]],                                \
                                                   const device uchar* s [[buffer(1)]],                                \
                                                   const device uchar* b [[buffer(2)]],                                \
                                                   const device float4* x [[buffer(3)]],                               \
                                                   device float* y [[buffer(4)]],                                      \
                                                   device atomic_uint* status [[buffer(5)]],                           \
                                                   constant TensorAffineParams& p [[buffer(6)]],                       \
                                                   uint2 group [[threadgroup_position_in_grid]],                       \
                                                   uint simd [[simdgroup_index_in_threadgroup]],                       \
                                                   uint lane [[thread_index_in_simdgroup]]) {                          \
        tensor_affine_project_rows<Bits>(w, s, b, x, y, status, p, group, simd, lane);                                 \
    }
TENSOR_AFFINE_PROJECT_ROWS(4)
TENSOR_AFFINE_PROJECT_ROWS(5)
TENSOR_AFFINE_PROJECT_ROWS(6)
TENSOR_AFFINE_PROJECT_ROWS(8)
#undef TENSOR_AFFINE_PROJECT_ROWS

inline uint
tensor_affine_matching_route(const device uint* source_ids, const device uint* other_ids, uint slot, uint slots) {
    const auto expert = source_ids[slot];
    for (uint i = 0; i < slot; ++i) {
        if (source_ids[i] == expert) {
            return slots;
        }
    }
    for (uint i = 0; i < slots; ++i) {
        if (other_ids[i] == expert) {
            return i;
        }
    }
    return slots;
}

template <uint Bits>
inline void
tensor_affine_routed_pair(const device uchar* packed, const device uchar* scales, const device uchar* biases,
                          const device float4* x0, device float* y0, device atomic_uint* status,
                          const device float4* x1, device float* y1, const device uint* ids0, const device uint* ids1,
                          constant TensorAffineParams& p, uint3 grid, uint simd, uint lane) {
    const uint row = (grid.x * 4 + simd) * 4, slot = grid.z;
    const bool second = grid.y != 0;
    const auto source_ids = second ? ids1 : ids0;
    const auto other_ids = second ? ids0 : ids1;
    const auto expert = source_ids[slot];
    const uint match = tensor_affine_matching_route(source_ids, other_ids, slot, p.slots);
    if (second && match != p.slots) {
        return; // The first-position tile owns both outputs for this expert.
    }
    const uint input_stride = p.per_slot_input ? p.columns / 4 : 0;
    const auto x = (second ? x1 : x0) + slot * input_stride;
    auto y = (second ? y1 : y0) + slot * p.rows;
    if (match == p.slots) {
        tensor_affine_rows<Bits, 1>(packed, scales, biases, x, y, status, p, row, expert, lane);
    } else {
        tensor_affine_rows<Bits, 2, true>(
            packed, scales, biases, x, y, status, p, row, expert, lane, x1 + match * input_stride, y1 + match * p.rows);
    }
}

#define TENSOR_AFFINE_PROJECT(Bits)                                                                                    \
    kernel void tensor_affine_project_q##Bits(const device uchar* w [[buffer(0)]],                                     \
                                              const device uchar* s [[buffer(1)]],                                     \
                                              const device uchar* b [[buffer(2)]],                                     \
                                              const device float4* x [[buffer(3)]],                                    \
                                              device float* y [[buffer(4)]],                                           \
                                              device atomic_uint* status [[buffer(5)]],                                \
                                              const device uint* ids [[buffer(6)]],                                    \
                                              constant TensorAffineParams& p [[buffer(7)]],                            \
                                              uint3 grid [[threadgroup_position_in_grid]],                             \
                                              uint simd [[simdgroup_index_in_threadgroup]],                            \
                                              uint lane [[thread_index_in_simdgroup]]) {                               \
        if (p.routed) {                                                                                                \
            tensor_affine_project<Bits, 1, true>(w, s, b, x, y, status, ids, p, grid, simd, lane);                     \
        } else if (p.tokens == 1) {                                                                                    \
            tensor_affine_project<Bits, 1, false>(w, s, b, x, y, status, ids, p, grid, simd, lane);                    \
        } else if (p.tokens == 2) {                                                                                    \
            tensor_affine_project<Bits, 2, false>(w, s, b, x, y, status, ids, p, grid, simd, lane);                    \
        } else {                                                                                                       \
            tensor_affine_project<Bits, 4, false>(w, s, b, x, y, status, ids, p, grid, simd, lane);                    \
        }                                                                                                              \
    }
TENSOR_AFFINE_PROJECT(4)
TENSOR_AFFINE_PROJECT(5)
TENSOR_AFFINE_PROJECT(6)
TENSOR_AFFINE_PROJECT(8)
#undef TENSOR_AFFINE_PROJECT

#define TENSOR_AFFINE_PAIR(Bits)                                                                                       \
    kernel void tensor_affine_pair_q##Bits(const device uchar* w [[buffer(0)]],                                        \
                                           const device uchar* s [[buffer(1)]],                                        \
                                           const device uchar* b [[buffer(2)]],                                        \
                                           const device float4* x0 [[buffer(3)]],                                      \
                                           device float* y0 [[buffer(4)]],                                             \
                                           device atomic_uint* status [[buffer(5)]],                                   \
                                           const device float4* x1 [[buffer(6)]],                                      \
                                           device float* y1 [[buffer(7)]],                                             \
                                           constant TensorAffineParams& p [[buffer(8)]],                               \
                                           uint3 grid [[threadgroup_position_in_grid]],                                \
                                           uint simd [[simdgroup_index_in_threadgroup]],                               \
                                           uint lane [[thread_index_in_simdgroup]]) {                                  \
        tensor_affine_project<Bits, 2, false, true>(w, s, b, x0, y0, status, nullptr, p, grid, simd, lane, x1, y1);    \
    }
TENSOR_AFFINE_PAIR(4)
TENSOR_AFFINE_PAIR(5)
TENSOR_AFFINE_PAIR(6)
TENSOR_AFFINE_PAIR(8)
#undef TENSOR_AFFINE_PAIR

// One row per SIMD exposes more threadgroups for small outputs with long dot products.
kernel void
tensor_affine_pair_q8_narrow(const device uchar* w [[buffer(0)]], const device uchar* s [[buffer(1)]],
                             const device uchar* b [[buffer(2)]], const device float4* x0 [[buffer(3)]],
                             device float* y0 [[buffer(4)]], device atomic_uint* status [[buffer(5)]],
                             const device float4* x1 [[buffer(6)]], device float* y1 [[buffer(7)]],
                             constant TensorAffineParams& p [[buffer(8)]], uint grid [[threadgroup_position_in_grid]],
                             uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    tensor_affine_rows<8, 2, true, false, 1>(w, s, b, x0, y0, status, p, grid * 4 + simd, 0, lane, x1, y1);
}

#define TENSOR_AFFINE_BATCH8(Bits)                                                                                     \
    kernel void tensor_affine_batch8_q##Bits(const device uchar* w [[buffer(0)]],                                      \
                                             const device uchar* s [[buffer(1)]],                                      \
                                             const device uchar* b [[buffer(2)]],                                      \
                                             device atomic_uint* status [[buffer(3)]],                                 \
                                             const device float4* x0 [[buffer(4)]],                                    \
                                             const device float4* x1 [[buffer(5)]],                                    \
                                             const device float4* x2 [[buffer(6)]],                                    \
                                             const device float4* x3 [[buffer(7)]],                                    \
                                             const device float4* x4 [[buffer(8)]],                                    \
                                             const device float4* x5 [[buffer(9)]],                                    \
                                             const device float4* x6 [[buffer(10)]],                                   \
                                             const device float4* x7 [[buffer(11)]],                                   \
                                             device float* y0 [[buffer(12)]],                                          \
                                             device float* y1 [[buffer(13)]],                                          \
                                             device float* y2 [[buffer(14)]],                                          \
                                             device float* y3 [[buffer(15)]],                                          \
                                             device float* y4 [[buffer(16)]],                                          \
                                             device float* y5 [[buffer(17)]],                                          \
                                             device float* y6 [[buffer(18)]],                                          \
                                             device float* y7 [[buffer(19)]],                                          \
                                             constant TensorAffineParams& p [[buffer(20)]],                            \
                                             uint grid [[threadgroup_position_in_grid]],                               \
                                             uint simd [[simdgroup_index_in_threadgroup]],                             \
                                             uint lane [[thread_index_in_simdgroup]]) {                                \
        const TensorAffineBatch<8> io{{x0, x1, x2, x3, x4, x5, x6, x7}, {y0, y1, y2, y3, y4, y5, y6, y7}};             \
        tensor_affine_rows<Bits, 8>(                                                                                   \
            w, s, b, nullptr, nullptr, status, p, 8 * grid + 2 * simd, 0, lane, nullptr, nullptr, &io);                \
    }
TENSOR_AFFINE_BATCH8(4)
TENSOR_AFFINE_BATCH8(5)
TENSOR_AFFINE_BATCH8(6)
TENSOR_AFFINE_BATCH8(8)
#undef TENSOR_AFFINE_BATCH8

#define TENSOR_AFFINE_BATCH3(Bits)                                                                                     \
    kernel void tensor_affine_batch3_q##Bits(const device uchar* w [[buffer(0)]],                                      \
                                             const device uchar* s [[buffer(1)]],                                      \
                                             const device uchar* b [[buffer(2)]],                                      \
                                             device atomic_uint* status [[buffer(3)]],                                 \
                                             const device float4* x0 [[buffer(4)]],                                    \
                                             const device float4* x1 [[buffer(5)]],                                    \
                                             const device float4* x2 [[buffer(6)]],                                    \
                                             device float* y0 [[buffer(7)]],                                           \
                                             device float* y1 [[buffer(8)]],                                           \
                                             device float* y2 [[buffer(9)]],                                           \
                                             constant TensorAffineParams& p [[buffer(10)]],                            \
                                             uint grid [[threadgroup_position_in_grid]],                               \
                                             uint simd [[simdgroup_index_in_threadgroup]],                             \
                                             uint lane [[thread_index_in_simdgroup]]) {                                \
        const TensorAffineBatch<3> io{{x0, x1, x2}, {y0, y1, y2}};                                                     \
        const uint tile = grid * 4 + simd;                                                                             \
        if (Bits == 8 && p.columns >= 4096 && p.rows <= 256) {                                                         \
            tensor_affine_rows<Bits, 3, false, true, 1>(                                                               \
                w, s, b, nullptr, nullptr, status, p, tile, 0, lane, nullptr, nullptr, &io);                           \
        } else {                                                                                                       \
            tensor_affine_rows<Bits, 3, false, true>(                                                                  \
                w, s, b, nullptr, nullptr, status, p, tile * 4, 0, lane, nullptr, nullptr, &io);                       \
        }                                                                                                              \
    }
TENSOR_AFFINE_BATCH3(4)
TENSOR_AFFINE_BATCH3(5)
TENSOR_AFFINE_BATCH3(6)
TENSOR_AFFINE_BATCH3(8)
#undef TENSOR_AFFINE_BATCH3

inline float4 tensor_affine_q8_decode_four(uint word) {
    constexpr uint4 shifts(0, 8, 16, 24);
    // 1024 through 1279 are consecutive exact FP16 integers. Recover the
    // original unsigned codes before the FP32 dot product.
    const auto bits = ushort4((uint4(word) >> shifts) & 255u) | ushort4(0x6400u);
    return float4(as_type<half4>(bits) - half4(1024.f));
}

inline float4 tensor_affine_q8_decode_planes(uint word) {
    constexpr uint bytes = 0x00ff00ffu, half_base = 0x64006400u;
    const half2 even = as_type<half2>((word & bytes) | half_base) - half2(1024.f);
    const half2 odd = as_type<half2>(((word >> 8) & bytes) | half_base) - half2(1024.f);
    return float4(even.x, odd.x, even.y, odd.y);
}

template <uint Columns, uint Tokens, uint Rows, bool Bf16, bool PackedCoefficients = false,
          bool InterleavedWeights = false, bool PlanarDecode = false, uint BoundRows>
inline void tensor_affine_short_q8_tile(TensorAffineWeights weights, const thread TensorAffineBatch<BoundRows>& io,
                                        device atomic_uint* status, uint row, uint lane) {
    const auto codes = reinterpret_cast<const device uchar4*>(weights.words);
    const auto scale = reinterpret_cast<const device ushort*>(weights.scales);
    const auto bias = reinterpret_cast<const device ushort*>(weights.biases);
    float sum[Rows][Tokens] = {};
    const auto accumulate_block = [&](uint k) {
        const uint block = 32 * k + lane, group = 4 * k + lane / 8;
        float4 x0[Tokens], x1[Tokens];
        float input_sum[Tokens];
#pragma unroll
        for (uint t = 0; t < Tokens; ++t) {
            x0[t] = io.x[t][block * 2];
            x1[t] = io.x[t][block * 2 + 1];
            input_sum[t] = dot(x0[t] + x1[t], float4(1.f));
        }
#pragma unroll
        for (uint r = 0; r < Rows; ++r) {
            const uint word = (row + r) * (Columns / 4) + block * 2;
            const uint coeff = (row + r) * (Columns / 64) + group;
            float4 lo, hi;
            float s, b;
            if constexpr (PackedCoefficients) {
                uint2 packed_codes;
                uint packed;
                if constexpr (InterleavedWeights) {
                    // A record contains 256 Q8 codes followed by four packed G64 coefficients.
                    const auto record =
                        reinterpret_cast<const device uint2*>(codes) + ((row + r) * (Columns / 256) + k) * 34;
                    packed_codes = record[lane];
                    packed = reinterpret_cast<const device uint*>(record + 32)[lane / 8];
                } else {
                    packed_codes = reinterpret_cast<const device uint2*>(codes)[word / 2];
                    packed = reinterpret_cast<const device uint*>(scale)[coeff];
                }
                if constexpr (PlanarDecode) {
                    lo = tensor_affine_q8_decode_planes(packed_codes.x);
                    hi = tensor_affine_q8_decode_planes(packed_codes.y);
                } else if constexpr (InterleavedWeights) {
                    lo = tensor_affine_q8_decode_four(packed_codes.x);
                    hi = tensor_affine_q8_decode_four(packed_codes.y);
                } else {
                    lo = float4(as_type<uchar4>(packed_codes.x));
                    hi = float4(as_type<uchar4>(packed_codes.y));
                }
                s = as_type<float>(packed << 16);
                b = as_type<float>(packed & 0xffff0000u);
            } else {
                lo = float4(codes[word]);
                hi = float4(codes[word + 1]);
                s = as_type<float>(uint(scale[coeff]) << 16);
                b = as_type<float>(uint(bias[coeff]) << 16);
            }
#pragma unroll
            for (uint t = 0; t < Tokens; ++t) {
                const float dot_product = dot(lo, x0[t]) + dot(hi, x1[t]);
                sum[r][t] += fma(s, dot_product, b * input_sum[t]);
            }
        }
    };
    if constexpr (PlanarDecode) {
#pragma unroll 1
        for (uint k = 0; k < Columns / 256; ++k) {
            accumulate_block(k);
        }
    } else if constexpr (InterleavedWeights) {
// Keep two 256-code records in flight without extending the ordered sum across eight.
#pragma unroll 2
        for (uint k = 0; k < Columns / 256; ++k) {
            accumulate_block(k);
        }
    } else {
#pragma unroll
        for (uint k = 0; k < Columns / 256; ++k) {
            accumulate_block(k);
        }
    }
#pragma unroll
    for (uint r = 0; r < Rows; ++r) {
#pragma unroll
        for (uint t = 0; t < Tokens; ++t) {
            const float reduced = simd_sum(sum[r][t]);
            if (lane == 0) {
                const float value = Bf16 ? float(bfloat(reduced)) : reduced;
                tensor_graph_check(value, status);
                io.y[t][row + r] = value;
            }
        }
    }
}

template <uint Columns, uint Tokens, bool Bf16, bool PackedCoefficients = false, uint BoundRows>
inline void tensor_affine_short_q8_impl(TensorAffineWeights weights, const thread TensorAffineBatch<BoundRows>& io,
                                        device atomic_uint* status, uint tile, uint tile_rows, uint simd, uint lane) {
    if (tile_rows == 2) {
        tensor_affine_short_q8_tile<Columns, Tokens, 1, Bf16, PackedCoefficients>(
            weights, io, status, tile * 2 + simd, lane);
    } else if (tile_rows == 4) {
        tensor_affine_short_q8_tile<Columns, Tokens, 2, Bf16, PackedCoefficients>(
            weights, io, status, tile * 4 + simd * 2, lane);
    } else {
        tensor_affine_short_q8_tile<Columns, Tokens, 4, Bf16, PackedCoefficients>(
            weights, io, status, tile * 8 + simd * 4, lane);
    }
}

template <uint Columns, bool Bf16>
inline void
tensor_affine_short_q8_rows(TensorAffineWeights weights, const thread TensorAffineBatch<3>& io,
                            device atomic_uint* status, uint tokens, uint tile, uint tile_rows, uint simd, uint lane) {
    if (tokens == 1) {
        tensor_affine_short_q8_impl<Columns, 1, Bf16>(weights, io, status, tile, tile_rows, simd, lane);
    } else if (tokens == 2) {
        tensor_affine_short_q8_impl<Columns, 2, Bf16>(weights, io, status, tile, tile_rows, simd, lane);
    } else {
        tensor_affine_short_q8_impl<Columns, 3, Bf16>(weights, io, status, tile, tile_rows, simd, lane);
    }
}

// Each grid range owns one matrix. Within that range each SIMD group reads
// each Q8 block once and applies it to the independent rows.
kernel void tensor_affine_short_q8(
    const device float4* x0 [[buffer(0)]], const device float4* x1 [[buffer(1)]], const device float4* x2 [[buffer(2)]],
    device atomic_uint* status [[buffer(3)]], const device uchar* w0 [[buffer(4)]],
    const device uchar* s0 [[buffer(5)]], const device uchar* b0 [[buffer(6)]], device float* y00 [[buffer(7)]],
    device float* y01 [[buffer(8)]], device float* y02 [[buffer(9)]], const device uchar* w1 [[buffer(10)]],
    const device uchar* s1 [[buffer(11)]], const device uchar* b1 [[buffer(12)]], device float* y10 [[buffer(13)]],
    device float* y11 [[buffer(14)]], device float* y12 [[buffer(15)]], const device uchar* w2 [[buffer(16)]],
    const device uchar* s2 [[buffer(17)]], const device uchar* b2 [[buffer(18)]], device float* y20 [[buffer(19)]],
    device float* y21 [[buffer(20)]], device float* y22 [[buffer(21)]], const device uchar* w3 [[buffer(22)]],
    const device uchar* s3 [[buffer(23)]], const device uchar* b3 [[buffer(24)]], device float* y30 [[buffer(25)]],
    device float* y31 [[buffer(26)]], device float* y32 [[buffer(27)]], constant uint4& boundaries [[buffer(28)]],
    constant uint4& tile_rows [[buffer(29)]], constant uint4& shape [[buffer(30)]],
    uint group [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint matrix = (group >= boundaries.x) + (group >= boundaries.y) + (group >= boundaries.z);
    const uint tile = matrix == 0 ? group : group - boundaries[matrix - 1];
    const TensorAffineWeights weights[]{{w0, s0, b0}, {w1, s1, b1}, {w2, s2, b2}, {w3, s3, b3}};
    device float* out[4][3]{{y00, y01, y02}, {y10, y11, y12}, {y20, y21, y22}, {y30, y31, y32}};
    const TensorAffineBatch<3> io{{x0, x1, x2}, {out[matrix][0], out[matrix][1], out[matrix][2]}};
    const bool bf16_result = (shape.z >> matrix) & 1u;
    if (shape.x == 2048) {
        if (bf16_result) {
            tensor_affine_short_q8_rows<2048, true>(
                weights[matrix], io, status, shape.y, tile, tile_rows[matrix], simd, lane);
        } else {
            tensor_affine_short_q8_rows<2048, false>(
                weights[matrix], io, status, shape.y, tile, tile_rows[matrix], simd, lane);
        }
    } else if (bf16_result) {
        tensor_affine_short_q8_rows<4096, true>(
            weights[matrix], io, status, shape.y, tile, tile_rows[matrix], simd, lane);
    } else {
        tensor_affine_short_q8_rows<4096, false>(
            weights[matrix], io, status, shape.y, tile, tile_rows[matrix], simd, lane);
    }
}

kernel void
tensor_affine_short_q8_packed(const device uchar* w [[buffer(0)]], const device uchar* s [[buffer(1)]],
                              const device uchar* b [[buffer(2)]], const device float4* input [[buffer(3)]],
                              device float* output [[buffer(4)]], device atomic_uint* status [[buffer(5)]],
                              constant uint2& shape [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]],
                              uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const auto x = input + ulong(group.y) * (shape.x / 4);
    auto y = output + ulong(group.y) * shape.y;
    const TensorAffineBatch<3> io{{x, x, x}, {y, y, y}};
    const uint row = group.x * 4 + simd;
    if (shape.x == 2048) {
        tensor_affine_short_q8_tile<2048, 1, 1, false>({w, s, b}, io, status, row, lane);
    } else {
        tensor_affine_short_q8_tile<4096, 1, 1, false>({w, s, b}, io, status, row, lane);
    }
}

template <uint Rows, bool SingleSimd, bool SplitActivations>
inline void tensor_affine_q8_k2048_segment(const device uchar* weights, device float* output, uint width, uint tile,
                                           const device float4* x0, const device float4* x1, const device float4* x2,
                                           const device float4* x3, device atomic_uint* status, uint simd, uint lane) {
    if constexpr (SplitActivations) {
        // Two SIMD groups reuse the same weight tile and write disjoint activation rows.
        const bool second_pair = simd != 0;
        const TensorAffineBatch<2> io{
            {second_pair ? x2 : x0, second_pair ? x3 : x1},
            {output + (second_pair ? 2 * width : 0), output + (second_pair ? 3 * width : width)}};
        tensor_affine_short_q8_tile<2048, 2, Rows, false, true, true, true>(
            {weights, weights, weights}, io, status, tile * Rows, lane);
    } else {
        const TensorAffineBatch<4> io{{x0, x1, x2, x3},
                                      {output, output + width, output + 2 * width, output + 3 * width}};
        const uint first_row = (SingleSimd ? tile : tile * 2 + simd) * Rows;
        tensor_affine_short_q8_tile<2048, 4, Rows, false, true, true, SingleSimd>(
            {weights, weights, weights}, io, status, first_row, lane);
    }
}

template <bool PackedCoefficients, bool FixedWidth = false, bool DirectSegments = false, bool SingleSimd = false,
          bool SplitActivations = false>
kernel void tensor_affine_short_q8_four_kernel(
    const device float4* x0 [[buffer(0)]], const device float4* x1 [[buffer(1)]], const device float4* x2 [[buffer(2)]],
    const device float4* x3 [[buffer(3)]], device atomic_uint* status [[buffer(4)]],
    const device uchar* w0 [[buffer(5)]], const device uchar* s0 [[buffer(6)]], const device uchar* b0 [[buffer(7)]],
    device float* y0 [[buffer(8)]], const device uchar* w1 [[buffer(9)]], const device uchar* s1 [[buffer(10)]],
    const device uchar* b1 [[buffer(11)]], device float* y1 [[buffer(12)]], const device uchar* w2 [[buffer(13)]],
    const device uchar* s2 [[buffer(14)]], const device uchar* b2 [[buffer(15)]], device float* y2 [[buffer(16)]],
    const device uchar* w3 [[buffer(17)]], const device uchar* s3 [[buffer(18)]], const device uchar* b3 [[buffer(19)]],
    device float* y3 [[buffer(20)]], constant uint4& boundaries [[buffer(21)]], constant uint4& widths [[buffer(22)]],
    constant uint4& tile_rows [[buffer(23)]], constant uint& columns [[buffer(24)]],
    uint group [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    if constexpr (DirectSegments) {
        // Select a matrix before the ordered tile so its streams are direct bindings.
        if (group < boundaries.x) {
            tensor_affine_q8_k2048_segment<4, SingleSimd, SplitActivations>(
                w0, y0, widths.x, group, x0, x1, x2, x3, status, simd, lane);
        } else if (group < boundaries.y) {
            tensor_affine_q8_k2048_segment<4, SingleSimd, SplitActivations>(
                w1, y1, widths.y, group - boundaries.x, x0, x1, x2, x3, status, simd, lane);
        } else if (group < boundaries.z) {
            tensor_affine_q8_k2048_segment<1, SingleSimd, SplitActivations>(
                w2, y2, widths.z, group - boundaries.y, x0, x1, x2, x3, status, simd, lane);
        } else {
            tensor_affine_q8_k2048_segment<1, SingleSimd, SplitActivations>(
                w3, y3, widths.w, group - boundaries.z, x0, x1, x2, x3, status, simd, lane);
        }
        return;
    }
    const uint matrix = (group >= boundaries.x) + (group >= boundaries.y) + (group >= boundaries.z);
    const uint tile = matrix == 0 ? group : group - boundaries[matrix - 1];
    const TensorAffineWeights weights[]{{w0, s0, b0}, {w1, s1, b1}, {w2, s2, b2}, {w3, s3, b3}};
    device float* outputs[]{y0, y1, y2, y3};
    auto y = outputs[matrix];
    const uint width = widths[matrix];
    const TensorAffineBatch<4> io{{x0, x1, x2, x3}, {y, y + width, y + 2 * width, y + 3 * width}};
    if constexpr (FixedWidth) {
        if (width > 256) {
            tensor_affine_short_q8_tile<2048, 4, 4, false, true, true>(
                weights[matrix], io, status, tile * 8 + simd * 4, lane);
        } else {
            tensor_affine_short_q8_tile<2048, 4, 1, false, true, true>(
                weights[matrix], io, status, tile * 2 + simd, lane);
        }
    } else if (columns == 2048) {
        tensor_affine_short_q8_impl<2048, 4, false, PackedCoefficients>(
            weights[matrix], io, status, tile, tile_rows[matrix], simd, lane);
    } else {
        tensor_affine_short_q8_impl<4096, 4, false, PackedCoefficients>(
            weights[matrix], io, status, tile, tile_rows[matrix], simd, lane);
    }
}

template [[host_name("tensor_affine_short_q8_four")]]
kernel void
tensor_affine_short_q8_four_kernel<false>(const device float4*, const device float4*, const device float4*,
                                          const device float4*, device atomic_uint*, const device uchar*,
                                          const device uchar*, const device uchar*, device float*, const device uchar*,
                                          const device uchar*, const device uchar*, device float*, const device uchar*,
                                          const device uchar*, const device uchar*, device float*, const device uchar*,
                                          const device uchar*, const device uchar*, device float*, constant uint4&,
                                          constant uint4&, constant uint4&, constant uint&, uint, uint, uint);

template [[host_name("tensor_affine_short_q8_four_packed_coefficients")]]
kernel void
tensor_affine_short_q8_four_kernel<true>(const device float4*, const device float4*, const device float4*,
                                         const device float4*, device atomic_uint*, const device uchar*,
                                         const device uchar*, const device uchar*, device float*, const device uchar*,
                                         const device uchar*, const device uchar*, device float*, const device uchar*,
                                         const device uchar*, const device uchar*, device float*, const device uchar*,
                                         const device uchar*, const device uchar*, device float*, constant uint4&,
                                         constant uint4&, constant uint4&, constant uint&, uint, uint, uint);

template [[host_name("tensor_affine_short_q8_four_packed_coefficients_k2048")]]
kernel void
tensor_affine_short_q8_four_kernel<true, true>(const device float4*, const device float4*, const device float4*,
                                               const device float4*, device atomic_uint*, const device uchar*,
                                               const device uchar*, const device uchar*, device float*,
                                               const device uchar*, const device uchar*, const device uchar*,
                                               device float*, const device uchar*, const device uchar*,
                                               const device uchar*, device float*, const device uchar*,
                                               const device uchar*, const device uchar*, device float*, constant uint4&,
                                               constant uint4&, constant uint4&, constant uint&, uint, uint, uint);

template [[host_name("tensor_affine_short_q8_four_packed_coefficients_k2048_segments")]]
kernel void tensor_affine_short_q8_four_kernel<true, true, true>(
    const device float4*, const device float4*, const device float4*, const device float4*, device atomic_uint*,
    const device uchar*, const device uchar*, const device uchar*, device float*, const device uchar*,
    const device uchar*, const device uchar*, device float*, const device uchar*, const device uchar*,
    const device uchar*, device float*, const device uchar*, const device uchar*, const device uchar*, device float*,
    constant uint4&, constant uint4&, constant uint4&, constant uint&, uint, uint, uint);

template [[host_name("tensor_affine_short_q8_four_packed_coefficients_k2048_simd32")]]
kernel void tensor_affine_short_q8_four_kernel<true, true, true, true>(
    const device float4*, const device float4*, const device float4*, const device float4*, device atomic_uint*,
    const device uchar*, const device uchar*, const device uchar*, device float*, const device uchar*,
    const device uchar*, const device uchar*, device float*, const device uchar*, const device uchar*,
    const device uchar*, device float*, const device uchar*, const device uchar*, const device uchar*, device float*,
    constant uint4&, constant uint4&, constant uint4&, constant uint&, uint, uint, uint);

template [[host_name("tensor_affine_short_q8_four_packed_coefficients_k2048_ordered_dot")]]
kernel void tensor_affine_short_q8_four_kernel<true, true, true, false, true>(
    const device float4*, const device float4*, const device float4*, const device float4*, device atomic_uint*,
    const device uchar*, const device uchar*, const device uchar*, device float*, const device uchar*,
    const device uchar*, const device uchar*, device float*, const device uchar*, const device uchar*,
    const device uchar*, device float*, const device uchar*, const device uchar*, const device uchar*, device float*,
    constant uint4&, constant uint4&, constant uint4&, constant uint&, uint, uint, uint);

kernel void tensor_affine_short_q8_four_rows(
    const device uchar* w [[buffer(0)]], const device uchar* s [[buffer(1)]], const device uchar* b [[buffer(2)]],
    const device float4* x0 [[buffer(3)]], const device float4* x1 [[buffer(4)]], const device float4* x2 [[buffer(5)]],
    const device float4* x3 [[buffer(6)]], device atomic_uint* status [[buffer(7)]], device float* y0 [[buffer(8)]],
    device float* y1 [[buffer(9)]], device float* y2 [[buffer(10)]], device float* y3 [[buffer(11)]],
    constant uint2& shape [[buffer(12)]], uint tile [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const TensorAffineBatch<4> io{{x0, x1, x2, x3}, {y0, y1, y2, y3}};
    if (shape.x == 2048) {
        tensor_affine_short_q8_impl<2048, 4, false>({w, s, b}, io, status, tile, shape.y, simd, lane);
    } else {
        tensor_affine_short_q8_impl<4096, 4, false>({w, s, b}, io, status, tile, shape.y, simd, lane);
    }
}

#define TENSOR_AFFINE_ROUTED_PAIR(Bits)                                                                                \
    kernel void tensor_affine_routed_pair_q##Bits(const device uchar* w [[buffer(0)]],                                 \
                                                  const device uchar* s [[buffer(1)]],                                 \
                                                  const device uchar* b [[buffer(2)]],                                 \
                                                  const device float4* x0 [[buffer(3)]],                               \
                                                  device float* y0 [[buffer(4)]],                                      \
                                                  device atomic_uint* status [[buffer(5)]],                            \
                                                  const device float4* x1 [[buffer(6)]],                               \
                                                  device float* y1 [[buffer(7)]],                                      \
                                                  const device uint* i0 [[buffer(8)]],                                 \
                                                  const device uint* i1 [[buffer(9)]],                                 \
                                                  constant TensorAffineParams& p [[buffer(10)]],                       \
                                                  uint3 grid [[threadgroup_position_in_grid]],                         \
                                                  uint simd [[simdgroup_index_in_threadgroup]],                        \
                                                  uint lane [[thread_index_in_simdgroup]]) {                           \
        tensor_affine_routed_pair<Bits>(w, s, b, x0, y0, status, x1, y1, i0, i1, p, grid, simd, lane);                 \
    }
TENSOR_AFFINE_ROUTED_PAIR(4)
TENSOR_AFFINE_ROUTED_PAIR(5)
TENSOR_AFFINE_ROUTED_PAIR(6)
TENSOR_AFFINE_ROUTED_PAIR(8)
#undef TENSOR_AFFINE_ROUTED_PAIR

template <uint Bits>
inline void tensor_affine_swiglu_pair(TensorAffineWeights gate, TensorAffineWeights up, const device float4* x0,
                                      const device float4* x1, device float* y0, device float* y1,
                                      const device uint* ids0, const device uint* ids1, device atomic_uint* status,
                                      constant TensorAffineParams& p, uint3 grid, uint simd, uint lane) {
    const uint row = (grid.x * 4 + simd) * 2, slot = grid.z;
    const bool second = grid.y != 0;
    const auto ids = second ? ids1 : ids0;
    const auto other = second ? ids0 : ids1;
    const uint expert = p.routed ? ids[slot] : 0;
    const uint match = p.routed ? tensor_affine_matching_route(ids, other, slot, p.slots) : 0;
    if (second && match != p.slots) {
        return;
    }
    if (match == p.slots) {
        const TensorAffineBatch<1> io{{second ? x1 : x0}, {(second ? y1 : y0) + slot * p.rows}};
        tensor_affine_swiglu_rows<Bits>(gate, up, io, status, p, row, expert, lane);
    } else {
        const TensorAffineBatch<2> io{{x0, x1}, {y0 + slot * p.rows, y1 + match * p.rows}};
        tensor_affine_swiglu_rows<Bits>(gate, up, io, status, p, row, expert, lane);
    }
}

template <uint Bits, uint Count>
inline void tensor_affine_swiglu_gather(TensorAffineWeights gate, TensorAffineWeights up, const device float4* input,
                                        device float* output, const device uint* indices, device atomic_uint* status,
                                        constant TensorAffineParams& p, uint row, uint lane, uint4 tile) {
    TensorAffineBatch<Count> io;
    for (uint t = 0; t < Count; ++t) {
        const uint route = p.routed ? indices[tile.y + t] : t;
        io.x[t] = input + (route / p.slots) * (p.columns / 4);
        io.y[t] = output + route * p.rows;
    }
    tensor_affine_swiglu_rows<Bits>(gate, up, io, status, p, row, tile.x, lane);
}

#define TENSOR_AFFINE_SWIGLU(Bits)                                                                                     \
    kernel void tensor_affine_swiglu_pair_q##Bits(const device uchar* gw [[buffer(0)]],                                \
                                                  const device uchar* gs [[buffer(1)]],                                \
                                                  const device uchar* gb [[buffer(2)]],                                \
                                                  const device uchar* uw [[buffer(3)]],                                \
                                                  const device uchar* us [[buffer(4)]],                                \
                                                  const device uchar* ub [[buffer(5)]],                                \
                                                  const device float4* x0 [[buffer(6)]],                               \
                                                  const device float4* x1 [[buffer(7)]],                               \
                                                  device float* y0 [[buffer(8)]],                                      \
                                                  device float* y1 [[buffer(9)]],                                      \
                                                  const device uint* ids0 [[buffer(10)]],                              \
                                                  const device uint* ids1 [[buffer(11)]],                              \
                                                  device atomic_uint* status [[buffer(12)]],                           \
                                                  constant TensorAffineParams& p [[buffer(13)]],                       \
                                                  uint3 grid [[threadgroup_position_in_grid]],                         \
                                                  uint simd [[simdgroup_index_in_threadgroup]],                        \
                                                  uint lane [[thread_index_in_simdgroup]]) {                           \
        tensor_affine_swiglu_pair<Bits>(                                                                               \
            {gw, gs, gb}, {uw, us, ub}, x0, x1, y0, y1, ids0, ids1, status, p, grid, simd, lane);                      \
    }                                                                                                                  \
    kernel void tensor_affine_swiglu_grouped_q##Bits(const device uchar* gw [[buffer(0)]],                             \
                                                     const device uchar* gs [[buffer(1)]],                             \
                                                     const device uchar* gb [[buffer(2)]],                             \
                                                     const device uchar* uw [[buffer(3)]],                             \
                                                     const device uchar* us [[buffer(4)]],                             \
                                                     const device uchar* ub [[buffer(5)]],                             \
                                                     const device float4* x [[buffer(6)]],                             \
                                                     device float* y [[buffer(7)]],                                    \
                                                     const device uint* indices [[buffer(8)]],                         \
                                                     const device uint4* tiles [[buffer(9)]],                          \
                                                     device atomic_uint* status [[buffer(10)]],                        \
                                                     constant TensorAffineParams& p [[buffer(11)]],                    \
                                                     uint2 grid [[threadgroup_position_in_grid]],                      \
                                                     uint simd [[simdgroup_index_in_threadgroup]],                     \
                                                     uint lane [[thread_index_in_simdgroup]]) {                        \
        if (p.routed && grid.y >= tiles[0].x) {                                                                        \
            return;                                                                                                    \
        }                                                                                                              \
        const uint4 tile = p.routed ? tiles[grid.y + 1] : uint4(0, 0, p.tokens, 0);                                    \
        const uint row = (grid.x * 4 + simd) * 2;                                                                      \
        const TensorAffineWeights gate{gw, gs, gb}, up{uw, us, ub};                                                    \
        switch (tile.z) {                                                                                              \
        case 1:                                                                                                        \
            tensor_affine_swiglu_gather<Bits, 1>(gate, up, x, y, indices, status, p, row, lane, tile);                 \
            break;                                                                                                     \
        case 2:                                                                                                        \
            tensor_affine_swiglu_gather<Bits, 2>(gate, up, x, y, indices, status, p, row, lane, tile);                 \
            break;                                                                                                     \
        case 3:                                                                                                        \
            tensor_affine_swiglu_gather<Bits, 3>(gate, up, x, y, indices, status, p, row, lane, tile);                 \
            break;                                                                                                     \
        case 4:                                                                                                        \
            tensor_affine_swiglu_gather<Bits, 4>(gate, up, x, y, indices, status, p, row, lane, tile);                 \
            break;                                                                                                     \
        }                                                                                                              \
    }
TENSOR_AFFINE_SWIGLU(4)
TENSOR_AFFINE_SWIGLU(5)
TENSOR_AFFINE_SWIGLU(6)
TENSOR_AFFINE_SWIGLU(8)
#undef TENSOR_AFFINE_SWIGLU

inline void tensor_affine_q4_window_codes(const device uchar* w, thread float4 (&codes)[4]) {
    const auto packed = reinterpret_cast<const device TensorAffineWord*>(w);
    constexpr uint4 masks(0xfu, 0xf0u, 0xf00u, 0xf000u);
    const uint lo = packed[0].value, hi = packed[1].value;
    codes[0] = float4(uint4(lo) & masks);
    codes[1] = float4(uint4(lo >> 16) & masks);
    codes[2] = float4(uint4(hi) & masks);
    codes[3] = float4(uint4(hi >> 16) & masks);
}

inline float tensor_affine_q4_window_dot(const thread float4 (&codes)[4], const thread float4 (&x)[4]) {
    return (dot(codes[0], x[0]) + dot(codes[1], x[1])) + (dot(codes[2], x[2]) + dot(codes[3], x[3]));
}

inline float4 tensor_affine_q4_window_biased_codes(uint word) {
    constexpr uint4 masks(0xfu, 0xf0u, 0xf00u, 0xf000u);
    // Every masked value fits exactly in the mantissa of 2^23 (ULP 1).
    return as_type<float4>((uint4(word) & masks) | uint4(0x4b000000)) - 0x1p23f;
}

inline void tensor_affine_q4_window_down_codes(const device uchar* w, thread float4 (&codes)[4]) {
    const auto packed = reinterpret_cast<const device TensorAffineWord*>(w);
    const uint lo = packed[0].value, hi = packed[1].value;
    codes[0] = tensor_affine_q4_window_biased_codes(lo);
    codes[1] = tensor_affine_q4_window_biased_codes(lo >> 16);
    codes[2] = tensor_affine_q4_window_biased_codes(hi);
    codes[3] = tensor_affine_q4_window_biased_codes(hi >> 16);
}

inline float tensor_affine_q4_window_input(const device float4* x, uint block, thread float4 (&scaled)[4]) {
    float sum = 0.f;
#pragma unroll
    for (uint j = 0; j < 4; ++j) {
        const float4 input = x[block * 4 + j];
        sum += dot(input, float4(1.f));
        scaled[j] = input * float4(1.f, 0x1p-4f, 0x1p-8f, 0x1p-12f);
    }
    return sum;
}

// An expert tile serves one position. Each lane streams two adjacent packed
// Q4 words, using one set of affine coefficients for their sixteen values.
template <uint Rows, uint Projections, uint Columns = 0>
inline void tensor_affine_q4_window_rows(const thread TensorAffineWeights (&matrices)[Projections],
                                         const device float4* x, uint expert, uint row, uint lane,
                                         constant TensorAffineParams& p, thread float (&result)[Projections][Rows]) {
    const uint columns = Columns ? Columns : p.columns;
    const uint group_size = Columns ? 64 : p.group_size;
    const uint groups = columns / group_size, stride = columns / 2;
    const uint group_shift = ctz(group_size);
    const ulong first_row = ulong(expert) * p.rows + row;
    if (expert < p.experts) {
        for (uint chunk = 0; chunk < columns / 512; ++chunk) {
            const uint block = 32 * chunk + lane;
            float4 a[4];
            const float sum = tensor_affine_q4_window_input(x, block, a);
            const uint group = (block * 16) >> group_shift;
#pragma unroll
            for (uint m = 0; m < Projections; ++m) {
#pragma unroll
                for (uint r = 0; r < Rows; ++r) {
                    const auto source = first_row + r;
                    const auto i = source * groups + group;
                    const float scale = Columns ? tensor_graph_bf16(matrices[m].scales, i)
                                                : tensor_affine_coefficient(matrices[m].scales, i, p.format);
                    const float bias = Columns ? tensor_graph_bf16(matrices[m].biases, i)
                                               : tensor_affine_coefficient(matrices[m].biases, i, p.format);
                    float4 codes[4];
                    tensor_affine_q4_window_codes(matrices[m].words + source * stride + block * 8, codes);
                    const float code_dot = tensor_affine_q4_window_dot(codes, a);
                    result[m][r] += fma(scale, code_dot, bias * sum);
                }
            }
        }
    }
#pragma unroll
    for (uint m = 0; m < Projections; ++m) {
#pragma unroll
        for (uint r = 0; r < Rows; ++r) {
            const float value = simd_sum(result[m][r]);
            result[m][r] = expert < p.experts ? value : NAN;
        }
    }
}

// Decode each expert's weight block once. Every route keeps the same lane's
// FP32 accumulation sequence and the same SIMD reduction as the one-row path.
template <uint Routes, uint Rows, uint Projections, uint Columns, bool AlignedCoefficients>
inline void
tensor_affine_q4_window_group(const thread TensorAffineWeights (&matrices)[Projections],
                              const thread TensorAffineBatch<Routes>& io, uint expert, uint row, uint lane,
                              constant TensorAffineParams& p, thread float (&result)[Projections][Rows][Routes]) {
    constexpr uint groups = Columns / 64, stride = Columns / 2;
    for (uint chunk = 0; chunk < Columns / 512; ++chunk) {
        const uint block = 32 * chunk + lane;
        float4 a[Routes][4];
        float sums[Routes];
#pragma unroll
        for (uint t = 0; t < Routes; ++t) {
            sums[t] = tensor_affine_q4_window_input(io.x[t], block, a[t]);
        }
#pragma unroll
        for (uint m = 0; m < Projections; ++m) {
#pragma unroll
            for (uint r = 0; r < Rows; ++r) {
                const ulong source = ulong(expert) * p.rows + row + r;
                const auto i = source * groups + block / 4;
                const float scale = AlignedCoefficients
                                        ? float(reinterpret_cast<const device bfloat*>(matrices[m].scales)[i])
                                        : tensor_graph_bf16(matrices[m].scales, i);
                const float bias = AlignedCoefficients
                                       ? float(reinterpret_cast<const device bfloat*>(matrices[m].biases)[i])
                                       : tensor_graph_bf16(matrices[m].biases, i);
                float4 codes[4];
                const auto weights = matrices[m].words + source * stride + block * 8;
                if constexpr (Projections == 1) {
                    tensor_affine_q4_window_down_codes(weights, codes);
                } else {
                    tensor_affine_q4_window_codes(weights, codes);
                }
#pragma unroll
                for (uint t = 0; t < Routes; ++t) {
                    result[m][r][t] += fma(scale, tensor_affine_q4_window_dot(codes, a[t]), bias * sums[t]);
                }
            }
        }
    }
#pragma unroll
    for (uint m = 0; m < Projections; ++m) {
#pragma unroll
        for (uint r = 0; r < Rows; ++r) {
#pragma unroll
            for (uint t = 0; t < Routes; ++t) {
                result[m][r][t] = simd_sum(result[m][r][t]);
            }
        }
    }
}

// Window MoE keeps routed and shared activations in one row. The shared
// gate and shared SwiGLU occupy the first two kinds of blocks in the grid.
kernel void tensor_affine_window_moe_swiglu(
    const device uchar* gw [[buffer(0)]], const device uchar* gs [[buffer(1)]], const device uchar* gb [[buffer(2)]],
    const device uchar* uw [[buffer(3)]], const device uchar* us [[buffer(4)]], const device uchar* ub [[buffer(5)]],
    const device uchar* sgw [[buffer(6)]], const device uchar* sgs [[buffer(7)]], const device uchar* sgb [[buffer(8)]],
    const device uchar* suw [[buffer(9)]], const device uchar* sus [[buffer(10)]],
    const device uchar* sub [[buffer(11)]], const device uchar* rw [[buffer(12)]],
    const device uchar* rs [[buffer(13)]], const device uchar* rb [[buffer(14)]],
    const device float4* x0 [[buffer(15)]], const device float4* x1 [[buffer(16)]],
    const device float4* x2 [[buffer(17)]], const device uint* i0 [[buffer(18)]], const device uint* i1 [[buffer(19)]],
    const device uint* i2 [[buffer(20)]], device float* active [[buffer(21)]], device float* shared_gate [[buffer(22)]],
    device atomic_uint* status [[buffer(23)]], const device float4* x3 [[buffer(24)]],
    const device uint* i3 [[buffer(25)]], constant TensorAffineParams& routed [[buffer(26)]],
    constant TensorAffineParams& shared [[buffer(27)]], constant TensorAffineParams& gate [[buffer(28)]],
    constant uint& bf16_activations [[buffer(29)]], uint2 grid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint token = grid.x, tile = grid.y, tiles = routed.rows / 4;
    const auto x = tensor_select_row(x0, x1, x2, x3, token);
    const uint stride = (routed.slots + 1) * routed.rows;
    auto y = active + token * stride;
    if (tile == 0) {
        if (simd == 0) {
            tensor_affine_rows<8, 1, false, false, 1>(rw, rs, rb, x, shared_gate + token, status, gate, 0, 0, lane);
        }
        return;
    }
    const uint row = ((tile - 1) % tiles) * 4 + simd * 2;
    if (tile <= tiles) {
        const TensorAffineBatch<1> io{{x}, {y + routed.slots * routed.rows}};
        tensor_affine_swiglu_rows<8, 1>(
            {sgw, sgs, sgb}, {suw, sus, sub}, io, status, shared, row, 0, lane, bf16_activations != 0);
        return;
    }
    const uint slot = (tile - 1) / tiles - 1;
    const uint expert = tensor_select_row(i0, i1, i2, i3, token)[slot];
    const TensorAffineWeights matrices[]{{gw, gs, gb}, {uw, us, ub}};
    float result[2][2] = {};
    if (routed.columns == 2048 && routed.group_size == 64 && routed.format == 0) {
        tensor_affine_q4_window_rows<2, 2, 2048>(matrices, x, expert, row, lane, routed, result);
    } else {
        tensor_affine_q4_window_rows(matrices, x, expert, row, lane, routed, result);
    }
    if (lane == 0) {
        y += slot * routed.rows + row;
        for (uint i = 0; i < 2; ++i) {
            tensor_graph_check(result[0][i], status);
            tensor_graph_check(result[1][i], status);
            y[i] = bf16_activations ? tensor_affine_bf16_swiglu(result[0][i], result[1][i])
                                    : tensor_graph_swiglu_value(result[0][i], result[1][i]);
        }
    }
}

template <uint Rows>
inline void
tensor_affine_window_shared_down(TensorAffineWeights w, const device float4* x, constant TensorAffineParams& p,
                                 uint row, uint lane, thread float (&sum)[Rows]) {
    const uint groups = p.columns / p.group_size;
    for (uint block = lane; block < p.columns / 8; block += 32) {
        const float4 lo = x[block * 2], hi = x[block * 2 + 1];
        const float input_sum = dot(lo + hi, float4(1.f));
        const uint group = (block * 8) >> ctz(p.group_size);
#pragma unroll
        for (uint i = 0; i < Rows; ++i) {
            const ulong index = ulong(row + i) * groups + group;
            const float scale = tensor_affine_coefficient(w.scales, index, p.format);
            const float bias = tensor_affine_coefficient(w.biases, index, p.format);
            float4 q0, q1;
            tensor_affine_codes<8>(w.words + ulong(row + i) * p.columns + block * 8, q0, q1);
            sum[i] += fma(scale, dot(q0, lo) + dot(q1, hi), bias * input_sum);
        }
    }
#pragma unroll
    for (uint i = 0; i < Rows; ++i) {
        sum[i] = simd_sum(sum[i]);
    }
}

template <bool Gate, uint Routes, bool AlignedCoefficients>
inline void
tensor_affine_window_group_tile(const thread TensorAffineWeights (&matrices)[Gate ? 2 : 1], const device float4* x0,
                                const device float4* x1, const device float4* x2, const device float4* x3,
                                device float* output, const device uint* indices, uint4 tile, uint row, uint lane,
                                constant TensorAffineParams& p, device atomic_uint* status, bool bf16) {
    constexpr uint rows = Gate ? 2 : 4;
    TensorAffineBatch<Routes> io;
#pragma unroll
    for (uint t = 0; t < Routes; ++t) {
        const uint route = indices[tile.y + t];
        const uint token = route / p.slots;
        const uint slot = token + route;
        io.x[t] = Gate ? tensor_select_row(x0, x1, x2, x3, token) : x0 + slot * (p.columns / 4);
        io.y[t] = output + slot * p.rows + row;
    }
    float result[Gate ? 2 : 1][rows][Routes] = {};
    tensor_affine_q4_window_group<Routes, rows, Gate ? 2 : 1, Gate ? 2048 : 512, AlignedCoefficients>(
        matrices, io, tile.x, row, lane, p, result);
    if (lane == 0) {
#pragma unroll
        for (uint r = 0; r < rows; ++r) {
#pragma unroll
            for (uint t = 0; t < Routes; ++t) {
                const float value = result[0][r][t];
                tensor_graph_check(value, status);
                if constexpr (Gate) {
                    const float up = result[1][r][t];
                    tensor_graph_check(up, status);
                    io.y[t][r] = bf16 ? tensor_affine_bf16_swiglu(value, up) : tensor_graph_swiglu_value(value, up);
                } else {
                    io.y[t][r] = bf16 ? float(bfloat(value)) : value;
                }
            }
        }
    }
}

template <bool Gate, bool AlignedCoefficients = false>
inline void
tensor_affine_window_group_dispatch(const thread TensorAffineWeights (&matrices)[Gate ? 2 : 1], const device float4* x0,
                                    const device float4* x1, const device float4* x2, const device float4* x3,
                                    device float* output, const device uint* indices, uint4 tile, uint row, uint lane,
                                    constant TensorAffineParams& p, device atomic_uint* status, bool bf16) {
    switch (tile.z) {
    case 1:
        tensor_affine_window_group_tile<Gate, 1, AlignedCoefficients>(
            matrices, x0, x1, x2, x3, output, indices, tile, row, lane, p, status, bf16);
        break;
    case 2:
        tensor_affine_window_group_tile<Gate, 2, AlignedCoefficients>(
            matrices, x0, x1, x2, x3, output, indices, tile, row, lane, p, status, bf16);
        break;
    }
}

// Live expert tiles occupy the beginning of the same grid as the four shared
// rows. The group table carries the original route IDs all the way to down.
template <bool AlignedCoefficients>
kernel void tensor_affine_grouped_window_moe_swiglu(
    const device uchar* gw [[buffer(0)]], const device uchar* gs [[buffer(1)]], const device uchar* gb [[buffer(2)]],
    const device uchar* uw [[buffer(3)]], const device uchar* us [[buffer(4)]], const device uchar* ub [[buffer(5)]],
    const device uchar* sgw [[buffer(6)]], const device uchar* sgs [[buffer(7)]], const device uchar* sgb [[buffer(8)]],
    const device uchar* suw [[buffer(9)]], const device uchar* sus [[buffer(10)]],
    const device uchar* sub [[buffer(11)]], const device uchar* rw [[buffer(12)]],
    const device uchar* rs [[buffer(13)]], const device uchar* rb [[buffer(14)]],
    const device float4* x0 [[buffer(15)]], const device float4* x1 [[buffer(16)]],
    const device float4* x2 [[buffer(17)]], const device float4* x3 [[buffer(18)]],
    const device uint* indices [[buffer(19)]], const device uint4* tiles [[buffer(20)]],
    device float* active [[buffer(21)]], device float* shared_gate [[buffer(22)]],
    device atomic_uint* status [[buffer(23)]], constant TensorAffineParams& routed [[buffer(24)]],
    constant TensorAffineParams& shared [[buffer(25)]], constant TensorAffineParams& gate [[buffer(26)]],
    constant uint& bf16 [[buffer(27)]], uint2 grid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint tile = grid.y, count = tiles[0].x;
    const uint row = grid.x * 4 + simd * 2;
    if (tile < count) {
        if (row < routed.rows) {
            const TensorAffineWeights matrices[]{{gw, gs, gb}, {uw, us, ub}};
            tensor_affine_window_group_dispatch<true, AlignedCoefficients>(
                matrices, x0, x1, x2, x3, active, indices, tiles[tile + 1], row, lane, routed, status, bf16 != 0);
        }
    } else if (tile - count < 4) {
        const uint token = tile - count;
        const auto x = tensor_select_row(x0, x1, x2, x3, token);
        if (row >= routed.rows) {
            if (simd == 0) {
                tensor_affine_rows<8, 1, false, false, 1>(rw, rs, rb, x, shared_gate + token, status, gate, 0, 0, lane);
            }
        } else {
            const TensorAffineBatch<1> io{{x}, {active + (token * (routed.slots + 1) + routed.slots) * routed.rows}};
            tensor_affine_swiglu_rows<8, 1>(
                {sgw, sgs, sgb}, {suw, sus, sub}, io, status, shared, row, 0, lane, bf16 != 0);
        }
    }
}

using TensorAffineGroupedWindowSwiGLU =
    void(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*,
         const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*,
         const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*,
         const device float4*, const device float4*, const device float4*, const device float4*, const device uint*,
         const device uint4*, device float*, device float*, device atomic_uint*, constant TensorAffineParams&,
         constant TensorAffineParams&, constant TensorAffineParams&, constant uint&, uint2, uint, uint);
template [[host_name("tensor_affine_grouped_window_moe_swiglu")]]
kernel TensorAffineGroupedWindowSwiGLU tensor_affine_grouped_window_moe_swiglu<false>;
template [[host_name("tensor_affine_grouped_window_moe_swiglu_aligned")]]
kernel TensorAffineGroupedWindowSwiGLU tensor_affine_grouped_window_moe_swiglu<true>;

template <bool AlignedCoefficients>
kernel void
tensor_affine_grouped_window_moe_down(const device uchar* rw [[buffer(0)]], const device uchar* rs [[buffer(1)]],
                                      const device uchar* rb [[buffer(2)]], const device uchar* sw [[buffer(3)]],
                                      const device uchar* ss [[buffer(4)]], const device uchar* sb [[buffer(5)]],
                                      const device float4* active [[buffer(6)]],
                                      const device uint* indices [[buffer(7)]], const device uint4* tiles [[buffer(8)]],
                                      device float* partial [[buffer(9)]], device atomic_uint* status [[buffer(10)]],
                                      constant TensorAffineParams& routed [[buffer(11)]],
                                      constant TensorAffineParams& shared [[buffer(12)]],
                                      constant uint& bf16 [[buffer(13)]], uint2 grid [[threadgroup_position_in_grid]],
                                      uint simd [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    const uint tile = grid.y, count = tiles[0].x, row = grid.x * 16 + simd * 4;
    if (tile < count) {
        const TensorAffineWeights matrices[]{{rw, rs, rb}};
        tensor_affine_window_group_dispatch<false, AlignedCoefficients>(matrices,
                                                                        active,
                                                                        active,
                                                                        active,
                                                                        active,
                                                                        partial,
                                                                        indices,
                                                                        tiles[tile + 1],
                                                                        row,
                                                                        lane,
                                                                        routed,
                                                                        status,
                                                                        bf16 != 0);
    } else if (tile - count < 4) {
        const uint slot = (tile - count) * (routed.slots + 1) + routed.slots;
        float value[4] = {};
        tensor_affine_window_shared_down({sw, ss, sb}, active + slot * (routed.columns / 4), shared, row, lane, value);
        if (lane == 0) {
            for (uint i = 0; i < 4; ++i) {
                tensor_graph_check(value[i], status);
                partial[slot * routed.rows + row + i] = bf16 ? float(bfloat(value[i])) : value[i];
            }
        }
    }
}

using TensorAffineGroupedWindowDown = void(const device uchar*, const device uchar*, const device uchar*,
                                           const device uchar*, const device uchar*, const device uchar*,
                                           const device float4*, const device uint*, const device uint4*, device float*,
                                           device atomic_uint*, constant TensorAffineParams&,
                                           constant TensorAffineParams&, constant uint&, uint2, uint, uint);
template [[host_name("tensor_affine_grouped_window_moe_down")]]
kernel TensorAffineGroupedWindowDown tensor_affine_grouped_window_moe_down<false>;
template [[host_name("tensor_affine_grouped_window_moe_down_aligned")]]
kernel TensorAffineGroupedWindowDown tensor_affine_grouped_window_moe_down<true>;

inline float tensor_hc_injection(float raw);
inline float tensor_hc_round_injection(float raw);
inline float tensor_hc_bf16_residual(float residual, float branch, float injection);

template <typename Partials>
inline float tensor_affine_window_merge(Partials partial, uint stride, const device float* probabilities, uint slots,
                                        float shared_gate, bool bf16) {
    const float shared = partial[slots * stride];
    if (bf16) {
        // Preserve the BF16 activation boundaries of the compatible layers.
        float sums[8] = {};
        for (uint i = 0; i < slots; ++i) {
            const float product = float(bfloat(probabilities[i] * partial[i * stride]));
            sums[i % 8] = float(bfloat(sums[i % 8] + product));
        }
        float sum = sums[0];
        for (uint i = 1; i < 8; ++i) {
            sum = float(bfloat(sum + sums[i]));
        }
        const float gate = tensor_bf16_sigmoid(float(bfloat(shared_gate)));
        return float(bfloat(sum + float(bfloat(gate * shared))));
    }
    float sum = 0.f;
    for (uint i = 0; i < slots; ++i) {
        sum += probabilities[i] * partial[i * stride];
    }
    return sum + tensor_graph_sigmoid(shared_gate) * shared;
}

inline void tensor_affine_window_store(device float* output, const device float* injection, float branch, uint row,
                                       uint width, uint2 flags, device atomic_uint* status) {
    if (flags.y) {
        for (uint stream = 0; stream < 4; ++stream) {
            const uint index = stream * width + row;
            const float result =
                flags.x ? tensor_hc_bf16_residual(output[index], branch, tensor_hc_round_injection(injection[stream]))
                        : output[index] + branch * tensor_hc_injection(injection[stream]);
            output[index] = result;
            tensor_graph_check(result, status);
        }
    } else {
        output[row] = branch;
    }
}

kernel void tensor_affine_grouped_window_moe_merge(
    const device float* partial [[buffer(0)]], const device float* shared_gate [[buffer(1)]],
    const device float* p0 [[buffer(2)]], const device float* p1 [[buffer(3)]], const device float* p2 [[buffer(4)]],
    const device float* p3 [[buffer(5)]], device float* y0 [[buffer(6)]], device float* y1 [[buffer(7)]],
    device float* y2 [[buffer(8)]], device float* y3 [[buffer(9)]], const device float* g0 [[buffer(10)]],
    const device float* g1 [[buffer(11)]], const device float* g2 [[buffer(12)]], const device float* g3 [[buffer(13)]],
    device atomic_uint* status [[buffer(14)]], constant uint4& shape [[buffer(15)]],
    uint2 i [[thread_position_in_grid]]) {
    const uint width = shape.x, slots = shape.y, token = i.y;
    const auto p = tensor_select_row(p0, p1, p2, p3, token);
    const auto y = tensor_select_row(y0, y1, y2, y3, token);
    const auto g = tensor_select_row(g0, g1, g2, g3, token);
    const auto values = partial + token * (slots + 1) * width + i.x;
    const float branch = tensor_affine_window_merge(values, width, p, slots, shared_gate[token], shape.z != 0);
    tensor_affine_window_store(y, g, branch, i.x, width, shape.zw, status);
}

kernel void tensor_affine_window_moe_down(
    const device uchar* rw [[buffer(0)]], const device uchar* rs [[buffer(1)]], const device uchar* rb [[buffer(2)]],
    const device uchar* sw [[buffer(3)]], const device uchar* ss [[buffer(4)]], const device uchar* sb [[buffer(5)]],
    const device float4* active [[buffer(6)]], const device float* shared_gate [[buffer(7)]],
    const device uint* i0 [[buffer(8)]], const device uint* i1 [[buffer(9)]], const device uint* i2 [[buffer(10)]],
    const device float* p0 [[buffer(11)]], const device float* p1 [[buffer(12)]], const device float* p2 [[buffer(13)]],
    device float* y0 [[buffer(14)]], device float* y1 [[buffer(15)]], device float* y2 [[buffer(16)]],
    device atomic_uint* status [[buffer(17)]], const device uint* i3 [[buffer(18)]],
    const device float* p3 [[buffer(19)]], device float* y3 [[buffer(20)]], const device float* g0 [[buffer(21)]],
    const device float* g1 [[buffer(22)]], const device float* g2 [[buffer(23)]], const device float* g3 [[buffer(24)]],
    constant TensorAffineParams& routed [[buffer(25)]], constant TensorAffineParams& shared [[buffer(26)]],
    constant uint2& flags [[buffer(27)]], uint2 grid [[threadgroup_position_in_grid]],
    uint slot [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint token = grid.x, row = grid.y * 4;
    const bool bf16_activations = flags.x != 0;
    const auto x = active + (token * (routed.slots + 1) + slot) * (routed.columns / 4);
    const TensorAffineWeights matrices[]{{rw, rs, rb}};
    float value[1][4] = {};
    if (slot == routed.slots) {
        tensor_affine_window_shared_down({sw, ss, sb}, x, shared, row, lane, value[0]);
    } else {
        const uint expert = tensor_select_row(i0, i1, i2, i3, token)[slot];
        if (routed.columns == 512 && routed.group_size == 64 && routed.format == 0) {
            tensor_affine_q4_window_rows<4, 1, 512>(matrices, x, expert, row, lane, routed, value);
        } else {
            tensor_affine_q4_window_rows(matrices, x, expert, row, lane, routed, value);
        }
    }
    threadgroup float partial[16 * 4];
    if (lane == 0) {
        for (uint i = 0; i < 4; ++i) {
            tensor_graph_check(value[0][i], status);
            partial[slot * 4 + i] = bf16_activations ? float(bfloat(value[0][i])) : value[0][i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (slot == 0 && lane < 4) {
        const auto probability = tensor_select_row(p0, p1, p2, p3, token);
        const auto y = tensor_select_row(y0, y1, y2, y3, token);
        const auto injection = tensor_select_row(g0, g1, g2, g3, token);
        const float branch = tensor_affine_window_merge(
            partial + lane, 4, probability, routed.slots, shared_gate[token], bf16_activations);
        tensor_affine_window_store(y, injection, branch, row + lane, routed.rows, flags, status);
    }
}

kernel void
tensor_affine_q4_window_swiglu(const device uchar* gw [[buffer(0)]], const device uchar* gs [[buffer(1)]],
                               const device uchar* gb [[buffer(2)]], const device uchar* uw [[buffer(3)]],
                               const device uchar* us [[buffer(4)]], const device uchar* ub [[buffer(5)]],
                               const device float4* x0 [[buffer(6)]], const device float4* x1 [[buffer(7)]],
                               device float* y0 [[buffer(8)]], device float* y1 [[buffer(9)]],
                               const device uint* i0 [[buffer(10)]], const device uint* i1 [[buffer(11)]],
                               device atomic_uint* status [[buffer(12)]], constant TensorAffineParams& p [[buffer(13)]],
                               constant uint& split [[buffer(14)]], uint3 grid [[threadgroup_position_in_grid]],
                               uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint token = split ? 0 : grid.x, route = token * p.slots + grid.z;
    const bool second = split && grid.x != 0;
    const uint expert = (second ? i1 : i0)[route];
    const uint row = grid.y * 4 + simd * 2;
    const auto x = (second ? x1 : x0) + token * (p.columns / 4);
    const TensorAffineWeights matrices[]{{gw, gs, gb}, {uw, us, ub}};
    float result[2][2] = {};
    tensor_affine_q4_window_rows(matrices, x, expert, row, lane, p, result);
    if (lane == 0) {
        auto y = (second ? y1 : y0) + route * p.rows + row;
        for (uint i = 0; i < 2; ++i) {
            tensor_graph_check(result[0][i], status);
            tensor_graph_check(result[1][i], status);
            y[i] = tensor_graph_swiglu_value(result[0][i], result[1][i]);
        }
    }
}

kernel void
tensor_affine_q4_window_down(const device uchar* w [[buffer(0)]], const device uchar* s [[buffer(1)]],
                             const device uchar* b [[buffer(2)]], const device float4* x0 [[buffer(3)]],
                             const device uint* i0 [[buffer(4)]], const device float* p0 [[buffer(5)]],
                             device float* y0 [[buffer(6)]], const device float4* x1 [[buffer(7)]],
                             const device uint* i1 [[buffer(8)]], const device float* p1 [[buffer(9)]],
                             device float* y1 [[buffer(10)]], device atomic_uint* status [[buffer(11)]],
                             constant TensorAffineParams& p [[buffer(12)]], constant uint& split [[buffer(13)]],
                             uint2 grid [[threadgroup_position_in_grid]], uint slot [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    const uint token = split ? 0 : grid.x, route = token * p.slots + slot, row = grid.y * 4;
    const bool second = split && grid.x != 0;
    const uint expert = (second ? i1 : i0)[route];
    const auto x = (second ? x1 : x0) + route * (p.columns / 4);
    const TensorAffineWeights matrices[]{{w, s, b}};
    float result[1][4] = {};
    tensor_affine_q4_window_rows(matrices, x, expert, row, lane, p, result);
    threadgroup float values[16 * 4];
    if (lane == 0) {
        for (uint i = 0; i < 4; ++i) {
            tensor_graph_check(result[0][i], status);
            values[slot * 4 + i] = result[0][i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (slot == 0 && lane < 4) {
        const auto probability = (second ? p1 : p0) + token * p.slots;
        float sum = 0.f;
        for (uint i = 0; i < p.slots; ++i) {
            sum += probability[i] * values[i * 4 + lane];
        }
        auto y = (second ? y1 : y0) + token * p.rows + row;
        y[lane] = sum;
    }
}

template <bool Pack>
inline void tensor_graph_transfer_rows(device uint* matrix, device uint* r0, device uint* r1, device uint* r2,
                                       device uint* r3, device uint* r4, device uint* r5, device uint* r6,
                                       device uint* r7, uint columns, uint2 element) {
    if (element.x >= columns) {
        return;
    }
    const device uint* const rows_in[8] = {r0, r1, r2, r3, r4, r5, r6, r7};
    device uint* const rows_out[8] = {r0, r1, r2, r3, r4, r5, r6, r7};
    const auto offset = element.y * columns + element.x;
    if constexpr (Pack) {
        matrix[offset] = rows_in[element.y][element.x];
    } else {
        rows_out[element.y][element.x] = matrix[offset];
    }
}

#define TENSOR_TRANSFER_ROWS(Name, Pack)                                                                               \
    kernel void tensor_##Name(device uint* matrix [[buffer(0)]],                                                       \
                              device uint* r0 [[buffer(1)]],                                                           \
                              device uint* r1 [[buffer(2)]],                                                           \
                              device uint* r2 [[buffer(3)]],                                                           \
                              device uint* r3 [[buffer(4)]],                                                           \
                              device uint* r4 [[buffer(5)]],                                                           \
                              device uint* r5 [[buffer(6)]],                                                           \
                              device uint* r6 [[buffer(7)]],                                                           \
                              device uint* r7 [[buffer(8)]],                                                           \
                              constant uint& columns [[buffer(9)]],                                                    \
                              uint2 element [[thread_position_in_grid]]) {                                             \
        tensor_graph_transfer_rows<Pack>(matrix, r0, r1, r2, r3, r4, r5, r6, r7, columns, element);                    \
    }
TENSOR_TRANSFER_ROWS(pack_rows, true)
TENSOR_TRANSFER_ROWS(unpack_rows, false)
#undef TENSOR_TRANSFER_ROWS

// tiles[0].x holds the tile count. Subsequent records hold
// (expert, first index, route count). Each route retains its original slot.
inline void tensor_group_expert_routes_impl(const device uint* ids, device uint* indices, device uint4* tiles,
                                            device atomic_uint* status, uint4 shape, uint thread_id,
                                            threadgroup atomic_uint* counts, threadgroup uint* starts) {
    uint ranks[32];
    const uint routes = shape.x, experts = shape.y, tile_width = shape.z;
    atomic_store_explicit(counts + thread_id, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = thread_id; i < routes; i += 256) {
        const uint expert = ids[i];
        if (expert < experts) {
            ranks[i / 256] = atomic_fetch_add_explicit(counts + expert, 1u, memory_order_relaxed);
        } else {
            atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (thread_id == 0) {
        uint start = 0, tile = 1;
        for (uint expert = 0; expert < experts; ++expert) {
            const uint count = atomic_load_explicit(counts + expert, memory_order_relaxed);
            starts[expert] = start;
            for (uint offset = 0; offset < count; offset += tile_width) {
                tiles[tile++] = uint4(expert, start + offset, min(tile_width, count - offset), 0);
            }
            start += count;
        }
        tiles[0] = uint4(tile - 1, 0, 0, 0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = thread_id; i < routes; i += 256) {
        const uint expert = ids[i];
        if (expert < experts) {
            const uint position = starts[expert] + ranks[i / 256];
            indices[position] = i;
        }
    }
}

kernel void
tensor_group_expert_routes(const device uint* ids [[buffer(0)]], device uint* indices [[buffer(1)]],
                           device uint4* tiles [[buffer(2)]], device atomic_uint* status [[buffer(3)]],
                           constant uint4& shape [[buffer(4)]], uint thread_id [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint counts[256];
    threadgroup uint starts[256];
    tensor_group_expert_routes_impl(ids, indices, tiles, status, shape, thread_id, counts, starts);
}

// For at most one SIMD of routes, derive each tile's owner and prefix offsets
// without a threadgroup histogram. Records keep the original output slots.
template <uint TileWidth>
inline void tensor_group_small_expert_routes_impl(uint expert, device uint* indices, device uint4* tiles,
                                                  device atomic_uint* status, uint2 shape, uint lane) {
    const bool valid = expert < shape.y;
    uint rank = 0, count = 0, owner = lane;
    for (uint i = 0; i < shape.x; ++i) {
        const uint candidate = simd_shuffle(expert, i);
        if (valid && candidate == expert) {
            if (i <= lane && count % TileWidth == 0) {
                owner = i;
            }
            rank += uint(i < lane);
            ++count;
        }
    }
    const uint within_tile = rank % TileWidth;
    const uint tile_size = valid && within_tile == 0 ? min(TileWidth, count - rank) : 0;
    const uint tile_id = simd_prefix_exclusive_sum(uint(tile_size != 0));
    const uint offset = simd_prefix_exclusive_sum(tile_size);
    const uint start = simd_shuffle(offset, owner);
    const uint tile_count = simd_sum(uint(tile_size != 0));
    if (tile_size) {
        tiles[tile_id + 1] = uint4(expert, offset, tile_size, 0);
    }
    if (valid) {
        indices[start + within_tile] = lane;
    } else if (lane < shape.x) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
    }
    if (lane == 0) {
        tiles[0] = uint4(tile_count, 0, 0, 0);
    }
}

kernel void
tensor_group_small_expert_routes(const device uint* ids [[buffer(0)]], device uint* indices [[buffer(1)]],
                                 device uint4* tiles [[buffer(2)]], device atomic_uint* status [[buffer(3)]],
                                 constant uint4& shape [[buffer(4)]], uint lane [[thread_index_in_simdgroup]]) {
    tensor_group_small_expert_routes_impl<4>(
        lane < shape.x ? ids[lane] : UINT_MAX, indices, tiles, status, shape.xy, lane);
}

kernel void
tensor_group_window_expert_routes(const device uint* i0 [[buffer(0)]], const device uint* i1 [[buffer(1)]],
                                  const device uint* i2 [[buffer(2)]], const device uint* i3 [[buffer(3)]],
                                  device uint* indices [[buffer(4)]], device uint4* tiles [[buffer(5)]],
                                  device atomic_uint* status [[buffer(6)]], constant uint2& shape [[buffer(7)]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    const uint routes = shape.x * 4;
    const uint expert = lane < routes ? tensor_select_row(i0, i1, i2, i3, lane / shape.x)[lane % shape.x] : UINT_MAX;
    // Two routes per SIMD tile keep the unpacked weights and both FP32 dots in registers.
    tensor_group_small_expert_routes_impl<2>(expert, indices, tiles, status, uint2(routes, shape.y), lane);
}

template <bool Native>
kernel void
tensor_group_expert_routes_inverse(const device uint* ids [[buffer(0)]], device uint* indices [[buffer(1)]],
                                   device uint* tiles [[buffer(2)]], device atomic_uint* status [[buffer(3)]],
                                   device uint* inverse [[buffer(4)]], constant uint4& shape [[buffer(6)]],
                                   device uint* grid [[buffer(5)]], constant uint& columns [[buffer(7)]],
                                   uint thread_id [[thread_index_in_threadgroup]],
                                   uint simd [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint counts[256];
    threadgroup uint starts[256];
    threadgroup uint2 simd_totals[8];
    const uint routes = shape.x, experts = shape.y, tile_width = shape.z;
    atomic_store_explicit(counts + thread_id, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint route = thread_id; route < routes; route += 256) {
        const uint expert = ids[route];
        if (expert < experts) {
            atomic_fetch_add_explicit(counts + expert, 1u, memory_order_relaxed);
        } else {
            inverse[route] = UINT_MAX;
            atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint count = atomic_load_explicit(counts + thread_id, memory_order_relaxed);
    atomic_store_explicit(counts + thread_id, 0u, memory_order_relaxed);
    // Scan row and tile extents in expert order, one expert per lane.
    const uint2 extent(count, (count + tile_width - 1) / tile_width);
    uint2 start = simd_prefix_exclusive_sum(extent);
    if (lane == 31) {
        simd_totals[simd] = start + extent;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < simd; ++i) {
        start += simd_totals[i];
    }
    starts[thread_id] = start.x;
    if (thread_id == 255) {
        const uint routed = start.y + extent.y;
        if constexpr (Native) {
            const uint shared = (shape.w + tile_width - 1) / tile_width;
            const uint total = routed + shared;
            grid[0] = grid[1] = grid[3] = grid[6] = total;
            grid[2] = columns >> 16;
            grid[5] = columns & 65535u;
            grid[4] = grid[7] = 1;
            for (uint i = 8; i < 20; ++i) {
                grid[i] = 0;
            }
            for (uint i = 0; i < shared; ++i) {
                const uint at = 3 * (routed + i), row = i * tile_width;
                tiles[at] = experts;
                tiles[at + 1] = min(tile_width, shape.w - row);
                tiles[at + 2] = routes + row;
            }
        } else {
            tiles[0] = routed;
            tiles[1] = tiles[2] = tiles[3] = 0;
        }
    }
    for (uint i = 0; i < extent.y; ++i) {
        const uint row = i * tile_width;
        const uint at = Native ? 3 * (start.y + i) : 4 * (start.y + i + 1);
        tiles[at] = thread_id;
        tiles[at + (Native ? 2 : 1)] = start.x + row;
        tiles[at + (Native ? 1 : 2)] = min(tile_width, count - row);
        if constexpr (!Native) {
            tiles[at + 3] = 0;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Restore route-slot order through the inverse map, regardless of scatter order within an expert.
    for (uint route = thread_id; route < routes; route += 256) {
        const uint expert = ids[route];
        if (expert < experts) {
            const uint position = starts[expert] + atomic_fetch_add_explicit(counts + expert, 1u, memory_order_relaxed);
            indices[position] = route;
            inverse[route] = position;
        }
    }
}
template [[host_name("tensor_group_expert_routes_inverse")]]
kernel void tensor_group_expert_routes_inverse<false>(const device uint*, device uint*, device uint*,
                                                      device atomic_uint*, device uint*, constant uint4&, device uint*,
                                                      constant uint&, uint, uint, uint);

template [[host_name("tensor_group_expert_routes_grid")]]
kernel void
tensor_group_expert_routes_inverse<true>(const device uint*, device uint*, device uint*, device atomic_uint*,
                                         device uint*, constant uint4&, device uint*, constant uint&, uint, uint, uint);


template <uint Bits, uint Count>
inline void
tensor_affine_gather_tile(const device uchar* w, const device uchar* s, const device uchar* b, const device float4* x,
                          device float* y, device atomic_uint* status, const device uint* indices,
                          constant TensorAffineParams& p, uint row, uint lane, uint4 tile) {
    TensorAffineBatch<Count> io;
    for (uint t = 0; t < Count; ++t) {
        const uint slot = indices[tile.y + min(t, tile.z - 1)];
        const uint input = p.per_slot_input ? slot : slot / p.slots;
        io.x[t] = x + input * (p.columns / 4);
        io.y[t] = y + slot * p.rows;
    }
    tensor_affine_rows<Bits, Count, false, true>(
        w, s, b, x, y, status, p, row, tile.x, lane, nullptr, nullptr, &io, tile.z);
}

inline void tensor_affine_q6_aligned_codes(const device ushort* source, thread float4& first, thread float4& second) {
    const uint low = uint(source[0]) | (uint(source[1]) << 16);
    const uint high = source[2];
    constexpr uint4 shifts(0, 6, 12, 18);
    // 1024 through 1087 are exact FP16 integers.
    const auto lo = ushort4((uint4(low) >> shifts) & 63u) | ushort4(0x6400u);
    const auto hi = ushort4((uint4((low >> 24) | (high << 8)) >> shifts) & 63u) | ushort4(0x6400u);
    first = float4(as_type<half4>(lo) - half4(1024.f));
    second = float4(as_type<half4>(hi) - half4(1024.f));
}

// Each lane still accumulates the same sequence of eight-code blocks.
template <uint Tokens, uint Rows = 4, uint Bits = 8, bool AlignedQ6 = false>
inline void
tensor_affine_ordered_tile(const device uchar* packed, const device uchar* scales, const device uchar* biases,
                           const device float4* input, device float* output, device atomic_uint* status,
                           constant TensorAffineParams& p, uint2 grid, uint simd, uint lane) {
    constexpr uint tokens = Tokens, rows = Rows;
    const uint row = (grid.x * 4 + simd) * rows;
    const uint start = grid.y * tokens;
    if (row >= p.rows) {
        return;
    }
    const uint columns = Bits == 6 ? 2048 : p.columns;
    const uint input_stride = columns / 4;
    const uint coeff_stride = columns / (Bits == 6 ? 64 : p.group_size);
    const uint group_shift = Bits == 6 ? 6 : ctz(p.group_size);
    const uint weight_stride = columns / 8 * Bits;
    const uint active = min(tokens, p.tokens - start);
    const auto x = input + start * input_stride;
    auto y = output + start * p.rows;
    const auto w = packed + ulong(row) * weight_stride;
    float sums[tokens][rows] = {};
    for (uint block = lane; block < columns / 8; block += 32) {
        const uint group = (block * 8) >> group_shift;
        float4 q0[rows], q1[rows];
        float scale[rows], bias[rows];
#pragma clang loop unroll(full)
        for (uint r = 0; r < rows; ++r) {
            const uint target = min(row + r, p.rows - 1);
            const auto codes = w + (target - row) * weight_stride + block * Bits;
            const ulong index = ulong(target) * coeff_stride + group;
            if constexpr (AlignedQ6) {
                tensor_affine_q6_aligned_codes(reinterpret_cast<const device ushort*>(codes), q0[r], q1[r]);
                scale[r] = as_type<float>(uint(reinterpret_cast<const device ushort*>(scales)[index]) << 16);
                bias[r] = as_type<float>(uint(reinterpret_cast<const device ushort*>(biases)[index]) << 16);
            } else {
                tensor_affine_codes<Bits>(codes, q0[r], q1[r]);
                scale[r] = tensor_affine_coefficient(scales, index, Bits == 6 ? 0 : p.format);
                bias[r] = tensor_affine_coefficient(biases, index, Bits == 6 ? 0 : p.format);
            }
        }
#pragma clang loop unroll(full)
        for (uint t = 0; t < tokens; ++t) {
            const uint source = min(t, active - 1) * input_stride + block * 2;
            const float4 first = x[source], second = x[source + 1];
            const float input_sum = dot(first + second, float4(1.f));
#pragma clang loop unroll(full)
            for (uint r = 0; r < rows; ++r) {
                const float codes = dot(q0[r], first) + dot(q1[r], second);
                sums[t][r] += fma(scale[r], codes, bias[r] * input_sum);
            }
        }
    }
#pragma clang loop unroll(full)
    for (uint r = 0; r < rows; ++r) {
#pragma clang loop unroll(full)
        for (uint t = 0; t < tokens; ++t) {
            float value = simd_sum(sums[t][r]);
            if (lane == 0 && row + r < p.rows && t < active) {
                tensor_graph_check(value, status);
                if (p.scaled_silu) {
                    value *= 0.25f;
                    value *= tensor_graph_sigmoid(value);
                }
                y[t * p.rows + row + r] = value;
            }
        }
    }
}

kernel void
tensor_affine_matmul_q8_narrow(const device uchar* w [[buffer(0)]], const device uchar* s [[buffer(1)]],
                               const device uchar* b [[buffer(2)]], const device float4* x [[buffer(3)]],
                               device float* y [[buffer(4)]], device atomic_uint* status [[buffer(5)]],
                               constant TensorAffineParams& p [[buffer(6)]],
                               uint2 tile [[threadgroup_position_in_grid]],
                               uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    tensor_affine_ordered_tile<4, 1>(w, s, b, x, y, status, p, tile, simd, lane);
}

kernel void
tensor_affine_short_q6_ordered(const device uchar* w [[buffer(0)]], const device uchar* s [[buffer(1)]],
                               const device uchar* b [[buffer(2)]], const device float4* x [[buffer(3)]],
                               device float* y [[buffer(4)]], device atomic_uint* status [[buffer(5)]],
                               constant TensorAffineParams& p [[buffer(6)]],
                               uint2 tile [[threadgroup_position_in_grid]],
                               uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    if (p.tokens <= 4) {
        tensor_affine_ordered_tile<4, 4, 6>(w, s, b, x, y, status, p, tile, simd, lane);
    } else {
        tensor_affine_ordered_tile<8, 2, 6>(w, s, b, x, y, status, p, tile, simd, lane);
    }
}

kernel void tensor_affine_q6_ordered_four_aligned(
    const device uchar* w [[buffer(0)]], const device uchar* s [[buffer(1)]], const device uchar* b [[buffer(2)]],
    const device float4* x [[buffer(3)]], device float* y [[buffer(4)]], device atomic_uint* status [[buffer(5)]],
    constant TensorAffineParams& p [[buffer(6)]], uint2 tile [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    tensor_affine_ordered_tile<4, 4, 6, true>(w, s, b, x, y, status, p, tile, simd, lane);
}

template <uint Bits, uint Count>
inline void tensor_affine_dense_tile(const device uchar* w, const device uchar* s, const device uchar* b,
                                     const device float4* x, device float* y, device atomic_uint* status,
                                     constant TensorAffineParams& p, uint2 tile, uint simd, uint lane) {
    constexpr uint rows = Count == 8 ? 2 : 4;
    const uint base = tile.y * Count, row = (tile.x * 4 + simd) * rows;
    const uint count = min(Count, p.tokens - base);
    if (count == Count) {
        tensor_affine_rows<Bits, Count, false, false>(
            w, s, b, x + base * (p.columns / 4), y + base * p.rows, status, p, row, 0, lane);
    } else {
        TensorAffineBatch<Count> io;
        for (uint t = 0; t < Count; ++t) {
            const uint token = base + min(t, count - 1);
            io.x[t] = x + token * (p.columns / 4);
            io.y[t] = y + token * p.rows;
        }
        tensor_affine_rows<Bits, Count, false, true>(
            w, s, b, x, y, status, p, row, 0, lane, nullptr, nullptr, &io, count);
    }
}

#define TENSOR_AFFINE_MATRIX(Bits)                                                                                     \
    kernel void tensor_affine_matmul_q##Bits(const device uchar* w [[buffer(0)]],                                      \
                                             const device uchar* s [[buffer(1)]],                                      \
                                             const device uchar* b [[buffer(2)]],                                      \
                                             const device float4* x [[buffer(3)]],                                     \
                                             device float* y [[buffer(4)]],                                            \
                                             device atomic_uint* status [[buffer(5)]],                                 \
                                             constant TensorAffineParams& p [[buffer(6)]],                             \
                                             uint2 tile [[threadgroup_position_in_grid]],                              \
                                             uint simd [[simdgroup_index_in_threadgroup]],                             \
                                             uint lane [[thread_index_in_simdgroup]]) {                                \
        if constexpr (Bits == 8) {                                                                                     \
            if (p.tokens <= 4) {                                                                                       \
                tensor_affine_ordered_tile<4>(w, s, b, x, y, status, p, tile, simd, lane);                             \
            } else {                                                                                                   \
                tensor_affine_ordered_tile<8>(w, s, b, x, y, status, p, tile, simd, lane);                             \
            }                                                                                                          \
        } else if (p.tokens <= 4) {                                                                                    \
            tensor_affine_dense_tile<Bits, 4>(w, s, b, x, y, status, p, tile, simd, lane);                             \
        } else {                                                                                                       \
            tensor_affine_dense_tile<Bits, 8>(w, s, b, x, y, status, p, tile, simd, lane);                             \
        }                                                                                                              \
    }                                                                                                                  \
    kernel void tensor_affine_grouped_q##Bits(const device uchar* w [[buffer(0)]],                                     \
                                              const device uchar* s [[buffer(1)]],                                     \
                                              const device uchar* b [[buffer(2)]],                                     \
                                              const device float4* x [[buffer(3)]],                                    \
                                              device float* y [[buffer(4)]],                                           \
                                              device atomic_uint* status [[buffer(5)]],                                \
                                              const device uint* indices [[buffer(6)]],                                \
                                              const device uint4* tiles [[buffer(7)]],                                 \
                                              constant TensorAffineParams& p [[buffer(8)]],                            \
                                              uint2 grid [[threadgroup_position_in_grid]],                             \
                                              uint simd [[simdgroup_index_in_threadgroup]],                            \
                                              uint lane [[thread_index_in_simdgroup]]) {                               \
        if (grid.y >= tiles[0].x) {                                                                                    \
            return;                                                                                                    \
        }                                                                                                              \
        const auto tile = tiles[grid.y + 1];                                                                           \
        const uint row = (grid.x * 4 + simd) * 4;                                                                      \
        if (tile.z == 1) {                                                                                             \
            tensor_affine_gather_tile<Bits, 1>(w, s, b, x, y, status, indices, p, row, lane, tile);                    \
        } else if (tile.z == 2) {                                                                                      \
            tensor_affine_gather_tile<Bits, 2>(w, s, b, x, y, status, indices, p, row, lane, tile);                    \
        } else if (tile.z == 3) {                                                                                      \
            tensor_affine_gather_tile<Bits, 3>(w, s, b, x, y, status, indices, p, row, lane, tile);                    \
        } else {                                                                                                       \
            tensor_affine_gather_tile<Bits, 4>(w, s, b, x, y, status, indices, p, row, lane, tile);                    \
        }                                                                                                              \
    }
TENSOR_AFFINE_MATRIX(4)
TENSOR_AFFINE_MATRIX(5)
TENSOR_AFFINE_MATRIX(6)
TENSOR_AFFINE_MATRIX(8)
#undef TENSOR_AFFINE_MATRIX

template <uint Bits, bool Routed, bool Aligned = false, uint Rows = 32, bool Staged = false, bool Partial = false,
          uint Tokens = 32, bool Compact = false, bool DenseBf16 = false>
inline void tensor_affine_mma_tile(const device uchar* w, const device uchar* scales, const device uchar* biases,
                                   const device float4* input, device float* output, device atomic_uint* status,
                                   const device uint* indices, constant TensorAffineParams& p, uint4 tile, uint column,
                                   uint thread_id, uint simd, threadgroup bfloat* a, threadgroup bfloat* b,
                                   threadgroup float* result, threadgroup uint* input_rows,
                                   threadgroup uint* output_rows, uint first_k = 0, uint last_k = 0) {
    constexpr uint tokens = Routed ? 16 : Tokens, rows = Rows, depth = 32, pitch = 40;
    constexpr uint token_fragments = Routed ? 2 : tokens / 16;
    constexpr uint fragments = rows / 16;
    constexpr uint threads = Routed ? 64 : 128;
    using Operand = simdgroup_matrix<bfloat, 8, 8>;
    const uint token_quad = (simd / 2) * (tokens / 2), row_quad = (simd % 2) * (rows / 2);
    simdgroup_float8x8 sums[token_fragments][fragments];
#pragma unroll
    for (uint i = 0; i < token_fragments; ++i) {
#pragma unroll
        for (uint j = 0; j < fragments; ++j) {
            sums[i][j] = make_filled_simdgroup_matrix<float, 8>(0.f);
        }
    }
    if constexpr (!Aligned) {
        if (thread_id < tile.z) {
            const uint route = Routed ? indices[tile.y + thread_id] : tile.y + thread_id;
            output_rows[thread_id] = route;
            input_rows[thread_id] = Routed && !p.per_slot_input ? route / p.slots : route;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint packed_stride = p.columns / 8 * Bits, coeff_stride = p.columns / (Aligned ? 64 : p.group_size);
    const uint end = Partial ? last_k : p.columns;
    for (uint base = first_k; base < end; base += depth) {
        for (uint i = thread_id * 4; i < tokens * depth; i += threads * 4) {
            const uint token = i / depth, k = i % depth;
            bfloat4 value = bfloat4(0);
            if (token < tile.z && (Aligned || base + k < p.columns)) {
                const uint source_row = Aligned ? tile.y + token : input_rows[token];
                const ulong index = ulong(source_row) * (p.columns / 4) + (base + k) / 4;
                if constexpr (Staged) {
                    value = reinterpret_cast<const device bfloat4*>(input)[index];
                } else {
                    value = bfloat4(input[index]);
                }
            }
            *reinterpret_cast<threadgroup bfloat4*>(a + token * pitch + k) = value;
        }
        if constexpr (DenseBf16) {
            for (uint i = thread_id * 4; i < rows * depth; i += threads * 4) {
                const uint row = i / depth, k = i % depth;
                const ulong source = ulong(column + row) * p.columns + base + k;
                const bfloat4 values(bfloat(tensor_graph_bf16(w, source)),
                                     bfloat(tensor_graph_bf16(w, source + 1)),
                                     bfloat(tensor_graph_bf16(w, source + 2)),
                                     bfloat(tensor_graph_bf16(w, source + 3)));
                *reinterpret_cast<threadgroup bfloat4*>(b + row * pitch + k) = values;
            }
        } else if constexpr (Aligned) {
            for (uint i = thread_id; i < rows * (depth / 16); i += threads) {
                const uint row = i / (depth / 16), k = (i % (depth / 16)) * 16;
                const ulong weight_row = column + row;
                const ulong coeff = weight_row * coeff_stride + base / 64;
                const device uchar* packed = w + weight_row * packed_stride + (base + k) / 8 * Bits;
                const float4 scale = tensor_affine_coefficient(scales, coeff, 0);
                const float4 bias = tensor_affine_coefficient(biases, coeff, 0);
                threadgroup bfloat4* target = reinterpret_cast<threadgroup bfloat4*>(b + row * pitch + k);
                tensor_affine_dequantize16_bf16<Bits>(packed, scale, bias, target);
            }
        } else {
            for (uint i = thread_id * 8; i < rows * depth; i += threads * 8) {
                const uint row = i / depth, k = i % depth;
                float4 low = 0.f, high = 0.f;
                if (column + row < p.rows && base + k < p.columns) {
                    const ulong weight_row = ulong(tile.x) * p.rows + column + row;
                    tensor_affine_codes<Bits>(w + weight_row * packed_stride + (base + k) / 8 * Bits, low, high);
                    const ulong coeff = weight_row * coeff_stride + (base + k) / p.group_size;
                    const float scale = tensor_affine_coefficient(scales, coeff, p.format);
                    const float bias = tensor_affine_coefficient(biases, coeff, p.format);
                    low = fma(float4(scale), low, float4(bias));
                    high = fma(float4(scale), high, float4(bias));
                }
                threadgroup bfloat4* target = reinterpret_cast<threadgroup bfloat4*>(b + row * pitch + k);
                target[0] = bfloat4(low);
                target[1] = bfloat4(high);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
        for (uint k = 0; k < depth; k += 8) {
            Operand lhs[token_fragments], rhs[fragments];
#pragma unroll
            for (uint j = 0; j < token_fragments; ++j) {
                simdgroup_load(lhs[j], a + (token_quad + j * 8) * pitch + k, pitch);
            }
#pragma unroll
            for (uint j = 0; j < fragments; ++j) {
                simdgroup_load(rhs[j], b + (row_quad + j * 8) * pitch + k, pitch, ulong2(0), true);
            }
#pragma unroll
            for (uint i = 0; i < token_fragments; ++i) {
#pragma unroll
                for (uint j = 0; j < fragments; ++j) {
                    simdgroup_multiply_accumulate(sums[i][j], lhs[i], rhs[j], sums[i][j]);
                }
            }
        }
        if (!Aligned || base + depth < end) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if constexpr (Aligned) {
        const uint2 lane = tensor_mma_result_coordinates(thread_id % 32);
#pragma unroll
        for (uint i = 0; i < token_fragments; ++i) {
            const uint token = token_quad + i * 8 + lane.y;
            if (token >= tile.z) {
                continue;
            }
            const ulong row = ulong(tile.y + token) * p.rows;
#pragma unroll
            for (uint j = 0; j < fragments; ++j) {
                float2 value(sums[i][j].thread_elements()[0], sums[i][j].thread_elements()[1]);
                if constexpr (!Partial) {
                    value = float2(bfloat2(value));
                    if (p.scaled_silu) {
                        value *= 0.25f;
                        if (p.scaled_silu == 2) {
                            value = float2(bfloat2(value));
                            value = float2(bfloat(value.x * tensor_bf16_sigmoid(value.x)),
                                           bfloat(value.y * tensor_bf16_sigmoid(value.y)));
                        } else {
                            value = float2(bfloat(value.x * tensor_graph_sigmoid(value.x)),
                                           bfloat(value.y * tensor_graph_sigmoid(value.y)));
                        }
                    }
                }
                tensor_graph_check(value.x, status);
                tensor_graph_check(value.y, status);
                const ulong at = (row + column + row_quad + j * 8 + lane.x) / 2;
                if constexpr (Compact) {
                    reinterpret_cast<device bfloat2*>(output)[at] = bfloat2(value);
                } else {
                    reinterpret_cast<device float2*>(output)[at] = value;
                }
            }
        }
        return;
    }
#pragma unroll
    for (uint i = 0; i < 2; ++i) {
#pragma unroll
        for (uint j = 0; j < 2; ++j) {
            simdgroup_store(sums[i][j], result + (token_quad + i * 8) * rows + row_quad + j * 8, rows);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = thread_id; i < tile.z * rows; i += threads) {
        const uint row = column + i % rows;
        if (row < p.rows) {
            float value = result[i];
            tensor_graph_check(value, status);
            if (p.scaled_silu) {
                value *= 0.25f;
                value *= tensor_graph_sigmoid(value);
            }
            output[ulong(output_rows[i / rows]) * p.rows + row] = value;
        }
    }
}

#define TENSOR_AFFINE_MMA(Bits)                                                                                        \
    kernel void tensor_affine_matmul_mma_q##Bits(const device uchar* w [[buffer(0)]],                                  \
                                                 const device uchar* s [[buffer(1)]],                                  \
                                                 const device uchar* b [[buffer(2)]],                                  \
                                                 const device float4* x [[buffer(3)]],                                 \
                                                 device float* y [[buffer(4)]],                                        \
                                                 device atomic_uint* status [[buffer(5)]],                             \
                                                 constant TensorAffineParams& p [[buffer(6)]],                         \
                                                 uint2 grid [[threadgroup_position_in_grid]],                          \
                                                 uint thread_id [[thread_index_in_threadgroup]],                       \
                                                 uint simd [[simdgroup_index_in_threadgroup]]) {                       \
        const uint start = grid.y * 32;                                                                                \
        threadgroup bfloat a[32 * 40], weights[32 * 40];                                                               \
        threadgroup float result[32 * 32];                                                                             \
        threadgroup uint input_rows[32], output_rows[32];                                                              \
        tensor_affine_mma_tile<Bits, false>(w,                                                                         \
                                            s,                                                                         \
                                            b,                                                                         \
                                            x,                                                                         \
                                            y,                                                                         \
                                            status,                                                                    \
                                            nullptr,                                                                   \
                                            p,                                                                         \
                                            uint4(0, start, min(32u, p.tokens - start), 0),                            \
                                            grid.x * 32,                                                               \
                                            thread_id,                                                                 \
                                            simd,                                                                      \
                                            a,                                                                         \
                                            weights,                                                                   \
                                            result,                                                                    \
                                            input_rows,                                                                \
                                            output_rows);                                                              \
    }                                                                                                                  \
    kernel void tensor_affine_grouped_mma_q##Bits(const device uchar* w [[buffer(0)]],                                 \
                                                  const device uchar* s [[buffer(1)]],                                 \
                                                  const device uchar* b [[buffer(2)]],                                 \
                                                  const device float4* x [[buffer(3)]],                                \
                                                  device float* y [[buffer(4)]],                                       \
                                                  device atomic_uint* status [[buffer(5)]],                            \
                                                  const device uint* indices [[buffer(6)]],                            \
                                                  const device uint4* tiles [[buffer(7)]],                             \
                                                  constant TensorAffineParams& p [[buffer(8)]],                        \
                                                  uint2 grid [[threadgroup_position_in_grid]],                         \
                                                  uint thread_id [[thread_index_in_threadgroup]],                      \
                                                  uint simd [[simdgroup_index_in_threadgroup]]) {                      \
        if (grid.y >= tiles[0].x) {                                                                                    \
            return;                                                                                                    \
        }                                                                                                              \
        threadgroup bfloat a[16 * 40], weights[32 * 40];                                                               \
        threadgroup float result[16 * 32];                                                                             \
        threadgroup uint input_rows[16], output_rows[16];                                                              \
        tensor_affine_mma_tile<Bits, true>(w,                                                                          \
                                           s,                                                                          \
                                           b,                                                                          \
                                           x,                                                                          \
                                           y,                                                                          \
                                           status,                                                                     \
                                           indices,                                                                    \
                                           p,                                                                          \
                                           tiles[grid.y + 1],                                                          \
                                           grid.x * 32,                                                                \
                                           thread_id,                                                                  \
                                           simd,                                                                       \
                                           a,                                                                          \
                                           weights,                                                                    \
                                           result,                                                                     \
                                           input_rows,                                                                 \
                                           output_rows);                                                               \
    }

TENSOR_AFFINE_MMA(4)
TENSOR_AFFINE_MMA(5)
TENSOR_AFFINE_MMA(6)
TENSOR_AFFINE_MMA(8)
#undef TENSOR_AFFINE_MMA

kernel void
tensor_matmul_bf16_split_k(const device uchar* weights [[buffer(0)]], const device float4* input [[buffer(1)]],
                           device float* partial [[buffer(2)]], device atomic_uint* status [[buffer(3)]],
                           constant TensorAffineParams& p [[buffer(4)]], uint3 grid [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
    const uint start = grid.y * 32;
    const uint depth = p.columns / p.experts;
    const uint first = grid.z * depth;
    threadgroup bfloat a[32 * 40], b[32 * 40];
    threadgroup float result[32 * 32];
    threadgroup uint input_rows[32], output_rows[32];
    tensor_affine_mma_tile<8, false, false, 32, false, true, 32, false, true>(
        weights,
        nullptr,
        nullptr,
        input,
        partial + ulong(grid.z) * p.tokens * p.rows,
        status,
        nullptr,
        p,
        uint4(0, start, min(32u, p.tokens - start), 0),
        grid.x * 32,
        tid,
        simd,
        a,
        b,
        result,
        input_rows,
        output_rows,
        first,
        first + depth);
}

#define TENSOR_AFFINE_ALIGNED(Bits, Rows, Suffix)                                                                      \
    kernel void tensor_affine_matmul_mma_bf16_q##Bits##Suffix(const device uchar* w [[buffer(0)]],                     \
                                                              const device uchar* s [[buffer(1)]],                     \
                                                              const device uchar* b [[buffer(2)]],                     \
                                                              const device float4* x [[buffer(3)]],                    \
                                                              device float* y [[buffer(4)]],                           \
                                                              device atomic_uint* status [[buffer(5)]],                \
                                                              constant TensorAffineParams& p [[buffer(6)]],            \
                                                              uint2 grid [[threadgroup_position_in_grid]],             \
                                                              uint thread_id [[thread_index_in_threadgroup]],          \
                                                              uint simd [[simdgroup_index_in_threadgroup]]) {          \
        const uint start = grid.y * 32;                                                                                \
        threadgroup bfloat a[32 * 40], weights[Rows * 40];                                                             \
        tensor_affine_mma_tile<Bits, false, true, Rows>(w,                                                             \
                                                        s,                                                             \
                                                        b,                                                             \
                                                        x,                                                             \
                                                        y,                                                             \
                                                        status,                                                        \
                                                        nullptr,                                                       \
                                                        p,                                                             \
                                                        uint4(0, start, min(32u, p.tokens - start), 0),                \
                                                        grid.x * Rows,                                                 \
                                                        thread_id,                                                     \
                                                        simd,                                                          \
                                                        a,                                                             \
                                                        weights,                                                       \
                                                        nullptr,                                                       \
                                                        nullptr,                                                       \
                                                        nullptr);                                                      \
    }
TENSOR_AFFINE_ALIGNED(4, 32, )
TENSOR_AFFINE_ALIGNED(5, 32, )
TENSOR_AFFINE_ALIGNED(6, 32, )
TENSOR_AFFINE_ALIGNED(8, 32, )
#undef TENSOR_AFFINE_ALIGNED

kernel void tensor_affine_pack_bf16(const device float4* input [[buffer(0)]], device bfloat4* output [[buffer(1)]],
                                    constant uint& vectors [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < vectors) {
        output[i] = bfloat4(input[i]);
    }
}

kernel void
tensor_affine_gather_g32_bf16(const device uchar* table [[buffer(0)]], const device uint* indices [[buffer(1)]],
                              const device float& scale [[buffer(2)]], device bfloat* output [[buffer(3)]],
                              constant uint& bits [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
    const uint codes = bits * 16;
    const auto source = table + ulong(indices[row]) * (codes + 16);
    for (uint part = 0; part < 4; ++part) {
        const float a = tensor_graph_bf16(source + codes, part);
        const float b = tensor_graph_bf16(source + codes + 8, part);
        const uint column = part * 32 + lane;
        const uint code = bits == 8 ? source[column] : (source[column / 2] >> (4 * (column & 1))) & 15;
        output[ulong(row) * 128 + column] = bfloat(fma(float(code), a, b) * scale);
    }
}

kernel void tensor_round_bf16_f32(const device float* input [[buffer(0)]], device float* output [[buffer(1)]],
                                  constant uint2& shape [[buffer(2)]], uint2 i [[thread_position_in_grid]]) {
    if (i.x < shape.x) {
        output[ulong(i.y) * shape.y + i.x] = float(bfloat(input[ulong(i.y) * shape.x + i.x]));
    }
}

#define TENSOR_AFFINE_STAGED_Q8(Name, Rows, Tokens, Split, Compact)                                                    \
    kernel void Name(const device uchar* w [[buffer(0)]],                                                              \
                     const device uchar* s [[buffer(1)]],                                                              \
                     const device uchar* b [[buffer(2)]],                                                              \
                     const device float4* x [[buffer(3)]],                                                             \
                     device float* y [[buffer(4)]],                                                                    \
                     device atomic_uint* status [[buffer(5)]],                                                         \
                     constant TensorAffineParams& p [[buffer(6)]],                                                     \
                     uint3 grid [[threadgroup_position_in_grid]],                                                      \
                     uint thread_id [[thread_index_in_threadgroup]],                                                   \
                     uint simd [[simdgroup_index_in_threadgroup]]) {                                                   \
        const uint start = grid.y * Tokens;                                                                            \
        const uint part = Split ? p.columns / p.experts : p.columns;                                                   \
        const uint first = grid.z * part;                                                                              \
        threadgroup bfloat a[Tokens * 40], weights[Rows * 40];                                                         \
        tensor_affine_mma_tile<8, false, true, Rows, true, Split, Tokens, Compact>(                                    \
            w,                                                                                                         \
            s,                                                                                                         \
            b,                                                                                                         \
            x,                                                                                                         \
            y + ulong(grid.z) * p.tokens * p.rows,                                                                     \
            status,                                                                                                    \
            nullptr,                                                                                                   \
            p,                                                                                                         \
            uint4(0, start, min(uint(Tokens), p.tokens - start), 0),                                                   \
            grid.x * Rows,                                                                                             \
            thread_id,                                                                                                 \
            simd,                                                                                                      \
            a,                                                                                                         \
            weights,                                                                                                   \
            nullptr,                                                                                                   \
            nullptr,                                                                                                   \
            nullptr,                                                                                                   \
            first,                                                                                                     \
            first + part);                                                                                             \
    }
TENSOR_AFFINE_STAGED_Q8(tensor_affine_matmul_mma_bf16_q8_m64, 64, 64, false, false)
TENSOR_AFFINE_STAGED_Q8(tensor_affine_matmul_mma_bf16_q8_compact, 32, 32, false, true)
TENSOR_AFFINE_STAGED_Q8(tensor_affine_matmul_mma_bf16_q8_splitk, 32, 32, true, false)
#undef TENSOR_AFFINE_STAGED_Q8

// A 128-token panel shares one decoded weight tile across four SIMD groups.
// Each group reads its 32 activation rows directly from the packed BF16 input.
kernel void
tensor_affine_q8_prefill_m128(const device uchar* codes [[buffer(0)]], const device uchar* scales [[buffer(1)]],
                              const device uchar* biases [[buffer(2)]], device bfloat* input [[buffer(3)]],
                              device float* output [[buffer(4)]], device atomic_uint* status [[buffer(5)]],
                              constant uint4& p [[buffer(6)]], uint2 grid [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;
    constexpr uint M = 32, N = 64, K = 64;
    const uint token = grid.y * 128 + simd * M, column = grid.x * N;
    const uint active = token < p.z ? min(M, p.z - token) : 0;
    threadgroup bfloat staged[N * K];
    auto a = tensor(input + ulong(min(token, p.z - 1)) * p.y,
                    dextents<int, 2>{int(p.y), int(max(active, 1u))},
                    array<int, 2>{1, int(p.y)});
    tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> b(staged, dextents<int, 2>{K, N}, array<int, 2>{1, K});
    auto rhs = b.slice<K, N>(0, 0);
    auto lhs = a.slice<K, M>(0, 0);
    constexpr auto shape =
        matmul2d_descriptor(M, N, K, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape, execution_simdgroups<1>> op;
    auto sums = op.template get_destination_cooperative_tensor<decltype(lhs), decltype(rhs), float>();
    for (uint i = 0; i < sums.get_capacity(); ++i) {
        sums[i] = 0.f;
    }
    for (uint k = 0; k < p.y; k += K) {
        const uint row = column + tid / 2, offset = (tid & 1) * 32;
        const ulong coefficient = ulong(row) * (p.y / K) + k / K;
        const float4 scale = tensor_affine_coefficient(scales, coefficient, 0);
        const float4 bias = tensor_affine_coefficient(biases, coefficient, 0);
        const auto source = codes + ulong(row) * p.y + k + offset;
        auto target = reinterpret_cast<threadgroup bfloat4*>(staged + (tid / 2) * K + offset);
        tensor_affine_dequantize16_bf16<8>(source, scale, bias, target);
        tensor_affine_dequantize16_bf16<8>(source + 16, scale, bias, target + 4);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            auto left = a.slice<K, M>(k, 0);
            op.run(left, rhs, sums);
        }
        if (k + K < p.y) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (!active) {
        return;
    }
    for (uint i = 0; i < sums.get_capacity(); ++i) {
        if (!sums.is_valid_element(i)) {
            continue;
        }
        const auto xy = sums.get_multidimensional_index(i);
        if (uint(xy[1]) >= active) {
            continue;
        }
        float value = float(bfloat(sums[i]));
        if (p.w) {
            value *= 0.25f;
            value = float(bfloat(value * tensor_graph_sigmoid(value)));
        }
        tensor_graph_check(value, status);
        output[ulong(token + xy[1]) * p.x + column + xy[0]] = value;
    }
}

template <uint Bits>
inline bfloat tensor_affine_register_code(const device uchar* row, uint k) {
    if constexpr (Bits == 8) {
        return bfloat(row[k]);
    } else if constexpr (Bits == 6) {
        const auto codes = row + (k >> 2) * 3;
        const uint packed = uint(codes[0]) | (uint(codes[1]) << 8) | (uint(codes[2]) << 16);
        return bfloat((packed >> ((k & 3) * 6)) & 63);
    }
    return bfloat((row[k / 2] >> ((k & 1) * 4)) & 15);
}

// The code dot and the activation sum share the same BF16 input. Affine
// coefficients are applied to group results in FP32, outside the MMA.
template <uint Bits>
inline void tensor_affine_register_tile(TensorAffineWeights w, const device float* input, device float* output,
                                        device atomic_uint* status, constant TensorAffineParams& p, uint3 grid,
                                        uint lane, uint simd, uint2 config) {
    const uint2 xy = tensor_mma_result_coordinates(lane);
    const uint row = (grid.x * config.x + simd) * 8 + xy.x;
    const uint token = grid.y * 8 + xy.y;
    const uint group_size = Bits == 6 ? 64 : p.group_size;
    const uint first_group = grid.z * (p.columns / group_size / p.experts);
    const uint last_group = first_group + p.columns / group_size / p.experts;
    const uint stride = p.columns / 8 * Bits;
    const auto w0 = w.words + ulong(min(row, p.rows - 1)) * stride;
    const auto w1 = w.words + ulong(min(row + 1, p.rows - 1)) * stride;
    const auto x = input + ulong(min(token, p.tokens - 1)) * p.columns;
    float2 result = 0.f;
    for (uint g = first_group; g < last_group; ++g) {
        auto dot = make_filled_simdgroup_matrix<float, 8>(0.f);
        float input_sum = 0.f;
        for (uint j = 0; j < group_size; j += 8) {
            const uint k = g * group_size + j;
            simdgroup_matrix<bfloat, 8, 8> a, b;
            const bfloat x0 = bfloat(x[k + xy.x]), x1 = bfloat(x[k + xy.x + 1]);
            a.thread_elements()[0] = x0;
            a.thread_elements()[1] = x1;
            b.thread_elements()[0] = tensor_affine_register_code<Bits>(w0, k + xy.y);
            b.thread_elements()[1] = tensor_affine_register_code<Bits>(w1, k + xy.y);
            simdgroup_multiply_accumulate(dot, a, b, dot);
            input_sum += float(x0) + float(x1);
        }
        input_sum += simd_shuffle_xor(input_sum, 1);
        input_sum += simd_shuffle_xor(input_sum, 8);
        const ulong c0 = ulong(min(row, p.rows - 1)) * (p.columns / group_size) + g;
        const ulong c1 = ulong(min(row + 1, p.rows - 1)) * (p.columns / group_size) + g;
        const float2 scale(tensor_affine_coefficient(w.scales, c0, p.format),
                           tensor_affine_coefficient(w.scales, c1, p.format));
        const float2 bias(tensor_affine_coefficient(w.biases, c0, p.format),
                          tensor_affine_coefficient(w.biases, c1, p.format));
        const float2 value(dot.thread_elements()[0], dot.thread_elements()[1]);
        result += fma(value, scale, input_sum * bias);
    }
    if (token < p.tokens && row < p.rows) {
        auto dst = output + (ulong(grid.z) * p.tokens + token) * p.rows + row;
        *dst = config.y ? float(bfloat(result.x)) : result.x;
        tensor_graph_check(result.x, status);
        if (row + 1 < p.rows) {
            dst[1] = config.y ? float(bfloat(result.y)) : result.y;
            tensor_graph_check(result.y, status);
        }
    }
}

#define TENSOR_AFFINE_REGISTER(Bits)                                                                                   \
    kernel void tensor_affine_register_q##Bits(const device uchar* w [[buffer(0)]],                                    \
                                               const device uchar* s [[buffer(1)]],                                    \
                                               const device uchar* b [[buffer(2)]],                                    \
                                               const device float* x [[buffer(3)]],                                    \
                                               device float* y [[buffer(4)]],                                          \
                                               device atomic_uint* status [[buffer(5)]],                               \
                                               constant TensorAffineParams& p [[buffer(6)]],                           \
                                               constant uint2& config [[buffer(7)]],                                   \
                                               uint3 grid [[threadgroup_position_in_grid]],                            \
                                               uint lane [[thread_index_in_simdgroup]],                                \
                                               uint simd [[simdgroup_index_in_threadgroup]]) {                         \
        tensor_affine_register_tile<Bits>({w, s, b}, x, y, status, p, grid, lane, simd, config);                       \
    }
TENSOR_AFFINE_REGISTER(4)
TENSOR_AFFINE_REGISTER(6)
TENSOR_AFFINE_REGISTER(8)
#undef TENSOR_AFFINE_REGISTER

// Decode adjacent output columns together. The two overlapping 32-bit
// windows cover all eight codes from the three aligned halfwords.
inline bfloat2 tensor_affine_register_q6_pair(const device ushort* first, const device ushort* second, uint k) {
    const uint j = (k / 8) * 3;
    const uint bit = (k & 7u) * 6;
    const uint2 lo(first[j], second[j]);
    const uint2 mid(first[j + 1], second[j + 1]);
    const uint2 hi(first[j + 2], second[j + 2]);
    const uint2 pair = bit < 16u ? lo | (mid << 16) : mid | (hi << 16);
    return bfloat2(float2((pair >> (bit < 16u ? bit : bit - 16u)) & 63u));
}

// Keep the group products independent while reusing each input fragment and
// its FP32 sum across 16 output rows.
template <typename Input>
kernel void
tensor_affine_register_q6_wide(const device ushort* weights [[buffer(0)]], const device bfloat* scales [[buffer(1)]],
                               const device bfloat* biases [[buffer(2)]], const device Input* input [[buffer(3)]],
                               device float2* output [[buffer(4)]], device atomic_uint* status [[buffer(5)]],
                               constant TensorAffineParams& p [[buffer(6)]], constant uint2& config [[buffer(7)]],
                               uint3 grid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                               uint simd [[simdgroup_index_in_threadgroup]]) {
    const uint tile = grid.x * config.x + simd;
    if (tile * 16 >= p.rows) {
        return;
    }
    const uint2 xy = tensor_mma_result_coordinates(lane);
    const uint row = tile * 16 + xy.x;
    const uint token = grid.y * 8 + xy.y;
    const uint groups = p.columns / 64;
    const uint first = grid.z * (groups / p.experts);
    const uint end = first + groups / p.experts;
    const uint stride = p.columns / 8 * 3;
    const auto x = input + ulong(min(token, p.tokens - 1)) * (p.columns / 2) + xy.x / 2;
    const auto w0 = weights + ulong(row) * stride;
    const auto w1 = w0 + stride;
    const auto w2 = w0 + 8 * stride;
    const auto w3 = w2 + stride;
    float2 result[2] = {};
    for (uint g = first; g < end; ++g) {
        simdgroup_float8x8 dot[2] = {make_filled_simdgroup_matrix<float, 8>(0.f),
                                     make_filled_simdgroup_matrix<float, 8>(0.f)};
        float input_sum = 0.f;
#pragma unroll
        for (uint j = 0; j < 8; ++j) {
            const auto a_values = bfloat2(x[g * 32 + j * 4]);
            simdgroup_matrix<bfloat, 8, 8> a, b0, b1;
            a.thread_elements()[0] = a_values.x;
            a.thread_elements()[1] = a_values.y;
            const uint k = g * 64 + j * 8 + xy.y;
            const auto first = tensor_affine_register_q6_pair(w0, w1, k);
            const auto second = tensor_affine_register_q6_pair(w2, w3, k);
            b0.thread_elements()[0] = first.x;
            b0.thread_elements()[1] = first.y;
            b1.thread_elements()[0] = second.x;
            b1.thread_elements()[1] = second.y;
            simdgroup_multiply_accumulate(dot[0], a, b0, dot[0]);
            simdgroup_multiply_accumulate(dot[1], a, b1, dot[1]);
            input_sum += float(a_values.x) + float(a_values.y);
        }
        input_sum += simd_shuffle_xor(input_sum, 1);
        input_sum += simd_shuffle_xor(input_sum, 8);
#pragma unroll
        for (uint n = 0; n < 2; ++n) {
            const ulong coeff = ulong(row + n * 8) * groups + g;
            const float2 scale(scales[coeff], scales[coeff + groups]);
            const float2 bias(biases[coeff], biases[coeff + groups]);
            const float2 value(dot[n].thread_elements()[0], dot[n].thread_elements()[1]);
            result[n] += fma(value, scale, input_sum * bias);
        }
    }
    if (token < p.tokens) {
        auto dst = output + ((ulong(grid.z) * p.tokens + token) * p.rows + row) / 2;
#pragma unroll
        for (uint n = 0; n < 2; ++n) {
            const float2 value = result[n];
            tensor_graph_check(value.x, status);
            tensor_graph_check(value.y, status);
            dst[n * 4] = config.y ? float2(bfloat2(value)) : value;
        }
    }
}

template [[host_name("tensor_affine_register_q6_wide")]]
kernel void tensor_affine_register_q6_wide<float2>(const device ushort*, const device bfloat*, const device bfloat*,
                                                   const device float2*, device float2*, device atomic_uint*,
                                                   constant TensorAffineParams&, constant uint2&, uint3, uint, uint);

template [[host_name("tensor_affine_register_q6_wide_bf16")]]
kernel void tensor_affine_register_q6_wide<bfloat2>(const device ushort*, const device bfloat*, const device bfloat*,
                                                    const device bfloat2*, device float2*, device atomic_uint*,
                                                    constant TensorAffineParams&, constant uint2&, uint3, uint, uint);

inline bfloat2 tensor_affine_q6_panel_pair(uint2 low, uint high, uint code) {
    const uint2 hi(high, high >> 16);
    const uint2 bits = ((low >> (code * 4u)) & 15u) | (((hi >> (code * 2u)) & 3u) << 4u);
    return bfloat2(float2(bits));
}

// Keep the group products independent while reusing each input fragment and
// its FP32 sum across 16 output rows.
// A 16-column panel keeps the low bits, high bits and coefficients coalesced.
kernel void
tensor_affine_register_q6_wide_panel(const device uint* weights [[buffer(0)]],
                                     const device bfloat2* input [[buffer(1)]], device float2* output [[buffer(2)]],
                                     device atomic_uint* status [[buffer(3)]],
                                     constant TensorAffineParams& p [[buffer(4)]], constant uint2& config [[buffer(5)]],
                                     uint3 grid [[threadgroup_position_in_grid]],
                                     uint lane [[thread_index_in_simdgroup]],
                                     uint simd [[simdgroup_index_in_threadgroup]]) {
    const uint tile = grid.x * config.x + simd;
    if (tile * 16 >= p.rows) {
        return;
    }
    const uint2 xy = tensor_mma_result_coordinates(lane);
    const uint row = tile * 16 + xy.x;
    const uint token = grid.y * 8 + xy.y;
    const uint groups = p.columns / 64;
    const uint first = grid.z * (groups / p.experts);
    const uint end = first + groups / p.experts;
    const auto x = input + ulong(min(token, p.tokens - 1)) * (p.columns / 2) + xy.x / 2;
    const auto panel = weights + (ulong(tile) * groups + first) * 208;
    const uint col = xy.x / 2;
    float2 result[2] = {};
    for (uint g = first; g < end; ++g) {
        simdgroup_float8x8 dot[2] = {make_filled_simdgroup_matrix<float, 8>(0.f),
                                     make_filled_simdgroup_matrix<float, 8>(0.f)};
        float input_sum = 0.f;
        const auto base = panel + (g - first) * 208;
        uint2 low_codes[8][2];
        uint high_codes[8][2];
#pragma unroll
        for (uint j = 0; j < 8; ++j) {
            const auto low = reinterpret_cast<const device uint2*>(base + j * 24);
            const auto high = base + j * 24 + 16;
            low_codes[j][0] = low[col];
            low_codes[j][1] = low[col + 4];
            high_codes[j][0] = high[col];
            high_codes[j][1] = high[col + 4];
        }
#pragma unroll
        for (uint j = 0; j < 8; ++j) {
            const auto a_values = bfloat2(x[g * 32 + j * 4]);
            simdgroup_matrix<bfloat, 8, 8> a, b0, b1;
            a.thread_elements()[0] = a_values.x;
            a.thread_elements()[1] = a_values.y;
            const auto left = tensor_affine_q6_panel_pair(low_codes[j][0], high_codes[j][0], xy.y);
            const auto right = tensor_affine_q6_panel_pair(low_codes[j][1], high_codes[j][1], xy.y);
            b0.thread_elements()[0] = left.x;
            b0.thread_elements()[1] = left.y;
            b1.thread_elements()[0] = right.x;
            b1.thread_elements()[1] = right.y;
            simdgroup_multiply_accumulate(dot[0], a, b0, dot[0]);
            simdgroup_multiply_accumulate(dot[1], a, b1, dot[1]);
            input_sum += float(a_values.x) + float(a_values.y);
        }
        input_sum += simd_shuffle_xor(input_sum, 1);
        input_sum += simd_shuffle_xor(input_sum, 8);
#pragma unroll
        for (uint n = 0; n < 2; ++n) {
            const auto meta = reinterpret_cast<const device uint2*>(panel + (g - first) * 208 + 192);
            const uint2 c = meta[col + n * 4];
            const float2 scale = as_type<float2>(c << 16);
            const float2 bias = as_type<float2>(c & 0xffff0000u);
            const float2 value(dot[n].thread_elements()[0], dot[n].thread_elements()[1]);
            result[n] += fma(value, scale, input_sum * bias);
        }
    }
    if (token < p.tokens) {
        auto dst = output + ((ulong(grid.z) * p.tokens + token) * p.rows + row) / 2;
#pragma unroll
        for (uint n = 0; n < 2; ++n) {
            const float2 value = result[n];
            tensor_graph_check(value.x, status);
            tensor_graph_check(value.y, status);
            dst[n * 4] = config.y ? float2(bfloat2(value)) : value;
        }
    }
}

// Two output fragments share each activation fragment and its sum. The
// packed words put the 16 columns for a K fragment next to one another.
template <bool LocalSplit>
kernel void
tensor_affine_register_q4_g64_packed(const device uint2* weights [[buffer(0)]],
                                     const device float2* input [[buffer(1)]], device float2* output [[buffer(2)]],
                                     device atomic_uint* status [[buffer(3)]],
                                     constant TensorAffineParams& p [[buffer(4)]], constant uint2& config [[buffer(5)]],
                                     uint3 grid [[threadgroup_position_in_grid]],
                                     uint lane [[thread_index_in_simdgroup]],
                                     uint simd [[simdgroup_index_in_threadgroup]]) {
    const uint part = LocalSplit ? simd % p.experts : grid.z;
    const uint tile = grid.x * config.x + (LocalSplit ? simd / p.experts : simd);
    const bool active = tile * 16 < p.rows;
    if (!LocalSplit && !active) {
        return;
    }
    const uint2 xy = tensor_mma_result_coordinates(lane);
    const uint groups = p.columns / 64, part_groups = groups / p.experts;
    const uint first = part * part_groups;
    const auto x = input + ulong(min(xy.y, p.tokens - 1)) * (p.columns / 2) + xy.x / 2;
    const auto w = weights + (ulong(active ? tile : 0u) * groups + first) * 72 + xy.x / 2;
    float2 result[2] = {};
    for (uint g = first; active && g < first + part_groups; ++g) {
        const auto panel = w + (g - first) * 72;
        simdgroup_float8x8 dot[2] = {make_filled_simdgroup_matrix<float, 8>(0.f),
                                     make_filled_simdgroup_matrix<float, 8>(0.f)};
        float input_sum = 0.f;
        // Issue the packed weight loads before the dependent MMA chain.
        uint2 packed_rows[8][2];
#pragma unroll
        for (uint k = 0; k < 8; ++k) {
            packed_rows[k][0] = panel[k * 8];
            packed_rows[k][1] = panel[k * 8 + 4];
        }
#pragma unroll
        for (uint k = 0; k < 8; ++k) {
            const auto a_values = bfloat2(x[g * 32 + k * 4]);
            simdgroup_matrix<bfloat, 8, 8> a;
            a.thread_elements()[0] = a_values.x;
            a.thread_elements()[1] = a_values.y;
#pragma unroll
            for (uint n = 0; n < 2; ++n) {
                const uint2 packed = packed_rows[k][n];
                const auto b_values = bfloat2(float2((packed >> (xy.y * 4)) & 15u));
                simdgroup_matrix<bfloat, 8, 8> b;
                b.thread_elements()[0] = b_values.x;
                b.thread_elements()[1] = b_values.y;
                simdgroup_multiply_accumulate(dot[n], a, b, dot[n]);
            }
            input_sum += float(a_values.x) + float(a_values.y);
        }
        input_sum += simd_shuffle_xor(input_sum, 1);
        input_sum += simd_shuffle_xor(input_sum, 8);
#pragma unroll
        for (uint n = 0; n < 2; ++n) {
            const uint2 coefficients = panel[64 + n * 4];
            const float2 scale = as_type<float2>(coefficients << 16);
            const float2 bias = as_type<float2>(coefficients & 0xffff0000u);
            const float2 value(dot[n].thread_elements()[0], dot[n].thread_elements()[1]);
            result[n] += fma(value, scale, input_sum * bias);
        }
    }
    const bool live = active && xy.y < p.tokens;
    const ulong row = (ulong(LocalSplit ? 0u : part) * p.tokens + xy.y) * (p.rows / 2);
    auto dst = output + row + (active ? tile : 0u) * 8 + xy.x / 2;
    if constexpr (LocalSplit) {
#pragma clang fp reassociate(off)
        // Adjacent SIMD groups hold the same columns for consecutive K
        // partitions. Preserve the external merge's left-to-right FP32 sum.
        threadgroup float2 partial[4 * 64];
        const uint at = simd * 64 + lane;
        if (live) {
#pragma unroll
            for (uint n = 0; n < 2; ++n) {
                if (part != 0) {
                    partial[at + n * 32] = result[n];
                }
                tensor_graph_check(result[n].x, status);
                tensor_graph_check(result[n].y, status);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (part == 0 && live) {
#pragma unroll
            for (uint n = 0; n < 2; ++n) {
                float2 sum = result[n];
                for (uint split = 1; split < p.experts; ++split) {
                    sum += partial[at + split * 64 + n * 32];
                }
                tensor_graph_check(sum.x, status);
                tensor_graph_check(sum.y, status);
                dst[n * 4] = config.y ? float2(bfloat2(sum)) : sum;
            }
        }
    } else if (live) {
#pragma unroll
        for (uint n = 0; n < 2; ++n) {
            const float2 value = result[n];
            tensor_graph_check(value.x, status);
            tensor_graph_check(value.y, status);
            dst[n * 4] = config.y ? float2(bfloat2(value)) : value;
        }
    }
}

template [[host_name("tensor_affine_register_q4_g64_packed")]]
kernel void tensor_affine_register_q4_g64_packed<false>(const device uint2*, const device float2*, device float2*,
                                                        device atomic_uint*, constant TensorAffineParams&,
                                                        constant uint2&, uint3, uint, uint);

template [[host_name("tensor_affine_register_q4_g64_local")]]
kernel void tensor_affine_register_q4_g64_packed<true>(const device uint2*, const device float2*, device float2*,
                                                       device atomic_uint*, constant TensorAffineParams&,
                                                       constant uint2&, uint3, uint, uint);

kernel void tensor_affine_register_merge(const device float* partial [[buffer(0)]], device float* output [[buffer(1)]],
                                         device atomic_uint* status [[buffer(2)]], constant uint3& shape [[buffer(3)]],
                                         uint i [[thread_position_in_grid]]) {
    if (i >= shape.x) {
        return;
    }
    float sum = partial[i];
    for (uint part = 1; part < shape.y; ++part) {
        sum += partial[ulong(part) * shape.x + i];
    }
    output[i] = shape.z ? float(bfloat(sum)) : sum;
    tensor_graph_check(sum, status);
}

// BF16 input, FP16 dequantized weights and FP32 accumulation. The projection
// is rounded once before the HC low-rank SiLU, and once on storing its result.
template <uint Columns, bool Silu, typename Output>
inline void
tensor_affine_q8_fp16_weights_impl(const device uchar* codes, const device uchar* scales, const device uchar* biases,
                                   device bfloat* input, device Output* output, device atomic_uint* status, uint3 p,
                                   uint2 group, uint tid, uint simd, threadgroup half* tile) {
    using namespace mpp::tensor_ops;
    constexpr uint Rows = 32, Depth = 64, Threads = 128;
    constexpr auto descriptor =
        matmul2d_descriptor(Rows, Columns, Depth, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    const uint token = group.y * Rows * 4 + simd * Rows, column = group.x * Columns;
    const uint active = token < p.z ? min(Rows, p.z - token) : 0;
    const uint first = min(token, p.z - 1);
    auto activations = tensor(
        input + ulong(first) * p.y, dextents<int, 2>{int(p.y), int(max(active, 1u))}, array<int, 2>{1, int(p.y)});
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> weight_tile(
        tile, dextents<int, 2>{Depth, Columns}, array<int, 2>{1, Depth});
    auto rhs = weight_tile.slice<Depth, Columns>(0, 0);
    const auto lhs = activations.slice<Depth, Rows>(0, 0);
    matmul2d<descriptor, execution_simdgroups<1>> multiply;
    auto acc = multiply.template get_destination_cooperative_tensor<decltype(lhs), decltype(rhs), float>();
    for (uint i = 0; i < acc.get_capacity(); ++i) {
        acc[i] = 0.f;
    }
    for (uint k = 0; k < p.y; k += Depth) {
        for (uint i = tid; i < Columns * Depth / 4; i += Threads) {
            const uint weight_row = column + i / (Depth / 4);
            const uint d = i % (Depth / 4);
            const ulong coefficient = ulong(weight_row) * (p.y / Depth) + k / Depth;
            const float scale = tensor_affine_coefficient(scales, coefficient, 0);
            const float bias = tensor_affine_coefficient(biases, coefficient, 0);
            const auto q = codes + ulong(weight_row) * p.y + k + 4 * d;
            const float4 values(q[0], q[1], q[2], q[3]);
            reinterpret_cast<threadgroup half4*>(tile)[i] = half4(fma(values, float4(scale), float4(bias)));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            auto left = activations.slice<Depth, Rows>(k, 0);
            multiply.run(left, rhs, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!active) {
        return;
    }
    for (uint i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) {
            continue;
        }
        const auto xy = acc.get_multidimensional_index(i);
        if (uint(xy[1]) < active) {
            bfloat v = bfloat(acc[i]);
            if constexpr (Silu) {
                const float x = float(v) * 0.25f;
                v = bfloat(x / (1.f + fast::exp2(-1.44269504089f * x)));
            }
            tensor_graph_check(float(v), status);
            output[ulong(token + xy[1]) * p.x + column + xy[0]] = Output(v);
        }
    }
}

#define TENSOR_AFFINE_Q8_FP16_WEIGHTS(Name, Columns, Silu, Output)                                                     \
    kernel void Name(const device uchar* codes [[buffer(0)]],                                                          \
                     const device uchar* scales [[buffer(1)]],                                                         \
                     const device uchar* biases [[buffer(2)]],                                                         \
                     device bfloat* input [[buffer(3)]],                                                               \
                     device Output* output [[buffer(4)]],                                                              \
                     device atomic_uint* status [[buffer(5)]],                                                         \
                     constant uint3& p [[buffer(6)]],                                                                  \
                     uint2 group [[threadgroup_position_in_grid]],                                                     \
                     uint tid [[thread_index_in_threadgroup]],                                                         \
                     uint simd [[simdgroup_index_in_threadgroup]]) {                                                   \
        threadgroup half tile[Columns * 64];                                                                           \
        tensor_affine_q8_fp16_weights_impl<Columns, Silu>(                                                             \
            codes, scales, biases, input, output, status, p, group, tid, simd, tile);                                  \
    }
TENSOR_AFFINE_Q8_FP16_WEIGHTS(tensor_affine_q8_fp16_weights_silu, 32, true, bfloat)
TENSOR_AFFINE_Q8_FP16_WEIGHTS(tensor_affine_q8_fp16_weights, 64, false, float)
TENSOR_AFFINE_Q8_FP16_WEIGHTS(tensor_affine_q8_fp16_weights_n32, 32, false, float)
#undef TENSOR_AFFINE_Q8_FP16_WEIGHTS

template <typename Output>
inline void tensor_affine_splitk_sum_bf16_impl(const device float* partial, device Output* output,
                                               device atomic_uint* status, uint3 p, uint i) {
    if (i >= p.x) {
        return;
    }
    float sum = 0.f;
    for (uint part = 0; part < p.y; ++part) {
        sum += partial[ulong(part) * p.x + i];
    }
    float value = float(bfloat(sum));
    if (p.z == 2) {
        const float scaled = float(bfloat(value * 0.25f));
        value = float(bfloat(scaled * tensor_bf16_sigmoid(scaled)));
    } else if (p.z) {
        value *= 0.25f;
        value = float(bfloat(value * tensor_graph_sigmoid(value)));
    }
    tensor_graph_check(value, status);
    output[i] = Output(value);
}

kernel void tensor_affine_splitk_sum_bf16(const device float* partial [[buffer(0)]], device float* output [[buffer(1)]],
                                          device atomic_uint* status [[buffer(2)]], constant uint3& p [[buffer(3)]],
                                          uint i [[thread_position_in_grid]]) {
    tensor_affine_splitk_sum_bf16_impl(partial, output, status, p, i);
}

kernel void
tensor_affine_splitk_sum_bf16_compact(const device float* partial [[buffer(0)]], device bfloat* output [[buffer(1)]],
                                      device atomic_uint* status [[buffer(2)]], constant uint3& p [[buffer(3)]],
                                      uint i [[thread_position_in_grid]]) {
    tensor_affine_splitk_sum_bf16_impl(partial, output, status, p, i);
}

template <uint Bits, bool Gather, bool AlignedQ4>
inline void
tensor_affine_sorted_tile_bf16(const device uchar* packed, const device uchar* scales, const device uchar* biases,
                               const device void* input, device bfloat* output, device atomic_uint* status,
                               const device uint* indices, uint slots, uint4 shape, uint4 tile, uint column,
                               uint thread_id, threadgroup bfloat* activations, threadgroup bfloat* weights) {
    constexpr uint rows = 64, depth = 32, pitch = 40, threads = 128;
    using Operand = simdgroup_matrix<bfloat, 8, 8>;
    const uint simd = thread_id / 32;
    const uint token_quad = (simd / 2) * 16, row_quad = (simd % 2) * 32;
    const uint packed_stride = shape.y / 8 * Bits, coeff_stride = shape.y / (AlignedQ4 ? 64 : shape.z);
    const uint activation_row = thread_id / 8, activation_column = thread_id % 8;
    ulong input_offset[2];
#pragma unroll
    for (uint i = 0; i < 2; ++i) {
        const uint token = activation_row + i * 16;
        input_offset[i] = 0;
        if (token < tile.z) {
            uint route = tile.y + token;
            if constexpr (Gather) {
                route = indices[route] / slots;
            }
            input_offset[i] = ulong(route) * (shape.y / 4) + activation_column;
        }
    }
    simdgroup_float8x8 sums[2][4];
#pragma unroll
    for (uint i = 0; i < 2; ++i) {
#pragma unroll
        for (uint j = 0; j < 4; ++j) {
            sums[i][j] = make_filled_simdgroup_matrix<float, 8>(0.f);
        }
    }
    for (uint base = 0; base < shape.y; base += depth) {
#pragma unroll
        for (uint i = 0; i < 2; ++i) {
            const uint token = activation_row + i * 16, k = activation_column * 4;
            bfloat4 value = bfloat4(0);
            if (token < tile.z && (AlignedQ4 || base + k < shape.y)) {
                const ulong index = input_offset[i] + base / 4;
                if constexpr (Gather) {
                    value = bfloat4(static_cast<const device float4*>(input)[index]);
                } else {
                    value = static_cast<const device bfloat4*>(input)[index];
                }
            }
            *reinterpret_cast<threadgroup bfloat4*>(activations + token * pitch + k) = value;
        }
        if constexpr (AlignedQ4) {
            // One lane unpacks 16 consecutive Q4 codes that share a scale and bias.
            const uint row = thread_id / 2, k = (thread_id % 2) * 16;
            const ulong weight_row = ulong(tile.x) * shape.x + column + row;
            const ulong coeff = weight_row * coeff_stride + base / 64;
            const float4 scale = tensor_affine_coefficient(scales, coeff, 0);
            const float4 bias = tensor_affine_coefficient(biases, coeff, 0);
            const device uchar* source = packed + weight_row * packed_stride + (base + k) / 2;
            threadgroup bfloat4* target = reinterpret_cast<threadgroup bfloat4*>(weights + row * pitch + k);
            tensor_affine_dequantize16_bf16<4>(source, scale, bias, target);
        } else {
#pragma unroll
            for (uint i = thread_id * 8; i < rows * depth; i += threads * 8) {
                const uint row = i / depth, k = i % depth;
                float4 low = 0.f, high = 0.f;
                if (column + row < shape.x && base + k < shape.y) {
                    const ulong weight_row = ulong(tile.x) * shape.x + column + row;
                    tensor_affine_codes<Bits>(packed + weight_row * packed_stride + (base + k) / 8 * Bits, low, high);
                    const ulong coeff = weight_row * coeff_stride + (base + k) / shape.z;
                    const float scale = tensor_affine_coefficient(scales, coeff, shape.w);
                    const float bias = tensor_affine_coefficient(biases, coeff, shape.w);
                    low = fma(float4(scale), low, float4(bias));
                    high = fma(float4(scale), high, float4(bias));
                }
                threadgroup bfloat4* target = reinterpret_cast<threadgroup bfloat4*>(weights + row * pitch + k);
                target[0] = bfloat4(low);
                target[1] = bfloat4(high);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
        for (uint k = 0; k < depth; k += 8) {
            Operand lhs[2];
#pragma unroll
            for (uint i = 0; i < 2; ++i) {
                simdgroup_load(lhs[i], activations + (token_quad + i * 8) * pitch + k, pitch);
            }
#pragma unroll
            for (uint j = 0; j < 4; ++j) {
                Operand rhs;
                simdgroup_load(rhs, weights + (row_quad + j * 8) * pitch + k, pitch, ulong2(0), true);
#pragma unroll
                for (uint i = 0; i < 2; ++i) {
                    simdgroup_multiply_accumulate(sums[i][j], lhs[i], rhs, sums[i][j]);
                }
            }
        }
        if (base + depth < shape.y) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    const uint2 lane = tensor_mma_result_coordinates(thread_id % 32);
#pragma unroll
    for (uint i = 0; i < 2; ++i) {
        const uint token = token_quad + i * 8 + lane.y;
        if (token >= tile.z) {
            continue;
        }
        device bfloat* target = output + ulong(tile.y + token) * shape.x;
#pragma unroll
        for (uint j = 0; j < 4; ++j) {
            const uint row = column + row_quad + j * 8 + lane.x;
            const bfloat first = bfloat(sums[i][j].thread_elements()[0]);
            const bfloat second = bfloat(sums[i][j].thread_elements()[1]);
            if (AlignedQ4 || (row + 1 < shape.x && shape.x % 2 == 0)) {
                tensor_graph_check(float(first), status);
                tensor_graph_check(float(second), status);
                *reinterpret_cast<device bfloat2*>(target + row) = bfloat2(first, second);
            } else {
                if (row < shape.x) {
                    tensor_graph_check(float(first), status);
                    target[row] = first;
                }
                if (row + 1 < shape.x) {
                    tensor_graph_check(float(second), status);
                    target[row + 1] = second;
                }
            }
        }
    }
}

#define TENSOR_AFFINE_SORTED_BF16(Bits, Suffix, AlignedQ4)                                                             \
    kernel void tensor_affine_sorted_bf16_q##Bits##Suffix(const device uchar* w [[buffer(0)]],                         \
                                                          const device uchar* s [[buffer(1)]],                         \
                                                          const device uchar* b [[buffer(2)]],                         \
                                                          const device bfloat4* x [[buffer(3)]],                       \
                                                          device bfloat* y [[buffer(4)]],                              \
                                                          device atomic_uint* status [[buffer(5)]],                    \
                                                          const device uint4* tiles [[buffer(6)]],                     \
                                                          constant uint4& shape [[buffer(7)]],                         \
                                                          uint2 grid [[threadgroup_position_in_grid]],                 \
                                                          uint thread_id [[thread_index_in_threadgroup]]) {            \
        if (grid.y >= tiles[0].x) {                                                                                    \
            return;                                                                                                    \
        }                                                                                                              \
        threadgroup bfloat activations[32 * 40], weights[64 * 40];                                                     \
        tensor_affine_sorted_tile_bf16<Bits, false, AlignedQ4>(w,                                                      \
                                                               s,                                                      \
                                                               b,                                                      \
                                                               x,                                                      \
                                                               y,                                                      \
                                                               status,                                                 \
                                                               nullptr,                                                \
                                                               1,                                                      \
                                                               shape,                                                  \
                                                               tiles[grid.y + 1],                                      \
                                                               grid.x * 64,                                            \
                                                               thread_id,                                              \
                                                               activations,                                            \
                                                               weights);                                               \
    }                                                                                                                  \
    kernel void tensor_affine_sorted_bf16_q##Bits##Suffix##_gather(const device uchar* w [[buffer(0)]],                \
                                                                   const device uchar* s [[buffer(1)]],                \
                                                                   const device uchar* b [[buffer(2)]],                \
                                                                   const device float4* x [[buffer(3)]],               \
                                                                   device bfloat* y [[buffer(4)]],                     \
                                                                   device atomic_uint* status [[buffer(5)]],           \
                                                                   const device uint4* tiles [[buffer(6)]],            \
                                                                   const device uint* indices [[buffer(7)]],           \
                                                                   constant uint4& shape [[buffer(8)]],                \
                                                                   constant uint& slots [[buffer(9)]],                 \
                                                                   uint2 grid [[threadgroup_position_in_grid]],        \
                                                                   uint thread_id [[thread_index_in_threadgroup]]) {   \
        if (grid.y >= tiles[0].x) {                                                                                    \
            return;                                                                                                    \
        }                                                                                                              \
        threadgroup bfloat activations[32 * 40], weights[64 * 40];                                                     \
        tensor_affine_sorted_tile_bf16<Bits, true, AlignedQ4>(w,                                                       \
                                                              s,                                                       \
                                                              b,                                                       \
                                                              x,                                                       \
                                                              y,                                                       \
                                                              status,                                                  \
                                                              indices,                                                 \
                                                              slots,                                                   \
                                                              shape,                                                   \
                                                              tiles[grid.y + 1],                                       \
                                                              grid.x * 64,                                             \
                                                              thread_id,                                               \
                                                              activations,                                             \
                                                              weights);                                                \
    }
TENSOR_AFFINE_SORTED_BF16(4, , false)
TENSOR_AFFINE_SORTED_BF16(5, , false)
TENSOR_AFFINE_SORTED_BF16(6, , false)
TENSOR_AFFINE_SORTED_BF16(8, , false)
TENSOR_AFFINE_SORTED_BF16(4, _aligned, true)
#undef TENSOR_AFFINE_SORTED_BF16

template <uint Bits, uint Columns, uint Threads>
inline void tensor_stage_expert_weights(TensorAffineWeights matrix, uint4 shape, uint expert, uint column, uint base,
                                        uint tid, threadgroup bfloat* panel) {
    constexpr uint Depth = 32, Pitch = 40;
    if ((Bits == 4 || Bits == 8) && shape.z == 64 && shape.y % Depth == 0 && column + Columns <= shape.x) {
        const uint row = tid / 2, k = (tid % 2) * 16;
        const ulong weight_row = ulong(expert) * shape.x + column + row;
        const ulong coefficient = weight_row * (shape.y / 64) + base / 64;
        const float scale = tensor_affine_coefficient(matrix.scales, coefficient, shape.w);
        const float bias = tensor_affine_coefficient(matrix.biases, coefficient, shape.w);
        const auto source = matrix.words + weight_row * (shape.y / 8 * Bits) + (base + k) / 8 * Bits;
        auto target = reinterpret_cast<threadgroup bfloat4*>(panel + row * Pitch + k);
        tensor_affine_dequantize16_bf16<Bits>(source, float4(scale), float4(bias), target);
        return;
    }
    for (uint i = tid * 8; i < Columns * Depth; i += Threads * 8) {
        const uint row = i / Depth, k = i % Depth;
        float4 low = 0.f, high = 0.f;
        if (column + row < shape.x && base + k < shape.y) {
            const ulong weight_row = ulong(expert) * shape.x + column + row;
            const ulong coefficient = weight_row * (shape.y / shape.z) + (base + k) / shape.z;
            const auto source = matrix.words + weight_row * (shape.y / 8 * Bits) + (base + k) / 8 * Bits;
            tensor_affine_codes<Bits>(source, low, high);
            const float scale = tensor_affine_coefficient(matrix.scales, coefficient, shape.w);
            const float bias = tensor_affine_coefficient(matrix.biases, coefficient, shape.w);
            low = fma(float4(scale), low, float4(bias));
            high = fma(float4(scale), high, float4(bias));
        }
        auto target = reinterpret_cast<threadgroup bfloat4*>(panel + row * Pitch + k);
        target[0] = bfloat4(low);
        target[1] = bfloat4(high);
    }
}

// Each route still sees the same K-ordered FP32 MMA, with BF16 rounding at the
// gate and up projection boundaries. Only the SwiGLU result goes to device memory.
template <uint Bits, uint Tokens, bool Fused>
inline void
tensor_affine_expert_tile(TensorAffineWeights gate, TensorAffineWeights up, const device void* input,
                          device bfloat* output, device atomic_uint* status, const device uint* indices, uint2 options,
                          uint4 shape, uint4 tile, uint column, uint tid, threadgroup bfloat* activations,
                          threadgroup bfloat* gate_panel, threadgroup bfloat* up_panel) {
    constexpr uint Pitch = 40, Depth = 32, Columns = Fused ? 32 : 64, SimdGroups = 4;
    constexpr uint TokenBlocks = Tokens == 8 ? 1 : 2;
    constexpr uint TokenGroups = Tokens / (TokenBlocks * 8);
    constexpr uint ColumnGroups = SimdGroups / TokenGroups;
    constexpr uint ColumnBlocks = Columns / (ColumnGroups * 8);
    constexpr uint Panels = Fused ? 2 : 1;
    using Operand = simdgroup_matrix<bfloat, 8, 8>;
    const uint simd = tid / 32;
    const uint first_token = (simd / ColumnGroups) * TokenBlocks * 8;
    const uint first_column = (simd % ColumnGroups) * ColumnBlocks * 8;
    const uint load_token = tid / 8, load_column = tid % 8;
    constexpr uint LoadBlocks = (Tokens + 15) / 16;
    ulong input_offsets[LoadBlocks];
#pragma unroll
    for (uint i = 0; i < LoadBlocks; ++i) {
        const uint token = load_token + i * 16;
        input_offsets[i] = 0;
        if (token < tile.z) {
            const uint route = Fused ? indices[tile.y + token] / options.x : tile.y + token;
            input_offsets[i] = ulong(route) * (shape.y / 4) + load_column;
        }
    }
    simdgroup_float8x8 sums[Panels][TokenBlocks][ColumnBlocks];
#pragma unroll
    for (uint p = 0; p < Panels; ++p) {
#pragma unroll
        for (uint i = 0; i < TokenBlocks; ++i) {
#pragma unroll
            for (uint j = 0; j < ColumnBlocks; ++j) {
                sums[p][i][j] = make_filled_simdgroup_matrix<float, 8>(0.f);
            }
        }
    }
    for (uint base = 0; base < shape.y; base += Depth) {
#pragma unroll
        for (uint i = 0; i < LoadBlocks; ++i) {
            const uint token = load_token + i * 16, k = load_column * 4;
            if (token < Tokens) {
                bfloat4 value = bfloat4(0);
                if (token < tile.z && base + k < shape.y) {
                    const ulong index = input_offsets[i] + base / 4;
                    if constexpr (Fused) {
                        value = bfloat4(static_cast<const device float4*>(input)[index]);
                    } else {
                        value = static_cast<const device bfloat4*>(input)[index];
                    }
                }
                *reinterpret_cast<threadgroup bfloat4*>(activations + token * Pitch + k) = value;
            }
        }
        if constexpr (Fused) {
            const bool is_gate = tid < 64;
            tensor_stage_expert_weights<Bits, Columns, 64>(
                is_gate ? gate : up, shape, tile.x, column, base, tid % 64, is_gate ? gate_panel : up_panel);
        } else {
            tensor_stage_expert_weights<Bits, Columns, 128>(gate, shape, tile.x, column, base, tid, gate_panel);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
        for (uint k = 0; k < Depth; k += 8) {
            Operand lhs[TokenBlocks];
#pragma unroll
            for (uint i = 0; i < TokenBlocks; ++i) {
                simdgroup_load(lhs[i], activations + (first_token + i * 8) * Pitch + k, Pitch);
            }
#pragma unroll
            for (uint p = 0; p < Panels; ++p) {
                const auto weights = p == 0 ? gate_panel : up_panel;
#pragma unroll
                for (uint j = 0; j < ColumnBlocks; ++j) {
                    Operand rhs;
                    simdgroup_load(rhs, weights + (first_column + j * 8) * Pitch + k, Pitch, ulong2(0), true);
#pragma unroll
                    for (uint i = 0; i < TokenBlocks; ++i) {
                        simdgroup_multiply_accumulate(sums[p][i][j], lhs[i], rhs, sums[p][i][j]);
                    }
                }
            }
        }
        if (base + Depth < shape.y) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    const uint2 lane = tensor_mma_result_coordinates(tid % 32);
#pragma unroll
    for (uint i = 0; i < TokenBlocks; ++i) {
        const uint token = first_token + i * 8 + lane.y;
        if (token >= tile.z) {
            continue;
        }
        auto target = output + ulong(tile.y + token) * shape.x;
#pragma unroll
        for (uint j = 0; j < ColumnBlocks; ++j) {
            const uint row = column + first_column + j * 8 + lane.x;
            const auto g_elements = sums[0][i][j].thread_elements();
            bfloat2 value = bfloat2(bfloat(g_elements[0]), bfloat(g_elements[1]));
            if constexpr (Fused) {
                const auto u_elements = sums[1][i][j].thread_elements();
                const float2 g = float2(value), u = float2(bfloat(u_elements[0]), bfloat(u_elements[1]));
                tensor_graph_check(g.x, status);
                tensor_graph_check(g.y, status);
                tensor_graph_check(u.x, status);
                tensor_graph_check(u.y, status);
                value = options.y ? bfloat2(bfloat(tensor_affine_bf16_swiglu(g.x, u.x)),
                                            bfloat(tensor_affine_bf16_swiglu(g.y, u.y)))
                                  : bfloat2(bfloat(tensor_graph_swiglu_value(g.x, u.x)),
                                            bfloat(tensor_graph_swiglu_value(g.y, u.y)));
            }
            if (row + 1 < shape.x && shape.x % 2 == 0) {
                tensor_graph_check(float(value.x), status);
                tensor_graph_check(float(value.y), status);
                *reinterpret_cast<device bfloat2*>(target + row) = value;
            } else {
                if (row < shape.x) {
                    tensor_graph_check(float(value.x), status);
                    target[row] = value.x;
                }
                if (row + 1 < shape.x) {
                    tensor_graph_check(float(value.y), status);
                    target[row + 1] = value.y;
                }
            }
        }
    }
}

#define TENSOR_EXPERT_SWIGLU(Bits, Rows)                                                                               \
    kernel void tensor_affine_expert_swiglu_q##Bits##_m##Rows(const device uchar* gw [[buffer(0)]],                    \
                                                              const device uchar* gs [[buffer(1)]],                    \
                                                              const device uchar* gb [[buffer(2)]],                    \
                                                              const device uchar* uw [[buffer(3)]],                    \
                                                              const device uchar* us [[buffer(4)]],                    \
                                                              const device uchar* ub [[buffer(5)]],                    \
                                                              const device float4* input [[buffer(6)]],                \
                                                              device bfloat* output [[buffer(7)]],                     \
                                                              device atomic_uint* status [[buffer(8)]],                \
                                                              const device uint4* tiles [[buffer(9)]],                 \
                                                              const device uint* indices [[buffer(10)]],               \
                                                              constant uint4& shape [[buffer(11)]],                    \
                                                              constant uint2& options [[buffer(12)]],                  \
                                                              uint2 grid [[threadgroup_position_in_grid]],             \
                                                              uint tid [[thread_index_in_threadgroup]]) {              \
        if (grid.y >= tiles[0].x)                                                                                      \
            return;                                                                                                    \
        threadgroup bfloat activations[Rows * 40], gate[32 * 40], up[32 * 40];                                         \
        tensor_affine_expert_tile<Bits, Rows, true>({gw, gs, gb},                                                      \
                                                    {uw, us, ub},                                                      \
                                                    input,                                                             \
                                                    output,                                                            \
                                                    status,                                                            \
                                                    indices,                                                           \
                                                    options,                                                           \
                                                    shape,                                                             \
                                                    tiles[grid.y + 1],                                                 \
                                                    grid.x * 32,                                                       \
                                                    tid,                                                               \
                                                    activations,                                                       \
                                                    gate,                                                              \
                                                    up);                                                               \
    }
#define TENSOR_EXPERT_DOWN(Bits, Rows)                                                                                 \
    kernel void tensor_affine_expert_down_q##Bits##_m##Rows(const device uchar* w [[buffer(0)]],                       \
                                                            const device uchar* s [[buffer(1)]],                       \
                                                            const device uchar* b [[buffer(2)]],                       \
                                                            const device bfloat4* input [[buffer(3)]],                 \
                                                            device bfloat* output [[buffer(4)]],                       \
                                                            device atomic_uint* status [[buffer(5)]],                  \
                                                            const device uint4* tiles [[buffer(6)]],                   \
                                                            constant uint4& shape [[buffer(7)]],                       \
                                                            uint2 grid [[threadgroup_position_in_grid]],               \
                                                            uint tid [[thread_index_in_threadgroup]]) {                \
        if (grid.y >= tiles[0].x)                                                                                      \
            return;                                                                                                    \
        threadgroup bfloat activations[Rows * 40], weights[64 * 40];                                                   \
        tensor_affine_expert_tile<Bits, Rows, false>({w, s, b},                                                        \
                                                     {},                                                               \
                                                     input,                                                            \
                                                     output,                                                           \
                                                     status,                                                           \
                                                     nullptr,                                                          \
                                                     uint2(0),                                                         \
                                                     shape,                                                            \
                                                     tiles[grid.y + 1],                                                \
                                                     grid.x * 64,                                                      \
                                                     tid,                                                              \
                                                     activations,                                                      \
                                                     weights,                                                          \
                                                     nullptr);                                                         \
    }
#define TENSOR_EXPERT_TILES(Bits)                                                                                      \
    TENSOR_EXPERT_SWIGLU(Bits, 8)                                                                                      \
    TENSOR_EXPERT_SWIGLU(Bits, 16)                                                                                     \
    TENSOR_EXPERT_SWIGLU(Bits, 32)                                                                                     \
    TENSOR_EXPERT_SWIGLU(Bits, 64)                                                                                     \
    TENSOR_EXPERT_DOWN(Bits, 8)                                                                                        \
    TENSOR_EXPERT_DOWN(Bits, 16)                                                                                       \
    TENSOR_EXPERT_DOWN(Bits, 64)
TENSOR_EXPERT_TILES(4)
TENSOR_EXPERT_TILES(5)
TENSOR_EXPERT_TILES(6)
TENSOR_EXPERT_TILES(8)
#undef TENSOR_EXPERT_TILES
#undef TENSOR_EXPERT_DOWN
#undef TENSOR_EXPERT_SWIGLU

kernel void
tensor_gather_expert_rows_bf16(const device float4* input [[buffer(0)]], const device uint* indices [[buffer(1)]],
                               device bfloat4* output [[buffer(2)]], device atomic_uint* status [[buffer(3)]],
                               constant uint3& shape [[buffer(4)]], uint route [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    const uint packed_route = indices[route];
    if (packed_route >= shape.z) {
        if (tid == 0) {
            atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
        }
        return;
    }
    const uint columns = shape.x / 4;
    const auto src = input + ulong(packed_route / shape.y) * columns;
    const auto dst = output + ulong(route) * columns;
    for (uint i = tid; i < columns; i += 128) {
        dst[i] = bfloat4(src[i]);
    }
}

struct __attribute__((packed)) TensorQ4CodeBlock {
    uint4 words;
};
static_assert(sizeof(TensorQ4CodeBlock) == 16 && alignof(TensorQ4CodeBlock) == 1);

struct TensorQ4AlignedCodeBlock {
    uint x, y, z, w;
};
static_assert(sizeof(TensorQ4AlignedCodeBlock) == 16 && alignof(TensorQ4AlignedCodeBlock) == 4);

template <bool Aligned>
inline uint4 tensor_affine_expert_q4_codes(const device uchar* codes, uint block) {
    if constexpr (Aligned) {
        const auto value = reinterpret_cast<const device TensorQ4AlignedCodeBlock*>(codes)[block];
        return uint4(value.x, value.y, value.z, value.w);
    }
    return reinterpret_cast<const device TensorQ4CodeBlock*>(codes)[block].words;
}

template <bool Aligned>
inline float tensor_affine_expert_q4_coefficient(const device uchar* data, ulong index) {
    if constexpr (Aligned) {
        // Match the byte-wise load, including the bits of BF16 subnormals.
        return as_type<float>(uint(reinterpret_cast<const device ushort*>(data)[index]) << 16);
    }
    return tensor_affine_coefficient(data, index, 0);
}

// FP32 matrix accumulation over BF16 operands, with eight independent K parts.
template <uint Fragments>
kernel void
tensor_bf16_project_f32_eight_parts(const device bfloat* input [[buffer(0)]], const device uchar* weights [[buffer(1)]],
                                    device float* output [[buffer(2)]], device atomic_uint* status [[buffer(3)]],
                                    constant uint3& p [[buffer(4)]], uint2 grid [[threadgroup_position_in_grid]],
                                    uint part [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint Rows = Fragments * 8, Parts = 8;
    const uint2 xy = tensor_mma_result_coordinates(lane);
    const uint column = grid.x * 8 + xy.x, first = grid.y * Rows;
    const uint live = min(Rows, p.z - first);
    const uint steps = p.y / 64, begin = part * steps / Parts, end = (part + 1) * steps / Parts;
    float2 sum[Fragments][2] = {};
    // Each lane reuses two eight-element weight runs across all row fragments.
    // The single-fragment variant also accepts byte-aligned file weights.
    const auto unpack = [](uint4 bits, uint j) { return float(as_type<bfloat2>(bits[j / 2])[j % 2]); };
    for (uint step = begin; step < end; ++step) {
        const uint wk = step * 64 + xy.y * 8, xk = step * 64 + xy.x * 8;
        const ulong w = ulong(column) * p.y + wk;
        uint4 b0, b1;
        if constexpr (Fragments > 1) {
            const auto runs = reinterpret_cast<const device uint4*>(weights);
            b0 = runs[w / 8];
            b1 = runs[(w + p.y) / 8];
        }
#pragma unroll
        for (uint f = 0; f < Fragments; ++f) {
            if (f * 8 >= live) {
                continue;
            }
            const uint row = f * 8 + xy.y;
            const auto x = input + ulong(first + min(row, live - 1)) * p.y + xk;
            const auto runs = reinterpret_cast<const device uint4*>(x);
            const uint4 a0 = row < live ? runs[0] : uint4(0);
            const uint4 a1 = row < live ? runs[1] : uint4(0);
#pragma unroll
            for (uint j = 0; j < 8; ++j) {
                const float2 a(unpack(a0, j), unpack(a1, j));
                float2 b;
                if constexpr (Fragments > 1) {
                    b = float2(unpack(b0, j), unpack(b1, j));
                } else {
                    b = float2(tensor_graph_bf16(weights, w + j), tensor_graph_bf16(weights, w + j + p.y));
                }
                simdgroup_float8x8 lhs, rhs, acc, result;
                reinterpret_cast<thread float2&>(lhs.thread_elements()) = a;
                reinterpret_cast<thread float2&>(rhs.thread_elements()) = b;
                reinterpret_cast<thread float2&>(acc.thread_elements()) = sum[f][j % 2];
                simdgroup_multiply_accumulate(result, lhs, rhs, acc);
                sum[f][j % 2] = reinterpret_cast<thread float2&>(result.thread_elements());
            }
        }
    }
    threadgroup float2 partials[Parts * Fragments * 32];
#pragma unroll
    for (uint f = 0; f < Fragments; ++f) {
        partials[(part * Fragments + f) * 32 + lane] = sum[f][0] + sum[f][1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint row = part * 8 + xy.y;
    if (part >= Fragments || row >= live) {
        return;
    }
    float2 result(0.f);
    for (uint s = 0; s < Parts; ++s) {
        result += partials[(s * Fragments + part) * 32 + lane];
    }
    const ulong at = ulong(first + row) * p.x + column;
    output[at] = result.x;
    output[at + 1] = result.y;
    tensor_graph_check(result.x, status);
    tensor_graph_check(result.y, status);
}

template [[host_name("tensor_bf16_project_f32_eight_parts")]]
kernel void tensor_bf16_project_f32_eight_parts<4>(const device bfloat*, const device uchar*, device float*,
                                                   device atomic_uint*, constant uint3&, uint2, uint, uint);

template [[host_name("tensor_bf16_project_f32_eight_parts_short")]]
kernel void tensor_bf16_project_f32_eight_parts<1>(const device bfloat*, const device uchar*, device float*,
                                                   device atomic_uint*, constant uint3&, uint2, uint, uint);

inline void tensor_dequantize32_q4_bf16(uint4 packed, float4 scale, float4 bias, threadgroup bfloat4* target) {
#pragma unroll
    for (uint i = 0; i < 4; ++i) {
        const uint4 code(packed[i]);
        const auto low = float4((code >> uint4(0, 4, 8, 12)) & 15u);
        const auto high = float4((code >> uint4(16, 20, 24, 28)) & 15u);
        target[2 * i] = bfloat4(fma(scale, low, bias));
        target[2 * i + 1] = bfloat4(fma(scale, high, bias));
    }
}

// Stage and consume one 32-column Q4 G64 panel per SIMD group.
template <uint M, bool Aligned = false>
inline auto tensor_affine_expert_q4_accumulate(TensorAffineWeights w, device bfloat* input, uint2 shape, uint4 tile,
                                               uint column, uint lane, threadgroup bfloat* stage0) {
    using namespace mpp::tensor_ops;
    constexpr uint N = 32, K = 32, Panel = N * K;
    const auto stage1 = stage0 + Panel;
    const ulong weight_row = ulong(tile.x) * shape.x + column + lane;
    const device uchar* codes = w.words + weight_row * (shape.y / 2);
    const ulong coefficients = weight_row * (shape.y / 64);
    auto a = tensor(
        input + ulong(tile.y) * shape.y, dextents<int, 2>{int(shape.y), int(tile.z)}, array<int, 2>{1, int(shape.y)});
    tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> b0(stage0, dextents<int, 2>{K, N}, array<int, 2>{1, K});
    tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> b1(stage1, dextents<int, 2>{K, N}, array<int, 2>{1, K});
    auto rhs0 = b0.slice<K, N>(0, 0), rhs1 = b1.slice<K, N>(0, 0);
    const auto lhs = a.slice<K, M>(0, 0);
    constexpr auto descriptor =
        matmul2d_descriptor(M, N, K, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<1>> op;
    auto acc = op.template get_destination_cooperative_tensor<decltype(lhs), decltype(rhs0), float>();
    for (uint i = 0; i < acc.get_capacity(); ++i) {
        acc[i] = 0.f;
    }
    uint4 packed = tensor_affine_expert_q4_codes<Aligned>(codes, 0);
    float4 scale(tensor_affine_expert_q4_coefficient<Aligned>(w.scales, coefficients));
    float4 bias(tensor_affine_expert_q4_coefficient<Aligned>(w.biases, coefficients));
    for (uint base = 0; base < shape.y; base += K) {
        const bool second = (base & K) != 0;
        const auto panel = second ? stage1 : stage0;
        auto target = reinterpret_cast<threadgroup bfloat4*>(panel + lane * K);
        tensor_dequantize32_q4_bf16(packed, scale, bias, target);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (base + K < shape.y) {
            packed = tensor_affine_expert_q4_codes<Aligned>(codes, base / K + 1);
            if (second) {
                const ulong coefficient = coefficients + base / 64 + 1;
                scale = float4(tensor_affine_expert_q4_coefficient<Aligned>(w.scales, coefficient));
                bias = float4(tensor_affine_expert_q4_coefficient<Aligned>(w.biases, coefficient));
            }
        }
        auto left = a.slice<K, M>(base, 0);
        if (second) {
            op.run(left, rhs1, acc);
        } else {
            op.run(left, rhs0, acc);
        }
    }
    return acc;
}

// The whole threadgroup uses the same row shape and traverses K in the original order.
template <typename Run>
inline void tensor_affine_expert_m32_rows(uint rows, Run run) {
    if (rows <= 8) {
        run(integral_constant<uint, 8>{});
    } else if (rows <= 16) {
        run(integral_constant<uint, 16>{});
    } else {
        run(integral_constant<uint, 32>{});
    }
}

// Gate and up have independent accumulators for the same activation tile.
template <bool Aligned>
inline void
tensor_affine_expert_swiglu_q4_m32_staged_impl(TensorAffineWeights gate_weights, TensorAffineWeights up_weights,
                                               device bfloat* input, device bfloat* output, device atomic_uint* status,
                                               const device uint4* tiles, uint2 shape, uint bf16_activations,
                                               uint2 grid, uint simd, uint lane, threadgroup bfloat* staged) {
    if (grid.y >= tiles[0].x) {
        return;
    }
    constexpr uint N = 32, Panel = N * 32;
    const uint4 tile = tiles[grid.y + 1];
    const uint column = grid.x * N;
    const TensorAffineWeights w = simd == 0 ? gate_weights : up_weights;
    tensor_affine_expert_m32_rows(tile.z, [&](auto rows) {
        auto acc = tensor_affine_expert_q4_accumulate<decltype(rows)::value, Aligned>(
            w, input, shape, tile, column, lane, staged + simd * 2 * Panel);
        // Gate slots reuse its projection's staging storage after the last MMA.
        if (simd == 0) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = 0; i < acc.get_capacity(); ++i) {
                if (!acc.is_valid_element(i)) {
                    continue;
                }
                const auto xy = acc.get_multidimensional_index(i);
                if (uint(xy[1]) >= tile.z) {
                    continue;
                }
                const auto gate = bfloat(acc[i]);
                tensor_graph_check(float(gate), status);
                staged[xy[1] * N + xy[0]] = gate;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd == 1) {
            for (uint i = 0; i < acc.get_capacity(); ++i) {
                if (!acc.is_valid_element(i)) {
                    continue;
                }
                const auto xy = acc.get_multidimensional_index(i);
                if (uint(xy[1]) >= tile.z) {
                    continue;
                }
                const float gate = float(staged[xy[1] * N + xy[0]]);
                const float up = float(bfloat(acc[i]));
                tensor_graph_check(up, status);
                const auto value = bfloat(bf16_activations ? tensor_affine_bf16_swiglu(gate, up)
                                                           : tensor_graph_swiglu_value(gate, up));
                tensor_graph_check(float(value), status);
                output[ulong(tile.y + xy[1]) * shape.x + column + xy[0]] = value;
            }
        }
    });
}

#define TENSOR_Q4_STAGED_SWIGLU(Suffix, Aligned)                                                                       \
    kernel void tensor_affine_expert_swiglu_q4_m32_staged##Suffix(const device uchar* gw [[buffer(0)]],                \
                                                                  const device uchar* gs [[buffer(1)]],                \
                                                                  const device uchar* gb [[buffer(2)]],                \
                                                                  const device uchar* uw [[buffer(3)]],                \
                                                                  const device uchar* us [[buffer(4)]],                \
                                                                  const device uchar* ub [[buffer(5)]],                \
                                                                  device bfloat* input [[buffer(6)]],                  \
                                                                  device bfloat* output [[buffer(7)]],                 \
                                                                  device atomic_uint* status [[buffer(8)]],            \
                                                                  const device uint4* tiles [[buffer(9)]],             \
                                                                  constant uint2& shape [[buffer(10)]],                \
                                                                  constant uint& bf16_activations [[buffer(11)]],      \
                                                                  uint2 grid [[threadgroup_position_in_grid]],         \
                                                                  uint simd [[simdgroup_index_in_threadgroup]],        \
                                                                  uint lane [[thread_index_in_simdgroup]]) {           \
        threadgroup bfloat staged[4 * 32 * 32];                                                                        \
        tensor_affine_expert_swiglu_q4_m32_staged_impl<Aligned>({gw, gs, gb},                                          \
                                                                {uw, us, ub},                                          \
                                                                input,                                                 \
                                                                output,                                                \
                                                                status,                                                \
                                                                tiles,                                                 \
                                                                shape,                                                 \
                                                                bf16_activations,                                      \
                                                                grid,                                                  \
                                                                simd,                                                  \
                                                                lane,                                                  \
                                                                staged);                                               \
    }
TENSOR_Q4_STAGED_SWIGLU(, false)
TENSOR_Q4_STAGED_SWIGLU(_aligned, true)
#undef TENSOR_Q4_STAGED_SWIGLU

kernel void
tensor_affine_expert_down_q4_m32_staged(const device uchar* w [[buffer(0)]], const device uchar* s [[buffer(1)]],
                                        const device uchar* b [[buffer(2)]], device bfloat* input [[buffer(3)]],
                                        device bfloat* output [[buffer(4)]], device atomic_uint* status [[buffer(5)]],
                                        const device uint4* tiles [[buffer(6)]], constant uint4& shape [[buffer(7)]],
                                        uint2 grid [[threadgroup_position_in_grid]],
                                        uint simd [[simdgroup_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]]) {
    if (grid.y >= tiles[0].x) {
        return;
    }
    constexpr uint N = 32, Panel = N * 32;
    const uint4 tile = tiles[grid.y + 1];
    const uint column = (grid.x * 2 + simd) * N;
    threadgroup bfloat staged[4 * Panel];
    tensor_affine_expert_m32_rows(tile.z, [&](auto rows) {
        auto acc = tensor_affine_expert_q4_accumulate<decltype(rows)::value>(
            {w, s, b}, input, shape.xy, tile, column, lane, staged + simd * 2 * Panel);
        for (uint i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) {
                continue;
            }
            const auto xy = acc.get_multidimensional_index(i);
            if (uint(xy[1]) >= tile.z) {
                continue;
            }
            const auto value = bfloat(acc[i]);
            tensor_graph_check(float(value), status);
            output[ulong(tile.y + xy[1]) * shape.x + column + xy[0]] = value;
        }
    });
}

// Stage the two affine projections with BF16 inputs and FP16 weights. Each SIMD
// group owns one projection and parks its BF16 sums before the SwiGLU epilogue.
template <uint Bits, bool Aligned>
inline auto tensor_expert_affine_codes32(const device uchar* codes, uint block) {
    if constexpr (Bits == 4) {
        return tensor_affine_expert_q4_codes<Aligned>(codes, block);
    } else {
        struct Q8Block {
            uchar4 lanes[8];
        };
        return reinterpret_cast<const device Q8Block*>(codes)[block];
    }
}

template <uint Bits, typename Codes>
inline half4 tensor_expert_affine_weights4(Codes codes, uint chunk, float scale, float bias) {
    if constexpr (Bits == 4) {
        const uint word = codes[chunk / 2] >> ((chunk % 2) * 16);
        return half4(fma(float4((uint4(word) >> uint4(0, 4, 8, 12)) & 15u), float4(scale), float4(bias)));
    } else {
        return half4(fma(float4(codes.lanes[chunk]), float4(scale), float4(bias)));
    }
}

template <uint Bits, uint Group, bool Aligned>
struct TensorExpertAffineRow {
    const device uchar* codes;
    const device uchar* scales;
    const device uchar* biases;
    ulong coefficient;

    TensorExpertAffineRow(TensorAffineWeights w, uint width, ulong row) :
        codes(w.words + row * (width / 8 * Bits)), scales(w.scales), biases(w.biases),
        coefficient(row * (width / Group)) {
    }

    auto payload(uint step) const thread {
        return tensor_expert_affine_codes32<Bits, Aligned>(codes, step);
    }
    float2 metadata(uint step) const thread {
        const ulong index = coefficient + step / (Group / 32);
        return {tensor_affine_expert_q4_coefficient<Aligned>(scales, index),
                tensor_affine_expert_q4_coefficient<Aligned>(biases, index)};
    }
};

template <uint M, uint Bits, uint Group, bool Aligned>
inline void tensor_expert_affine_fp16_stage(TensorAffineWeights w, device bfloat* input, uint2 shape, uint4 tile,
                                            uint column, uint lane, threadgroup half* stage) {
    using namespace mpp::tensor_ops;
    constexpr uint N = 32, K = 32, Panel = N * K;
    const TensorExpertAffineRow<Bits, Group, Aligned> weights(w, shape.y, ulong(tile.x) * shape.x + column + lane);
    auto a = tensor(
        input + ulong(tile.y) * shape.y, dextents<int, 2>{int(shape.y), int(tile.z)}, array<int, 2>{1, int(shape.y)});
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> b0(stage, dextents<int, 2>{K, N}, array<int, 2>{1, K});
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> b1(
        stage + Panel, dextents<int, 2>{K, N}, array<int, 2>{1, K});
    auto rhs0 = b0.slice<K, N>(0, 0), rhs1 = b1.slice<K, N>(0, 0);
    auto lhs = a.slice<K, M>(0, 0);
    constexpr auto descriptor =
        matmul2d_descriptor(M, N, K, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<1>> op;
    auto acc = op.template get_destination_cooperative_tensor<decltype(lhs), decltype(rhs0), float>();
    for (uint i = 0; i < acc.get_capacity(); ++i) {
        acc[i] = 0.f;
    }
    auto codes = weights.payload(0);
    auto coefficients = weights.metadata(0);
    for (uint step = 0; step < shape.y / K; ++step) {
        const bool second = step % 2;
        auto target = reinterpret_cast<threadgroup half4*>(stage + (second ? Panel : 0) + lane * K);
#pragma unroll
        for (uint i = 0; i < 8; ++i) {
            target[i] = tensor_expert_affine_weights4<Bits>(codes, i, coefficients.x, coefficients.y);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (step + 1 < shape.y / K) {
            codes = weights.payload(step + 1);
            if ((step + 1) % (Group / K) == 0) {
                coefficients = weights.metadata(step + 1);
            }
        }
        lhs = a.slice<K, M>(step * K, 0);
        if (second) {
            op.run(lhs, rhs1, acc);
        } else {
            op.run(lhs, rhs0, acc);
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    auto parked = reinterpret_cast<threadgroup bfloat*>(stage);
    for (uint i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) {
            continue;
        }
        const auto xy = acc.get_multidimensional_index(i);
        if (uint(xy[1]) < tile.z) {
            parked[xy[1] * N + xy[0]] = bfloat(acc[i]);
        }
    }
}

// An expert with only one or two live routes uses one output column per lane.
// Add each 32-element group's ordered FP32 dot before starting the next group.
template <bool Aligned, uint Bits = 4, uint Group = 64, uint Rows = 2>
inline void tensor_expert_affine_fp16_columns(TensorAffineWeights w, device bfloat* input, uint2 shape, uint4 tile,
                                              uint column, uint lane, threadgroup half* stage) {
    const TensorExpertAffineRow<Bits, Group, Aligned> weights(w, shape.y, ulong(tile.x) * shape.x + column + lane);
    // Reuse one FP16 decode across the live routes, and read eight BF16 inputs
    // at a time without changing the order of the FP32 products.
    float sums[Rows] = {};
    for (uint step = 0; step < shape.y / 32; ++step) {
        const auto codes = weights.payload(step);
        const auto coefficients = weights.metadata(step);
        half4 decoded[8];
#pragma unroll
        for (uint chunk = 0; chunk < 8; ++chunk) {
            decoded[chunk] = tensor_expert_affine_weights4<Bits>(codes, chunk, coefficients.x, coefficients.y);
        }
#pragma unroll
        for (uint row = 0; row < Rows; ++row) {
            if (row >= tile.z) {
                break;
            }
            const auto x = reinterpret_cast<const device uint4*>(input + ulong(tile.y + row) * shape.y) + step * 4;
            float partial = 0.f;
#pragma unroll
            for (uint chunk = 0; chunk < 4; ++chunk) {
                const uint4 pair = x[chunk];
                const float4 a = float4(as_type<bfloat4>(pair.xy)), b = float4(as_type<bfloat4>(pair.zw));
                const float4 w0 = float4(decoded[2 * chunk]), w1 = float4(decoded[2 * chunk + 1]);
                partial = partial + w0.x * a.x;
                partial = partial + w0.y * a.y;
                partial = partial + w0.z * a.z;
                partial = partial + w0.w * a.w;
                partial = partial + w1.x * b.x;
                partial = partial + w1.y * b.y;
                partial = partial + w1.z * b.z;
                partial = partial + w1.w * b.w;
            }
            sums[row] += partial;
        }
    }
    auto parked = reinterpret_cast<threadgroup bfloat*>(stage);
#pragma unroll
    for (uint row = 0; row < Rows; ++row) {
        if (row < tile.z) {
            parked[row * 32 + lane] = bfloat(sums[row]);
        }
    }
}

// For short decode batches, each SIMD lane owns a projection column.
template <uint Bits>
kernel void
tensor_affine_fp16_weights_short(const device uchar* codes [[buffer(0)]], const device uchar* scales [[buffer(1)]],
                                 const device uchar* biases [[buffer(2)]], const device bfloat* input [[buffer(3)]],
                                 device float* output [[buffer(4)]], device atomic_uint* status [[buffer(5)]],
                                 constant uint4& p [[buffer(6)]], uint2 tile [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
#pragma clang fp reassociate(off)
    constexpr uint Rows = 4;
    const uint column = 128 * tile.x + tid, token = tile.y * Rows;
    if (column >= p.x) {
        return;
    }
    const uint live = min(Rows, p.z - token);
    const auto row = codes + ulong(column) * (p.y / 8 * Bits);
    const auto x = reinterpret_cast<const device bfloat4*>(input + ulong(token) * p.y);
    float total[Rows] = {};
    for (uint step = 0; step < p.y / 32; ++step) {
        const ulong c = ulong(column) * (p.y / 64) + step / 2;
        const float scale = tensor_graph_bf16(scales, c), bias = tensor_graph_bf16(biases, c);
        float sum[Rows] = {};
#pragma unroll
        for (uint i = 0; i < 4; ++i) {
            float4 first, second;
            tensor_affine_codes<Bits>(row + (step * 4 + i) * Bits, first, second);
            const float4 w0 = float4(half4(fma(first, float4(scale), float4(bias))));
            const float4 w1 = float4(half4(fma(second, float4(scale), float4(bias))));
            for (uint r = 0; r < live; ++r) {
                const auto a = x + r * (p.y / 4) + step * 8 + i * 2;
                const float4 a0 = float4(a[0]), a1 = float4(a[1]);
                sum[r] = sum[r] + w0.x * a0.x;
                sum[r] = sum[r] + w0.y * a0.y;
                sum[r] = sum[r] + w0.z * a0.z;
                sum[r] = sum[r] + w0.w * a0.w;
                sum[r] = sum[r] + w1.x * a1.x;
                sum[r] = sum[r] + w1.y * a1.y;
                sum[r] = sum[r] + w1.z * a1.z;
                sum[r] = sum[r] + w1.w * a1.w;
            }
        }
        for (uint r = 0; r < live; ++r) {
            total[r] += sum[r];
        }
    }
    for (uint r = 0; r < live; ++r) {
        const float raw = float(bfloat(total[r]));
        const float low = raw * 0.25f;
        const float value = Bits == 6 ? total[r]
                            : p.w     ? float(bfloat(low / (1.f + fast::exp2(-1.44269504089f * low))))
                                      : raw;
        tensor_graph_check(value, status);
        output[ulong(token + r) * p.x + column] = value;
    }
}

template [[host_name("tensor_affine_q8_fp16_weights_short")]]
kernel void
tensor_affine_fp16_weights_short<8>(const device uchar*, const device uchar*, const device uchar*, const device bfloat*,
                                    device float*, device atomic_uint*, constant uint4&, uint2, uint);
template [[host_name("tensor_affine_q6_fp16_weights_short")]]
kernel void
tensor_affine_fp16_weights_short<6>(const device uchar*, const device uchar*, const device uchar*, const device bfloat*,
                                    device float*, device atomic_uint*, constant uint4&, uint2, uint);

// Parallelize independent 32-weight dots. Add the FP32 group results in K order.
template <uint MaxGroups, bool Aligned>
kernel void
tensor_affine_q8_fp16_ordered_groups(const device uchar* codes [[buffer(0)]], const device uchar* scales [[buffer(1)]],
                                     const device uchar* biases [[buffer(2)]], const device bfloat* input [[buffer(3)]],
                                     device float* output [[buffer(4)]], device atomic_uint* status [[buffer(5)]],
                                     constant uint4& p [[buffer(6)]], uint2 tile [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
#pragma clang fp reassociate(off)
    constexpr uint Columns = MaxGroups == 256 ? 2 : 8, Rows = 4, Threads = 128;
    threadgroup float dots[MaxGroups][Rows][Columns];
    const uint col = tid % Columns, column = tile.x * Columns + col, token = tile.y * Rows;
    const uint groups = p.y / 32, live = min(Rows, p.z - token);
    const bool valid = column < p.x;
    const auto row = codes + ulong(column) * p.y;
    for (uint g = tid / Columns; g < groups; g += Threads / Columns) {
        float sum[Rows] = {};
        if (valid) {
            const ulong c = ulong(column) * (p.y / 64) + g / 2;
            const float scale = tensor_graph_bf16(scales, c), bias = tensor_graph_bf16(biases, c);
            const auto x = reinterpret_cast<const device bfloat4*>(input) + ulong(token) * (p.y / 4) + g * 8;
#pragma unroll
            for (uint d = 0; d < 8; ++d) {
                const auto source = row + 32 * g + 4 * d;
                float4 q;
                if constexpr (Aligned) {
                    q = float4(*reinterpret_cast<const device uchar4*>(source));
                } else {
                    const uint word = reinterpret_cast<const device TensorAffineWord*>(source)->value;
                    q = float4((uint4(word) >> uint4(0, 8, 16, 24)) & 255u);
                }
                const float4 weight = float4(half4(fma(q, float4(scale), float4(bias))));
                for (uint r = 0; r < live; ++r) {
                    const float4 a = float4(x[r * (p.y / 4) + d]);
                    sum[r] = sum[r] + weight.x * a.x;
                    sum[r] = sum[r] + weight.y * a.y;
                    sum[r] = sum[r] + weight.z * a.z;
                    sum[r] = sum[r] + weight.w * a.w;
                }
            }
        }
        for (uint r = 0; r < live; ++r) {
            dots[g][r][col] = sum[r];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint r = tid / Columns;
    if (r >= live || !valid) {
        return;
    }
    float total = 0.f;
    for (uint g = 0; g < groups; ++g) {
        total += dots[g][r][col];
    }
    const float raw = float(bfloat(total));
    const float low = raw * 0.25f;
    const float value = p.w ? float(bfloat(low / (1.f + fast::exp2(-1.44269504089f * low)))) : raw;
    tensor_graph_check(value, status);
    output[ulong(token + r) * p.x + column] = value;
}

#define TENSOR_AFFINE_Q8_ORDERED_GROUPS_IMPL(Name, Groups, Aligned)                                                    \
    template [[host_name(#Name)]]                                                                                      \
    kernel void tensor_affine_q8_fp16_ordered_groups<Groups, Aligned>(const device uchar*,                             \
                                                                      const device uchar*,                             \
                                                                      const device uchar*,                             \
                                                                      const device bfloat*,                            \
                                                                      device float*,                                   \
                                                                      device atomic_uint*,                             \
                                                                      constant uint4&,                                 \
                                                                      uint2,                                           \
                                                                      uint)
#define TENSOR_AFFINE_Q8_ORDERED_GROUPS(Name, Groups)                                                                  \
    TENSOR_AFFINE_Q8_ORDERED_GROUPS_IMPL(Name, Groups, true);                                                          \
    TENSOR_AFFINE_Q8_ORDERED_GROUPS_IMPL(Name##_unaligned, Groups, false)
TENSOR_AFFINE_Q8_ORDERED_GROUPS(tensor_affine_q8_fp16_ordered_groups_8, 8);
TENSOR_AFFINE_Q8_ORDERED_GROUPS(tensor_affine_q8_fp16_ordered_groups_64, 64);
TENSOR_AFFINE_Q8_ORDERED_GROUPS(tensor_affine_q8_fp16_ordered_groups_128, 128);
TENSOR_AFFINE_Q8_ORDERED_GROUPS(tensor_affine_q8_fp16_ordered_groups_256, 256);
#undef TENSOR_AFFINE_Q8_ORDERED_GROUPS
#undef TENSOR_AFFINE_Q8_ORDERED_GROUPS_IMPL

kernel void tensor_affine_expert_swiglu_q4_q8_fp16(
    const device uchar* gw [[buffer(0)]], const device uchar* gs [[buffer(1)]], const device uchar* gb [[buffer(2)]],
    const device uchar* uw [[buffer(3)]], const device uchar* us [[buffer(4)]], const device uchar* ub [[buffer(5)]],
    const device uchar* sgw [[buffer(6)]], const device uchar* sgs [[buffer(7)]], const device uchar* sgb [[buffer(8)]],
    const device uchar* suw [[buffer(9)]], const device uchar* sus [[buffer(10)]],
    const device uchar* sub [[buffer(11)]], device bfloat* grouped [[buffer(12)]], device bfloat* dense [[buffer(13)]],
    const device uint4* tiles [[buffer(14)]], device bfloat* routed_output [[buffer(15)]],
    device float* dense_output [[buffer(16)]], device atomic_uint* status [[buffer(17)]],
    constant uint4& p [[buffer(18)]], uint2 grid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint N = 32, Panel = N * 32;
    const uint count = tiles[0].x;
    const bool shared = grid.y >= count;
    const uint first = shared ? (grid.y - count) * 32 : 0;
    if (shared && first >= p.z) {
        return;
    }
    const uint4 tile = shared ? uint4(0, first, min(32u, p.z - first), 0) : tiles[grid.y + 1];
    const uint column = grid.x * N;
    threadgroup half stage[4 * Panel];
    auto current = stage + simd * 2 * Panel;
    if (shared) {
        const auto weights = simd == 0 ? TensorAffineWeights{sgw, sgs, sgb} : TensorAffineWeights{suw, sus, sub};
        if (p.w & 2u) {
            tensor_expert_affine_fp16_columns<false, 8, 128, 4>(weights, dense, p.xy, tile, column, lane, current);
        } else if (p.z <= 2) {
            tensor_expert_affine_fp16_columns<false, 8, 128>(weights, dense, p.xy, tile, column, lane, current);
        } else {
            tensor_affine_expert_m32_rows(tile.z, [&](auto rows) {
                tensor_expert_affine_fp16_stage<decltype(rows)::value, 8, 128, false>(
                    weights, dense, p.xy, tile, column, lane, current);
            });
        }
    } else {
        const auto weights = simd == 0 ? TensorAffineWeights{gw, gs, gb} : TensorAffineWeights{uw, us, ub};
        const bool narrow = tile.z <= 2 && (grid.y == 0 || tiles[grid.y].x != tile.x);
        const auto run = [&](auto aligned) {
            if (p.w & 2u) {
                tensor_expert_affine_fp16_columns<decltype(aligned)::value, 4, 64, 4>(
                    weights, grouped, p.xy, tile, column, lane, current);
            } else if (narrow) {
                tensor_expert_affine_fp16_columns<decltype(aligned)::value>(
                    weights, grouped, p.xy, tile, column, lane, current);
            } else {
                tensor_affine_expert_m32_rows(tile.z, [&](auto rows) {
                    tensor_expert_affine_fp16_stage<decltype(rows)::value, 4, 64, decltype(aligned)::value>(
                        weights, grouped, p.xy, tile, column, lane, current);
                });
            }
        };
        if (p.w & 1u) {
            run(true_type{});
        } else {
            run(false_type{});
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd != 1) {
        return;
    }
    const auto gate = reinterpret_cast<threadgroup bfloat*>(stage);
    const auto up = reinterpret_cast<threadgroup bfloat*>(current);
    for (uint row = 0; row < tile.z; ++row) {
        const float g = float(gate[row * N + lane]), u = float(up[row * N + lane]);
        const auto value = bfloat(u * (g / (1.f + fast::exp2(-1.44269504089f * g))));
        tensor_graph_check(g, status);
        tensor_graph_check(u, status);
        tensor_graph_check(float(value), status);
        const ulong at = ulong(tile.y + row) * p.x + column + lane;
        if (shared) {
            dense_output[at] = float(value);
        } else {
            routed_output[at] = value;
        }
    }
}

kernel void tensor_affine_expert_down_q4_q8_fp16(
    const device uchar* rw [[buffer(0)]], const device uchar* rs [[buffer(1)]], const device uchar* rb [[buffer(2)]],
    const device uchar* sw [[buffer(3)]], const device uchar* ss [[buffer(4)]], const device uchar* sb [[buffer(5)]],
    device bfloat* routed_input [[buffer(6)]], device bfloat* shared_input [[buffer(7)]],
    const device uint4* tiles [[buffer(8)]], device bfloat* routed_output [[buffer(9)]],
    device bfloat* shared_output [[buffer(10)]], device atomic_uint* status [[buffer(11)]],
    constant uint4& p [[buffer(12)]], uint2 grid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint N = 32, Panel = N * 32;
    const uint count = tiles[0].x;
    const bool shared = grid.y >= count;
    const uint first = shared ? (grid.y - count) * 32 : 0;
    if (shared && first >= p.z) {
        return;
    }
    const uint4 tile = shared ? uint4(0, first, min(32u, p.z - first), 0) : tiles[grid.y + 1];
    const uint column = (grid.x * 2 + simd) * N;
    threadgroup half stage[4 * Panel];
    auto current = stage + simd * 2 * Panel;
    if (shared) {
        const TensorAffineWeights weights{sw, ss, sb};
        if (p.w & 2u) {
            tensor_expert_affine_fp16_columns<false, 8, 128, 4>(
                weights, shared_input, p.xy, tile, column, lane, current);
        } else if (p.z <= 2) {
            tensor_expert_affine_fp16_columns<false, 8, 128>(weights, shared_input, p.xy, tile, column, lane, current);
        } else {
            tensor_affine_expert_m32_rows(tile.z, [&](auto rows) {
                tensor_expert_affine_fp16_stage<decltype(rows)::value, 8, 128, false>(
                    weights, shared_input, p.xy, tile, column, lane, current);
            });
        }
    } else {
        const TensorAffineWeights weights{rw, rs, rb};
        const bool narrow = tile.z <= 2 && (grid.y == 0 || tiles[grid.y].x != tile.x);
        const auto run = [&](auto aligned) {
            if (p.w & 2u) {
                tensor_expert_affine_fp16_columns<decltype(aligned)::value, 4, 64, 4>(
                    weights, routed_input, p.xy, tile, column, lane, current);
            } else if (narrow) {
                tensor_expert_affine_fp16_columns<decltype(aligned)::value>(
                    weights, routed_input, p.xy, tile, column, lane, current);
            } else {
                tensor_affine_expert_m32_rows(tile.z, [&](auto rows) {
                    tensor_expert_affine_fp16_stage<decltype(rows)::value, 4, 64, decltype(aligned)::value>(
                        weights, routed_input, p.xy, tile, column, lane, current);
                });
            }
        };
        if (p.w & 1u) {
            run(true_type{});
        } else {
            run(false_type{});
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    auto output = shared ? shared_output : routed_output;
    const auto values = reinterpret_cast<threadgroup bfloat*>(current);
    for (uint row = 0; row < tile.z; ++row) {
        const auto value = values[row * N + lane];
        tensor_graph_check(float(value), status);
        output[ulong(tile.y + row) * p.x + column + lane] = value;
    }
}

kernel void tensor_swiglu_bf16(const device bfloat* gate [[buffer(0)]], const device bfloat* up [[buffer(1)]],
                               device bfloat* output [[buffer(2)]], constant uint& count [[buffer(3)]],
                               constant uint& bf16_activations [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i < count) {
        const float g = float(gate[i]);
        output[i] = bfloat(bf16_activations ? tensor_affine_bf16_swiglu(g, float(up[i]))
                                            : float(up[i]) * (g * tensor_graph_sigmoid(g)));
    }
}

inline float tensor_graph_sorted_expert_sum_bf16(const device bfloat* values, const device uint* inverse,
                                                 const device float* probabilities, uint width, uint slots, uint i) {
    float sum = 0.f;
    for (uint slot = 0; slot < slots; ++slot) {
        const uint position = inverse[slot];
        if (position != UINT_MAX) {
            sum += probabilities[slot] * float(values[ulong(position) * width + i]);
        }
    }
    return sum;
}

inline float tensor_sigmoid_mean4(const device float* gates, const device float* values, uint width, uint2 i) {
    const uint base = i.y * (4 * width) + i.x;
    float sum = 0.f;
#pragma unroll
    for (uint stream = 0; stream < 4; ++stream) {
        const uint index = base + stream * width;
        sum += values[index] * tensor_graph_sigmoid(gates[index]);
    }
    return sum * 0.25f;
}

kernel void
tensor_stream_rms_bf16(const device float* input [[buffer(0)]], const device uchar* gain [[buffer(1)]],
                       device float* output [[buffer(2)]], device bfloat* packed [[buffer(3)]],
                       constant uint3& p [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[8];
    const ulong base = (ulong(group.y) * p.x + group.x) * p.y;
    float squares = 0.f;
    for (uint d = tid; d < p.y; d += 256) {
        const float x = p.z ? input[base + d] : float(bfloat(input[base + d]));
        squares += x * x;
    }
    const float sum = simd_sum(squares);
    if (!lane) {
        partial[simd] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.f;
    for (uint sg = 0; sg < 8; ++sg) {
        total += partial[sg];
    }
    const float mean = total / float(p.y) + 1e-6f;
    const float inverse = p.z ? rsqrt(mean) : precise::rsqrt(mean);
    for (uint d = tid; d < p.y; d += 256) {
        const float x = p.z ? input[base + d] : float(bfloat(input[base + d]));
        const float scale = 1.f + tensor_graph_bf16(gain, group.x * p.y + d);
        const float normalized = (x * inverse) * scale;
        packed[base + d] = bfloat(normalized);
        output[base + d] = p.z ? normalized : float(bfloat(normalized));
    }
}

kernel void tensor_sigmoid_mean4_f32(const device float* gates [[buffer(0)]], const device float* values [[buffer(1)]],
                                     device float* output [[buffer(2)]], constant uint& width [[buffer(3)]],
                                     uint2 i [[thread_position_in_grid]]) {
    if (i.x < width) {
        output[i.y * width + i.x] = tensor_sigmoid_mean4(gates, values, width, i);
    }
}

kernel void
tensor_sigmoid_mean4_f32_bf16(const device float* gates [[buffer(0)]], const device float* values [[buffer(1)]],
                              device float* output [[buffer(2)]], device bfloat* packed [[buffer(3)]],
                              constant uint& width [[buffer(4)]], uint2 i [[thread_position_in_grid]]) {
    if (i.x < width) {
        const uint offset = i.y * width + i.x;
        const float value = tensor_sigmoid_mean4(gates, values, width, i);
        output[offset] = value;
        packed[offset] = bfloat(value);
    }
}

template <uint Bits, bool Paired>
inline void tensor_affine_mix4(const device uchar* w, const device uchar* scales, const device uchar* biases,
                               const device float4* x0, const device float* values0, device float* y0,
                               const device float4* x1, const device float* values1, device float* y1,
                               device atomic_uint* status, uint3 p, uint column, uint lane) {
    if (column >= p.x) {
        return;
    }
    const auto first = x0[2 * lane], second = x0[2 * lane + 1];
    const float input_sum = dot(first + second, float4(1.f));
    float4 first1, second1;
    float input_sum1;
    if constexpr (Paired) {
        first1 = x1[2 * lane];
        second1 = x1[2 * lane + 1];
        input_sum1 = dot(first1 + second1, float4(1.f));
    }
    float sum0 = 0.f, sum1 = 0.f;
    for (uint stream = 0; stream < 4; ++stream) {
        const uint row = stream * p.x + column;
        const ulong index = ulong(row) * (256 / p.y) + (lane * 8) / p.y;
        float4 q0, q1;
        tensor_affine_codes<Bits>(w + (ulong(row) * 32 + lane) * Bits, q0, q1);
        const float scale = tensor_affine_coefficient(scales, index, p.z);
        const float bias = tensor_affine_coefficient(biases, index, p.z);
        const float gate0 = simd_sum(0.f + fma(scale, dot(q0, first) + dot(q1, second), bias * input_sum));
        if (lane == 0) {
            tensor_graph_check(gate0, status);
            sum0 += values0[row] * tensor_graph_sigmoid(gate0);
        }
        if constexpr (Paired) {
            const float gate1 = simd_sum(0.f + fma(scale, dot(q0, first1) + dot(q1, second1), bias * input_sum1));
            if (lane == 0) {
                tensor_graph_check(gate1, status);
                sum1 += values1[row] * tensor_graph_sigmoid(gate1);
            }
        }
    }
    if (lane == 0) {
        y0[column] = sum0 * 0.25f;
        if constexpr (Paired) {
            y1[column] = sum1 * 0.25f;
        }
    }
}

#define TENSOR_AFFINE_MIX4(Bits)                                                                                       \
    kernel void tensor_affine_mix4_q##Bits(const device uchar* w [[buffer(0)]],                                        \
                                           const device uchar* s [[buffer(1)]],                                        \
                                           const device uchar* b [[buffer(2)]],                                        \
                                           const device float4* x [[buffer(3)]],                                       \
                                           const device float* v [[buffer(4)]],                                        \
                                           device float* y [[buffer(5)]],                                              \
                                           device atomic_uint* status [[buffer(6)]],                                   \
                                           constant packed_uint3& p [[buffer(7)]],                                     \
                                           uint g [[threadgroup_position_in_grid]],                                    \
                                           uint simd [[simdgroup_index_in_threadgroup]],                               \
                                           uint lane [[thread_index_in_simdgroup]]) {                                  \
        tensor_affine_mix4<Bits, false>(w, s, b, x, v, y, nullptr, nullptr, nullptr, status, p, 4 * g + simd, lane);   \
    }
TENSOR_AFFINE_MIX4(4)
TENSOR_AFFINE_MIX4(5)
TENSOR_AFFINE_MIX4(6)
TENSOR_AFFINE_MIX4(8)
#undef TENSOR_AFFINE_MIX4

#define TENSOR_AFFINE_MIX4_PAIR(Bits)                                                                                  \
    kernel void tensor_affine_mix4_pair_q##Bits(const device uchar* w [[buffer(0)]],                                   \
                                                const device uchar* s [[buffer(1)]],                                   \
                                                const device uchar* b [[buffer(2)]],                                   \
                                                const device float4* x0 [[buffer(3)]],                                 \
                                                const device float* v0 [[buffer(4)]],                                  \
                                                device float* y0 [[buffer(5)]],                                        \
                                                const device float4* x1 [[buffer(6)]],                                 \
                                                const device float* v1 [[buffer(7)]],                                  \
                                                device float* y1 [[buffer(8)]],                                        \
                                                device atomic_uint* status [[buffer(9)]],                              \
                                                constant packed_uint3& p [[buffer(10)]],                               \
                                                uint g [[threadgroup_position_in_grid]],                               \
                                                uint simd [[simdgroup_index_in_threadgroup]],                          \
                                                uint lane [[thread_index_in_simdgroup]]) {                             \
        tensor_affine_mix4<Bits, true>(w, s, b, x0, v0, y0, x1, v1, y1, status, p, 4 * g + simd, lane);                \
    }
TENSOR_AFFINE_MIX4_PAIR(4)
TENSOR_AFFINE_MIX4_PAIR(5)
TENSOR_AFFINE_MIX4_PAIR(6)
TENSOR_AFFINE_MIX4_PAIR(8)
#undef TENSOR_AFFINE_MIX4_PAIR

struct TensorAffineHcShape {
    uint hidden, rank, inject, pending, bf16;
};

struct TensorHcChunk {
    float4 first, second, third, fourth;
    float sum;
};

inline TensorHcChunk tensor_hc_chunk(const threadgroup float4* x) {
    const float4 a = x[0], b = x[1], c = x[2], d = x[3];
    return {a, b, c, d, dot((a + b) + (c + d), float4(1.f))};
}

inline float tensor_hc_q8_dot(TensorAffineWeights w, ulong row, uint columns, uint chunk, TensorHcChunk x) {
    const auto packed = w.words + row * columns + chunk * 16;
    float4 q0, q1, q2, q3;
    tensor_affine_codes<8>(packed, q0, q1);
    tensor_affine_codes<8>(packed + 8, q2, q3);
    const float dot8_lo = dot(q0, x.first) + dot(q1, x.second);
    const float dot8_hi = dot(q2, x.third) + dot(q3, x.fourth);
    const ulong coefficient = row * (columns / 64) + chunk / 4;
    const float scale = tensor_graph_bf16(w.scales, coefficient);
    const float bias = tensor_graph_bf16(w.biases, coefficient);
    return fma(scale, dot8_lo + dot8_hi, bias * x.sum);
}

inline float tensor_hc_injection(float raw) {
    return 2.f * tensor_graph_sigmoid(raw * 0.25f);
}

inline float tensor_hc_round_bf16(float value) {
    return float(bfloat(value));
}

inline float tensor_hc_round_injection(float raw) {
    return tensor_hc_round_bf16(2.f / (1.f + exp(-raw * 0.25f)));
}

inline float tensor_hc_bf16_residual(float residual, float branch, float injection) {
    return tensor_hc_round_bf16(tensor_hc_round_bf16(residual) +
                                tensor_hc_round_bf16(tensor_hc_round_bf16(branch) * injection));
}

inline void tensor_add_stream_residual_bf16_impl(device float* residual, float value, const device float* injection,
                                                 device atomic_uint* status, uint streams, uint width, uint2 i) {
    const ulong row = ulong(i.y) * streams;
    for (uint stream = 0; stream < streams; ++stream) {
        const float raw = float(bfloat(injection[row + stream]));
        const float scaled = float(bfloat(raw / float(streams)));
        // The packed HC epilogue rounds the completed sigmoid, before scaling the injection.
        const float gate = 2.f * float(bfloat(1.f / (1.f + precise::exp(-scaled))));
        const ulong offset = (row + stream) * width + i.x;
        const float written = tensor_hc_bf16_residual(residual[offset], value, gate);
        residual[offset] = written;
        tensor_graph_check(written, status);
    }
}

template <class Input>
kernel void
tensor_affine_q8_dot_rows_fp32(const device uchar* codes [[buffer(0)]], const device uchar* scales [[buffer(1)]],
                               const device uchar* biases [[buffer(2)]], const device Input* input [[buffer(3)]],
                               device float* output [[buffer(4)]], device atomic_uint* status [[buffer(5)]],
                               constant uint3& p [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[8];
    const ulong w = ulong(group.x) * p.y;
    const ulong x = ulong(group.y) * p.y;
    float sum = 0.f;
    for (uint d = tid; d < p.y; d += 256) {
        const ulong c = (w + d) / p.z;
        const float weight = fma(float(codes[w + d]), tensor_graph_bf16(scales, c), tensor_graph_bf16(biases, c));
        sum += weight * float(input[x + d]);
    }
    sum = simd_sum(sum);
    if (lane == 0) {
        partial[sg] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float total = 0.f;
        for (uint i = 0; i < 8; ++i) {
            total += partial[i];
        }
        tensor_graph_check(total, status);
        output[ulong(group.y) * p.x + group.x] = total;
    }
}

#define TENSOR_AFFINE_Q8_DOT_SIGNATURE(Input)                                                                          \
    (const device uchar*,                                                                                              \
     const device uchar*,                                                                                              \
     const device uchar*,                                                                                              \
     const device Input*,                                                                                              \
     device float*,                                                                                                    \
     device atomic_uint*,                                                                                              \
     constant uint3&,                                                                                                  \
     uint2,                                                                                                            \
     uint,                                                                                                             \
     uint,                                                                                                             \
     uint)
template [[host_name("tensor_affine_q8_dot_rows_fp32")]]
kernel void tensor_affine_q8_dot_rows_fp32<float> TENSOR_AFFINE_Q8_DOT_SIGNATURE(float);
template [[host_name("tensor_affine_q8_dot_rows_bf16")]]
kernel void tensor_affine_q8_dot_rows_fp32<bfloat>
    TENSOR_AFFINE_Q8_DOT_SIGNATURE(bfloat);
#undef TENSOR_AFFINE_Q8_DOT_SIGNATURE

// FP32 image rows: scalar expert gates and hyper-connection injection weights
// are expanded when the image is prepared, before any activation is consumed.
kernel void
tensor_fp32_dot_rows_bf16(const device float* weights [[buffer(0)]], const device bfloat* input [[buffer(1)]],
                          device float* output [[buffer(2)]], device atomic_uint* status [[buffer(3)]],
                          constant uint2& p [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[8];
    float sum = 0.f;
    for (uint d = tid; d < p.y; d += 256) {
        sum += float(input[ulong(group.y) * p.y + d]) * weights[ulong(group.x) * p.y + d];
    }
    sum = simd_sum(sum);
    if (!lane) {
        partial[sg] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!tid) {
        float total = 0.f;
        for (uint i = 0; i < 8; ++i) {
            total += partial[i];
        }
        tensor_graph_check(total, status);
        output[ulong(group.y) * p.x + group.x] = total;
    }
}

kernel void
tensor_topk_selected_softmax_fp32(const device float* scores [[buffer(0)]], device uint* ids [[buffer(1)]],
                                  device float* weights [[buffer(2)]], constant uint2& p [[buffer(3)]],
                                  uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    float candidates[8];
    for (uint i = 0; i < 8; ++i) {
        const uint id = i * 32 + lane;
        candidates[i] = id < p.x ? scores[ulong(row) * p.x + id] : -INFINITY;
    }
    float maximum = 0.f, sum = 0.f, selected[8];
    for (uint slot = 0; slot < p.y; ++slot) {
        uint index = 0;
        for (uint i = 1; i < 8; ++i) {
            if (candidates[i] > candidates[index]) {
                index = i;
            }
        }
        const float score = simd_max(candidates[index]);
        const uint id = simd_min(candidates[index] == score ? index * 32 + lane : UINT_MAX);
        if (id == index * 32 + lane) {
            candidates[index] = -INFINITY;
        }
        if (slot == 0) {
            maximum = score;
        }
        if (lane == 0) {
            ids[ulong(row) * p.y + slot] = id;
            selected[slot] = fast::exp2((score - maximum) * 1.44269504089f);
            sum += selected[slot];
        }
    }
    if (lane == 0) {
        for (uint slot = 0; slot < p.y; ++slot) {
            weights[ulong(row) * p.y + slot] = selected[slot] / sum;
        }
    }
}

// Use identical FP32 arithmetic for materialized and deferred HC residuals.
inline float tensor_stream_factor(float dot) {
    return 2.f / (1.f + fast::exp2(-1.44269504089f * (dot * 0.25f)));
}

inline void tensor_add_stream_residual_fp32_impl(device float* residual, float value, const device float* injection,
                                                 device atomic_uint* status, uint streams, uint width, uint2 i) {
    const ulong first = ulong(i.y) * streams;
    for (uint stream = 0; stream < streams; ++stream) {
        const float factor =
            streams == 4 ? tensor_stream_factor(injection[first + stream])
                         : 2.f / (1.f + fast::exp2(-1.44269504089f * (injection[first + stream] / float(streams))));
        const ulong offset = (first + stream) * width + i.x;
        const float updated = fma(value, factor, residual[offset]);
        residual[offset] = updated;
        tensor_graph_check(updated, status);
    }
}

kernel void
tensor_add_sorted_experts_fp32(const device bfloat* experts [[buffer(0)]], const device uint* inverse [[buffer(1)]],
                               const device float* weights [[buffer(2)]], const device bfloat* shared [[buffer(3)]],
                               const device float* shared_gate [[buffer(4)]], device float* residual [[buffer(5)]],
                               const device float* injection [[buffer(6)]], device atomic_uint* status [[buffer(7)]],
                               constant uint3& p [[buffer(8)]], uint2 i [[thread_position_in_grid]]) {
    if (i.x >= p.x) {
        return;
    }
    float sum = 0.f;
    const ulong row = ulong(i.y) * p.y;
    for (uint slot = 0; slot < p.y; ++slot) {
        const uint position = inverse[row + slot];
        if (position != UINT_MAX) {
            sum = fma(weights[row + slot], float(experts[ulong(position) * p.x + i.x]), sum);
        }
    }
    const float gate = 1.f / (1.f + fast::exp2(-1.44269504089f * shared_gate[i.y]));
    sum = fma(gate, float(shared[ulong(i.y) * p.x + i.x]), sum);
    tensor_add_stream_residual_fp32_impl(residual, float(bfloat(sum)), injection, status, p.z, p.x, i);
}

kernel void
tensor_add_sorted_experts_bf16(const device bfloat* experts [[buffer(0)]], const device uint* inverse [[buffer(1)]],
                               const device float* weights [[buffer(2)]], const device float* shared [[buffer(3)]],
                               const device float* shared_gate [[buffer(4)]], device float* residual [[buffer(5)]],
                               const device float* injection [[buffer(6)]], device atomic_uint* status [[buffer(7)]],
                               constant uint3& p [[buffer(8)]], uint2 i [[thread_position_in_grid]]) {
    if (i.x >= p.x) {
        return;
    }
    float routed = 0.f;
    const ulong row = ulong(i.y) * p.y;
    for (uint slot = 0; slot < p.y; ++slot) {
        const uint position = inverse[row + slot];
        if (position != UINT_MAX) {
            const float value = float(experts[ulong(position) * p.x + i.x]);
            const float product = float(bfloat(weights[row + slot] * value));
            routed = float(bfloat(routed + product));
        }
    }
    const ulong offset = ulong(i.y) * p.x + i.x;
    const float gate = tensor_bf16_sigmoid(float(bfloat(shared_gate[i.y])));
    const float gated_shared = float(bfloat(gate * float(bfloat(shared[offset]))));
    tensor_add_stream_residual_bf16_impl(
        residual, float(bfloat(routed + gated_shared)), injection, status, p.z, p.x, i);
}

template <uint Values, bool Packed = false>
inline float tensor_hc_q8_ordered_dot(TensorAffineWeights weights, ulong row, uint columns, uint first,
                                      const threadgroup float* input) {
    const auto codes = weights.words + row * columns + first;
    const auto coefficient = row * (columns / 64) + first / 64;
    const float scale = tensor_graph_bf16(weights.scales, coefficient);
    const float bias = tensor_graph_bf16(weights.biases, coefficient);
    uchar4 low, high;
    if constexpr (Packed) {
        const auto words = reinterpret_cast<const device TensorAffineWord*>(codes);
        low = as_type<uchar4>(words[0].value);
        if constexpr (Values == 8) {
            high = as_type<uchar4>(words[1].value);
        }
    }
    float sum = 0.f, products = 0.f;
#pragma unroll
    for (uint i = 0; i < Values; ++i) {
        const float value = input[i];
        const float code = float(Packed ? (i < 4 ? low[i] : high[i - 4]) : codes[i]);
        sum += value;
        products = fma(value, code, products);
    }
    return fma(scale, products, bias * sum);
}

// One threadgroup normalizes one stream, then projects eight or sixteen down rows, or
// four inject rows from that stream. The second launch merges the four slices.
template <bool FixedShape>
kernel void
tensor_affine_hc_norm_down_q8(const device float* x0 [[buffer(0)]], const device float* x1 [[buffer(1)]],
                              const device float* x2 [[buffer(2)]], const device uchar* gain [[buffer(3)]],
                              const device uchar* dw [[buffer(4)]], const device uchar* ds [[buffer(5)]],
                              const device uchar* db [[buffer(6)]], const device uchar* iw [[buffer(7)]],
                              const device uchar* is [[buffer(8)]], const device uchar* ib [[buffer(9)]],
                              const device float* b0 [[buffer(10)]], const device float* b1 [[buffer(11)]],
                              const device float* b2 [[buffer(12)]], const device float* g0 [[buffer(13)]],
                              const device float* g1 [[buffer(14)]], const device float* g2 [[buffer(15)]],
                              device float* normalized [[buffer(16)]], device float* partial [[buffer(17)]],
                              device atomic_uint* status [[buffer(18)]], constant TensorAffineHcShape& p [[buffer(19)]],
                              uint3 grid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                              uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint streams = 4, rows_per_pass = 8;
    constexpr uint passes = FixedShape ? 2 : 1;
    constexpr uint rows_per_tile = rows_per_pass * passes;
    const uint hidden = FixedShape ? 2048u : p.hidden;
    const uint rank = FixedShape ? 256u : p.rank;
    const bool bf16 = FixedShape || p.bf16;
    const uint threads = bf16 ? 256 : 128;
    const uint stream = grid.x, tile = grid.y, token = grid.z;
    const uint base = stream * hidden;
    const uint columns = streams * hidden;
    const uint tiles = rank / rows_per_tile + p.inject;
    const auto x = tensor_select_row(x0, x1, x2, token) + base;
    const auto branch = tensor_select_row(b0, b1, b2, token);
    const auto gate = tensor_select_row(g0, g1, g2, token);
    const float injection =
        p.pending ? (bf16 ? tensor_hc_round_injection(gate[stream]) : tensor_hc_injection(gate[stream])) : 0.f;
    threadgroup float4 row4[2048 / 4];
    auto row = reinterpret_cast<threadgroup float*>(row4);
    threadgroup float squares_per_simd[8];
    float squares = 0.f;
#pragma unroll
    for (uint d = tid; d < hidden; d += threads) {
        const float v =
            bf16 ? (p.pending ? tensor_hc_bf16_residual(x[d], branch[d], injection) : tensor_hc_round_bf16(x[d]))
                 : (p.pending ? x[d] + branch[d] * injection : x[d]);
        row[d] = v;
        squares += v * v;
    }
    squares = simd_sum(squares);
    if (lane == 0) {
        squares_per_simd[simd] = squares;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.f;
    for (uint i = 0; i < threads / 32; ++i) {
        total += squares_per_simd[i];
    }
    const float mean = total / float(hidden) + 1e-6f;
    const float inv = bf16 ? fast::rsqrt(mean) : 1.f / sqrt(mean);
#pragma unroll
    for (uint d = tid; d < hidden; d += threads) {
        const float value = (row[d] * inv) * (1.f + tensor_graph_bf16(gain, base + d));
        row[d] = bf16 ? tensor_hc_round_bf16(value) : value;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool inject = tile == rank / rows_per_tile;
    const TensorAffineWeights w = inject ? TensorAffineWeights{iw, is, ib} : TensorAffineWeights{dw, ds, db};
    auto stream_partials = partial + (ulong(token) * streams + stream) * (rank + streams);
    if (bf16) {
        if (!inject || simd < streams) {
// Both down passes read the same normalized stream. Each output retains its own ordered fold.
#pragma unroll
            for (uint pass = 0; pass < passes; ++pass) {
                if (inject && pass != 0) {
                    break;
                }
                const uint first = inject ? simd : tile * rows_per_tile + pass * rows_per_pass + simd;
                float sum = 0.f;
                if (inject) {
#pragma unroll
                    for (uint d = lane * 4; d < hidden; d += 32 * 4) {
                        sum += tensor_hc_q8_ordered_dot<4, FixedShape>(w, first, columns, base + d, row + d);
                    }
                } else {
#pragma unroll
                    for (uint d = lane * 8; d < hidden; d += 32 * 8) {
                        sum += tensor_hc_q8_ordered_dot<8, FixedShape>(w, first, columns, base + d, row + d);
                    }
                }
                const float value = simd_sum(sum);
                if (lane == 0) {
                    tensor_graph_check(value, status);
                    stream_partials[inject ? rank + first : first] = value;
                }
            }
        }
    } else {
        const uint first = inject ? simd : tile * rows_per_tile + simd * 2;
        const uint count = inject ? 1 : 2;
        float result[2] = {};
        for (uint c = lane; c < hidden / 16; c += 32) {
            const auto values = tensor_hc_chunk(row4 + c * 4);
            const uint chunk = base / 16 + c;
            for (uint r = 0; r < count; ++r) {
                result[r] += tensor_hc_q8_dot(w, first + r, columns, chunk, values);
            }
        }
        for (uint r = 0; r < count; ++r) {
            const float value = simd_sum(result[r]);
            if (lane == 0) {
                tensor_graph_check(value, status);
                stream_partials[inject ? rank + first : first + r] = value;
            }
        }
    }
    auto normed = normalized + ulong(token) * columns + base;
    for (uint d = tile * threads + tid; d < hidden; d += tiles * threads) {
        normed[d] = row[d];
    }
}

#define TENSOR_HC_Q8_DOWN(Name, FixedShape)                                                                            \
    template [[host_name(#Name)]]                                                                                      \
    kernel void tensor_affine_hc_norm_down_q8<FixedShape>(const device float*,                                         \
                                                          const device float*,                                         \
                                                          const device float*,                                         \
                                                          const device uchar*,                                         \
                                                          const device uchar*,                                         \
                                                          const device uchar*,                                         \
                                                          const device uchar*,                                         \
                                                          const device uchar*,                                         \
                                                          const device uchar*,                                         \
                                                          const device uchar*,                                         \
                                                          const device float*,                                         \
                                                          const device float*,                                         \
                                                          const device float*,                                         \
                                                          const device float*,                                         \
                                                          const device float*,                                         \
                                                          const device float*,                                         \
                                                          device float*,                                               \
                                                          device float*,                                               \
                                                          device atomic_uint*,                                         \
                                                          constant TensorAffineHcShape&,                               \
                                                          uint3,                                                       \
                                                          uint,                                                        \
                                                          uint,                                                        \
                                                          uint);
TENSOR_HC_Q8_DOWN(tensor_affine_hc_norm_down_q8, false)
TENSOR_HC_Q8_DOWN(tensor_affine_hc_norm_down_q8_bf16_r256, true)
#undef TENSOR_HC_Q8_DOWN

inline float tensor_hc_join(const device float* partial, uint stride, uint row) {
    return ((partial[row] + partial[stride + row]) + partial[2 * stride + row]) + partial[3 * stride + row];
}

template <bool FixedShape, bool PackedCoefficients>
kernel void
tensor_affine_hc_up_mix_q8(const device float* partial [[buffer(0)]], const device float* normalized [[buffer(1)]],
                           const device uchar* uw [[buffer(2)]], const device uchar* us [[buffer(3)]],
                           const device uchar* ub [[buffer(4)]], device float* y0 [[buffer(5)]],
                           device float* y1 [[buffer(6)]], device float* y2 [[buffer(7)]],
                           device float* i0 [[buffer(8)]], device float* i1 [[buffer(9)]],
                           device float* i2 [[buffer(10)]], device float* x0 [[buffer(11)]],
                           device float* x1 [[buffer(12)]], device float* x2 [[buffer(13)]],
                           const device float* b0 [[buffer(14)]], const device float* b1 [[buffer(15)]],
                           const device float* b2 [[buffer(16)]], const device float* g0 [[buffer(17)]],
                           const device float* g1 [[buffer(18)]], const device float* g2 [[buffer(19)]],
                           device atomic_uint* status [[buffer(20)]], constant TensorAffineHcShape& p [[buffer(21)]],
                           uint2 grid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint threads = PackedCoefficients ? 256 : 128;
    constexpr uint streams = 4, columns_per_tile = 16, max_chunks = 32;
    const uint hidden = FixedShape ? 2048u : p.hidden;
    const uint rank = FixedShape ? 256u : p.rank;
    const bool bf16 = FixedShape || p.bf16;
    const uint token = grid.y, column = grid.x * columns_per_tile;
    const uint stride = rank + streams, chunks = rank / (bf16 ? 8 : 16);
    const uint chunk_pitch = bf16 ? 33 : 17;
    const uint width = hidden * streams;
    partial += ulong(token) * streams * stride;
    normalized += ulong(token) * width;
    threadgroup float4 activated4[256 / 4];
    auto activated = reinterpret_cast<threadgroup float*>(activated4);
    for (uint r = tid; r < rank; r += threads) {
        const float a = tensor_hc_join(partial, stride, r) * 0.25f;
        activated[r] = bf16 ? tensor_hc_round_bf16(a / (1.f + exp(-a))) : a * tensor_graph_sigmoid(a);
    }
    if (p.inject && grid.x == 0 && tid < streams) {
        auto inject = tensor_select_row(i0, i1, i2, token);
        inject[tid] = tensor_hc_join(partial, stride, rank + tid);
    }
    threadgroup float2 packed_coefficients[PackedCoefficients ? columns_per_tile * streams * 4 : 1];
    if constexpr (PackedCoefficients) {
        // Publish one coefficient pair per row and group with the activation barrier.
        const auto coefficients = reinterpret_cast<const device TensorAffineWord*>(us);
        const uint r = tid / 4;
        const uint row = (r / columns_per_tile) * hidden + column + r % columns_per_tile;
        const uint word = coefficients[row * 4 + tid % 4].value;
        packed_coefficients[tid] = as_type<float2>(uint2(word << 16, word & 0xffff0000u));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float sums[columns_per_tile * streams * (max_chunks + 1)];
    const TensorAffineWeights up{uw, us, ub};
    const uint c = tid % chunks;
    if constexpr (PackedCoefficients) {
        // Every output row uses the same eight inputs for this K chunk.
        const uint k = c * 8;
        float values[8], input_sum = 0.f;
#pragma unroll
        for (uint j = 0; j < 8; ++j) {
            values[j] = activated[k + j];
            input_sum += values[j];
        }
#pragma unroll 2
        for (uint first = 0; first < columns_per_tile * streams; first += threads / chunks) {
            const uint r = first + tid / chunks;
            const uint row = (r / columns_per_tile) * hidden + column + r % columns_per_tile;
            const float2 coefficient = packed_coefficients[r * 4 + c / 8];
            const auto codes = reinterpret_cast<const device TensorAffineWord*>(uw + row * rank + k);
            const uint2 words(codes[0].value, codes[1].value);
            const float4 low = tensor_affine_q8_decode_four(words.x);
            const float4 high = tensor_affine_q8_decode_four(words.y);
            float products = 0.f;
#pragma unroll
            for (uint j = 0; j < 8; ++j) {
                products = fma(values[j], j < 4 ? low[j] : high[j - 4], products);
            }
            sums[r * chunk_pitch + c] = fma(coefficient.x, products, coefficient.y * input_sum);
        }
    } else {
        for (uint r = tid / chunks; r < columns_per_tile * streams; r += threads / chunks) {
            const uint row = (r / columns_per_tile) * hidden + column + r % columns_per_tile;
            sums[r * chunk_pitch + c] = bf16 ? tensor_hc_q8_ordered_dot<8>(up, row, rank, c * 8, activated + c * 8)
                                             : tensor_hc_q8_dot(up, row, rank, c, tensor_hc_chunk(activated4 + c * 4));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < columns_per_tile * streams) {
        const uint d = tid / streams, stream = tid % streams;
        const uint r = stream * columns_per_tile + d;
        const uint i = stream * hidden + column + d;
        float gate = 0.f;
        if constexpr (FixedShape) {
// Preserve the ascending FP32 fold while removing the loop overhead.
#pragma unroll
            for (uint j = 0; j < max_chunks; ++j) {
                gate += sums[r * chunk_pitch + j];
            }
        } else {
            for (uint j = 0; j < chunks; ++j) {
                gate += sums[r * chunk_pitch + j];
            }
        }
        tensor_graph_check(gate, status);
        float weighted = normalized[i] * (bf16 ? 1.f / (1.f + exp(-gate)) : tensor_graph_sigmoid(gate));
        weighted += simd_shuffle_down(weighted, 1);
        weighted += simd_shuffle_down(weighted, 2);
        if (stream == 0) {
            const float mean = weighted * 0.25f;
            tensor_select_row(y0, y1, y2, token)[column + d] = bf16 ? tensor_hc_round_bf16(mean) : mean;
        }
        // The down tiles have finished reading the old residual at this point.
        if (p.pending) {
            auto x = tensor_select_row(x0, x1, x2, token);
            const auto branch = tensor_select_row(b0, b1, b2, token);
            const auto raw = tensor_select_row(g0, g1, g2, token);
            const float value =
                bf16 ? tensor_hc_bf16_residual(x[i], branch[column + d], tensor_hc_round_injection(raw[stream]))
                     : x[i] + branch[column + d] * tensor_hc_injection(raw[stream]);
            x[i] = value;
            tensor_graph_check(value, status);
        }
    }
}

#define TENSOR_HC_Q8_UP(Name, FixedShape, PackedCoefficients)                                                          \
    template [[host_name(#Name)]]                                                                                      \
    kernel void tensor_affine_hc_up_mix_q8<FixedShape, PackedCoefficients>(const device float*,                        \
                                                                           const device float*,                        \
                                                                           const device uchar*,                        \
                                                                           const device uchar*,                        \
                                                                           const device uchar*,                        \
                                                                           device float*,                              \
                                                                           device float*,                              \
                                                                           device float*,                              \
                                                                           device float*,                              \
                                                                           device float*,                              \
                                                                           device float*,                              \
                                                                           device float*,                              \
                                                                           device float*,                              \
                                                                           device float*,                              \
                                                                           const device float*,                        \
                                                                           const device float*,                        \
                                                                           const device float*,                        \
                                                                           const device float*,                        \
                                                                           const device float*,                        \
                                                                           const device float*,                        \
                                                                           device atomic_uint*,                        \
                                                                           constant TensorAffineHcShape&,              \
                                                                           uint2,                                      \
                                                                           uint);
TENSOR_HC_Q8_UP(tensor_affine_hc_up_mix_q8, false, false)
TENSOR_HC_Q8_UP(tensor_affine_hc_up_mix_q8_bf16_r256, true, false)
TENSOR_HC_Q8_UP(tensor_affine_hc_up_mix_q8_bf16_r256_packed, true, true)
#undef TENSOR_HC_Q8_UP

struct __attribute__((packed)) TensorBf16WeightPair {
    uint word;
};
static_assert(alignof(TensorBf16WeightPair) == 1 && sizeof(TensorBf16WeightPair) == 4);

inline float2 tensor_bf16_load_pair(const device uchar* weights, uint index) {
    const uint word = reinterpret_cast<const device TensorBf16WeightPair*>(weights + 2 * index)->word;
    return as_type<float2>(uint2(word << 16, word & 0xffff0000u));
}

// Each lane carries adjacent FMA64 accumulators. After the shuffles,
// the two pairs at lanes 0 and 1 are combined in the scalar order.
inline float tensor_fma64_pair_fold(float2 lo, float2 hi) {
    float2 sum = lo + hi;
    sum += simd_shuffle_down(sum, 8);
    sum += simd_shuffle_down(sum, 4);
    sum += simd_shuffle_down(sum, 2);
    const float2 right = simd_shuffle_down(sum, 1);
    return 0.f + (((sum.x + sum.y) + right.x) + right.y);
}

template <uint K>
inline float tensor_bf16_pair_dot(const device uchar* w, const device float* x, uint blocked, uint lane) {
    constexpr uint panel = K < 2048 ? K : 2048;
    const auto values = reinterpret_cast<const device float2*>(x);
    float result = 0.f;
    for (uint first = 0; first < K;) {
        const uint end = blocked ? first + panel : K;
        float2 lo = 0.f, hi = 0.f;
        for (uint k = first + 2 * lane; k < end; k += 64) {
            lo = fma(tensor_bf16_load_pair(w, k), values[k / 2], lo);
            hi = fma(tensor_bf16_load_pair(w, k + 32), values[k / 2 + 16], hi);
        }
        result += tensor_fma64_pair_fold(lo, hi);
        first = end;
    }
    return result;
}

template <uint K>
inline float2 tensor_bf16_pair_dot_two(const device uchar* w, const device float2* first, const device float2* second,
                                       bool blocked, uint lane) {
    float2 result = 0.f;
    for (uint base = 0; base < K;) {
        const uint end = blocked ? base + 2048 : K;
        float2 lo0 = 0.f, hi0 = 0.f, lo1 = 0.f, hi1 = 0.f;
        for (uint k = base + 2 * lane; k < end; k += 64) {
            const float2 lo = tensor_bf16_load_pair(w, k), hi = tensor_bf16_load_pair(w, k + 32);
            lo0 = fma(lo, first[k / 2], lo0);
            lo1 = fma(lo, second[k / 2], lo1);
            hi0 = fma(hi, first[k / 2 + 16], hi0);
            hi1 = fma(hi, second[k / 2 + 16], hi1);
        }
        result += float2(tensor_fma64_pair_fold(lo0, hi0), tensor_fma64_pair_fold(lo1, hi1));
        base = end;
    }
    return result;
}

template <uint K>
inline void tensor_bf16_project_two(const device uchar* weights, const device float2* first,
                                    const device float2* second, device float* out0, device float* out1,
                                    device atomic_uint* status, uint2 p, uint group, uint local) {
    const uint row = group * 8 + local / 16;
    if (row >= p.x) {
        return;
    }
    const uint lane = local % 16;
    const auto w = weights + ulong(row) * K * 2;
    const float2 result = tensor_bf16_pair_dot_two<K>(w, first, second, p.y != 0, lane);
    if (lane == 0) {
        out0[row] = result.x;
        out1[row] = result.y;
        tensor_graph_check(result.x, status);
        tensor_graph_check(result.y, status);
    }
}

#define TENSOR_BF16_PROJECT_TWO(K)                                                                                     \
    kernel void tensor_bf16_project_two_k##K##_msl400_v1(const device uchar* w [[buffer(0)]],                          \
                                                         const device float2* x0 [[buffer(1)]],                        \
                                                         const device float2* x1 [[buffer(2)]],                        \
                                                         device float* y0 [[buffer(3)]],                               \
                                                         device float* y1 [[buffer(4)]],                               \
                                                         device atomic_uint* s [[buffer(5)]],                          \
                                                         constant uint2& p [[buffer(6)]],                              \
                                                         uint g [[threadgroup_position_in_grid]],                      \
                                                         uint local [[thread_index_in_threadgroup]]) {                 \
        tensor_bf16_project_two<K>(w, x0, x1, y0, y1, s, p, g, local);                                                 \
    }
TENSOR_BF16_PROJECT_TWO(2048)
TENSOR_BF16_PROJECT_TWO(4096)
#undef TENSOR_BF16_PROJECT_TWO

// Share each widened weight pair across four inputs without changing any FMA64 chain.
struct TensorBf16InputsFour {
    const device float2* row[4];
};

template <uint K>
inline float4
tensor_bf16_pair_dot_four(const device uchar* w, const thread TensorBf16InputsFour& inputs, bool blocked, uint lane) {
    float4 result = 0.f;
    for (uint base = 0; base < K;) {
        const uint end = blocked ? base + 2048 : K;
        float2 lo[4] = {}, hi[4] = {};
        for (uint k = base + 2 * lane; k < end; k += 64) {
            const float2 wlo = tensor_bf16_load_pair(w, k), whi = tensor_bf16_load_pair(w, k + 32);
#pragma unroll
            for (uint t = 0; t < 4; ++t) {
                lo[t] = fma(wlo, inputs.row[t][k / 2], lo[t]);
                hi[t] = fma(whi, inputs.row[t][k / 2 + 16], hi[t]);
            }
        }
#pragma unroll
        for (uint t = 0; t < 4; ++t) {
            result[t] += tensor_fma64_pair_fold(lo[t], hi[t]);
        }
        base = end;
    }
    return result;
}

#define TENSOR_BF16_PROJECT_FOUR(K)                                                                                    \
    kernel void tensor_bf16_project_four_k##K(const device uchar* w [[buffer(0)]],                                     \
                                              const device float2* x0 [[buffer(1)]],                                   \
                                              const device float2* x1 [[buffer(2)]],                                   \
                                              const device float2* x2 [[buffer(3)]],                                   \
                                              const device float2* x3 [[buffer(4)]],                                   \
                                              device float* y0 [[buffer(5)]],                                          \
                                              device float* y1 [[buffer(6)]],                                          \
                                              device float* y2 [[buffer(7)]],                                          \
                                              device float* y3 [[buffer(8)]],                                          \
                                              device atomic_uint* status [[buffer(9)]],                                \
                                              constant uint2& p [[buffer(10)]],                                        \
                                              uint group [[threadgroup_position_in_grid]],                             \
                                              uint local [[thread_index_in_threadgroup]]) {                            \
        const uint row = group * 4 + local / 16;                                                                       \
        if (row >= p.x)                                                                                                \
            return;                                                                                                    \
        const TensorBf16InputsFour inputs{{x0, x1, x2, x3}};                                                           \
        const uint lane = local % 16;                                                                                  \
        const float4 values = tensor_bf16_pair_dot_four<K>(w + ulong(row) * K * 2, inputs, p.y != 0, lane);            \
        if (lane == 0) {                                                                                               \
            y0[row] = values.x;                                                                                        \
            y1[row] = values.y;                                                                                        \
            y2[row] = values.z;                                                                                        \
            y3[row] = values.w;                                                                                        \
            for (uint t = 0; t < 4; ++t)                                                                               \
                tensor_graph_check(values[t], status);                                                                 \
        }                                                                                                              \
    }
TENSOR_BF16_PROJECT_FOUR(2048)
TENSOR_BF16_PROJECT_FOUR(4096)
#undef TENSOR_BF16_PROJECT_FOUR

inline float4 tensor_bf16_load_quad(const device uchar* weights, uint index) {
    return float4(tensor_bf16_load_pair(weights, index), tensor_bf16_load_pair(weights, index + 2));
}

inline float tensor_bf16_quad_fold(float4 lo, float4 hi) {
    float4 sum = lo + hi;
    sum += simd_shuffle_down(sum, 4);
    sum += simd_shuffle_down(sum, 2);
    sum += simd_shuffle_down(sum, 1);
    return 0.f + (((sum.x + sum.y) + sum.z) + sum.w);
}

// Eight lanes carry the same 64 FP32 chains as the scalar FMA64 order.
inline float tensor_bf16_quad_dot256(const device uchar* weights, const device float4* input, uint lane) {
    float4 lo = 0.f, hi = 0.f;
#pragma unroll
    for (uint k = lane * 4; k < 256; k += 64) {
        lo = fma(tensor_bf16_load_quad(weights, k), input[k / 4], lo);
        hi = fma(tensor_bf16_load_quad(weights, k + 32), input[k / 4 + 8], hi);
    }
    return tensor_bf16_quad_fold(lo, hi);
}

inline float2 tensor_bf16_quad_dot256_two(const device uchar* weights, const device float4* first,
                                          const device float4* second, uint lane) {
    float4 lo0 = 0.f, hi0 = 0.f, lo1 = 0.f, hi1 = 0.f;
#pragma unroll
    for (uint k = lane * 4; k < 256; k += 64) {
        const float4 lo = tensor_bf16_load_quad(weights, k), hi = tensor_bf16_load_quad(weights, k + 32);
        lo0 = fma(lo, first[k / 4], lo0);
        lo1 = fma(lo, second[k / 4], lo1);
        hi0 = fma(hi, first[k / 4 + 8], hi0);
        hi1 = fma(hi, second[k / 4 + 8], hi1);
    }
    return float2(tensor_bf16_quad_fold(lo0, hi0), tensor_bf16_quad_fold(lo1, hi1));
}

// Each SIMD group projects four BF16 rows and averages their sigmoid-weighted FP32 values.
kernel void tensor_bf16_project_sigmoid_mean4_k256_msl400_v1(
    const device uchar* weights [[buffer(0)]], const device float4* input [[buffer(1)]],
    const device float* values [[buffer(2)]], device float* output [[buffer(3)]],
    device atomic_uint* status [[buffer(4)]], constant uint& width [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint column = group.x * 2 + simd;
    if (column >= width) {
        return;
    }
    const uint row = (lane / 8) * width + column;
    input += group.y * 64;
    values += group.y * 4 * width;
    output += group.y * width;
    const float gate = tensor_bf16_quad_dot256(weights + ulong(row) * 512, input, lane % 8);
    float value = 0.f;
    if (lane % 8 == 0) {
        tensor_graph_check(gate, status);
        value = values[row] * tensor_graph_sigmoid(gate);
    }
    const float first = simd_broadcast(value, 0);
    const float second = simd_broadcast(value, 8);
    const float third = simd_broadcast(value, 16);
    const float fourth = simd_broadcast(value, 24);
    if (lane == 0) {
        output[column] = ((((0.f + first) + second) + third) + fourth) * 0.25f;
    }
}

kernel void tensor_bf16_project_panel_silu_4x2048_msl400_v1(
    const device uchar* weights [[buffer(0)]], const device float* input [[buffer(1)]],
    device float* output [[buffer(2)]], device atomic_uint* status [[buffer(3)]], constant uint& rows [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint row = group.x * 2 + simd;
    if (row >= rows) {
        return;
    }
    input += group.y * 8192;
    output += group.y * rows;
    const uint column = (lane / 16) * 2048;
    const device uchar* w = weights + ulong(row) * 16384 + column * 2;
    const float lo = tensor_bf16_pair_dot<2048>(w, input + column, 0, lane % 16);
    const float hi = tensor_bf16_pair_dot<2048>(w + 8192, input + column + 4096, 0, lane % 16);
    const float first = simd_broadcast(lo, 0), second = simd_broadcast(lo, 16);
    const float third = simd_broadcast(hi, 0), fourth = simd_broadcast(hi, 16);
    if (lane == 0) {
        const float sum = (((0.f + first) + second) + third) + fourth;
        tensor_graph_check(sum, status);
        const float scaled = sum * 0.25f;
        output[row] = scaled * tensor_graph_sigmoid(scaled);
    }
}

kernel void tensor_bf16_project_sigmoid_mean4_two_k256_msl400_v1(
    const device uchar* weights [[buffer(0)]], const device float4* x0 [[buffer(1)]],
    const device float4* x1 [[buffer(2)]], const device float* v0 [[buffer(3)]], const device float* v1 [[buffer(4)]],
    device float* y0 [[buffer(5)]], device float* y1 [[buffer(6)]], device atomic_uint* status [[buffer(7)]],
    constant uint& width [[buffer(8)]], uint group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint column = group * 2 + simd;
    if (column >= width) {
        return;
    }
    const uint row = (lane / 8) * width + column;
    const float2 g = tensor_bf16_quad_dot256_two(weights + ulong(row) * 512, x0, x1, lane % 8);
    float2 value = 0.f;
    if (lane % 8 == 0) {
        tensor_graph_check(g.x, status);
        tensor_graph_check(g.y, status);
        value = float2(v0[row] * tensor_graph_sigmoid(g.x), v1[row] * tensor_graph_sigmoid(g.y));
    }
    const float2 first = simd_broadcast(value, 0), second = simd_broadcast(value, 8);
    const float2 third = simd_broadcast(value, 16), fourth = simd_broadcast(value, 24);
    if (lane == 0) {
        const float2 mean = ((((0.f + first) + second) + third) + fourth) * 0.25f;
        y0[column] = mean.x;
        y1[column] = mean.y;
    }
}

kernel void tensor_bf16_project_panel_silu_two_4x2048_msl400_v1(
    const device uchar* weights [[buffer(0)]], const device float2* x0 [[buffer(1)]],
    const device float2* x1 [[buffer(2)]], device float* y0 [[buffer(3)]], device float* y1 [[buffer(4)]],
    device atomic_uint* status [[buffer(5)]], constant uint& rows [[buffer(6)]],
    uint group [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint row = group * 2 + simd;
    if (row >= rows) {
        return;
    }
    const uint column = (lane / 16) * 2048;
    const device uchar* w = weights + ulong(row) * 16384 + column * 2;
    const float2 lo = tensor_bf16_pair_dot_two<2048>(w, x0 + column / 2, x1 + column / 2, false, lane % 16);
    const float2 hi =
        tensor_bf16_pair_dot_two<2048>(w + 8192, x0 + column / 2 + 2048, x1 + column / 2 + 2048, false, lane % 16);
    const float2 first = simd_broadcast(lo, 0), second = simd_broadcast(lo, 16);
    const float2 third = simd_broadcast(hi, 0), fourth = simd_broadcast(hi, 16);
    if (lane == 0) {
        const float2 sum = (((0.f + first) + second) + third) + fourth;
        tensor_graph_check(sum.x, status);
        tensor_graph_check(sum.y, status);
        const float2 u = sum * 0.25f;
        y0[row] = u.x * tensor_graph_sigmoid(u.x);
        y1[row] = u.y * tensor_graph_sigmoid(u.y);
    }
}

kernel void tensor_bf16_project_unblocked_k8192_msl400_v1(
    const device uchar* weights [[buffer(0)]], const device float* input [[buffer(1)]],
    device float* output [[buffer(2)]], device atomic_uint* status [[buffer(3)]], constant uint& rows [[buffer(4)]],
    uint group [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint row = group * 8 + simd * 2 + lane / 16;
    if (row < rows) {
        const float value = tensor_bf16_pair_dot<8192>(weights + ulong(row) * 16384, input, 0, lane % 16);
        if (lane % 16 == 0) {
            tensor_graph_check(value, status);
            output[row] = value;
        }
    }
}

template <uint K, bool Indexed>
inline void tensor_bf16_paired_project(const device uchar* weights, const device float* input, device float* output,
                                       device atomic_uint* status, constant TensorBf16ExpertParams& p,
                                       const device uint* ids, uint3 group, uint local, uint simd_width) {
    const ulong slot = ulong(group.z) * p.slots + group.y;
    const uint expert = Indexed ? ids[slot] : 0;
    if (simd_width != 32 || expert >= p.experts) {
        if (local == 0) {
            atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
        }
        return;
    }
    const uint row = group.x * 8 + local / 16;
    if (row >= p.rows) {
        return;
    }
    const auto x = input + (p.separate_inputs ? slot : group.z) * K;
    const auto w = weights + 2 * (ulong(expert) * p.rows + row) * K;
    const uint lane = local % 16;
    const float value = tensor_bf16_pair_dot<K>(w, x, p.blocked, lane);
    if (lane == 0) {
        output[slot * p.rows + row] = value;
        tensor_graph_check(value, status);
    }
}

#define TENSOR_BF16_PAIRED(K)                                                                                          \
    kernel void tensor_bf16_matmul_pair_fma64_k##K##_msl400_v1(const device uchar* w [[buffer(0)]],                    \
                                                               const device float* x [[buffer(1)]],                    \
                                                               device float* y [[buffer(2)]],                          \
                                                               device atomic_uint* s [[buffer(3)]],                    \
                                                               constant TensorBf16ExpertParams& p [[buffer(4)]],       \
                                                               uint3 g [[threadgroup_position_in_grid]],               \
                                                               uint local [[thread_index_in_threadgroup]],             \
                                                               uint width [[threads_per_simdgroup]]) {                 \
        tensor_bf16_paired_project<K, false>(w, x, y, s, p, nullptr, g, local, width);                                 \
    }                                                                                                                  \
    kernel void tensor_bf16_matmul_id_pair_fma64_k##K##_msl400_v1(const device uchar* w [[buffer(0)]],                 \
                                                                  const device float* x [[buffer(1)]],                 \
                                                                  device float* y [[buffer(2)]],                       \
                                                                  device atomic_uint* s [[buffer(3)]],                 \
                                                                  constant TensorBf16ExpertParams& p [[buffer(4)]],    \
                                                                  const device uint* ids [[buffer(5)]],                \
                                                                  uint3 g [[threadgroup_position_in_grid]],            \
                                                                  uint local [[thread_index_in_threadgroup]],          \
                                                                  uint width [[threads_per_simdgroup]]) {              \
        tensor_bf16_paired_project<K, true>(w, x, y, s, p, ids, g, local, width);                                      \
    }
TENSOR_BF16_PAIRED(512)
TENSOR_BF16_PAIRED(2048)
TENSOR_BF16_PAIRED(4096)
#undef TENSOR_BF16_PAIRED

template <bool Aligned>
inline float tensor_bf16_expert_weight(const device uchar* weights, uint k) {
    if constexpr (Aligned) {
        // Integer widening preserves BF16 subnormals on the native load path.
        return as_type<float>(uint(reinterpret_cast<const device ushort*>(weights)[k]) << 16);
    }
    return tensor_graph_bf16(weights, k);
}

template <uint FixedK, bool Aligned>
inline float tensor_bf16_simd_dot(const device uchar* w, const device float* x, uint width, uint blocked, uint lane) {
    const uint columns = FixedK ? FixedK : width;
    const uint block = blocked ? min(2048u, columns) : columns;
    float result = 0.f;
    for (uint first = 0; first < columns;) {
        const uint end = first + min(block, columns - first);
        float lo = 0.f, hi = 0.f;
        for (uint k = first + lane; k < end; k += 64) {
            lo = fma(tensor_bf16_expert_weight<Aligned>(w, k), x[k], lo);
            hi = fma(tensor_bf16_expert_weight<Aligned>(w, k + 32), x[k + 32], hi);
        }
        float sum = lo + hi;
        for (uint stride = 16; stride >= 4; stride /= 2) {
            sum += simd_shuffle_down(sum, stride);
        }
        result += ((sum + simd_broadcast(sum, 1)) + simd_broadcast(sum, 2)) + simd_broadcast(sum, 3);
        first = end;
    }
    return result;
}

template <uint FixedK>
inline void tensor_bf16_expert(const device uchar* weights, const device float* inputs, device float* output,
                               device atomic_uint* status, constant TensorBf16ExpertParams& p, const device uint* ids,
                               uint3 group, uint simd, uint lane, uint simd_width) {
    const ulong slot = ulong(group.z) * p.slots + group.y;
    const uint expert = ids[slot];
    if (simd_width != 32 || expert >= p.experts) {
        if (simd == 0 && lane == 0) {
            atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
        }
        return;
    }
    const uint row = group.x * 4 + simd;
    if (row >= p.rows) {
        return;
    }
    const uint columns = FixedK ? FixedK : p.columns;
    const device float* x = inputs + (p.separate_inputs ? slot : group.z) * columns;
    const device uchar* w = weights + 2 * (ulong(expert) * p.rows + row) * columns;
    const float value = p.aligned_weight ? tensor_bf16_simd_dot<FixedK, true>(w, x, columns, p.blocked, lane)
                                         : tensor_bf16_simd_dot<FixedK, false>(w, x, columns, p.blocked, lane);
    if (lane == 0) {
        output[slot * p.rows + row] = value;
        tensor_graph_check(value, status);
    }
}

#define TENSOR_BF16_EXPERT(Name, K)                                                                                    \
    kernel void Name(const device uchar* weights [[buffer(0)]],                                                        \
                     const device float* inputs [[buffer(1)]],                                                         \
                     device float* output [[buffer(2)]],                                                               \
                     device atomic_uint* status [[buffer(3)]],                                                         \
                     constant TensorBf16ExpertParams& p [[buffer(4)]],                                                 \
                     const device uint* ids [[buffer(5)]],                                                             \
                     uint3 group [[threadgroup_position_in_grid]],                                                     \
                     uint simd [[simdgroup_index_in_threadgroup]],                                                     \
                     uint lane [[thread_index_in_simdgroup]],                                                          \
                     uint width [[threads_per_simdgroup]]) {                                                           \
        tensor_bf16_expert<K>(weights, inputs, output, status, p, ids, group, simd, lane, width);                      \
    }
TENSOR_BF16_EXPERT(tensor_bf16_matmul_id_fma64_msl400_v1, 0)
TENSOR_BF16_EXPERT(tensor_bf16_matmul_id_fma64_k512_msl400_v1, 512)
TENSOR_BF16_EXPERT(tensor_bf16_matmul_id_fma64_k2048_msl400_v1, 2048)
#undef TENSOR_BF16_EXPERT


inline float tensor_graph_rms_scale(const device float* src, uint width, uint lane) {
    float squares = 0.f;
    for (uint d = lane; d < width; d += 32) {
        squares += src[d] * src[d];
    }
    return 1.f / sqrt(simd_sum(squares) / float(width) + 1e-6f);
}

template <bool Pack>
inline void tensor_rms_bf16_gain(const device float* input, const device uchar* gain, device float* output,
                                 device bfloat* packed, uint4 p, uint rows, uint2 group, uint lane) {
    // p = width, input stride, gain stride (zero shares gain), centered/round flags.
    const uint row = group.x;
    const ulong batch_row = ulong(group.y) * rows + row;
    const device float* src = input + batch_row * p.y;
    const float scale = tensor_graph_rms_scale(src, p.x, lane);
    for (uint d = lane; d < p.x; d += 32) {
        const float weight = tensor_graph_bf16(gain, row * p.z + d);
        const auto offset = batch_row * p.x + d;
        const float value = (src[d] * scale) * ((p.w & 1u) ? 1.f + weight : weight);
        output[offset] = (p.w & 2u) ? float(bfloat(value)) : value;
        if constexpr (Pack) {
            packed[offset] = bfloat(value);
        }
    }
}

kernel void
tensor_rms_bf16_gain_msl400_v1(const device float* input [[buffer(0)]], const device uchar* gain [[buffer(1)]],
                               device float* output [[buffer(2)]], constant uint4& p [[buffer(3)]],
                               constant uint& rows [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]]) {
    if (p.x == 2048 && p.w == 2u && !p.z && rows <= 16) {
        // Keep one short row in registers across the SIMD reduction. Each
        // lane visits the same 64 elements in the same order as the generic RMS.
        const ulong row = ulong(group.y) * rows + group.x;
        float x[64];
        float squares = 0.f;
#pragma unroll
        for (uint i = 0; i < 64; ++i) {
            x[i] = input[row * p.y + lane + 32 * i];
            squares += x[i] * x[i];
        }
        const float scale = 1.f / sqrt(simd_sum(squares) / 2048.f + 1e-6f);
#pragma unroll
        for (uint i = 0; i < 64; ++i) {
            const uint d = lane + 32 * i;
            output[row * 2048 + d] = float(bfloat((x[i] * scale) * tensor_graph_bf16(gain, d)));
        }
        return;
    }
    tensor_rms_bf16_gain<false>(input, gain, output, nullptr, p, rows, group, lane);
}

// One group per row. Preserve the short RMS lane order while the other
// SIMD groups preload adjacent pairs for the register projection.
kernel void
tensor_rms_table16_2048(const device float* input [[buffer(0)]], const device uchar* gain [[buffer(1)]],
                        device float* output [[buffer(2)]], device bfloat* table [[buffer(3)]],
                        device float* sums [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint width = 2048;
    const device float* src = input + row * width;
    threadgroup float inverse;
    float2 x[4], weight[4];
#pragma unroll
    for (uint i = 0; i < 4; ++i) {
        const uint d = (8 * i + sg) * 64 + 2 * lane;
        x[i] = float2(src[d], src[d + 1]);
        weight[i] = float2(tensor_graph_bf16(gain, d), tensor_graph_bf16(gain, d + 1));
    }
    if (sg == 0) {
        float squares = 0.f;
#pragma unroll
        for (uint i = 0; i < width / 32; ++i) {
            const float v = src[lane + 32 * i];
            squares += v * v;
        }
        const float scale = 1.f / sqrt(simd_sum(squares) / float(width) + 1e-6f);
        if (lane == 0) {
            inverse = scale;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (uint i = 0; i < 4; ++i) {
        const uint span = 8 * i + sg;
        const uint d = row * width + span * 64 + 2 * lane;
        const bfloat2 pair = bfloat2((x[i] * inverse) * weight[i]);
        output[d] = float(pair.x);
        output[d + 1] = float(pair.y);
        gguf_sg::Table16::write(table, sums, width, span, row, lane, pair.x, pair.y);
    }
}

kernel void
tensor_rms_bf16_gain_f32_bf16(const device float* input [[buffer(0)]], const device uchar* gain [[buffer(1)]],
                              device float* output [[buffer(2)]], device bfloat* packed [[buffer(3)]],
                              constant uint4& p [[buffer(4)]], constant uint& rows [[buffer(5)]],
                              uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    tensor_rms_bf16_gain<true>(input, gain, output, packed, p, rows, group, lane);
}

kernel void tensor_swiglu_split_f32_msl400_v1(const device float* gate [[buffer(0)]],
                                              const device float* up [[buffer(1)]], device float* output [[buffer(2)]],
                                              constant uint4& p [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.x * p.y) {
        return;
    }
    const uint at = (i / p.x) * p.z + i % p.x;
    const float g = gate[at];
    output[i] = p.w ? tensor_affine_bf16_swiglu(g, up[at]) : tensor_graph_swiglu_value(g, up[at]);
}

kernel void tensor_argmax_f32_msl400_v1(const device float* input [[buffer(0)]], device uint* output [[buffer(1)]],
                                        constant uint& count [[buffer(2)]], uint lane [[thread_index_in_threadgroup]]) {
    threadgroup float best_values[256];
    threadgroup uint best_ids[256];
    float best = -INFINITY;
    uint id = UINT_MAX;
    for (uint i = lane; i < count; i += 256) {
        if (input[i] > best || (input[i] == best && i < id)) {
            best = input[i];
            id = i;
        }
    }
    best_values[lane] = best;
    best_ids[lane] = id;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128; stride != 0; stride /= 2) {
        if (lane < stride &&
            (best_values[lane + stride] > best_values[lane] ||
             (best_values[lane + stride] == best_values[lane] && best_ids[lane + stride] < best_ids[lane]))) {
            best_values[lane] = best_values[lane + stride];
            best_ids[lane] = best_ids[lane + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0) {
        output[0] = best_ids[0];
    }
}

inline uint2 tensor_argmax_row_reduce(float best, uint token, uint simd, uint lane, threadgroup uint2* partials) {
    float maximum = simd_max(best);
    const uint index = simd_min(best == maximum ? token : UINT_MAX);
    if (lane == 0) {
        partials[simd] = {as_type<uint>(maximum), index};
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0) {
        const uint2 candidate = lane < 4 ? partials[lane] : uint2(as_type<uint>(-INFINITY), UINT_MAX);
        best = as_type<float>(candidate.x);
        maximum = simd_max(best);
        token = simd_min(best == maximum ? candidate.y : UINT_MAX);
        return {as_type<uint>(maximum), token};
    }
    return {as_type<uint>(-INFINITY), UINT_MAX};
}

kernel void
tensor_argmax_row_tiles(const device float* logits [[buffer(0)]], device uint2* tiles [[buffer(1)]],
                        constant uint2& shape [[buffer(2)]], uint2 group [[threadgroup_position_in_grid]],
                        uint thread_id [[thread_index_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint2 partials[4];
    const auto row = logits + ulong(group.y) * shape.x;
    const ulong begin = ulong(group.x) * 1024;
    const ulong end = min(begin + 1024, ulong(shape.x));
    float best = -INFINITY;
    uint token = UINT_MAX;
    for (ulong i = begin + thread_id; i < end; i += 128) {
        const float value = row[i];
        if (value > best || (value == best && i < token)) {
            best = value;
            token = uint(i);
        }
    }
    const auto winner = tensor_argmax_row_reduce(best, token, simd, lane, partials);
    if (thread_id == 0) {
        tiles[ulong(group.y) * shape.y + group.x] = winner;
    }
}

kernel void
tensor_argmax_row_merge(const device uint2* tiles [[buffer(0)]], device uint* selected [[buffer(1)]],
                        constant uint& count [[buffer(2)]], uint row [[threadgroup_position_in_grid]],
                        uint thread_id [[thread_index_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint2 partials[4];
    float best = -INFINITY;
    uint token = UINT_MAX;
    for (uint i = thread_id; i < count; i += 128) {
        const auto candidate = tiles[ulong(row) * count + i];
        const float value = as_type<float>(candidate.x);
        if (value > best || (value == best && candidate.y < token)) {
            best = value;
            token = candidate.y;
        }
    }
    const auto winner = tensor_argmax_row_reduce(best, token, simd, lane, partials);
    if (thread_id == 0) {
        selected[row] = winner.y;
    }
}

inline float tensor_bf16_sigmoid_gate(float value, float gate) {
    return float(bfloat(float(bfloat(value)) * tensor_bf16_sigmoid(float(bfloat(gate)))));
}

inline float tensor_rounded_sigmoid_gate_fp32(float value, float gate) {
    return float(bfloat(value * tensor_gate_sigmoid_fp32(float(bfloat(gate)))));
}

inline float tensor_sigmoid_gate(const device float* x, const device float* gate, uint4 p, uint i) {
    const uint j = (i / p.y) * p.z + p.w + i % p.y;
    return x[i] * tensor_graph_sigmoid(gate[j]);
}

kernel void
tensor_sigmoid_gate_f32_msl400_v1(const device float* x [[buffer(0)]], const device float* gate [[buffer(1)]],
                                  device float* output [[buffer(2)]], constant uint4& p [[buffer(3)]],
                                  uint i [[thread_position_in_grid]]) {
    if (i < p.x) {
        output[i] = tensor_sigmoid_gate(x, gate, p, i);
    }
}

kernel void tensor_sigmoid_gate_bf16(const device float* x [[buffer(0)]], const device float* gate [[buffer(1)]],
                                     device bfloat* output [[buffer(2)]], constant uint4& p [[buffer(3)]],
                                     uint i [[thread_position_in_grid]]) {
    if (i < p.x) {
        output[i] = bfloat(tensor_sigmoid_gate(x, gate, p, i));
    }
}

template <typename Output, bool Fp32 = false>
kernel void tensor_sigmoid_gate_bf16_math(const device float* x [[buffer(0)]], const device float* gate [[buffer(1)]],
                                          device Output* output [[buffer(2)]], constant uint4& p [[buffer(3)]],
                                          uint i [[thread_position_in_grid]]) {
    if (i < p.x) {
        const uint j = (i / p.y) * p.z + p.w + i % p.y;
        output[i] =
            Output(Fp32 ? tensor_rounded_sigmoid_gate_fp32(x[i], gate[j]) : tensor_bf16_sigmoid_gate(x[i], gate[j]));
    }
}

template [[host_name("tensor_sigmoid_gate_f32_bf16_math")]]
kernel void
tensor_sigmoid_gate_bf16_math<float>(const device float*, const device float*, device float*, constant uint4&, uint);
template [[host_name("tensor_sigmoid_gate_bf16_bf16_math")]]
kernel void
tensor_sigmoid_gate_bf16_math<bfloat>(const device float*, const device float*, device bfloat*, constant uint4&, uint);

template [[host_name("tensor_sigmoid_gate_f32_fp32_math")]]
kernel void tensor_sigmoid_gate_bf16_math<float, true>(const device float*, const device float*, device float*,
                                                       constant uint4&, uint);
template [[host_name("tensor_sigmoid_gate_bf16_fp32_math")]]
kernel void tensor_sigmoid_gate_bf16_math<bfloat, true>(const device float*, const device float*, device bfloat*,
                                                        constant uint4&, uint);

inline float tensor_graph_rope_value(const device float* src, const device float2* phases, uint d, uint rotary) {
    const uint half_width = rotary / 2;
    if (d >= rotary) {
        return src[d];
    }
    const float2 p = phases[d % half_width];
    return d < half_width ? src[d] * p.x - src[d + half_width] * p.y : src[d] * p.x + src[d - half_width] * p.y;
}

kernel void
tensor_rope_split_f32_msl400_v1(const device float* x [[buffer(0)]], const device float2* phases [[buffer(1)]],
                                const device uint& pos [[buffer(2)]], device float* output [[buffer(3)]],
                                constant uint4& p [[buffer(4)]], uint2 i [[thread_position_in_grid]]) {
    const uint elements = p.x * p.y;
    if (i.x >= elements) {
        return;
    }
    const ulong base = ulong(i.y) * elements;
    if (pos >= p.w || i.y >= p.w - pos) {
        output[base + i.x] = NAN;
        return;
    }
    output[base + i.x] =
        tensor_graph_rope_value(x + base + (i.x / p.x) * p.x, phases + (pos + i.y) * (p.z / 2), i.x % p.x, p.z);
}

template <typename Output>
inline void
tensor_rms_rope_bf16_256_impl(const device float* input, const device uchar* gain, const device float2* row_phases,
                              device Output* output, uint rotary, uint tid, uint lane, uint simd,
                              threadgroup float* partial, threadgroup float* normalized) {
    constexpr uint width = 256;
    float values[4];
    float squares = 0.f;
    for (uint i = 0; i < 4; ++i) {
        values[i] = float(bfloat(input[tid * 4 + i]));
        squares += values[i] * values[i];
    }
    const float sum = simd_sum(squares);
    if (!lane) {
        partial[simd] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inverse = precise::rsqrt((partial[0] + partial[1]) / float(width) + 1e-6f);
    for (uint i = 0; i < 4; ++i) {
        const uint d = tid * 4 + i;
        const float scale = 1.f + tensor_graph_bf16(gain, d);
        normalized[d] = float(bfloat((values[i] * inverse) * scale));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint half_rotary = rotary / 2;
    for (uint d = tid; d < width; d += 64) {
        float value = normalized[d];
        if (d < rotary) {
            const float2 phase = row_phases[d % half_rotary];
            value = d < half_rotary ? value * phase.x - normalized[d + half_rotary] * phase.y
                                    : value * phase.x + normalized[d - half_rotary] * phase.y;
        }
        output[d] = Output(bfloat(value));
    }
}

kernel void
tensor_rms_rope_bf16_256(const device float* input [[buffer(0)]], const device uchar* gain [[buffer(1)]],
                         const device float2* phases [[buffer(2)]], const device uint& position [[buffer(3)]],
                         device float* output [[buffer(4)]], constant uint4& p [[buffer(5)]],
                         uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
    constexpr uint width = 256;
    const ulong head = ulong(group.y) * p.x + group.x;
    if (position >= p.w || group.y >= p.w - position) {
        for (uint d = tid; d < width; d += 64) {
            output[head * width + d] = NAN;
        }
        return;
    }
    threadgroup float partial[2], normalized[width];
    tensor_rms_rope_bf16_256_impl(input + head * p.y,
                                  gain,
                                  phases + ulong(position + group.y) * (p.z / 2),
                                  output + head * width,
                                  p.z,
                                  tid,
                                  lane,
                                  simd,
                                  partial,
                                  normalized);
}

kernel void
tensor_rms_rope_bf16_256_fp32(const device float* input [[buffer(0)]], const device uchar* gain [[buffer(1)]],
                              const device float2* phases [[buffer(2)]], const device uint& position [[buffer(3)]],
                              device float* output [[buffer(4)]], constant uint4& p [[buffer(5)]],
                              uint2 group [[threadgroup_position_in_grid]], uint d [[thread_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint Width = 256;
    const ulong head = ulong(group.y) * p.x + group.x;
    if (position >= p.w || group.y >= p.w - position) {
        output[head * Width + d] = NAN;
        return;
    }
    threadgroup float partial[8];
    threadgroup bfloat normalized[Width];
    const float x = float(bfloat(input[head * p.y + d]));
    const float sum = simd_sum(x * x);
    if (lane == 0) {
        partial[sg] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.f;
    for (uint i = 0; i < 8; ++i) {
        total += partial[i];
    }
    const float inverse = rsqrt(total / Width + 1e-6f);
    normalized[d] = bfloat(x * inverse * (1.f + tensor_graph_bf16(gain, d)));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float value = float(normalized[d]);
    if (d < p.z) {
        const uint pairs = p.z / 2;
        const float2 phase = phases[ulong(position + group.y) * pairs + d % pairs];
        const float companion = float(normalized[d < pairs ? d + pairs : d - pairs]);
        value = d < pairs ? value * phase.x - companion * phase.y : value * phase.x + companion * phase.y;
    }
    output[head * Width + d] = float(bfloat(value));
}

kernel void tensor_qkv_rms_rope_bf16_four(
    const device float* q0 [[buffer(0)]], const device float* q1 [[buffer(1)]], const device float* q2 [[buffer(2)]],
    const device float* q3 [[buffer(3)]], const device float* k0 [[buffer(4)]], const device float* k1 [[buffer(5)]],
    const device float* k2 [[buffer(6)]], const device float* k3 [[buffer(7)]], const device float* v0 [[buffer(8)]],
    const device float* v1 [[buffer(9)]], const device float* v2 [[buffer(10)]], const device float* v3 [[buffer(11)]],
    const device uint* p0 [[buffer(12)]], const device uint* p1 [[buffer(13)]], const device uint* p2 [[buffer(14)]],
    const device uint* p3 [[buffer(15)]], const device uchar* q_gain [[buffer(16)]],
    const device uchar* k_gain [[buffer(17)]], const device float2* phases [[buffer(18)]],
    device float* y0 [[buffer(19)]], device float* y1 [[buffer(20)]], device float* y2 [[buffer(21)]],
    device float* y3 [[buffer(22)]], device bfloat* keys [[buffer(23)]], device bfloat* values [[buffer(24)]],
    device atomic_uint* status [[buffer(25)]], constant uint4& p [[buffer(26)]],
    uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
    constexpr uint width = 256;
    const uint position = *tensor_select_row(p0, p1, p2, p3, group.y);
    if (position >= p.w) {
        if (!tid) {
            tensor_graph_check(NAN, status);
        }
        return;
    }
    const auto phase = phases + ulong(position) * (p.z / 2);
    threadgroup float partial[2], normalized[width];
    if (group.x < p.x) {
        const auto q = tensor_select_row(q0, q1, q2, q3, group.y) + group.x * (2 * width);
        auto y = tensor_select_row(y0, y1, y2, y3, group.y) + group.x * width;
        tensor_rms_rope_bf16_256_impl(q, q_gain, phase, y, p.z, tid, lane, simd, partial, normalized);
        return;
    }
    const uint slot = (group.x - p.x) * width;
    const ulong cache = ulong(position) * p.y * width + slot;
    const auto k = tensor_select_row(k0, k1, k2, k3, group.y) + slot;
    const auto v = tensor_select_row(v0, v1, v2, v3, group.y) + slot;
    tensor_rms_rope_bf16_256_impl(k, k_gain, phase, keys + cache, p.z, tid, lane, simd, partial, normalized);
    for (uint d = tid; d < width; d += 64) {
        const auto value = bfloat(v[d]);
        values[cache + d] = value;
        tensor_graph_check(float(value), status);
        tensor_graph_check(float(keys[cache + d]), status);
    }
}

kernel void tensor_topk_softmax_f32_msl400_v1(const device float* logits [[buffer(0)]], device uint* ids [[buffer(1)]],
                                              device float* weights [[buffer(2)]], constant uint2& p [[buffer(3)]],
                                              uint token [[threadgroup_position_in_grid]],
                                              uint lane [[thread_index_in_threadgroup]]) {
    logits += ulong(token) * p.x;
    ids += ulong(token) * p.y;
    weights += ulong(token) * p.y;
    threadgroup float probability[256];
    float maximum = -INFINITY;
    for (uint i = lane; i < p.x; i += 32) {
        maximum = max(maximum, logits[i]);
    }
    maximum = simd_max(maximum);
    float mass = 0.f;
    for (uint i = lane; i < p.x; i += 32) {
        const float e = exp(logits[i] - maximum);
        probability[i] = e;
        mass += e;
    }
    mass = simd_sum(mass);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
        float selected_sum = 0.f;
        for (uint j = 0; j < p.y; ++j) {
            uint best = 0;
            for (uint i = 1; i < p.x; ++i) {
                if (probability[i] > probability[best]) {
                    best = i;
                }
            }
            ids[j] = best;
            weights[j] = probability[best] / mass;
            selected_sum += weights[j];
            probability[best] = -1.f;
        }
        for (uint j = 0; j < p.y; ++j) {
            weights[j] /= selected_sum;
        }
    }
}

template <typename Ids>
inline void tensor_topk_softmax_simd8_f32(const device float* logits, Ids ids, device float* weights, uint2 p,
                                          uint token, uint lane) {
    logits += ulong(token) * p.x;
    ids += ulong(token) * p.y;
    weights += ulong(token) * p.y;
    float maximum = -INFINITY;
    for (uint i = lane; i < p.x; i += 32) {
        maximum = max(maximum, logits[i]);
    }
    maximum = simd_max(maximum);
    float candidates[8], chosen_weights[8], mass = 0.f;
    for (uint j = 0; j < 8; ++j) {
        const uint i = lane + j * 32;
        const float value = i < p.x ? exp(logits[i] - maximum) : -1.f;
        candidates[j] = value;
        if (i < p.x) {
            mass += value;
        }
    }
    mass = simd_sum(mass);
    float selected_sum = 0.f;
    for (uint slot = 0; slot < p.y; ++slot) {
        float local_best = -1.f;
        uint local_id = UINT_MAX;
        for (uint j = 0; j < 8; ++j) {
            if (candidates[j] > local_best) {
                local_best = candidates[j];
                local_id = lane + j * 32;
            }
        }
        const float best = simd_max(local_best);
        const uint id = simd_min(local_best == best ? local_id : UINT_MAX);
#pragma unroll
        for (uint j = 0; j < 8; ++j) {
            if (id == lane + j * 32) {
                candidates[j] = -1.f;
            }
        }
        if (lane == 0) {
            ids[slot] = id < p.x ? id : 0u;
            const float probability = best / mass;
            chosen_weights[slot] = probability;
            selected_sum += probability;
        }
    }
    if (lane == 0) {
        for (uint slot = 0; slot < p.y; ++slot) {
            weights[slot] = chosen_weights[slot] / selected_sum;
        }
    }
}

kernel void
tensor_topk_softmax_simd8_f32_msl400_v1(const device float* logits [[buffer(0)]], device uint* ids [[buffer(1)]],
                                        device float* weights [[buffer(2)]], constant uint2& p [[buffer(3)]],
                                        uint token [[threadgroup_position_in_grid]],
                                        uint lane [[thread_index_in_simdgroup]]) {
    tensor_topk_softmax_simd8_f32(logits, ids, weights, p, token, lane);
}

template <bool Ordered, bool AscendingSum = false, typename Ids>
inline void tensor_topk_softmax_bf16_impl(const device float* logits, Ids ids, device float* weights, uint2 p,
                                          uint token, uint lane) {
    logits += ulong(token) * p.x;
    ids += ulong(token) * p.y;
    weights += ulong(token) * p.y;
    const uint groups = p.x / 128;
    float values[8];
    float maxima = -INFINITY;
    for (uint group = 0; group < groups; ++group) {
        float maximum = -INFINITY;
        for (uint j = 0; j < 4; ++j) {
            const float x = float(bfloat(logits[group * 128 + lane * 4 + j]));
            values[group * 4 + j] = x;
            maximum = max(maximum, x);
        }
        maximum = simd_max(maximum);
        if (lane == group) {
            maxima = maximum;
        }
    }
    const float maximum = simd_max(maxima);
    float masses = 0.f;
    for (uint group = 0; group < groups; ++group) {
        float mass = 0.f;
        for (uint j = 0; j < 4; ++j) {
            const uint index = group * 4 + j;
            const float x = fast::exp(values[index] - maximum);
            values[index] = x;
            mass += x;
        }
        mass = simd_sum(mass);
        if (lane == group) {
            masses = mass;
        }
    }
    const float inv_mass = 1.f / simd_sum(masses);
    uint keys[8];
    for (uint k = 0; k < groups * 4; ++k) {
        const float probability = float(bfloat(values[k] * inv_mass));
        const uint expert = (k / 4) * 128 + lane * 4 + k % 4;
        // Order by the rounded probability, then by descending expert ID.
        keys[k] = isnan(probability) ? 0u : ((((as_type<uint>(probability) >> 16) + 1u) << 16) | expert);
    }
    float selected[8], selected_sum = 0.f;
    for (uint i = 0; i < p.y; ++i) {
        uint local = 0u;
        for (uint k = 0; k < groups * 4; ++k) {
            local = max(local, keys[k]);
        }
        const uint best = simd_max(local);
        for (uint k = 0; k < groups * 4; ++k) {
            if (keys[k] == best) {
                keys[k] = 0u;
            }
        }
        if (lane == 0) {
            ids[Ordered ? p.y - 1 - i : i] = best & 0xffffu;
            selected[i] = best ? as_type<float>(((best >> 16) - 1u) << 16) : 0.f;
            if constexpr (!AscendingSum) {
                selected_sum += selected[i];
                if constexpr (Ordered) {
                    selected_sum = float(bfloat(selected_sum));
                }
            }
        }
    }
    if (lane == 0) {
        if constexpr (AscendingSum) {
            for (uint i = p.y; i > 0; --i) {
                selected_sum = float(bfloat(selected_sum + selected[i - 1]));
            }
        }
        const float inv_selected = selected_sum > 0.f ? 1.f / selected_sum : 0.f;
        for (uint i = 0; i < p.y; ++i) {
            if constexpr (Ordered) {
                weights[p.y - 1 - i] = selected_sum > 0.f ? float(bfloat(selected[i] / selected_sum)) : 0.f;
            } else {
                weights[i] = float(bfloat(selected[i] * inv_selected));
            }
        }
    }
}

kernel void
tensor_topk_softmax_bf16(const device float* logits [[buffer(0)]], device uint* ids [[buffer(1)]],
                         device float* weights [[buffer(2)]], constant uint2& p [[buffer(3)]],
                         uint token [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    tensor_topk_softmax_bf16_impl<false>(logits, ids, weights, p, token, lane);
}

kernel void
tensor_topk_softmax_bf16_ordered(const device float* logits [[buffer(0)]], device uint* ids [[buffer(1)]],
                                 device float* weights [[buffer(2)]], constant uint2& p [[buffer(3)]],
                                 uint token [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    // Select the cutoff in descending order and expose the ascending slots used by the expert fold.
    tensor_topk_softmax_bf16_impl<true>(logits, ids, weights, p, token, lane);
}

kernel void
tensor_topk_softmax_bf16_ascending_sum(const device float* logits [[buffer(0)]], device uint* ids [[buffer(1)]],
                                       device float* weights [[buffer(2)]], constant uint2& p [[buffer(3)]],
                                       uint token [[threadgroup_position_in_grid]],
                                       uint lane [[thread_index_in_simdgroup]]) {
    tensor_topk_softmax_bf16_impl<true, true>(logits, ids, weights, p, token, lane);
}

// Use the same SIMD reduction and tie rules for separately allocated rows.
#define TENSOR_TOPK_ROWS(Suffix, ...)                                                                                  \
    kernel void tensor_topk_softmax_rows_##Suffix(const device float* x0 [[buffer(0)]],                                \
                                                  const device float* x1 [[buffer(1)]],                                \
                                                  const device float* x2 [[buffer(2)]],                                \
                                                  const device float* x3 [[buffer(3)]],                                \
                                                  device uint* i0 [[buffer(4)]],                                       \
                                                  device uint* i1 [[buffer(5)]],                                       \
                                                  device uint* i2 [[buffer(6)]],                                       \
                                                  device uint* i3 [[buffer(7)]],                                       \
                                                  device float* w0 [[buffer(8)]],                                      \
                                                  device float* w1 [[buffer(9)]],                                      \
                                                  device float* w2 [[buffer(10)]],                                     \
                                                  device float* w3 [[buffer(11)]],                                     \
                                                  constant uint2& p [[buffer(12)]],                                    \
                                                  uint row [[threadgroup_position_in_grid]],                           \
                                                  uint lane [[thread_index_in_simdgroup]]) {                           \
        const device float* logits[]{x0, x1, x2, x3};                                                                  \
        device uint* ids[]{i0, i1, i2, i3};                                                                            \
        device float* weights[]{w0, w1, w2, w3};                                                                       \
        __VA_ARGS__(logits[row], ids[row], weights[row], p, 0, lane);                                                  \
    }
TENSOR_TOPK_ROWS(f32, tensor_topk_softmax_simd8_f32)
TENSOR_TOPK_ROWS(bf16, tensor_topk_softmax_bf16_impl<false>)
TENSOR_TOPK_ROWS(bf16_ordered, tensor_topk_softmax_bf16_impl<true>)
TENSOR_TOPK_ROWS(bf16_ascending_sum, tensor_topk_softmax_bf16_impl<true, true>)
#undef TENSOR_TOPK_ROWS

// One SIMD group selects each row. The first group then visits the 32 original
// route slots in row-major order, with the same two-route tiles as the split path.
#define TENSOR_TOPK_GROUP_WINDOW(Suffix, ...)                                                                          \
    kernel void tensor_topk_group_window_##Suffix(const device float* x0 [[buffer(0)]],                                \
                                                  const device float* x1 [[buffer(1)]],                                \
                                                  const device float* x2 [[buffer(2)]],                                \
                                                  const device float* x3 [[buffer(3)]],                                \
                                                  device float* w0 [[buffer(4)]],                                      \
                                                  device float* w1 [[buffer(5)]],                                      \
                                                  device float* w2 [[buffer(6)]],                                      \
                                                  device float* w3 [[buffer(7)]],                                      \
                                                  device uint* indices [[buffer(8)]],                                  \
                                                  device uint4* tiles [[buffer(9)]],                                   \
                                                  device atomic_uint* status [[buffer(10)]],                           \
                                                  constant uint2& p [[buffer(11)]],                                    \
                                                  uint row [[simdgroup_index_in_threadgroup]],                         \
                                                  uint lane [[thread_index_in_simdgroup]]) {                           \
        threadgroup uint ids[32];                                                                                      \
        const device float* logits[]{x0, x1, x2, x3};                                                                  \
        device float* weights[]{w0, w1, w2, w3};                                                                       \
        __VA_ARGS__(logits[row], ids + row * p.y, weights[row], p, 0, lane);                                           \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                                               \
        if (row == 0) {                                                                                                \
            const uint routes = p.y * 4;                                                                               \
            tensor_group_small_expert_routes_impl<2>(                                                                  \
                lane < routes ? ids[lane] : UINT_MAX, indices, tiles, status, uint2(routes, p.x), lane);               \
        }                                                                                                              \
    }
TENSOR_TOPK_GROUP_WINDOW(f32, tensor_topk_softmax_simd8_f32)
TENSOR_TOPK_GROUP_WINDOW(bf16, tensor_topk_softmax_bf16_impl<false>)
TENSOR_TOPK_GROUP_WINDOW(bf16_ordered, tensor_topk_softmax_bf16_impl<true>)
TENSOR_TOPK_GROUP_WINDOW(bf16_ascending_sum, tensor_topk_softmax_bf16_impl<true, true>)
#undef TENSOR_TOPK_GROUP_WINDOW

template <typename T>
inline void tensor_rms_bf16_gain_sigmoid(const device float* input, const device uchar* gain, const device float* gate,
                                         device T* output, uint4 p, uint row, uint lane) {
    const device float* src = input + row * p.y;
    const float scale = tensor_graph_rms_scale(src, p.x, lane);
    for (uint d = lane; d < p.x; d += 32) {
        const uint i = row * p.x + d;
        const float weight = tensor_graph_bf16(gain, row * p.z + d);
        const float normalized = (src[d] * scale) * (p.w ? 1.f + weight : weight);
        output[i] = T(normalized * tensor_graph_sigmoid(gate[i]));
    }
}

kernel void
tensor_rms_bf16_gain_sigmoid_msl400_v1(const device float* input [[buffer(0)]], const device uchar* gain [[buffer(1)]],
                                       const device float* gate [[buffer(2)]], device float* output [[buffer(3)]],
                                       constant uint4& p [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                                       uint lane [[thread_index_in_simdgroup]]) {
    tensor_rms_bf16_gain_sigmoid(input, gain, gate, output, p, row, lane);
}

kernel void
tensor_rms_bf16_gain_sigmoid_bf16(const device float* input [[buffer(0)]], const device uchar* gain [[buffer(1)]],
                                  const device float* gate [[buffer(2)]], device bfloat* output [[buffer(3)]],
                                  constant uint4& p [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    tensor_rms_bf16_gain_sigmoid(input, gain, gate, output, p, row, lane);
}

inline float tensor_graph_expert_value(const device float* experts, const device float* weights,
                                       const device float* shared, float gate, uint width, uint selected, uint i) {
    float sum = 0.f;
    for (uint slot = 0; slot < selected; ++slot) {
        sum += weights[slot] * experts[slot * width + i];
    }
    return sum + tensor_graph_sigmoid(gate) * shared[i];
}

kernel void
tensor_bf16_matvec_swiglu2048_msl400_v1(const device uchar* gate [[buffer(0)]], const device uchar* up [[buffer(1)]],
                                        const device float* input [[buffer(2)]], device float* output [[buffer(3)]],
                                        device atomic_uint* status [[buffer(4)]], constant uint& rows [[buffer(5)]],
                                        uint group [[threadgroup_position_in_grid]],
                                        uint simd [[simdgroup_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]]) {
    const uint row = group * 4 + simd;
    if (row >= rows) {
        return;
    }
    const float g = tensor_bf16_simd_dot<2048, false>(gate + 4096 * row, input, 2048, 0, lane);
    const float u = tensor_bf16_simd_dot<2048, false>(up + 4096 * row, input, 2048, 0, lane);
    if (lane == 0) {
        tensor_graph_check(g, status);
        tensor_graph_check(u, status);
        output[row] = u * (g * tensor_graph_sigmoid(g));
    }
}

kernel void tensor_indexed_gqa_qk_msl400_v1(const device float* q [[buffer(0)]], const device half* keys [[buffer(1)]],
                                            const device uint* tokens [[buffer(2)]], device float* scores [[buffer(3)]],
                                            constant uint4& p [[buffer(4)]], uint2 i [[thread_position_in_grid]]) {
    if (i.x >= min(tokens[0], p.x)) {
        return;
    }
    if (tokens[i.x + 1] >= p.x) {
        scores[i.y * p.x + i.x] = NAN;
        return;
    }
    const device float* query = q + i.y * p.y;
    const device half* key = keys + tokens[i.x + 1] * p.z + (i.y / p.w) * p.y;
    float sum = 0.f;
    for (uint j = 0; j < p.y; ++j) {
        sum += query[j] * float(key[j]);
    }
    scores[i.y * p.x + i.x] = sum / sqrt(float(p.y));
}

kernel void
tensor_indexed_gqa_softmax_msl400_v1(device float* scores [[buffer(0)]], const device uint* tokens [[buffer(1)]],
                                     constant uint& capacity [[buffer(2)]], uint head [[threadgroup_position_in_grid]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    device float* row = scores + head * capacity;
    const uint count = min(tokens[0], capacity);
    float best = -INFINITY, sum = 0.f;
    for (uint i = lane; i < count; i += 32) {
        best = max(best, row[i]);
    }
    best = simd_max(best);
    for (uint i = lane; i < count; i += 32) {
        const float e = exp(row[i] - best);
        row[i] = e;
        sum += e;
    }
    sum = simd_sum(sum);
    for (uint i = lane; i < count; i += 32) {
        row[i] /= sum;
    }
}

kernel void
tensor_indexed_gqa_pv_msl400_v1(const device float* scores [[buffer(0)]], const device half* values [[buffer(1)]],
                                const device uint* tokens [[buffer(2)]], device float* output [[buffer(3)]],
                                constant uint4& p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.z * p.w) {
        return;
    }
    const uint head = i / p.y, offset = (head / p.w) * p.y + i % p.y;
    float result = tokens[0] == 0 || tokens[0] > p.x ? NAN : 0.f;
    for (uint t = 0; t < min(tokens[0], p.x); ++t) {
        const uint index = tokens[t + 1];
        result += index < p.x ? scores[head * p.x + t] * float(values[index * p.z + offset]) : NAN;
    }
    output[i] = result;
}

// Each group reduces a disjoint range of positions. FP32 partials stay private
// to that range until the merge, so the value pass needs no atomics.
kernel void
tensor_indexed_gqa_pv_partials(const device float* scores [[buffer(0)]], const device half4* values [[buffer(1)]],
                               const device uint* tokens [[buffer(2)]], device float4* partial [[buffer(3)]],
                               constant uint4& p [[buffer(4)]], constant uint2& split [[buffer(5)]],
                               uint3 group [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_threadgroup]]) {
    const uint count = tokens[0], begin = group.z * split.x;
    const uint channel = group.x * 64 + lane, vectors = p.y / 4, head = group.y;
    if (count > p.x || begin >= count || channel >= vectors) {
        return;
    }
    const auto value_row = values + (head / p.w) * vectors + channel;
    const auto score_row = scores + ulong(head) * p.x;
    float4 sum = 0.f;
    const uint end = begin + min(split.x, count - begin);
    for (uint t = begin; t < end; ++t) {
        const uint index = tokens[t + 1];
        sum += index < p.x ? score_row[t] * float4(value_row[ulong(index) * (p.z / 4)]) : float4(NAN);
    }
    partial[(ulong(head) * split.y + group.z) * vectors + channel] = sum;
}

kernel void
tensor_indexed_gqa_pv_merge(const device float4* partial [[buffer(0)]], const device uint* tokens [[buffer(1)]],
                            device float4* output [[buffer(2)]], constant uint4& p [[buffer(3)]],
                            constant uint2& split [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.z * p.w / 4) {
        return;
    }
    const uint count = tokens[0], vectors = p.y / 4;
    if (!count || count > p.x) {
        output[i] = NAN;
        return;
    }
    const auto start = partial + ulong(i / vectors) * split.y * vectors + i % vectors;
    float4 sum = 0.f;
    const uint active = (count - 1) / split.x + 1;
    for (uint part = 0; part < active; ++part) {
        sum += start[ulong(part) * vectors];
    }
    output[i] = sum;
}

kernel void
tensor_append_bf16_kv(const device float* input_keys [[buffer(0)]], const device float* input_values [[buffer(1)]],
                      const device uint& first [[buffer(2)]], device bfloat* keys [[buffer(3)]],
                      device bfloat* values [[buffer(4)]], device atomic_uint* status [[buffer(5)]],
                      constant uint2& p [[buffer(6)]], uint2 i [[thread_position_in_grid]]) {
    if (first >= p.y || i.y >= p.y - first) {
        if (i.x == 0) {
            tensor_graph_check(NAN, status);
        }
        return;
    }
    if (i.x < p.x) {
        const ulong input = ulong(i.y) * p.x + i.x;
        const ulong offset = ulong(first + i.y) * p.x + i.x;
        const bfloat key = bfloat(input_keys[input]), value = bfloat(input_values[input]);
        keys[offset] = key;
        values[offset] = value;
        tensor_graph_check(float(key), status);
        tensor_graph_check(float(value), status);
    }
}

kernel void
tensor_commit_bf16_kv(const device bfloat* tail_keys [[buffer(0)]], const device bfloat* tail_values [[buffer(1)]],
                      const device uint& first [[buffer(2)]], const device uint& committed [[buffer(3)]],
                      device bfloat* keys [[buffer(4)]], device bfloat* values [[buffer(5)]],
                      device atomic_uint* status [[buffer(6)]], const device uint* path [[buffer(7)]],
                      constant uint4& p [[buffer(8)]], uint2 i [[thread_position_in_grid]]) {
    if (first >= p.y || committed > min(p.z, p.y - first)) {
        if (all(i == 0)) {
            tensor_graph_check(NAN, status);
        }
        return;
    }
    if (i.x < p.x && i.y < committed) {
        const ulong from = ulong(p.w ? path[i.y] : i.y) * p.x + i.x, to = ulong(first + i.y) * p.x + i.x;
        keys[to] = tail_keys[from];
        values[to] = tail_values[from];
    }
}

inline char tensor_int8_kv_code(float value, float maximum) {
    return maximum > 0.f && isfinite(value) ? char(clamp(rint(value * 127.f / maximum), -127.f, 127.f)) : char(0);
}

// Quantize a contiguous BF16 tail. A selected path addresses rows in the
// tentative buffer, while the output always advances in accepted order.
kernel void
tensor_commit_int8_kv_bf16(const device bfloat* input_keys [[buffer(0)]],
                           const device bfloat* input_values [[buffer(1)]], const device uint& first [[buffer(2)]],
                           device char* keys [[buffer(3)]], device char* values [[buffer(4)]],
                           device float* key_scales [[buffer(5)]], device float* value_scales [[buffer(6)]],
                           device atomic_uint* status [[buffer(7)]], const device uint& committed [[buffer(8)]],
                           const device uint* path [[buffer(9)]], constant uint4& shape [[buffer(10)]],
                           constant uint& mode [[buffer(11)]], uint2 group [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    const uint width = shape.x, heads = shape.y, capacity = shape.z, rows = shape.w;
    if ((mode & 1u) && group.y >= committed) {
        return;
    }
    const uint row = mode & 2u ? path[group.y] : group.y;
    if (first >= capacity || group.y >= capacity - first || row >= rows) {
        if (lane == 0) {
            tensor_graph_check(NAN, status);
        }
        return;
    }
    const ulong source = (ulong(row) * heads + group.x) * width;
    const ulong entry = ulong(first + group.y) * heads + group.x;
    float k[8], v[8];
    float max_key = 0.f, max_value = 0.f;
    for (uint i = 0; i < width / 32; ++i) {
        const ulong offset = source + lane + i * 32;
        k[i] = float(input_keys[offset]);
        v[i] = float(input_values[offset]);
        tensor_graph_check(k[i], status);
        tensor_graph_check(v[i], status);
        max_key = max(max_key, abs(k[i]));
        max_value = max(max_value, abs(v[i]));
    }
    max_key = simd_max(max_key);
    max_value = simd_max(max_value);
    if (lane == 0) {
        key_scales[entry] = max_key / 127.f;
        value_scales[entry] = max_value / 127.f;
    }
    for (uint i = 0; i < width / 32; ++i) {
        const ulong offset = entry * width + lane + i * 32;
        keys[offset] = tensor_int8_kv_code(k[i], max_key);
        values[offset] = tensor_int8_kv_code(v[i], max_value);
    }
}

kernel void
tensor_append_int8_kv(const device float* input_keys [[buffer(0)]], const device float* input_values [[buffer(1)]],
                      const device uint& first [[buffer(2)]], device char* keys [[buffer(3)]],
                      device char* values [[buffer(4)]], device float* key_scales [[buffer(5)]],
                      device float* value_scales [[buffer(6)]], device atomic_uint* status [[buffer(7)]],
                      constant uint4& p [[buffer(8)]], uint2 group [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]]) {
    if (first >= p.z || group.y >= p.z - first) {
        if (lane == 0) {
            tensor_graph_check(NAN, status);
        }
        return;
    }
    const ulong source = (ulong(group.y) * p.y + group.x) * p.x;
    const ulong entry = ulong(first + group.y) * p.y + group.x;
    float k[8], v[8];
    float max_key = 0.f, max_value = 0.f;
    for (uint i = 0; i < p.x / 32; ++i) {
        const ulong offset = source + lane + i * 32;
        k[i] = input_keys[offset];
        const float value = input_values[offset];
        v[i] = p.w ? float(bfloat(value)) : value;
        tensor_graph_check(k[i], status);
        tensor_graph_check(v[i], status);
        max_key = max(max_key, abs(k[i]));
        max_value = max(max_value, abs(v[i]));
    }
    max_key = simd_max(max_key);
    max_value = simd_max(max_value);
    if (lane == 0) {
        key_scales[entry] = max_key / 127.f;
        value_scales[entry] = max_value / 127.f;
    }
    for (uint i = 0; i < p.x / 32; ++i) {
        const ulong offset = entry * p.x + lane + i * 32;
        keys[offset] = tensor_int8_kv_code(k[i], max_key);
        values[offset] = tensor_int8_kv_code(v[i], max_value);
    }
}

kernel void
tensor_unpack_int8_kv(const device char4* keys [[buffer(0)]], const device char4* values [[buffer(1)]],
                      const device float* key_scales [[buffer(2)]], const device float* value_scales [[buffer(3)]],
                      const device uint& first [[buffer(4)]], device half4* out_keys [[buffer(5)]],
                      device half4* out_values [[buffer(6)]], constant uint4& p [[buffer(7)]],
                      uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    if (first >= p.z || p.w > p.z - first || group.y >= first + p.w) {
        return;
    }
    const ulong entry = ulong(group.y) * p.y + group.x;
    const uint vectors = p.x / 4;
    for (uint d = lane; d < vectors; d += 32) {
        const ulong i = entry * vectors + d;
        out_keys[i] = half4(float4(keys[i]) * key_scales[entry]);
        out_values[i] = half4(float4(values[i]) * value_scales[entry]);
    }
}

inline uint tensor_vector_gqa_count(const device uint* history, uint capacity, bool indexed) {
    return indexed ? history[0] & 0x7fffffffu : history[0] < capacity ? history[0] + 1 : 0;
}

// A SIMD group owns one query head and one key range. It keeps the online
// softmax statistics and the value numerator in registers.
template <uint Width, bool Int8, typename CacheVector>
inline void
tensor_vector_gqa_range(const device float4* query, const device CacheVector* keys, const device CacheVector* values,
                        const device uint* history, device float4* output, device float2* statistics, uint4 p,
                        uint4 split, uint row, uint head, uint part, uint lane, const device float* key_scales,
                        const device float* value_scales, const device uint* pages, uint page_layout) {
    constexpr uint vectors = Width / 4, vectors_per_lane = vectors / 32;
    const bool indexed = split.w & 1u;
    const bool explicit_indices = indexed && !(history[0] & 0x80000000u);
    const uint count = tensor_vector_gqa_count(history, p.x, indexed), start = part * split.x;
    if (count > p.x || start >= count) {
        return;
    }
    const uint end = start + min(split.x, count - start);
    const uint cache_stride = p.z / 4;
    const uint kv_head = head / p.w;
    const auto k = keys + kv_head * vectors + lane;
    const auto v = values + kv_head * vectors + lane;
    float4 q[vectors_per_lane], acc[vectors_per_lane] = {};
#pragma unroll
    for (uint i = 0; i < vectors_per_lane; ++i) {
        q[i] = query[head * vectors + lane + i * 32];
    }
    float maximum = -INFINITY, sum = 0.f;
    for (uint token = start; token < end; ++token) {
        const uint logical = explicit_indices ? history[token + 1] : token;
        if (logical >= p.x) {
            sum = NAN;
            break;
        }
        uint key = logical;
        if (page_layout) {
            const uint shift = page_layout - 1, mask = (1u << shift) - 1;
            const uint page = pages[logical >> shift];
            if (page > (p.x - 1) >> shift) {
                sum = NAN;
                break;
            }
            key = (page << shift) | (logical & mask);
            if (key >= p.x) {
                sum = NAN;
                break;
            }
        }
        const ulong offset = ulong(key) * cache_stride;
        float score = 0.f;
#pragma unroll
        for (uint i = 0; i < vectors_per_lane; ++i) {
            score += dot(q[i], float4(k[offset + i * 32]));
        }
        score = simd_sum(score);
        const ulong scale_index = ulong(key) * (p.z / Width) + kv_head;
        if constexpr (Int8) {
            score *= key_scales[scale_index];
        }
        score /= sqrt(float(Width));
        if (!isfinite(score)) {
            sum = NAN;
            break;
        }
        const bool higher = score > maximum;
        const float decay = fast::exp(-abs(score - maximum));
        const float old = higher ? decay : 1.f, weight = higher ? 1.f : decay;
        maximum = max(maximum, score);
        sum = fma(sum, old, weight);
        float value_weight = weight;
        if constexpr (Int8) {
            value_weight *= value_scales[scale_index];
        }
#pragma unroll
        for (uint i = 0; i < vectors_per_lane; ++i) {
            acc[i] = fma(float4(v[offset + i * 32]), value_weight, acc[i] * old);
        }
    }
    const ulong slot = (ulong(row) * split.z + head) * split.y + part;
    if (lane == 0) {
        statistics[slot] = float2(maximum, sum);
    }
#pragma unroll
    for (uint i = 0; i < vectors_per_lane; ++i) {
        output[slot * vectors + lane + i * 32] = acc[i];
    }
}

// One SIMD group resolves a page of logits before narrowing its probabilities for PV.
template <uint Width, bool Tail = false>
inline void
tensor_paged_gqa_range(const device float4* query, const device bfloat4* keys, const device bfloat4* values,
                       const device uint* history, device float4* output, device float2* statistics, uint4 p,
                       uint4 split, uint row, uint head, uint part, uint lane, const device uint* pages,
                       uint page_layout, const device bfloat4* tail_keys = nullptr,
                       const device bfloat4* tail_values = nullptr, uint first = 0, uint tail_rows = 0) {
    constexpr uint vectors = Width / 4, vectors_per_lane = vectors / 32;
    const bool indexed = split.w & 1u, explicit_indices = indexed && !(history[0] & 0x80000000u);
    const uint count = tensor_vector_gqa_count(history, p.x, indexed);
    const uint start = part * split.x;
    if (count > p.x || start >= count) {
        return;
    }
    const uint end = min(start + split.x, count);
    const uint stride = p.z / 4, kv_head = head / p.w;
    float4 q[vectors_per_lane];
    for (uint i = 0; i < vectors_per_lane; ++i) {
        q[i] = query[head * vectors + lane + i * 32];
    }
    float maximum = -INFINITY, sum = 0.f;
    float4 acc[vectors_per_lane] = {};
    for (uint page = start; page < end; page += 32) {
        const uint live = min(32u, end - page);
        float score = -INFINITY;
        uint offsets[32];
        for (uint i = 0; i < live; ++i) {
            const uint logical = explicit_indices ? history[page + i + 1] : page + i;
            uint physical = logical;
            bool tentative = Tail && logical >= first;
            if (!tentative && logical < p.x && page_layout) {
                const uint shift = page_layout - 1, mask = (1u << shift) - 1;
                const uint mapped = pages[logical >> shift];
                physical = mapped <= (p.x - 1) >> shift ? (mapped << shift) | (logical & mask) : p.x;
            }
            if (physical >= p.x || (tentative && logical - first >= tail_rows)) {
                sum = NAN;
                tentative = false;
                physical = 0;
            }
            offsets[i] = tentative ? ((physical - first) | 0x80000000u) : physical;
            const auto key =
                (tentative ? tail_keys + ulong(physical - first) * stride : keys + ulong(physical) * stride) +
                kv_head * vectors + lane;
            float dot_product = 0.f;
            for (uint d = 0; d < vectors_per_lane; ++d) {
                dot_product += dot(q[d], float4(key[d * 32]));
            }
            const float scaled = simd_sum(dot_product) * rsqrt(float(Width));
            if (lane == i) {
                score = scaled;
            }
        }
        const float next = max(maximum, simd_max(score));
        const float keep = maximum == next ? 1.f : fast::exp(maximum - next);
        const float probability = lane < live ? fast::exp(score - next) : 0.f;
        // An eight-token span contributes its ordered FP32 sum to the page mass.
        float mass = 0.f;
        for (uint i = 0; i < 8; ++i) {
            mass += simd_shuffle(probability, (lane % 4) * 8 + i);
        }
        mass += simd_shuffle_xor(mass, 1);
        mass += simd_shuffle_xor(mass, 2);
        sum = sum * keep + mass;
        maximum = next;
        for (uint d = 0; d < vectors_per_lane; ++d) {
            acc[d] *= keep;
        }
        for (uint i = 0; i < live; ++i) {
            const float weight = float(bfloat(simd_shuffle(probability, i)));
            const uint offset = offsets[i];
            const auto value = (Tail && (offset & 0x80000000u) ? tail_values + ulong(offset & 0x7fffffffu) * stride
                                                               : values + ulong(offset) * stride) +
                               kv_head * vectors + lane;
            for (uint d = 0; d < vectors_per_lane; ++d) {
                acc[d] = fma(float4(value[d * 32]), weight, acc[d]);
            }
        }
    }
    const ulong slot = (ulong(row) * split.z + head) * split.y + part;
    if (lane == 0) {
        statistics[slot] = float2(maximum, sum);
    }
    for (uint i = 0; i < vectors_per_lane; ++i) {
        output[slot * vectors + lane + i * 32] = acc[i];
    }
}

template <bool Int8, typename CacheVector>
inline void
tensor_vector_gqa_partial_impl(const device float4* q, const device CacheVector* keys, const device CacheVector* values,
                               const device uint* history, device float4* partial, device float2* statistics, uint4 p,
                               uint4 split, uint3 grid, uint simd, uint lane, const device float* key_scales,
                               const device float* value_scales, const device uint* pages, uint page_layout) {
    const uint part = grid.y * 4 + simd;
    if (part >= split.y) {
        return;
    }
    if constexpr (is_same<CacheVector, bfloat4>::value) {
        if (split.w & 16u) {
            tensor_paged_gqa_range<256>(q,
                                        keys,
                                        values,
                                        history,
                                        partial,
                                        statistics,
                                        p,
                                        split,
                                        grid.z,
                                        grid.x,
                                        part,
                                        lane,
                                        pages,
                                        page_layout);
            return;
        }
    }
    if (p.y == 256) {
        tensor_vector_gqa_range<256, Int8>(q,
                                           keys,
                                           values,
                                           history,
                                           partial,
                                           statistics,
                                           p,
                                           split,
                                           grid.z,
                                           grid.x,
                                           part,
                                           lane,
                                           key_scales,
                                           value_scales,
                                           pages,
                                           page_layout);
    } else {
        tensor_vector_gqa_range<128, Int8>(q,
                                           keys,
                                           values,
                                           history,
                                           partial,
                                           statistics,
                                           p,
                                           split,
                                           grid.z,
                                           grid.x,
                                           part,
                                           lane,
                                           key_scales,
                                           value_scales,
                                           pages,
                                           page_layout);
    }
}

#define TENSOR_VECTOR_GQA_16(Name, CacheVector)                                                                        \
    kernel void Name(const device float4* q0 [[buffer(0)]],                                                            \
                     const device float4* q1 [[buffer(1)]],                                                            \
                     const device float4* q2 [[buffer(2)]],                                                            \
                     const device float4* q3 [[buffer(3)]],                                                            \
                     const device CacheVector* keys [[buffer(4)]],                                                     \
                     const device CacheVector* values [[buffer(5)]],                                                   \
                     const device uint* h0 [[buffer(6)]],                                                              \
                     const device uint* h1 [[buffer(7)]],                                                              \
                     const device uint* h2 [[buffer(8)]],                                                              \
                     const device uint* h3 [[buffer(9)]],                                                              \
                     device float4* partial [[buffer(10)]],                                                            \
                     device float2* statistics [[buffer(11)]],                                                         \
                     const device uint* pages [[buffer(12)]],                                                          \
                     constant uint4& p [[buffer(13)]],                                                                 \
                     constant uint4& split [[buffer(14)]],                                                             \
                     constant uint& page_layout [[buffer(15)]],                                                        \
                     uint3 grid [[threadgroup_position_in_grid]],                                                      \
                     uint simd [[simdgroup_index_in_threadgroup]],                                                     \
                     uint lane [[thread_index_in_simdgroup]]) {                                                        \
        tensor_vector_gqa_partial_impl<false>(tensor_select_row(q0, q1, q2, q3, grid.z),                               \
                                              keys,                                                                    \
                                              values,                                                                  \
                                              tensor_select_row(h0, h1, h2, h3, grid.z),                               \
                                              partial,                                                                 \
                                              statistics,                                                              \
                                              p,                                                                       \
                                              split,                                                                   \
                                              grid,                                                                    \
                                              simd,                                                                    \
                                              lane,                                                                    \
                                              nullptr,                                                                 \
                                              nullptr,                                                                 \
                                              pages,                                                                   \
                                              page_layout);                                                            \
    }
TENSOR_VECTOR_GQA_16(tensor_vector_gqa_partial, half4)
TENSOR_VECTOR_GQA_16(tensor_vector_gqa_partial_bf16, bfloat4)
#undef TENSOR_VECTOR_GQA_16

kernel void tensor_vector_gqa_partial_bf16_tail(
    const device float4* q0 [[buffer(0)]], const device float4* q1 [[buffer(1)]], const device float4* q2 [[buffer(2)]],
    const device float4* q3 [[buffer(3)]], const device bfloat4* keys [[buffer(4)]],
    const device bfloat4* values [[buffer(5)]], const device uint* h0 [[buffer(6)]],
    const device uint* h1 [[buffer(7)]], const device uint* h2 [[buffer(8)]], const device uint* h3 [[buffer(9)]],
    device float4* partial [[buffer(10)]], device float2* statistics [[buffer(11)]],
    const device uint* pages [[buffer(12)]], const device bfloat4* tail_keys [[buffer(13)]],
    const device bfloat4* tail_values [[buffer(14)]], const device uint& first [[buffer(15)]],
    constant uint4& p [[buffer(16)]], constant uint4& split [[buffer(17)]], constant uint2& tail [[buffer(18)]],
    uint3 grid [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint part = grid.y * 4 + simd;
    if (part < split.y) {
        tensor_paged_gqa_range<256, true>(tensor_select_row(q0, q1, q2, q3, grid.z),
                                          keys,
                                          values,
                                          tensor_select_row(h0, h1, h2, h3, grid.z),
                                          partial,
                                          statistics,
                                          p,
                                          split,
                                          grid.z,
                                          grid.x,
                                          part,
                                          lane,
                                          pages,
                                          tail.x,
                                          tail_keys,
                                          tail_values,
                                          first,
                                          tail.y);
    }
}

kernel void
tensor_vector_gqa_partial_int8(const device float4* q0 [[buffer(0)]], const device float4* q1 [[buffer(1)]],
                               const device float4* q2 [[buffer(2)]], const device float4* q3 [[buffer(3)]],
                               const device char4* keys [[buffer(4)]], const device char4* values [[buffer(5)]],
                               const device uint* h0 [[buffer(6)]], const device uint* h1 [[buffer(7)]],
                               const device uint* h2 [[buffer(8)]], const device uint* h3 [[buffer(9)]],
                               device float4* partial [[buffer(10)]], device float2* statistics [[buffer(11)]],
                               const device float* key_scales [[buffer(12)]],
                               const device float* value_scales [[buffer(13)]], const device uint* pages [[buffer(14)]],
                               constant uint4& p [[buffer(15)]], constant uint4& split [[buffer(16)]],
                               constant uint& page_layout [[buffer(17)]], uint3 grid [[threadgroup_position_in_grid]],
                               uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    tensor_vector_gqa_partial_impl<true>(tensor_select_row(q0, q1, q2, q3, grid.z),
                                         keys,
                                         values,
                                         tensor_select_row(h0, h1, h2, h3, grid.z),
                                         partial,
                                         statistics,
                                         p,
                                         split,
                                         grid,
                                         simd,
                                         lane,
                                         key_scales,
                                         value_scales,
                                         pages,
                                         page_layout);
}

kernel void
tensor_vector_gqa_merge(const device float4* partial [[buffer(0)]], const device float2* statistics [[buffer(1)]],
                        const device uint* h0 [[buffer(2)]], const device uint* h1 [[buffer(3)]],
                        const device uint* h2 [[buffer(4)]], const device uint* h3 [[buffer(5)]],
                        device float4* y0 [[buffer(6)]], device float4* y1 [[buffer(7)]],
                        device float4* y2 [[buffer(8)]], device float4* y3 [[buffer(9)]],
                        const device float4* g0 [[buffer(10)]], const device float4* g1 [[buffer(11)]],
                        const device float4* g2 [[buffer(12)]], const device float4* g3 [[buffer(13)]],
                        constant uint4& p [[buffer(14)]], constant uint4& split [[buffer(15)]],
                        uint2 grid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const bool indexed = split.w & 1u, gated = split.w & 2u;
    const uint count = tensor_vector_gqa_count(tensor_select_row(h0, h1, h2, h3, grid.y), p.x, indexed);
    const uint vectors = p.y / 4;
    auto output = tensor_select_row(y0, y1, y2, y3, grid.y) + grid.x * vectors;
    if (!count || count > p.x) {
        if (tid < vectors) {
            output[tid] = NAN;
        }
        return;
    }
    const uint active = (count - 1) / split.x + 1;
    const ulong start = (ulong(grid.y) * split.z + grid.x) * split.y;
    threadgroup float weights[128], denominator;
    const bool ordered = split.w & 16u;
    if (tid < 32) {
        float maximum = -INFINITY;
        for (uint i = tid; i < active; i += 32) {
            maximum = max(maximum, statistics[start + i].x);
        }
        maximum = simd_max(maximum);
        float sum = 0.f;
        for (uint i = tid; i < active; i += 32) {
            const float2 stat = statistics[start + i];
            const float factor = fast::exp(stat.x - maximum);
            weights[i] = factor;
            sum += factor * stat.y;
        }
        sum = simd_sum(sum);
        if (tid == 0 && !ordered) {
            denominator = sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ordered) {
        if (tid == 0) {
            float sum = 0.f;
            for (uint i = 0; i < active; ++i) {
                sum += weights[i] * statistics[start + i].y;
            }
            denominator = sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < vectors) {
        float4 result = 0.f;
        for (uint i = 0; i < active; ++i) {
            result += weights[i] * partial[(start + i) * vectors + tid];
        }
        result /= denominator;
        if (gated) {
            const auto x = tensor_select_row(g0, g1, g2, g3, grid.y)[(2 * grid.x + 1) * vectors + tid];
            if (split.w & 8u) {
                if (split.w & 16u) {
                    result = float4(bfloat4(result));
                }
                result = float4(tensor_rounded_sigmoid_gate_fp32(result.x, x.x),
                                tensor_rounded_sigmoid_gate_fp32(result.y, x.y),
                                tensor_rounded_sigmoid_gate_fp32(result.z, x.z),
                                tensor_rounded_sigmoid_gate_fp32(result.w, x.w));
            } else if (split.w & 4u) {
                result = float4(tensor_bf16_sigmoid_gate(result.x, x.x),
                                tensor_bf16_sigmoid_gate(result.y, x.y),
                                tensor_bf16_sigmoid_gate(result.z, x.z),
                                tensor_bf16_sigmoid_gate(result.w, x.w));
            } else {
                result *= float4(tensor_graph_sigmoid(x.x),
                                 tensor_graph_sigmoid(x.y),
                                 tensor_graph_sigmoid(x.z),
                                 tensor_graph_sigmoid(x.w));
            }
        }
        output[tid] = result;
    }
}

// Splash combines the routed and shared BF16 projections in FP32, then rounds the branch once.
kernel void tensor_add_short_affine_experts_fp32(
    const device bfloat* output [[buffer(0)]], const device uint* inverse [[buffer(1)]],
    const device float* weights [[buffer(2)]], const device float* shared_gate [[buffer(3)]],
    device float* residual [[buffer(4)]], const device float* injection [[buffer(5)]],
    device atomic_uint* status [[buffer(6)]], constant uint4& p [[buffer(7)]], uint2 i [[thread_position_in_grid]]) {
    if (i.x >= p.x) {
        return;
    }
    const uint row = i.y * (p.y + 1);
    float value = 0.f;
    for (uint slot = 0; slot < p.y; ++slot) {
        const uint j = inverse[row + slot];
        if (j == UINT_MAX) {
            continue;
        }
        const float weight = weights[i.y * p.y + slot], x = float(output[ulong(j) * p.x + i.x]);
        value = fma(weight, x, value);
    }
    const float shared = 1.f / (1.f + fast::exp2(-1.44269504089f * shared_gate[i.y]));
    const float x = float(output[ulong(inverse[row + p.y]) * p.x + i.x]);
    value = fma(shared, x, value);
    if (p.z) {
        reinterpret_cast<device bfloat*>(residual)[ulong(i.y) * p.x + i.x] = bfloat(value);
    } else {
        tensor_add_stream_residual_fp32_impl(residual, float(bfloat(value)), injection, status, 4, p.x, i);
    }
}

// Packed verification rows dispatch one group per stream. Other layouts
// keep four streams in one group. Both fold the same eight SIMD sums per stream.
template <bool AddBranch, bool PackedOnly, class Branch>
inline void
tensor_short_stream_injection(device float* residual, const device uchar* gain, const device float* injection,
                              device float* output, device bfloat* packed, device float* dots,
                              device atomic_uint* status, const device Branch* branch, const device float* factors,
                              uint mode, uint token, uint tid, uint sg, uint lane, threadgroup float4* scratch,
                              uint stream_id = 0, device coherent(device) float* parts = nullptr,
                              device atomic_uint* counters = nullptr, threadgroup uint* arrival = nullptr) {
#pragma clang fp reassociate(off) contract(off)
    constexpr uint width = 2048, streams = 4, stride = 256, row = streams * width;
    const uint stream = PackedOnly ? stream_id : tid / stride, column = tid % stride, base = token * row;
    float weight = 0.f;
    if constexpr (AddBranch) {
        const float w = factors[token * streams + stream];
        weight = (mode & 2u) ? w : tensor_stream_factor(w);
    }
    float values[width / stride], squares = 0.f;
    for (uint i = 0; i < width / stride; ++i) {
        const uint d = column + i * stride;
        const uint at = base + stream * width + d;
        float x = residual[at];
        if constexpr (AddBranch) {
            x = fma(float(bfloat(float(branch[token * width + d]))), weight, x);
            residual[at] = x;
            tensor_graph_check(x, status);
        }
        values[i] = x;
        squares += x * x;
    }
    const float sum = simd_sum(squares);
    if (!lane) {
        scratch[sg].x = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.f;
    for (uint i = 0; i < 8; ++i) {
        total += scratch[(PackedOnly ? 0 : stream * 8) + i].x;
    }
    const float scale = rsqrt(total / float(width) + 1e-6f);
    float4 accum = 0.f;
    for (uint i = 0; i < width / stride; ++i) {
        const uint c = stream * width + column + i * stride;
        const float x = (values[i] * scale) * (1.f + tensor_graph_bf16(gain, c));
        packed[base + c] = bfloat(x);
        if constexpr (!PackedOnly) {
            output[base + c] = x;
        }
        for (uint j = 0; j < streams; ++j) {
            accum[j] += injection[j * row + c] * x;
        }
    }
    const float4 sums = simd_sum(accum);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!lane) {
        scratch[sg] = sums;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if constexpr (PackedOnly) {
        parts += token * streams * streams;
        float own = 0.f;
        if (tid < streams) {
            for (uint i = 0; i < 8; ++i) {
                own += scratch[i][tid];
            }
            parts[stream * streams + tid] = own;
        }
        if (!split_arrive_last(counters + token, streams, tid, arrival)) {
            return;
        }
        if (tid < streams) {
            const float dot = split_sum(own, stream, streams, [&](uint s) { return parts[s * streams + tid]; });
            tensor_graph_check(dot, status);
            dots[token * streams + tid] = (mode & 1u) ? tensor_stream_factor(dot) : dot;
        }
        split_release(counters + token, tid);
        return;
    }
    if (tid < streams) {
        float dot = 0.f;
        for (uint s = 0; s < streams; ++s) {
            float part = 0.f;
            for (uint i = 0; i < 8; ++i) {
                part += scratch[s * 8 + i][tid];
            }
            dot += part;
        }
        tensor_graph_check(dot, status);
        dots[token * streams + tid] = (mode & 1u) ? tensor_stream_factor(dot) : dot;
    }
}

kernel void tensor_stream_residual_bf16_rms_inject_packed(
    device float* residual [[buffer(0)]], const device uchar* gain [[buffer(1)]],
    const device float* injection [[buffer(2)]], device bfloat* packed [[buffer(3)]], device float* dots [[buffer(4)]],
    device atomic_uint* status [[buffer(5)]], const device bfloat* branch [[buffer(6)]],
    const device float* factors [[buffer(7)]], constant uint& mode [[buffer(10)]],
    device coherent(device) float* parts [[buffer(8)]], device atomic_uint* counters [[buffer(9)]],
    uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float4 scratch[8];
    threadgroup uint arrival;
    tensor_short_stream_injection<true, true>(residual,
                                              gain,
                                              injection,
                                              nullptr,
                                              packed,
                                              dots,
                                              status,
                                              branch,
                                              factors,
                                              mode,
                                              group.y,
                                              tid,
                                              sg,
                                              lane,
                                              scratch,
                                              group.x,
                                              parts,
                                              counters,
                                              &arrival);
}

template <bool AddBranch, class Branch>
kernel void
tensor_stream_rms_bf16_affine_injection(device float* input [[buffer(0)]], const device uchar* gain [[buffer(1)]],
                                        const device float* injection [[buffer(2)]], device float* output [[buffer(3)]],
                                        device bfloat* packed [[buffer(4)]], device float* dots [[buffer(5)]],
                                        device atomic_uint* status [[buffer(6)]],
                                        const device Branch* branch [[buffer(7)]],
                                        const device float* factors [[buffer(8)]], constant uint2& config [[buffer(9)]],
                                        uint token [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]],
                                        uint sg [[simdgroup_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint streams = 4;
    const uint width = config.x;
    const bool coefficients = config.y & 1u;
    const bool precomputed = config.y & 2u;
    const auto factor = [&](float dot) { return 2.f / (1.f + fast::exp2(-1.44269504089f * (dot * 0.25f))); };
    // Splash hyper_norm_loaded_row: keep all four 2048-wide streams in registers.
    if (config.y & 4u) {
#pragma clang fp contract(on)
        threadgroup float4 scratch[8];
        const ulong start = ulong(token) * 8192;
        float4 values[8], rms = 0.f, scale;
        if constexpr (AddBranch) {
            for (uint q = 0; q < streams; ++q) {
                const float w = factors[token * 4 + q];
                scale[q] = precomputed ? w : factor(w);
            }
        }
        for (uint i = 0; i < 8; ++i) {
            const uint d = tid + i * 256;
            float4 v;
            for (uint q = 0; q < streams; ++q) {
                v[q] = input[start + q * 2048 + d];
            }
            if constexpr (AddBranch) {
                v += float(bfloat(branch[token * 2048 + d])) * scale;
                for (uint q = 0; q < streams; ++q) {
                    input[start + q * 2048 + d] = v[q];
                }
            }
            values[i] = v;
            rms += v * v;
        }
        const float4 squares = simd_sum(rms);
        if (!lane) {
            scratch[sg] = squares;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float4 total = 0.f;
        for (uint i = 0; i < 8; ++i) {
            total += scratch[i];
        }
        const float4 inverse = rsqrt(total / 2048.f + 1e-6f);
        float4 accum = 0.f;
        for (uint q = 0; q < streams; ++q) {
            for (uint i = 0; i < 8; ++i) {
                const uint c = q * 2048 + tid + i * 256;
                const float v = (values[i][q] * inverse[q]) * (1.f + tensor_graph_bf16(gain, c));
                packed[start + c] = bfloat(v);
                output[start + c] = v;
                for (uint j = 0; j < streams; ++j) {
                    accum[j] += injection[j * 8192 + c] * v;
                }
            }
        }
        const float4 sums = simd_sum(accum);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!lane) {
            scratch[sg] = sums;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 4) {
            float dot = 0.f;
            for (uint i = 0; i < 8; ++i) {
                dot += scratch[i][tid];
            }
            tensor_graph_check(dot, status);
            dots[token * 4 + tid] = coefficients ? factor(dot) : dot;
        }
        return;
    }
    if (width == 2048) {
        threadgroup float4 scratch[32];
        tensor_short_stream_injection<AddBranch, false>(input,
                                                        gain,
                                                        injection,
                                                        output,
                                                        packed,
                                                        dots,
                                                        status,
                                                        branch,
                                                        factors,
                                                        config.y,
                                                        token,
                                                        tid,
                                                        sg,
                                                        lane,
                                                        scratch);
        return;
    }
    // Keep the single-row reduction order. Each quarter uses one branch
    // coefficient, so it can load it directly without a shared broadcast.
    const uint stream = tid / 256, column_lane = tid % 256;
    const ulong row = ulong(streams) * width, base = ulong(token) * row;
    threadgroup float partial[32], inverse[4];
    float branch_scale = 0.f;
    if constexpr (AddBranch) {
        const float w = factors[token * streams + stream];
        branch_scale = precomputed ? w : factor(w);
    }
    float squares = 0.f;
#pragma unroll 8
    for (uint d = column_lane; d < width; d += 256) {
        const ulong at = base + stream * width + d;
        float value = input[at];
        if constexpr (AddBranch) {
            value += float(bfloat(float(branch[ulong(token) * width + d]))) * branch_scale;
            input[at] = value;
            tensor_graph_check(value, status);
        }
        squares += value * value;
    }
    const float sum = simd_sum(squares);
    if (!lane) {
        partial[sg] = sum;
    }
    if constexpr (AddBranch) {
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!column_lane) {
        float total = 0.f;
        for (uint i = 0; i < 8; ++i) {
            total += partial[stream * 8 + i];
        }
        inverse[stream] = rsqrt(total / float(width) + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float accum = 0.f;
    for (uint s = 0; s < streams; ++s) {
        const float scale = inverse[s];
#pragma unroll 8
        for (uint d = column_lane; d < width; d += 256) {
            const uint column = s * width + d;
            const float normalized = (input[base + column] * scale) * (1.f + tensor_graph_bf16(gain, column));
            if (stream == s) {
                packed[base + column] = bfloat(normalized);
                output[base + column] = normalized;
            }
            accum += injection[stream * row + column] * normalized;
        }
    }
    const float dot_sum = simd_sum(accum);
    if (!lane) {
        partial[sg] = dot_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < streams) {
        float dot = 0.f;
        for (uint i = 0; i < 8; ++i) {
            dot += partial[tid * 8 + i];
        }
        tensor_graph_check(dot, status);
        dots[ulong(token) * streams + tid] = coefficients ? factor(dot) : dot;
    }
}


#define TENSOR_STREAM_INJECTION_SIGNATURE(Branch)                                                                      \
    (device float*,                                                                                                    \
     const device uchar*,                                                                                              \
     const device float*,                                                                                              \
     device float*,                                                                                                    \
     device bfloat*,                                                                                                   \
     device float*,                                                                                                    \
     device atomic_uint*,                                                                                              \
     const device Branch*,                                                                                             \
     const device float*,                                                                                              \
     constant uint2&,                                                                                                  \
     uint,                                                                                                             \
     uint,                                                                                                             \
     uint,                                                                                                             \
     uint)
template [[host_name("tensor_stream_rms_bf16_affine_injection")]]
kernel void tensor_stream_rms_bf16_affine_injection<false, float> TENSOR_STREAM_INJECTION_SIGNATURE(float);
template [[host_name("tensor_stream_residual_rms_bf16_affine_injection")]]
kernel void tensor_stream_rms_bf16_affine_injection<true, float> TENSOR_STREAM_INJECTION_SIGNATURE(float);
template [[host_name("tensor_stream_residual_bf16_rms_affine_injection")]]
kernel void tensor_stream_rms_bf16_affine_injection<true, bfloat>
    TENSOR_STREAM_INJECTION_SIGNATURE(bfloat);
#undef TENSOR_STREAM_INJECTION_SIGNATURE

// Compact an accepted branch into causal row order. Padding is explicitly
// initialized because downstream packed projections can read the full tile.
kernel void tensor_select_accepted_rows(const device uchar* input [[buffer(0)]], const device uint* path [[buffer(1)]],
                                        const device uint& count [[buffer(2)]], device uchar* output [[buffer(3)]],
                                        constant uint& row_bytes [[buffer(4)]], uint2 i [[thread_position_in_grid]]) {
    const uint col = i.x * 16;
    if (col >= row_bytes) {
        return;
    }
    const uint row = i.y < count ? path[i.y] : 0;
    if (row_bytes % 16 == 0) {
        reinterpret_cast<device uint4*>(output)[ulong(i.y) * row_bytes / 16 + i.x] =
            i.y < count ? reinterpret_cast<const device uint4*>(input)[ulong(row) * row_bytes / 16 + i.x] : uint4(0);
    } else {
        for (uint j = col; j < min(col + 16, row_bytes); ++j) {
            output[ulong(i.y) * row_bytes + j] = i.y < count ? input[ulong(row) * row_bytes + j] : 0;
        }
    }
}
