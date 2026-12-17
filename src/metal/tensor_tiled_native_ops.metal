// Adapted from Splash 90755113 prefill/gdn.metal and shared/moe.metal.
// Keep these operations in their own translation unit: native Metal fast math
// is part of their rounding contract. See kernels/NOTICE.Splash.md.
#include <metal_stdlib>
using namespace metal;

inline float tensor_native_bf16(const device uchar* x, ulong index) {
    const ushort bits = ushort(x[2 * index]) | (ushort(x[2 * index + 1]) << 8);
    return float(as_type<bfloat>(bits));
}
inline void tensor_native_check(float x, device atomic_uint* status) {
    if (!isfinite(x)) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
    }
}
inline float tensor_native_sigmoid(float x) {
    return 1.f / (1.f + fast::exp2(-1.44269504089f * x));
}
inline float tensor_native_silu_bf16(float value) {
    const float x = float(bfloat(value));
    return float(bfloat(x / (1.f + fast::exp2(-1.44269504089f * x))));
}
inline float2 tensor_native_gates(float alpha, float beta, float bias, float scale) {
    const float shifted = float(bfloat(float(bfloat(alpha)) + bias));
    const float softplus = float(
        bfloat(max(shifted, 0.f) + fast::log2(1.f + fast::exp2(-1.44269504089f * abs(shifted))) * 0.69314718056f));
    return float2(fast::exp(scale * softplus), float(bfloat(tensor_native_sigmoid(float(bfloat(beta))))));
}

// Qwen4 PLE (adapted from Splash 2589261f). One group per stream.
// Keep FP32 rounding between each product and its addition, including
// the RMS epsilon. Contracting these operations changes the gate.
kernel void
tensor_stream_gate_bf16(const device float* queries [[buffer(0)]], const device bfloat* keys [[buffer(1)]],
                        const device bfloat* values [[buffer(2)]], const device float* query_gain [[buffer(3)]],
                        const device float* key_gain [[buffer(4)]], const device float* conv_gain [[buffer(5)]],
                        device float* gated [[buffer(6)]], device float* normalized [[buffer(7)]],
                        constant uint& width [[buffer(8)]], uint2 group [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]]) {
#pragma clang fp contract(off)
    constexpr uint Threads = 256;
    const uint stream = group.x * width;
    const ulong row = (ulong(group.y) * 4 + group.x) * width;
    const auto v = values + ulong(group.y) * width;
    threadgroup float partial[3][8];
    const auto reduce = [&](float value, uint index) {
        const float sum = simd_sum(value);
        if (lane == 0) {
            partial[index][sg] = sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total = 0.f;
        for (uint i = 0; i < 8; ++i) {
            total += partial[index][i];
        }
        return total;
    };
    float q2 = 0.f, k2 = 0.f, v2 = 0.f;
    for (uint d = tid; d < width; d += Threads) {
        const float q = queries[row + d], k = float(keys[row + d]), value = float(v[d]);
        const float q_square = q * q;
        const float k_square = k * k;
        const float v_square = value * value;
        q2 += q_square;
        k2 += k_square;
        v2 += v_square;
    }
    const float q_mean_square = reduce(q2, 0) / width;
    const float k_mean_square = reduce(k2, 1) / width;
    const float qr = rsqrt(q_mean_square + 1e-6f);
    const float kr = rsqrt(k_mean_square + 1e-6f);
    float dots = 0.f;
    for (uint d = tid; d < width; d += Threads) {
        const float k = float(keys[row + d]) * kr * key_gain[stream + d];
        const float q = queries[row + d] * qr * query_gain[stream + d];
        const float product = k * q;
        dots += product;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float score = reduce(dots, 0) / sqrt(float(width));
    const float logit = sign(score) * sqrt(max(abs(score), 1e-6f));
    const float gate = tensor_native_sigmoid(logit);
    const float gated_mean_square = gate * gate * reduce(v2, 2) / width;
    const float inverse = rsqrt(gated_mean_square + 1e-6f);
    for (uint d = tid; d < width; d += Threads) {
        const float value = float(v[d]) * gate;
        gated[row + d] = value;
        normalized[row + d] = float(bfloat(value * inverse * conv_gain[stream + d]));
    }
}

// Each row sees the same three dilated taps as the scalar ring update.
kernel void tensor_stream_conv_inject(device float* residual [[buffer(0)]], const device float* gated [[buffer(1)]],
                                      const device float* normalized [[buffer(2)]], const device uchar* w [[buffer(3)]],
                                      const device float* history [[buffer(4)]],
                                      const device uint& position [[buffer(5)]], const device uint4* tree [[buffer(6)]],
                                      constant uint& branched [[buffer(7)]], uint2 i [[thread_position_in_grid]]) {
    const ulong offset = ulong(i.y) * 8192 + i.x;
    const uint depth = branched ? tree[i.y].z : i.y;
    const uint slot = (position + depth) % 9;
    float sum = 0.f;
    for (uint tap = 0; tap < 3; ++tap) {
        const uint age = 9 - tap * 3;
        uint row = i.y;
        if (depth >= age) {
            if (branched) {
                for (uint j = 0; j < age; ++j) {
                    row = tree[row].y;
                }
            } else {
                row -= age;
            }
        }
        const float past =
            depth >= age ? normalized[ulong(row) * 8192 + i.x] : history[((slot + tap * 3) % 9) * 8192 + i.x];
        sum += tensor_native_bf16(w, 4 * i.x + tap) * past;
    }
    const float x = sum + tensor_native_bf16(w, 4 * i.x + 3) * normalized[offset];
    residual[offset] += gated[offset] + x / (1.f + fast::exp2(-1.44269504089f * x));
}

// Splash runtime/metal/kernels/prefill/gdn.metal, adapted to Metal Tensor's
// interleaved QKV and banked FP32 persistent state. See kernels/NOTICE.Splash.md.
#pragma clang fp reassociate(on) contract(fast)
// One threadgroup carries 16 rows of a value head's
// 128 x 128 recurrent state through the whole chunk in fp32, token by token:
// S = d S; m = S k; S += k (v - m) beta; o = S q. State is the stored
// element: float, or bfloat, widened as it is loaded and rounded to nearest
// even as it is stored at the chunk's end. A lane owns sixteen key
// columns of one row, so eight lanes share a row and each key-dimension dot
// product costs three shuffle steps; a simdgroup covers four rows. Blocks of
// 16 tokens of q and k (widened to fp32), v, decay and beta are
// staged in threadgroup memory while the following block is prefetched into
// registers, so the dependent per-token chain reads only threadgroup memory.
// The math is the decode recurrence; only the summation order of the dot
// products differs from its per-lane form.
template <uint KeyHeads, uint ValueHeads, uint HeadDim, class State>
inline void
tensor_tiled_gdn_scan(device const bfloat* qkv, device const float2* coefficients, device const State* state_in,
                      device State* state_out, device bfloat* output, uint tokens, threadgroup bfloat* keys,
                      threadgroup bfloat* queries, threadgroup bfloat* values, threadgroup float* gates, uint group,
                      uint thread_index, uint lane, uint simd_group, device atomic_uint* status) {
    // This recurrence is compiled separately in the reference runtime, with
    // Metal's default reassociation/contraction. Do not inherit matvec.metal's
    // ordered projection policy at this translation-unit inclusion boundary.
#pragma clang fp reassociate(on) contract(fast)
    constexpr uint Columns = 16;
    constexpr uint LanesPerRow = HeadDim / Columns;
    constexpr uint Rows = 16;
    constexpr uint Threads = 128;
    constexpr uint Block = 16;
    constexpr uint HeadsPerKey = ValueHeads / KeyHeads;
    constexpr uint GroupsPerHead = HeadDim / Rows;
    static_assert(Rows == (Threads / 32) * (32 / LanesPerRow), "the simdgroups of a threadgroup cover its state rows");
    static_assert(Block * HeadDim == Threads * 16, "every thread stages sixteen keys and sixteen queries");
    static_assert(Block * Rows == 32 * 8, "the first simdgroup stages the value block");

    const uint value_head = group / GroupsPerHead;
    const uint key_head = value_head / HeadsPerKey;
    const uint row_base = (group % GroupsPerHead) * Rows;
    const uint row = simd_group * (32 / LanesPerRow) + lane / LanesPerRow;
    const uint column = (lane % LanesPerRow) * Columns;
    const ulong state_base = (ulong(value_head) * HeadDim + row_base + row) * HeadDim + column;

    float4 state[Columns / 4];
    for (uint c = 0; c < Columns / 4; ++c) {
        state[c] = float4(reinterpret_cast<device const vec<State, 4>*>(state_in + state_base)[c]);
    }

    bfloat4 key_fetch[2][2] = {}, query_fetch[2][2] = {}, value_fetch[2] = {};
    float decay_fetch = 0.0f, beta_fetch = 0.0f;
    // Registers for tokens at or past `tokens` keep their previous values and
    // are staged as they are: the compute loop stops at the chunk's token
    // count, so those slots are never read, and zeroing them would only add
    // instructions to the per-token chain.
    auto fetch = [&](uint start) {
        for (uint n = 0; n < 2; ++n) {
            const uint element = (n * Threads + thread_index) * 8;
            const uint token = start + element / HeadDim;
            if (token < tokens) {
                const ulong base =
                    ulong(token) * (2 * KeyHeads + ValueHeads) * HeadDim + key_head * HeadDim + element % HeadDim;
                for (uint h = 0; h < 2; ++h) {
                    key_fetch[n][h] = reinterpret_cast<device const bfloat4*>(qkv + base + KeyHeads * HeadDim)[h];
                    query_fetch[n][h] = reinterpret_cast<device const bfloat4*>(qkv + base)[h];
                }
            }
        }
        if (thread_index < 32) {
            const uint element = thread_index * 8;
            const uint token = start + element / Rows;
            if (token < tokens) {
                const ulong base = ulong(token) * (2 * KeyHeads + ValueHeads) * HeadDim +
                                   (2 * KeyHeads + value_head) * HeadDim + row_base + element % Rows;
                for (uint h = 0; h < 2; ++h) {
                    value_fetch[h] = reinterpret_cast<device const bfloat4*>(qkv + base)[h];
                }
            }
        }
        if (thread_index < Block && start + thread_index < tokens) {
            const uint gate = (start + thread_index) * ValueHeads + value_head;
            decay_fetch = coefficients[gate].x;
            beta_fetch = coefficients[gate].y;
        }
    };
    auto stage = [&]() {
        for (uint n = 0; n < 2; ++n) {
            const uint element = (n * Threads + thread_index) * 8;
            for (uint h = 0; h < 2; ++h) {
                reinterpret_cast<threadgroup bfloat4*>(keys + element)[h] = key_fetch[n][h];
                reinterpret_cast<threadgroup bfloat4*>(queries + element)[h] = query_fetch[n][h];
            }
        }
        if (thread_index < 32) {
            for (uint h = 0; h < 2; ++h) {
                reinterpret_cast<threadgroup bfloat4*>(values + thread_index * 8)[h] = value_fetch[h];
            }
        }
        if (thread_index < Block) {
            gates[thread_index] = decay_fetch;
            gates[Block + thread_index] = beta_fetch;
        }
    };

    fetch(0);
    stage();
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint start = 0; start < tokens; start += Block) {
        const bool more = start + Block < tokens;
        if (more) {
            fetch(start + Block);
        }
        const uint count = min(Block, tokens - start);
        for (uint t = 0; t < count; ++t) {
            const float d = gates[t], b = gates[Block + t];
            const threadgroup bfloat4* key = reinterpret_cast<const threadgroup bfloat4*>(keys + t * HeadDim + column);
            const threadgroup bfloat4* query =
                reinterpret_cast<const threadgroup bfloat4*>(queries + t * HeadDim + column);
            float4 kv[Columns / 4];
            float4 partial = 0.0f;
            for (uint c = 0; c < Columns / 4; ++c) {
                kv[c] = float4(key[c]);
                state[c] *= d;
                partial = fma(state[c], kv[c], partial);
            }
            float memory = (partial.x + partial.y) + (partial.z + partial.w);
            for (uint s = 1; s < LanesPerRow; s <<= 1) {
                memory += simd_shuffle_xor(memory, s);
            }
            const float delta = (float(values[t * Rows + row]) - memory) * b;
            partial = 0.0f;
            for (uint c = 0; c < Columns / 4; ++c) {
                state[c] = fma(kv[c], delta, state[c]);
                partial = fma(state[c], float4(query[c]), partial);
            }
            float result = (partial.x + partial.y) + (partial.z + partial.w);
            for (uint s = 1; s < LanesPerRow; s <<= 1) {
                result += simd_shuffle_xor(result, s);
            }
            if (lane % LanesPerRow == 0) {
                output[(ulong(start + t) * ValueHeads + value_head) * HeadDim + row_base + row] = bfloat(result);
            }
        }
        if (more) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            stage();
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    for (uint c = 0; c < Columns / 4; ++c) {
        if (!all(isfinite(state[c]))) {
            atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
        }
        reinterpret_cast<device vec<State, 4>*>(state_out + state_base)[c] = vec<State, 4>(state[c]);
    }
}


kernel void
tensor_tiled_gdn_prefill_scan(const device bfloat* qkv [[buffer(0)]], const device float2* gates [[buffer(1)]],
                              device float* banks [[buffer(2)]], const device uint* active [[buffer(3)]],
                              device bfloat* output [[buffer(4)]], device atomic_uint* status [[buffer(5)]],
                              const device bfloat* projected [[buffer(6)]], device float* history [[buffer(7)]],
                              constant uint2& p [[buffer(8)]], uint group [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint heads = 32, width = 128, state_rows = 16;
    const uint head = group / (width / state_rows);
    auto state = banks + ulong(active[head]) * heads * width * width;
    // Prepare has already read the old convolution history. Each lane here
    // publishes another channel, independently of the recurrent scan.
    if (tid < 32) {
        const uint channel = group * 32 + tid;
        for (uint tap = 0; tap < 3; ++tap) {
            const uint pos = p.x + tap;
            history[channel * 3 + tap] =
                pos < 3 ? history[channel * 3 + pos] : float(projected[ulong(pos - 3) * p.y + channel]);
        }
    }
    alignas(16) threadgroup bfloat keys[16 * width], queries[16 * width], values[16 * state_rows];
    threadgroup float coefficients[32];
    tensor_tiled_gdn_scan<16, heads, width>(
        qkv, gates, state, state, output, p.x, keys, queries, values, coefficients, group, tid, lane, sg, status);
}

kernel void
tensor_tiled_gdn_prefill_prepare(const device bfloat* projected [[buffer(0)]],
                                 const device float* history [[buffer(1)]],
                                 const device uchar* convolution [[buffer(2)]], const device uchar* dt [[buffer(3)]],
                                 const device float* decay [[buffer(4)]], device bfloat* qkv [[buffer(5)]],
                                 device float2* gates [[buffer(6)]], constant uint& stride [[buffer(7)]],
                                 uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint keys = 2048, channels = 8192;
    const uint row = group.y, query = group.x * 128 + tid;
    const auto conv = [&](uint channel) {
        float value = 0.f;
        for (uint tap = 0; tap < 4; ++tap) {
            const uint source = row + tap;
            const float x = source < 3 ? float(bfloat(history[channel * 3 + source]))
                                       : float(projected[ulong(source - 3) * stride + channel]);
            value += x * tensor_native_bf16(convolution, channel * 4 + tap);
        }
        return tensor_native_silu_bf16(value);
    };
    const float q = conv(query), k = conv(keys + query);
    threadgroup float partial[8];
    const float qq = simd_sum(q * q), kk = simd_sum(k * k);
    if (lane == 0) {
        partial[sg] = qq;
        partial[4 + sg] = kk;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        partial[0] = rsqrt((partial[0] + partial[1] + partial[2] + partial[3]) / 128.f + 1e-6f);
        partial[4] = rsqrt((partial[4] + partial[5] + partial[6] + partial[7]) / 128.f + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto out = qkv + ulong(row) * channels;
    out[query] = bfloat(float(bfloat(q * partial[0])) * 0.0078125f);
    out[keys + query] = bfloat(float(bfloat(k * partial[4])) * 0.08838834765f);
    const uint value = 2 * keys + group.x * 256 + tid;
    out[value] = bfloat(conv(value));
    out[value + 128] = bfloat(conv(value + 128));
    if (tid < 2) {
        const uint head = 2 * group.x + tid;
        const auto x = projected + ulong(row) * stride + 12288;
        gates[ulong(row) * 32 + head] =
            tensor_native_gates(float(x[head + 32]), float(x[head]), tensor_native_bf16(dt, head), decay[head]);
    }
}

kernel void
tensor_tiled_gdn_prefill_gate(const device bfloat* recurrent [[buffer(0)]],
                              const device bfloat* projected [[buffer(1)]], const device uchar* gain [[buffer(2)]],
                              device bfloat* hidden [[buffer(3)]], constant uint& stride [[buffer(4)]],
                              uint2 group [[threadgroup_position_in_grid]], uint d [[thread_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    const ulong out = ulong(group.y) * 4096 + group.x * 128 + d;
    const float value = float(recurrent[out]);
    const float sum = simd_sum(value * value);
    threadgroup float partial[4];
    if (!lane) {
        partial[sg] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!d) {
        partial[0] = rsqrt((partial[0] + partial[1] + partial[2] + partial[3]) / 128.f + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float normalized = float(bfloat(value * partial[0] * tensor_native_bf16(gain, d)));
    const float z = float(projected[ulong(group.y) * stride + 8192 + group.x * 128 + d]);
    hidden[out] = bfloat(normalized * tensor_native_sigmoid(z));
}

kernel void tensor_topk_selected_softmax_gate_fp32(
    const device float* scores [[buffer(0)]], const device bfloat* input [[buffer(1)]],
    const device float* shared_gate [[buffer(2)]], device uint* ids [[buffer(3)]], device float* weights [[buffer(4)]],
    device float* scalar_gate [[buffer(5)]], constant uint3& p [[buffer(6)]], uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
#pragma clang fp contract(fast) reassociate(on)
    threadgroup float partials[8], row_scores[256], ordered[8];
    row_scores[tid] = scores[ulong(row) * p.x + tid];
    float scalar = 0.f;
    for (uint d = tid; d < p.z; d += 256) {
        scalar += float(input[ulong(row) * p.z + d]) * shared_gate[d];
    }
    scalar = simd_sum(scalar);
    if (!lane) {
        partials[sg] = scalar;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg) {
        return;
    }
    if (!lane) {
        float total = 0.f;
        for (uint i = 0; i < 8; ++i) {
            total += partials[i];
        }
        scalar_gate[row] = total;
    }
    float candidates[8];
    for (uint i = 0; i < 8; ++i) {
        candidates[i] = row_scores[i * 32 + lane];
    }
    for (uint slot = 0; slot < p.y; ++slot) {
        float best = -INFINITY;
        uint index = 0;
        for (uint i = 0; i < 8; ++i) {
            if (candidates[i] > best) {
                best = candidates[i];
                index = i;
            }
        }
        const float maximum = simd_max(best);
        const uint candidate = best == maximum ? lane + 32 * index : UINT_MAX;
        const uint winner = simd_min(candidate);
        if (candidate == winner) {
            candidates[index] = -INFINITY;
        }
        if (!lane) {
            ids[ulong(row) * p.y + slot] = winner;
            ordered[slot] = maximum;
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint rank = lane; rank < p.y; rank += 32) {
        float denominator = 0.f;
        for (uint other = 0; other < p.y; ++other) {
            denominator += fast::exp2((ordered[other] - ordered[0]) * 1.44269504089f);
        }
        weights[ulong(row) * p.y + rank] = fast::exp2((ordered[rank] - ordered[0]) * 1.44269504089f) / denominator;
    }
}

// Keep output HC in the native math unit for rsqrt. Fix the square and
// partial sums in order so a BF16 midpoint rounds identically at every width.
kernel void
tensor_stream_norm_2048(const device float* input [[buffer(0)]], const device uchar* gain [[buffer(1)]],
                        device float* output [[buffer(2)]], device bfloat* packed [[buffer(3)]],
                        constant uint3& p [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
#pragma clang fp reassociate(off) contract(off)
    threadgroup float partial[8];
    const ulong base = (ulong(group.y) * p.x + group.x) * p.y;
    float squares = 0.f;
    for (uint d = tid; d < 2048; d += 256) {
        const float x = input[base + d];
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
    const float mean = total / 2048.f + 1e-6f;
    const float inverse = rsqrt(mean);
    for (uint d = tid; d < 2048; d += 256) {
        const float x = input[base + d];
        const float scale = 1.f + tensor_native_bf16(gain, group.x * p.y + d);
        const float normalized = (x * inverse) * scale;
        packed[base + d] = bfloat(normalized);
        output[base + d] = normalized;
    }
}
