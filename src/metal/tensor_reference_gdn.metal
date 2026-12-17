/** @file
 * @brief 参考GDN的原生F32卷积/激活/门控与32路递归，旧整数数学保持。
 * @details 分组顺序参考冻结ggml Metal ssm.metal与gated_delta_net.metal；MIT许可见tensor_reference_routing.metal。
 */
/** @brief 原生参考SiLU或sigmoid，不用软件F64指数表。
 * @param x 原有限F32。 @param sigmoid 是否返回sigmoid。 @return 一次F32除法的结果。 */
float tensor_reference_activation(float x, bool sigmoid) {
    const float denominator = 1.f + fast::exp(-x);
    return sigmoid ? 1.f / denominator : x / denominator;
}
/** @brief 原生非线性单点，不产生主机同步。
 * @param input 输入。 @param output 输出。 @param status 数值错误。 @param p 元素数、操作2/3。
 * @param i 元素索引。 */
kernel void
engine_qwen_reference_activation_msl400_v1(const device float* input [[buffer(0)]], device float* output [[buffer(1)]],
                                           device atomic_uint* status [[buffer(2)]], constant uint* p [[buffer(3)]],
                                           uint i [[thread_position_in_grid]]) {
    if (i >= p[0]) {
        return;
    }
    const float value = tensor_reference_activation(input[i], p[1] == 3);
    output[i] = value;
    if (!tensor_reference_finite(value)) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
    }
}
/** @brief 四项卷积采用参考float4点积并直接SiLU；另写候选历史。
 * @param input 当前混合QKV。 @param weights 四项逐通道权重。 @param initial 只读三项历史。
 * @param output SiLU结果。 @param history 独立候选历史。 @param status 数值错误。
 * @param p 词元/通道。 @param channel 通道索引。 */
kernel void engine_qwen_reference_conv4_silu_msl400_v1(
    const device float* input [[buffer(0)]], const device float* weights [[buffer(1)]],
    const device float* initial [[buffer(2)]], device float* output [[buffer(3)]], device float* history [[buffer(4)]],
    device atomic_uint* status [[buffer(5)]], constant ConvParams& p [[buffer(6)]],
    uint channel [[thread_position_in_grid]]) {
    if (channel >= p.channels) {
        return;
    }
    float h0 = initial[channel * 3], h1 = initial[channel * 3 + 1], h2 = initial[channel * 3 + 2];
    const float4 w = reinterpret_cast<const device float4*>(weights)[channel];
    for (uint token = 0; token < p.tokens; ++token) {
        const uint index = token * p.channels + channel;
        const float x = input[index];
        const float result = tensor_reference_activation(dot(float4(h0, h1, h2, x), w), false);
        output[index] = result;
        if (!tensor_reference_finite(result)) {
            atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
        }
        h0 = h1;
        h1 = h2;
        h2 = x;
    }
    history[channel * 3] = h0;
    history[channel * 3 + 1] = h1;
    history[channel * 3 + 2] = h2;
}
/** @brief 参考F32 softplus、sigmoid与exp门控，负A域错误保持原bit2分类。
 * @param alpha alpha投影。 @param logits beta投影。 @param bias dt偏置。 @param a 已负化A。
 * @param log_decay 对数衰减。 @param beta 更新率。 @param decay F32衰减。
 * @param status bit1非有限、bit2非法A。 @param p 词元/头数。 @param i 词元头索引。 */
template <bool FixedPair>
inline void tensor_reference_gates(const device float* alpha, const device float* logits, const device float* bias,
                                   const device float* a, device float* log_decay, device float* beta,
                                   device float* decay, device atomic_uint* status, constant GdnGateParams& p, uint i) {
    if (i >= p.tokens * p.heads) {
        return;
    }
    const bool paired = FixedPair || p.reserved[0];
    const uint h = i % p.heads;
    if (!tensor_reference_finite(alpha[i]) || !tensor_reference_finite(logits[i]) ||
        !tensor_reference_finite(bias[h]) || !tensor_reference_finite(a[h])) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
        return;
    }
    if (!(a[h] < 0)) {
        atomic_fetch_or_explicit(status, 2u, memory_order_relaxed);
        return;
    }
    const float x = alpha[i] + bias[h];
    const float softplus = x > 20.f ? x : paired ? precise::log(1.f + precise::exp(x)) : fast::log(1.f + fast::exp(x));
    const float log = a[h] * softplus, b = tensor_reference_activation(logits[i], true), d = fast::exp(log);
    log_decay[i] = log;
    beta[i] = b;
    if (paired) {
        const float2 factor = tensor_reference_finite(log) ? tensor_compensated_exp(log) : float2(0.f);
        decay[2 * i] = factor.x;
        decay[2 * i + 1] = factor.y;
    } else {
        decay[i] = d;
    }
    if (!tensor_reference_finite(log) || !tensor_reference_finite(b) || !tensor_reference_finite(d)) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
    }
}

kernel void
engine_gdn_reference_gates_msl400_v1(const device float* alpha [[buffer(0)]], const device float* logits [[buffer(1)]],
                                     const device float* bias [[buffer(2)]], const device float* a [[buffer(3)]],
                                     device float* log_decay [[buffer(4)]], device float* beta [[buffer(5)]],
                                     device float* decay [[buffer(6)]], device atomic_uint* status [[buffer(7)]],
                                     constant GdnGateParams& p [[buffer(8)]], uint i [[thread_position_in_grid]]) {
    tensor_reference_gates<false>(alpha, logits, bias, a, log_decay, beta, decay, status, p, i);
}

kernel void
tensor_gdn_gates_paired_msl400_v1(const device float* alpha [[buffer(0)]], const device float* logits [[buffer(1)]],
                                  const device float* bias [[buffer(2)]], const device float* a [[buffer(3)]],
                                  device float* log_decay [[buffer(4)]], device float* beta [[buffer(5)]],
                                  device float* decay [[buffer(6)]], device atomic_uint* status [[buffer(7)]],
                                  constant GdnGateParams& p [[buffer(8)]], uint i [[thread_position_in_grid]]) {
    tensor_reference_gates<true>(alpha, logits, bias, a, log_decay, beta, decay, status, p, i);
}

/** @brief 128 维状态的一步递推，每 lane 保留四个连续状态分量。 */
struct QwenDeltaStep {
    float output;
    bool valid;
};

template <bool Paired>
inline QwenDeltaStep
tensor_reference_delta_step(thread float (&state)[4], const device float* query, const device float* key,
                            const device float* decay, float beta, float value, uint lane) {
    if constexpr (Paired) {
        float2 factor(0.f);
        if (lane == 0) {
            factor = float2(decay[0], decay[1]);
        }
        factor = float2(simd_broadcast_first(factor.x), simd_broadcast_first(factor.y));
        float2 decayed[4];
        float2 predicted(0.f);
#pragma unroll
        for (uint j = 0; j < 4; ++j) {
            decayed[j] = tensor_compensated_pair_scale(factor, state[j]);
            predicted = tensor_compensated_pair_add(predicted, tensor_compensated_pair_scale(decayed[j], key[j]));
        }
        predicted = tensor_compensated_gdn_pair_reduce(predicted);
        const float2 delta =
            tensor_compensated_pair_scale(tensor_compensated_pair_add(float2(value, 0.f), -predicted), beta);
        float2 projected(0.f);
        bool valid = true;
#pragma unroll
        for (uint j = 0; j < 4; ++j) {
            const float2 next = tensor_compensated_pair_add(decayed[j], tensor_compensated_pair_scale(delta, key[j]));
            projected = tensor_compensated_pair_add(projected, tensor_compensated_pair_scale(next, query[j]));
            state[j] = next.x;
            valid = valid && tensor_reference_finite(state[j]);
        }
        const float result =
            tensor_compensated_pair_scale(tensor_compensated_gdn_pair_reduce(projected), 0x1.6a09e6p-4f).x;
        return {result, valid && tensor_reference_finite(result)};
    } else {
        float predicted = 0;
        for (uint j = 0; j < 4; ++j) {
            state[j] *= decay[0];
            predicted = fma(state[j], key[j], predicted);
        }
        predicted = simd_sum(predicted);
        const float delta = (value - predicted) * beta;
        float projected = 0;
        bool valid = true;
        for (uint j = 0; j < 4; ++j) {
            state[j] = fma(key[j], delta, state[j]);
            projected = fma(state[j], query[j], projected);
            valid = valid && tensor_reference_finite(state[j]);
        }
        const float result = simd_sum(projected) * 0x1.6a09e6p-4f;
        return {result, valid && tensor_reference_finite(result)};
    }
}

/** @brief 每SIMD维护一个128维状态行，每lane连续4项，匹配参考NSG4递归结构。
 * @param query Q。 @param key K。 @param value V。 @param decay 原生exp衰减。 @param beta 更新率。
 * @param initial 只读转置状态。 @param output 本步输出。 @param final_state 另一库候选状态。
 * @param status 数值错误。 @param p 固定单词元GDN参数。 @param group 每组四行。 @param tid 128线程。 */
kernel void
engine_delta128_reference32_msl400_v1(const device float* query [[buffer(0)]], const device float* key [[buffer(1)]],
                                      const device float* value [[buffer(2)]], const device float* decay [[buffer(3)]],
                                      const device float* beta [[buffer(4)]], const device float* initial [[buffer(5)]],
                                      device float* output [[buffer(6)]], device float* final_state [[buffer(7)]],
                                      device atomic_uint* status [[buffer(8)]], constant DeltaParams& p [[buffer(9)]],
                                      uint group [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]]) {
    const uint lane = tid % 32, row = group * 4 + tid / 32, head = row / 128;
    const uint at = row * 128 + lane * 4, qk = (head % p.key_heads) * 128 + lane * 4;
    float state[4];
    for (uint j = 0; j < 4; ++j) {
        state[j] = initial[at + j];
    }
    const auto step =
        tensor_reference_delta_step<false>(state, query + qk, key + qk, decay + head, beta[head], value[row], lane);
    for (uint j = 0; j < 4; ++j) {
        final_state[at + j] = state[j];
    }
    if (lane == 0) {
        output[row] = step.output;
    }
    if (!step.valid) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
    }
}

/** @brief 连续张量图在每个词元之后舍入 F32 状态，失败时计划不会发布状态。 */
template <bool Paired>
kernel void
tensor_delta128_sequence(const device float* query [[buffer(0)]], const device float* key [[buffer(1)]],
                         const device float* value [[buffer(2)]], const device float* decay [[buffer(3)]],
                         const device float* beta [[buffer(4)]], const device float* initial [[buffer(5)]],
                         device float* output [[buffer(6)]], device float* final_state [[buffer(7)]],
                         device atomic_uint* status [[buffer(8)]], constant DeltaParams& p [[buffer(9)]],
                         uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint lane = tid % 32, row = group * 4 + tid / 32, head = row / 128, at = row * 128 + lane * 4;
    float state[4];
    for (uint j = 0; j < 4; ++j) {
        state[j] = initial[at + j];
    }
    for (uint t = 0; t < p.tokens; ++t) {
        const uint qk = (t * p.key_heads + head % p.key_heads) * 128 + lane * 4;
        const uint hv = t * p.value_heads + head;
        const uint v = t * p.value_heads * 128 + row;
        const uint decay_index = Paired ? 2 * hv : hv;
        const auto step = tensor_reference_delta_step<Paired>(
            state, query + qk, key + qk, decay + decay_index, beta[hv], value[v], lane);
        if (lane == 0) {
            output[v] = step.output;
        }
        if (!step.valid) {
            atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
        }
    }
    for (uint j = 0; j < 4; ++j) {
        final_state[at + j] = state[j];
    }
}

template [[host_name("tensor_delta128_reference32_sequence_msl400_v1")]]
kernel void
tensor_delta128_sequence<false>(const device float*, const device float*, const device float*, const device float*,
                                const device float*, const device float*, device float*, device float*,
                                device atomic_uint*, constant DeltaParams&, uint, uint);

template [[host_name("tensor_delta128_reference32_paired_msl400_v1")]]
kernel void tensor_delta128_sequence<true>(const device float*, const device float*, const device float*,
                                           const device float*, const device float*, const device float*, device float*,
                                           device float*, device atomic_uint*, constant DeltaParams&, uint, uint);

/** @brief 保留四项 FMA 的顺序，将每 lane 的连续状态与 Q/K 读写为 float4。 */
kernel void engine_delta128_reference32_vector_msl400_v1(
    const device float4* query [[buffer(0)]], const device float4* key [[buffer(1)]],
    const device float* value [[buffer(2)]], const device float* decay [[buffer(3)]],
    const device float* beta [[buffer(4)]], const device float4* initial [[buffer(5)]],
    device float* output [[buffer(6)]], device float4* final_state [[buffer(7)]],
    device atomic_uint* status [[buffer(8)]], constant DeltaParams& p [[buffer(9)]],
    uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint lane = tid % 32, row = group * 2 + tid / 32, head = row / 128, at = row * 32 + lane;
    const uint qk = (head % p.key_heads) * 32 + lane;
    const float4 k = key[qk], q = query[qk];
    const float4 state = initial[at] * decay[head];
    float predicted = fma(state.x, k.x, 0.f);
    predicted = fma(state.y, k.y, predicted);
    predicted = fma(state.z, k.z, predicted);
    predicted = fma(state.w, k.w, predicted);
    predicted = simd_sum(predicted);
    const float delta = (value[row] - predicted) * beta[head];
    const float4 updated = fma(k, float4(delta), state);
    float projected = fma(updated.x, q.x, 0.f);
    projected = fma(updated.y, q.y, projected);
    projected = fma(updated.z, q.z, projected);
    projected = fma(updated.w, q.w, projected);
    final_state[at] = updated;
    const float result = simd_sum(projected) * 0x1.6a09e6p-4f;
    if (lane == 0) {
        output[row] = result;
    }
    if (any((as_type<uint4>(updated) & 0x7f800000u) == 0x7f800000u) || !tensor_reference_finite(result)) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
    }
}

/** @brief 与参考kernel_swiglu相同的单内核FFN表达式，不物化中间SiLU。 */
inline void tensor_reference_swiglu(const device float* gate_input, const device float* up, device float* output,
                                    device atomic_uint* status, uint i) {
    const float x = gate_input[i];
    const float silu = x / (1.f + exp(-x));
    const float result = silu * up[i];
    output[i] = result;
    if (!tensor_reference_finite(result)) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
    }
}

kernel void
tensor_qwen_swiglu_msl400_v1(const device float* gate_input [[buffer(0)]], const device float* up [[buffer(1)]],
                             device float* output [[buffer(2)]], device atomic_uint* status [[buffer(3)]],
                             constant uint* p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i < p[0]) {
        tensor_reference_swiglu(gate_input, up, output, status, i);
    }
}
