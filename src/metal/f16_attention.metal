/** @file
 * @brief 固定256维、完整历史、真实16位KV的ARM F16注意力，全部运算保留设备端。 */
/** @brief 固定32字节F16注意力ABI。 */
struct F16AttentionParams {
    uint query_heads; ///< 查询头数。
    uint kv_heads;    ///< KV头数。
    uint position;    ///< 当前未提交词元号。
    uint padded;      ///< 历史向上填充到256的长度。
    uint reserved[4]; ///< 固定零。
};
static_assert(sizeof(F16AttentionParams) == 32, "F16 attention ABI");
/** @brief F32位直接转F16，独立检查输入/转换非有限。
 * @param input 原始F32位。 @param output 独立16位存储。 @param status 错误位。
 * @param p 转换元素数。 @param index 元素号。 */
kernel void engine_pack_f16_msl400_v1(const device uint* input [[buffer(0)]], device ushort* output [[buffer(1)]],
                                      device atomic_uint* status [[buffer(2)]], constant FusedParams& p [[buffer(3)]],
                                      uint index [[thread_position_in_grid]]) {
    if (index >= p.count) {
        return;
    }
    bool valid = true;
    output[index] = ushort(half_dot_input(input[index], valid));
    if (!valid) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
    }
}
/** @brief 固定32路F16归约到F32，按CPU顺序逐语句更新健康状态。
 * @param lanes 累加后的32路F16位。 @param valid 累计状态。 @return F32位。 */
uint f16_attention_reduce(thread uint* lanes, thread bool& valid) {
    for (uint j = 0; j < 8; ++j) {
        lanes[j] = half_dot_add(lanes[j], lanes[j + 16], valid);
        lanes[j + 8] = half_dot_add(lanes[j + 8], lanes[j + 24], valid);
        lanes[j] = half_dot_add(lanes[j], lanes[j + 8], valid);
    }
    uint sums[4];
    for (uint j = 0; j < 4; ++j) {
        sums[j] = rms_add(half_expand_bits(lanes[j]), half_expand_bits(lanes[j + 4]), valid);
    }
    const uint a = rms_add(sums[0], sums[1], valid);
    const uint b = rms_add(sums[2], sums[3], valid);
    return rms_add(a, b, valid);
}
/** @brief 一线程一个GQA查询头/历史位置，32路F16点积后乘固定1/16。
 * @param query 当前F16查询。 @param keys 已提交F16键。 @param current 当前未提交键。
 * @param scores 紧凑F32分数。 @param status 错误位。 @param p 参数。 @param index 分数号。 */
template <bool NativeFma = false>
inline void
attention_qk256_f16_body(const device ushort* query, const device ushort* keys, const device ushort* current,
                         device uint* scores, device atomic_uint* status, F16AttentionParams p, uint index) {
    const uint count = p.position + 1;
    if (index >= p.query_heads * count) {
        return;
    }
    const uint head = index / count, t = index % count, kv = head / (p.query_heads / p.kv_heads);
    const ulong kb = (ulong(t) * p.kv_heads + kv) * 256;
    const device ushort* k = t == p.position ? current + kv * 256 : keys + kb;
    uint lanes[32] = {};
    bool valid = true;
    for (uint i = 0; i < 256; i += 32) {
        for (uint j = 0; j < 32; ++j) {
            const uint q = query[head * 256 + i + j], key = k[i + j];
            const uint updated =
                NativeFma ? half_fused_native_bits(q, key, lanes[j]) : half_fused_bits(q, key, lanes[j]);
            lanes[j] = half_dot_finite(updated, valid);
        }
    }
    const uint dot = f16_attention_reduce(lanes, valid);
    const uint score = rms_multiply(dot, as_type<uint>(0.0625f), valid);
    scores[index] = valid ? score : 0;
    if (!valid) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
    }
}
/** @brief 单头最大值、固定向量exp、四项F32相加/F64总和及F16概率转换。
 * @param scores 紧凑F32分数。 @param probabilities 同布局F32概率，保留半精度转换前值。
 * @param rounded 查询头、填充历史的F16概率，屏蔽尾部精确零。 @param status 错误位。
 * @param p 参数。 @param head 查询头号。 */
inline void
attention_softmax_f16_arm_body(const device uint* scores, device uint* probabilities, device ushort* rounded,
                               device atomic_uint* status, F16AttentionParams p, uint head) {
    if (head >= p.query_heads) {
        return;
    }
    const uint count = p.position + 1;
    const ulong base = ulong(head) * count, padded_base = ulong(head) * p.padded;
    bool valid = true;
    uint maximum = attention_checked(scores[base], valid);
    for (uint t = 1; t < count; ++t) {
        const uint x = attention_checked(scores[base + t], valid);
        if (attention_less(maximum, x)) {
            maximum = x;
        }
    }
    ulong sum = 0;
    for (uint t = 0; t < p.padded; t += 4) {
        uint group[4] = {};
        for (uint j = 0; j < 4; ++j) {
            if (t + j < count) {
                const uint delta = rms_add(scores[base + t + j], maximum ^ 0x80000000u, valid);
                group[j] = attention_checked(reference_vector_exp(delta), valid);
                probabilities[base + t + j] = group[j];
            }
        }
        const uint a = rms_add(group[0], group[1], valid);
        const uint b = rms_add(group[2], group[3], valid);
        const uint total = rms_add(a, b, valid);
        sum = reference_add64(sum, reference_from32(total));
    }
    valid = valid && sum != 0 && ((sum >> 52) & 2047ul) != 2047ul;
    const uint inverse = valid ? reference_to32(rms_f64_divide(0x3ff0000000000000ul, sum)) : 0;
    for (uint t = 0; t < p.padded; ++t) {
        uint probability = 0;
        if (t < count) {
            probability = rms_multiply(probabilities[base + t], inverse, valid);
            probabilities[base + t] = valid ? probability : 0;
        }
        rounded[padded_base + t] = ushort(half_dot_input(probability, valid));
    }
    if (!valid) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
    }
}
/** @brief 每线程一个查询头/输出坐标，直接读F16 KV，不转置或下载历史。
 * @param probabilities 填充F16概率。 @param values 已提交F16值。 @param current 当前未提交值。
 * @param output F32结果。 @param status 错误位。 @param p 参数。 @param index 输出号。 */
template <bool TrimPadding = false>
inline void
attention_pv256_f16_body(const device ushort* probabilities, const device ushort* values, const device ushort* current,
                         device uint* output, device atomic_uint* status, F16AttentionParams p, uint index) {
    if (index >= p.query_heads * 256) {
        return;
    }
    const uint head = index / 256, d = index % 256, kv = head / (p.query_heads / p.kv_heads);
    uint lanes[32] = {};
    bool valid = true;
    const uint count = p.position + 1;
    const uint full = TrimPadding ? count & ~31u : p.padded;
    for (uint i = 0; i < full; i += 32) {
        for (uint j = 0; j < 32; ++j) {
            const uint t = i + j;
            const uint v = t < p.position ? uint(values[(ulong(t) * p.kv_heads + kv) * 256 + d])
                                          : (t == p.position ? uint(current[kv * 256 + d]) : 0u);
            lanes[j] = half_dot_finite(half_fused_bits(probabilities[ulong(head) * p.padded + t], v, lanes[j]), valid);
        }
    }
    if constexpr (TrimPadding) {
        for (uint j = 0; j < count - full; ++j) {
            const uint t = full + j;
            const uint v =
                t == p.position ? uint(current[kv * 256 + d]) : uint(values[(ulong(t) * p.kv_heads + kv) * 256 + d]);
            lanes[j] = half_dot_finite(half_fused_bits(probabilities[ulong(head) * p.padded + t], v, lanes[j]), valid);
        }
        // A skipped +0 * +0 may only change a negative-zero accumulator.
        if (count < p.padded) {
            const uint first = p.padded - count >= 32 ? 0 : count % 32;
            for (uint j = first; j < 32; ++j) {
                lanes[j] = lanes[j] == 0x8000u ? 0u : lanes[j];
            }
        }
    }
    const uint result = f16_attention_reduce(lanes, valid);
    output[index] = valid ? result : 0;
    if (!valid) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
    }
}

kernel void
engine_attention_qk256_f16_msl400_v1(const device ushort* query [[buffer(0)]], const device ushort* keys [[buffer(1)]],
                                     const device ushort* current [[buffer(2)]], device uint* scores [[buffer(3)]],
                                     device atomic_uint* status [[buffer(4)]],
                                     constant F16AttentionParams& p [[buffer(5)]],
                                     uint index [[thread_position_in_grid]]) {
    attention_qk256_f16_body(query, keys, current, scores, status, p, index);
}

kernel void
tensor_attention_qk256_f16_msl400_v1(const device ushort* query [[buffer(0)]], const device ushort* keys [[buffer(1)]],
                                     const device ushort* current [[buffer(2)]], device uint* scores [[buffer(3)]],
                                     device atomic_uint* status [[buffer(4)]],
                                     constant F16AttentionParams& p [[buffer(5)]],
                                     uint index [[thread_position_in_grid]]) {
    if (p.padded != 0) {
        attention_qk256_f16_body(query, keys, current, scores, status, p, index);
    }
}

kernel void engine_attention_softmax_f16_arm_msl400_v1(const device uint* scores [[buffer(0)]],
                                                       device uint* probabilities [[buffer(1)]],
                                                       device ushort* rounded [[buffer(2)]],
                                                       device atomic_uint* status [[buffer(3)]],
                                                       constant F16AttentionParams& p [[buffer(4)]],
                                                       uint head [[thread_position_in_grid]]) {
    attention_softmax_f16_arm_body(scores, probabilities, rounded, status, p, head);
}

kernel void tensor_attention_softmax_f16_arm_msl400_v1(const device uint* scores [[buffer(0)]],
                                                       device uint* probabilities [[buffer(1)]],
                                                       device ushort* rounded [[buffer(2)]],
                                                       device atomic_uint* status [[buffer(3)]],
                                                       constant F16AttentionParams& p [[buffer(4)]],
                                                       uint head [[thread_position_in_grid]]) {
    if (p.padded != 0) {
        attention_softmax_f16_arm_body(scores, probabilities, rounded, status, p, head);
    }
}

kernel void
engine_attention_pv256_f16_msl400_v1(const device ushort* probabilities [[buffer(0)]],
                                     const device ushort* values [[buffer(1)]],
                                     const device ushort* current [[buffer(2)]], device uint* output [[buffer(3)]],
                                     device atomic_uint* status [[buffer(4)]],
                                     constant F16AttentionParams& p [[buffer(5)]],
                                     uint index [[thread_position_in_grid]]) {
    attention_pv256_f16_body(probabilities, values, current, output, status, p, index);
}

kernel void
tensor_attention_pv256_f16_msl400_v1(const device ushort* probabilities [[buffer(0)]],
                                     const device ushort* values [[buffer(1)]],
                                     const device ushort* current [[buffer(2)]], device uint* output [[buffer(3)]],
                                     device atomic_uint* status [[buffer(4)]],
                                     constant F16AttentionParams& p [[buffer(5)]],
                                     uint index [[thread_position_in_grid]]) {
    if (p.padded != 0) {
        attention_pv256_f16_body(probabilities, values, current, output, status, p, index);
    }
}

/** @brief 将张量位置转换为原 ARM F16 ABI，越界时所有算术阶段跳过。 */
kernel void tensor_attention_f16_parameters_msl400_v1(const device uint* position [[buffer(0)]],
                                                      device F16AttentionParams* output [[buffer(1)]],
                                                      device atomic_uint* status [[buffer(2)]],
                                                      constant uint4& shape [[buffer(3)]]) {
    const uint at = position[0];
    const bool valid = at < shape.z;
    const uint padded = valid ? (at + 256) / 256 * 256 : 0;
    *output = {shape.x, shape.y, at, padded, {0, 0, 0, 0}};
    if (!valid) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
    }
}
