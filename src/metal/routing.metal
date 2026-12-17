/** @file
 * @brief GPU稳定softmax、确定性top-k和设备权重缩放；在attention.metal之后包含。
 */
/** @brief 与主机一致的32字节参数；路由与缩放分别解释第二/三字段。 */
struct RoutingParams {
    uint count;       ///< 路由专家数或缩放向量宽度。
    uint selected;    ///< 路由top-k或权重总数。
    uint policy;      ///< 路由零原始概率/一归一化，缩放时为权重索引。
    uint reserved[5]; ///< 固定零。
};
static_assert(sizeof(RoutingParams) == 32, "routing parameter ABI");
/** @brief 比较有限F32原始位，正负零相等，不依赖设备次正规数比较行为。
 * @param a 左值。 @param b 右值。 @return 左值严格大于右值。
 */
bool routing_greater(uint a, uint b) {
    if (!(a & 0x7fffffffu) && !(b & 0x7fffffffu)) {
        return false;
    }
    if ((a ^ b) >> 31) {
        return !(a >> 31);
    }
    return a >> 31 ? a < b : a > b;
}
inline void routing_f32(const device uint* logits, device uint* probabilities, device uint* weights, device uint* ids,
                        device atomic_uint* status, constant RoutingParams& p) {
    bool valid = true;
    uint maximum = logits[0];
    for (uint i = 0; i < p.count; ++i) {
        valid = valid && rms_finite(logits[i]);
        if (routing_greater(logits[i], maximum)) {
            maximum = logits[i];
        }
    }
    if (!valid) {
        atomic_store_explicit(status, 1u, memory_order_relaxed);
        return;
    }
    uint values[256];
    bool used[256];
    uint sum = 0;
    for (uint i = 0; i < p.count; ++i) {
        // 两个有限logit之差允许负溢出；此时指数按尾部饱和为零。
        const uint difference = rms_add_bits(logits[i], maximum ^ 0x80000000u);
        values[i] = attention_exp(difference);
        sum = rms_add(sum, values[i], valid);
        used[i] = false;
    }
    for (uint i = 0; i < p.count; ++i) {
        values[i] = activation_divide(values[i], sum);
        probabilities[i] = values[i];
        valid = valid && rms_finite(values[i]);
    }
    uint selected_sum = 0;
    for (uint k = 0; k < p.selected; ++k) {
        uint best = p.count;
        for (uint i = 0; i < p.count; ++i) {
            if (!used[i] && (best == p.count || values[i] > values[best])) {
                best = i;
            }
        }
        used[best] = true;
        ids[k] = best;
        weights[k] = values[best];
        selected_sum = rms_add(selected_sum, values[best], valid);
    }
    if (p.policy) {
        for (uint k = 0; k < p.selected; ++k) {
            weights[k] = activation_divide(weights[k], selected_sum);
            valid = valid && rms_finite(weights[k]);
        }
    }
    if (!valid) {
        atomic_store_explicit(status, 1u, memory_order_relaxed);
    }
}

/** @brief 单线程顺序F32归约及按实际舍入概率选取top-k，平局保持原编号。
 * @param logits 有限F32位。 @param probabilities 完整概率位。 @param weights 选中权重位。
 * @param ids 选中编号。 @param status 数值失败标志。 @param p 参数。
 */
kernel void
engine_routing_f32_msl400_v1(const device uint* logits [[buffer(0)]], device uint* probabilities [[buffer(1)]],
                             device uint* weights [[buffer(2)]], device uint* ids [[buffer(3)]],
                             device atomic_uint* status [[buffer(4)]], constant RoutingParams& p [[buffer(5)]]) {
    routing_f32(logits, probabilities, weights, ids, status, p);
} /** @brief 每元素读取同一设备权重，执行一次最近偶数F32乘法。
   * @param input 专家输出位。 @param weights 权重位。 @param output 独立输出位。
   * @param status 数值失败标志。 @param p 参数。 @param index 元素号。
   */
kernel void
engine_routing_scale_f32_msl400_v1(const device uint* input [[buffer(0)]], const device uint* weights [[buffer(1)]],
                                   device uint* output [[buffer(2)]], device atomic_uint* status [[buffer(3)]],
                                   constant RoutingParams& p [[buffer(4)]], uint index [[thread_position_in_grid]]) {
    if (index >= p.count) {
        return;
    }
    const uint weight = weights[p.policy];
    if (index == 0) {
        for (uint i = 0; i < p.selected; ++i) {
            const uint value = weights[i];
            if (!rms_finite(value) || ((value >> 31) && (value & 0x7fffffffu)) || (value & 0x7fffffffu) > 0x3f800000u) {
                atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
            }
        }
    }
    bool valid = rms_finite(input[index]) && rms_finite(weight) && (!(weight >> 31) || !(weight & 0x7fffffffu)) &&
                 (weight & 0x7fffffffu) <= 0x3f800000u;
    output[index] = rms_multiply(input[index], weight, valid);
    if (!valid || !rms_finite(output[index])) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
    }
}
