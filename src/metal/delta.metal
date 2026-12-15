/** @file
 * @brief 固定128维GDN状态递推；整数IEEE F32与16路FMA树，不使用FP64。
 * @details 在attention.metal之后包含；只读取旧状态，提交由调用方在成功后执行。
 */
/** @brief 固定32字节递推参数，所有元素偏移均经主机U32范围检查。 */
struct DeltaParams {
    uint tokens;      ///< 连续词元数。
    uint key_heads;   ///< Q/K头数。
    uint value_heads; ///< V/状态头数。
    uint reserved[5]; ///< 固定零。
};
/** @brief 对128项执行固定ARM16树的最终归约。
 * @param lanes 16路FMA累加器。 @param valid 有限性状态。 @return F32结果位。
 */
uint delta_reduce(thread uint* lanes, thread bool& valid) {
    for (uint i = 0; i < 4; ++i) {
        lanes[i] = attention_add(
            attention_add(lanes[i], lanes[i + 8], valid), attention_add(lanes[i + 4], lanes[i + 12], valid), valid);
    }
    return attention_add(attention_add(lanes[0], lanes[1], valid), attention_add(lanes[2], lanes[3], valid), valid);
}
/** @brief 一线程维护一个值坐标的128项状态行，按词元顺序递推。
 * @param query Q。 @param key K。 @param value V。 @param decay 已计算衰减。
 * @param beta 更新率。 @param initial 只读初始状态。 @param output 完整词元输出。
 * @param final_state 独立最终状态。 @param status 错误标志。 @param p 固定形状。
 * @param row 值头/值坐标的连续行索引。
 */
kernel void
engine_delta128_fma16_msl400_v1(const device uint* query [[buffer(0)]], const device uint* key [[buffer(1)]],
                                const device uint* value [[buffer(2)]], const device uint* decay [[buffer(3)]],
                                const device uint* beta [[buffer(4)]], const device uint* initial [[buffer(5)]],
                                device uint* output [[buffer(6)]], device uint* final_state [[buffer(7)]],
                                device atomic_uint* status [[buffer(8)]], constant DeltaParams& p [[buffer(9)]],
                                uint row [[thread_position_in_grid]]) {
    if (row >= p.value_heads * 128) {
        return;
    }
    const uint head = row / 128, coordinate = row % 128;
    const uint state_base = row * 128;
    uint state[128];
    bool valid = true;
    for (uint i = 0; i < 128; ++i) {
        state[i] = attention_checked(initial[state_base + i], valid);
    }
    for (uint token = 0; token < p.tokens; ++token) {
        const uint qbase = (token * p.key_heads + head % p.key_heads) * 128;
        const uint vbase = (token * p.value_heads + head) * 128 + coordinate;
        const uint gate = token * p.value_heads + head;
        const uint d = attention_checked(decay[gate], valid), b = attention_checked(beta[gate], valid);
        valid = valid && !attention_less(d, 0) && !attention_less(0x3f800000u, d) && !attention_less(b, 0) &&
                !attention_less(0x3f800000u, b);
        uint prediction[16] = {};
        for (uint i = 0; i < 128; ++i) {
            state[i] = attention_checked(activation_multiply(state[i], d), valid);
            const uint k = attention_checked(key[qbase + i], valid);
            prediction[i % 16] = attention_fma(state[i], k, prediction[i % 16], valid);
        }
        const uint v = attention_checked(value[vbase], valid);
        const uint residual = attention_add(v, delta_reduce(prediction, valid) ^ 0x80000000u, valid);
        const uint update = attention_checked(activation_multiply(residual, b), valid);
        uint projected[16] = {};
        for (uint i = 0; i < 128; ++i) {
            state[i] = attention_fma(key[qbase + i], update, state[i], valid);
            projected[i % 16] = attention_fma(state[i], query[qbase + i], projected[i % 16], valid);
        }
        output[vbase] = attention_checked(activation_multiply(delta_reduce(projected, valid), 0x3db504f3u), valid);
    }
    for (uint i = 0; i < 128; ++i) {
        final_state[state_base + i] = state[i];
    }
    if (!valid) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
    }
}
