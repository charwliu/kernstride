/** @file
 * @brief 以整数执行BF16最近偶数阶段回写，保留符号零和BF16可表示非正规数。
 */
/** @brief 与主机共享的32字节单向量参数。 */
struct Bf16Params {
    uint count;       ///< F32元素数。
    uint reserved[7]; ///< 固定零。
};
/** @brief 受有限性状态保护的最近偶数BF16阶段回写，仍返回F32位。
 * @param bits F32位。 @param valid 有限性状态。 @return 成功时回写位，失败时零。 */
uint bf16_stage_bits(uint bits, thread bool& valid) {
    const uint result = (bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u;
    valid = valid && rms_finite(bits) && rms_finite(result);
    return valid ? result : 0;
}
/** @brief 每线程原地回写独占投影输出；只绑定一个数据参数，避免跨buffer参数别名。
 * @param values 已完成投影的F32位，每线程仅读写自己的元素。
 * @param status 独立BF16错误位，不覆盖投影状态。 @param p 元素数。 @param index 元素号。
 */
kernel void
engine_bf16_round_inplace_rne_f32_msl400_v1(device uint* values [[buffer(0)]], device atomic_uint* status [[buffer(1)]],
                                            constant Bf16Params& p [[buffer(2)]],
                                            uint index [[thread_position_in_grid]]) {
    if (index >= p.count) {
        return;
    }
    bool valid = true;
    values[index] = bf16_stage_bits(values[index], valid);
    if (!valid) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
    }
}

/** @brief 整图回写候选：前序失败时不读取尚未定义的投影输出。
 * @param input 原投影F32位。 @param output 独立BF16载体。 @param status 本阶段有限性。
 * @param p 原32字节ABI。 @param gate 已完成的前序状态。 @param index 元素号。
 */
kernel void
engine_bf16_round_guarded_rne_f32_msl400_v1(const device uint* input [[buffer(0)]], device uint* output [[buffer(1)]],
                                            device atomic_uint* status [[buffer(2)]],
                                            constant Bf16Params& p [[buffer(3)]], const device uint* gate [[buffer(4)]],
                                            uint index [[thread_position_in_grid]]) {
    if (*gate != 0 || index >= p.count) {
        return;
    }
    bool valid = true;
    output[index] = bf16_stage_bits(input[index], valid);
    if (!valid) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
    }
}
