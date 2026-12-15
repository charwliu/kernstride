/** @file
 * @brief 固定ARM的32路F16点积归约；依赖half_fma.metal，无原生FP64。 */
/** @brief 固定32字节行点积参数。 */
struct HalfDotParams {
    uint rows;        ///< 行数。
    uint columns;     ///< 行宽。
    uint reserved[6]; ///< 固定零。
};
/** @brief 检查F16位，失败后以零继续并保留错误。
 * @param h 位。 @param valid 累积健康状态。 @return 有限F16位或零。 */
uint half_dot_finite(uint h, thread bool& valid) {
    if ((h & 0x7c00u) == 0x7c00u) {
        valid = false;
        return 0;
    }
    return h;
}
/** @brief F32输入直接舍入F16并验证原值及转换结果。
 * @param x 原始位。 @param valid 累积健康状态。 @return 有限F16位或零。 */
uint half_dot_input(uint x, thread bool& valid) {
    if (!rms_finite(x)) {
        valid = false;
        return 0;
    }
    return half_dot_finite(activation_half(x), valid);
}
/** @brief 半精度独立加法最近偶数舍入。
 * @param a 左F16。 @param b 右F16。 @param valid 累积健康状态。 @return 有限F16位或零。 */
uint half_dot_add(uint a, uint b, thread bool& valid) {
    return half_dot_finite(
        half_round_exact_sum(as_type<float>(half_expand_bits(a)), as_type<float>(half_expand_bits(b))), valid);
}
/** @brief 一线程一行固定32路半精度累加、归约、F32树及F64尾部。
 * @param matrix 行主序矩阵F32位。 @param vector 输入F32位。 @param output 输出F32位。
 * @param status 任意阶段非有限标记。 @param p 参数。 @param row 输出行号。
 * @details 这是正确性参考调度；未声称吞吐调优，输入与输出均在设备缓冲区。
 */
kernel void
engine_dot_f16_arm32_msl400_v1(const device uint* matrix [[buffer(0)]], const device uint* vector [[buffer(1)]],
                               device uint* output [[buffer(2)]], device atomic_uint* status [[buffer(3)]],
                               constant HalfDotParams& p [[buffer(4)]], uint row [[thread_position_in_grid]]) {
    if (row >= p.rows) {
        return;
    }
    bool valid = true;
    uint lanes[32] = {};
    const ulong base = ulong(row) * p.columns;
    const uint full = p.columns - p.columns % 32;
    for (uint i = 0; i < full; i += 32) {
        for (uint j = 0; j < 32; ++j) {
            const uint a = half_dot_input(matrix[base + i + j], valid);
            const uint b = half_dot_input(vector[i + j], valid);
            lanes[j] = half_dot_finite(half_fused_bits(a, b, lanes[j]), valid);
        }
    }
    for (uint j = 0; j < 8; ++j) {
        lanes[j] = half_dot_add(lanes[j], lanes[j + 16], valid);
        lanes[j + 8] = half_dot_add(lanes[j + 8], lanes[j + 24], valid);
        lanes[j] = half_dot_add(lanes[j], lanes[j + 8], valid);
    }
    uint sums[4];
    for (uint j = 0; j < 4; ++j) {
        sums[j] = rms_add(half_expand_bits(lanes[j]), half_expand_bits(lanes[j + 4]), valid);
    }
    const uint left = rms_add(sums[0], sums[1], valid);
    const uint right = rms_add(sums[2], sums[3], valid);
    const uint head = rms_add(left, right, valid);
    ulong sum = reference_from32(head);
    for (uint i = full; i < p.columns; ++i) {
        const uint a = half_expand_bits(half_dot_input(matrix[base + i], valid));
        const uint b = half_expand_bits(half_dot_input(vector[i], valid));
        const uint product = rms_multiply(a, b, valid);
        sum = reference_add64(sum, reference_from32(product));
    }
    const uint result = reference_to32(sum);
    valid = valid && rms_finite(result);
    output[row] = valid ? result : 0;
    if (!valid) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
    }
}
