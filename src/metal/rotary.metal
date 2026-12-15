/** @file
 * @brief 常驻半区配对RoPE，使用已上传系数及整数模拟的分步F32乘加。
 * @details 在rms_norm.metal之后包含；不调用GPU三角函数或原生FP64。
 */
/** @brief 固定32字节相位表索引和向量布局，与主机保持一致。 */
struct RotaryParams {
    uint count;       ///< 输入元素数。
    uint head_dim;    ///< 每头宽度。
    uint rotary;      ///< 正偶数旋转宽度。
    uint offset;      ///< 当前相位表行首元素。
    uint reserved[4]; ///< 固定零。
};
static_assert(sizeof(RotaryParams) == 32, "Rotary parameter ABI");
/** @brief 每线程输出一个元素；输入和完整相位表均只读。
 * @param input F32位。 @param phases 按位置排列的cos半区和sin半区。
 * @param output 独立输出。 @param status 非有限结果标记。 @param p 固定参数。
 * @param i 线程对应的元素。
 */
kernel void
engine_rope_half_split_f32_ieee_msl400_v1(const device uint* input [[buffer(0)]],
                                          const device uint* phases [[buffer(1)]], device uint* output [[buffer(2)]],
                                          device atomic_uint* status [[buffer(3)]],
                                          constant RotaryParams& p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.count) {
        return;
    }
    uint channel = i % p.head_dim;
    bool valid = rms_finite(input[i]);
    uint result = input[i];
    if (channel < p.rotary) {
        uint half_width = p.rotary / 2;
        uint pair = channel % half_width;
        uint a = i - channel + pair, b = a + half_width;
        uint cosine = phases[p.offset + pair], sine = phases[p.offset + half_width + pair];
        uint left = channel < half_width ? input[a] : input[b];
        uint right = channel < half_width ? input[b] ^ 0x80000000u : input[a];
        uint first = rms_multiply(left, cosine, valid);
        uint second = rms_multiply(right, sine, valid);
        result = rms_add(first, second, valid);
    }
    if (!valid) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
        return;
    }
    output[i] = result;
}

/** @brief 整数F32融合乘加，定义位于后续包含的fma.metal。
 * @param a 左乘数位。 @param b 右乘数位。 @param c 加数位。 @return 一次舍入结果位。 */
uint fused_f32_bits(uint a, uint b, uint c);
/** @brief Qwen ARM旋转顺序，乘法单独舍入，再调用整数FMA；不生成相位。
 * @param input 只读输入位。 @param phases 按位置的cos/sin表。 @param output 独立输出位。
 * @param status 非有限结果标记。 @param p 布局。 @param i 元素索引。 */
kernel void
engine_rope_half_split_arm_fma_msl400_v1(const device uint* input [[buffer(0)]],
                                         const device uint* phases [[buffer(1)]], device uint* output [[buffer(2)]],
                                         device atomic_uint* status [[buffer(3)]],
                                         constant RotaryParams& p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.count) {
        return;
    }
    uint channel = i % p.head_dim, result = input[i];
    bool valid = rms_finite(result);
    if (channel < p.rotary) {
        uint half_width = p.rotary / 2, pair = channel % half_width;
        uint a = input[i - channel + pair], b = input[i - channel + pair + half_width];
        uint cosine = phases[p.offset + pair], sine = phases[p.offset + half_width + pair];
        valid = valid && rms_finite(a) && rms_finite(b) && rms_finite(cosine) && rms_finite(sine);
        uint product = valid ? rms_multiply(b, channel < half_width ? sine : cosine, valid) : 0;
        if (valid) {
            result = fused_f32_bits(
                a, channel < half_width ? cosine : sine, channel < half_width ? product ^ 0x80000000u : product);
            valid = rms_finite(result);
        }
    }
    if (!valid) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
        return;
    }
    output[i] = result;
}
