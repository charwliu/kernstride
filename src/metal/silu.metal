/** @file
 * @brief 稳定SiLU独立GPU指数配置；在attention.metal之后包含，不执行原生FP64。
 */
/** @brief 固定32字节SiLU ABI。 */
struct SiluParams {
    uint count;       ///< 非空元素数。
    uint reserved[7]; ///< 固定零。
};
static_assert(sizeof(SiluParams) == 32, "SiLU parameter ABI");
/** @brief 每线程独立计算稳定SiLU，保留有符号零与次正规输出。
 * @param input 有限F32原始位。 @param output 独立输出位。 @param status 非有限标记。
 * @param p 参数。 @param index 元素号。
 */
kernel void
engine_silu_stable_f32_msl400_v1(const device uint* input [[buffer(0)]], device uint* output [[buffer(1)]],
                                 device atomic_uint* status [[buffer(2)]], constant SiluParams& p [[buffer(3)]],
                                 uint index [[thread_position_in_grid]]) {
    if (index >= p.count) {
        return;
    }
    const uint x = input[index];
    bool valid = rms_finite(x);
    uint result = 0;
    if (valid) {
        const uint e = attention_exp((x & 0x7fffffffu) | 0x80000000u);
        const uint denominator = rms_add(0x3f800000u, e, valid);
        const uint numerator = x >> 31 ? e : 0x3f800000u;
        const uint gate = activation_divide(numerator, denominator);
        result = rms_multiply(x, gate, valid);
    }
    output[index] = result;
    if (!valid || !rms_finite(result)) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
    }
}
