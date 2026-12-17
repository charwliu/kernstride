/** @file
 * @brief GDN稳定门控与衰减；整数F32分步运算、GPU范围归约exp及固定atanh多项式。 */
/** @brief 主机与设备共享的32字节门控参数。 */
struct GdnGateParams {
    uint tokens;      ///< 词元数。
    uint heads;       ///< 值头数。
    uint reserved[6]; ///< 固定零。
};
/** @brief 以固定的 1/(1,3,...,17) F32 系数执行剩余 Horner 步。 */
template <uint K>
inline uint gate_log_horner(uint z, uint p, thread bool& valid) {
    constexpr uint coefficients[] = {0x3f800000u,
                                     0x3eaaaaabu,
                                     0x3e4ccccdu,
                                     0x3e124925u,
                                     0x3de38e39u,
                                     0x3dba2e8cu,
                                     0x3d9d89d9u,
                                     0x3d888889u,
                                     0x3d70f0f1u};
    static_assert(K < sizeof(coefficients) / sizeof(coefficients[0]), "GDN log1p coefficient");
    p = attention_fma(z, p, coefficients[K], valid);
    if constexpr (K > 0) {
        return gate_log_horner<K - 1>(z, p, valid);
    }
    return p;
}
/** @brief 在e接近[0,1]时计算log1p(e)，小量直接保留原始位。
 * @param e 范围归约exp的非负结果。 @param valid 有限性状态。 @return F32 log1p位。
 * @details t=e/(2+e)，按Horner/FMA计算2*t*(1+t²/3+...+t^18/19)。
 * e<=2^-24直接返回e，避免次正规值在t=e/2阶段丢失。 */
uint gate_log1p(uint e, thread bool& valid) {
    if (e <= 0x33800000u) {
        return e;
    }
    const uint denominator = rms_add(0x40000000u, e, valid);
    const uint t = activation_divide(e, denominator), z = rms_multiply(t, t, valid);
    const uint p = gate_log_horner<8>(z, 0x3d579436u, valid); // 1/19
    return rms_multiply(rms_multiply(0x40000000u, t, valid), p, valid);
}
/** @brief 每线程处理一个词元/头门控，bias和A按head复用。
 * @param alpha 原始alpha。 @param logits 原始beta分数。 @param bias 每头偏置。
 * @param a GGUF已存的有限负A，不再取指数。 @param log_decay 独立对数衰减。
 * @param beta 独立更新率。 @param decay 独立衰减。 @param status 位1数值错误、位2非法A域。
 * @param p 已验证形状。 @param index 词元/头连续索引。 */
kernel void engine_gdn_gates_range_exp_atanh19_msl400_v1(
    const device uint* alpha [[buffer(0)]], const device uint* logits [[buffer(1)]],
    const device uint* bias [[buffer(2)]], const device uint* a [[buffer(3)]], device uint* log_decay [[buffer(4)]],
    device uint* beta [[buffer(5)]], device uint* decay [[buffer(6)]], device atomic_uint* status [[buffer(7)]],
    constant GdnGateParams& p [[buffer(8)]], uint index [[thread_position_in_grid]]) {
    if (index >= p.tokens * p.heads) {
        return;
    }
    const uint head = index % p.heads;
    if (!rms_finite(alpha[index]) || !rms_finite(logits[index]) || !rms_finite(bias[head]) || !rms_finite(a[head])) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
        return;
    }
    if (!attention_less(a[head], 0)) {
        atomic_fetch_or_explicit(status, 2u, memory_order_relaxed);
        return;
    }
    bool valid = true;
    const uint x = rms_add(alpha[index], bias[head], valid);
    if (!valid) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
        return;
    }
    const uint e = attention_checked(attention_exp((x & 0x7fffffffu) | 0x80000000u), valid);
    const uint softplus = rms_add(x >> 31 ? 0u : x, gate_log1p(e, valid), valid);
    const uint log = rms_multiply(a[head], softplus, valid);
    if (!valid) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
        return;
    }
    const uint b = logits[index], be = attention_checked(attention_exp((b & 0x7fffffffu) | 0x80000000u), valid);
    if (!valid) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
        return;
    }
    const uint gate = activation_divide(b >> 31 ? be : 0x3f800000u, rms_add(0x3f800000u, be, valid));
    const uint d = valid ? attention_exp(log) : 0;
    valid = valid && rms_finite(gate) && rms_finite(d) && !attention_less(0, log) && !attention_less(gate, 0) &&
            !attention_less(0x3f800000u, gate) && !attention_less(d, 0) && !attention_less(0x3f800000u, d);
    log_decay[index] = log;
    beta[index] = gate;
    decay[index] = d;
    if (!valid) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
    }
}
