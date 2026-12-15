/** @file
 * @brief 有限F32融合乘加：有界原生F32和整数回退，均保持单次最近偶数舍入。
 * @details 在rms_norm.metal之后包含。ulong为64位整数，不执行原生FP64。
 */
/** @brief 有限F32融合乘加，允许乘积单独溢出而最终结果有限。
 * @param a 左乘数位。 @param b 右乘数位。 @param c 加数位。 @return 一次舍入的F32位。
 * @details 48位乘积和24位加数在61位有效区间内对齐；舍弃部分合并粘滞位。
 * 大幅抵消只发生在相近指数，因而该区间完整保留抵消所需的全部位。
 * 非零正常输入的有界域使用原生F32 FMA，格点证明排除次正规取消及溢出；其余仍走原整数实现。
 */
uint fused_f32_bits(uint a, uint b, uint c) {
    const uint product_sign = (a ^ b) & 0x80000000u;
    if (!(a & 0x7fffffffu) || !(b & 0x7fffffffu)) {
        return (c & 0x7fffffffu) ? c : (product_sign & c);
    }
    if (!(c & 0x7fffffffu)) {
        return activation_multiply(a, b);
    }
    // 三个非零正常数；乘积精确格点2^(ea+eb-300)，加数格点2^(ec-150)。
    // 指数和至少174且ec至少24，使非零取消结果不小于2^-126；因此不会被F32 FTZ改变。
    // 指数和至多378且ec至多252，使乘积与加数绝对值各小于2^126，和不溢出。
    const uint ea = (a >> 23) & 255u, eb = (b >> 23) & 255u, ec = (c >> 23) & 255u;
    const uint sum = ea + eb;
    if (ea > 0 && ea < 255 && eb > 0 && eb < 255 && sum >= 174 && sum <= 378 && ec >= 24 && ec <= 252) {
        return as_type<uint>(fma(as_type<float>(a), as_type<float>(b), as_type<float>(c)));
    }
    const int2 x = activation_significand(a), y = activation_significand(b), z = activation_significand(c);
    const ulong product = ulong(uint(x.x)) * uint(y.x);
    const int product_exponent = x.y + y.y - 46;
    const int addend_exponent = z.y - 23;
    const int high = max(product_exponent + int(63u - clz(product)), z.y);
    const int unit_exponent = high - 60;
    const int product_shift = product_exponent - unit_exponent;
    const int addend_shift = addend_exponent - unit_exponent;
    const ulong left =
        product_shift >= 0 ? product << uint(product_shift) : rms_shift_jam(product, uint(-product_shift));
    const ulong right = addend_shift >= 0 ? ulong(uint(z.x)) << uint(addend_shift)
                                          : rms_shift_jam(ulong(uint(z.x)), uint(-addend_shift));
    ulong magnitude;
    uint sign;
    if (product_sign == (c & 0x80000000u)) {
        magnitude = left + right;
        sign = product_sign;
    } else if (left >= right) {
        magnitude = left - right;
        sign = product_sign;
    } else {
        magnitude = right - left;
        sign = c & 0x80000000u;
    }
    if (!magnitude) {
        return 0;
    }
    const uint top = 63u - clz(magnitude);
    const int exponent = unit_exponent + int(top);
    if (exponent < -126) {
        const int shift = -149 - unit_exponent;
        const ulong rounded = shift > 0 ? activation_round_shift(magnitude, uint(shift)) : magnitude << uint(-shift);
        return sign | uint(rounded);
    }
    const ulong rounded = top > 23 ? activation_round_shift(magnitude, top - 23) : magnitude << (23 - top);
    return activation_pack(sign, rounded, exponent);
}
/** @brief 固定32字节融合乘加参数。 */
struct FusedParams {
    uint count;       ///< 元素数。
    uint reserved[7]; ///< 固定零。
};
/** @brief 常驻三输入融合乘加；输入只读，输出独立。
 * @param a 乘数。 @param b 被乘数。 @param c 加数。 @param output 结果位。
 * @param status 非有限标记。 @param p 参数。 @param index 元素号。
 */
kernel void
engine_fma_f32_ieee_msl400_v1(const device uint* a [[buffer(0)]], const device uint* b [[buffer(1)]],
                              const device uint* c [[buffer(2)]], device uint* output [[buffer(3)]],
                              device atomic_uint* status [[buffer(4)]], constant FusedParams& p [[buffer(5)]],
                              uint index [[thread_position_in_grid]]) {
    if (index >= p.count) {
        return;
    }
    const uint x = a[index], y = b[index], z = c[index];
    const bool finite = rms_finite(x) && rms_finite(y) && rms_finite(z);
    const uint result = finite ? fused_f32_bits(x, y, z) : 0;
    output[index] = result;
    if (!finite || !rms_finite(result)) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
    }
}
