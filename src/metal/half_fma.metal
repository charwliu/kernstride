/** @file
 * @brief F16输入转换和单次舍入融合乘加；在reference_math.metal后包含，不执行原生FP64。 */
/** @brief 有限F16位精确扩展到F32位，保留零符号与次正规。
 * @param h 有限binary16位。 @return 精确F32位。 */
uint half_expand_bits(uint h) {
    const uint sign = (h & 0x8000u) << 16, exponent = (h >> 10) & 31u, fraction = h & 1023u;
    if (!exponent) {
        if (!fraction) {
            return sign;
        }
        const uint high = 31u - clz(fraction);
        return sign | ((high + 103u) << 23) | ((fraction << (23u - high)) & 0x7fffffu);
    }
    return sign | ((exponent + 112u) << 23) | (fraction << 13);
}
/** @brief 两个精确项的和先舍入到奇数F32，再一次最近偶数舍入到F16。
 * @param left 精确F16乘积或展开后的F16。 @param right 展开后的F16。
 * @return 原精确和的F16位，包含符号零、次正规及溢出。
 * @details FastTwoSum恢复F32加法的精确残差；中间偶数结果若非精确，则朝残差方向移一ULP。
 * F32的24位与F16的11位之间有足够间隔，奇数舍入避免中点双舍入。
 * 输入及中间值均在2^-48整数格点上，非零不会成为F32次正规。
 * 禁止重排和隐式融合，避免编译器将 low - (sum - high) 化简为零而丢失舍入残差。
 */
template <bool NativeConvert = false>
uint half_round_exact_sum(float left, float right) {
#pragma clang fp reassociate(off) contract(off)
    const float sum = left + right;
    const bool left_larger = (as_type<uint>(left) & 0x7fffffffu) >= (as_type<uint>(right) & 0x7fffffffu);
    const float high = left_larger ? left : right, low = left_larger ? right : left;
    const float removed = sum - high;
    const float error = low - removed;
    const uint residual = as_type<uint>(error);
    uint bits = as_type<uint>(sum);
    if ((residual & 0x7fffffffu) && !(bits & 1u)) {
        bits += ((bits ^ residual) & 0x80000000u) ? 0xffffffffu : 1u;
    }
    if constexpr (NativeConvert) {
        // Only convert where the rounded F16 value is normal and finite.
        constexpr uint smallest_normal = 0x38800000u, largest_normal = 0x477fe000u;
        const uint magnitude = bits & 0x7fffffffu;
        if (magnitude - smallest_normal <= largest_normal - smallest_normal) {
            return uint(as_type<ushort>(half(as_type<float>(bits))));
        }
    }
    return activation_half(bits);
}
// Construct the F32 exponent for normals. Subnormals and zero are integer
// multiples of 2^-24, all represented exactly in F32 before applying the sign.
inline float half_expand_float(uint h) {
    const uint magnitude = h & 0x7fffu, sign = (h & 0x8000u) << 16;
    const uint normal = (magnitude << 13) + 0x38000000u;
    const uint small = as_type<uint>(float(magnitude) * 0x1p-24f);
    return as_type<float>((magnitude >= 0x400u ? normal : small) | sign);
}
/** @brief 三个有限F16的融合结果直接舍入F16。
 * @param a F16位。 @param b F16位。 @param c F16位。 @return 单次舍入F16位。
 * @details 两个F16的乘积至多22位且在F32正常范围，原生F32乘法精确。
 * 随后以精确残差和奇数舍入保持F16单次舍入，不使用F32中间最近偶数结果直接转换。
 */
template <bool NativeConvert = false>
uint half_fused_bits(uint a, uint b, uint c) {
    if constexpr (NativeConvert) {
        const float product = half_expand_float(a) * half_expand_float(b);
        return half_round_exact_sum<true>(product, half_expand_float(c));
    } else {
        const float product = as_type<float>(half_expand_bits(a)) * as_type<float>(half_expand_bits(b));
        return half_round_exact_sum(product, as_type<float>(half_expand_bits(c)));
    }
}
// A normal result with no subnormal operands is insensitive to flushing.
// Recompute zeros, subnormals and overflow in the original bit routine.
inline bool half_native_normal(uint value) {
    const uint exponent = value & 0x7c00u;
    return exponent != 0 && exponent != 0x7c00u;
}
inline bool half_native_operand(uint value) {
    return half_native_normal(value) || !(value & 0x7fffu);
}
inline uint half_fused_native_bits(uint a, uint b, uint c) {
    const half result = fma(as_type<half>(ushort(a)), as_type<half>(ushort(b)), as_type<half>(ushort(c)));
    const uint bits = uint(as_type<ushort>(result));
    if (half_native_normal(bits) && half_native_operand(a) && half_native_operand(b) && half_native_operand(c)) {
        return bits;
    }
    return half_fused_bits(a, b, c);
}
/** @brief 常驻F32输入先各自转换F16，融合结果单次舍入F16再精确扩展F32。
 * @param a 乘数。 @param b 被乘数。 @param c 加数。 @param output 独立F32输出。
 * @param status 输入/转换/结果非有限标记。 @param p 原FMA布局参数。 @param index 元素号。 */
kernel void
engine_fma_f16_single_round_msl400_v1(const device uint* a [[buffer(0)]], const device uint* b [[buffer(1)]],
                                      const device uint* c [[buffer(2)]], device uint* output [[buffer(3)]],
                                      device atomic_uint* status [[buffer(4)]], constant FusedParams& p [[buffer(5)]],
                                      uint index [[thread_position_in_grid]]) {
    if (index >= p.count) {
        return;
    }
    const uint x = a[index], y = b[index], z = c[index];
    bool valid = rms_finite(x) && rms_finite(y) && rms_finite(z);
    const uint h0 = valid ? activation_half(x) : 0, h1 = valid ? activation_half(y) : 0,
               h2 = valid ? activation_half(z) : 0;
    valid = valid && (h0 & 0x7c00u) != 0x7c00u && (h1 & 0x7c00u) != 0x7c00u && (h2 & 0x7c00u) != 0x7c00u;
    const uint h = valid ? half_fused_bits(h0, h1, h2) : 0;
    valid = valid && (h & 0x7c00u) != 0x7c00u;
    output[index] = valid ? half_expand_bits(h) : 0;
    if (!valid) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
    }
}
