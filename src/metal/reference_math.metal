/** @file
 * @brief 系统标量表/软件F64、ARM向量SiLU及Q112对照；全部使用整数，无原生FP64。 */
/** @brief 非负Q112定点数，四个小端32位字，容量覆盖范围归约及log指数项。 */
struct ReferenceFixed {
    uint w[4];
};
/** @brief 从低字构造整数位。 @param x 低字。 @return 定点原始整数。 */
ReferenceFixed reference_raw(uint x) {
    ReferenceFixed r = {{x, 0, 0, 0}};
    return r;
}
/** @brief Q112的一。 @return 一。 */
ReferenceFixed reference_one() {
    ReferenceFixed r = {{0, 0, 0, 0x10000u}};
    return r;
}
/** @brief 最近偶数舍入的ln2*2^112；由120位十进制精度独立生成。 @return 常数。 */
ReferenceFixed reference_ln2() {
    ReferenceFixed r = {{0xb39803f3u, 0x79abc9e3u, 0x17f7d1cfu, 0xb172u}};
    return r;
}
/** @brief 比较非负整数。 @param a 左。 @param b 右。 @return -1/0/1。 */
int reference_compare(ReferenceFixed a, ReferenceFixed b) {
    for (int i = 3; i >= 0; --i) {
        if (a.w[i] != b.w[i]) {
            return a.w[i] < b.w[i] ? -1 : 1;
        }
    }
    return 0;
}
/** @brief 零判断。 @param a 数。 @return 是否为零。 */
bool reference_zero(ReferenceFixed a) {
    return !(a.w[0] | a.w[1] | a.w[2] | a.w[3]);
}
/** @brief 无溢出加法。 @param a 左。 @param b 右。 @return 和。 */
ReferenceFixed reference_add(ReferenceFixed a, ReferenceFixed b) {
    ReferenceFixed r;
    ulong c = 0;
    for (uint i = 0; i < 4; ++i) {
        ulong s = ulong(a.w[i]) + b.w[i] + c;
        r.w[i] = uint(s);
        c = s >> 32;
    }
    return r;
}
/** @brief a>=b的精确减法。 @param a 左。 @param b 右。 @return 差。 */
ReferenceFixed reference_sub(ReferenceFixed a, ReferenceFixed b) {
    ReferenceFixed r;
    ulong borrow = 0;
    for (uint i = 0; i < 4; ++i) {
        ulong y = ulong(b.w[i]) + borrow;
        r.w[i] = uint(ulong(a.w[i]) - y);
        borrow = ulong(a.w[i]) < y;
    }
    return r;
}
/** @brief 小整数乘法。 @param a 数。 @param n 小正整数。 @return 积。 */
ReferenceFixed reference_times(ReferenceFixed a, uint n) {
    ReferenceFixed r;
    ulong c = 0;
    for (uint i = 0; i < 4; ++i) {
        ulong p = ulong(a.w[i]) * n + c;
        r.w[i] = uint(p);
        c = p >> 32;
    }
    return r;
}
/** @brief 整数小除法，向零截断。 @param a 非负数。 @param n 小正整数。 @return 商。 */
ReferenceFixed reference_div_small(ReferenceFixed a, uint n) {
    ReferenceFixed r;
    ulong rem = 0;
    for (int i = 3; i >= 0; --i) {
        ulong p = (rem << 32) | a.w[i];
        r.w[i] = uint(p / n);
        rem = p % n;
    }
    return r;
}
/** @brief Q112乘法，完整256位积后截断。 @param a 数。 @param b 数。 @return 积。 */
ReferenceFixed reference_mul(ReferenceFixed a, ReferenceFixed b) {
    uint words[8] = {};
    for (uint i = 0; i < 4; ++i) {
        ulong c = 0;
        for (uint j = 0; j < 4; ++j) {
            ulong p = ulong(a.w[i]) * b.w[j] + words[i + j] + c;
            words[i + j] = uint(p);
            c = p >> 32;
        }
        words[i + 4] = uint(c);
    }
    ReferenceFixed r;
    for (uint i = 0; i < 4; ++i) {
        r.w[i] = (words[i + 3] >> 16) | (words[i + 4] << 16);
    }
    return r;
}
/** @brief 左移一位，不丢弃本算法有效位。 @param a 数。 @return 两倍。 */
ReferenceFixed reference_twice(ReferenceFixed a) {
    ReferenceFixed r;
    uint carry = 0;
    for (uint i = 0; i < 4; ++i) {
        r.w[i] = (a.w[i] << 1) | carry;
        carry = a.w[i] >> 31;
    }
    return r;
}
/** @brief 24位整数有理数向Q112转换。 @param n 分子。 @param d 分母，n<d。 @return 截断商。 */
ReferenceFixed reference_ratio(uint n, uint d) {
    ReferenceFixed q = reference_raw(0);
    ulong rem = n;
    for (uint i = 0; i < 112; ++i) {
        rem <<= 1;
        q = reference_twice(q);
        if (rem >= d) {
            rem -= d;
            q.w[0] |= 1;
        }
    }
    return q;
}
/** @brief 对[1,2)的Q112数求Q112倒数。 @param a 数。 @return 截断倒数。 */
ReferenceFixed reference_inverse(ReferenceFixed a) {
    ReferenceFixed rem = reference_one(), q = reference_raw(0);
    if (reference_compare(a, rem) == 0) {
        return rem;
    }
    for (uint i = 0; i < 112; ++i) {
        rem = reference_twice(rem);
        q = reference_twice(q);
        if (reference_compare(rem, a) >= 0) {
            rem = reference_sub(rem, a);
            q.w[0] |= 1;
        }
    }
    return q;
}
/** @brief 提取整数中的一位。 @param a 数。 @param bit 位号。 @return 位。 */
uint reference_bit(ReferenceFixed a, uint bit) {
    return bit < 128 ? ((a.w[bit / 32] >> (bit % 32)) & 1u) : 0u;
}
/** @brief 检查低于bit的粘滞位。 @param a 数。 @param bit 排他上界。 @return 是否非零。 */
bool reference_sticky(ReferenceFixed a, uint bit) {
    for (uint i = 0; i < 4; ++i) {
        if (bit >= 32 * (i + 1)) {
            if (a.w[i]) {
                return true;
            }
        } else if (bit > 32 * i) {
            if (a.w[i] & ((1u << (bit - 32 * i)) - 1u)) {
                return true;
            }
        }
    }
    return false;
}
/** @brief 向F32进行唯一的最近偶数舍入，保留下溢。 @param a Q112数。 @param scale 额外二进制缩放。 @return F32位。 */
uint reference_float(ReferenceFixed a, int scale) {
    if (reference_zero(a)) {
        return 0;
    }
    uint high = 0;
    for (uint i = 0; i < 4; ++i) {
        if (a.w[i]) {
            high = i * 32 + 31 - clz(a.w[i]);
        }
    }
    int exponent = int(high) - 112 + scale;
    int shift = exponent < -126 ? -37 - scale : int(high) - 23;
    uint q = 0;
    if (shift <= 0) {
        q = a.w[0] << uint(-shift);
    } else if (shift < 128) {
        uint word = uint(shift) / 32, offset = uint(shift) % 32;
        q = a.w[word] >> offset;
        if (offset && word < 3) {
            q |= a.w[word + 1] << (32 - offset);
        }
    }
    if (shift > 0) {
        uint s = uint(shift);
        bool guard = reference_bit(a, s - 1);
        q += uint(guard && (reference_sticky(a, s - 1) || (q & 1)));
    }
    return exponent < -126 ? q : activation_pack(0, ulong(q), exponent);
}
/** @brief 将本函数范围内的正F32精确转换为Q112。 @param bits [2^-26,104)正数。 @return 定点数。 */
ReferenceFixed reference_from_float(uint bits) {
    int2 x = activation_significand(bits);
    uint shift = uint(x.y + 89), word = shift / 32, offset = shift % 32;
    ReferenceFixed r = reference_raw(0);
    ulong v = ulong(uint(x.x)) << offset;
    r.w[word] = uint(v);
    if (word < 3) {
        r.w[word + 1] = uint(v >> 32);
    }
    return r;
}
/** @brief 有限F32标量指数候选；Q112范围归约及36项级数，最终一次F32舍入。
 * @param bits 有限输入。 @return F32位，允许指数溢出为无穷供sigmoid内部饱和使用。 */
uint reference_q112_exp(uint bits) {
    uint magnitude = bits & 0x7fffffffu;
    if (magnitude < 0x32800000u) {
        return 0x3f800000u;
    }
    if (bits >> 31) {
        if (magnitude >= 0x42d00000u) {
            return 0;
        }
    } else if (magnitude >= 0x42b20000u) {
        return 0x7f800000u;
    }
    uint n = uint(as_type<float>(magnitude) * 0x1.715476p+0f);
    ReferenceFixed x = reference_from_float(magnitude), ln2 = reference_ln2(), base = reference_times(ln2, n);
    if (reference_compare(base, x) > 0) {
        --n;
        base = reference_sub(base, ln2);
    }
    ReferenceFixed r = reference_sub(x, base);
    if (reference_compare(r, ln2) >= 0) {
        ++n;
        r = reference_sub(r, ln2);
    }
    ReferenceFixed term = reference_one(), sum = term;
    for (uint k = 1; k <= 36; ++k) {
        term = reference_div_small(reference_mul(term, r), k);
        sum = reference_add(sum, term);
        if (reference_zero(term)) {
            break;
        }
    }
    return reference_float(bits >> 31 ? reference_inverse(sum) : sum, bits >> 31 ? -int(n) : int(n));
}
/** @brief 正有限F32标量对数候选；Q112的48项atanh展开和ln2指数项。
 * @param bits 正有限数。 @return 有限F32位。 */
uint reference_q112_log(uint bits) {
    int2 x = activation_significand(bits);
    ReferenceFixed z = reference_ratio(uint(x.x) - 0x800000u, uint(x.x) + 0x800000u), square = reference_mul(z, z),
                   term = z, sum = z;
    for (uint k = 1; k < 48; ++k) {
        term = reference_mul(term, square);
        sum = reference_add(sum, reference_div_small(term, 2 * k + 1));
        if (reference_zero(term)) {
            break;
        }
    }
    ReferenceFixed residual = reference_twice(sum), base = reference_times(reference_ln2(), uint(abs(x.y)));
    return x.y < 0 ? reference_float(reference_sub(base, residual), 0) | 0x80000000u
                   : reference_float(reference_add(base, residual), 0);
}
#include "../math/reference_tables.hpp"
/** @brief 无符号128位左移。 @param a 数。 @param shift 位数。 @return 移位结果。 */
ReferenceFixed reference_left(ReferenceFixed a, uint shift) {
    ReferenceFixed r = reference_raw(0);
    if (shift >= 128) {
        return r;
    }
    uint word = shift / 32, offset = shift % 32;
    for (uint i = word; i < 4; ++i) {
        r.w[i] = a.w[i - word] << offset;
        if (offset && i > word) {
            r.w[i] |= a.w[i - word - 1] >> (32 - offset);
        }
    }
    return r;
}
/** @brief 无符号128位粘滞右移。 @param a 数。 @param shift 位数。 @return 移位结果。 */
ReferenceFixed reference_right_jam(ReferenceFixed a, uint shift) {
    ReferenceFixed r = reference_raw(0);
    if (shift < 128) {
        uint word = shift / 32, offset = shift % 32;
        for (uint i = 0; i + word < 4; ++i) {
            r.w[i] = a.w[i + word] >> offset;
            if (offset && i + word + 1 < 4) {
                r.w[i] |= a.w[i + word + 1] << (32 - offset);
            }
        }
    }
    if (reference_sticky(a, shift)) {
        r.w[0] |= 1;
    }
    return r;
}
/** @brief 64位数精确放入宽整数。 @param x 位。 @return 宽整数。 */
ReferenceFixed reference_wide(ulong x) {
    ReferenceFixed r = {{uint(x), uint(x >> 32), 0, 0}};
    return r;
}
/** @brief 两个53位有效数的完整106位积。 @param a 左。 @param b 右。 @return 积。 */
ReferenceFixed reference_product53(ulong a, ulong b) {
    ReferenceFixed x = reference_wide(a), y = reference_wide(b), r = reference_raw(0);
    for (uint i = 0; i < 2; ++i) {
        ulong carry = 0;
        for (uint j = 0; j < 2; ++j) {
            ulong p = ulong(x.w[i]) * y.w[j] + r.w[i + j] + carry;
            r.w[i + j] = uint(p);
            carry = p >> 32;
        }
        r.w[i + 2] = uint(carry);
    }
    return r;
}
/** @brief 宽整数最高有效位。 @param a 非零。 @return 位号。 */
uint reference_high(ReferenceFixed a) {
    uint result = 0;
    for (uint i = 0; i < 4; ++i) {
        if (a.w[i]) {
            result = i * 32 + 31 - clz(a.w[i]);
        }
    }
    return result;
}
/** @brief 截断右移的低64位。 @param a 数。 @param shift 位数。 @return 低64位。 */
ulong reference_low_shifted(ReferenceFixed a, uint shift) {
    ReferenceFixed r = reference_right_jam(a, shift);
    if (shift && !reference_bit(a, shift) && reference_sticky(a, shift)) {
        r.w[0] &= ~1u;
    }
    return ulong(r.w[0]) | (ulong(r.w[1]) << 32);
}
/** @brief 宽有效数向正常F64最近偶数舍入；本算法不涉及F64下溢/溢出。
 * @param a 非负宽有效数。 @param unit 最低位二进制指数。 @param sign 符号位。 @return F64位。 */
ulong reference_pack64(ReferenceFixed a, int unit, ulong sign) {
    if (reference_zero(a)) {
        return sign;
    }
    uint high = reference_high(a);
    int exponent = unit + int(high);
    ulong q;
    if (high > 52) {
        uint shift = high - 52;
        q = reference_low_shifted(a, shift);
        q += ulong(reference_bit(a, shift - 1) && (reference_sticky(a, shift - 1) || (q & 1)));
    } else {
        q = (ulong(a.w[0]) | (ulong(a.w[1]) << 32)) << (52 - high);
    }
    return sign | rms_f64_pack(q, exponent);
}
/** @brief 正常有限F64的融合乘加，以121位对齐保留106位积和抵消；不使用double。
 * @param a 乘数。 @param b 乘数。 @param c 加数。 @return 一次F64舍入的位。 */
ulong reference_fma64(ulong a, ulong b, ulong c) {
    const ulong signbit = 0x8000000000000000ul, mask = 0x7ffffffffffffffful;
    ulong sign = (a ^ b) & signbit;
    if (!(a & mask) || !(b & mask)) {
        return (c & mask) ? c : (sign & c);
    }
    int ea = int((a >> 52) & 2047ul) - 1023, eb = int((b >> 52) & 2047ul) - 1023;
    ulong sa = (a & 0xffffffffffffful) | 0x10000000000000ul, sb = (b & 0xffffffffffffful) | 0x10000000000000ul;
    ReferenceFixed product = reference_product53(sa, sb);
    int pe = ea + eb - 104;
    if (!(c & mask)) {
        return reference_pack64(product, pe, sign);
    }
    int ec = int((c >> 52) & 2047ul) - 1023;
    ReferenceFixed addend = reference_wide((c & 0xffffffffffffful) | 0x10000000000000ul);
    int high = max(pe + int(reference_high(product)), ec), unit = high - 120, ps = pe - unit, cs = ec - 52 - unit;
    ReferenceFixed left = ps >= 0 ? reference_left(product, uint(ps)) : reference_right_jam(product, uint(-ps));
    ReferenceFixed right = cs >= 0 ? reference_left(addend, uint(cs)) : reference_right_jam(addend, uint(-cs));
    ReferenceFixed magnitude;
    if (sign == (c & signbit)) {
        magnitude = reference_add(left, right);
    } else if (reference_compare(left, right) >= 0) {
        magnitude = reference_sub(left, right);
    } else {
        magnitude = reference_sub(right, left);
        sign = c & signbit;
    }
    if (reference_zero(magnitude)) {
        return 0;
    }
    return reference_pack64(magnitude, unit, sign);
}
/** @brief 独立F64乘法舍入。 @param a 左。 @param b 右。 @return F64位。 */
ulong reference_mul64(ulong a, ulong b) {
    return reference_fma64(a, b, (a ^ b) & 0x8000000000000000ul);
}
/** @brief 独立F64加法舍入。 @param a 左。 @param b 右。 @return F64位。 */
ulong reference_add64(ulong a, ulong b) {
    return reference_fma64(a, 0x3ff0000000000000ul, b);
}
/** @brief 有限F32精确扩展。 @param x F32位。 @return F64位。 */
ulong reference_from32(uint x) {
    return rms_f64_from_f32(x & 0x7fffffffu) | (ulong(x & 0x80000000u) << 32);
}
/** @brief 正常F64向F32最近偶数转换。 @param x F64位。 @return F32位。 */
uint reference_to32(ulong x) {
    return rms_f64_to_f32(x & 0x7ffffffffffffffful) | uint((x >> 32) & 0x80000000ul);
}
/** @brief 精确小有符号整数扩展。 @param x 整数。 @return F64位。 */
ulong reference_int64(int x) {
    return x == 0 ? 0 : rms_f64_count(uint(abs(x))) | (x < 0 ? 0x8000000000000000ul : 0ul);
}
/** @brief 本机标量expf的128项查表和软件F64分步算术。 @param x 有限F32位。 @return F32位，允许内部无穷。 */
uint reference_exp(uint x, constant ulong* table = reference_scalar_exp_table) {
    if (((x >> 23) & 255u) >= 134u) {
        return x >> 31 ? 0u : 0x7f800000u;
    }
    ulong value = reference_from32(x), coefficient = reference_scalar_exp_constants[0],
          magic = reference_scalar_exp_constants[1];
    ulong rounded = reference_fma64(coefficient, value, magic),
          n = reference_add64(rounded, magic ^ 0x8000000000000000ul);
    ulong residual = reference_fma64(coefficient, value, n ^ 0x8000000000000000ul);
    ulong scale = table[uint(rounded) & 127u] + (rounded << 45);
    ulong polynomial = reference_fma64(reference_scalar_exp_constants[2], residual, reference_scalar_exp_constants[3]);
    return reference_to32(reference_fma64(reference_mul64(polynomial, residual), scale, scale));
}
/** @brief 本机标量logf的129项查表和软件F64分步算术。 @param x 正有限F32位。 @return 有限F32位。 */
uint reference_log(uint x, constant ulong* table = reference_scalar_log_table) {
    if (x < 0x00800000u) {
        x = rms_add_bits(x | 0x3f800000u, 0xbf800000u) + 0xc1000000u;
    }
    uint index = ((x & 0x7fffffu) + 0x8000u) >> 16;
    ulong m = (ulong(x) | 0x1ff800000ul) << 29;
    ulong z = reference_fma64(m, table[index * 2], 0xbff0000000000000ul);
    int exponent = int(x - 0x3f3f8000u) >> 23;
    ulong base = reference_fma64(reference_int64(exponent), reference_scalar_log_coeffs[3], table[index * 2 + 1]);
    ulong polynomial = reference_fma64(z, reference_scalar_log_coeffs[0], reference_scalar_log_coeffs[1]);
    base = reference_fma64(z, reference_scalar_log_coeffs[2], base);
    return reference_to32(reference_fma64(reference_mul64(z, z), polynomial, base));
}

/** @brief 逐位复现CPU固定四通道指数的单通道规则。 @param x 有限F32位。 @return 非负指数位，可为无穷。 */
uint reference_vector_exp(uint x) {
    if (attention_less(as_type<uint>(256.f), x)) {
        return 0x7f800000u;
    }
    if (attention_less(x, as_type<uint>(-256.f))) {
        return 0;
    }
    uint rounded = fused_f32_bits(x, as_type<uint>(0x1.715476p+0f), as_type<uint>(0x1.8p23f));
    uint n = rms_add_bits(rounded, as_type<uint>(-0x1.8p23f));
    uint r = fused_f32_bits(n ^ 0x80000000u,
                            as_type<uint>(0x1.7f7d1cp-20f),
                            fused_f32_bits(n ^ 0x80000000u, as_type<uint>(0x1.62e4p-1f), x));
    uint square = activation_multiply(r, r);
    uint high = fused_f32_bits(as_type<uint>(0x1.0e4020p-7f), r, as_type<uint>(0x1.573e2ep-5f));
    uint low = fused_f32_bits(as_type<uint>(0x1.555e66p-3f), r, as_type<uint>(0x1.fffdb6p-2f));
    uint p = fused_f32_bits(
        fused_f32_bits(high, square, low), square, activation_multiply(as_type<uint>(0x1.ffffecp-1f), r));
    uint exponent = rounded << 23;
    if (!attention_less(as_type<uint>(126.f), n & 0x7fffffffu)) {
        uint scale = exponent + 0x3f800000u;
        return fused_f32_bits(p, scale, scale);
    }
    uint correction = !attention_less(0, n) ? 0x82000000u : 0u, outer = correction + 0x7f000000u;
    if (attention_less(as_type<uint>(192.f), n & 0x7fffffffu)) {
        return activation_multiply(outer, outer);
    }
    uint inner = exponent - correction;
    return activation_multiply(fused_f32_bits(inner, p, inner), outer);
}
/** @brief CPU arm_vector的sigmoid公式。 @param x 有限位。 @return [0,1]位。 */
uint reference_sigmoid(uint x, constant ulong* exp_table = reference_scalar_exp_table) {
    uint e = reference_exp(x ^ 0x80000000u, exp_table);
    return e == 0x7f800000u ? 0 : activation_divide(0x3f800000u, rms_add_bits(0x3f800000u, e));
}
/** @brief CPU arm_vector的softplus阈值及分步舍入。 @param x 有限位。 @return 非负有限位。 */
uint reference_softplus(uint x, constant ulong* exp_table = reference_scalar_exp_table,
                        constant ulong* log_table = reference_scalar_log_table) {
    return attention_less(as_type<uint>(20.f), x)
               ? x
               : reference_log(rms_add_bits(0x3f800000u, reference_exp(x, exp_table)), log_table);
}
/** @brief CPU四通道主体与标量尾部的SiLU。 @param x 有限位。 @param vector_lane 是否主体。 @return 有限位。 */
uint reference_silu(uint x, bool vector_lane) {
    uint minus = vector_lane ? rms_add_bits(0, x ^ 0x80000000u) : x ^ 0x80000000u;
    uint e = vector_lane ? reference_vector_exp(minus) : reference_exp(minus);
    return e == 0x7f800000u ? (x & 0x80000000u) : activation_divide(x, rms_add_bits(0x3f800000u, e));
}
/** @brief 固定32字节诊断/参考激活参数。 */
struct ReferenceActivationParams {
    uint count;
    uint operation;
    uint reserved[6];
};
/** @brief 参考候选激活；零exp、一log、二ARM SiLU、三sigmoid、四softplus；五六为Q112对照。
 * @param input 原始位。 @param output 输出位。 @param status 非有限/域错误。
 * @param p 参数。 @param index 元素号。 */
kernel void engine_reference_activation_table_f64_msl400_v1(const device uint* input [[buffer(0)]],
                                                            device uint* output [[buffer(1)]],
                                                            device atomic_uint* status [[buffer(2)]],
                                                            constant ReferenceActivationParams& p [[buffer(3)]],
                                                            uint index [[thread_position_in_grid]]) {
    if (index >= p.count) {
        return;
    }
    uint x = input[index], result = 0;
    bool valid = rms_finite(x);
    if (valid && (p.operation == 1 || p.operation == 6)) {
        valid = attention_less(0, x);
    }
    if (valid) {
        if (p.operation == 0) {
            result = reference_exp(x);
        } else if (p.operation == 1) {
            result = reference_log(x);
        } else if (p.operation == 2) {
            result = reference_silu(x, index < p.count - p.count % 4);
        } else if (p.operation == 3) {
            result = reference_sigmoid(x);
        } else if (p.operation == 4) {
            result = reference_softplus(x);
        } else if (p.operation == 5) {
            result = reference_q112_exp(x);
        } else if (p.operation == 6) {
            result = reference_q112_log(x);
        } else {
            valid = false;
        }
    }
    output[index] = result;
    if (!valid || !rms_finite(result)) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
    }
}
/** @brief ARM公式的GDN门控，标量exp/log按固定系统表及软件F64求值。
 * @param alpha 原分数。 @param logits 更新率分数。 @param bias 偏置。 @param a 已变换负A。
 * @param log_decay 输出对数门控。 @param beta 输出更新率。 @param decay 输出衰减。
 * @param status 非有限/域标记。 @param p 固定门控参数。 @param index 元素号。 */
inline void
reference_gdn_gates(const device uint* alpha, const device uint* logits, const device uint* bias, const device uint* a,
                    device uint* log_decay, device uint* beta, device uint* decay, device atomic_uint* status,
                    constant GdnGateParams& p, uint index, constant ulong* exp_table, constant ulong* log_table) {
    if (index >= p.tokens * p.heads) {
        return;
    }
    uint head = index % p.heads;
    if (!rms_finite(alpha[index]) || !rms_finite(logits[index]) || !rms_finite(bias[head]) || !rms_finite(a[head])) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
        return;
    }
    if (!attention_less(a[head], 0)) {
        atomic_fetch_or_explicit(status, 2u, memory_order_relaxed);
        return;
    }
    bool valid = true;
    uint x = rms_add(alpha[index], bias[head], valid);
    if (!valid) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
        return;
    }
    uint log = rms_multiply(a[head], reference_softplus(x, exp_table, log_table), valid),
         b = reference_sigmoid(logits[index], exp_table), d = valid ? reference_exp(log, exp_table) : 0;
    log_decay[index] = log;
    beta[index] = b;
    decay[index] = d;
    if (!valid || !rms_finite(b) || !rms_finite(d)) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
    }
}

kernel void engine_gdn_gates_arm_table_f64_msl400_v1(
    const device uint* alpha [[buffer(0)]], const device uint* logits [[buffer(1)]],
    const device uint* bias [[buffer(2)]], const device uint* a [[buffer(3)]], device uint* log_decay [[buffer(4)]],
    device uint* beta [[buffer(5)]], device uint* decay [[buffer(6)]], device atomic_uint* status [[buffer(7)]],
    constant GdnGateParams& p [[buffer(8)]], uint index [[thread_position_in_grid]]) {
    reference_gdn_gates(alpha,
                        logits,
                        bias,
                        a,
                        log_decay,
                        beta,
                        decay,
                        status,
                        p,
                        index,
                        reference_scalar_exp_table,
                        reference_scalar_log_table);
}

struct TensorReferenceGateTables {
    ulong exp_table[128];
    ulong log_table[258];
};
static_assert(sizeof(TensorReferenceGateTables) == 3088, "Tensor ARM GDN tables");

kernel void tensor_gdn_gates_arm_table_f64_msl400_v1(
    const device uint* alpha [[buffer(0)]], const device uint* logits [[buffer(1)]],
    const device uint* bias [[buffer(2)]], const device uint* a [[buffer(3)]], device uint* log_decay [[buffer(4)]],
    device uint* beta [[buffer(5)]], device uint* decay [[buffer(6)]], device atomic_uint* status [[buffer(7)]],
    constant GdnGateParams& p [[buffer(8)]], constant TensorReferenceGateTables& tables [[buffer(9)]],
    uint index [[thread_position_in_grid]]) {
    reference_gdn_gates(
        alpha, logits, bias, a, log_decay, beta, decay, status, p, index, tables.exp_table, tables.log_table);
}
