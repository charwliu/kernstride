/** @file
 * @brief 常驻F32 RMSNorm：以整数模拟IEEE运算及F64累加；ulong是整数，未使用原生FP64。
 */
static_assert(sizeof(long) == 8 && sizeof(ulong) == 8 && sizeof(int64_t) == 8 && sizeof(uint64_t) == 8,
              "MSL64 integer storage is not FP64 arithmetic");
/** @brief 有限位模式检查。 @param value F32原始位。 @return 是否有限。 */
bool rms_finite(uint value) {
    return (value & 0x7f800000u) != 0x7f800000u;
}
/** @brief 右移并将丢失的任意非零位合并到最低位。 @param value 整数。 @param shift 移位数。 @return 粘滞右移。 */
ulong rms_shift_jam(ulong value, uint shift) {
    if (!shift) {
        return value;
    }
    if (shift >= 64) {
        return ulong(value != 0);
    }
    return (value >> shift) | ulong((value & ((1ul << shift) - 1)) != 0);
}
/** @brief 有限F32加法的最近偶数位模拟，包含取消和有符号零。 @param a 左值位。 @param b 右值位。
 * @return 结果位；溢出为无穷，由调用方拒绝。 */
uint rms_add_bits(uint a, uint b) {
    uint ma = a & 0x7fffffffu, mb = b & 0x7fffffffu;
    if (!ma && !mb) {
        return (a & b) & 0x80000000u;
    }
    if (!ma) {
        return b;
    }
    if (!mb) {
        return a;
    }
    if (ma < mb) {
        uint saved = a;
        a = b;
        b = saved;
    }
    int2 x = activation_significand(a), y = activation_significand(b);
    ulong left = ulong(uint(x.x)) << 3;
    ulong right = rms_shift_jam(ulong(uint(y.x)) << 3, uint(x.y - y.y));
    ulong extended = ((a ^ b) >> 31) ? left - right : left + right;
    if (!extended) {
        return 0;
    }
    uint sign = a & 0x80000000u;
    uint high = 63u - clz(extended);
    int exponent = x.y + int(high) - 26;
    if (exponent < -126) {
        int shift = -123 - x.y;
        ulong fraction = shift >= 0 ? activation_round_shift(extended, uint(shift)) : extended << uint(-shift);
        return sign | uint(fraction);
    }
    ulong rounded = high >= 23 ? activation_round_shift(extended, high - 23) : extended << (23 - high);
    return activation_pack(sign, rounded, exponent);
}
/** @brief 带有限性状态的F32加法。 @param a 左值位。 @param b 右值位。 @param valid 状态。 @return 结果位。 */
uint rms_add(uint a, uint b, thread bool& valid) {
    if (!valid || !rms_finite(a) || !rms_finite(b)) {
        valid = false;
        return 0;
    }
    uint result = rms_add_bits(a, b);
    valid = rms_finite(result);
    return valid ? result : 0;
}
/** @brief 带有限性状态的F32乘法。 @param a 左值位。 @param b 右值位。 @param valid 状态。 @return 结果位。 */
uint rms_multiply(uint a, uint b, thread bool& valid) {
    if (!valid || !rms_finite(a) || !rms_finite(b)) {
        valid = false;
        return 0;
    }
    uint result = activation_multiply(a, b);
    valid = rms_finite(result);
    return valid ? result : 0;
}
/** @brief 规范有限数允许原生 RN 加乘；其他位模式仍走原 IEEE 实现。 */
bool rms_normal(uint bits) {
    const uint magnitude = bits & 0x7fffffffu;
    return magnitude >= 0x00800000u && magnitude < 0x7f800000u;
}

uint rms_add_native(uint a, uint b, thread bool& valid) {
    if (valid && rms_normal(a) && rms_normal(b)) {
        const uint bits = as_type<uint>(as_type<float>(a) + as_type<float>(b));
        if (rms_normal(bits)) {
            return bits;
        }
    }
    return rms_add(a, b, valid);
}

uint rms_multiply_native(uint a, uint b, thread bool& valid) {
    if (valid && rms_normal(a) && rms_normal(b)) {
        const uint bits = as_type<uint>(as_type<float>(a) * as_type<float>(b));
        if (rms_normal(bits)) {
            return bits;
        }
    }
    return rms_multiply(a, b, valid);
}
/** @brief 将正元素数精确舍入为F32位。 @param count 正整数。 @return F32位。 */
uint rms_count_bits(uint count) {
    uint high = 31u - clz(count);
    ulong q = high <= 23 ? ulong(count) << (23 - high) : activation_round_shift(count, high - 23);
    return activation_pack(0, q, int(high));
}
/** @brief 正有限F32平方根的最近偶数位模拟。
 * @details 对最多48位的整数开方；余数大于整数根时向上舍入，精确半值不可能为整数平方输入。
 * @param bits 非负有限F32位。 @return 根的F32位。
 */
uint rms_sqrt_bits(uint bits) {
    if (!(bits & 0x7fffffffu)) {
        return bits;
    }
    int2 value = activation_significand(bits);
    uint significand = uint(value.x);
    int exponent = value.y;
    if (exponent & 1) {
        significand <<= 1;
        --exponent;
    }
    ulong original = ulong(significand) << 23;
    ulong remainder = original, root = 0, bit = 1ul << 46;
    while (bit > remainder) {
        bit >>= 2;
    }
    while (bit) {
        if (remainder >= root + bit) {
            remainder -= root + bit;
            root = (root >> 1) + bit;
        } else {
            root >>= 1;
        }
        bit >>= 2;
    }
    ulong residual = original - root * root;
    root += ulong(residual > root);
    return activation_pack(0, root, exponent / 2);
}
/** @brief 打包非负正常F64；平方和及除法的保守指数范围[-181,160]无需F64非正规或溢出路径。
 * @param q 53位有效数。 @param exponent 二进制指数。 @return F64原始位。 */
ulong rms_f64_pack(ulong q, int exponent) {
    if (q >= 0x20000000000000ul) {
        q >>= 1;
        ++exponent;
    }
    return (ulong(exponent + 1023) << 52) | (q & 0xffffffffffffful);
}
/** @brief 将非负有限F32精确扩展到F64位。 @param bits F32位。 @return F64位。 */
ulong rms_f64_from_f32(uint bits) {
    if (!(bits & 0x7fffffffu)) {
        return 0;
    }
    int2 value = activation_significand(bits);
    return rms_f64_pack(ulong(uint(value.x)) << 29, value.y);
}
/** @brief 正整数行宽精确转换为F64位。 @param count 行宽。 @return F64位。 */
ulong rms_f64_count(uint count) {
    uint high = 31u - clz(count);
    return rms_f64_pack(ulong(count) << (52 - high), int(high));
}
/** @brief 非负F64顺序累加，含最近偶数舍入。 @param a 累加器。 @param b 已舍入F32平方的精确扩展。
 * @return F64和。 */
ulong rms_f64_add(ulong a, ulong b) {
    if (!a) {
        return b;
    }
    if (!b) {
        return a;
    }
    if (a < b) {
        ulong saved = a;
        a = b;
        b = saved;
    }
    int ea = int((a >> 52) & 2047ul) - 1023;
    int eb = int((b >> 52) & 2047ul) - 1023;
    ulong sa = (a & 0xffffffffffffful) | 0x10000000000000ul;
    ulong sb = (b & 0xffffffffffffful) | 0x10000000000000ul;
    ulong extended = (sa << 3) + rms_shift_jam(sb << 3, uint(ea - eb));
    uint high = 63u - clz(extended);
    return rms_f64_pack(activation_round_shift(extended, high - 52), ea + int(high) - 55);
}
/** @brief 非负正常F64的精确最近偶数除法；逐位长除法不依赖128位整数。
 * @param a 非负有限分子。 @param b 正常非零分母。 @return F64商。 */
ulong rms_f64_divide(ulong a, ulong b) {
    if (!a) {
        return 0;
    }
    int exponent = int((a >> 52) & 2047ul) - int((b >> 52) & 2047ul);
    ulong remainder = (a & 0xffffffffffffful) | 0x10000000000000ul;
    ulong denominator = (b & 0xffffffffffffful) | 0x10000000000000ul;
    if (remainder < denominator) {
        remainder <<= 1;
        --exponent;
    }
    ulong q = 0;
    for (uint i = 0; i < 53; ++i) {
        q <<= 1;
        if (remainder >= denominator) {
            remainder -= denominator;
            q |= 1;
        }
        if (i != 52) {
            remainder <<= 1;
        }
    }
    q += ulong(remainder * 2 > denominator || (remainder * 2 == denominator && (q & 1)));
    return rms_f64_pack(q, exponent);
}
/** @brief 非负F64向F32最近偶数转换；支持F32下溢和溢出。 @param bits F64位。 @return F32位。 */
uint rms_f64_to_f32(ulong bits) {
    if (!bits) {
        return 0;
    }
    int exponent = int((bits >> 52) & 2047ul) - 1023;
    ulong significand = (bits & 0xffffffffffffful) | 0x10000000000000ul;
    if (exponent < -126) {
        return uint(activation_round_shift(significand, uint(29 - 126 - exponent)));
    }
    return activation_pack(0, activation_round_shift(significand, 29), exponent);
}
/** @brief 固定32字节RMS参数。 */
struct RmsParams {
    uint count;       ///< 行宽。
    uint gain;        ///< 零无增益，一普通，二中心化。
    uint reduction;   ///< 零顺序F32，一四级F32，二顺序F64。
    uint epsilon;     ///< F32 epsilon原始位。
    uint reserved[4]; ///< 固定零。
};
/** @brief 16通道精确平方和与64路输出；所有归约依赖均显式按CPU顺序执行。
 * @param input 常驻F32位。 @param weight 可选增益位。 @param output 常驻输出位。
 * @param status 状态位1为数值失败。 @param p 参数。 @param diagnostic 平方和/均值/根/倒数位。
 * @param lane 组内线程。
 */
template <uint Reduction, bool Diagnostics>
inline void rms_ieee_row(const device uint* input, const device uint* weight, device uint* output,
                         device atomic_uint* status, constant RmsParams& p, device uint* diagnostic, uint lane,
                         threadgroup uint* partial, threadgroup uint* failures, threadgroup uint* control) {
    static_assert(Reduction <= 3, "RMS reduction");
    const uint reduction = Reduction == 3 ? p.reduction : Reduction;
    if (reduction == 1 && lane < 16) {
        uint levels[4] = {0, 0, 0, 0};
        bool valid = true;
        uint groups = p.count / 16;
        uint width = groups > 1 ? 32u - clz(groups - 1) : 0;
        uint power = max(4u, width / 4), step = 1u << power, group = 0;
        while (groups - group >= step) {
            for (uint i = 0; i < step; ++i) {
                uint value = input[ulong(group++) * 16 + lane];
                uint square = rms_multiply(value, value, valid);
                levels[0] = rms_add(levels[0], square, valid);
            }
            for (uint depth = 1; depth < 4; ++depth) {
                levels[depth] = rms_add(levels[depth], levels[depth - 1], valid);
                levels[depth - 1] = 0;
                if (group & ((step - 1) << (depth * power))) {
                    break;
                }
            }
        }
        while (group < groups) {
            uint value = input[ulong(group++) * 16 + lane];
            uint square = rms_multiply(value, value, valid);
            levels[0] = rms_add(levels[0], square, valid);
        }
        for (uint depth = 1; depth < 4; ++depth) {
            levels[0] = rms_add(levels[0], levels[depth], valid);
        }
        partial[lane] = levels[0];
        failures[lane] = uint(!valid);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
        bool valid = true;
        uint sum = 0;
        ulong precise_sum = 0;
        if (reduction == 1) {
            for (uint i = 0; i < 16; ++i) {
                valid = valid && !failures[i];
            }
            uint tail = (p.count / 16) * 16;
            while (p.count - tail >= 4) {
                for (uint i = 0; i < 4; ++i) {
                    uint value = input[tail + i];
                    uint square = rms_multiply(value, value, valid);
                    partial[i] = rms_add(partial[i], square, valid);
                }
                tail += 4;
            }
            for (uint row = 1; row < 4; ++row) {
                for (uint i = 0; i < 4; ++i) {
                    partial[i] = rms_add(partial[i], partial[row * 4 + i], valid);
                }
            }
            for (; tail < p.count; ++tail) {
                uint value = input[tail];
                uint square = rms_multiply(value, value, valid);
                sum = rms_add(sum, square, valid);
            }
            for (uint i = 0; i < 4; ++i) {
                sum = rms_add(sum, partial[i], valid);
            }
        } else if (reduction == 2) {
            for (ulong i = 0; i < p.count; ++i) {
                uint value = input[i];
                uint square = rms_multiply(value, value, valid);
                if (valid) {
                    precise_sum = rms_f64_add(precise_sum, rms_f64_from_f32(square));
                }
            }
            sum = rms_f64_to_f32(precise_sum);
        } else {
            for (ulong i = 0; i < p.count; ++i) {
                uint value = input[i];
                uint square = rms_multiply(value, value, valid);
                sum = rms_add(sum, square, valid);
            }
        }
        if (reduction != 2 && valid) {
            precise_sum = rms_f64_from_f32(sum);
        }
        uint mean = 0;
        if (valid) {
            mean = reduction == 2 ? rms_f64_to_f32(rms_f64_divide(precise_sum, rms_f64_count(p.count)))
                                  : activation_divide(sum, rms_count_bits(p.count));
        }
        uint shifted = rms_add(mean, p.epsilon, valid);
        uint root = valid ? rms_sqrt_bits(shifted) : 0;
        uint inverse = valid ? activation_divide(0x3f800000u, root) : 0;
        valid = valid && rms_finite(mean) && rms_finite(inverse);
        if constexpr (Diagnostics) {
            diagnostic[0] = sum;
            diagnostic[1] = mean;
            diagnostic[2] = root;
            diagnostic[3] = inverse;
            diagnostic[4] = uint(precise_sum);
            diagnostic[5] = uint(precise_sum >> 32);
        }
        control[0] = inverse;
        control[1] = uint(!valid);
        if (!valid) {
            atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (control[1]) {
        return;
    }
    bool valid = true;
    for (ulong i = lane; i < p.count; i += 64) {
        uint gain = p.gain == 0 ? 0x3f800000u : p.gain == 1 ? weight[i] : rms_add(0x3f800000u, weight[i], valid);
        uint normalized = rms_multiply(input[i], control[0], valid);
        output[i] = rms_multiply(normalized, gain, valid);
    }
    if (!valid) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
    }
}

kernel void
engine_rms_f32_ieee_msl400_v1(const device uint* input [[buffer(0)]], const device uint* weight [[buffer(1)]],
                              device uint* output [[buffer(2)]], device atomic_uint* status [[buffer(3)]],
                              constant RmsParams& p [[buffer(4)]], device uint* diagnostic [[buffer(5)]],
                              uint lane [[thread_index_in_threadgroup]]) {
    threadgroup uint partial[16], failures[16], control[2];
    rms_ieee_row<3, true>(input, weight, output, status, p, diagnostic, lane, partial, failures, control);
}

template <uint Reduction>
kernel void tensor_ieee_rms(const device uint* input [[buffer(0)]], const device uint* gain [[buffer(1)]],
                            device uint* output [[buffer(2)]], device atomic_uint* status [[buffer(3)]],
                            constant RmsParams& p [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_threadgroup]]) {
    threadgroup uint partial[16], failures[16], control[2];
    const ulong start = ulong(row) * p.count;
    rms_ieee_row<Reduction, false>(
        input + start, gain, output + start, status, p, nullptr, lane, partial, failures, control);
}

#define KS_TENSOR_IEEE_RMS(Name, Reduction)                                                                            \
    template [[host_name(Name)]]                                                                                       \
    kernel void tensor_ieee_rms<Reduction>(                                                                            \
        const device uint*, const device uint*, device uint*, device atomic_uint*, constant RmsParams&, uint, uint)

KS_TENSOR_IEEE_RMS("tensor_rms_sequential_msl400_v1", 0);
KS_TENSOR_IEEE_RMS("tensor_rms_cascade_msl400_v1", 1);
KS_TENSOR_IEEE_RMS("tensor_rms_f64_sum_msl400_v1", 2);
#undef KS_TENSOR_IEEE_RMS
