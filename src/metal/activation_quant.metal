/** @file
 * @brief MSL4临时Q8激活量化；整数模拟F32最近偶数运算，保留非正规输入和精确舍入。
 * @details 由matvec.metal包含；不依赖GPU浮点除法误差或F32非正规数算术行为。
 */
/** @brief 规范化有限非零F32的整数有效数及二进制指数。 @param bits 原始位。 @return 有效数、指数。 */
int2 activation_significand(uint bits) {
    uint fraction = bits & 0x7fffffu;
    uint exponent = (bits >> 23) & 255u;
    if (exponent) {
        return int2(int(fraction | 0x800000u), int(exponent) - 127);
    }
    uint shift = clz(fraction) - 8u;
    return int2(int(fraction << shift), -126 - int(shift));
}
/** @brief 对64位正整数右移并最近偶数舍入。 @param value 整数。 @param shift 移位数。 @return 舍入值。 */
ulong activation_round_shift(ulong value, uint shift) {
    if (!shift) {
        return value;
    }
    if (shift >= 64) {
        return 0;
    }
    ulong q = value >> shift, remainder = value & ((1ul << shift) - 1);
    ulong midpoint = 1ul << (shift - 1);
    return q + ulong(remainder > midpoint || (remainder == midpoint && (q & 1)));
}
/** @brief 规范化有效数舍入后打包F32。 @param sign 符号位。 @param q 24位有效数。 @param exponent 指数。
 * @return F32位模式，溢出为无穷。 */
uint activation_pack(uint sign, ulong q, int exponent) {
    if (q >= 0x1000000ul) {
        q >>= 1;
        ++exponent;
    }
    if (exponent > 127) {
        return sign | 0x7f800000u;
    }
    return sign | (uint(exponent + 127) << 23) | (uint(q) & 0x7fffffu);
}
/** @brief 有限F32位模式的精确最近偶数除法，除数非零。 @param a 分子。 @param b 分母。 @return 结果位。 */
uint activation_divide(uint a, uint b) {
    uint sign = (a ^ b) & 0x80000000u;
    if (!(a & 0x7fffffffu)) {
        return sign;
    }
    int2 x = activation_significand(a), y = activation_significand(b);
    uint numerator = uint(x.x), denominator = uint(y.x);
    int exponent = x.y - y.y;
    if (numerator < denominator) {
        numerator <<= 1;
        --exponent;
    }
    if (exponent < -150) {
        return sign;
    }
    if (exponent == -150) {
        return sign | uint(numerator > denominator);
    }
    uint shift = uint(exponent < -126 ? exponent + 149 : 23);
    ulong scaled = ulong(numerator) << shift;
    ulong q = scaled / denominator, remainder = scaled % denominator;
    q += ulong(remainder * 2 > denominator || (remainder * 2 == denominator && (q & 1)));
    if (exponent < -126) {
        return sign | uint(q);
    }
    return activation_pack(sign, q, exponent);
}
/** @brief 两个有限F32位模式的精确最近偶数乘法。
 * @details 已证明正常且有限的指数域使用原生F32；次正规、零及域外保留整数路径，不引入FP64。
 * @param a 左值。 @param b 右值。 @return 结果位。
 */
uint activation_multiply(uint a, uint b) {
    // 非零正常输入的指数和128..380，使精确乘积正常且最近偶数舍入后有限。
    // 最大乘积至多为2^128-2^105+2^80，严格低于溢出半界2^128-2^103；零符号沿用下方整数路径。
    const uint ea = (a >> 23) & 255u, eb = (b >> 23) & 255u;
    const uint sum = ea + eb;
    if (ea > 0 && ea < 255 && eb > 0 && eb < 255 && sum >= 128 && sum <= 380) {
        return as_type<uint>(fma(as_type<float>(a), as_type<float>(b), 0.0f));
    }
    uint sign = (a ^ b) & 0x80000000u;
    if (!(a & 0x7fffffffu) || !(b & 0x7fffffffu)) {
        return sign;
    }
    int2 x = activation_significand(a), y = activation_significand(b);
    ulong product = ulong(uint(x.x)) * uint(y.x);
    uint high = 63u - clz(product);
    int exponent = x.y + y.y + int(high) - 46;
    uint shift = high - 23u;
    if (exponent < -126) {
        shift += uint(-126 - exponent);
        return sign | uint(activation_round_shift(product, shift));
    }
    return activation_pack(sign, activation_round_shift(product, shift), exponent);
}
/** @brief 将有限F32位模式按最近偶数规则转为F16。 @param bits F32位。 @return F16位。 */
ushort activation_half(uint bits) {
    uint sign = (bits >> 16) & 0x8000u, fraction = bits & 0x7fffffu;
    int exponent = int((bits >> 23) & 255u) - 127;
    if (exponent > 15) {
        return ushort(sign | 0x7c00u);
    }
    if (exponent < -25) {
        return ushort(sign);
    }
    if (exponent < -14) {
        return ushort(sign | uint(activation_round_shift(fraction | 0x800000u, uint(-exponent - 1))));
    }
    return ushort(sign | (uint(exponent + 15) << 10) + uint(activation_round_shift(fraction, 13)));
}
/** @brief 将已舍入F32乘积转为最近偶数有符号码。 @param bits F32位。
 * @param valid 范围及有限性状态。 @return 数据码。 */
int activation_code(uint bits, thread bool& valid) {
    uint magnitude = bits & 0x7fffffffu;
    if (magnitude > 0x43000000u) {
        valid = false;
        return 0;
    }
    if (magnitude < 0x3f000000u) {
        return 0;
    }
    uint fraction = (magnitude & 0x7fffffu) | 0x800000u;
    int exponent = int((magnitude >> 23) & 255u) - 127;
    uint n = uint(activation_round_shift(fraction, uint(23 - exponent)));
    int result = bits >> 31 ? -int(n) : int(n);
    if (result < -128 || result > 127) {
        valid = false;
        return 0;
    }
    return result;
}
/** @brief 一个线程处理一个激活块，按源顺序选择首个绝对极值并产生完整临时布局。
 * @details p.type零表示Q8_0，其他表示Q8_K；status位2表示纯输入尺度/码范围拒绝。
 * @param input F32原位。 @param output 原34/292字节块。 @param status 原错误位OR2。
 * @param p 原块数及布局参数。 @param block 全局块索引，超过p.blocks时不访问数据。
 */
kernel void
engine_activation_q8_ieee_msl400_v1(const device uint* input [[buffer(0)]], device uchar* output [[buffer(1)]],
                                    device atomic_uint* status [[buffer(2)]], constant QuantizedParams& p [[buffer(3)]],
                                    uint block [[thread_position_in_grid]]) {
    if (block >= p.blocks) {
        return;
    }
    uint width = p.type == 0 ? 32u : 256u, bytes = p.type == 0 ? 34u : 292u;
    device uchar* target = output + ulong(block) * bytes;
    for (uint i = 0; i < bytes; ++i) {
        target[i] = 0;
    }
    uint maximum = 0;
    bool valid = true;
    for (uint i = 0; i < width; ++i) {
        uint bits = input[ulong(block) * width + i], magnitude = bits & 0x7fffffffu;
        if (magnitude >= 0x7f800000u) {
            valid = false;
        }
        if (magnitude > (maximum & 0x7fffffffu)) {
            maximum = p.type == 0 ? magnitude : bits;
        }
    }
    if (!valid) {
        atomic_fetch_or_explicit(status, 2u, memory_order_relaxed);
        return;
    }
    if (!(maximum & 0x7fffffffu)) {
        return;
    }
    uint scale = 0, inverse = 0;
    if (p.type == 0) {
        scale = activation_divide(maximum, 0x42fe0000u);
        inverse = scale ? activation_divide(0x3f800000u, scale) : 0;
        ushort half_scale = activation_half(scale);
        valid = (inverse & 0x7f800000u) != 0x7f800000u && (half_scale & 0x7c00u) != 0x7c00u;
        reinterpret_cast<device ushort*>(target)[0] = half_scale;
    } else {
        inverse = activation_divide(0xc2fe0000u, maximum);
        valid = (inverse & 0x7f800000u) != 0x7f800000u;
        if (valid) {
            scale = activation_divide(0x3f800000u, inverse);
        }
        reinterpret_cast<device uint*>(target)[0] = scale;
    }
    if (valid) {
        device char* codes = reinterpret_cast<device char*>(target + (p.type == 0 ? 2 : 4));
        for (uint i = 0; i < width; ++i) {
            uint product = activation_multiply(input[ulong(block) * width + i], inverse);
            int code = activation_code(product, valid);
            codes[i] = char(code);
            if (p.type != 0) {
                reinterpret_cast<device short*>(target + 260)[i / 16] += short(code);
            }
        }
    }
    if (!valid) {
        for (uint i = 0; i < bytes; ++i) {
            target[i] = 0;
        }
        atomic_fetch_or_explicit(status, 2u, memory_order_relaxed);
    }
}

/** @brief 每SIMD协作一个Q8块，两SIMD组成64线程组；保留原尺度、倒数与逐码舍入。
 * @details 仅重排整数极值选择、独立数据码及有界整数分组和。相同绝对极值取最小原索引；
 * Q8_K保留该元素符号。每个16项和位于[-2048,2032]，整数SIMD归约不改变原有short结果。
 * 无threadgroup barrier，尾部不存在的块可独立退出；所有SIMD屏障均由存活SIMD一致进入。
 * @param input F32原位。 @param output 原34/292字节块。 @param status 原错误位OR2。
 * @param p 原块数及布局参数。 @param group 线程组编号。 @param lane SIMD内编号。
 * @param simd 线程组内SIMD编号。 @param size 实际线程组尺寸，须64x1x1。
 */
template <uint Format>
inline void activation_q8_simd32(const device uint* input, device uchar* output, device atomic_uint* status,
                                 constant QuantizedParams& p, uint3 group, uint lane, uint simd, uint3 size) {
    static_assert(Format < 3, "Activation format");
    const bool q8 = Format == 2 ? p.type == 0 : Format == 0;
    if (size.x != 64 || size.y != 1 || size.z != 1 || group.y || group.z) {
        if (!lane && !simd) {
            atomic_fetch_or_explicit(status, 2u, memory_order_relaxed);
        }
        return;
    }
    const ulong block = ulong(group.x) * 2 + simd;
    if (block >= p.blocks) {
        return;
    }
    const uint width = q8 ? 32u : 256u, bytes = q8 ? 34u : 292u;
    device uchar* target = output + block * bytes;
    for (uint i = lane; i < bytes; i += 32) {
        target[i] = 0;
    }
    // byte清零的写者与后续half/uint尺度写者不同，显式发布后才能覆写尺度和数据码。
    simdgroup_barrier(mem_flags::mem_device);
    uint magnitude = 0, first = 0xffffffffu;
    bool valid = true;
    for (uint i = lane; i < width; i += 32) {
        const uint bits = input[block * width + i], value = bits & 0x7fffffffu;
        valid = valid && value < 0x7f800000u;
        if (value > magnitude || (value == magnitude && i < first)) {
            magnitude = value;
            first = i;
        }
    }
    if (simd_any(!valid)) {
        if (!lane) {
            atomic_fetch_or_explicit(status, 2u, memory_order_relaxed);
        }
        return;
    }
    const uint maximum = simd_max(magnitude);
    first = simd_min(magnitude == maximum ? first : 0xffffffffu);
    if (!maximum) {
        return;
    }
    uint scale = 0, inverse = 0;
    if (!lane) {
        if (q8) {
            scale = activation_divide(maximum, 0x42fe0000u);
            inverse = scale ? activation_divide(0x3f800000u, scale) : 0;
            const ushort half_scale = activation_half(scale);
            valid = (inverse & 0x7f800000u) != 0x7f800000u && (half_scale & 0x7c00u) != 0x7c00u;
            reinterpret_cast<device ushort*>(target)[0] = half_scale;
        } else {
            inverse = activation_divide(0xc2fe0000u, input[block * width + first]);
            valid = (inverse & 0x7f800000u) != 0x7f800000u;
            if (valid) {
                scale = activation_divide(0x3f800000u, inverse);
            }
            reinterpret_cast<device uint*>(target)[0] = scale;
        }
    }
    inverse = simd_shuffle(inverse, 0);
    const bool scale_valid = !simd_any(!valid);
    int codes[8] = {};
    if (scale_valid) {
        device char* output_codes = reinterpret_cast<device char*>(target + (q8 ? 2 : 4));
        for (uint i = lane; i < width; i += 32) {
            const uint product = activation_multiply(input[block * width + i], inverse);
            codes[i / 32] = activation_code(product, valid);
            output_codes[i] = char(codes[i / 32]);
        }
    }
    if (simd_any(!valid)) {
        // 原核任一码拒绝时整块清零；必须先结束所有尺度/码写，避免晚写覆盖清零结果。
        simdgroup_barrier(mem_flags::mem_device);
        for (uint i = lane; i < bytes; i += 32) {
            target[i] = 0;
        }
        if (!lane) {
            atomic_fetch_or_explicit(status, 2u, memory_order_relaxed);
        }
        return;
    }
    if (!q8) {
        for (uint i = 0; i < 8; ++i) {
            const int lower = simd_sum(lane < 16 ? codes[i] : 0);
            const int upper = simd_sum(lane >= 16 ? codes[i] : 0);
            if (!lane) {
                reinterpret_cast<device short*>(target + 260)[2 * i] = short(lower);
                reinterpret_cast<device short*>(target + 260)[2 * i + 1] = short(upper);
            }
        }
    }
}

kernel void engine_activation_q8_simd32_ieee_msl400_v1(
    const device uint* input [[buffer(0)]], device uchar* output [[buffer(1)]],
    device atomic_uint* status [[buffer(2)]], constant QuantizedParams& p [[buffer(3)]],
    uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]], uint3 size [[threads_per_threadgroup]]) {
    activation_q8_simd32<2>(input, output, status, p, group, lane, simd, size);
}

template <uint Format>
kernel void tensor_quantize(const device uint* input [[buffer(0)]], device uchar* output [[buffer(1)]],
                                    device atomic_uint* status [[buffer(2)]],
                                    constant QuantizedParams& p [[buffer(3)]],
                                    uint3 group [[threadgroup_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint simd [[simdgroup_index_in_threadgroup]],
                                    uint3 size [[threads_per_threadgroup]]) {
    activation_q8_simd32<Format>(input, output, status, p, group, lane, simd, size);
}

template [[host_name("tensor_quantize_q8_0_msl400_v1")]]
kernel void tensor_quantize<0>(const device uint*, device uchar*, device atomic_uint*,
                                      constant QuantizedParams&, uint3, uint, uint, uint3);
template [[host_name("tensor_quantize_q8_k_msl400_v1")]]
kernel void tensor_quantize<1>(const device uint*, device uchar*, device atomic_uint*,
                                      constant QuantizedParams&, uint3, uint, uint, uint3);
