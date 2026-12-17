/** @file
 * @brief 固定128/256维RMSNorm，各入口按头宽广播增益；整数F32及软件F64，无原生FP64。 */
/** @brief 主机和MSL共享的32字节参数。 */
struct HeadNormParams {
    uint tokens;      ///< 词元数。
    uint heads;       ///< 头数。
    uint epsilon;     ///< 原始正有限F32位，不按头宽缩放。
    uint reduction;   ///< 零顺序F32，一软件F64平方和。
    uint reserved[4]; ///< 固定零。
};

/** @brief 一组协作归一化一个头；定点区间证明原顺序F64均值，未证明时原序回退。
 * @tparam width 固定头宽128或256。
 * @param input 原F32位。 @param weight 逐坐标增益。 @param output 独占完整输出。
 * @param status 原数值错误。 @param p 原参数。 @param row 当前头。 @param lane 组内0..63。
 * @param squares 保存原严格平方，供证明及精确回退复用。 @param maxima 并行指数上界。
 * @param sums 定点整数部分。 @param invalid 并行有限性。 @param finish 共享倒数及错误。
 */
template <uint width>
void head_rms_certified(const device uint* input, const device uint* weight, device uint* output,
                        device atomic_uint* status, constant HeadNormParams& p, uint row, uint lane,
                        threadgroup uint* squares, threadgroup int* maxima, threadgroup ulong* sums,
                        threadgroup uint* invalid, threadgroup uint* finish) {
    if (row >= p.tokens * p.heads) {
        return;
    }
    const uint base = row * width;
    bool valid = true;
    int maximum = -1024;
    for (uint i = lane; i < width; i += 64) {
        const uint x = attention_checked(input[base + i], valid);
        const uint square = rms_multiply(x, x, valid);
        squares[i] = square;
        if (square) {
            maximum = max(maximum, activation_significand(square).y);
        }
    }
    maxima[lane] = maximum;
    invalid[lane] = uint(!valid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 32; stride; stride >>= 1) {
        if (lane < stride) {
            maxima[lane] = max(maxima[lane], maxima[lane + stride]);
            invalid[lane] |= invalid[lane + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (invalid[0]) {
        if (lane == 0) {
            atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
        }
        return;
    }
    const bool zero = maxima[0] == -1024;
    const int base_exponent = zero ? 0 : maxima[0] - 48;
    ulong local = 0;
    for (uint i = lane; i < width; i += 64) {
        if (squares[i]) {
            const int2 value = activation_significand(squares[i]);
            const int shift = value.y - 23 - base_exponent;
            local += shift >= 0     ? ulong(uint(value.x)) << uint(shift)
                     : shift <= -64 ? 0ul
                                    : ulong(uint(value.x)) >> uint(-shift);
        }
    }
    sums[lane] = local;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 32; stride; stride >>= 1) {
        if (lane < stride) {
            sums[lane] += sums[lane + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0) {
        // 沿用通用RMS的保守误差界；每项定点截断<1，原顺序F64及除法误差另包围。
        const ulong radius = 1024ul * (ulong(width) + 1);
        const uint lower = zero ? 0 : rms_certificate_endpoint(sums[0] - radius, width, base_exponent);
        const uint upper = zero ? 0 : rms_certificate_endpoint(sums[0] + ulong(width) + radius, width, base_exponent);
        uint mean = lower;
        if (p.reduction != 1 || lower != upper || !rms_finite(lower)) {
            uint sum = 0;
            ulong precise = 0;
            for (uint i = 0; i < width; ++i) {
                if (p.reduction == 1) {
                    precise = rms_f64_add(precise, rms_f64_from_f32(squares[i]));
                } else {
                    sum = rms_add(sum, squares[i], valid);
                }
            }
            mean = p.reduction == 1 ? rms_f64_to_f32(rms_f64_divide(precise, rms_f64_count(width)))
                                    : activation_divide(sum, rms_count_bits(width));
        }
        const uint denominator = rms_add(mean, p.epsilon, valid);
        const uint root = valid ? rms_sqrt_bits(denominator) : 0;
        finish[0] = valid ? activation_divide(0x3f800000u, root) : 0;
        finish[1] = uint(!valid || !rms_finite(finish[0]));
        if (finish[1]) {
            atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (finish[1]) {
        return;
    }
    for (uint i = lane; i < width; i += 64) {
        const uint gain = attention_checked(weight[i], valid);
        output[base + i] = rms_multiply(rms_multiply(input[base + i], finish[0], valid), gain, valid);
    }
    if (!valid) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
    }
}

/** @brief 128维逐头并行证书入口，64线程组数等于有效头数。
 * @param input 原位。 @param weight 增益。 @param output 输出。 @param status 原错误。
 * @param p 参数。 @param group 当前头。 @param lane 组内线程。
 */
kernel void
engine_head_rms128_certified_msl400_v1(const device uint* input [[buffer(0)]], const device uint* weight [[buffer(1)]],
                                       device uint* output [[buffer(2)]], device atomic_uint* status [[buffer(3)]],
                                       constant HeadNormParams& p [[buffer(4)]],
                                       uint group [[threadgroup_position_in_grid]],
                                       uint lane [[thread_index_in_threadgroup]]) {
    threadgroup uint squares[128], invalid[64], finish[2];
    threadgroup int maxima[64];
    threadgroup ulong sums[64];
    head_rms_certified<128>(input, weight, output, status, p, group, lane, squares, maxima, sums, invalid, finish);
}

/** @brief 256维逐头并行证书入口，64线程组数等于有效头数。
 * @param input 原位。 @param weight 增益。 @param output 输出。 @param status 原错误。
 * @param p 参数。 @param group 当前头。 @param lane 组内线程。
 */
kernel void
engine_head_rms256_certified_msl400_v1(const device uint* input [[buffer(0)]], const device uint* weight [[buffer(1)]],
                                       device uint* output [[buffer(2)]], device atomic_uint* status [[buffer(3)]],
                                       constant HeadNormParams& p [[buffer(4)]],
                                       uint group [[threadgroup_position_in_grid]],
                                       uint lane [[thread_index_in_threadgroup]]) {
    threadgroup uint squares[256], invalid[64], finish[2];
    threadgroup int maxima[64];
    threadgroup ulong sums[64];
    head_rms_certified<256>(input, weight, output, status, p, group, lane, squares, maxima, sums, invalid, finish);
}
/** @brief 每线程归一化一个头。头宽和平方和精度在编译期确定。 */
template <uint Width, bool F64Sum>
inline void head_rms_gain(const device uint* input, const device uint* weight, device uint* output,
                          device atomic_uint* status, constant HeadNormParams& p, uint row) {
    static_assert(Width == 128 || Width == 256, "Unsupported head RMS width");
    if (row >= p.tokens * p.heads) {
        return;
    }
    const uint base = row * Width;
    bool valid = true;
    uint sum = 0;
    ulong precise_sum = 0;
    for (uint i = 0; i < Width; ++i) {
        const uint x = attention_checked(input[base + i], valid), square = rms_multiply(x, x, valid);
        if constexpr (F64Sum) {
            if (valid) {
                precise_sum = rms_f64_add(precise_sum, rms_f64_from_f32(square));
            }
        } else {
            sum = rms_add(sum, square, valid);
        }
    }
    uint mean = 0;
    if (valid) {
        if constexpr (F64Sum) {
            mean = rms_f64_to_f32(rms_f64_divide(precise_sum, rms_f64_count(Width)));
        } else {
            mean = activation_divide(sum, as_type<uint>(float(Width)));
        }
    }
    const uint denominator = rms_add(mean, p.epsilon, valid), root = valid ? rms_sqrt_bits(denominator) : 0;
    const uint inverse = valid ? activation_divide(0x3f800000u, root) : 0;
    valid = valid && rms_finite(inverse);
    for (uint i = 0; i < Width; ++i) {
        const uint gain = attention_checked(weight[i], valid);
        output[base + i] = rms_multiply(rms_multiply(input[base + i], inverse, valid), gain, valid);
    }
    if (!valid) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
    }
}

template <uint Width>
kernel void engine_head_rms_gain(const device uint* input [[buffer(0)]], const device uint* weight [[buffer(1)]],
                                 device uint* output [[buffer(2)]], device atomic_uint* status [[buffer(3)]],
                                 constant HeadNormParams& p [[buffer(4)]], uint row [[thread_position_in_grid]]) {
    if (p.reduction == 1) {
        head_rms_gain<Width, true>(input, weight, output, status, p, row);
    } else {
        head_rms_gain<Width, false>(input, weight, output, status, p, row);
    }
}

template [[host_name("engine_head_rms128_gain_msl400_v1")]]
kernel void engine_head_rms_gain<128>(const device uint*, const device uint*, device uint*, device atomic_uint*,
                                      constant HeadNormParams&, uint);
template [[host_name("engine_head_rms256_gain_msl400_v1")]]
kernel void engine_head_rms_gain<256>(const device uint*, const device uint*, device uint*, device atomic_uint*,
                                      constant HeadNormParams&, uint);
