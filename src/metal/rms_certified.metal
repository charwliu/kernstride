/** @file
 * @brief 并行定点区间证明旧顺序F64均值；证书不确定时生成旧RMS的间接派发。
 * @details 全部运算为整数。保留原F32平方、epsilon、开方、倒数和增益运算。
 */

/** @brief 将正有理数 numerator/count*2^base 一次最近偶数舍入为F32。
 * @param numerator 定点端点，非零且小于2^62。 @param count 1..4096。
 * @param base 定点单位的二进制指数。 @return 正F32位，允许零、次正规数和上溢。
 * @details numerator/count至少2^35。先保留整数商及完整余数，再选择正常或次正规量化格点；
 * 不先把商舍入为浮点，因此次正规转换没有双重舍入。
 */
uint rms_certificate_endpoint(ulong numerator, uint count, int base) {
    ulong quotient = numerator / ulong(count);
    ulong remainder = numerator % ulong(count);
    uint high = 63u - clz(quotient);
    int exponent = base + int(high);
    uint shift = exponent < -126 ? uint(-149 - base) : high - 23;
    ulong mantissa = quotient >> shift;
    ulong tail = quotient & ((1ul << shift) - 1);
    ulong midpoint = 1ul << (shift - 1);
    mantissa += ulong(tail > midpoint || (tail == midpoint && (remainder || (mantissa & 1))));
    if (exponent < -126) {
        // 进位到0x800000恰为最小正常数，直接返回位模式。
        return uint(mantissa);
    }
    return activation_pack(0, mantissa, exponent);
}

/** @brief 固定64字节证书和间接几何；布局由主机按字段显式读取。 */
struct RmsCertificateControl {
    ulong floor_sum;  ///< 精确平方和在定点单位下逐项截断后的总和。
    int base;         ///< 定点单位指数，最大平方归一化指数减48。
    uint lower_mean;  ///< 含旧F64累加/除法误差的下端点F32。
    uint upper_mean;  ///< 含旧F64累加/除法误差的上端点F32。
    uint accepted;    ///< 两端同位且有限时为一；不是数值错误标志。
    uint reserved[2]; ///< 固定零，间接几何起于32字节。
    uint groups[3];   ///< 成功证明为0/1/1，否则1/1/1执行原精确核。
    uint padding[5];  ///< 固定零，完整缓存线。
};
static_assert(sizeof(RmsCertificateControl) == 64, "RMS certificate control ABI");

/** @brief 64路并行证明均值并执行原逐项收尾；拒绝时只发布fallback几何。
 * @param input 原F32输入位。 @param weight 普通或中心化增益，无增益时借用input但不读。
 * @param output 独占输出。 @param status 原RMS数值错误字。
 * @param p 原32字节参数，仅接受f64_sum及count<=4096。
 * @param certificate 独占64字节证书和后继间接参数。 @param lane 0..63。
 */
kernel void
engine_rms_certified_f64_msl400_v1(const device uint* input [[buffer(0)]], const device uint* weight [[buffer(1)]],
                                   device uint* output [[buffer(2)]], device atomic_uint* status [[buffer(3)]],
                                   constant RmsParams& p [[buffer(4)]],
                                   device RmsCertificateControl* certificate [[buffer(5)]],
                                   uint lane [[thread_index_in_threadgroup]]) {
    threadgroup int exponents[64];
    threadgroup uint invalid[64];
    threadgroup ulong sums[64];
    threadgroup uint finish[3]; // 是否接受、原倒数、收尾错误。

    if (lane == 0) {
        certificate->groups[0] = 1;
        certificate->groups[1] = 1;
        certificate->groups[2] = 1;
        finish[0] = 0;
        finish[1] = 0;
        finish[2] = 0;
    }
    int maximum = -1024;
    bool valid = p.count > 0 && p.count <= 4096 && p.reduction == 2;
    for (uint i = lane; i < p.count; i += 64) {
        uint square = rms_multiply(input[i], input[i], valid);
        if (square) {
            maximum = max(maximum, activation_significand(square).y);
        }
    }
    exponents[lane] = maximum;
    invalid[lane] = uint(!valid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 32; stride; stride >>= 1) {
        if (lane < stride) {
            exponents[lane] = max(exponents[lane], exponents[lane + stride]);
            invalid[lane] |= invalid[lane + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // 原乘法在错误时返回0并置valid=false，必须先检查错误，不能误判为全零。
    if (invalid[0]) {
        return;
    }
    bool zero = exponents[0] == -1024;
    int base = zero ? 0 : exponents[0] - 48;
    ulong local = 0;
    if (!zero) {
        for (uint i = lane; i < p.count; i += 64) {
            uint square = rms_multiply(input[i], input[i], valid);
            if (!square) {
                continue;
            }
            int2 value = activation_significand(square);
            int shift = value.y - 23 - base;
            // 极小项的定点整数部分为零，避免移位量达到或超过类型宽度。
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
        ulong total = sums[0];
        uint lower = 0, upper = 0;
        if (!zero) {
            // 每项<2^49，总和<2^61；旧逐步F64误差及除法误差均以保守1024单位约束。
            ulong radius = 1024ul * (ulong(p.count) + 1);
            lower = rms_certificate_endpoint(total - radius, p.count, base);
            upper = rms_certificate_endpoint(total + ulong(p.count) + radius, p.count, base);
        }
        certificate->floor_sum = total;
        certificate->base = base;
        certificate->lower_mean = lower;
        certificate->upper_mean = upper;
        bool accepted = lower == upper && rms_finite(lower);
        certificate->accepted = uint(accepted);
        finish[0] = uint(accepted);
        if (accepted) {
            certificate->groups[0] = 0;
            // 复用原软件F32收尾；全零平方也必须处理原输入，不直接输出零。
            bool arithmetic = true;
            uint shifted = rms_add(lower, p.epsilon, arithmetic);
            uint root = arithmetic ? rms_sqrt_bits(shifted) : 0;
            uint inverse = arithmetic ? activation_divide(0x3f800000u, root) : 0;
            arithmetic = arithmetic && rms_finite(inverse);
            finish[1] = inverse;
            finish[2] = uint(!arithmetic);
            if (!arithmetic) {
                atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!finish[0] || finish[2]) {
        return;
    }
    valid = true;
    for (uint i = lane; i < p.count; i += 64) {
        uint gain = p.gain == 0 ? 0x3f800000u : p.gain == 1 ? weight[i] : rms_add(0x3f800000u, weight[i], valid);
        uint normalized = rms_multiply(input[i], finish[1], valid);
        output[i] = rms_multiply(normalized, gain, valid);
    }
    if (!valid) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
    }
}
