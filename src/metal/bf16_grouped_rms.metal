/** @file
 * @brief MLX分组归一化；复用有界精确F32助手，ulong仍仅表示整数位。
 * @details 仅正常有限域走单次FMA；域外沿用原整数IEEE，归约树、BF16与软件F64边界不变。
 */
/** @brief 正常正F64的最近偶数平方根；106位被开方整数以两肢保存。
 * @param bits 正常正F64位。 @return 正常正F64平方根位。
 * @details 53轮逐对开方，余数始终小于54位；整数被开方数不可能恰好落在半整数平方的中点。
 * 调用域为正有限F32分母的精确F64扩展，不需要F64非正规数、零、无穷或NaN路径。
 */
ulong bf16_norm_f64_sqrt(ulong bits) {
    const int exponent = int((bits >> 52) & 2047ul) - 1023;
    const uint odd = uint(exponent & 1);
    const ulong significand = ((bits & 0xffffffffffffful) | 0x10000000000000ul) << odd;
    const ulong low = significand << 52, high = significand >> 12;
    ulong root = 0, remainder = 0;
    for (int pair = 52; pair >= 0; --pair) {
        const uint shift = uint(pair * 2);
        const ulong digit = shift >= 64 ? (high >> (shift - 64)) & 3ul : (low >> shift) & 3ul;
        remainder = (remainder << 2) | digit;
        const ulong trial = (root << 2) | 1ul;
        root <<= 1;
        if (remainder >= trial) {
            remainder -= trial;
            root |= 1ul;
        }
    }
    root += ulong(remainder > root);
    return rms_f64_pack(root, (exponent - int(odd)) / 2);
}
/** @brief BF16 原语中间回写，先清零F32非正规数，区别于阶段回写。
 * @param bits F32位。 @param valid 有限性状态。 @return BF16数值的F32位。 */
uint bf16_primitive_bits(uint bits, thread bool& valid) {
    if ((bits & 0x7fffffffu) < 0x00800000u) {
        bits &= 0x80000000u;
    }
    return bf16_stage_bits(bits, valid);
}
/** @brief 与主机共享的32字节参数，常数由原打印精度生成。 */
struct Bf16NormParams {
    uint rows;        ///< 行数。
    uint columns;     ///< 每行列数。
    uint threads;     ///< 32倍数工作组，最大1024。
    uint gain;        ///< 零无增益，一普通，二居中。
    uint epsilon;     ///< 按分支准备的F32 epsilon位。
    uint normalizer;  ///< 居中分支7位有效数字的1/columns位。
    uint reserved[2]; ///< 固定零。
};
/** @brief 一个工作组处理一行，显式屏障固定两级邻对树，不借用其他模型归约。
 * @param input 行主序F32位。 @param weight 共用增益，gain零时不读取。
 * @param output 独立阶段回写结果。 @param status 非有限标记。
 * @param p 已检查形状和分支常数。 @param row 行号。 @param lane 工作组线程号。
 * @param partial 原线程部分和。 @param group_sums 原SIMD组部分和。 @param control 逆范数与错误位。
 */
void bf16_norm_group4(const device uint* input, const device uint* weight, device uint* output,
                      device atomic_uint* status, constant Bf16NormParams& p, uint row, uint lane,
                      threadgroup uint* partial, threadgroup uint* group_sums, threadgroup uint* control) {
    if (row >= p.rows) {
        return;
    }
    const ulong base = ulong(row) * p.columns;
    bool valid = true;
    uint sum = 0;
    for (ulong offset = ulong(lane) * 4; offset < p.columns; offset += ulong(p.threads) * 4) {
        for (uint j = 0; j < 4 && offset + j < p.columns; ++j) {
            const uint x = input[base + offset + j];
            const uint square = mxfp8_multiply(x, x, valid);
            sum = mxfp8_add(sum, square, valid);
        }
    }
    partial[lane] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint step = 1; step < 32; step *= 2) {
        if ((lane & (2 * step - 1)) == 0) {
            partial[lane] = mxfp8_add(partial[lane], partial[lane + step], valid);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane < 32) {
        group_sums[lane] = lane < p.threads / 32 ? partial[lane * 32] : 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint step = 1; step < 32; step *= 2) {
        if (lane < 32 && (lane & (2 * step - 1)) == 0) {
            group_sums[lane] = mxfp8_add(group_sums[lane], group_sums[lane + step], valid);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0) {
        const uint mean = p.gain == 2 ? mxfp8_multiply(group_sums[0], p.normalizer, valid)
                                      : activation_divide(group_sums[0], rms_count_bits(p.columns));
        valid = valid && rms_finite(mean);
        const uint denominator = mxfp8_add(mean, p.epsilon, valid);
        uint inverse = 0;
        if (valid) {
            const ulong root = bf16_norm_f64_sqrt(rms_f64_from_f32(denominator));
            inverse = rms_f64_to_f32(rms_f64_divide(0x3ff0000000000000ul, root));
            valid = rms_finite(inverse);
        }
        control[0] = inverse;
        control[1] = uint(!valid);
    }
    if (!valid) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (control[1]) {
        return;
    }
    valid = true;
    for (ulong i = lane; i < p.columns; i += p.threads) {
        uint value = mxfp8_multiply(input[base + i], control[0], valid);
        if (p.gain == 1) {
            value = bf16_primitive_bits(value, valid);
            value = mxfp8_multiply(value, weight[i], valid);
        } else if (p.gain == 2) {
            const uint gain = mxfp8_add(0x3f800000u, weight[i], valid);
            value = mxfp8_multiply(value, gain, valid);
        }
        output[base + i] = bf16_stage_bits(value, valid);
    }
    if (!valid) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
    }
}

/** @brief 原单行ABI；与批入口共享同一算术体和threadgroup布局。
 * @param input 输入。 @param weight 增益。 @param output 输出。 @param status 阶段状态。
 * @param p 原参数。 @param row 组行。 @param lane 原线程号。
 */
kernel void
tensor_rms_group4_bf16_msl400_v1(const device uint* input [[buffer(0)]], const device uint* weight [[buffer(1)]],
                                      device uint* output [[buffer(2)]], device atomic_uint* status [[buffer(3)]],
                                      constant Bf16NormParams& p [[buffer(4)]],
                                      uint row [[threadgroup_position_in_grid]],
                                      uint lane [[thread_index_in_threadgroup]]) {
    threadgroup uint partial[1024], group_sums[32], control[2];
    bf16_norm_group4(input, weight, output, status, p, row, lane, partial, group_sums, control);
}
