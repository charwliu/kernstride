/** @file
 * @brief 独立尺度MXFP8投影；依赖上方整数IEEE乘加，不使用GPU原生FP64。
 */
/** @brief 与主机共享的32字节行区间布局。 */
struct Mxfp8Params {
    uint rows;        ///< 输出行数。
    uint columns;     ///< 256倍数逻辑列宽。
    uint first_row;   ///< 首个权重行。
    uint reserved[5]; ///< 固定零。
};
/** @brief 将MXFP8 码精确转换为原未缩放值的2^-8载体，保留全部符号零。
 * @param code 原始码。 @return 精确F32载体原始位；不执行half算术。
 * @details FP8/half位载体思路参考MLX v0.32.2 fp8.h，许可见NOTICE.MLX。
 * 正值half位只转换到F32，最小非零值2^-17、最大1.875；最后用整数恢复符号。
 */
uint mxfp8_carrier_bits(uint code) {
    const uint sign = (code & 128u) << 24;
    const ushort carrier = ushort((code & 127u) << 7);
    return sign | as_type<uint>(float(as_type<half>(carrier)));
}
/** @brief 精确构造固定Bf16未缩放码值，保留符号零和全部256码字。
 * @param code 原始码。 @return scale127时的F32位；不借用其他FP8标准的NaN约定。
 * @details 正载体乘256后最低非零值2^-9、最高480，均精确可表示；符号最后整数合并。
 */
uint mxfp8_unscaled_bits(uint code) {
    const uint carrier = mxfp8_carrier_bits(code);
    return (carrier & 0x80000000u) | as_type<uint>(fma(as_type<float>(carrier & 0x7fffffffu), 256.0f, 0.0f));
}
/** @brief 正常数范围内使用一次原生FMA执行精确F32乘法，其余沿用整数IEEE路径。
 * @param a 左值位。 @param b 右值位。 @param valid 原粘滞状态。 @return 最近偶数结果位。
 * @note 指数和128..380保证乘积正常且有限；显式fma加零不与后续加法合并。
 */
uint mxfp8_multiply(uint a, uint b, thread bool& valid) {
    const uint ea = (a >> 23) & 255u, eb = (b >> 23) & 255u;
    const uint sum = ea + eb;
    if (valid && ea > 0 && ea < 255 && eb > 0 && eb < 255 && sum >= 128 && sum <= 380) {
        return as_type<uint>(fma(as_type<float>(a), as_type<float>(b), 0.0f));
    }
    return rms_multiply(a, b, valid);
}
/** @brief 避开非正规取消结果的原生F32加法，保留原失败及有符号零合同。
 * @param a 左值位。 @param b 右值位。 @param valid 原粘滞状态。 @return 最近偶数结果位。
 * @note 两个偏置指数25..253时，非零差值至少2^-125且和有限；fma乘1精确，仅一次加法舍入。
 * 更大指数交原整数实现，避免先生成Inf而触发Shader Validation；零、小指数和非有限值也沿用原路径。
 */
uint mxfp8_add(uint a, uint b, thread bool& valid) {
    const uint ea = (a >> 23) & 255u, eb = (b >> 23) & 255u;
    if (valid && ea >= 25 && ea <= 253 && eb >= 25 && eb <= 253) {
        const uint result = as_type<uint>(fma(as_type<float>(a), 1.0f, as_type<float>(b)));
        valid = rms_finite(result);
        return valid ? result : 0;
    }
    return rms_add(a, b, valid);
}
inline uint embedding_mxfp8_bits(const device uchar* weights, const device uchar* scales, ulong offset,
                                thread bool& valid) {
    const uint scale = scales[offset / 32];
    valid = scale != 255;
    const uint factor = scale ? scale << 23 : 0x00400000u;
    return mxfp8_multiply(mxfp8_unscaled_bits(weights[offset]), factor, valid);
}

/** @brief 一线程解码一项完整缩放权重，供嵌入行使用；不混用投影的先聚合后尺度规则。
 * @param weights 行主序码字节。 @param scales 每32列尺度。
 * @param output 设备F32结果位。 @param status 非有限尺度或完整解码溢出标记。
 * @param p 单行区间，rows固定1。 @param index 列号。
 */
kernel void
engine_mxfp8_embedding_ieee_msl400_v1(const device uchar* weights [[buffer(0)]],
                                      const device uchar* scales [[buffer(1)]], device uint* output [[buffer(2)]],
                                      device atomic_uint* status [[buffer(3)]], constant Mxfp8Params& p [[buffer(4)]],
                                      uint index [[thread_position_in_grid]]) {
    if (index >= p.columns) {
        return;
    }
    const ulong offset = ulong(p.first_row) * p.columns + index;
    bool valid = true;
    output[index] = embedding_mxfp8_bits(weights, scales, offset, valid);
    if (!valid) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
    }
}
/** @brief 原整数IEEE投影的一行，保留连续八项、尺度及SIMD32邻对树。
 * @param weights 原码。 @param scales 原尺度。 @param input 原F32位。
 * @param p 原ABI。 @param group 区间内行号。 @param lane SIMD路号。
 * @param valid 每路粘滞有限性；调用者负责汇总错误。 @return 每路原累加位，lane0为完整行。
 */
uint mxfp8_exact_row(const device uchar* weights, const device uchar* scales, const device uint* input,
                     constant Mxfp8Params& p, uint group, uint lane, thread bool& valid) {
    const ulong row = ulong(p.first_row) + group;
    uint accumulator = 0;
    for (ulong block = 0; block < p.columns; block += 256) {
        const ulong column = block + ulong(lane) * 8;
        uint partial = 0;
        for (uint j = 0; j < 8; ++j) {
            const uint code = weights[row * p.columns + column + j];
            const uint product = mxfp8_multiply(mxfp8_unscaled_bits(code), input[column + j], valid);
            partial = mxfp8_add(partial, product, valid);
        }
        const uint scale = scales[row * (p.columns / 32) + column / 32];
        valid = valid && scale != 255;
        const uint factor = scale ? scale << 23 : 0x00400000u;
        accumulator = mxfp8_add(accumulator, mxfp8_multiply(factor, partial, valid), valid);
    }
    for (uint step = 1; step < 32; step *= 2) {
        const uint other = simd_shuffle_down(accumulator, step);
        if ((lane & (2 * step - 1)) == 0) {
            accumulator = mxfp8_add(accumulator, other, valid);
        }
    }
    return accumulator;
}
/** @brief 一行一个SIMD32组；每路每256列处理连续8项，再乘所属32项尺度。
 * @param weights 行主序码字节。 @param scales 独立行主序尺度。
 * @param input 输入F32位。 @param output 输出F32位。 @param status 非有限输入/尺度/中间值状态。
 * @param p 已校验区间。 @param group 输出行。 @param lane 组内路号。
 */
kernel void engine_mxfp8_simd32_separate_ieee_msl400_v1(
    const device uchar* weights [[buffer(0)]], const device uchar* scales [[buffer(1)]],
    const device uint* input [[buffer(2)]], device uint* output [[buffer(3)]], device atomic_uint* status [[buffer(4)]],
    constant Mxfp8Params& p [[buffer(5)]], uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
    if (group >= p.rows) {
        return;
    }
    bool valid = true;
    const uint accumulator = mxfp8_exact_row(weights, scales, input, p, group, lane, valid);
    if (!valid) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
    }
    if (lane == 0) {
        output[group] = accumulator;
    }
}
/** @brief BF16有界域的轻量投影，保持原SIMD32/连续8项顺序，状态2要求精确重放。
 * @details 输入BF16偏置指数64..190，FP8有效数至多4位，乘积至多12位且正常，融合乘加不改变舍入。
 * 尺度96..160和列数不超过65536保证中间值为2^-110格点、保守绝对值小于2^123；
 * 非零取消结果仍正常，尺度乘法也精确，故保持原分离乘加的数值合同。
 * 各连续8项partial改用2^-8载体，末尾尺度补回2^8，保持原累加/归约顺序。
 * BF16输入最小格点2^-70、载体最小格点2^-17，partial非零值至少2^-87且绝对值小于2^68；
 * 原partial及此载体partial始终正常且有限，F32最近偶数舍入与精确2^8缩放交换。
 * 因而每一步载体partial恰为原值的2^-8，末尾FMA的精确实数操作数与原路径相同。
 * @param weights 原码。 @param scales 原尺度。 @param input F32位。 @param output 尚未发布的暂存位。
 * @tparam device_fallback 是否在GPU内完整重算域外行；false保持旧状态2合同。
 * @tparam round_output 是否直接写原BF16结果。 @param round_status 独立BF16错误槽。
 * @param status 值2仅在旧分支表示数值域需重放，不表示SDK命令可重试。 @param p 原ABI。
 * @param group 四行块序号。 @param lane SIMD32路号，一个SIMD共享输入并累加四行。
 */
template <bool device_fallback>
void mxfp8_native4(const device uchar* weights, const device uchar* scales, const device uint* input,
                   device uint* output, device atomic_uint* status, constant Mxfp8Params& p, uint group, uint lane) {
    const uint first = group * 4;
    if (first >= p.rows) {
        return;
    }
    bool4 replay = bool4(p.columns > 65536);
    float4 accumulator = 0;
    for (uint block = 0; block < p.columns; block += 256) {
        const uint column = block + lane * 8;
        const uint4 x0 = *reinterpret_cast<const device uint4*>(input + column);
        const uint4 x1 = *reinterpret_cast<const device uint4*>(input + column + 4);
        const uint4 e0 = (x0 >> 23) & 255u, e1 = (x1 >> 23) & 255u;
        const bool good0 = all(((x0 & 0x7fffffffu) == 0) | (((x0 & 65535u) == 0) & (e0 >= 64) & (e0 <= 190)));
        const bool good1 = all(((x1 & 0x7fffffffu) == 0) | (((x1 & 65535u) == 0) & (e1 >= 64) & (e1 <= 190)));
        const float4 a0 = as_type<float4>(x0), a1 = as_type<float4>(x1);
#pragma unroll
        for (uint r = 0; r < 4; ++r) {
            if (first + r >= p.rows) {
                continue;
            }
            const ulong row = ulong(p.first_row) + first + r;
            const uint scale = scales[row * (p.columns / 32) + column / 32];
            replay[r] = replay[r] || !good0 || !good1 || scale < 96 || scale > 160;
            if (!replay[r]) {
                const uint2 codes = *reinterpret_cast<const device uint2*>(weights + row * p.columns + column);
                float partial = 0;
#pragma unroll
                for (uint j = 0; j < 8; ++j) {
                    const uint word = j < 4 ? codes.x : codes.y;
                    const uint code = (word >> ((j & 3) * 8)) & 255u;
                    const float weight = as_type<float>(mxfp8_carrier_bits(code));
                    partial = fma(weight, j < 4 ? a0[j] : a1[j - 4], partial);
                }
                accumulator[r] = fma(partial, as_type<float>((scale + 8u) << 23), accumulator[r]);
            }
        }
    }
    for (uint step = 1; step < 32; step *= 2) {
        const float4 other = simd_shuffle_down(accumulator, step);
        if ((lane & (2 * step - 1)) == 0) {
            accumulator = fma(accumulator, float4(1.0f), other);
        }
    }
    if constexpr (device_fallback) {
#pragma unroll
        for (uint r = 0; r < 4; ++r) {
            // 某一非lane0路发现域外也必须使该行所有路重算；无效尾行不访问码/尺度。
            const bool exact = simd_any(replay[r]);
            if (first + r < p.rows) {
                uint result = as_type<uint>(accumulator[r]);
                if (exact) {
                    bool valid = true;
                    result = mxfp8_exact_row(weights, scales, input, p, first + r, lane, valid);
                    if (!valid) {
                        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
                    }
                }
                if (lane == 0) {
                    output[first + r] = result;
                }
            }
        }
        return;
    }
    if (any(replay)) {
        atomic_fetch_or_explicit(status, 2u, memory_order_relaxed);
    }
    if (lane == 0) {
#pragma unroll
        for (uint r = 0; r < 4; ++r) {
            if (first + r < p.rows) {
                output[first + r] = as_type<uint>(accumulator[r]);
            }
        }
    }
}

/** @brief 旧入口保持状态2及主机重放合同，不隐式启用新候选。
 * @param weights 原码。 @param scales 原尺度。 @param input 输入位。 @param output 暂存输出。
 * @param status 原状态。 @param p 原ABI。 @param group 四行块。 @param lane SIMD路号。
 */
kernel void engine_mxfp8_simd32_native4_guarded_msl400_v1(
    const device uchar* weights [[buffer(0)]], const device uchar* scales [[buffer(1)]],
    const device uint* input [[buffer(2)]], device uint* output [[buffer(3)]], device atomic_uint* status [[buffer(4)]],
    constant Mxfp8Params& p [[buffer(5)]], uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
    mxfp8_native4<false>(weights, scales, input, output, status, p, group, lane);
}
/** @brief 整图候选：域外行在同一SIMD内沿用整数IEEE重算，不发布可重放状态2。
 * @details 域内数学证书与旧native4相同；域外不能消费部分native结果。前序守卫非零时不读任何输入。
 * 本核仅为整图组件，旧公共投影及整层路径继续使用原入口。
 * @param weights 原码。 @param scales 原尺度。 @param input 输入位。 @param output 暂存输出。
 * @param status 仅非有限错误位1。 @param p 原ABI。 @param gate 已完成的前序状态。
 * @param group 四行块。 @param lane SIMD路号。
 */
kernel void engine_mxfp8_simd32_native4_device_fallback_msl400_v1(
    const device uchar* weights [[buffer(0)]], const device uchar* scales [[buffer(1)]],
    const device uint* input [[buffer(2)]], device uint* output [[buffer(3)]], device atomic_uint* status [[buffer(4)]],
    constant Mxfp8Params& p [[buffer(5)]], const device uint* gate [[buffer(6)]],
    uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    if (*gate != 0) {
        return;
    }
    mxfp8_native4<true>(weights, scales, input, output, status, p, group, lane);
}
