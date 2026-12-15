/** @file
 * @brief GDN逐头Q/K归一化及V分离；整数IEEE F32及ulong软件F64，不使用原生FP64。
 * @details 在attention.metal后包含，复用RMS的有限性、开方与软件F64正平方和运算。 */
/** @brief 与主机共享的32字节参数。 */
struct GdnNormParams {
    uint tokens;      ///< 词元数。
    uint key_heads;   ///< Q/K头数。
    uint value_heads; ///< V头数。
    uint epsilon;     ///< 原始正有限F32 epsilon位。
    uint reduction;   ///< 零直接F32 L2，一软件F64 RMS再乘缩放。
    uint reserved[3]; ///< 固定零。
};
/** @brief 一线程处理一个连续128维头；Q/K归一化，V原始位复制。
 * @param mixed [词元,(2*QK头+V头),128]的混合输入。
 * @param query 独立Q。 @param key 独立K。 @param value 独立V。
 * @param status 非有限算术标志。 @param p 固定形状及数值配置。 @param row 混合头行号。 */
template <bool F64Sum>
inline void gdn_qkv_norm128(const device uint* mixed, device uint* query, device uint* key, device uint* value,
                            device atomic_uint* status, GdnNormParams p, uint row) {
    const uint heads = 2 * p.key_heads + p.value_heads;
    if (row >= p.tokens * heads) {
        return;
    }
    const uint token = row / heads, head = row % heads, base = row * 128;
    bool valid = true;
    if (head >= 2 * p.key_heads) {
        const uint out = (token * p.value_heads + head - 2 * p.key_heads) * 128;
        for (uint i = 0; i < 128; ++i) {
            value[out + i] = attention_checked(mixed[base + i], valid);
        }
    } else {
        uint sum = 0;
        ulong precise_sum = 0;
        for (uint i = 0; i < 128; ++i) {
            const uint x = attention_checked(mixed[base + i], valid);
            const uint square = rms_multiply(x, x, valid);
            if constexpr (F64Sum) {
                if (valid) {
                    precise_sum = rms_f64_add(precise_sum, rms_f64_from_f32(square));
                }
            } else {
                sum = rms_add(sum, square, valid);
            }
        }
        uint denominator = 0;
        if constexpr (F64Sum) {
            const uint mean = valid ? rms_f64_to_f32(rms_f64_divide(precise_sum, rms_f64_count(128))) : 0;
            const uint eps = activation_divide(p.epsilon, 0x43000000u);
            denominator = rms_add(mean, eps, valid);
        } else {
            denominator = rms_add(sum, p.epsilon, valid);
        }
        const uint root = valid ? rms_sqrt_bits(denominator) : 0;
        const uint inverse = valid ? activation_divide(0x3f800000u, root) : 0;
        valid = valid && rms_finite(inverse);
        const uint out = (token * p.key_heads + head % p.key_heads) * 128;
        for (uint i = 0; i < 128; ++i) {
            uint normalized = rms_multiply(mixed[base + i], inverse, valid);
            if constexpr (F64Sum) {
                normalized = rms_multiply(normalized, 0x3db504f3u, valid);
            }
            if (head < p.key_heads) {
                query[out + i] = normalized;
            } else {
                key[out + i] = normalized;
            }
        }
    }
    if (!valid) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
    }
}

kernel void
engine_gdn_qkv_norm128_msl400_v1(const device uint* mixed [[buffer(0)]], device uint* query [[buffer(1)]],
                                 device uint* key [[buffer(2)]], device uint* value [[buffer(3)]],
                                 device atomic_uint* status [[buffer(4)]], constant GdnNormParams& p [[buffer(5)]],
                                 uint row [[thread_position_in_grid]]) {
    if (p.reduction == 1) {
        gdn_qkv_norm128<true>(mixed, query, key, value, status, p, row);
    } else {
        gdn_qkv_norm128<false>(mixed, query, key, value, status, p, row);
    }
}
