/** @file
 * @brief Q8_0嵌入行直接解码为常驻F32；在half_bits/half_value及整数IEEE助手后包含。 */
inline uint embedding_q8_bits(const device uchar* weights, uint columns, uint row, uint index, thread bool& valid) {
    const ulong block_index = ulong(row) * (columns / 32) + index / 32;
    const device uchar* block = weights + block_index * 34;
    const uint scale16 = half_bits(block);
    const bool finite = (scale16 & 0x7c00u) != 0x7c00u;
    const uint scale = finite ? as_type<uint>(half_value(scale16)) : 0;
    const int code = int(as_type<char>(block[2 + index % 32]));
    const uint result = finite ? activation_multiply(scale, as_type<uint>(float(code))) : 0;
    valid = finite && rms_finite(result);
    return result;
}

/** @brief 一线程解码一项，保留有限F16尺度与有符号I8乘积的全部F32位。
 * @param weights 原始34字节Q8_0块。 @param output 独立F32结果位。 @param status 非有限尺度/结果标记。
 * @param p 已检查的行号及32倍数列宽，storage和保留字段均为零。 @param index 行内元素号。
 * @details 不解码其他行，不产生主机F32中转，不调用GPU half运算或原生FP64。 */
kernel void
engine_embedding_q8_0_ieee_msl400_v1(const device uchar* weights [[buffer(0)]], device uint* output [[buffer(1)]],
                                     device atomic_uint* status [[buffer(2)]],
                                     constant EmbeddingParams& p [[buffer(3)]],
                                     uint index [[thread_position_in_grid]]) {
    if (index >= p.columns) {
        return;
    }
    bool valid = true;
    output[index] = embedding_q8_bits(weights, p.columns, p.row, index, valid);
    if (!valid) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
    }
}
