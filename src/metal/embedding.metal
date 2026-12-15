/** @file
 * @brief F32/BF16嵌入行按位读取；包含次正规数和有符号零，不执行浮点算术。
 */
/** @brief 与主机一致的32字节参数。 */
struct EmbeddingParams {
    uint columns;     ///< 输出行宽。
    uint row;         ///< 零基行号。
    uint storage;     ///< 零F32，一BF16。
    uint reserved[5]; ///< 固定零。
};
/** @brief 从不可变权重提取一行到独立F32常驻输出。
 * @param weights 已验证的有限F32/BF16权重。 @param output F32原始位输出。
 * @param status 非有限位模式标记。 @param p 已验证形状。 @param index 输出元素号。
 */
kernel void
engine_embedding_f32_bf16_bits_msl400_v1(const device uchar* weights [[buffer(0)]], device uint* output [[buffer(1)]],
                                         device atomic_uint* status [[buffer(2)]],
                                         constant EmbeddingParams& p [[buffer(3)]],
                                         uint index [[thread_position_in_grid]]) {
    if (index >= p.columns) {
        return;
    }
    const ulong offset = ulong(p.row) * p.columns + index;
    const uint bits = p.storage == 0 ? reinterpret_cast<const device uint*>(weights)[offset]
                                     : uint(reinterpret_cast<const device ushort*>(weights)[offset]) << 16;
    output[index] = bits;
    if ((bits & 0x7f800000u) == 0x7f800000u) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
    }
}
