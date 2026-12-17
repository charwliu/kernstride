/** @file
 * @brief Tensor Graph 使用的 BF16 打包与两阶段 SDPA。
 */
#include <metal_stdlib>
using namespace metal;
#if __METAL_VERSION__ != 400
#error Requires MSL4.0
#endif
/** @brief 与主机共享的32字节在线注意力参数。 */
struct Bf16AttentionParams {
    uint tokens;      ///< 本次有效物理行数。
    uint blocks;      ///< 固定32、64或128分区。
    float scale;      ///< 原F32 1/sqrt(128)。
    uint write_slot;  ///< 当前未提交K/V覆盖的物理槽。
    uint reserved[4]; ///< 固定零。
};
/** @brief 有限BF16阶段回写，保留可表示非正规数。
 * @param value F32输入位。 @param valid 有限性状态。 @return BF16原始位或零。 */
ushort bf16_attention_pack(uint value, thread bool& valid) {
    const uint rounded = (value + 0x7fffu + ((value >> 16) & 1u)) & 0xffff0000u;
    valid = valid && (value & 0x7f800000u) != 0x7f800000u && (rounded & 0x7f800000u) != 0x7f800000u;
    return valid ? ushort(rounded >> 16) : ushort(0);
}
/** @brief 解码BF16位，不执行原生half转换。 @param value 原始位。 @return F32载体。 */
float bf16_attention_decode(ushort value) {
    return as_type<float>(uint(value) << 16);
}
/** @brief 按原路径回写部分累加值，不改变累加表达式。 @param value F32值。 @return BF16数值F32。 */
float bf16_attention_round(float value) {
    const uint bits = as_type<uint>(value);
    return as_type<float>((bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u);
}
/** @brief 按物理槽顺序读取历史并用未提交当前行覆盖，保持原滑窗回绕归约顺序。
 * @param query 当前BF16查询。 @param keys 已提交BF16键。 @param values 已提交BF16值。
 * @param key 当前未提交键。 @param value 当前未提交值。 @param partial 分区累加输出。
 * @param maxima 分区最大值。 @param sums 分区指数和。 @param status 非有限状态。
 * @param p 当前形状。 @param group 查询头及分区。 @param lane SIMD32路号。 */
void bf16_sdpa_partial_body(const device ushort* query, const device ushort* keys, const device ushort* values,
                            const device ushort* key, const device ushort* value, device float* partial,
                            device float* maxima, device float* sums, device atomic_uint* status,
                            constant Bf16AttentionParams& p, uint3 group, uint lane) {
    uint head = group.x, block = group.y;
    float q[4], out[4] = {0};
    for (uint j = 0; j < 4; ++j) {
        q[j] = p.scale * bf16_attention_decode(query[head * 128 + lane * 4 + j]);
    }
    float maximum = -FLT_MAX, sum = 0;
    bool valid = true;
    for (uint t = block; t < p.tokens; t += p.blocks) {
        uint row_offset = (head / 16) * 128 + lane * 4;
        uint offset = t * 256 + row_offset;
        float score = 0;
        for (uint j = 0; j < 4; ++j) {
            const ushort bits = t == p.write_slot ? key[row_offset + j] : keys[offset + j];
            score += q[j] * bf16_attention_decode(bits);
        }
        score = simd_sum(score);
        float next = max(maximum, score);
        float factor = fast::exp(maximum - next), weight = fast::exp(score - next);
        sum = sum * factor + weight;
        for (uint j = 0; j < 4; ++j) {
            const ushort bits = t == p.write_slot ? value[row_offset + j] : values[offset + j];
            out[j] = out[j] * factor + weight * bf16_attention_decode(bits);
        }
        maximum = next;
        valid = valid && isfinite(score) && isfinite(sum);
    }
    uint slot = head * p.blocks + block;
    if (lane == 0) {
        maxima[slot] = maximum;
        sums[slot] = sum;
    }
    for (uint j = 0; j < 4; ++j) {
        float result = p.blocks == 32 ? out[j] : bf16_attention_round(out[j]);
        partial[slot * 128 + lane * 4 + j] = result;
        valid = valid && isfinite(out[j]) && isfinite(result);
    }
    if (!valid) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
    }
}
/** @brief 保留原M4 1024线程合并顺序及最终BF16阶段边界。
 * @param partial 部分输出。 @param maxima 部分最大值。 @param sums 部分指数和。
 * @param output 最终BF16数值F32位。 @param pre_cast 阶段回写前F32诊断值。 @param status 数值状态。
 * @param p 当前形状。 @param group 查询头。 @param dimension_group 输出维度组。 @param lane SIMD路。 */
void bf16_sdpa_merge_body(const device float* partial, const device float* maxima, const device float* sums,
                          device uint* output, device float* pre_cast, device atomic_uint* status,
                          constant Bf16AttentionParams& p, uint3 group, uint dimension_group, uint lane) {
    uint head = group.x, first = head * p.blocks;
    float maximum = -FLT_MAX;
    for (uint b = lane; b < p.blocks; b += 32) {
        maximum = max(maximum, maxima[first + b]);
    }
    maximum = simd_max(maximum);
    float sum = 0;
    for (uint b = lane; b < p.blocks; b += 32) {
        float factor = fast::exp(maxima[first + b] - maximum);
        sum += factor * sums[first + b];
    }
    sum = simd_sum(sum);
    for (uint j = 0; j < 4; ++j) {
        uint d = dimension_group * 4 + j;
        float value = 0;
        for (uint b = lane; b < p.blocks; b += 32) {
            float factor = fast::exp(maxima[first + b] - maximum);
            value += factor * partial[(first + b) * 128 + d];
        }
        value = simd_sum(value);
        if (lane == 0) {
            const float result = sum == 0 ? value : value / sum;
            pre_cast[head * 128 + d] = result;
            bool valid = isfinite(sum) && isfinite(value);
            output[head * 128 + d] = uint(bf16_attention_pack(as_type<uint>(result), valid)) << 16;
            if (!valid) {
                atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
            }
        }
    }
}
/** @brief 由设备位置生成单词元物理槽遍历参数，非法位置使后续两阶段跳过。 */
kernel void
tensor_bf16_sdpa_parameters_msl400_v1(const device uint* position [[buffer(0)]],
                                      device Bf16AttentionParams* result [[buffer(1)]],
                                      device atomic_uint* status [[buffer(2)]], constant uint4& shape [[buffer(3)]],
                                      uint index [[thread_position_in_grid]]) {
    if (index != 0) {
        return;
    }
    const uint at = position[0], slots = shape.x;
    const bool ring = shape.y != 0;
    const bool position_valid = at < 4096 && (ring || at < slots);
    const uint tokens = position_valid ? min(at + 1, slots) : 0;
    const uint blocks = tokens < 1024 ? 32u : tokens == 1024 ? 64u : 128u;
    const bool valid = position_valid && blocks <= shape.w;
    const uint slot = valid ? (ring ? at % slots : at) : 0;
    *result = {valid ? tokens : 0, blocks, as_type<float>(shape.z), slot, {0, 0, 0, 0}};
    if (!valid) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
    }
}

kernel void tensor_bf16_snapshot_parameters_msl400_v1(const device uint* count [[buffer(0)]],
                                                      const device float* scale [[buffer(1)]],
                                                      device Bf16AttentionParams* result [[buffer(2)]],
                                                      device atomic_uint* status [[buffer(3)]],
                                                      constant uint& capacity [[buffer(4)]]) {
    const uint tokens = count[0];
    const float factor = scale[0];
    const bool valid = tokens != 0 && tokens <= capacity && isfinite(factor) && factor > 0;
    const uint blocks = tokens < 1024 ? 32u : tokens == 1024 ? 64u : 128u;
    *result = {valid ? tokens : 0, blocks, factor, UINT_MAX, {0, 0, 0, 0}};
    if (!valid) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
    }
}

/** @brief 只读取快照的有效前缀，不触及未绑定到本次注意力的尾行。 */
kernel void
tensor_bf16_snapshot_pack_msl400_v1(const device uint* query [[buffer(0)]], const device uint* keys [[buffer(1)]],
                                    const device uint* values [[buffer(2)]], device ushort* packed_q [[buffer(3)]],
                                    device ushort* packed_k [[buffer(4)]], device ushort* packed_v [[buffer(5)]],
                                    device atomic_uint* status [[buffer(6)]],
                                    constant Bf16AttentionParams& p [[buffer(7)]],
                                    uint index [[thread_position_in_grid]]) {
    if (p.tokens == 0) {
        return;
    }
    bool valid = true;
    packed_q[index] = bf16_attention_pack(query[index], valid);
    for (uint i = index; i < p.tokens * 256; i += 4096) {
        packed_k[i] = bf16_attention_pack(keys[i], valid);
        packed_v[i] = bf16_attention_pack(values[i], valid);
    }
    if (!valid) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
    }
}

kernel void
tensor_bf16_sdpa_partial_msl400_v1(const device ushort* query [[buffer(0)]], const device ushort* keys [[buffer(1)]],
                                   const device ushort* values [[buffer(2)]], const device ushort* key [[buffer(3)]],
                                   const device ushort* value [[buffer(4)]], device float* partial [[buffer(5)]],
                                   device float* maxima [[buffer(6)]], device float* sums [[buffer(7)]],
                                   device atomic_uint* status [[buffer(8)]],
                                   constant Bf16AttentionParams& p [[buffer(9)]],
                                   uint3 group [[threadgroup_position_in_grid]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    if (p.tokens != 0 && group.y < p.blocks) {
        bf16_sdpa_partial_body(query, keys, values, key, value, partial, maxima, sums, status, p, group, lane);
    }
}

kernel void
tensor_bf16_sdpa_merge_msl400_v1(const device float* partial [[buffer(0)]], const device float* maxima [[buffer(1)]],
                                 const device float* sums [[buffer(2)]], device uint* output [[buffer(3)]],
                                 device float* pre_cast [[buffer(4)]], device atomic_uint* status [[buffer(5)]],
                                 constant Bf16AttentionParams& p [[buffer(6)]],
                                 uint3 group [[threadgroup_position_in_grid]],
                                 uint dimension_group [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    if (p.tokens != 0) {
        bf16_sdpa_merge_body(partial, maxima, sums, output, pre_cast, status, p, group, dimension_group, lane);
    }
}
