/** @file
 * @brief 外部Metal参考数学候选：直接以F32激活乘原GGUF量化权重。
 * @details 不生成Q8激活，也不沿用整数点积的逐位合同；最终以外部完整词表验收。
 */
// 参考普通/专家投影共用原始块点积，真实NSG/行组几何由显式参考builder指定。
#include "tensor_reference_projection.metal"

/** @brief float4平方点积及两级SIMD32归约；线程数等于width/4。
 * @param x 一个连续头。 @param width 头宽。 @param tid 组内线程。
 * @param shared 两级归约的32个槽。 @return 所有线程相同的F32均值。 */
float tensor_reference_mean(const device float* x, uint width, uint tid, threadgroup float* shared) {
    const uint lane = tid % 32, sg = tid / 32;
    if (sg == 0) {
        shared[lane] = 0;
    }
    float4 v = reinterpret_cast<const device float4*>(x)[tid];
    float sum = simd_sum(dot(v, v));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
        shared[sg] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return simd_sum(shared[lane]) / float(width);
}

template <bool Weighted>
kernel void tensor_rms_f32(const device float* input [[buffer(0)]], const device float* gain [[buffer(1)]],
                           device float* output [[buffer(2)]], device atomic_uint* status [[buffer(3)]],
                           constant uint* p [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float shared[32];
    const uint width = p[0], base = row * width;
    const float scale = 1.f / sqrt(tensor_reference_mean(input + base, width, tid, shared) + as_type<float>(p[3]));
    for (uint j = 0; j < 4; ++j) {
        const uint i = tid * 4 + j;
        float result = input[base + i] * scale;
        if constexpr (Weighted) {
            result *= gain[i];
        }
        output[base + i] = result;
        if (!tensor_reference_finite(result)) {
            atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
        }
    }
}

template [[host_name("tensor_rms_weighted_f32_msl400_v1")]]
kernel void tensor_rms_f32<true>(const device float*, const device float*, device float*, device atomic_uint*,
                                 constant uint*, uint, uint);
template [[host_name("tensor_rms_f32_msl400_v1")]]
kernel void tensor_rms_f32<false>(const device float*, const device float*, device float*, device atomic_uint*,
                                  constant uint*, uint, uint);
uint rms_add(uint a, uint b, thread bool& valid);
uint rms_add_native(uint a, uint b, thread bool& valid);

/** @brief GDN的Q/K用参考float4 RMS后乘1/sqrt128，V只拆分。
 * @param input 混合8192项。 @param query Q。 @param key K。 @param value V。
 * @param status 非有限标记。 @param p 原固定GDN参数。 @param row Q/K/V头。
 * @param tid 32路线程。 */
template <bool CheckValue>
inline void
qwen_gdn_norm128(const device float* input, device float* query, device float* key, device float* value,
                 device atomic_uint* status, constant GdnNormParams& p, uint row, uint tid, threadgroup float* shared) {
    const uint base = row * 128;
    if (row >= 2 * p.key_heads) {
        for (uint j = 0; j < 4; ++j) {
            const float v = input[base + tid * 4 + j];
            value[(row - 2 * p.key_heads) * 128 + tid * 4 + j] = v;
            if constexpr (CheckValue) {
                if (!tensor_reference_finite(v)) {
                    atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
                }
            }
        }
        return;
    }
    const float scale =
        1.f / sqrt(tensor_reference_mean(input + base, 128, tid, shared) + as_type<float>(p.epsilon) / 128.f);
    for (uint j = 0; j < 4; ++j) {
        const uint i = tid * 4 + j;
        const float result = (input[base + i] * scale) * 0x1.6a09e6p-4f;
        if (row < p.key_heads) {
            query[row * 128 + i] = result;
        } else {
            key[(row - p.key_heads) * 128 + i] = result;
        }
        if (!tensor_reference_finite(result)) {
            atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
        }
    }
}

kernel void
tensor_gdn_qkv_qwen_msl400_v1(const device float* input [[buffer(0)]], device float* query [[buffer(1)]],
                              device float* key [[buffer(2)]], device float* value [[buffer(3)]],
                              device atomic_uint* status [[buffer(4)]], constant GdnNormParams& p [[buffer(5)]],
                              uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float shared[32];
    const ulong token = group.y;
    qwen_gdn_norm128<true>(input + token * (2 * p.key_heads + p.value_heads) * 128,
                           query + token * p.key_heads * 128,
                           key + token * p.key_heads * 128,
                           value + token * p.value_heads * 128,
                           status,
                           p,
                           group.x,
                           tid,
                           shared);
}


// 独立参考router数学；旧入口和默认工厂不接线。
#include "tensor_reference_routing.metal"

#include "tensor_reference_gdn.metal"

uint rms_multiply_native(uint a, uint b, thread bool& valid);

template <uint Width>
kernel void tensor_rms_qwen_compensated(const device float* input [[buffer(0)]], const device float* gain [[buffer(1)]],
                                        device float* output [[buffer(2)]], device atomic_uint* status [[buffer(3)]],
                                        constant uint* p [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float shared[Width == 2048 ? 34 : 4];
    const ulong start = ulong(row) * Width;
    tensor_compensated_compensated_rms<Width>(
        input + start, gain, output + start, status, as_type<float>(p[3]), tid, shared);
}

template [[host_name("tensor_rms_qwen_compensated_msl400_v1")]]
kernel void tensor_rms_qwen_compensated<2048>(const device float*, const device float*, device float*,
                                              device atomic_uint*, constant uint*, uint, uint);
template [[host_name("tensor_rms_qwen_compensated256_msl400_v1")]]
kernel void tensor_rms_qwen_compensated<256>(const device float*, const device float*, device float*,
                                             device atomic_uint*, constant uint*, uint, uint);
