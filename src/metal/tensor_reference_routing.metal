/** @file
 * @brief Metal Tensor 的 F32 Top-8 路由参考实现。
 * @details 算法改写自冻结llama.cpp的ggml Metal mul_mv.metal中kernel_mul_mv_t_t_4_impl、
 * helper_mv_reduce_and_write，以及argsort.metal中kernel_topk_moe_f32；
 * 源版本8642541b255bfb5dc39cd351a178be09013a55d6，保留float4分块和两级归约顺序。
 * 下列MIT许可适用于上述算法改写；本文件不包含完整第三方实现或改变既有入口。
 * 在tensor_reference.metal末尾包含，依赖 RoutingParams。
 */
/*
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/

inline void tensor_reference_routing_top8(const device float* logits, device float* probabilities,
                                          device float* weights, device uint* ids, device atomic_uint* status,
                                          constant RoutingParams& p, uint3 group, uint lane, uint width, uint3 size) {
    if (width != 32 || size.x != 32 || size.y != 1 || size.z != 1 || p.count != 256 || p.selected != 8 ||
        p.policy != 0 || group.x != 0 || group.y != 0 || group.z != 0) {
        if (lane == 0) {
            atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
        }
        return;
    }
    float values[8];
    bool valid = true;
    float maximum = -INFINITY;
#pragma unroll
    for (uint i = 0; i < 8; ++i) {
        values[i] = logits[lane + i * 32];
        valid = valid && tensor_reference_finite(values[i]);
        maximum = max(maximum, values[i]);
    }
    if (!simd_all(valid)) {
        if (lane == 0) {
            atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
        }
        return;
    }
    maximum = simd_max(maximum);
    float total = 0.f;
#pragma unroll
    for (uint i = 0; i < 8; ++i) {
        // 引擎全局使用precise函数；显式选fast以对应参考非debug库的默认快速exp。
        values[i] = fast::exp(values[i] - maximum);
        total += values[i];
    }
    total = simd_sum(total);
    const float inverse_total = 1.f / total;
#pragma unroll
    for (uint i = 0; i < 8; ++i) {
        values[i] *= inverse_total;
        probabilities[lane + i * 32] = values[i];
    }
    float selected_weight = 0.f, selected_sum = 0.f;
    for (uint k = 0; k < 8; ++k) {
        float best = -INFINITY;
        int expert = -1;
#pragma unroll
        for (uint i = 0; i < 8; ++i) {
            const int candidate = int(lane + i * 32);
            if (values[i] > best || (values[i] == best && candidate < expert)) {
                best = values[i];
                expert = candidate;
            }
        }
#pragma unroll
        for (uint mask = 16; mask > 0; mask >>= 1) {
            const float other = simd_shuffle_xor(best, mask);
            const int other_expert = simd_shuffle_xor(expert, mask);
            if (other > best || (other == best && other_expert < expert)) {
                best = other;
                expert = other_expert;
            }
        }
        if ((uint(expert) & 31) == lane) {
            values[uint(expert) / 32] = -INFINITY;
            ids[k] = uint(expert);
            selected_sum += best;
        }
        if (lane == k) {
            selected_weight = best;
        }
    }
    selected_sum = max(simd_sum(selected_sum), 0x1p-14f);
    const float inverse_selected = 1.f / selected_sum;
    if (lane < 8) {
        const float result = (selected_weight * inverse_selected) * 1.f;
        weights[lane] = result;
        if (!tensor_reference_finite(result)) {
            atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
        }
    }
}

kernel void
tensor_qwen_routing_f32_msl400_v1(const device float* logits [[buffer(0)]], device float* probabilities [[buffer(1)]],
                                  device float* weights [[buffer(2)]], device uint* ids [[buffer(3)]],
                                  device atomic_uint* status [[buffer(4)]], constant RoutingParams& p [[buffer(5)]],
                                  uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                                  uint width [[threads_per_simdgroup]], uint3 size [[threads_per_threadgroup]]) {
    tensor_reference_routing_top8(logits, probabilities, weights, ids, status, p, group, lane, width, size);
}
