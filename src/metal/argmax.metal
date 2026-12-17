/** @file
 * @brief F32原始位的分块贪心最大值，完全平局取最小原始下标。
 * @details 在routing.metal后包含；包含非正规数和有符号零，不执行GPU浮点比较。 */
/** @brief 固定32字节参数。 */
struct ArgmaxParams {
    uint count;       ///< 非空输入长度。
    uint reserved[7]; ///< 固定零。
};
static_assert(sizeof(ArgmaxParams) == 32, "argmax parameter ABI");
/** @brief 合并两个有限候选，UINT_MAX编号表示空候选。
 * @param left 当前候选，x为F32位、y为下标。 @param right 新候选。 @return 最大值及最小并列下标。 */
uint2 argmax_choice(uint2 left, uint2 right) {
    if (right.y == 0xffffffffu) {
        return left;
    }
    if (left.y == 0xffffffffu || routing_greater(right.x, left.x) ||
        (!routing_greater(left.x, right.x) && right.y < left.y)) {
        return right;
    }
    return left;
}
/** @brief 每64线程扫描一块256项后进行确定性树归约。
 * @param input F32原始位。 @param partials 每块的值/下标。 @param status 非有限输入标记。
 * @param p 非空长度。 @param group 块号。 @param lane 线程号。 */
kernel void
engine_argmax_tiles_f32_bits_msl400_v1(const device uint* input [[buffer(0)]], device uint2* partials [[buffer(1)]],
                                       device atomic_uint* status [[buffer(2)]], constant ArgmaxParams& p [[buffer(3)]],
                                       uint3 group [[threadgroup_position_in_grid]],
                                       uint lane [[thread_index_in_threadgroup]]) {
    threadgroup uint2 scratch[64];
    const ulong begin = ulong(group.x) * 256, end = min(begin + 256, ulong(p.count));
    uint2 best(0, 0xffffffffu);
    for (ulong i = begin + lane; i < end; i += 64) {
        const uint value = input[i];
        if (!rms_finite(value)) {
            atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
        } else {
            best = argmax_choice(best, uint2(value, uint(i)));
        }
    }
    scratch[lane] = best;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 32; stride; stride /= 2) {
        if (lane < stride) {
            scratch[lane] = argmax_choice(scratch[lane], scratch[lane + stride]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!lane) {
        partials[group.x] = scratch[0];
    }
}

/** @brief 合并所有块候选，不回读F32词表。
 * @param partials 完整块候选。 @param output 最小并列下标。 @param status 非法候选标记。
 * @param p 原始非空长度。 */
kernel void
engine_argmax_final_f32_bits_msl400_v1(const device uint2* partials [[buffer(0)]], device uint* output [[buffer(1)]],
                                       device atomic_uint* status [[buffer(2)]],
                                       constant ArgmaxParams& p [[buffer(3)]]) {
    uint2 best(0, 0xffffffffu);
    const uint count = (p.count - 1) / 256 + 1;
    for (uint i = 0; i < count; ++i) {
        best = argmax_choice(best, partials[i]);
    }
    output[0] = best.y;
    if (best.y >= p.count) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
    }
}

/** @brief 用一个 SIMD 合并同一组块候选，原位比较、平局和空候选规则保持一致。 */
kernel void
engine_argmax_final_simd_f32_bits_msl400_v1(const device uint2* partials [[buffer(0)]],
                                            device uint* output [[buffer(1)]], device atomic_uint* status [[buffer(2)]],
                                            constant ArgmaxParams& p [[buffer(3)]],
                                            uint lane [[thread_index_in_threadgroup]],
                                            uint width [[threads_per_simdgroup]],
                                            uint3 size [[threads_per_threadgroup]]) {
    if (p.count == 0 || width != 32 || size.x != 32 || size.y != 1 || size.z != 1) {
        if (lane == 0) {
            atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
        }
        return;
    }
    const uint count = (p.count - 1) / 256 + 1;
    uint2 best(0, 0xffffffffu);
    for (uint i = lane; i < count; i += 32) {
        best = argmax_choice(best, partials[i]);
    }
#pragma unroll
    for (ushort offset = 16; offset != 0; offset /= 2) {
        const uint2 other(simd_shuffle_down(best.x, offset), simd_shuffle_down(best.y, offset));
        if (lane < offset) {
            best = argmax_choice(best, other);
        }
    }
    if (lane == 0) {
        output[0] = best.y;
        if (best.y >= p.count) {
            atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
        }
    }
}
