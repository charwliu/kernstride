/** @file
 * @brief Qwen固定ARM向量softmax、软件F64归约与LLVM23参考全量索引排序。
 * @details 在reference_math.metal、routing.metal及qwen_argsort.metal之后包含。
 */
/** @brief 完整概率及选中权重留在设备；仅编号允许主机调度读取。
 * @param logits 有限F32路由分数位。 @param probabilities 原编号概率位。
 * @param weights 参考排序下归一化选中权重。 @param ids 选中编号。 @param status 有限性或排序错误标记。
 * @param p 专家数和top-k，其余字段为零。
 * @details 四项指数先按相邻配对F32归约再顺序F64累加，尾项用固定标量expf；
 * 先将F64倒数舍入到F32再逐项乘。选中概率顺序F64求和、转F32后逐项F32除法。 */
inline void qwen_route_arm(const device uint* logits, device uint* probabilities, device uint* weights,
                           device uint* ids, device atomic_uint* status, RoutingParams p) {
    bool valid = true;
    uint maximum = logits[0];
    for (uint i = 0; i < p.count; ++i) {
        valid = valid && rms_finite(logits[i]);
        if (routing_greater(logits[i], maximum)) {
            maximum = logits[i];
        }
    }
    if (!valid) {
        atomic_store_explicit(status, 1u, memory_order_relaxed);
        return;
    }
    uint values[256], order[256];
    ulong total = 0;
    uint i = 0;
    for (; i + 3 < p.count; i += 4) {
        for (uint j = 0; j < 4; ++j) {
            values[i + j] = reference_vector_exp(rms_add_bits(logits[i + j], maximum ^ 0x80000000u));
        }
        const uint sum = attention_add(
            attention_add(values[i], values[i + 1], valid), attention_add(values[i + 2], values[i + 3], valid), valid);
        total = rms_f64_add(total, rms_f64_from_f32(sum));
    }
    for (; i < p.count; ++i) {
        values[i] = reference_exp(rms_add_bits(logits[i], maximum ^ 0x80000000u));
        valid = valid && rms_finite(values[i]);
        total = rms_f64_add(total, rms_f64_from_f32(values[i]));
    }
    const uint inverse = rms_f64_to_f32(rms_f64_divide(0x3ff0000000000000ul, total));
    for (i = 0; i < p.count; ++i) {
        values[i] = attention_checked(activation_multiply(values[i], inverse), valid);
        probabilities[i] = values[i];
        order[i] = i;
    }
    if (!valid || !qwen_argsort(order, values, p.count)) {
        atomic_store_explicit(status, 1u, memory_order_relaxed);
        return;
    }
    ulong selected = 0;
    for (i = 0; i < p.selected; ++i) {
        ids[i] = order[i];
        selected = rms_f64_add(selected, rms_f64_from_f32(values[order[i]]));
    }
    const uint denominator = rms_f64_to_f32(selected);
    for (i = 0; i < p.selected; ++i) {
        weights[i] = attention_checked(activation_divide(values[order[i]], denominator), valid);
    }
    if (!valid) {
        atomic_store_explicit(status, 1u, memory_order_relaxed);
    }
}

kernel void
engine_qwen_routing_arm_llvm23_msl400_v1(const device uint* logits [[buffer(0)]],
                                         device uint* probabilities [[buffer(1)]], device uint* weights [[buffer(2)]],
                                         device uint* ids [[buffer(3)]], device atomic_uint* status [[buffer(4)]],
                                         constant RoutingParams& p [[buffer(5)]]) {
    qwen_route_arm(logits, probabilities, weights, ids, status, p);
}
/** @brief 可选128线程指数阶段；maximum和后续F32/F64归约、全量排序仍由lane0按原顺序执行。
 * @details group_values每项只有一个写者；两次统一线程组barrier发布maximum/valid及完整指数。
 * 四项主体仍逐项调用reference_vector_exp，至多三个尾项仍调用reference_exp，不改近似、平局或舍入。
 * @param logits 原F32分数位。 @param probabilities 原编号概率位。 @param weights 原顺序选中权重。
 * @param ids 原LLVM23全量排序的编号。 @param status 原错误位。 @param p 原32字节ABI参数。
 * @param lane 线程组内编号。 @param size 实际线程组尺寸，非128x1x1时全组统一拒绝。
 */
kernel void engine_qwen_routing_parallel128_arm_llvm23_msl400_v1(
    const device uint* logits [[buffer(0)]], device uint* probabilities [[buffer(1)]],
    device uint* weights [[buffer(2)]], device uint* ids [[buffer(3)]], device atomic_uint* status [[buffer(4)]],
    constant RoutingParams& p [[buffer(5)]], uint lane [[thread_index_in_threadgroup]],
    uint3 size [[threads_per_threadgroup]]) {
    // 几何和参数对整个线程组一致，拒绝分支没有任何线程抵达后续barrier。
    if (size.x != 128 || size.y != 1 || size.z != 1 || p.count == 0 || p.count > 256 || p.selected == 0 ||
        p.selected > p.count) {
        if (lane == 0) {
            atomic_store_explicit(status, 1u, memory_order_relaxed);
        }
        return;
    }
    threadgroup uint shared[2], group_values[256]; // shared[0]为maximum，shared[1]为全组一致valid。
    if (lane == 0) {
        bool valid = true;
        uint current = logits[0];
        for (uint i = 0; i < p.count; ++i) {
            valid = valid && rms_finite(logits[i]);
            if (routing_greater(logits[i], current)) {
                current = logits[i];
            }
        }
        shared[0] = current;
        shared[1] = valid ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // input_valid由lane0唯一写入且已全组同步；全部线程统一返回，不会留下等待者。
    if (shared[1] == 0) {
        if (lane == 0) {
            atomic_store_explicit(status, 1u, memory_order_relaxed);
        }
        return;
    }
    const uint vector_end = p.count - p.count % 4;
    for (uint i = lane; i < p.count; i += 128) {
        const uint difference = rms_add_bits(logits[i], shared[0] ^ 0x80000000u);
        group_values[i] = i < vector_end ? reference_vector_exp(difference) : reference_exp(difference);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // 此后没有barrier；非零lane退出，保留旧实现的逐操作舍入和累加顺序。
    if (lane != 0) {
        return;
    }
    bool valid = true;
    uint values[256], order[256];
    for (uint i = 0; i < p.count; ++i) {
        values[i] = group_values[i];
    }
    ulong total = 0;
    uint i = 0;
    for (; i + 3 < p.count; i += 4) {
        const uint sum = attention_add(
            attention_add(values[i], values[i + 1], valid), attention_add(values[i + 2], values[i + 3], valid), valid);
        total = rms_f64_add(total, rms_f64_from_f32(sum));
    }
    for (; i < p.count; ++i) {
        valid = valid && rms_finite(values[i]);
        total = rms_f64_add(total, rms_f64_from_f32(values[i]));
    }
    const uint inverse = rms_f64_to_f32(rms_f64_divide(0x3ff0000000000000ul, total));
    for (i = 0; i < p.count; ++i) {
        values[i] = attention_checked(activation_multiply(values[i], inverse), valid);
        probabilities[i] = values[i];
        order[i] = i;
    }
    if (!valid || !qwen_argsort(order, values, p.count)) {
        atomic_store_explicit(status, 1u, memory_order_relaxed);
        return;
    }
    ulong selected = 0;
    for (i = 0; i < p.selected; ++i) {
        ids[i] = order[i];
        selected = rms_f64_add(selected, rms_f64_from_f32(values[order[i]]));
    }
    const uint denominator = rms_f64_to_f32(selected);
    for (i = 0; i < p.selected; ++i) {
        weights[i] = attention_checked(activation_divide(values[order[i]], denominator), valid);
    }
    if (!valid) {
        atomic_store_explicit(status, 1u, memory_order_relaxed);
    }
}

// Run the fixed 256-expert, top-8 route with 128 threads of SIMD width 32.
// Every lane returns the same result. Ties in the normalized probabilities
// and arithmetic errors are handled by the caller's reference route.
struct QwenTop8Scratch {
    uint values[256]{}, sums[64]{}, chosen[8]{}, shared[4]{}; // maximum, valid, inverse, selected sum
    uint maxima[4]{}, occurrences[4]{}, winners[4]{}, invalid[4]{};
};

inline bool qwen_route_top8_unique(const device uint* logits, device uint* probabilities, device uint* weights,
                                   device uint* ids, uint lane, threadgroup QwenTop8Scratch& scratch) {
    const uint simd = lane / 32, local = lane % 32;
    if (!lane) {
        uint maximum = logits[0];
        bool valid = true;
        for (uint i = 0; i < 256; ++i) {
            valid = valid && rms_finite(logits[i]);
            if (routing_greater(logits[i], maximum)) {
                maximum = logits[i];
            }
        }
        scratch.shared[0] = maximum;
        scratch.shared[1] = uint(valid);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!scratch.shared[1]) {
        return false;
    }
    for (uint i = lane; i < 256; i += 128) {
        scratch.values[i] = reference_vector_exp(rms_add_bits(logits[i], scratch.shared[0] ^ 0x80000000u));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bool valid = true;
    if (lane < 64) {
        const uint i = lane * 4;
        scratch.sums[lane] = attention_add(attention_add(scratch.values[i], scratch.values[i + 1], valid),
                                           attention_add(scratch.values[i + 2], scratch.values[i + 3], valid),
                                           valid);
    }
    const bool bad_sum = simd_any(!valid);
    if (!local) {
        scratch.invalid[simd] = uint(bad_sum);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!lane) {
        scratch.shared[1] = uint(!(scratch.invalid[0] | scratch.invalid[1] | scratch.invalid[2] | scratch.invalid[3]));
        if (scratch.shared[1]) {
            ulong total = 0;
            for (uint i = 0; i < 64; ++i) {
                total = rms_f64_add(total, rms_f64_from_f32(scratch.sums[i]));
            }
            scratch.shared[2] = rms_f64_to_f32(rms_f64_divide(0x3ff0000000000000ul, total));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!scratch.shared[1]) {
        return false;
    }
    for (uint i = lane; i < 256; i += 128) {
        scratch.values[i] = attention_checked(activation_multiply(scratch.values[i], scratch.shared[2]), valid);
        probabilities[i] = scratch.values[i];
    }
    const bool bad_probability = simd_any(!valid);
    if (!local) {
        scratch.invalid[simd] = uint(bad_probability);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!lane) {
        scratch.shared[1] = uint(!(scratch.invalid[0] | scratch.invalid[1] | scratch.invalid[2] | scratch.invalid[3]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!scratch.shared[1]) {
        return false;
    }
    uint left = scratch.values[lane], right = scratch.values[lane + 128];
    for (uint k = 0; k < 8; ++k) {
        const uint maximum = max(left, right), index = left >= right ? lane : lane + 128;
        const uint count = uint(left == maximum) + uint(right == maximum);
        const uint simd_maximum = simd_max(maximum);
        const uint simd_count = simd_sum(maximum == simd_maximum ? count : 0);
        const uint simd_winner = simd_min(maximum == simd_maximum ? index : 0xffffffffu);
        if (!local) {
            scratch.maxima[simd] = simd_maximum;
            scratch.occurrences[simd] = simd_count;
            scratch.winners[simd] = simd_winner;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!lane) {
            const uint best = max(max(scratch.maxima[0], scratch.maxima[1]), max(scratch.maxima[2], scratch.maxima[3]));
            uint count = 0, winner = 0;
            for (uint i = 0; i < 4; ++i) {
                if (scratch.maxima[i] == best) {
                    count += scratch.occurrences[i];
                    winner = scratch.winners[i];
                }
            }
            scratch.shared[1] = uint(count == 1);
            scratch.chosen[k] = winner;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!scratch.shared[1]) {
            return false;
        }
        left = scratch.chosen[k] == lane ? 0 : left;
        right = scratch.chosen[k] == lane + 128 ? 0 : right;
    }
    if (!lane) {
        ulong selected = 0;
        for (uint i = 0; i < 8; ++i) {
            ids[i] = scratch.chosen[i];
            selected = rms_f64_add(selected, rms_f64_from_f32(scratch.values[scratch.chosen[i]]));
        }
        scratch.shared[3] = rms_f64_to_f32(selected);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < 8) {
        weights[lane] =
            attention_checked(activation_divide(scratch.values[scratch.chosen[lane]], scratch.shared[3]), valid);
    }
    const bool bad_weight = simd_any(!valid);
    if (!local) {
        scratch.invalid[simd] = uint(bad_weight);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return !(scratch.invalid[0] | scratch.invalid[1] | scratch.invalid[2] | scratch.invalid[3]);
}
