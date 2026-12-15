/** @file
 * @brief 实验性Qwen前序守卫融合入口；旧入口保持，新入口逐条保留原计算语句。
 * 仅允许前序状态槽与本入口写入状态槽不同；原生与回退成对时共用原不可变前序。
 */
/** @brief 32字节前序标识；零表示图首，其余为原检查点编号加一。 */
struct QwenFusedGateParams {
    uint previous;    ///< 原前序检查点编号，不是状态位。
    uint reserved[7]; ///< 固定零。
};
static_assert(sizeof(QwenFusedGateParams) == 32);
/** @brief 每SIMD只读一次不可变前序；失败后不读取任何计算输入。
 * @param root 原有序首错编号。 @param previous 前序完整状态，必须与本操作状态槽不同。
 * @param p 前序编号。 @return 此派发是否允许执行。
 */
bool qwen_fused_predecessor_allows(device atomic_uint* root, const device atomic_uint* previous,
                                   constant QwenFusedGateParams& p) {
    uint allowed = 0;
    if (simd_is_first()) {
        uint failed = atomic_load_explicit(root, memory_order_relaxed);
        if (failed == 0 && p.previous != 0 && atomic_load_explicit(previous, memory_order_relaxed) != 0) {
            failed = p.previous;
            atomic_store_explicit(root, failed, memory_order_relaxed);
        }
        allowed = uint(failed == 0);
    }
    return simd_broadcast_first(allowed) != 0;
}

/** @brief 原engine_matvec16_native32_msl400_v1的独立守卫入口；计算体来自arm16_native.metal。
 * @param weights 原入口同名参数。
 * @param input 原入口同名参数。
 * @param output 原入口同名参数。
 * @param status 原入口同名参数。
 * @param p 原入口同名参数。
 * @param domain 原入口同名参数。
 * @param group 原入口同名参数。
 * @param lane 原入口同名参数。
 * @param width 原入口同名参数。
 * @param size 原入口同名参数。
 * @param graph_root 原首错编号。
 * @param graph_previous 不可变前序状态。
 * @param graph_gate 原前序编号。
 */
kernel void engine_matvec16_native32_qwen_fused_msl400_v1(
    const device uchar* weights [[buffer(0)]], const device uint* input [[buffer(1)]],
    device uint* output [[buffer(2)]], device atomic_uint* status [[buffer(3)]], constant MatvecParams& p [[buffer(4)]],
    device uint* domain [[buffer(5)]], uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]], uint width [[threads_per_simdgroup]],
    uint3 size [[threads_per_threadgroup]], device atomic_uint* graph_root [[buffer(20)]],
    const device atomic_uint* graph_previous [[buffer(21)]], constant QwenFusedGateParams& graph_gate [[buffer(22)]]) {
    if (!qwen_fused_predecessor_allows(graph_root, graph_previous, graph_gate)) {
        return;
    }

    if (!arm16_native_begin(status, domain, p, group.x, lane, width, size)) {
        return;
    }
    if (p.columns > 4096) {
        if (lane == 0) {
            domain[group.x] = 1;
        }
        return;
    }
    const ulong base = ulong(p.first_row + group.x) * p.columns;
    bool safe = true;
    for (uint i = lane; i < p.columns; i += 32) {
        safe =
            safe && arm16_native_value(matvec16_weight(weights, base + i, p.storage)) && arm16_native_value(input[i]);
    }
    if (!simd_all(safe)) {
        if (lane == 0) {
            domain[group.x] = 1;
        }
        return;
    }
    arm16_native_row(weights, input, output, p, group.x, lane);
}

/** @brief 原engine_matvec16_ieee_msl400_v1的独立守卫入口；计算体来自matvec.metal。
 * @param weights 原入口同名参数。
 * @param input 原入口同名参数。
 * @param output 原入口同名参数。
 * @param status 原入口同名参数。
 * @param p 原入口同名参数。
 * @param row 原入口同名参数。
 * @param graph_root 原首错编号。
 * @param graph_previous 不可变前序状态。
 * @param graph_gate 原前序编号。
 */
kernel void engine_matvec16_ieee_qwen_fused_msl400_v1(
    const device uchar* weights [[buffer(0)]], const device uint* input [[buffer(1)]],
    device uint* output [[buffer(2)]], device atomic_uint* status [[buffer(3)]], constant MatvecParams& p [[buffer(4)]],
    uint row [[thread_position_in_grid]], device atomic_uint* graph_root [[buffer(20)]],
    const device atomic_uint* graph_previous [[buffer(21)]], constant QwenFusedGateParams& graph_gate [[buffer(22)]]) {
    if (!qwen_fused_predecessor_allows(graph_root, graph_previous, graph_gate)) {
        return;
    }

    matvec16_row(weights, input, output, status, p, row, p.first_row);
}

/** @brief 原engine_qwen_routing_parallel128_arm_llvm23_msl400_v1的独立守卫入口；计算体来自qwen_routing.metal。
 * @param logits 原入口同名参数。
 * @param probabilities 原入口同名参数。
 * @param weights 原入口同名参数。
 * @param ids 原入口同名参数。
 * @param status 原入口同名参数。
 * @param p 原入口同名参数。
 * @param lane 原入口同名参数。
 * @param size 原入口同名参数。
 * @param graph_root 原首错编号。
 * @param graph_previous 不可变前序状态。
 * @param graph_gate 原前序编号。
 */
kernel void engine_qwen_routing_parallel128_arm_llvm23_qwen_fused_msl400_v1(
    const device uint* logits [[buffer(0)]], device uint* probabilities [[buffer(1)]],
    device uint* weights [[buffer(2)]], device uint* ids [[buffer(3)]], device atomic_uint* status [[buffer(4)]],
    constant RoutingParams& p [[buffer(5)]], uint lane [[thread_index_in_threadgroup]],
    uint3 size [[threads_per_threadgroup]], device atomic_uint* graph_root [[buffer(20)]],
    const device atomic_uint* graph_previous [[buffer(21)]], constant QwenFusedGateParams& graph_gate [[buffer(22)]]) {
    if (!qwen_fused_predecessor_allows(graph_root, graph_previous, graph_gate)) {
        return;
    }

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

/** @brief 原engine_expert_indices_validate_msl400_v1的独立守卫入口；计算体来自matvec.metal。
 * @param ids 原入口同名参数。
 * @param status 原入口同名参数。
 * @param counts 原入口同名参数。
 * @param graph_root 原首错编号。
 * @param graph_previous 不可变前序状态。
 * @param graph_gate 原前序编号。
 */
kernel void engine_expert_indices_validate_qwen_fused_msl400_v1(
    const device uint* ids [[buffer(0)]], device atomic_uint* status [[buffer(1)]], constant uint* counts [[buffer(2)]],
    device atomic_uint* graph_root [[buffer(20)]], const device atomic_uint* graph_previous [[buffer(21)]],
    constant QwenFusedGateParams& graph_gate [[buffer(22)]]) {
    if (!qwen_fused_predecessor_allows(graph_root, graph_previous, graph_gate)) {
        return;
    }

    if (atomic_load_explicit(status, memory_order_relaxed) != 0) {
        return;
    }
    if (counts[0] == 0 || counts[0] > counts[1] || counts[1] > 256) {
        atomic_fetch_or_explicit(status, 4u, memory_order_relaxed);
        return;
    }
    for (uint i = 0; i < counts[0]; ++i) {
        if (ids[i] >= counts[1]) {
            atomic_fetch_or_explicit(status, 4u, memory_order_relaxed);
            return;
        }
        for (uint j = 0; j < i; ++j) {
            if (ids[i] == ids[j]) {
                atomic_fetch_or_explicit(status, 4u, memory_order_relaxed);
                return;
            }
        }
    }
}

/** @brief 原engine_qwen_moe_zero_msl400_v1的独立守卫入口；计算体来自qwen_graph.metal。
 * @param output 原入口同名参数。
 * @param count 原入口同名参数。
 * @param index 原入口同名参数。
 * @param graph_root 原首错编号。
 * @param graph_previous 不可变前序状态。
 * @param graph_gate 原前序编号。
 */
kernel void
engine_qwen_moe_zero_qwen_fused_msl400_v1(device uint* output [[buffer(0)]], constant uint& count [[buffer(1)]],
                                          uint index [[thread_position_in_grid]],
                                          device atomic_uint* graph_root [[buffer(20)]],
                                          const device atomic_uint* graph_previous [[buffer(21)]],
                                          constant QwenFusedGateParams& graph_gate [[buffer(22)]]) {
    if (!qwen_fused_predecessor_allows(graph_root, graph_previous, graph_gate)) {
        return;
    }

    if (index < count) {
        output[index] = 0;
    }
}

/** @brief 原engine_activation_q8_ieee_msl400_v1的独立守卫入口；计算体来自activation_quant.metal。
 * @param input 原入口同名参数。
 * @param output 原入口同名参数。
 * @param status 原入口同名参数。
 * @param p 原入口同名参数。
 * @param block 原入口同名参数。
 * @param graph_root 原首错编号。
 * @param graph_previous 不可变前序状态。
 * @param graph_gate 原前序编号。
 */
kernel void engine_activation_q8_ieee_qwen_fused_msl400_v1(
    const device uint* input [[buffer(0)]], device uchar* output [[buffer(1)]],
    device atomic_uint* status [[buffer(2)]], constant QuantizedParams& p [[buffer(3)]],
    uint block [[thread_position_in_grid]], device atomic_uint* graph_root [[buffer(20)]],
    const device atomic_uint* graph_previous [[buffer(21)]], constant QwenFusedGateParams& graph_gate [[buffer(22)]]) {
    if (!qwen_fused_predecessor_allows(graph_root, graph_previous, graph_gate)) {
        return;
    }

    if (block >= p.blocks) {
        return;
    }
    uint width = p.type == 0 ? 32u : 256u, bytes = p.type == 0 ? 34u : 292u;
    device uchar* target = output + ulong(block) * bytes;
    for (uint i = 0; i < bytes; ++i) {
        target[i] = 0;
    }
    uint maximum = 0;
    bool valid = true;
    for (uint i = 0; i < width; ++i) {
        uint bits = input[ulong(block) * width + i], magnitude = bits & 0x7fffffffu;
        if (magnitude >= 0x7f800000u) {
            valid = false;
        }
        if (magnitude > (maximum & 0x7fffffffu)) {
            maximum = p.type == 0 ? magnitude : bits;
        }
    }
    if (!valid) {
        atomic_fetch_or_explicit(status, 2u, memory_order_relaxed);
        return;
    }
    if (!(maximum & 0x7fffffffu)) {
        return;
    }
    uint scale = 0, inverse = 0;
    if (p.type == 0) {
        scale = activation_divide(maximum, 0x42fe0000u);
        inverse = scale ? activation_divide(0x3f800000u, scale) : 0;
        ushort half_scale = activation_half(scale);
        valid = (inverse & 0x7f800000u) != 0x7f800000u && (half_scale & 0x7c00u) != 0x7c00u;
        reinterpret_cast<device ushort*>(target)[0] = half_scale;
    } else {
        inverse = activation_divide(0xc2fe0000u, maximum);
        valid = (inverse & 0x7f800000u) != 0x7f800000u;
        if (valid) {
            scale = activation_divide(0x3f800000u, inverse);
        }
        reinterpret_cast<device uint*>(target)[0] = scale;
    }
    if (valid) {
        device char* codes = reinterpret_cast<device char*>(target + (p.type == 0 ? 2 : 4));
        for (uint i = 0; i < width; ++i) {
            uint product = activation_multiply(input[ulong(block) * width + i], inverse);
            int code = activation_code(product, valid);
            codes[i] = char(code);
            if (p.type != 0) {
                reinterpret_cast<device short*>(target + 260)[i / 16] += short(code);
            }
        }
    }
    if (!valid) {
        for (uint i = 0; i < bytes; ++i) {
            target[i] = 0;
        }
        atomic_fetch_or_explicit(status, 2u, memory_order_relaxed);
    }
}

/** @brief 原engine_quantized_packed_native32_msl400_v1的独立守卫入口；计算体来自packed_native.metal。
 * @param weights 原入口同名参数。
 * @param activation 原入口同名参数。
 * @param output 原入口同名参数。
 * @param status 原入口同名参数。
 * @param p 原入口同名参数。
 * @param domain 原入口同名参数。
 * @param group 原入口同名参数。
 * @param lane 原入口同名参数。
 * @param width 原入口同名参数。
 * @param size 原入口同名参数。
 * @param graph_root 原首错编号。
 * @param graph_previous 不可变前序状态。
 * @param graph_gate 原前序编号。
 */
kernel void engine_quantized_packed_native32_qwen_fused_msl400_v1(
    const device uchar* weights [[buffer(0)]], const device uchar* activation [[buffer(1)]],
    device uint* output [[buffer(2)]], device atomic_uint* status [[buffer(3)]],
    constant QuantizedParams& p [[buffer(4)]], device uint* domain [[buffer(5)]],
    uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]],
    uint width [[threads_per_simdgroup]], uint3 size [[threads_per_threadgroup]],
    device atomic_uint* graph_root [[buffer(20)]], const device atomic_uint* graph_previous [[buffer(21)]],
    constant QwenFusedGateParams& graph_gate [[buffer(22)]]) {
    if (!qwen_fused_predecessor_allows(graph_root, graph_previous, graph_gate)) {
        return;
    }

    if (!packed_native_begin(status, domain, p, group.x, lane, width, size)) {
        return;
    }
    bool safe = packed_scale_domain(weights, activation, p, p.first_row, group.x, lane, true);
    if (!safe) {
        if (lane == 0) {
            domain[group.x] = 1;
        }
        return;
    }
    packed_native_row(weights, activation, output, p, p.first_row, group.x, lane);
}

/** @brief 原engine_quantized_expert_native32_msl400_v1的独立守卫入口；计算体来自packed_native.metal。
 * @param weights 原入口同名参数。
 * @param activation 原入口同名参数。
 * @param output 原入口同名参数。
 * @param status 原入口同名参数。
 * @param p 原入口同名参数。
 * @param domain 原入口同名参数。
 * @param ids 原入口同名参数。
 * @param group 原入口同名参数。
 * @param lane 原入口同名参数。
 * @param width 原入口同名参数。
 * @param size 原入口同名参数。
 * @param graph_root 原首错编号。
 * @param graph_previous 不可变前序状态。
 * @param graph_gate 原前序编号。
 */
kernel void engine_quantized_expert_native32_qwen_fused_msl400_v1(
    const device uchar* weights [[buffer(0)]], const device uchar* activation [[buffer(1)]],
    device uint* output [[buffer(2)]], device atomic_uint* status [[buffer(3)]],
    constant ExpertProjectionParams& p [[buffer(4)]], device uint* domain [[buffer(5)]],
    const device uint* ids [[buffer(6)]], uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]], uint width [[threads_per_simdgroup]],
    uint3 size [[threads_per_threadgroup]], device atomic_uint* graph_root [[buffer(20)]],
    const device atomic_uint* graph_previous [[buffer(21)]], constant QwenFusedGateParams& graph_gate [[buffer(22)]]) {
    if (!qwen_fused_predecessor_allows(graph_root, graph_previous, graph_gate)) {
        return;
    }

    if (!packed_native_begin(status, domain, p.projection, group.x, lane, width, size)) {
        return;
    }
    uint first = 0;
    if (!packed_native_expert(status, p, ids, lane, first)) {
        return;
    }
    if (!packed_scale_domain(weights, activation, p.projection, first, group.x, lane, true)) {
        if (lane == 0) {
            domain[group.x] = 1;
        }
        return;
    }
    packed_native_row(weights, activation, output, p.projection, first, group.x, lane);
}

/** @brief 原engine_quantized_packed_simd32_ieee_msl400_v1的独立守卫入口；计算体来自matvec.metal。
 * @param weights 原入口同名参数。
 * @param activation 原入口同名参数。
 * @param output 原入口同名参数。
 * @param status 原入口同名参数。
 * @param p 原入口同名参数。
 * @param group 原入口同名参数。
 * @param lane 原入口同名参数。
 * @param width 原入口同名参数。
 * @param size 原入口同名参数。
 * @param graph_root 原首错编号。
 * @param graph_previous 不可变前序状态。
 * @param graph_gate 原前序编号。
 */
kernel void engine_quantized_packed_simd32_ieee_qwen_fused_msl400_v1(
    const device uchar* weights [[buffer(0)]], const device uchar* activation [[buffer(1)]],
    device uint* output [[buffer(2)]], device atomic_uint* status [[buffer(3)]],
    constant QuantizedParams& p [[buffer(4)]], uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]], uint width [[threads_per_simdgroup]],
    uint3 size [[threads_per_threadgroup]], device atomic_uint* graph_root [[buffer(20)]],
    const device atomic_uint* graph_previous [[buffer(21)]], constant QwenFusedGateParams& graph_gate [[buffer(22)]]) {
    if (!qwen_fused_predecessor_allows(graph_root, graph_previous, graph_gate)) {
        return;
    }

    if (width != 32 || size.x != 32 || size.y != 1 || size.z != 1) {
        if (lane == 0) {
            atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
        }
        return;
    }
    packed_simd32_ieee_row(weights, activation, output, status, p, group.x, lane, p.first_row);
}

/** @brief 原engine_quantized_expert_ieee_msl400_v1的独立守卫入口；计算体来自matvec.metal。
 * @param weights 原入口同名参数。
 * @param activation 原入口同名参数。
 * @param output 原入口同名参数。
 * @param status 原入口同名参数。
 * @param p 原入口同名参数。
 * @param ids 原入口同名参数。
 * @param group 原入口同名参数。
 * @param lane 原入口同名参数。
 * @param graph_root 原首错编号。
 * @param graph_previous 不可变前序状态。
 * @param graph_gate 原前序编号。
 */
kernel void engine_quantized_expert_ieee_qwen_fused_msl400_v1(
    const device uchar* weights [[buffer(0)]], const device uchar* activation [[buffer(1)]],
    device uint* output [[buffer(2)]], device atomic_uint* status [[buffer(3)]],
    constant ExpertProjectionParams& p [[buffer(4)]], const device uint* ids [[buffer(5)]],
    uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]],
    device atomic_uint* graph_root [[buffer(20)]], const device atomic_uint* graph_previous [[buffer(21)]],
    constant QwenFusedGateParams& graph_gate [[buffer(22)]]) {
    if (!qwen_fused_predecessor_allows(graph_root, graph_previous, graph_gate)) {
        return;
    }

    if (p.selected >= p.count || p.count == 0 || p.count > p.experts || p.experts > 256 || p.projection.rows == 0) {
        if (lane == 0) {
            atomic_fetch_or_explicit(status, 4u, memory_order_relaxed);
        }
        return;
    }
    const uint id = ids[p.selected];
    const ulong first = ulong(id) * p.projection.rows;
    if (id >= p.experts || first + p.projection.rows > 0xfffffffful) {
        if (lane == 0) {
            atomic_fetch_or_explicit(status, 4u, memory_order_relaxed);
        }
        return;
    }
    threadgroup int partials[64];
    packed_ieee_row(weights, activation, output, status, p.projection, group.x, lane, partials, uint(first));
}

/** @brief 原engine_reference_activation_table_f64_msl400_v1的独立守卫入口；计算体来自reference_math.metal。
 * @param input 原入口同名参数。
 * @param output 原入口同名参数。
 * @param status 原入口同名参数。
 * @param p 原入口同名参数。
 * @param index 原入口同名参数。
 * @param graph_root 原首错编号。
 * @param graph_previous 不可变前序状态。
 * @param graph_gate 原前序编号。
 */
kernel void engine_reference_activation_table_f64_qwen_fused_msl400_v1(
    const device uint* input [[buffer(0)]], device uint* output [[buffer(1)]], device atomic_uint* status [[buffer(2)]],
    constant ReferenceActivationParams& p [[buffer(3)]], uint index [[thread_position_in_grid]],
    device atomic_uint* graph_root [[buffer(20)]], const device atomic_uint* graph_previous [[buffer(21)]],
    constant QwenFusedGateParams& graph_gate [[buffer(22)]]) {
    if (!qwen_fused_predecessor_allows(graph_root, graph_previous, graph_gate)) {
        return;
    }

    if (index >= p.count) {
        return;
    }
    uint x = input[index], result = 0;
    bool valid = rms_finite(x);
    if (valid && (p.operation == 1 || p.operation == 6)) {
        valid = attention_less(0, x);
    }
    if (valid) {
        if (p.operation == 0) {
            result = reference_exp(x);
        } else if (p.operation == 1) {
            result = reference_log(x);
        } else if (p.operation == 2) {
            result = reference_silu(x, index < p.count - p.count % 4);
        } else if (p.operation == 3) {
            result = reference_sigmoid(x);
        } else if (p.operation == 4) {
            result = reference_softplus(x);
        } else if (p.operation == 5) {
            result = reference_q112_exp(x);
        } else if (p.operation == 6) {
            result = reference_q112_log(x);
        } else {
            valid = false;
        }
    }
    output[index] = result;
    if (!valid || !rms_finite(result)) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
    }
}

/** @brief 原engine_pointwise_f32_ieee_msl400_v1的独立守卫入口；计算体来自pointwise.metal。
 * @param left 原入口同名参数。
 * @param right 原入口同名参数。
 * @param output 原入口同名参数。
 * @param status 原入口同名参数。
 * @param p 原入口同名参数。
 * @param i 原入口同名参数。
 * @param graph_root 原首错编号。
 * @param graph_previous 不可变前序状态。
 * @param graph_gate 原前序编号。
 */
kernel void engine_pointwise_f32_ieee_qwen_fused_msl400_v1(
    const device uint* left [[buffer(0)]], const device uint* right [[buffer(1)]], device uint* output [[buffer(2)]],
    device atomic_uint* status [[buffer(3)]], constant PointwiseParams& p [[buffer(4)]],
    uint i [[thread_position_in_grid]], device atomic_uint* graph_root [[buffer(20)]],
    const device atomic_uint* graph_previous [[buffer(21)]], constant QwenFusedGateParams& graph_gate [[buffer(22)]]) {
    if (!qwen_fused_predecessor_allows(graph_root, graph_previous, graph_gate)) {
        return;
    }

    if (i >= p.count) {
        return;
    }
    tensor_pointwise_store<PointwiseWriteback::f32>(left, right, output, status, p, i);
}

/** @brief 原engine_routing_scale_f32_msl400_v1的独立守卫入口；计算体来自routing.metal。
 * @param input 原入口同名参数。
 * @param weights 原入口同名参数。
 * @param output 原入口同名参数。
 * @param status 原入口同名参数。
 * @param p 原入口同名参数。
 * @param index 原入口同名参数。
 * @param graph_root 原首错编号。
 * @param graph_previous 不可变前序状态。
 * @param graph_gate 原前序编号。
 */
kernel void engine_routing_scale_f32_qwen_fused_msl400_v1(
    const device uint* input [[buffer(0)]], const device uint* weights [[buffer(1)]], device uint* output [[buffer(2)]],
    device atomic_uint* status [[buffer(3)]], constant RoutingParams& p [[buffer(4)]],
    uint index [[thread_position_in_grid]], device atomic_uint* graph_root [[buffer(20)]],
    const device atomic_uint* graph_previous [[buffer(21)]], constant QwenFusedGateParams& graph_gate [[buffer(22)]]) {
    if (!qwen_fused_predecessor_allows(graph_root, graph_previous, graph_gate)) {
        return;
    }

    if (index >= p.count) {
        return;
    }
    const uint weight = weights[p.policy];
    if (index == 0) {
        for (uint i = 0; i < p.selected; ++i) {
            const uint value = weights[i];
            if (!rms_finite(value) || ((value >> 31) && (value & 0x7fffffffu)) || (value & 0x7fffffffu) > 0x3f800000u) {
                atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
            }
        }
    }
    bool valid = rms_finite(input[index]) && rms_finite(weight) && (!(weight >> 31) || !(weight & 0x7fffffffu)) &&
                 (weight & 0x7fffffffu) <= 0x3f800000u;
    output[index] = rms_multiply(input[index], weight, valid);
    if (!valid || !rms_finite(output[index])) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
    }
}

/** @brief 整图MoE的原前序守卫融合入口；原核计算体逐句保持。
 * @details 原生与回退共用同一不可变前序，当前投影状态不作为回退前序。
 * @param weights 原入口同名参数。
 * @param activation 原入口同名参数。
 * @param output 原入口同名参数。
 * @param status 原入口同名参数。
 * @param p 原入口同名参数。
 * @param domain 原入口同名参数。
 * @param ids 原入口同名参数。
 * @param group 原入口同名参数。
 * @param lane 原入口同名参数。
 * @param width 原入口同名参数。
 * @param size 原入口同名参数。
 * @param graph_root 原有序首错编号。
 * @param graph_previous 原不可变前序状态。
 * @param graph_gate 原前序检查点编号。
 */
kernel void engine_quantized_expert_exact_fallback32_qwen_fused_msl400_v1(
    const device uchar* weights [[buffer(0)]], const device uchar* activation [[buffer(1)]],
    device uint* output [[buffer(2)]], device atomic_uint* status [[buffer(3)]],
    constant ExpertProjectionParams& p [[buffer(4)]], const device uint* domain [[buffer(5)]],
    const device uint* ids [[buffer(6)]], uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]], uint width [[threads_per_simdgroup]],
    uint3 size [[threads_per_threadgroup]], device atomic_uint* graph_root [[buffer(20)]],
    const device atomic_uint* graph_previous [[buffer(21)]], constant QwenFusedGateParams& graph_gate [[buffer(22)]]) {
    if (!qwen_fused_predecessor_allows(graph_root, graph_previous, graph_gate)) {
        return;
    }

    if (group.x >= p.projection.rows || domain[group.x] == 0) {
        return;
    }
    uint first = 0;
    if (packed_native_expert(status, p, ids, lane, first)) {
        packed_native_fallback(
            weights, activation, output, status, p.projection, domain, first, group.x, lane, width, size);
    }
}

/** @brief 整图MoE的原前序守卫融合入口；原核计算体逐句保持。
 * @details 原生与回退共用同一不可变前序，当前投影状态不作为回退前序。
 * @param input 原入口同名参数。
 * @param output 原入口同名参数。
 * @param status 原入口同名参数。
 * @param p 原入口同名参数。
 * @param group 原入口同名参数。
 * @param lane 原入口同名参数。
 * @param simd 原入口同名参数。
 * @param size 原入口同名参数。
 * @param graph_root 原有序首错编号。
 * @param graph_previous 原不可变前序状态。
 * @param graph_gate 原前序检查点编号。
 */
kernel void engine_activation_q8_simd32_ieee_qwen_fused_msl400_v1(
    const device uint* input [[buffer(0)]], device uchar* output [[buffer(1)]],
    device atomic_uint* status [[buffer(2)]], constant QuantizedParams& p [[buffer(3)]],
    uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]], uint3 size [[threads_per_threadgroup]],
    device atomic_uint* graph_root [[buffer(20)]], const device atomic_uint* graph_previous [[buffer(21)]],
    constant QwenFusedGateParams& graph_gate [[buffer(22)]]) {
    if (!qwen_fused_predecessor_allows(graph_root, graph_previous, graph_gate)) {
        return;
    }

    if (size.x != 64 || size.y != 1 || size.z != 1 || group.y || group.z) {
        if (!lane && !simd) {
            atomic_fetch_or_explicit(status, 2u, memory_order_relaxed);
        }
        return;
    }
    const ulong block = ulong(group.x) * 2 + simd;
    if (block >= p.blocks) {
        return;
    }
    const uint width = p.type == 0 ? 32u : 256u, bytes = p.type == 0 ? 34u : 292u;
    device uchar* target = output + block * bytes;
    for (uint i = lane; i < bytes; i += 32) {
        target[i] = 0;
    }
    // byte清零的写者与后续half/uint尺度写者不同，显式发布后才能覆写尺度和数据码。
    simdgroup_barrier(mem_flags::mem_device);
    uint magnitude = 0, first = 0xffffffffu;
    bool valid = true;
    for (uint i = lane; i < width; i += 32) {
        const uint bits = input[block * width + i], value = bits & 0x7fffffffu;
        valid = valid && value < 0x7f800000u;
        if (value > magnitude || (value == magnitude && i < first)) {
            magnitude = value;
            first = i;
        }
    }
    if (simd_any(!valid)) {
        if (!lane) {
            atomic_fetch_or_explicit(status, 2u, memory_order_relaxed);
        }
        return;
    }
    const uint maximum = simd_max(magnitude);
    first = simd_min(magnitude == maximum ? first : 0xffffffffu);
    if (!maximum) {
        return;
    }
    uint scale = 0, inverse = 0;
    if (!lane) {
        if (p.type == 0) {
            scale = activation_divide(maximum, 0x42fe0000u);
            inverse = scale ? activation_divide(0x3f800000u, scale) : 0;
            const ushort half_scale = activation_half(scale);
            valid = (inverse & 0x7f800000u) != 0x7f800000u && (half_scale & 0x7c00u) != 0x7c00u;
            reinterpret_cast<device ushort*>(target)[0] = half_scale;
        } else {
            inverse = activation_divide(0xc2fe0000u, input[block * width + first]);
            valid = (inverse & 0x7f800000u) != 0x7f800000u;
            if (valid) {
                scale = activation_divide(0x3f800000u, inverse);
            }
            reinterpret_cast<device uint*>(target)[0] = scale;
        }
    }
    inverse = simd_shuffle(inverse, 0);
    const bool scale_valid = !simd_any(!valid);
    int codes[8] = {};
    if (scale_valid) {
        device char* output_codes = reinterpret_cast<device char*>(target + (p.type == 0 ? 2 : 4));
        for (uint i = lane; i < width; i += 32) {
            const uint product = activation_multiply(input[block * width + i], inverse);
            codes[i / 32] = activation_code(product, valid);
            output_codes[i] = char(codes[i / 32]);
        }
    }
    if (simd_any(!valid)) {
        // 原核任一码拒绝时整块清零；必须先结束所有尺度/码写，避免晚写覆盖清零结果。
        simdgroup_barrier(mem_flags::mem_device);
        for (uint i = lane; i < bytes; i += 32) {
            target[i] = 0;
        }
        if (!lane) {
            atomic_fetch_or_explicit(status, 2u, memory_order_relaxed);
        }
        return;
    }
    if (p.type != 0) {
        for (uint i = 0; i < 8; ++i) {
            const int lower = simd_sum(lane < 16 ? codes[i] : 0);
            const int upper = simd_sum(lane >= 16 ? codes[i] : 0);
            if (!lane) {
                reinterpret_cast<device short*>(target + 260)[2 * i] = short(lower);
                reinterpret_cast<device short*>(target + 260)[2 * i + 1] = short(upper);
            }
        }
    }
}

/** @brief 联合原生投影共用计算体；任一槽/分支不安全时开启原512×2×8精确回退。
 * @tparam Scheduled 是否生成条件网格。 @copydetails engine_quantized_experts_gate_up_native32_qwen_joint_msl400_v1
 * @param geometry 预清零的独占12字节间接网格，旧入口不访问。
 */
template <bool Scheduled>
void qwen_joint_native_dispatch(const device uchar* gate_weights, const device uchar* activation,
                                device uint* gate_output, device atomic_uint* statuses,
                                constant ExpertProjectionParams* specs, device uint* domains, const device uint* ids,
                                const device uchar* up_weights, device uint* up_output, uint3 group, uint lane,
                                uint width, uint3 size, device atomic_uint* graph_root,
                                const device atomic_uint* graph_previous, constant QwenFusedGateParams& graph_gate,
                                device atomic_uint* geometry) {
    if (!qwen_fused_predecessor_allows(graph_root, graph_previous, graph_gate) || group.y >= 2 || group.z >= 8) {
        return;
    }
    if (Scheduled && group.x == 0 && group.y == 0 && group.z == 0 && lane == 0) {
        atomic_store_explicit(geometry + 1, 2u, memory_order_relaxed);
        atomic_store_explicit(geometry + 2, 8u, memory_order_relaxed);
    }
    constant ExpertProjectionParams& p = specs[group.z];
    device atomic_uint* status = statuses + group.z * 2 + group.y;
    device uint* domain = domains + (group.z * 2 + group.y) * 512;
    const device uchar* weights = group.y == 0 ? gate_weights : up_weights;
    device uint* output = (group.y == 0 ? gate_output : up_output) + group.z * 512;
    if (!packed_native_begin(status, domain, p.projection, group.x, lane, width, size)) {
        return;
    }
    uint first = 0;
    if (!packed_native_expert(status, p, ids, lane, first)) {
        return;
    }
    if (!packed_scale_domain(weights, activation, p.projection, first, group.x, lane, true)) {
        if (lane == 0) {
            domain[group.x] = 1;
            if (Scheduled) {
                atomic_store_explicit(geometry, 512u, memory_order_relaxed);
            }
        }
        return;
    }
    packed_native_row(weights, activation, output, p.projection, first, group.x, lane);
}

/** @brief 八槽gate/up联合原生投影；只写临时状态，不提前发布任何未来槽错误。
 * @param gate_weights gate原Q4_K权重。 @param activation 原已量化输入。
 * @param gate_output 八槽gate临时输出。 @param statuses 槽优先、分支次优先的16个独立状态。
 * @param specs 八槽原参数。 @param domains 同顺序的逐行域。
 * @param ids GPU选择编号。 @param up_weights up原Q4_K权重。 @param up_output 八槽up临时输出。
 * @param group 行、分支、槽的三维位置。 @param lane SIMD线程。 @param width SIMD宽度。
 * @param size 原线程组几何。 @param graph_root 已发布首错。 @param graph_previous 批次不可变前序。
 * @param graph_gate 原前序编号。
 */
kernel void engine_quantized_experts_gate_up_native32_qwen_joint_msl400_v1(
    const device uchar* gate_weights [[buffer(0)]], const device uchar* activation [[buffer(1)]],
    device uint* gate_output [[buffer(2)]], device atomic_uint* statuses [[buffer(3)]],
    constant ExpertProjectionParams* specs [[buffer(4)]], device uint* domains [[buffer(5)]],
    const device uint* ids [[buffer(6)]], const device uchar* up_weights [[buffer(7)]],
    device uint* up_output [[buffer(8)]], uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]], uint width [[threads_per_simdgroup]],
    uint3 size [[threads_per_threadgroup]], device atomic_uint* graph_root [[buffer(20)]],
    const device atomic_uint* graph_previous [[buffer(21)]], constant QwenFusedGateParams& graph_gate [[buffer(22)]]) {
    qwen_joint_native_dispatch<false>(gate_weights,
                                      activation,
                                      gate_output,
                                      statuses,
                                      specs,
                                      domains,
                                      ids,
                                      up_weights,
                                      up_output,
                                      group,
                                      lane,
                                      width,
                                      size,
                                      graph_root,
                                      graph_previous,
                                      graph_gate,
                                      reinterpret_cast<device atomic_uint*>(domains));
}

/** @brief 联合投影逐行精确回退；只读原生域与批次前序，不消费批内其他分支状态。
 * @param gate_weights gate权重。 @param activation 原已量化输入。 @param gate_output gate临时输出。
 * @param statuses 独立分支状态。 @param specs 原参数。 @param domains 完整逐行域。
 * @param ids GPU编号。 @param up_weights up权重。 @param up_output up临时输出。
 * @param group 行、分支、槽位置。 @param lane SIMD线程。 @param width SIMD宽度。
 * @param size 线程组几何。 @param graph_root 已发布首错。 @param graph_previous 批次前序。
 * @param graph_gate 原前序编号。
 */
kernel void engine_quantized_experts_gate_up_exact_fallback32_qwen_joint_msl400_v1(
    const device uchar* gate_weights [[buffer(0)]], const device uchar* activation [[buffer(1)]],
    device uint* gate_output [[buffer(2)]], device atomic_uint* statuses [[buffer(3)]],
    constant ExpertProjectionParams* specs [[buffer(4)]], const device uint* domains [[buffer(5)]],
    const device uint* ids [[buffer(6)]], const device uchar* up_weights [[buffer(7)]],
    device uint* up_output [[buffer(8)]], uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]], uint width [[threads_per_simdgroup]],
    uint3 size [[threads_per_threadgroup]], device atomic_uint* graph_root [[buffer(20)]],
    const device atomic_uint* graph_previous [[buffer(21)]], constant QwenFusedGateParams& graph_gate [[buffer(22)]]) {
    if (!qwen_fused_predecessor_allows(graph_root, graph_previous, graph_gate) || group.y >= 2 || group.z >= 8) {
        return;
    }
    constant ExpertProjectionParams& p = specs[group.z];
    device atomic_uint* status = statuses + group.z * 2 + group.y;
    const device uint* domain = domains + (group.z * 2 + group.y) * 512;
    if (group.x >= p.projection.rows || domain[group.x] == 0) {
        return;
    }
    uint first = 0;
    if (packed_native_expert(status, p, ids, lane, first)) {
        packed_native_fallback(group.y == 0 ? gate_weights : up_weights,
                               activation,
                               (group.y == 0 ? gate_output : up_output) + group.z * 512,
                               status,
                               p.projection,
                               domain,
                               first,
                               group.x,
                               lane,
                               width,
                               size);
    }
}

/** @brief 原逻辑位置的两个检查点及固定512行。 */
struct QwenJointConsumeParams {
    uint gate;        ///< gate原检查点编号。
    uint up;          ///< up原检查点编号。
    uint rows;        ///< 固定512。
    uint reserved[5]; ///< 固定零。
};
static_assert(sizeof(QwenJointConsumeParams) == 32);
/** @brief 到达原槽时消费gate再up状态，成功才复制完整临时输出。
 * @details 更早的down等失败由前序先发布；未来槽状态不参与此核。失败不写输出及已提交状态。
 * @param statuses 本槽两个不可变临时状态。 @param gates 本槽gate512行。 @param ups 本槽up512行。
 * @param gate_output 后续gate输入。 @param up_output 后续up输入。
 * @param gate_status 原gate检查点状态。 @param up_status 原up检查点状态。
 * @param p 检查点编号。 @param lane 组内线程。 @param graph_root 已发布首错。
 * @param graph_previous 原逻辑前序。 @param graph_gate 原前序编号。
 */
kernel void engine_qwen_joint_pair_consume_msl400_v1(
    const device atomic_uint* statuses [[buffer(0)]], const device uint* gates [[buffer(1)]],
    const device uint* ups [[buffer(2)]], device uint* gate_output [[buffer(3)]], device uint* up_output [[buffer(4)]],
    device atomic_uint* gate_status [[buffer(5)]], device atomic_uint* up_status [[buffer(6)]],
    constant QwenJointConsumeParams& p [[buffer(7)]], uint lane [[thread_index_in_threadgroup]],
    device atomic_uint* graph_root [[buffer(20)]], const device atomic_uint* graph_previous [[buffer(21)]],
    constant QwenFusedGateParams& graph_gate [[buffer(22)]]) {
    if (!qwen_fused_predecessor_allows(graph_root, graph_previous, graph_gate)) {
        return;
    }
    const uint gate = atomic_load_explicit(statuses, memory_order_relaxed);
    const uint up = atomic_load_explicit(statuses + 1, memory_order_relaxed);
    if (gate != 0 || up != 0) {
        if (lane == 0) {
            atomic_store_explicit(gate != 0 ? gate_status : up_status, gate != 0 ? gate : up, memory_order_relaxed);
            atomic_store_explicit(graph_root, gate != 0 ? p.gate : p.up, memory_order_relaxed);
        }
        return;
    }
    for (uint row = lane; row < p.rows; row += 64) {
        gate_output[row] = gates[row];
        up_output[row] = ups[row];
    }
}

/** @brief Q8块并行投影的原不可变前序入口。
 * @copydetails engine_quantized_q8_scheduled_native128_msl400_v1
 * @param graph_root 原首错。 @param graph_previous 不可变前序。 @param graph_gate 原前序编号。
 */
kernel void engine_quantized_q8_scheduled_native128_qwen_fused_msl400_v1(
    const device uchar* weights [[buffer(0)]], const device uchar* activation [[buffer(1)]],
    device uint* output [[buffer(2)]], device atomic_uint* status [[buffer(3)]],
    constant QuantizedParams& p [[buffer(4)]], device uint* domain [[buffer(5)]],
    device atomic_uint* geometry [[buffer(6)]], uint3 group [[threadgroup_position_in_grid]],
    uint index [[thread_index_in_threadgroup]], uint width [[threads_per_simdgroup]],
    uint3 size [[threads_per_threadgroup]], device atomic_uint* graph_root [[buffer(20)]],
    const device atomic_uint* graph_previous [[buffer(21)]], constant QwenFusedGateParams& graph_gate [[buffer(22)]]) {
    threadgroup uint initial_status, safe_flags[4];
    threadgroup int dots[256];
    threadgroup float scales[256];
    if (qwen_fused_predecessor_allows(graph_root, graph_previous, graph_gate)) {
        packed_q8_native_dispatch128(weights,
                                     activation,
                                     output,
                                     status,
                                     p,
                                     domain,
                                     geometry,
                                     group,
                                     index,
                                     width,
                                     size,
                                     initial_status,
                                     safe_flags,
                                     dots,
                                     scales);
    }
}
