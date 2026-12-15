/** @file
 * @brief 八槽MoE完整专家流水；仅写独占临时数据，原逻辑位置统一消费错误。
 * @details 在qwen_fused_graph.metal之后包含；固定512/2048维、Q4_K/Q5_K及MSL4精确数学。
 */

/** @brief 无并列Top8的协作路由；不支持或证明失败时由原完整路由重做，不发布数值错误。
 * @param logits 原256项分数。 @param probabilities 完整概率。 @param weights 原顺序八权重。
 * @param ids 原顺序专家编号。 @param status 原检查点，错误交给精确回退。
 * @param p 原路由参数。 @param fallback 原128线程路由的间接网格，成功时X为零。
 * @param lane 组内线程。 @param width SIMD宽度。 @param size 组尺寸。
 * @param graph_root 原首错。 @param graph_previous 不可变前序。 @param graph_gate 前序编号。
 * @details 仅当每次最大值只有一个编号时省略全量排序；任一并列均执行原LLVM23排序。
 * 保留原指数、相邻四项F32树、顺序F64总和/倒数及选中和；归一化和八次选择并行。
 */
kernel void engine_qwen_routing_top8_unique_msl400_v1(
    const device uint* logits [[buffer(0)]], device uint* probabilities [[buffer(1)]],
    device uint* weights [[buffer(2)]], device uint* ids [[buffer(3)]], device atomic_uint* status [[buffer(4)]],
    constant RoutingParams& p [[buffer(5)]], device uint* fallback [[buffer(6)]],
    uint lane [[thread_index_in_threadgroup]], uint width [[threads_per_simdgroup]],
    uint3 size [[threads_per_threadgroup]], device atomic_uint* graph_root [[buffer(20)]],
    const device atomic_uint* graph_previous [[buffer(21)]], constant QwenFusedGateParams& graph_gate [[buffer(22)]]) {
    if (!lane) {
        fallback[0] = 0;
        fallback[1] = fallback[2] = 1;
    }
    if (!qwen_fused_predecessor_allows(graph_root, graph_previous, graph_gate)) {
        return;
    }
    if (!lane) {
        fallback[0] = 1;
    }
    if (size.x != 128 || size.y != 1 || size.z != 1 || width != 32 || p.count != 256 || p.selected != 8) {
        return;
    }
    threadgroup QwenTop8Scratch scratch;
    const bool accepted = qwen_route_top8_unique(logits, probabilities, weights, ids, lane, scratch);
    if (!lane && accepted) {
        fallback[0] = 0;
    }
}

/** @brief 检查同槽已完成阶段；不读取正在执行阶段的并行错误字。
 * @param pair 十六个gate/up状态。 @param stages 五阶段各八状态。
 * @param slot 当前槽。 @param count 已完成阶段数。 @return 是否可读取输入。 */
bool qwen_pipeline_ready(const device atomic_uint* pair, const device atomic_uint* stages, uint slot, uint count) {
    uint code = 0;
    if (simd_is_first()) {
        code = atomic_load_explicit(pair + slot * 2, memory_order_relaxed) |
               atomic_load_explicit(pair + slot * 2 + 1, memory_order_relaxed);
        for (uint stage = 0; stage < count; ++stage) {
            code |= atomic_load_explicit(stages + stage * 8 + slot, memory_order_relaxed);
        }
    }
    return simd_broadcast_first(code) == 0;
}

/** @brief 八个SIMD并行原SiLU／乘法，再由首SIMD完成完整Q8_K量化。
 * @param gates 八槽gate。 @param ups 八槽up。 @param pair 已完成投影状态。
 * @param stages 五阶段本地状态；仅当前前三阶段写入。 @param output 八槽各两块584B。
 * @param group 块及槽。 @param tid 组内线程。 @param width SIMD宽度。 @param size 几何。
 * @param graph_root 已发布首错。 @param graph_previous 批次不可变前序。 @param graph_gate 前序编号。 */
kernel void engine_qwen_moe_pipeline_activation_msl400_v1(
    const device uint* gates [[buffer(0)]], const device uint* ups [[buffer(1)]],
    const device atomic_uint* pair [[buffer(2)]], device atomic_uint* stages [[buffer(3)]],
    device uchar* output [[buffer(4)]], uint3 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint width [[threads_per_simdgroup]],
    uint3 size [[threads_per_threadgroup]], device atomic_uint* graph_root [[buffer(20)]],
    const device atomic_uint* graph_previous [[buffer(21)]], constant QwenFusedGateParams& graph_gate [[buffer(22)]]) {
    if (!qwen_fused_predecessor_allows(graph_root, graph_previous, graph_gate) || group.z >= 8) {
        return;
    }
    const uint slot = group.z, lane = tid % 32, simd = tid / 32;
    if (size.x != 256 || size.y != 1 || size.z != 1 || width != 32 || group.y || group.x >= 2) {
        if (!tid) {
            atomic_fetch_or_explicit(stages + slot, 1u, memory_order_relaxed);
        }
        return;
    }
    if (!qwen_pipeline_ready(pair, stages, slot, 0)) {
        return;
    }
    threadgroup uint products[256];
    threadgroup uint failures[16];
    const uint x = gates[slot * 512 + group.x * 256 + tid];
    const uint up = ups[slot * 512 + group.x * 256 + tid];
    uint silu = 0;
    bool silu_valid = rms_finite(x), multiply_valid = true;
    if (silu_valid) {
        silu = reference_silu(x, true);
        silu_valid = rms_finite(silu);
    }
    products[tid] = rms_multiply(up, silu, multiply_valid);
    const bool silu_failed = simd_any(!silu_valid), multiply_failed = simd_any(!multiply_valid);
    if (!lane) {
        failures[simd] = uint(silu_failed);
        failures[8 + simd] = uint(multiply_failed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd) {
        return;
    }
    const bool any_silu_failed = simd_any(lane < 8 ? failures[lane] != 0 : false);
    const bool any_multiply_failed = simd_any(lane < 8 ? failures[8 + lane] != 0 : false);
    if (any_silu_failed || any_multiply_failed) {
        if (!lane) {
            if (any_silu_failed) {
                atomic_fetch_or_explicit(stages + slot, 1u, memory_order_relaxed);
            }
            if (any_multiply_failed) {
                atomic_fetch_or_explicit(stages + 8 + slot, 1u, memory_order_relaxed);
            }
        }
        return;
    }
    uint values[8];
    uint magnitude = 0, first = 0xffffffffu;
    for (uint part = 0; part < 8; ++part) {
        const uint i = part * 32 + lane;
        values[part] = products[i];
        const uint m = values[part] & 0x7fffffffu;
        if (m > magnitude || (m == magnitude && i < first)) {
            magnitude = m;
            first = i;
        }
    }
    device uchar* target = output + slot * 584 + group.x * 292;
    for (uint i = lane; i < 292; i += 32) {
        target[i] = 0;
    }
    simdgroup_barrier(mem_flags::mem_device);
    const uint maximum = simd_max(magnitude);
    first = simd_min(magnitude == maximum ? first : 0xffffffffu);
    if (!maximum) {
        return;
    }
    const uint selected = simd_shuffle(values[first / 32], first % 32);
    uint inverse = 0;
    bool valid = true;
    if (!lane) {
        inverse = activation_divide(0xc2fe0000u, selected);
        valid = (inverse & 0x7f800000u) != 0x7f800000u;
        if (valid) {
            reinterpret_cast<device uint*>(target)[0] = activation_divide(0x3f800000u, inverse);
        }
    }
    inverse = simd_shuffle(inverse, 0);
    int codes[8] = {};
    if (!simd_any(!valid)) {
        for (uint part = 0; part < 8; ++part) {
            codes[part] = activation_code(activation_multiply(values[part], inverse), valid);
            reinterpret_cast<device char*>(target + 4)[part * 32 + lane] = char(codes[part]);
        }
    }
    if (simd_any(!valid)) {
        simdgroup_barrier(mem_flags::mem_device);
        for (uint i = lane; i < 292; i += 32) {
            target[i] = 0;
        }
        if (!lane) {
            atomic_fetch_or_explicit(stages + 16 + slot, 2u, memory_order_relaxed);
        }
        return;
    }
    for (uint part = 0; part < 8; ++part) {
        const int lower = simd_sum(lane < 16 ? codes[part] : 0);
        const int upper = simd_sum(lane >= 16 ? codes[part] : 0);
        if (!lane) {
            reinterpret_cast<device short*>(target + 260)[part * 2] = short(lower);
            reinterpret_cast<device short*>(target + 260)[part * 2 + 1] = short(upper);
        }
    }
}

/** @brief 原down已写当前行后执行一次独立舍入缩放；失败只写缩放阶段状态。
 * @param output 当前槽原down位及就地缩放结果。 @param weights 原八路由权重。
 * @param status 本槽缩放状态。 @param slot 原槽。 @param row 当前行。 */
void qwen_pipeline_scale(device uint* output, const device uint* weights, device atomic_uint* status, uint slot,
                         uint row) {
    if (!row) {
        for (uint i = 0; i < 8; ++i) {
            const uint w = weights[i];
            if (!rms_finite(w) || ((w >> 31) && (w & 0x7fffffffu)) || (w & 0x7fffffffu) > 0x3f800000u) {
                atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
            }
        }
    }
    const uint w = weights[slot];
    bool valid = rms_finite(output[row]) && rms_finite(w) && (!(w >> 31) || !(w & 0x7fffffffu)) &&
                 (w & 0x7fffffffu) <= 0x3f800000u;
    output[row] = rms_multiply(output[row], w, valid);
    if (!valid || !rms_finite(output[row])) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
    }
}

/** @brief 两种down派发共用实现；回退从不读取未成功写入的行。
 * @tparam Fallback 是否原精确逐行回退。 @tparam Scheduled 是否生成GPU条件回退网格。
 * @param weights 原Q5_K权重。 @param activation 八槽Q8_K。 @param output 八槽缩放结果。
 * @param stages 五阶段状态。 @param specs 八槽原参数。 @param domains 八槽逐行域。
 * @param ids GPU专家编号。 @param routing 路由权重。 @param pair 已完成联合投影状态。
 * @param group 行及槽。 @param lane SIMD线程。 @param width SIMD宽度。 @param size 几何。
 * @param geometry 调用方预清X的12字节网格，旧入口不访问。 */
template <bool Fallback, bool Scheduled = false>
void qwen_pipeline_down(const device uchar* weights, const device uchar* activation, device uint* output,
                        device atomic_uint* stages, constant ExpertProjectionParams* specs, device uint* domains,
                        const device uint* ids, const device uint* routing, const device atomic_uint* pair, uint3 group,
                        uint lane, uint width, uint3 size, device atomic_uint* geometry) {
    if (group.z >= 8) {
        return;
    }
    if (Scheduled && group.x == 0 && group.y == 0 && group.z == 0 && lane == 0) {
        atomic_store_explicit(geometry + 1, 1u, memory_order_relaxed);
        atomic_store_explicit(geometry + 2, 8u, memory_order_relaxed);
    }
    const uint slot = group.z, row = group.x;
    device atomic_uint* status = stages + 24 + slot;
    if (row >= 2048) {
        return;
    }
    device uint* domain = domains + slot * 2048;
    if (!Fallback && !lane) {
        domain[row] = 0;
    }
    constant ExpertProjectionParams& p = specs[slot];
    if (group.y || width != 32 || size.x != 32 || size.y != 1 || size.z != 1 || p.projection.rows != 2048 ||
        p.projection.blocks != 2 || p.projection.type != 2 || p.projection.first_row || p.selected != slot ||
        p.count != 8 || p.experts != 256) {
        if (!lane) {
            atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
        }
        return;
    }
    if (!qwen_pipeline_ready(pair, stages, slot, 3) || (Fallback && !domain[row])) {
        return;
    }
    if (Fallback && domain[row] != 1) {
        if (!lane) {
            atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
        }
        return;
    }
    uint first = 0;
    if (!packed_native_expert(status, p, ids, lane, first)) {
        return;
    }
    const device uchar* input = activation + slot * 584;
    device uint* target = output + slot * 2048;
    if (!packed_scale_domain(weights, input, p.projection, first, row, lane, !Fallback)) {
        if (!lane) {
            if (Fallback) {
                atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
            } else {
                domain[row] = 1;
                if (Scheduled) {
                    atomic_store_explicit(geometry, 2048u, memory_order_relaxed);
                }
            }
        }
        return;
    }
    if (Fallback) {
        packed_simd32_ieee_row(weights, input, target, status, p.projection, row, lane, first);
    } else {
        packed_native_row(weights, input, target, p.projection, first, row, lane);
    }
    if (!lane) {
        qwen_pipeline_scale(target, routing, stages + 32 + slot, slot, row);
    }
}

/** @brief 批量down原生入口；参数槽与回退相同。
 * @param weights 权重。 @param activation 激活。 @param output 临时输出。 @param stages 本地状态。
 * @param specs 八槽参数。 @param domains 逐行域。 @param ids 专家编号。 @param routing 路由权重。
 * @param pair 投影状态。 @param group 行及槽。 @param lane SIMD线程。 @param width SIMD宽度。
 * @param size 几何。 @param graph_root 已发布首错。 @param graph_previous 不可变前序。 @param graph_gate 前序编号。 */
kernel void engine_qwen_moe_pipeline_down_native32_msl400_v1(
    const device uchar* weights [[buffer(0)]], const device uchar* activation [[buffer(1)]],
    device uint* output [[buffer(2)]], device atomic_uint* stages [[buffer(3)]],
    constant ExpertProjectionParams* specs [[buffer(4)]], device uint* domains [[buffer(5)]],
    const device uint* ids [[buffer(6)]], const device uint* routing [[buffer(7)]],
    const device atomic_uint* pair [[buffer(8)]], uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]], uint width [[threads_per_simdgroup]],
    uint3 size [[threads_per_threadgroup]], device atomic_uint* graph_root [[buffer(20)]],
    const device atomic_uint* graph_previous [[buffer(21)]], constant QwenFusedGateParams& graph_gate [[buffer(22)]]) {
    if (qwen_fused_predecessor_allows(graph_root, graph_previous, graph_gate)) {
        qwen_pipeline_down<false>(weights,
                                  activation,
                                  output,
                                  stages,
                                  specs,
                                  domains,
                                  ids,
                                  routing,
                                  pair,
                                  group,
                                  lane,
                                  width,
                                  size,
                                  reinterpret_cast<device atomic_uint*>(domains));
    }
}

/** @brief 批量down精确回退；全部输入和守卫同原生入口。
 * @param weights 权重。 @param activation 激活。 @param output 临时输出。 @param stages 本地状态。
 * @param specs 八槽参数。 @param domains 逐行域。 @param ids 专家编号。 @param routing 路由权重。
 * @param pair 投影状态。 @param group 行及槽。 @param lane SIMD线程。 @param width SIMD宽度。
 * @param size 几何。 @param graph_root 已发布首错。 @param graph_previous 不可变前序。 @param graph_gate 前序编号。 */
kernel void engine_qwen_moe_pipeline_down_fallback32_msl400_v1(
    const device uchar* weights [[buffer(0)]], const device uchar* activation [[buffer(1)]],
    device uint* output [[buffer(2)]], device atomic_uint* stages [[buffer(3)]],
    constant ExpertProjectionParams* specs [[buffer(4)]], device uint* domains [[buffer(5)]],
    const device uint* ids [[buffer(6)]], const device uint* routing [[buffer(7)]],
    const device atomic_uint* pair [[buffer(8)]], uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]], uint width [[threads_per_simdgroup]],
    uint3 size [[threads_per_threadgroup]], device atomic_uint* graph_root [[buffer(20)]],
    const device atomic_uint* graph_previous [[buffer(21)]], constant QwenFusedGateParams& graph_gate [[buffer(22)]]) {
    if (qwen_fused_predecessor_allows(graph_root, graph_previous, graph_gate)) {
        qwen_pipeline_down<true>(weights,
                                 activation,
                                 output,
                                 stages,
                                 specs,
                                 domains,
                                 ids,
                                 routing,
                                 pair,
                                 group,
                                 lane,
                                 width,
                                 size,
                                 reinterpret_cast<device atomic_uint*>(domains));
    }
}

/** @brief 原槽检查点编号和固定消费槽；八个检查点在主机按原顺序连续分配。 */
struct QwenPipelineConsumeParams {
    uint first;       ///< 原gate检查点编号。
    uint slot;        ///< 原专家槽0..7。
    uint reserved[6]; ///< 固定零。
};
static_assert(sizeof(QwenPipelineConsumeParams) == 32);

/** @brief 有序消费七本地状态；无错后执行原2048项加法，保持首错及舍入顺序。
 * @param pair gate/up状态。 @param stages 五阶段状态。 @param scaled 本槽缩放结果。
 * @param routed 原累加值。 @param output 新累加值。 @param checkpoints 原八状态。
 * @param p 原编号及槽。 @param position 三维输出索引，X覆盖原2048行。 @param size 几何。
 * @param graph_root 已发布首错。 @param graph_previous 原逻辑前序。 @param graph_gate 前序编号。 */
kernel void engine_qwen_moe_pipeline_consume_msl400_v1(
    const device atomic_uint* pair [[buffer(0)]], const device atomic_uint* stages [[buffer(1)]],
    const device uint* scaled [[buffer(2)]], const device uint* routed [[buffer(3)]], device uint* output [[buffer(4)]],
    device atomic_uint* checkpoints [[buffer(5)]], constant QwenPipelineConsumeParams& p [[buffer(6)]],
    uint3 position [[thread_position_in_grid]], uint3 size [[threads_per_threadgroup]],
    device atomic_uint* graph_root [[buffer(20)]], const device atomic_uint* graph_previous [[buffer(21)]],
    constant QwenFusedGateParams& graph_gate [[buffer(22)]]) {
    if (!qwen_fused_predecessor_allows(graph_root, graph_previous, graph_gate)) {
        return;
    }
    if (position.y || position.z) {
        return;
    }
    const uint index = position.x;
    if (p.slot >= 8 || size.x != 64 || size.y != 1 || size.z != 1) {
        if (!index) {
            atomic_store_explicit(checkpoints, 1u, memory_order_relaxed);
            atomic_store_explicit(graph_root, p.first, memory_order_relaxed);
        }
        return;
    }
    for (uint stage = 0; stage < 7; ++stage) {
        // 沿用前序守卫的活跃线程广播协议，不假定物理lane0总是活跃。
        uint code = 0;
        if (simd_is_first()) {
            code = atomic_load_explicit(stage < 2 ? pair + p.slot * 2 + stage : stages + (stage - 2) * 8 + p.slot,
                                        memory_order_relaxed);
        }
        code = simd_broadcast_first(code);
        if (code) {
            if (!index) {
                atomic_store_explicit(checkpoints + stage, code, memory_order_relaxed);
                atomic_store_explicit(graph_root, p.first + stage, memory_order_relaxed);
            }
            return;
        }
    }
    for (uint row = index; row < 2048; row += 2048) {
        bool valid = true;
        const uint value = rms_add(routed[row], scaled[row], valid);
        if (!valid) {
            atomic_fetch_or_explicit(checkpoints + 7, 1u, memory_order_relaxed);
        } else {
            output[row] = value;
        }
    }
}
