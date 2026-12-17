/** @file
 * @brief 完整Qwen MoE图的GPU错误守卫；仅写间接派发尺寸，不读取任何推理数据。
 */
/** @brief 32字节控制参数，previous为前一逻辑检查点编号加一，零表示图首。
 */
struct QwenGraphGateParams {
    uint previous;    ///< 前一检查点编号加一，不存放错误位。
    uint x;           ///< 目标线程组数X。
    uint y;           ///< 目标线程组数Y。
    uint z;           ///< 目标线程组数Z。
    uint reserved[4]; ///< 普通守卫为零；尾融合守卫0/1为较早的缩放／合并编号。
};
static_assert(sizeof(QwenGraphGateParams) == 32);
/** @brief 单线程保存首次失败检查点；错误后的派发维度全部置零，原完整错误字不变。
 * @param root 首次失败检查点编号。 @param previous 原完整状态字。 @param args 三个U32间接参数。
 * @param p 已验证的编号及目标几何。 */
kernel void engine_qwen_moe_dispatch_guard_msl400_v1(device atomic_uint* root [[buffer(0)]],
                                                     const device atomic_uint* previous [[buffer(1)]],
                                                     device uint* args [[buffer(2)]],
                                                     constant QwenGraphGateParams& p [[buffer(3)]]) {
    uint failed = atomic_load_explicit(root, memory_order_relaxed);
    if (failed == 0 && p.previous != 0 && atomic_load_explicit(previous, memory_order_relaxed) != 0) {
        failed = p.previous;
        atomic_store_explicit(root, failed, memory_order_relaxed);
    }
    args[0] = failed ? 0 : p.x;
    args[1] = failed ? 0 : p.y;
    args[2] = failed ? 0 : p.z;
}
/** @brief 图内正零初始累加器，不读取未初始化的输入。
 * @param output 独占输出位。 @param count 元素数。 @param index 逻辑元素号。 */
kernel void engine_qwen_moe_zero_msl400_v1(device uint* output [[buffer(0)]], constant uint& count [[buffer(1)]],
                                           uint index [[thread_position_in_grid]]) {
    if (index < count) {
        output[index] = 0;
    }
}

/** @brief 原前序优先，再按逻辑投影顺序读取完整错误字。 */
inline uint
qwen_projection_group_failure(const device uint* previous, const device atomic_uint* s0, const device atomic_uint* s1,
                              const device atomic_uint* s2, const device atomic_uint* s3, constant uint* p) {
    if (p[2] && *previous) {
        return p[2];
    }
    for (uint i = 0; i < p[0]; ++i) {
        const device atomic_uint* status = i == 0 ? s0 : i == 1 ? s1 : i == 2 ? s2 : s3;
        if (atomic_load_explicit(status, memory_order_relaxed)) {
            return p[1] + i;
        }
    }
    return 0;
}
