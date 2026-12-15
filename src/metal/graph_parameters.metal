/** @file
 * @brief 整词元图的GPU参数更新及未提交KV槽位写入；不改变浮点算术。
 */
/** @brief 编译时验证的U32参数变换。 */
struct GraphScalarPatch {
    uint destination; ///< 参数区U32编号。
    uint source;      ///< 输入包U32编号。
    uint multiplier;  ///< 输入整数乘数。
    uint addend;      ///< 整数偏置。
    uint divisor;     ///< 向上整除的非零除数。
    uint post_scale;  ///< 向上整除后的乘数。
};
/** @brief 固定32字节参数更新ABI。 */
struct GraphPatchParams {
    uint count;       ///< 记录条数。
    uint words;       ///< 参数区U32数。
    uint input_words; ///< 输入包U32数。
    uint reserved[5]; ///< 固定零。
};
/** @brief 并行更新动态参数，目标地址独立；失败后由整图守卫阻断计算。
 * @param input 当前小输入包。 @param patches 固定记录。 @param output 参数区。
 * @param status 原错误字。 @param p 固定边界。 @param index 记录号。
 */
kernel void
engine_graph_patch_u32_msl400_v1(const device uint* input [[buffer(0)]],
                                 const device GraphScalarPatch* patches [[buffer(1)]],
                                 device uint* output [[buffer(2)]], device atomic_uint* status [[buffer(3)]],
                                 constant GraphPatchParams& p [[buffer(4)]], uint index [[thread_position_in_grid]]) {
    if (index >= p.count) {
        return;
    }
    const auto patch = patches[index];
    if (patch.destination >= p.words || patch.source >= p.input_words || !patch.divisor || !patch.post_scale) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
        return;
    }
    const ulong numerator = ulong(input[patch.source]) * patch.multiplier + patch.addend;
    const ulong quotient = numerator / patch.divisor + (numerator % patch.divisor != 0);
    if (quotient > 0xfffffffful / patch.post_scale) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
        return;
    }
    output[patch.destination] = uint(quotient * patch.post_scale);
}
/** @brief 固定32字节KV追加ABI。 */
struct GraphKvAppendParams {
    uint position;    ///< 由GPU参数更新核填入的未提交位置。
    uint capacity;    ///< 固定容量。
    uint width;       ///< 一个词元的F16元素数。
    uint reserved[5]; ///< 固定零。
};
/** @brief 写未提交尾槽，逻辑长度由外层成功commit发布。
 * @param key 当前F16键。 @param value 当前F16值。 @param keys 持久键缓存。
 * @param values 持久值缓存。 @param status 原错误。 @param p 参数。 @param index 元素号。
 */
kernel void
engine_graph_qwen_kv_append_msl400_v1(const device ushort* key [[buffer(0)]], const device ushort* value [[buffer(1)]],
                                      device ushort* keys [[buffer(2)]], device ushort* values [[buffer(3)]],
                                      device atomic_uint* status [[buffer(4)]],
                                      constant GraphKvAppendParams& p [[buffer(5)]],
                                      uint index [[thread_position_in_grid]]) {
    if (index >= p.width) {
        return;
    }
    if (p.position >= p.capacity) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
        return;
    }
    keys[ulong(p.position) * p.width + index] = key[index];
    values[ulong(p.position) * p.width + index] = value[index];
}
