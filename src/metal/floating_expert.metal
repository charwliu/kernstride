/** @file
 * @brief 用常驻U32专家编号选择F32/BF16矩阵，复用原16/64路投影行函数。
 */
/** @brief 与主机一致的48字节浮点间接投影参数。 */
struct FloatingExpertProjectionParams {
    MatvecParams projection; ///< 单专家逻辑行列、面板与存储。
    uint selected;           ///< 所选列表下标。
    uint count;              ///< 路由列表长度。
    uint experts;            ///< 全部权重专家数。
    uint reserved;           ///< 固定零。
};
static_assert(sizeof(FloatingExpertProjectionParams) == 48, "floating expert parameter ABI");
/** @brief 验证选中编号和U32行边界，返回可用于权重寻址的首行。
 * @param p 参数。 @param ids 设备列表。 @param first 首行出口，不读取主机编号。
 * @return 所有检查成功才允许后续权重读取。 */
template <DenseWeightStorage Storage>
bool floating_expert_first_row(constant FloatingExpertProjectionParams& p, const device uint* ids, thread uint& first) {
    const bool bad_storage =
        Storage == DenseWeightStorage::parameter ? p.projection.storage > 1 : p.projection.storage != uint(Storage);
    if (p.count == 0 || p.count > p.experts || p.experts > 256 || p.selected >= p.count || p.projection.rows == 0 ||
        p.projection.columns == 0 || bad_storage) {
        return false;
    }
    const uint id = ids[p.selected];
    const ulong row = ulong(id) * p.projection.rows;
    if (id >= p.experts || row + p.projection.rows > 0xfffffffful) {
        return false;
    }
    first = uint(row);
    return true;
}
/** @brief 原64路FMA及面板顺序的设备选行版本。
 * @param weights 全专家权重。 @param input 输入。 @param output 出口。 @param status 错误位。
 * @param p 单专家逻辑参数。 @param ids 路由编号。 @param group 输出行组。 @param lane 组内线程。 */
template <DenseWeightStorage Storage>
kernel void
matvec64_expert(const device uchar* weights [[buffer(0)]], const device float* input [[buffer(1)]],
                device float* output [[buffer(2)]], device atomic_uint* status [[buffer(3)]],
                constant FloatingExpertProjectionParams& p [[buffer(4)]], const device uint* ids [[buffer(5)]],
                uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    uint first = 0;
    if (!floating_expert_first_row<Storage>(p, ids, first)) {
        if (lane == 0) {
            atomic_fetch_or_explicit(status, 4u, memory_order_relaxed);
        }
        return;
    }
    threadgroup float partials[64];
    matvec64_row<Storage>(weights, input, output, status, p.projection, group.x, lane, partials, first);
}
/** @brief 原16路整数IEEE FMA与尾部顺序的设备选行版本。
 * @param weights 全专家权重。 @param input 输入位。 @param output 出口位。 @param status 错误位。
 * @param p 单专家参数。 @param ids 路由编号。 @param row 逻辑输出行号。 */
template <DenseWeightStorage Storage>
kernel void matvec16_expert(const device uchar* weights [[buffer(0)]], const device uint* input [[buffer(1)]],
                            device uint* output [[buffer(2)]], device atomic_uint* status [[buffer(3)]],
                            constant FloatingExpertProjectionParams& p [[buffer(4)]],
                            const device uint* ids [[buffer(5)]], uint row [[thread_position_in_grid]]) {
    if (row >= p.projection.rows) {
        return;
    }
    uint first = 0;
    if (!floating_expert_first_row<Storage>(p, ids, first)) {
        atomic_fetch_or_explicit(status, 4u, memory_order_relaxed);
        return;
    }
    matvec16_row<Storage>(weights, input, output, status, p.projection, row, first);
}

#define KS_DENSE64_EXPERT_ENTRY(Name, Storage)                                                                         \
    template [[host_name(Name)]]                                                                                       \
    kernel void matvec64_expert<DenseWeightStorage::Storage>(const device uchar*,                                      \
                                                             const device float*,                                      \
                                                             device float*,                                            \
                                                             device atomic_uint*,                                      \
                                                             constant FloatingExpertProjectionParams&,                 \
                                                             const device uint*,                                       \
                                                             uint3,                                                    \
                                                             uint)
#define KS_DENSE16_EXPERT_ENTRY(Name, Storage)                                                                         \
    template [[host_name(Name)]]                                                                                       \
    kernel void matvec16_expert<DenseWeightStorage::Storage>(const device uchar*,                                      \
                                                             const device uint*,                                       \
                                                             device uint*,                                             \
                                                             device atomic_uint*,                                      \
                                                             constant FloatingExpertProjectionParams&,                 \
                                                             const device uint*,                                       \
                                                             uint)

KS_DENSE64_EXPERT_ENTRY("matvec64_expert_msl400_v1", parameter);
KS_DENSE64_EXPERT_ENTRY("tensor_dense64_id_f32_msl400_v1", f32);
KS_DENSE64_EXPERT_ENTRY("tensor_dense64_id_bf16_msl400_v1", bf16);
KS_DENSE64_EXPERT_ENTRY("tensor_dense64_id_f16_msl400_v1", f16);
KS_DENSE16_EXPERT_ENTRY("matvec16_expert_ieee_msl400_v1", parameter);
KS_DENSE16_EXPERT_ENTRY("tensor_dense16_id_f32_msl400_v1", f32);
KS_DENSE16_EXPERT_ENTRY("tensor_dense16_id_bf16_msl400_v1", bf16);
KS_DENSE16_EXPERT_ENTRY("tensor_dense16_id_f16_msl400_v1", f16);

#undef KS_DENSE16_EXPERT_ENTRY
#undef KS_DENSE64_EXPERT_ENTRY
