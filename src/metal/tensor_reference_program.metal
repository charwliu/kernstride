/** @file
 * @brief 显式参考数学的独立MSL4编译单元；与其他单元共用默认浮点模式。
 * @details 参数布局镜像各原入口的固定ABI；不引入旧数学内核，避免fast选项影响旧合同。
 * 新增或变更参数布局时须同时核对原入口和主机Words；下方断言固定每个布局长度。
 */
#include <metal_stdlib>
using namespace metal;
#if __METAL_VERSION__ != 400
#error Requires MSL4.0
#endif

/** @brief 镜像matvec.metal的QuantizedParams参数ABI。 */
struct QuantizedParams {
    uint rows;        ///< 输出行数。
    uint blocks;      ///< 每行块数。
    uint first_row;   ///< 首个权重行。
    uint type;        ///< 零Q8_0、一Q4_K、二Q5_K、三Q6_K。
    uint reserved[4]; ///< 固定零。
};
static_assert(sizeof(QuantizedParams) == 32);

/** @brief 镜像gdn_norm.metal的GdnNormParams参数ABI。 */
struct GdnNormParams {
    uint tokens;      ///< 词元数。
    uint key_heads;   ///< Q/K头数。
    uint value_heads; ///< V头数。
    uint epsilon;     ///< 原始正有限F32 epsilon位。
    uint reduction;   ///< 零直接F32 L2，一软件F64 RMS再乘缩放。
    uint reserved[3]; ///< 固定零。
};
static_assert(sizeof(GdnNormParams) == 32);

/** @brief 镜像conv.metal的ConvParams参数ABI。 */
struct ConvParams {
    uint tokens;      ///< 词元数。
    uint channels;    ///< 通道数。
    uint reserved[6]; ///< 固定零。
};
static_assert(sizeof(ConvParams) == 32);

/** @brief 镜像delta.metal的DeltaParams参数ABI。 */
struct DeltaParams {
    uint tokens;      ///< 连续词元数。
    uint key_heads;   ///< Q/K头数。
    uint value_heads; ///< V/状态头数。
    uint reserved[5]; ///< 批参考入口的首项表示是否使用双分量衰减。
};
static_assert(sizeof(DeltaParams) == 32);

/** @brief 镜像gdn_gates.metal的GdnGateParams参数ABI。 */
struct GdnGateParams {
    uint tokens;      ///< 词元数。
    uint heads;       ///< 值头数。
    uint reserved[6]; ///< 批参考入口的首项表示是否预计算双分量衰减。
};
static_assert(sizeof(GdnGateParams) == 32);

/** @brief 镜像routing.metal的RoutingParams参数ABI。 */
struct RoutingParams {
    uint count;       ///< 路由专家数或缩放向量宽度。
    uint selected;    ///< 路由top-k或权重总数。
    uint policy;      ///< 路由零原始概率/一归一化，缩放时为权重索引。
    uint reserved[5]; ///< 固定零。
};
static_assert(sizeof(RoutingParams) == 32);

/** @brief 位级有限性检查，不依赖fast数学的有限数假设。 @param x 任意F32。 @return 有限标记。 */
bool tensor_reference_finite(float x) {
    return (as_type<uint>(x) & 0x7f800000u) != 0x7f800000u;
}
/** @brief 位级双元素有限性检查。 @param x 两项F32。 @return 各项有限标记。 */
bool2 tensor_reference_finite(float2 x) {
    return (as_type<uint2>(x) & 0x7f800000u) != 0x7f800000u;
}
/** @brief 读取小端F16位。 @param b 原始字节。 @return 不执行浮点算术的编码。 */
ushort tensor_reference_half_bits(const device uchar* b) {
    return ushort(b[0]) | ushort(b[1]) << 8;
}
/** @brief F16精确展开到F32。 @param bits F16编码。 @return 原值。 */
float tensor_reference_half_value(ushort bits) {
    return float(as_type<half>(bits));
}

#include "tensor_compensated_gdn.metal"
#include "tensor_compensated_rms.metal"
#include "tensor_reference.metal"

#include "tensor_packed_projection.metal"
