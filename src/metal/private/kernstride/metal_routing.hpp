/** @file
 * @brief GPU单行softmax/top-k结果；支持主机诊断编号及完整常驻U32索引两种接口。
 */
#pragma once
#include <cstdint>
#include <string_view>
#include <vector>
#include "kernstride/metal_expert_indices.hpp"
#include "kernstride/metal_vector.hpp"
#include "kernstride/moe_routing.hpp"

namespace engine::gpu {
/** @brief 非正范围归约指数、顺序F32归约、概率降序/编号升序的独立路由身份。 */
inline constexpr std::string_view metal_routing_math_profile = "msl400-range-exp-sequential-f32-topk-id-v1";

/** @brief 固定Qwen ARM向量指数、四项F32/F64归约及LLVM23全量ARGSORT身份。 */
inline constexpr std::string_view metal_qwen_routing_math_profile = "msl400-qwen-arm-vector-llvm23-argsort-v1";

/**
 * @brief 独立拥有概率和选中权重，不下载数值以进行主机排序。
 * @note experts仅供调度；归一化策略不会改变完整probabilities。
 */
struct MetalRouting {
    MetalVector probabilities;     ///< 按原专家编号排列的完整softmax概率。
    MetalVector weights;           ///< 按experts排列的选中权重。
    std::vector<uint32_t> experts; ///< GPU按实际F32概率降序选择，平局遵循所选入口的排序规则。
};

/** @brief 概率、权重和U32编号全部留在设备；具体算术由通用或Qwen入口决定。 */
struct MetalDeviceRouting {
    MetalVector probabilities;  ///< 原专家顺序的完整概率。
    MetalVector weights;        ///< 按实际选中顺序的权重。
    MetalExpertIndices experts; ///< 设备排序编号；仅显式诊断可下载。
};
} // namespace engine::gpu
