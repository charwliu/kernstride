/** @file
 * @brief GDN softplus/sigmoid门控与递推衰减的常驻设备形状和输出。 */
#pragma once
#include <cstdint>
#include <string_view>
#include "kernstride/metal_vector.hpp"

namespace engine::gpu {
/** @brief GPU范围归约exp及19阶atanh展开的softplus身份；不等同于SDK expf/log1pf。 */
inline constexpr std::string_view metal_gdn_gates_math_profile = "msl400-range-exp-atanh19-gdn-gates-f32-v1";
/** @brief 单序列GDN门控形状。 */
struct MetalGdnGateShape {
    uint32_t tokens; ///< 词元数，1..4096。
    uint32_t heads;  ///< 值头数，须为正；全部元素索引由U32表示。
};
/** @brief 三个独立设备结果，形状均为[tokens,heads]。 */
struct MetalGdnGates {
    MetalVector log_decay; ///< negative_a*softplus(alpha+dt_bias)，有限非正，可为负零。
    MetalVector beta;      ///< sigmoid(beta_logits)，范围[0,1]。
    MetalVector decay;     ///< exp(log_decay)，范围[0,1]，直接连接delta_recur128。
};
} // namespace engine::gpu
