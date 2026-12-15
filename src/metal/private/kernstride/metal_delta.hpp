/** @file
 * @brief 固定128维门控Delta状态递推的常驻设备形状与输出。 */
#pragma once
#include <cstdint>
#include <string_view>
#include "kernstride/metal_vector.hpp"

namespace engine::gpu {
/** @brief 接收已计算衰减值的16路FMA递推身份，不包含exp或门控变换。 */
inline constexpr std::string_view metal_delta_math_profile = "msl400-decay-input-fma16-delta128-f32-v1";
/** @brief 单序列固定128维递推形状；值头按模运算复用Q/K头。 */
struct MetalDeltaShape {
    uint32_t tokens;      ///< 连续词元数，1..4096。
    uint32_t key_heads;   ///< Q/K头数，必须为正。
    uint32_t value_heads; ///< V/状态头数，必须为key_heads的正整数倍。
};
/** @brief 独立的新输出和最终状态；调用成功前不修改或提交任何输入状态。 */
struct MetalDeltaOutput {
    MetalVector values; ///< [tokens, value_heads, 128]，保留在GPU。
    MetalVector state;  ///< [value_heads, value_coordinate, key_coordinate]，每轴宽128。
};
} // namespace engine::gpu
