/** @file
 * @brief 固定128/256维逐头RMSNorm及共享增益的设备形状与算术身份。 */
#pragma once
#include <cstdint>
#include <string_view>
namespace engine::gpu {
/** @brief 顺序F32平方和、均值和两次乘法舍入。 */
inline constexpr std::string_view metal_head_norm_f32_math_profile =
    "msl400-head-rms128-broadcast-gain-sequential-f32-v1";
/** @brief F32平方/软件F64求和后取均值，保留F32两次乘法；不是原生FP64。 */
inline constexpr std::string_view metal_head_norm_f64_math_profile =
    "msl400-head-rms128-broadcast-gain-software-f64-v1";
/** @brief Qwen完整注意力256维头的顺序F32平方和配置。 */
inline constexpr std::string_view metal_head_norm256_f32_math_profile =
    "msl400-head-rms256-broadcast-gain-sequential-f32-v1";
/** @brief Qwen完整注意力256维头的F32平方/软件F64平方和配置。 */
inline constexpr std::string_view metal_head_norm256_f64_math_profile =
    "msl400-head-rms256-broadcast-gain-software-f64-v1";
/** @brief 单序列逐头归一化形状，头宽由调用的128/256维入口明确选择。 */
struct MetalHeadNormShape {
    uint32_t tokens; ///< 词元数，1..4096。
    uint32_t heads;  ///< 正头数，所有元素索引须由U32表示。
};
} // namespace engine::gpu
