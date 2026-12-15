/** @file
 * @brief 固定128维GDN Q/K归一化及V分离的常驻设备输出。 */
#pragma once
#include <string_view>
#include "kernstride/metal_vector.hpp"

namespace engine::gpu {
/** @brief 顺序F32平方和加epsilon的直接L2数值身份。 */
inline constexpr std::string_view metal_gdn_norm_f32_math_profile = "msl400-gdn-qkv-norm128-sequential-f32-v1";
/** @brief 软件F64平方和的RMS分步配置，不表示原生FP64指令。 */
inline constexpr std::string_view metal_gdn_norm_f64_math_profile = "msl400-gdn-qkv-norm128-software-f64-rms-f32-v1";
/** @brief 从只读混合向量返回独立Q/K/V；全部保持在GPU。 */
struct MetalGdnQkv {
    MetalVector query; ///< [tokens,key_heads,128]，逐头归一化。
    MetalVector key;   ///< 同形归一化K。
    MetalVector value; ///< [tokens,value_heads,128]，逐位复制，不归一化。
};
} // namespace engine::gpu
