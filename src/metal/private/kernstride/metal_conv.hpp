/** @file
 * @brief 四抽头因果卷积的常驻设备形状、只读历史与独立输出。 */
#pragma once
#include <cstdint>
#include <string_view>
#include "kernstride/metal_vector.hpp"

namespace engine::gpu {
/** @brief 按抽头顺序分别舍入F32乘法与加法，不融合激活或FMA。 */
inline constexpr std::string_view metal_conv4_math_profile = "msl400-conv4-separate-f32-v1";
/** @brief 单序列卷积形状；抽头固定为四。 */
struct MetalConvShape {
    uint32_t tokens;   ///< 连续词元数，1..4096。
    uint32_t channels; ///< 正的通道数；全部元素索引须能由U32表示。
};
/** @brief 独立的设备原始输出与最终历史；调用成功后由调用方决定是否提交。 */
struct MetalConvOutput {
    MetalVector raw;     ///< [tokens,channels]，不含SiLU。
    MetalVector history; ///< [channels,3]，每通道按最旧到最新排列。
};
} // namespace engine::gpu
