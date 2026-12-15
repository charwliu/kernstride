/** @file
 * @brief 为固定ARM F16注意力准备的单次舍入半精度GPU算术身份。 */
#pragma once
#include <string_view>
namespace engine::gpu {
/** @brief 输入先舍入F16，融合乘加直接舍入F16，结果以精确F32保存；不是完整注意力身份。 */
inline constexpr std::string_view metal_half_fma_math_profile = "msl400-f16-inputs-single-round-fma-software-bits-v1";
/** @brief 固定32路F16累加/归约、F32收尾及F64余数的点积身份。 */
inline constexpr std::string_view metal_half_dot_math_profile = "msl400-arm-f16-dot32-f32-tree-f64-tail-v1";
} // namespace engine::gpu
