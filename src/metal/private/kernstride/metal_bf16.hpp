/** @file
 * @brief 设备端BF16阶段回写的独立算术身份。
 */
#pragma once
#include <string_view>

namespace engine::gpu {
/** @brief F32最近偶数舍入到BF16，再精确展开为F32；不是物理BF16存储或完整模型身份。 */
inline constexpr std::string_view metal_bf16_round_math_profile = "msl400-f32-to-bf16-rne-expanded-f32-v1";
} // namespace engine::gpu
