/** @file
 * @brief GPU软件F64系统标量算术、固定ARM向量激活及Q112诊断配置。 */
#pragma once
#include <cstdint>
#include <string_view>
#include "kernstride/qwen_gdn_math_profile.hpp"
namespace engine::gpu {
/** @brief 标量exp/log按本机系数及软件F64求值；ARM SiLU保留四通道主体与标量尾部。 */
enum class MetalReferenceOperation : uint32_t {
    scalar_exp = 0,   ///< 允许有限结果；输出溢出隔离上下文。
    scalar_log = 1,   ///< 仅正有限输入。
    arm_silu = 2,     ///< x/(1+exp(-x))的参考分步舍入。
    arm_sigmoid = 3,  ///< 1/(1+exp(-x))。
    arm_softplus = 4, ///< x>20直接返回，否则log(1+exp(x))。
    q112_exp = 5,     ///< 数学高精度候选，仅供诊断。
    q112_log = 6      ///< 数学高精度候选，仅供诊断。
};
/** @brief 不作全F32域SDK逐位兼容保证；须按实测域和模型另行验收。 */
inline constexpr std::string_view metal_reference_math_profile = "msl400-scalar-table-software-f64-arm-vector-silu-v1";
} // namespace engine::gpu
