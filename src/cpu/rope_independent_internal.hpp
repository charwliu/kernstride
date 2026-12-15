/** @file
 * @brief 独立 F32 频率、角度与 SDK 三角函数的 RoPE 相位。 */
#pragma once
#include <cmath>
#include <cstdint>

namespace engine::cpu::detail {
/** @brief 独立舍入的相位；由外层检查范围和有限性。 */
struct RopePhaseF32 {
    float frequency; ///< 先计算 F32 正幂，再取 F32 倒数。
    float angle;     ///< F32 位置乘以 F32 频率。
    float cosine;    ///< SDK cosf 的 F32 结果。
    float sine;      ///< SDK sinf 的 F32 结果。
};
/**
 * @brief 计算单个半区配对通道的 F32 相位，不使用频率递推。
 * @param index 小于 rotary/2 的配对通道。
 * @param rotary 正偶数的旋转宽度。
 * @param position 已验证可转换的绝对位置。
 * @param theta 正有限 F32 频率底数。
 * @return 频率、角度和独立 SDK 正余弦；外层须检查溢出。
 */
inline RopePhaseF32 independent_rope_phase(uint64_t index, uint64_t rotary, uint64_t position, float theta) noexcept {
    const float exponent = static_cast<float>(2 * index) / static_cast<float>(rotary);
    const float frequency = 1.f / std::pow(theta, exponent);
    const float angle = static_cast<float>(position) * frequency;
    return {frequency, angle, std::cos(angle), std::sin(angle)};
}
} // namespace engine::cpu::detail
