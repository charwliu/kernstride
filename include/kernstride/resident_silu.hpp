/** @file
 * @brief 不暴露SDK的稳定GPU SiLU扩展；必须显式选择其独立数值身份。
 */
#pragma once
#include "kernstride/resident_attention.hpp"

namespace engine {
/** @brief 稳定SiLU范围归约指数配置，独立于CPU SDK expf及ARM向量公式。 */
inline constexpr std::string_view resident_stable_silu_math_profile = "msl400-range-exp-stable-silu-f32-v1";

/** @brief 在完整GPU注意力图上显式扩展稳定SiLU；不下载或重传gate及激活结果。 */
class ResidentSiluBackend : public ResidentAttentionBackend {
public:
    /**
     * @brief 查询完整图及稳定SiLU能力，不查询健康状态。
     * @return 能力标志。
     */
    [[nodiscard]]
    virtual bool supports_stable_silu() const noexcept = 0;

    /**
     * @brief 返回明确的稳定SiLU数值身份。
     * @return 支持时返回固定配置，否则为空。
     */
    [[nodiscard]]
    virtual std::string_view stable_silu_math_profile() const noexcept = 0;

    /**
     * @brief 在设备计算稳定SiLU并返回独立设备向量。
     * @param input 本后端当前代际的非空有限F32向量。
     * @return 同形状常驻输出；不得借用输入或回退CPU。
     */
    virtual Result<ResidentValue> silu_stable_resident(const ResidentVector& input) = 0;
};
} // namespace engine
