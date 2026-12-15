/** @file
 * @brief 完整常驻语言图的设备贪心选择接口，词表不经过主机。
 */
#pragma once
#include "kernstride/resident_routing.hpp"

namespace engine {
/** @brief 有限IEEE F32最大值、零符号相等及最小编号平局的设备选择身份。 */
inline constexpr std::string_view resident_greedy_math_profile = "msl400-f32-ieee-argmax-min-id-v1";
/** @brief 在完整路由图上显式增加设备词元选择，不允许下载词表后在CPU选择。 */
class ResidentGreedyBackend : public ResidentRoutingBackend {
public:
    /**
     * @brief 查询完整图及分块、最终argmax入口，不查询健康状态。
     * @return 能力标志。
     */
    [[nodiscard]]
    virtual bool supports_greedy() const noexcept = 0;

    /**
     * @brief 查询有限性、零符号和平局规则的显式身份。
     * @return 固定身份或空串。
     */
    [[nodiscard]]
    virtual std::string_view greedy_math_profile() const noexcept = 0;
    /**
     * @brief 在设备选择最大值编号，只回传编号和状态，不下载F32词表。
     * @param logits 本后端当前代际的非空有限F32词表。
     * @return 小于词表长度的最大值最小编号，或来源、能力、预算、设备错误。
     * @details 不修改输入；参数或旧库拒绝保持健康，提交后错误使后端隔离，须reset。
     */
    virtual Result<uint32_t> argmax_resident(const ResidentVector& logits) = 0;
};
} // namespace engine
