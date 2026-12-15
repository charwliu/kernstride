/** @file
 * @brief 不暴露设备SDK的常驻半区RoPE扩展；相位系数由调用方单独准备并绑定数值身份。
 */
#pragma once
#include "kernstride/resident_projection.hpp"

namespace engine {

/** @brief 在常驻图接口上显式增加分步F32半区RoPE，不改变既有常驻入口的行为。 */
class ResidentRopeBackend : public ResidentProjectionBackend {
public:
    /**
     * @brief 查询是否支持分步F32半区旋转，不查询健康状态。
     * @return 能力标志。
     */
    [[nodiscard]]
    virtual bool supports_rope() const noexcept = 0;
    /**
     * @brief 在同一设备读取输入和相位表，返回独立常驻结果。
     * @param input 当前代际的输入。
     * @param phases 当前代际的有限F32表，每行先cos半区再sin半区。
     * @param head_dim 正头宽，输入长度为其倍数。
     * @param rotary 不超过头宽的正偶数旋转宽度。
     * @param position 表中的有效零基位置。
     * @return 等长有限设备结果；不允许CPU回退。
     * @details 两次F32乘法后独立相加；相位表和输入只读，未旋转尾部逐位保留。
     */
    virtual Result<ResidentValue> rope_resident(const ResidentVector& input, const ResidentVector& phases,
                                                uint64_t head_dim, uint64_t rotary, uint64_t position) = 0;
};
} // namespace engine
