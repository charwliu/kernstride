/**
 * @file
 * @brief 同一会话独占的投影与显式RMSNorm扩展接口，不引入设备SDK依赖。
 */
#pragma once
#include "kernstride/projection.hpp"

namespace engine {
/**
 * @brief 在投影后端上显式增加RMSNorm；不支持的归约必须拒绝，不得隐式回退CPU。
 * @details 会话独占同一个后端，串行调用投影、归一化和reset。当前接口返回主机F32副本；
 * 完整GPU模型须另外采用常驻向量与设备状态接口，不能由此接口的混合执行结果外推。
 */
class RmsProjectionBackend : public ProjectionBackend {
public:
    /**
     * @brief 查询RMS能力，不执行计算。
     * @param reduction 显式平方和顺序。
     * @return 支持标志。
     */
    [[nodiscard]]
    virtual bool supports_rms(cpu::RmsReduction reduction) const noexcept = 0;
    /**
     * @brief 用不可变映射增益执行同步RMSNorm。
     * @param weight 具名一维F32/BF16增益，长度等于输入；缓存须检查完整映射/格式/形状身份。
     * @param input 非空有限F32。
     * @param epsilon 正有限F32。
     * @param gain 普通或中心化增益。
     * @param reduction 显式平方和顺序。
     * @return 独立且有限的等长F32结果，或错误。reset由继承的同一后端统一负责。
     */
    virtual Result<std::vector<float>> rms_norm(const Tensor& weight, std::span<const float> input, float epsilon,
                                                cpu::Gain gain, cpu::RmsReduction reduction) = 0;
};
} // namespace engine
