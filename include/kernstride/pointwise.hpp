/** @file
 * @brief 有明确舍入配置的 CPU 逐元素激活。 */
#pragma once

#include <span>
#include <vector>

#include "kernstride/error.hpp"

namespace engine::cpu {

/** @brief 逐元素激活类型。 */
enum class Activation {
    sigmoid, ///< 逻辑门控函数。
    silu,    ///< 输入乘 sigmoid。
    softplus ///< 平滑正部函数。
};

/** @brief 激活的数值配置。 */
enum class PointwiseMath {
    stable,    ///< 使用负绝对值指数及 log1p 的稳定公式，保持旧诊断行为。
    arm_vector ///< 冻结 ARM CPU：SiLU 每四项使用指数近似，尾部使用标量 exp；其余采用参考公式。
};

/**
 * @brief 逐元素执行激活并检查输入输出有限性。
 * @param input 非空有限向量；SiLU 的四元素分组从本次调用的首元素开始。
 * @param operation 激活类型。
 * @param math 数值配置，默认稳定公式；arm_vector 要求 FE_TONEAREST。
 * @return 同长有限输出或参数、舍入环境及数值错误。
 * @note 参考配置允许中间 exp 上溢为无穷，只要最终 sigmoid/SiLU 结果有限；
 * softplus 在 x>20 时直接返回 x。配置对应冻结 CPU，不声明跨后端或整模型兼容。
 */
Result<std::vector<float>>
activate(std::span<const float> input, Activation operation, PointwiseMath math = PointwiseMath::stable);
} // namespace engine::cpu
