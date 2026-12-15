/** @file
 * @brief 稳定公式与冻结 ARM 激活算术的独立标量实现。 */
#include "kernstride/pointwise.hpp"
#include <algorithm>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <limits>
#include "../math/exp_internal.hpp"

namespace engine::cpu {
namespace {
    /** @brief 稳定 sigmoid。 @param x 有限输入。 @return [0,1] 内的门值。 */
    float stable_sigmoid(float x) noexcept {
        const float e = std::exp(-std::abs(x));
        return x >= 0.f ? 1.f / (1.f + e) : e / (1.f + e);
    }
} // namespace
Result<std::vector<float>> activate(std::span<const float> input, Activation operation, PointwiseMath math) {
    return attempt([&] {
        require(!input.empty(), ErrorCode::invalid_argument, "Empty activation");
        require(operation == Activation::sigmoid || operation == Activation::silu || operation == Activation::softplus,
                ErrorCode::invalid_argument,
                "Unknown activation");
        require(math == PointwiseMath::stable || math == PointwiseMath::arm_vector,
                ErrorCode::invalid_argument,
                "Unknown activation math");
        require(math != PointwiseMath::arm_vector || std::fegetround() == FE_TONEAREST,
                ErrorCode::unsupported,
                "ARM activation requires nearest-even rounding");
        std::vector<float> output(input.size());
        const size_t vector_end = input.size() - input.size() % 4;
        for (size_t i = 0; i < input.size(); ++i) {
            const float x = input[i];
            require(std::isfinite(x), ErrorCode::numerical, "Nonfinite activation input");
            float value = 0;
            if (math == PointwiseMath::stable) {
                if (operation == Activation::softplus) {
                    value = std::max(x, 0.f) + std::log1p(std::exp(-std::abs(x)));
                } else {
                    const float gate = stable_sigmoid(x);
                    value = operation == Activation::silu ? x * gate : gate;
                }
            } else if (operation == Activation::sigmoid) {
                value = 1.f / (1.f + std::exp(-x));
            } else if (operation == Activation::softplus) {
                value = x > 20.f ? x : std::log(1.f + std::exp(x));
            } else {
                const float e = i < vector_end ? math_detail::vector_exp(0.f - x) : std::exp(-x);
                value = x / (1.f + e);
            }
            require(std::isfinite(value), ErrorCode::numerical, "Nonfinite activation output");
            output[i] = value;
        }
        return output;
    });
}
} // namespace engine::cpu
