/**
 * @file
 * @brief CPU 激活与路由共享的冻结指数算术，不属于公共接口。
 */
#pragma once
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>

namespace engine::math_detail {
/**
 * @brief 以 ln2 范围缩减和五阶多项式实现冻结 ARM 四通道路径的单通道指数。
 * @param x 非 NaN 输入；允许有限 logit 相减产生的负无穷，调用方已验证最近偶数舍入环境。
 * @return 非负指数近似，允许饱和至零或正无穷。
 * @details 使用显式 FMA 保留范围缩减和多项式的舍入；指数位构造使用无符号运算。
 * 各系数及计算边界对应冻结参考的数学定义，不依赖其库、内联函数或 SIMD 头。
 */
inline float vector_exp(float x) noexcept {
    if (x > 256.f) {
        return std::numeric_limits<float>::infinity();
    }
    if (x < -256.f) {
        return 0.f;
    }
    const float rounded = std::fma(x, 0x1.715476p+0f, 0x1.8p23f);
    const float n = rounded - 0x1.8p23f;
    const float residual = std::fma(-n, 0x1.7f7d1cp-20f, std::fma(-n, 0x1.62e4p-1f, x));
    const float square = residual * residual;
    const float high = std::fma(0x1.0e4020p-7f, residual, 0x1.573e2ep-5f);
    const float low = std::fma(0x1.555e66p-3f, residual, 0x1.fffdb6p-2f);
    const float polynomial = std::fma(std::fma(high, square, low), square, 0x1.ffffecp-1f * residual);
    const uint32_t exponent = std::bit_cast<uint32_t>(rounded) << 23;
    if (std::abs(n) <= 126.f) {
        const auto scale = std::bit_cast<float>(exponent + 0x3f800000u);
        return std::fma(polynomial, scale, scale);
    }
    // 分拆缩放以覆盖次正规数和指数边界；先乘小尺度会改变舍入，不能交换次序。
    const uint32_t correction = n <= 0.f ? 0x82000000u : 0u;
    const auto outer = std::bit_cast<float>(correction + 0x7f000000u);
    if (std::abs(n) > 192.f) {
        return outer * outer;
    }
    const auto inner = std::bit_cast<float>(exponent - correction);
    return std::fma(inner, polynomial, inner) * outer;
}
} // namespace engine::math_detail
