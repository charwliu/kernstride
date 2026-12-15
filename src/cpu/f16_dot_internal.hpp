/** @file
 * @brief 不依赖外部库的固定 ARM 半精度点积算术；调用方负责形状、舍入和有限性校验。 */
#pragma once

#include <array>
#include <cmath>

namespace engine::cpu::detail {
/**
 * @brief 将半精度乘加的精确中间值一次舍入到 binary16，再返回 F32。
 * @param x 待转换值。
 * @return IEEE 半精度值的精确 F32 表示，可能溢出为无穷。
 * @note 使用 LLVM 原生 _Float16 转换而不经过 F32，避免中点附近双重舍入；不依赖系统 libc++。
 */
inline float half_round(double x) noexcept {
    return static_cast<_Float16>(x);
}
/**
 * @brief 复现 32 通道半精度 FMA、半精度归约与 F64 尾部的固定点积顺序。
 * @tparam X 左输入访问器类型。
 * @tparam Y 右输入访问器类型。
 * @param n 元素数。
 * @param x 返回已转换为 F16 后的有限 F32 值的访问器。
 * @param y 等长输入访问器。
 * @return F32 结果，调用方负责拒绝溢出或非有限值。
 * @pre 最近偶数舍入；访问器返回 F16 可精确表示的有限值。
 * @details F16 乘积和 F16 累加值在影响有限 F16 输出的范围内可由 F64 精确表示，
 * 每次显式舍入到 F16；不使用 F32 FMA 结果再转 F16，避免双重舍入。
 */
template <class X, class Y>
float dot_f16_unchecked(size_t n, X x, Y y) {
    std::array<float, 32> lanes{};
    const size_t full = n - n % 32;
    for (size_t i = 0; i < full; i += 32) {
        for (size_t j = 0; j < 32; ++j) {
            lanes[j] = half_round(
                std::fma(static_cast<double>(x(i + j)), static_cast<double>(y(i + j)), static_cast<double>(lanes[j])));
        }
    }
    for (size_t j = 0; j < 8; ++j) {
        lanes[j] = half_round(lanes[j] + lanes[j + 16]);
        lanes[j + 8] = half_round(lanes[j + 8] + lanes[j + 24]);
        lanes[j] = half_round(lanes[j] + lanes[j + 8]);
    }
    for (size_t j = 0; j < 4; ++j) {
        lanes[j] += lanes[j + 4];
    }
    auto sum = static_cast<double>((lanes[0] + lanes[1]) + (lanes[2] + lanes[3]));
    for (size_t i = full; i < n; ++i) {
        const float product = x(i) * y(i);
        sum += static_cast<double>(product);
    }
    return static_cast<float>(sum);
}
} // namespace engine::cpu::detail
