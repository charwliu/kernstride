/** @file
 * @brief 已验证输入上的固定 128 维 SDK 对照注意力算术；不调用 BLAS。 */
#pragma once
#include <array>
#include <cmath>
#include <span>
#include "dot_internal.hpp"

namespace engine::cpu::detail {
/**
 * @brief 计算固定 128 维的单个 QK 分数并以 F32 sqrt(128) 做除法缩放。
 * @param q 查询头的 128 个值。 @param k 单个历史键头的 128 个值。
 * @param count 可见历史数量。 @param row 当前键在历史中的零基行号。
 * @return 分数；调用方检查有限性。
 * @pre 两向量长128且有限，1<=count<=4096，row<count，最近偶数舍入。
 * @note count<4 顺序 FMA；4..31 四路 FMA，最后四项单独乘加。
 * 成对输出使用相邻树，最后单个输出交叉归约；count>=32 使用64路归约。
 */
inline float
qk_sdk128_unchecked(std::span<const float> q, std::span<const float> k, size_t count, size_t row) noexcept {
    float sum = 0;
    if (count < 4) {
        for (size_t d = 0; d < 128; ++d) {
            sum = std::fma(q[d], k[d], sum);
        }
    } else if (count < 32) {
        std::array<float, 4> lanes{};
        for (size_t d = 0; d < 124; d += 4) {
            for (size_t lane = 0; lane < 4; ++lane) {
                lanes[lane] = std::fma(q[d + lane], k[d + lane], lanes[lane]);
            }
        }
        // SDK 小矩阵核将最后四项的乘法与加法分开，不得收缩为 FMA。
        for (size_t lane = 0; lane < 4; ++lane) {
            const float product = q[124 + lane] * k[124 + lane];
            lanes[lane] += product;
        }
        sum = row < count / 2 * 2 ? (lanes[0] + lanes[1]) + (lanes[2] + lanes[3])
                                  : (lanes[0] + lanes[2]) + (lanes[1] + lanes[3]);
    } else {
        sum = dot_unchecked(q, k, DotReduction::arm_fma64_unblocked);
    }
    return sum / std::sqrt(128.f);
}
/**
 * @brief 根据给定概率计算 PV 的一个输出元素。
 * @tparam Value 历史值的只读访问器。 @param weights 可见历史的概率。
 * @param value 接受词元索引、返回该输出维度的历史值。 @return 加权和；调用方检查有限性。
 * @pre 1<=weights.size()<=4096，概率和访问值有限，最近偶数舍入。
 */
template <class Value>
float pv_sdk128_unchecked(std::span<const float> weights, Value value) {
    if (weights.size() < 32) {
        float sum = 0;
        for (size_t t = 0; t < weights.size(); ++t) {
            sum = std::fma(weights[t], value(t), sum);
        }
        return sum;
    }
    std::array<float, 4> lanes{};
    for (size_t t = 0; t < weights.size(); ++t) {
        lanes[t % 4] = std::fma(weights[t], value(t), lanes[t % 4]);
    }
    return (lanes[0] + lanes[2]) + (lanes[1] + lanes[3]);
}
} // namespace engine::cpu::detail
