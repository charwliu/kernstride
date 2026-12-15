/** @file
 * @brief 已校验输入的内部 F32 点积核心，供投影和递归状态复用。 */
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include "kernstride/ops.hpp"

namespace engine::cpu::detail {
/**
 * @brief 在已验证输入上按明确的归约顺序计算点积。
 * @param x 输入向量。
 * @param y 等长输入向量。
 * @param reduction 已验证的配置枚举。
 * @return 点积；调用方必须检查结果有限性。
 * @pre 输入长度相等、元素有限，枚举合法；本函数不分配内存或检查参数。
 */
inline float dot_unchecked(std::span<const float> x, std::span<const float> y, DotReduction reduction) noexcept {
    if (reduction == DotReduction::sequential_f32) {
        float out = 0;
        for (size_t i = 0; i < x.size(); ++i) {
            out += x[i] * y[i];
        }
        return out;
    }
    if (reduction == DotReduction::arm_fma64 || reduction == DotReduction::arm_fma64_unblocked) {
        float result = 0;
        for (size_t first = 0; first < x.size();) {
            const size_t count =
                reduction == DotReduction::arm_fma64 ? std::min<size_t>(2048, x.size() - first) : x.size() - first;
            const size_t full = count - count % 64;
            std::array<float, 64> lanes{};
            for (size_t i = first; i < first + full; i += 64) {
                for (size_t lane = 0; lane < 64; ++lane) {
                    lanes[lane] = std::fma(x[i + lane], y[i + lane], lanes[lane]);
                }
            }
            // 每 2048 项归约为一个 F32 部分和；四通道向量对半合并，再顺序累加四通道。
            for (size_t stride = 32; stride >= 4; stride /= 2) {
                for (size_t lane = 0; lane < stride; ++lane) {
                    lanes[lane] += lanes[lane + stride];
                }
            }
            float partial = ((lanes[0] + lanes[1]) + lanes[2]) + lanes[3];
            for (size_t i = first + full; i < first + count; ++i) {
                partial = std::fma(x[i], y[i], partial);
            }
            result += partial;
            first += count;
        }
        return result;
    }
    std::array<float, 16> lanes{};
    const size_t full = x.size() - x.size() % 16;
    for (size_t i = 0; i < full; i += 16) {
        for (size_t j = 0; j < 16; ++j) {
            lanes[j] = std::fma(x[i + j], y[i + j], lanes[j]);
        }
    }
    // 四个四通道累加器按 (0+2)+(1+3) 合并，随后按相邻通道配对归约。
    for (size_t j = 0; j < 4; ++j) {
        lanes[j] = (lanes[j] + lanes[j + 8]) + (lanes[j + 4] + lanes[j + 12]);
    }
    const float partial = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    float out = partial;
    const size_t tail_vectors = x.size() - x.size() % 4;
    // 冻结 LLVM 23 ARM 二进制将尾部每四项拆成乘法与顺序加法，剩余不足四项使用 FMA。
    for (size_t i = full; i < tail_vectors; ++i) {
        const float product = x[i] * y[i];
        out += product;
    }
    for (size_t i = tail_vectors; i < x.size(); ++i) {
        out = std::fma(x[i], y[i], out);
    }
    return out;
}
} // namespace engine::cpu::detail
