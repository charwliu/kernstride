/** @file
 * @brief 固定四通道 F32 平方和分组归约；不依赖外部张量运行库。 */
#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <span>

namespace engine::cpu::detail {
/**
 * @brief 对有限输入的已舍入 F32 平方进行四级分组累加。
 * @param input 非空连续向量；有限性由调用方检查。
 * @return F32 平方和；溢出由调用方拒绝。
 * @details 十六个交错累加通道，每级按输入长度选择至少十六组的进位跨度。
 * 先合并组和，再依序合并四个向量、标量尾部和四个通道；不融合平方与加法。
 * 对应固定 ARM 四通道参考的连续单行归约顺序，不声明其他向量宽度或并行分派等价。
 */
inline float rms_square_sum_cascade(std::span<const float> input) noexcept {
    std::array<std::array<float, 16>, 4> levels{};
    const size_t groups = input.size() / 16;
    const size_t power = std::max<size_t>(4, std::bit_width(groups ? groups - 1 : 0) / 4);
    const size_t step = size_t{1} << power;
    size_t group = 0;
    const auto accumulate = [&](size_t index) {
        for (size_t lane = 0; lane < 16; ++lane) {
            const float x = input[index * 16 + lane];
            const float square = x * x;
            levels[0][lane] += square;
        }
    };
    while (groups - group >= step) {
        for (size_t i = 0; i < step; ++i) {
            accumulate(group++);
        }
        for (size_t depth = 1; depth < 4; ++depth) {
            for (size_t lane = 0; lane < 16; ++lane) {
                levels[depth][lane] += levels[depth - 1][lane];
                levels[depth - 1][lane] = 0;
            }
            if (group & ((step - 1) << (depth * power))) {
                break;
            }
        }
    }
    while (group < groups) {
        accumulate(group++);
    }
    for (size_t depth = 1; depth < 4; ++depth) {
        for (size_t lane = 0; lane < 16; ++lane) {
            levels[0][lane] += levels[depth][lane];
        }
    }
    size_t tail = groups * 16;
    for (; input.size() - tail >= 4; tail += 4) {
        for (size_t lane = 0; lane < 4; ++lane) {
            const float square = input[tail + lane] * input[tail + lane];
            levels[0][lane] += square;
        }
    }
    for (size_t row = 1; row < 4; ++row) {
        for (size_t lane = 0; lane < 4; ++lane) {
            levels[0][lane] += levels[0][row * 4 + lane];
        }
    }
    float sum = 0;
    for (; tail < input.size(); ++tail) {
        sum += input[tail] * input[tail];
    }
    for (size_t lane = 0; lane < 4; ++lane) {
        sum += levels[0][lane];
    }
    return sum;
}
} // namespace engine::cpu::detail
