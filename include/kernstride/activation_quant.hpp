/** @file
 * @brief Qwen CPU 投影的临时 Q8 激活量化与整数点积。 */
#pragma once
#include <array>
#include <vector>
#include <span>

#include "kernstride/container.hpp"

namespace engine::cpu {
/** @brief 临时 Q8 投影的整数积归约方式；不改变激活量化或权重存储。 */
enum class Q8Reduction {
    vector_dot, ///< 保留普通 ARM vec_dot 的交错四通道及奇偶块归约。
    block_fma,  ///< 每块 32 项先精确整数求和，再按块序逐次 FMA；匹配冻结 packed 单列核。
    packed      ///< Q8_0 逐块 FMA；K 型复现冻结 packed 单列核的分组、偏置和舍入顺序。
};

/** @brief 每 32 元素共用 F16 尺度的临时激活块；不是外部文件 ABI。 */
struct ActivationQ8_0 {
    uint16_t scale = 0;             ///< 最近偶数舍入后的 F16 尺度位模式。
    std::array<int8_t, 32> codes{}; ///< 有符号数据码。
};

/** @brief 每 256 元素共用带符号 F32 尺度的临时激活块。 */
struct ActivationQ8_K {
    float scale = 0;                 ///< 最大绝对值对应的首个元素决定尺度符号。
    std::array<int8_t, 256> codes{}; ///< 有符号数据码。
    std::array<int16_t, 16> sums{};  ///< 连续 16 个数据码的精确整数和。
};

/**
 * @brief 按 ARM 最近偶数规则量化 Q8_0 激活。
 * @param x 非空有限输入，长度为 32 的倍数；要求当前浮点环境为 FE_TONEAREST。
 * @return 临时激活块；尺度溢出、倒数溢出或不支持的浮点环境返回错误。
 * @note 数据码使用未舍入的 F32 尺度计算，再将尺度存为 F16。
 */
Result<std::vector<ActivationQ8_0>> quantize_activation_q8_0(std::span<const float> x);

/**
 * @brief 以首个绝对值最大元素的 -127 映射量化 Q8_K 激活。
 * @param x 非空有限输入，长度为 256 的倍数；要求 FE_TONEAREST。
 * @return 临时激活块；全零块的尺度、数据码和分组和全部清零。
 */
Result<std::vector<ActivationQ8_K>> quantize_activation_q8_k(std::span<const float> x);

/**
 * @brief 临时量化激活后执行 Q8_0/Q4_K/Q5_K/Q6_K 权重整数投影。
 * @param type 四种受支持的权重类型之一。
 * @param weights 连续行主序权重字节，可未对齐；精确匹配矩阵大小。
 * @param rows 正的输出行数。
 * @param columns 正的输入宽度，等于 x 长度且为权重块宽度的倍数。
 * @param x 有限输入，临时激活只量化一次并在各行复用。
 * @param reduction 默认普通 vec_dot；block_fma 仅支持 Q8_0；packed 支持全部四种权重的冻结单列算术。
 * @return F32 输出或参数、存储、非有限中间结果错误。
 * @details 整数分组、显式 FMA 和 Q8_0 四通道归约针对冻结的 ARM 单列参考路径。
 * block_fma/packed 直接读取原始 GGUF 行，无需重排权重；复现 packed 核每个输出的算术顺序。
 * Q6_K先在16项共同尺度内求精确整数和，便于编译器向量化；块间F32归约顺序不变。
 * 不声明打包存储、固定SIMD指令、性能收益、多列批处理、其他架构或整模型的数值兼容性。
 */
Result<std::vector<float>> matvec_q8(DType type, std::span<const std::byte> weights, uint64_t rows, uint64_t columns,
                                     std::span<const float> x, Q8Reduction reduction = Q8Reduction::vector_dot);
} // namespace engine::cpu
