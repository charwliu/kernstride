/**
 * @file
 * @brief 标量 F32 诊断配置的归一化、投影、softmax 与 RoPE 算子。
 */
#pragma once

#include "kernstride/quant.hpp"

namespace engine::cpu {

/** @brief RMSNorm 的逐元素增益解释方式。 */
enum class Gain {
    none,     ///< 不使用权重，增益为 1。
    ordinary, ///< 直接使用 weight 作为增益。
    centered  ///< 使用 1 + weight 作为增益。
};

/** @brief RMS 平方和的累加精度；平方本身始终在 F32 中计算。 */
enum class RmsReduction {
    f32,            ///< 按元素顺序累加 F32 平方和的原始诊断配置。
    f64_sum,        ///< 将每个已舍入 F32 平方转为 F64 累加，再将均值舍入至 F32。
    arm_cascade_f32 ///< 四通道四级分组 F32 平方和；仅 RMSNorm，要求最近偶数舍入。
};

/** @brief F32 点积的累加与归约配置。 */
enum class DotReduction {
    sequential_f32,      ///< 原始逐元素 F32 乘法与加法，不融合。
    arm_fma16,           ///< 冻结 LLVM 23 ARM 的 16 路 FMA、树形归约及 F32 尾部运算。
    arm_fma64,           ///< 每 2048 项以 64 路 FMA 分组归约，部分和顺序合并；余数顺序 FMA，仅 dot/matvec。
    arm_fma64_unblocked, ///< 不分面板的 64 路 FMA，四通道向量对半归约，尾部顺序 FMA。
    arm_matrix_fma64     ///< 仅 matvec：矩阵元素数达到 2^21 时分 2048 面板，否则不分块；dot/GDN 不接受。
};
/**
 * @brief 计算两个 F32 向量的点积。
 * @param x 非空有限输入。
 * @param y 与 x 等长的有限输入。
 * @param reduction 数值配置；arm_fma16 对应既有冻结 ARM 单列参考，两个 64 路配置要求最近偶数舍入；arm_matrix_fma64
 * 只用于 matvec。
 * @return 有限点积或参数、数值错误；不声明其他后端的归约兼容性。
 */
Result<float>
dot_f32(std::span<const float> x, std::span<const float> y, DotReduction reduction = DotReduction::sequential_f32);

/**
 * @brief 以指定精度顺序累加平方和执行 RMSNorm，并应用指定增益。
 * @param x 非空且全部有限的输入向量。
 * @param weight 增益向量；Gain::none 时必须为空，否则长度与 x 相同且全部有限。
 * @param epsilon 有限且大于零的分母稳定项。
 * @param gain 增益解释方式。
 * @param reduction 平方和累加精度，默认保持原始 F32 诊断配置。
 * @return 与 x 等长的归一化结果；维度、参数或非有限中间结果不合法时返回失败。
 * @note CPU 构建关闭浮点收缩；此诊断配置不模拟 llama.cpp 的临时 Q8 激活量化，
 * 也不模拟 MLX BF16 的全部舍入边界。
 */
Result<std::vector<float>> rms_norm(std::span<const float> x, std::span<const float> weight, float epsilon, Gain gain,
                                    RmsReduction reduction = RmsReduction::f32);

/**
 * @brief 逐块解码权重并计算行主序矩阵与向量的乘积。
 * @param type decode() 支持的数值存储类型，不接受 U32/U8 打包整数。
 * @param weights 连续存放 rows 行的权重字节，不含行间填充。
 * @param rows 输出行数，须为正数且可分配对应 F32 输出。
 * @param columns 每行元素数，须为正数、等于 x 长度且为量化块元素数的整数倍。
 * @param x 全部有限的输入向量。
 * @param reduction 默认逐元素 F32；ARM 配置支持 F32 或逐行解码的 BF16 权重，量化权重使用独立 Q8 投影接口。
 * @return 长度为 rows 的向量，或形状、存储长度、类型、溢出及数值错误。
 * @note 默认各行按元素顺序进行 F32 累加；arm_fma16 按 dot_f32 的固定分组归约。
 * 两者均不完整展开权重矩阵。
 */
Result<std::vector<float>> matvec(DType type, std::span<const std::byte> weights, uint64_t rows, uint64_t columns,
                                  std::span<const float> x, DotReduction reduction = DotReduction::sequential_f32);

/**
 * @brief 使用独立数据码与分组尺度执行 MXFP8 行主序矩阵向量乘法。
 * @param packed 恰好 rows * columns 个数据字节，按行连续。
 * @param scales 恰好 rows * columns / 32 个尺度字节，按行连续。
 * @param rows 正的输出行数。
 * @param columns 正的输入宽度，须为 32 的整数倍且等于 x 长度。
 * @param x 全部有限的输入向量。
 * @return 长度为 rows 的 F32 向量，或维度、长度、溢出及非有限数值错误。
 */
Result<std::vector<float>> matvec_mxfp8(std::span<const std::byte> packed, std::span<const std::byte> scales,
                                        uint64_t rows, uint64_t columns, std::span<const float> x);

/** @brief 稳定 softmax 的指数与归约配置。 */
enum class SoftmaxMath {
    sequential_f32,   ///< 既有 SDK F32 指数、顺序求和及逐项除法。
    four_lane_sdk_f32 ///< SDK F32 指数，四路交叉归约及乘倒数；要求最近偶数舍入，不承诺外部指数逐位一致。
};
/**
 * @brief 通过减去最大值计算稳定的标量 F32 softmax，保留既有顺序行为和符号。
 * @param x 非空 logits；允许负无穷作为掩码，但至少存在一个有限值。
 * @return 同长概率向量；NaN、正无穷、全掩码或分母非法时返回 numerical。
 */
Result<std::vector<float>> softmax(std::span<const float> x);

/**
 * @brief 使用明确的求和和归一化顺序计算稳定 softmax。
 * @param x 非空分数；允许负无穷表示掩码，至少一项有限，不接受 NaN/正无穷。
 * @param math 显式算术；四路配置要求最近偶数舍入，尾项进入相应通道后交叉归约。
 * @return 与输入等长的有限概率，或参数、数值和舍入环境错误。
 * @note 四路配置使用 SDK expf，不模拟外部数学库；此组件配置不改变模型默认算术。
 */
Result<std::vector<float>> softmax(std::span<const float> x, SoftmaxMath math);

/** @brief 半区 RoPE 的角度与旋转舍入配置。 */
enum class RopeMath {
    direct_f64,        ///< 每个频率独立用 F64 幂计算，保留原诊断路径。
    arm_recurrent_f32, ///< F32 频率递推、macOS 成对 sincosf 和显式 FMA，对齐冻结文本参考。
    independent_f32    ///< F32 正幂倒数、独立频率/角度、SDK sinf/cosf 和分步乘加；非融合。
};
/**
 * @brief 对每个注意力头执行前后半区配对的旋转位置编码。
 * @param x 按 [heads, head_dim] 连续排列且全部有限的输入。
 * @param heads 正的注意力头数。
 * @param head_dim 正的单头宽度。
 * @param rotary_dim 参与旋转的前缀长度，须为正偶数且不大于 head_dim。
 * @param position 非负位置索引；direct_f64 最大为 2 的 53 次方，F32 配置最大为 INT32_MAX。
 * @param theta 有限且大于零的频率底数。
 * @param math 角度和旋转算术；默认保留原 F64 诊断行为。
 * @return 同长输出；每头 rotary_dim 之后的元素原样保留，参数或数值非法时返回失败。
 * @details 每头前缀中第 j 个元素与第 j + rotary_dim / 2 个元素配对；
 * F32 配置要求最近偶数舍入，theta 转为 F32 后仍为正有限数。independent_f32 不声明其他数学库的三角函数逐位等价。
 * 仅表示文本的相同位置轴，
 * 不实现视觉多轴位置、频率因子、YaRN 或幅度缩放。
 */
Result<std::vector<float>>
rope_half_split(std::span<const float> x, uint64_t heads, uint64_t head_dim, uint64_t rotary_dim, uint64_t position,
                double theta, RopeMath math = RopeMath::direct_f64);
} // namespace engine::cpu
