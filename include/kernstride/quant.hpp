/**
 * @file
 * @brief 浮点位模式转换、GGML 块解码及 MLX MXFP8 解码。
 */
#pragma once

#include "kernstride/container.hpp"

/**
 * @brief 标量 CPU 量化解码与 F32 诊断算子。
 */
namespace engine::cpu {

/**
 * @brief 将 IEEE F16 位模式转换为 F32，保留符号零、无穷和 NaN 表示。
 * @param bits F16 的原始 16 位编码。
 * @return 转换后的 F32 值。
 */
float f16_to_f32(uint16_t bits) noexcept;
/**
 * @brief 按最近偶数舍入将 F32 转为 IEEE binary16；保留符号零并静默化 NaN。
 * @param value 原始 F32 值，有限值超出 F16 范围时舍入为无穷。
 * @return F16 原始位模式；调用方负责拒绝不允许的非有限存储结果。
 */
uint16_t f32_to_f16(float value) noexcept;

/**
 * @brief 将 BF16 位模式扩展为 F32，高 16 位保持不变。
 * @param bits BF16 原始编码。
 * @return 低 16 位补零后的 F32 值。
 */
float bf16_to_f32(uint16_t bits) noexcept;

/**
 * @brief 将 F32 按最近偶数舍入转换为 BF16，并保留 NaN 类别。
 * @param value 待转换值；NaN 将设置静默位。
 * @return BF16 原始编码。
 */
uint16_t f32_to_bf16(float value) noexcept;

/**
 * @brief 解码 MLX MXFP8 的 E4M3 数据码及 E8M0 分组尺度。
 * @param code 单个 8 位数据码；指数 15 仍为有限值，未缩放的 0x7f/0xff 为正负 480。
 * @param scale 分组共享尺度编码，以 2 的幂缩放；255 产生 NaN。
 * @return 缩放后的 F32；尺度与结果不在此接口中进行有限性拒绝。
 * @note 此处遵循 MLX 数据编码，不能替换为其他 E4M3 变体。
 */
float mxfp8_to_f32(uint8_t code, uint8_t scale) noexcept;

/**
 * @brief 将支持的浮点或 GGML 量化存储解码到调用方提供的 F32 缓冲区。
 * @param type F32、F16、BF16、Q8_0、Q4_K、Q5_K 或 Q6_K。
 * @param input 精确匹配完整块数量的原始字节，允许未对齐地址。
 * @param[out] output 元素数须为该类型块元素数的整数倍。
 * @return 成功，或不支持类型、块数、字节数及溢出错误。
 * @pre 输入与输出存储不得重叠。
 * @note 不检查解码结果的有限性；U32/U8 打包存储应使用专门的量化视图。
 */
Result<void> decode(DType type, std::span<const std::byte> input, std::span<float> output);

/** @brief 解码绑定后的 MLX 仿射矩阵中一行，行号可跨专家维。 */
Result<void> decode_affine_row(const Tensor& weight, uint64_t row, std::span<float> output);

/**
 * @brief 按每 32 个数据码共用一个尺度解码连续 MXFP8 元素。
 * @param packed 每元素一字节的数据码序列。
 * @param scales 每 32 个元素一字节的 E8M0 尺度序列。
 * @param[out] output 解码目标，长度须为 32 的整数倍且与 packed 相等。
 * @return 成功；任一长度关系不成立时返回 bounds。
 * @pre 输入与输出存储不得重叠。
 * @note 不拒绝 NaN 或无穷结果，调用方可在具体数值算子中检查。
 */
Result<void>
decode_mxfp8(std::span<const std::byte> packed, std::span<const std::byte> scales, std::span<float> output);

} // namespace engine::cpu
