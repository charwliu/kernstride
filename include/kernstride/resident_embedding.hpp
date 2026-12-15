/**
 * @file
 * @brief 不暴露设备SDK的嵌入扩展；保留既有常驻RoPE入口的行为。
 */
#pragma once
#include "kernstride/resident_rope.hpp"

namespace engine {

/** @brief 在常驻RoPE图上增加F32/BF16嵌入行读取，不允许隐式CPU回退。 */
class ResidentEmbeddingBackend : public ResidentRopeBackend {
public:
    /**
     * @brief 查询嵌入行读取能力，不查询健康状态。
     * @return 能力标志。
     */
    [[nodiscard]]
    virtual bool supports_embedding() const noexcept = 0;

    /**
     * @brief 从不可变具名映射权重读取一行，返回本代际的独立常驻F32。
     * @param weight 二维行主序有限F32/BF16权重；名称、映射和字节必须保持身份不变。
     * @param row 小于矩阵行数的零基词元ID。
     * @return 行宽个有限F32，包含次正规数和有符号零。
     * @details F32按位复制、BF16按位扩展；不在主机解码或下载嵌入，不接受量化权重。
     */
    virtual Result<ResidentValue> embedding_resident(const Tensor& weight, uint64_t row) = 0;
};
} // namespace engine
