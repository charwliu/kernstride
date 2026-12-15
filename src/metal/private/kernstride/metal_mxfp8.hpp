/** @file
 * @brief 固定MXFP8编码及独立32项尺度的常驻矩阵所有权。
 */
#pragma once
#include <cstdint>
#include <memory>

namespace engine::gpu {
class MetalMatvec;
/** @brief 独立拥有MXFP8字节和尺度副本的常驻矩阵，不将U8/U32误当作普通浮点权重。
 * @details 与创建执行器共用上下文及逻辑预算；所有调用和析构须串行，允许矩阵晚于执行器释放。
 * 码值解码固定为256 个码字（最大绝对值 480），尺度255拒绝；不声明其他FP8编码兼容。
 */
class MetalMxfp8Matrix {
    struct Impl;
    std::unique_ptr<Impl> impl_;
    explicit MetalMxfp8Matrix(std::unique_ptr<Impl> impl);
    friend class MetalMatvec;

public:
    /** @brief 创建空占位句柄。 */
    MetalMxfp8Matrix() noexcept;
    /** @brief 禁止复制。 @param other 原对象。 */
    MetalMxfp8Matrix(const MetalMxfp8Matrix& other) = delete;
    /** @brief 禁止复制赋值。 @param other 原对象。 @return 不可用。 */
    MetalMxfp8Matrix& operator=(const MetalMxfp8Matrix& other) = delete;
    /** @brief 转移权重及尺度所有权。 @param other 原对象。 */
    MetalMxfp8Matrix(MetalMxfp8Matrix&& other) noexcept;
    /** @brief 释放旧副本后转移所有权。 @param other 原对象。 @return 当前对象。 */
    MetalMxfp8Matrix& operator=(MetalMxfp8Matrix&& other) noexcept;
    /** @brief 先释放已完成使用的两份缓冲区，再归还预算。 */
    ~MetalMxfp8Matrix();
    /** @brief 是否持有矩阵；不查询上下文健康。 @return 有效标志。 */
    bool valid() const noexcept;
    /** @brief 行数。 @return 空或移动对象为零。 */
    uint64_t rows() const noexcept;
    /** @brief 逻辑列数，每项一个码字节。 @return 空或移动对象为零。 */
    uint64_t columns() const noexcept;
};
} // namespace engine::gpu
