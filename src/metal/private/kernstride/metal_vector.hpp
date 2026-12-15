/** @file
 * @brief 同一Metal上下文内可串接算子的常驻F32向量；公共接口不暴露SDK类型。
 */
#pragma once
#include <cstdint>
#include <memory>

namespace engine::gpu {
class MetalMatvec;
/** @brief 独立拥有Shared/Tracked缓冲区的不可复制F32向量。
 * @note 保持所属上下文存活；句柄有效性不表示上下文健康。调用与析构须串行。
 * 不暴露主机映射指针，算子之间无需回传F32数据；显式下载另行复制。
 */
class MetalVector {
    struct Impl;
    std::unique_ptr<Impl> impl_;
    explicit MetalVector(std::unique_ptr<Impl> impl);
    friend class MetalMatvec;

public:
    /** @brief 创建仅供移动赋值使用的空句柄。 */
    MetalVector() noexcept;

    /**
     * @brief 禁止复制。
     * @param other 原对象。
     */
    MetalVector(const MetalVector& other) = delete;

    /**
     * @brief 禁止复制赋值。
     * @param other 原对象。
     * @return 不可用。
     */
    MetalVector& operator=(const MetalVector& other) = delete;

    /**
     * @brief 转移所有权。
     * @param other 原对象。
     */
    MetalVector(MetalVector&& other) noexcept;

    /**
     * @brief 释放旧资源并转移所有权。
     * @param other 原对象。
     * @return 当前对象。
     */
    MetalVector& operator=(MetalVector&& other) noexcept;

    /** @brief 释放已无在途命令使用的资源并归还预算。 */
    ~MetalVector();

    /**
     * @brief 是否持有资源，不查询上下文健康。
     * @return 有效句柄标志。
     */
    [[nodiscard]]
    bool valid() const noexcept;
    /**
     * @brief F32元素数。
     * @return 空或被移动对象返回零。
     */
    [[nodiscard]]
    uint64_t size() const noexcept;
};
} // namespace engine::gpu
