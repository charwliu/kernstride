/** @file
 * @brief GPU路由产生的常驻U32专家索引；普通执行不读取其主机映射。
 */
#pragma once
#include <cstdint>
#include <memory>

namespace engine::gpu {
class MetalMatvec;
/** @brief 独占持有设备专家编号和逻辑预算，不能当作F32向量使用。
 * @note 维持原上下文寿命；调用、移动和析构须串行。有效句柄不等于上下文健康。
 */
class MetalExpertIndices {
    struct Impl;
    std::unique_ptr<Impl> impl_;
    explicit MetalExpertIndices(std::unique_ptr<Impl> impl);
    friend class MetalMatvec;

public:
    /** @brief 创建空句柄。 */
    MetalExpertIndices() noexcept;
    /** @brief 禁止复制。 @param other 原对象。 */
    MetalExpertIndices(const MetalExpertIndices& other) = delete;
    /** @brief 禁止复制赋值。 @param other 原对象。 @return 不可用。 */
    MetalExpertIndices& operator=(const MetalExpertIndices& other) = delete;
    /** @brief 转移设备所有权。 @param other 原对象。 */
    MetalExpertIndices(MetalExpertIndices&& other) noexcept;
    /** @brief 释放旧存储并转移所有权。 @param other 原对象。 @return 当前对象。 */
    MetalExpertIndices& operator=(MetalExpertIndices&& other) noexcept;
    /** @brief 完成同步使用后释放存储并归还预算。 */
    ~MetalExpertIndices();
    /** @brief 是否持有存储。 @return 空/移动后为false。 */
    bool valid() const noexcept;
    /** @brief 所选编号数。 @return 空/移动后为0。 */
    uint32_t size() const noexcept;
    /** @brief 原路由专家总数。 @return 空/移动后为0。 */
    uint32_t expert_count() const noexcept;
};
} // namespace engine::gpu
