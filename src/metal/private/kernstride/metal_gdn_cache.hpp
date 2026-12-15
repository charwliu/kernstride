/** @file
 * @brief 单层GDN的独占设备状态、延迟提交结果与显式诊断快照。 */
#pragma once
#include <cstdint>
#include <memory>
#include <vector>
#include "kernstride/metal_vector.hpp"
#include "kernstride/tensor.hpp"
namespace engine::gpu {
class MetalMatvec;
/** @brief 单词元 GDN 张量图降低后的逐算子执行配置，可在同形状层之间复用。 */
class MetalGdnPlan {
    tensor::GdnNormOptions qkv_;
    tensor::GdnGateMath gates_;
    tensor::ActivationSpec silu_;
    tensor::RmsOptions output_norm_;
    MetalGdnPlan(tensor::GdnNormOptions qkv, tensor::GdnGateMath gates, tensor::ActivationSpec silu,
                 tensor::RmsOptions output_norm);
    friend class MetalMatvec;

public:
    static Result<MetalGdnPlan> compile(tensor::GdnNormOptions qkv, tensor::GdnGateMath gates);
};

/** @brief 单层卷积历史和递推矩阵，调用与析构须串行；有效句柄不表示上下文健康。 */
class MetalGdnCache {
    struct Impl;
    std::unique_ptr<Impl> impl_;
    explicit MetalGdnCache(std::unique_ptr<Impl> impl);
    friend class MetalMatvec;

public:
    /** @brief 创建空句柄。 */
    MetalGdnCache() noexcept;
    /** @brief 禁止复制。 @param other 原对象。 */
    MetalGdnCache(const MetalGdnCache& other) = delete;
    /** @brief 禁止复制赋值。 @param other 原对象。 @return 不可用。 */
    MetalGdnCache& operator=(const MetalGdnCache& other) = delete;
    /** @brief 转移所有权，不改变已有pending的身份。 @param other 原对象。 */
    MetalGdnCache(MetalGdnCache&& other) noexcept;
    /** @brief 释放旧状态并转移所有权。 @param other 原对象。 @return 当前对象。 */
    MetalGdnCache& operator=(MetalGdnCache&& other) noexcept;
    /** @brief 归还设备状态及预算，不等待未授权的并发使用。 */
    ~MetalGdnCache();
    /** @brief 查询句柄。 @return 是否拥有缓存。 */
    bool valid() const noexcept;
    /** @brief 已提交词元数。 @return 空句柄为零。 */
    uint32_t size() const noexcept;
    /** @brief 声明容量。 @return 空句柄为零。 */
    uint32_t capacity() const noexcept;
};
/** @brief 已计算但未提交的新历史/状态，output可供输出投影使用；不允许复制。 */
class MetalGdnPending {
    struct Impl;
    std::unique_ptr<Impl> impl_;
    MetalVector output_;
    friend class MetalMatvec;

public:
    /** @brief 创建空结果。 */
    MetalGdnPending() noexcept;
    /** @brief 禁止复制。 @param other 原对象。 */
    MetalGdnPending(const MetalGdnPending& other) = delete;
    /** @brief 禁止复制赋值。 @param other 原对象。 @return 不可用。 */
    MetalGdnPending& operator=(const MetalGdnPending& other) = delete;
    /** @brief 转移未提交结果。 @param other 原对象。 */
    MetalGdnPending(MetalGdnPending&& other) noexcept;
    /** @brief 丢弃旧结果并转移。 @param other 原对象。 @return 当前对象。 */
    MetalGdnPending& operator=(MetalGdnPending&& other) noexcept;
    /** @brief 未提交状态直接丢弃；不修改原缓存。 */
    ~MetalGdnPending();
    /** @brief 是否仍有未提交状态；不查询上下文健康。 @return commit后或空句柄为false。 */
    bool ready() const noexcept;
    /** @brief 输出门控向量，形状[value_heads,128]，commit后仍由本对象持有。
     * @return 只读设备向量；引用有效至本对象被移动或销毁，空对象返回空向量。 */
    const MetalVector& output() const noexcept;
};
/** @brief 显式观察用CPU副本，计算路径不使用此快照。 */
struct MetalGdnSnapshot {
    std::vector<float> convolution; ///< [channels,3]，最旧到最新。
    std::vector<float> recurrent;   ///< [value_head,value_coordinate,key_coordinate]，两坐标均128。
    uint32_t position = 0;          ///< 已提交词元数。
};
} // namespace engine::gpu
