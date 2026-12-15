/**
 * @file
 * @brief 固定128维、完整历史的设备注意力及独占KV缓存；公共接口不暴露Metal类型。
 */
#pragma once
#include <cstdint>
#include <memory>
#include <string_view>
#include <vector>

#include "kernstride/metal_vector.hpp"

namespace engine::gpu {
class MetalMatvec;
/** @brief GPU注意力数值身份；指数与SDK expf独立，不自动继承CPU模型验收。 */
inline constexpr std::string_view metal_attention_math_profile = "msl400-sdk128-qk-pv-range-exp-four-lane-f32-v1";
/** @brief 独占完整历史F32 KV；布局为位置、KV头、128维，调用与析构须串行。
 * @note 有效句柄不表示上下文健康；提交后失败时禁止导出或重用缓存。
 */
class MetalAttentionCache {
    struct Impl;
    std::unique_ptr<Impl> impl_;
    explicit MetalAttentionCache(std::unique_ptr<Impl> impl);
    friend class MetalMatvec;

public:
    /** @brief 创建空句柄。 */
    MetalAttentionCache() noexcept;

    /** @brief 禁止复制。 @param other 原对象。 */
    MetalAttentionCache(const MetalAttentionCache& other) = delete;

    /** @brief 禁止复制赋值。 @param other 原对象。 @return 不可用。 */
    MetalAttentionCache& operator=(const MetalAttentionCache& other) = delete;

    /** @brief 转移缓存所有权。 @param other 原对象。 */
    MetalAttentionCache(MetalAttentionCache&& other) noexcept;

    /** @brief 释放旧缓存并转移所有权。 @param other 原对象。 @return 当前对象。 */
    MetalAttentionCache& operator=(MetalAttentionCache&& other) noexcept;

    /** @brief 释放已无在途使用的缓冲区并归还预算。 */
    ~MetalAttentionCache();

    /**
     * @brief 查询句柄。
     * @return 是否持有缓存，不查询上下文健康。
     */
    [[nodiscard]]
    bool valid() const noexcept;

    /**
     * @brief 已提交词元数。
     * @return 空句柄为零。
     */
    [[nodiscard]]
    uint64_t size() const noexcept;

    /**
     * @brief 最大词元数。
     * @return 空句柄为零。
     */
    [[nodiscard]]
    uint64_t capacity() const noexcept;
};
/** @brief 同一次注意力计算的独立常驻输出；无隐式下载。 */
struct MetalAttentionOutput {
    MetalVector values;        ///< 查询头、128维的注意力输出。
    MetalVector scores;        ///< 查询头、当前完整历史的缩放QK分数。
    MetalVector probabilities; ///< 同布局的概率；指数采用独立GPU数值配置。
};
/** @brief 显式诊断快照；计算路径不使用此主机副本。 */
struct MetalAttentionSnapshot {
    std::vector<float> keys;   ///< 有效前缀或完整物理槽，位置、KV头、维度。
    std::vector<float> values; ///< 与keys相同布局。
    uint64_t size = 0;         ///< 成功提交的词元数。
};
} // namespace engine::gpu
