/**
 * @file
 * @brief 不暴露设备SDK的常驻完整历史注意力与独占KV；数值配置必须显式匹配。
 */
#pragma once
#include <string_view>
#include "kernstride/attention.hpp"
#include "kernstride/resident_embedding.hpp"

namespace engine {
/** @brief 当前支持的GPU指数配置，独立于SDK expf。 */
inline constexpr std::string_view resident_attention_math_profile = "msl400-sdk128-qk-pv-range-exp-four-lane-f32-v1";
/** @brief 后端独占的完整历史设备KV；调用方不得假设健康或跨reset复用。 */
class ResidentAttentionState {
protected:
    /** @brief 仅允许后端实现创建状态。 */
    ResidentAttentionState() = default;

public:
    /** @brief 禁止复制。
     * @param other 源对象。
     */
    ResidentAttentionState(const ResidentAttentionState& other) = delete;
    /** @brief 禁止复制赋值。
     * @param other 源对象。
     * @return 不可用。
     */
    ResidentAttentionState& operator=(const ResidentAttentionState& other) = delete;

    /** @brief 释放无在途访问的独立状态。 */
    virtual ~ResidentAttentionState() = default;

    /**
     * @brief 已提交词元数，不查询后端健康。
     * @return 下一位置。
     */
    [[nodiscard]]
    virtual uint64_t size() const noexcept = 0;

    /**
     * @brief 最大词元数。
     * @return 创建时容量。
     */
    [[nodiscard]]
    virtual uint64_t capacity() const noexcept = 0;
};
/** @brief 独占可移动的设备KV。 */
using ResidentAttentionValue = std::unique_ptr<ResidentAttentionState>;
/** @brief 在嵌入/RoPE常驻图上增加完整GPU注意力；不允许CPU计算或主机KV影子。 */
class ResidentAttentionBackend : public ResidentEmbeddingBackend {
public:
    /**
     * @brief 查询完整注意力能力，不查询健康。
     * @return 能力标志。
     */
    [[nodiscard]]
    virtual bool supports_attention() const noexcept = 0;

    /**
     * @brief 明确指数及归约数值身份。
     * @return 支持时返回固定配置，其他情况为空。
     */
    [[nodiscard]]
    virtual std::string_view attention_math_profile() const noexcept = 0;

    /**
     * @brief 创建并GPU清零完整物理KV，不上传CPU零数组。
     * @param query_heads 查询头数。
     * @param kv_heads KV头数。
     * @param capacity 最大消费数。
     * @return 当前代际的独占空缓存；固定头宽128。
     */
    virtual Result<ResidentAttentionValue>
    create_attention_resident(uint32_t query_heads, uint32_t kv_heads, uint32_t capacity) = 0;

    /**
     * @brief 完整GPU QK/softmax/PV后提交K/V并推进状态，返回独立常驻输出。
     * @param state 当前代际状态。
     * @param query 查询。
     * @param key 当前K。
     * @param value 当前V。
     * @return 查询头×128的常驻有限F32；不下载Q/K/V、概率或注意力输出。
     */
    virtual Result<ResidentValue> attention_resident(ResidentAttentionState& state, const ResidentVector& query,
                                                     const ResidentVector& key, const ResidentVector& value) = 0;

    /**
     * @brief 显式下载完整KV用于验收，计算路径不调用此接口。
     * @param state 当前代际健康缓存。
     * @param order 逻辑有效前缀或完整物理槽。
     * @return 独立F32快照；reset使旧状态句柄失效。
     */
    virtual Result<cpu::KVSnapshot>
    attention_snapshot_resident(const ResidentAttentionState& state, cpu::KVOrder order) = 0;
};
} // namespace engine
