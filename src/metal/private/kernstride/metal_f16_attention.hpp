/** @file
 * @brief 固定256维ARM F16注意力、原生16位设备KV与延迟提交；公共接口不暴露Metal类型。 */
#pragma once
#include <cstdint>
#include <memory>
#include <string_view>
#include <vector>
#include "kernstride/metal_vector.hpp"
#include "kernstride/tensor.hpp"
namespace engine::gpu {
class MetalMatvec;
/** @brief 固定ARM F16点积、向量exp、四项F32/F64归一化及F16概率PV规则。 */
inline constexpr std::string_view metal_f16_attention_math_profile = "msl400-arm-f16-d256-vector-exp-f64-softmax-v1";
/** @brief 独占F16 KV，布局为位置、KV头、256维，所有操作与析构须串行。 */
class MetalF16AttentionCache {
    struct Impl;
    std::unique_ptr<Impl> impl_;
    explicit MetalF16AttentionCache(std::unique_ptr<Impl> impl);
    friend class MetalMatvec;

public:
    /** @brief 创建空句柄。 */
    MetalF16AttentionCache() noexcept;
    /** @brief 禁止复制。 @param other 原对象。 */
    MetalF16AttentionCache(const MetalF16AttentionCache& other) = delete;
    /** @brief 禁止复制赋值。 @param other 原对象。 @return 不可用。 */
    MetalF16AttentionCache& operator=(const MetalF16AttentionCache& other) = delete;
    /** @brief 转移缓存，不改变pending身份。 @param other 原对象。 */
    MetalF16AttentionCache(MetalF16AttentionCache&& other) noexcept;
    /** @brief 释放原缓存后转移。 @param other 原对象。 @return 当前对象。 */
    MetalF16AttentionCache& operator=(MetalF16AttentionCache&& other) noexcept;
    /** @brief 释放设备状态及预算。 */
    ~MetalF16AttentionCache();
    /** @brief 查询句柄，不表示上下文健康。 @return 是否持有缓存。 */
    bool valid() const noexcept;
    /** @brief 已提交词元数。 @return 空句柄为零。 */
    uint32_t size() const noexcept;
    /** @brief 固定容量。 @return 空句柄为零。 */
    uint32_t capacity() const noexcept;
};
/** @brief 同一次256维完整注意力的常驻输出，没有隐式下载。 */
struct MetalF16AttentionOutput {
    MetalVector values;        ///< 查询头、256维的F32结果。
    MetalVector scores;        ///< 查询头、有效历史的F32缩放QK。
    MetalVector probabilities; ///< 同scores布局的转换到F16前的F32概率。
};
/** @brief 未提交的当前F16 K/V及独立结果；丢弃不会修改缓存，禁止复制。 */
class MetalF16AttentionPending {
    struct Impl;
    std::unique_ptr<Impl> impl_;
    MetalF16AttentionOutput output_;
    friend class MetalMatvec;

public:
    /** @brief 创建空结果。 */
    MetalF16AttentionPending() noexcept;
    /** @brief 禁止复制。 @param other 原对象。 */
    MetalF16AttentionPending(const MetalF16AttentionPending& other) = delete;
    /** @brief 禁止复制赋值。 @param other 原对象。 @return 不可用。 */
    MetalF16AttentionPending& operator=(const MetalF16AttentionPending& other) = delete;
    /** @brief 转移未提交状态与输出。 @param other 原对象。 */
    MetalF16AttentionPending(MetalF16AttentionPending&& other) noexcept;
    /** @brief 丢弃旧结果后转移。 @param other 原对象。 @return 当前对象。 */
    MetalF16AttentionPending& operator=(MetalF16AttentionPending&& other) noexcept;
    /** @brief 直接丢弃未提交状态，不修改缓存。 */
    ~MetalF16AttentionPending();
    /** @brief 查询待提交身份，不表示上下文健康。 @return commit后为false。 */
    bool ready() const noexcept;
    /** @brief 常驻输出，commit后仍保留。 @return 引用有效至本对象移动或销毁。 */
    const MetalF16AttentionOutput& output() const noexcept;
};
/** @brief 单词元 Qwen 注意力入口的张量图配置，由常驻层共享。 */
class MetalQwenAttentionPlan {
    uint32_t capacity_;
    uint32_t heads_, kv_heads_, width_, rotary_;
    tensor::RmsOptions norm_;
    tensor::RotaryProducts rotation_;
    tensor::AttentionMath attention_;
    tensor::ActivationSpec activation_;
    friend class MetalMatvec;

public:
    static Result<MetalQwenAttentionPlan> compile(uint32_t capacity, float epsilon);

private:
    MetalQwenAttentionPlan(uint32_t capacity, uint32_t heads, uint32_t kv_heads, uint32_t width, uint32_t rotary,
                           tensor::RmsOptions norm, tensor::RotaryProducts rotation, tensor::AttentionMath attention,
                           tensor::ActivationSpec activation);
};

/** @brief Qwen完整注意力非投影链的常驻结果及未提交KV；所有中间值仅供显式诊断。
 * @details 析构丢弃pending，不推进缓存。调用方完成输出投影和观察后再共同提交attention。 */
struct MetalQwenAttentionFront {
    MetalVector query;                  ///< 从交错Q/G提取的Q。
    MetalVector gate;                   ///< 从交错Q/G提取的G。
    MetalVector query_norm;             ///< 256维逐头归一化Q。
    MetalVector key_norm;               ///< 256维逐头归一化K。
    MetalVector query_rope;             ///< ARM乘法后FMA旋转Q。
    MetalVector key_rope;               ///< ARM乘法后FMA旋转K。
    MetalVector gate_sigmoid;           ///< 固定参考sigmoid门控。
    MetalVector values;                 ///< F16注意力输出乘门控，待输出投影。
    MetalF16AttentionPending attention; ///< 未提交当前F16 KV及分数/概率/原始注意力输出。
};
/** @brief 显式诊断原始F16位；计算路径不保留主机KV影子。 */
struct MetalF16AttentionSnapshot {
    std::vector<uint16_t> keys;   ///< 逻辑有效前缀或完整物理槽，位置、KV头、256维。
    std::vector<uint16_t> values; ///< 与keys相同布局。
    uint32_t size = 0;            ///< 已提交词元数。
};
} // namespace engine::gpu
