/**
 * @file attention.hpp
 * @brief CPU 因果/GQA 注意力及单层 KV 会话状态。
 * @note 含顺序F32、固定ARM F16及固定128维SDK对照路径；KV可按F32/BF16/F16存储，各配置有独立约束。
 */
#pragma once
#include <span>
#include <variant>
#include <vector>
#include "kernstride/error.hpp"

namespace engine::cpu {
/** @brief 注意力的转换与归约配置。 */
enum class AttentionMath {
    sequential_f32, ///< 旧顺序 F32 点积、softmax 与加权求和。
    arm_f16,        ///< F16 Q/K/P/V、半精度 FMA、256 补齐及冻结 ARM softmax；仅完整文本历史。
    sdk_f32_128     ///< 固定128维、标准sqrt128除法缩放、SDK四路softmax及FMA PV；最多4096完整历史。
};
/** @brief 注意力输入；所有 span 仅在本次调用内借用。 */
struct AttentionInput {
    std::span<const float> queries;     ///< [query_tokens, query_heads, head_dim]。
    std::span<const float> keys;        ///< [key_tokens, kv_heads, head_dim]。
    std::span<const float> values;      ///< 与 keys 相同的轴序。
    uint64_t query_tokens = 0;          ///< 连续查询词元数，必须大于零。
    uint64_t key_tokens = 0;            ///< 连续 KV 词元数，必须大于零。
    uint64_t query_heads = 0;           ///< 查询头数，必须为 KV 头数的整数倍。
    uint64_t kv_heads = 0;              ///< KV 头数。
    uint64_t head_dim = 0;              ///< 每头的 Q/K/V 维度。
    uint64_t query_position = 0;        ///< 首个查询的绝对位置。
    uint64_t key_position = 0;          ///< 首个 KV 的绝对位置。
    uint64_t window = 0;                ///< 可见词元总数，包含当前词元；零表示无滑窗限制。
    float scale = 1;                    ///< 正有限QK乘数；sdk_f32_128要求1/sqrt(128)，按其明确除法顺序计算。
    bool capture_probabilities = false; ///< 是否返回完整概率矩阵，屏蔽位置为零。
    AttentionMath math = AttentionMath::sequential_f32; ///< 算术配置；默认保留旧行为。
};
/** @brief 拥有输出内存的注意力结果。 */
struct AttentionOutput {
    std::vector<float> values;        ///< [query_tokens, query_heads, head_dim]，F32 输出。
    std::vector<float> probabilities; ///< 可选 [query_tokens, query_heads, key_tokens]。
};
/**
 * @brief 计算连续位置的因果/GQA 注意力。
 * @param input 输入、形状、位置、窗口及缩放配置。
 * @return 结果，或形状/范围/非有限值/无可见键/数值溢出错误。
 * @note 查询头 h 对应 KV 头 h/(query_heads/kv_heads)；按头连续分组，不采用 tiled V 排列。
 * @note arm_f16 要求 key_position=0、window=0、最近偶数舍入；每个查询独立执行，
 * 不声明多查询矩阵乘法分派或融合注意力等价。概率导出为转换 F16 之前的 F32。
 * @note sdk_f32_128 要求128维、标准缩放、key_position=0、window=0及最近偶数舍入，
 * KV数量最多4096。每个查询独立执行，不声明批量 GEMM 与逐词元参考逐位等价。
 */
Result<AttentionOutput> causal_gqa(const AttentionInput& input);

/** @brief KV 的实际存储类型；F16 与 BF16 是不同的位编码，不可互换。 */
enum class KVStorage {
    f32,  ///< 不进行存储舍入。
    bf16, ///< BF16 原始 16 位存储。
    f16   ///< IEEE binary16 原始 16 位存储，Qwen 参考配置使用此类型。
};
/** @brief KV 导出顺序。 */
enum class KVOrder {
    logical,
    physical
};
/** @brief 单层缓存配置，创建后保持不变。 */
struct KVCacheConfig {
    uint64_t query_heads = 0;                           ///< 查询头数。
    uint64_t kv_heads = 0;                              ///< KV 头数。
    uint64_t head_dim = 0;                              ///< 每头维度。
    uint64_t context_capacity = 0;                      ///< 允许消费的词元总数；达到后拒绝写入。
    uint64_t window = 0;                                ///< 含当前词元的滑窗宽度；零为完整历史。
    float scale = 1;                                    ///< 模型传入的正有限QK缩放；sdk_f32_128要求1/sqrt(128)。
    KVStorage storage = KVStorage::bf16;                ///< K/V 实际存储格式。
    uint64_t max_cache_bytes = 512 * 1024 * 1024;       ///< 两份 KV 的分配预算；诊断导出和临时输出另计。
    AttentionMath math = AttentionMath::sequential_f32; ///< arm_f16仅F16存储；sdk_f32_128仅F32、最多4096，均完整历史。
};
/** @brief 缓存索引状态，单位均为词元。 */
struct KVMetadata {
    uint64_t next_position = 0;  ///< 已成功消费数和下一待写入位置。
    uint64_t logical_start = 0;  ///< 当前最老有效位置。
    uint64_t physical_start = 0; ///< 最老有效词元所在物理槽。
    uint64_t valid_tokens = 0;   ///< 有效词元数。
    uint64_t slots = 0;          ///< 分配槽数，等于 min(window,capacity) 或完整容量。
    /// @brief 逐项比较全部缓存位置与槽数。
    /// @return 所有索引字段相同时为 true。
    /** @brief 比较全部缓存元数据。 @param other 另一份元数据。 @return 所有字段是否相等。 */
    bool operator==(const KVMetadata& other) const = default;
};
/** @brief 拥有导出数据的 KV 快照。 */
struct KVSnapshot {
    KVMetadata metadata;                                            ///< 导出时的逻辑/物理位置。
    KVStorage storage = KVStorage::bf16;                            ///< 决定两个 variant 的有效分支。
    KVOrder order = KVOrder::logical;                               ///< 逻辑序只导出有效词元；物理序包含所有已分配槽。
    std::variant<std::vector<float>, std::vector<uint16_t>> keys;   ///< [词元/槽,kv_heads,head_dim]。
    std::variant<std::vector<float>, std::vector<uint16_t>> values; ///< 与 keys 相同轴序，BF16/F16 为各自原始位。
    /// @brief 逐项比较快照的元数据、存储类型、顺序及完整 K/V 数据。
    /// @return 所有字段和值均相同时为 true。
    /** @brief 比较导出布局、元数据和原始数据。 @param other 另一份快照。 @return 是否完全相等。 */
    bool operator==(const KVSnapshot& other) const = default;
};
/** @brief 消费成功后的单层输出和已提交位置。 */
struct CachedAttentionOutput {
    std::vector<float> values;  ///< [query_heads,head_dim]；独立拥有的 F32 输出。
    uint64_t next_position = 0; ///< 本次提交后的下一位置。
};
/**
 * @brief 不可复制、可移动的单层 KV 状态与同步 CPU 注意力执行器。
 * @note 先用“旧缓存加当前 KV”计算，全部成功后才写环槽，因此本对象的错误返回不修改状态。
 * @note 这是单层状态，不承诺跨层或完整会话的事务回滚；调用方负责串行访问。
 */
class AttentionCache {
    KVCacheConfig config_;
    KVMetadata meta_;
    std::variant<std::vector<float>, std::vector<uint16_t>> keys_, values_;
    bool active_ = false;
    AttentionCache() = default;

    [[nodiscard]]
    float stored(const std::variant<std::vector<float>, std::vector<uint16_t>>& data, size_t offset) const noexcept;

public:
    /** @brief 禁止复制，防止会话 KV 状态被隐式复制。 @param other 不允许复制的缓存。 */
    AttentionCache(const AttentionCache& other) = delete;
    /** @brief 禁止复制赋值。 @param other 不允许复制的缓存。 @return 此操作不可用。 */
    AttentionCache& operator=(const AttentionCache& other) = delete;
    /** @brief 移动缓存；被移动对象后续的有状态操作会被拒绝。 @param other 原缓存。 */
    AttentionCache(AttentionCache&& other) noexcept;
    /** @brief 移动赋值。 @param other 原缓存。 @return 当前对象。 */
    AttentionCache& operator=(AttentionCache&& other) noexcept;

    /** @brief 释放自有 KV。 */
    ~AttentionCache() = default;

    /**
     * @brief 检查形状、容量、精度和内存预算后创建单层缓存。
     * @param config 缓存配置。
     * @return 缓存，或参数/溢出/预算/分配错误；失败时不发布半初始化对象。
     */
    static Result<AttentionCache> create(const KVCacheConfig& config);

    /** @brief 查询不可变配置。 @return 配置引用，在对象销毁或移动前有效。 */
    [[nodiscard]]
    const KVCacheConfig& config() const noexcept {
        return config_;
    }

    /** @brief 查询已提交状态。 @return 元数据副本。 */
    [[nodiscard]]
    KVMetadata metadata() const noexcept {
        return meta_;
    }

    /**
     * @brief 消费一个词元并计算其因果/GQA 注意力。
     * @param query 已完成模型所需归一化及 RoPE 的 [query_heads,head_dim]。
     * @param key 同位置的 [kv_heads,head_dim]；先模拟存储舍入再参与本次计算。
     * @param value 同位置的 [kv_heads,head_dim]；同样先模拟存储舍入。
     * @return 拥有输出及提交后位置，或错误；错误时本层缓存及位置不变。
     */
    Result<CachedAttentionOutput>
    append(std::span<const float> query, std::span<const float> key, std::span<const float> value);

    /**
     * @brief 清空状态，使下一次消费与新缓存等价。
     * @return 成功或被移动对象错误。
     * @note 当前 CPU 实现同时清零已分配数据，使物理导出确定；不代表 GPU 重置策略。
     */
    Result<void> reset();

    /**
     * @brief 导出逻辑顺序或物理顺序的 KV，BF16/F16 不经 F32 往返。
     * @param order 导出顺序；默认只导出有效逻辑词元。
     * @return 拥有数据的快照，或分配/对象状态错误；不会借用缓存内存。
     */
    [[nodiscard]]
    Result<KVSnapshot> snapshot(KVOrder order = KVOrder::logical) const;
};
} // namespace engine::cpu
