/** @file
 * @brief Metal常驻投影提供者；供CPU归一化、注意力和MoE控制的混合会话使用。 */
#pragma once
#include <memory>
#include "kernstride/metal_matvec.hpp"
#include "kernstride/resident_greedy.hpp"
#include "../../model_tensor_sessions.hpp"

namespace engine::gpu {
/**
 * @brief 单会话独占、按需上传的Metal投影缓存；不构成完整GPU模型执行器。
 * @details 同名缓存同时检查映射所有权、偏移、形状、格式和长度，拒绝不同身份复用。
 * 调用及析构串行。健康reset保留权重；提交后失败的reset重建设备上下文并清空权重。
 */
class MetalProjectionBackend final : public ResidentGreedyBackend {
    struct Impl;
    std::unique_ptr<Impl> impl_;
    explicit MetalProjectionBackend(std::unique_ptr<Impl> impl);

public:
    /** @brief 禁止复制。 @param other 原对象。 */
    MetalProjectionBackend(const MetalProjectionBackend& other) = delete;
    /** @brief 禁止复制赋值。 @param other 原对象。 @return 不可用。 */
    MetalProjectionBackend& operator=(const MetalProjectionBackend& other) = delete;
    /** @brief 释放缓存和同步设备状态。 */
    ~MetalProjectionBackend() override;
    /**
     * @brief 加载离线MSL4投影库，创建空缓存。
     * @param library 固定投影入口metallib；失败恢复时须仍然有效且保持身份不变。
     * @param max_buffer_bytes 常驻权重和单次工作缓冲区的逻辑预算，不是物理内存上限。
     * @return 独占后端或设备、文件、预算错误。
     */
    static Result<std::unique_ptr<MetalProjectionBackend>>
    create(const std::filesystem::path& library, uint64_t max_buffer_bytes = uint64_t{8} << 30);
    /** @brief 支持自动面板、显式blocked/unblocked的64路FMA。 @param reduction 归约。 @return 支持标志。 */
    bool supports(cpu::DotReduction reduction) const noexcept override;
    /**
     * @brief 首次按身份复制权重，随后复用常驻缓冲区进行同步投影。
     * @param weight 二维行主序F32/BF16张量，名称非空，映射及字节不可变。
     * @param input 有限F32输入。 @param reduction 显式64路归约。
     * @return 有限F32输出，或参数、缓存身份、预算及设备错误。
     */
    Result<std::vector<float>>
    project(const Tensor& weight, std::span<const float> input, cpu::DotReduction reduction) override;
    /** @brief 查询当前离线库的RMS能力。 @param reduction 显式归约。 @return 是否支持。 */
    bool supports_rms(cpu::RmsReduction reduction) const noexcept override;
    /** @brief 首次解码并缓存增益，在同一设备上下文执行RMS并下载独立输出。
     * @param weight 具名映射一维F32/BF16增益。 @param input 非空有限输入。 @param epsilon 正有限F32。
     * @param gain 普通或中心化增益。 @param reduction 显式归约。 @return 独立F32输出或错误。
     * @note 本适配器仍通过主机向量连接模型算子，不声明模型中间值已完整常驻GPU。
     */
    Result<std::vector<float>> rms_norm(const Tensor& weight, std::span<const float> input, float epsilon,
                                        cpu::Gain gain, cpu::RmsReduction reduction) override;
    /** @brief 查询RMS及逐项内核是否齐全。 @return 能力，不查询健康状态。 */
    bool supports_resident() const noexcept override;
    /** @brief 上传常驻F32并记录边界计数。 @param input 原始值。 @return 设备句柄。 */
    Result<ResidentValue> upload_resident(std::span<const float> input) override;
    /** @brief 在GPU构造正零。 @param count 元素数。 @return 当前代际设备句柄。 */
    Result<ResidentValue> zeros_resident(uint64_t count) override;
    /** @brief 显式回传设备值。 @param input 当前代际句柄。 @return 独立主机副本。 */
    Result<std::vector<float>> download_resident(const ResidentVector& input) override;
    /** @brief 缓存权重并直接投影设备输入。 @param weight 不可变映射。 @param input 当前句柄。
     * @param reduction 归约。 @return 常驻输出。
     */
    Result<ResidentValue>
    project_resident(const Tensor& weight, const ResidentVector& input, cpu::DotReduction reduction) override;
    /** @brief 缓存增益并直接归一化设备输入。 @param weight 增益。 @param input 当前句柄。
     * @param epsilon epsilon。 @param gain 规则。 @param reduction 归约。 @return 常驻输出。
     */
    Result<ResidentValue> rms_resident(const Tensor& weight, const ResidentVector& input, float epsilon, cpu::Gain gain,
                                       cpu::RmsReduction reduction) override;
    /** @brief 不回传中间F32的二元运算。 @param left 左值。 @param right 右值。
     * @param operation 运算。 @return 常驻输出。
     */
    Result<ResidentValue> binary_resident(const ResidentVector& left, const ResidentVector& right,
                                          ResidentBinaryOperation operation) override;
    /** @brief 不融合后续加法的设备缩放。 @param input 输入。 @param factor 因子。 @return 常驻输出。 */
    Result<ResidentValue> scale_resident(const ResidentVector& input, float factor) override;
    /** @brief 查询常驻图和半区RoPE内核是否齐备。 @return 能力标志，不查询健康状态。 */
    bool supports_rope() const noexcept override;
    /** @brief 校验句柄代际后执行独立F32半区旋转。 @param input 当前输入。 @param phases 当前相位表。
     * @param head_dim 头宽。 @param rotary 偶数旋转宽。 @param position 表位置。 @return 独立设备输出。
     */
    Result<ResidentValue> rope_resident(const ResidentVector& input, const ResidentVector& phases, uint64_t head_dim,
                                        uint64_t rotary, uint64_t position) override;
    /** @brief 查询常驻RoPE图及嵌入内核是否齐备。 @return 能力，不查询健康状态。 */
    bool supports_embedding() const noexcept override;
    /** @brief 复用具名矩阵缓存，在GPU读取一行F32/BF16，不上传主机嵌入向量。
     * @param weight 不可变映射矩阵。 @param row 有效零基行号。 @return 当前代际常驻行。
     */
    Result<ResidentValue> embedding_resident(const Tensor& weight, uint64_t row) override;
    /** @brief 查询嵌入、RoPE及全部注意力内核。 @return 能力，不查询健康。 */
    bool supports_attention() const noexcept override;
    /** @brief 返回独立GPU指数数值身份。 @return 支持时的固定配置，否则为空。 */
    std::string_view attention_math_profile() const noexcept override;
    /** @brief 创建同代际的设备KV并记录成功缓存数。
     * @param query_heads 查询头。 @param kv_heads KV头。 @param capacity 容量。 @return 独占空缓存。
     */
    Result<ResidentAttentionValue>
    create_attention_resident(uint32_t query_heads, uint32_t kv_heads, uint32_t capacity) override;
    /** @brief 校验状态及向量代际后完整执行注意力并提交KV。
     * @param state 独占缓存。 @param query Q。 @param key K。 @param value V。 @return 独立设备输出。
     */
    Result<ResidentValue> attention_resident(ResidentAttentionState& state, const ResidentVector& query,
                                             const ResidentVector& key, const ResidentVector& value) override;
    /** @brief 显式下载KV，不计入向量download计数，单独记录快照调用。
     * @param state 当前缓存。 @param order 导出布局。 @return 完整F32快照。
     */
    Result<cpu::KVSnapshot>
    attention_snapshot_resident(const ResidentAttentionState& state, cpu::KVOrder order) override;
    /** @brief 查询完整注意力图及稳定SiLU内核。 @return 能力，不查询健康状态。 */
    bool supports_stable_silu() const noexcept override;
    /** @brief 稳定SiLU的独立数值身份。 @return 支持时的固定配置，否则为空。 */
    std::string_view stable_silu_math_profile() const noexcept override;
    /** @brief 校验所有权与代际后直接执行设备稳定SiLU。
     * @param input 当前代际设备值。 @return 独立设备输出，不下载gate或上传激活。
     */
    Result<ResidentValue> silu_stable_resident(const ResidentVector& input) override;
    /** @brief 查询完整设备图及路由/设备权重缩放能力。 @return 能力，不查询健康状态。 */
    bool supports_routing() const noexcept override;
    /** @brief 明确路由数学身份。 @return 固定配置或空串。 */
    std::string_view routing_math_profile() const noexcept override;
    /** @brief 校验来源和代际后设备路由，预分配主机包装以避免提交后分配。
     * @param logits 当前代际分数。 @param top_k 选中数。 @param policy 权重策略。
     * @return 常驻概率/权重与GPU专家编号；计数不包含诊断下载。
     */
    Result<ResidentRoutingSelection>
    route_resident(const ResidentVector& logits, uint32_t top_k, moe::WeightPolicy policy) override;
    /** @brief 以同代际设备权重缩放，不下载或重传F32。
     * @param input 专家输出。 @param weights 设备权重。 @param index 权重索引。 @return 常驻输出。
     */
    Result<ResidentValue>
    scale_by_weight_resident(const ResidentVector& input, const ResidentVector& weights, uint32_t index) override;
    /** @brief 查询独立编号验证与通用设备路由入口。 @return 能力，不查询健康。 */
    bool supports_device_routing() const noexcept override;
    /** @brief 保留GPU专家编号，仅读取设备状态；不下载编号或F32出口。
     * @param logits 当前代际分数。 @param top_k 选中数。 @param policy 权重规则。
     * @return 同代际的概率、权重和独占编号。
     */
    Result<ResidentDeviceRoutingSelection>
    route_device_resident(const ResidentVector& logits, uint32_t top_k, moe::WeightPolicy policy) override;
    /** @brief 显式下载当前代际编号并记录唯一的编号回读计数。
     * @param indices 当前后端索引。 @return 完整主机副本；其他后端或旧代际拒绝。
     */
    Result<std::vector<uint32_t>> download_expert_indices_resident(const ResidentExpertIndices& indices) override;
    /** @brief 查询浮点专家间接投影的明确归约。 @param reduction 归约。 @return 能力，不查询健康。 */
    bool supports_expert_projection(cpu::DotReduction reduction) const noexcept override;
    /** @brief 缓存完整有序专家映射并直接用设备编号投影，拒绝同名不同身份。
     * @param weights 所有专家的同形F32/BF16映射；顺序与原专家编号完全一致。
     * @param input 当前输入。 @param indices 同后端同代际编号。 @param selected 选中列表下标。
     * @param reduction 保持单专家分面板规则的64路归约。 @return 独立有限设备输出。
     */
    Result<ResidentValue> project_expert_resident(std::span<const Tensor* const> weights, const ResidentVector& input,
                                                  const ResidentExpertIndices& indices, uint32_t selected,
                                                  cpu::DotReduction reduction) override;
    /** @brief 查询完整常驻图及两个argmax入口。 @return 能力标志，不查询健康。 */
    bool supports_greedy() const noexcept override;
    /** @brief 设备词元选择的数值身份。 @return 支持时的固定身份，否则为空。 */
    std::string_view greedy_math_profile() const noexcept override;
    /** @brief 验证来源及代际后直接选择设备词表，只回读编号和状态。
     * @param logits 当前代际的有限F32词表。 @return 最大值最小编号或错误。
     */
    Result<uint32_t> argmax_resident(const ResidentVector& logits) override;
    using ResidentCounters = detail::MetalResidentCounters;
    /** @brief 当前常驻计数；成功reset清零。 @return 计数快照。 */
    ResidentCounters resident_counters() const noexcept;
    /** @brief 健康时保留缓存，失败时重建上下文后清空缓存。 @return 恢复结果。 */
    Result<void> reset() override;
    /** @brief 已上传权重的逻辑字节数。 @return 字节数。 */
    uint64_t resident_bytes() const noexcept;
    /** @brief 当前有效缓存矩阵数。 @return 矩阵数。 */
    size_t cached_matrices() const noexcept;
    /** @brief 已上传的完整有序专家组数，单独计数而不计入cached_matrices。 @return 组数。 */
    size_t cached_expert_groups() const noexcept;
    /** @brief 当前缓存的一维RMS增益数。 @return 个数，矩阵数不包含这些增益。 */
    size_t cached_norms() const noexcept;
    /** @brief 成功的GPU RMS调用数；健康reset保留，重建设备后清零。 @return 次数。 */
    uint64_t rms_calls() const noexcept;
    /** @brief 设备上下文是否因提交后错误失效。 @return 失败标记。 */
    bool failed() const noexcept override;
    /** @brief 设备名称，reset重建设备后旧视图失效。 @return UTF8名称。 */
    std::string_view device_name() const noexcept;
};
} // namespace engine::gpu
