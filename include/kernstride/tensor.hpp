/**
 * @file
 * @brief 以明确的存储布局和逻辑轴描述张量计算。
 */

#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <variant>
#include <vector>

#include "kernstride/container.hpp"
#include "kernstride/moe_routing.hpp"

namespace engine::tensor {

/** @brief 单轴逻辑长度与存储步长。量化轴的步长以量化块为单位。 */
struct Axis {
    uint64_t extent;
    uint64_t stride_bytes;
    bool operator==(const Axis&) const = default;
};

/** @brief 已验证的张量布局。字节跨度含视图物理范围内的间隙。 */
class Layout {
    DType dtype_;
    std::vector<Axis> axes_;
    std::optional<size_t> block_axis_;
    uint64_t byte_span_;

    Layout(DType dtype, std::vector<Axis> axes, std::optional<size_t> block_axis, uint64_t byte_span);
    static Layout dense(DType dtype, std::span<const uint64_t> shape);
    friend class Graph;

public:
    /** @brief 建立最后一轴连续的布局。各维非零，量化轴长度必须为完整块数。 */
    static Result<Layout> contiguous(DType dtype, std::span<const uint64_t> shape);

    [[nodiscard]]
    DType dtype() const noexcept {
        return dtype_;
    }
    [[nodiscard]]
    std::span<const Axis> axes() const noexcept {
        return axes_;
    }
    [[nodiscard]]
    std::optional<size_t> block_axis() const noexcept {
        return block_axis_;
    }
    [[nodiscard]]
    uint64_t byte_span() const noexcept {
        return byte_span_;
    }
    [[nodiscard]]
    bool is_contiguous() const noexcept;
};

class Graph;

/** @brief 借用创建它的图的句柄。图的寿命内编号稳定。 */
class TensorId {
    const Graph* graph_;
    size_t index_;
    TensorId(const Graph* graph, size_t index) : graph_(graph), index_(index) {
    }
    friend class Graph;

public:
    [[nodiscard]]
    size_t index() const noexcept {
        return index_;
    }
    bool operator==(const TensorId&) const = default;
};

enum class WeightLayout {
    gguf_k_contiguous, ///< 容器目录首轴连续，导入时将轴序反转为逻辑行优先。
    row_major          ///< 容器目录末轴连续，保持轴序。
};

enum class Storage {
    input,
    weight,
    temporary
};

/** @brief 张量的逻辑布局及底层资源。权重根持有原文件映射。 */
struct Value {
    Layout layout;
    TensorId storage;
    uint64_t offset_bytes;
    Storage kind;
    std::optional<Tensor> weight;
};

enum class Accumulation {
    f32,
    compensated_f32
};

/** @brief 浮点投影的累加次序。默认值按权重格式和执行配置选择。 */
enum class ProjectionOrder {
    backend_default,
    arm_fma16,
    arm_fma64_blocked,
    arm_fma64_unblocked,
    arm_matrix_fma64,
};

/** @brief 投影数学要求。编译目标选择满足该算术要求的派发。 */
struct Projection {
    DType output_type = DType::f32;
    Accumulation accumulation = Accumulation::f32;
    ProjectionOrder order = ProjectionOrder::backend_default;
};

/** @brief [T,K] × [N,K] 得到 [T,N]。 */
struct Matmul {
    TensorId input, weight, output;
    Projection projection;
};

/** @brief [E,N,K] 专家权重、[T,S] ID 与 [T,K] 或 [T,S,K] 激活得到 [T,S,N]。 */
struct MatmulId {
    TensorId input, weight, experts, output;
    Projection projection;
};

enum class Mxfp8Writeback {
    f32,
    bf16_rounded_f32, ///< 点积完成后按最近偶数舍入为 BF16，仍以 F32 字存储。
};

/** @brief [T,K] 与独立的 [N,K/4] U32 码字及 [N,K/32] U8 尺度，输出 [T,N]。 */
struct MatmulMxfp8 {
    TensorId input, codes, scales, output;
    Projection projection;
    Mxfp8Writeback writeback;
};

enum class BinaryOp : uint32_t {
    add = 0,     ///< 逐项加法。
    multiply = 1 ///< 逐项乘法，独立于后续加法。
};

/** @brief 形状相同的两个张量逐元素计算。 */
struct Binary {
    TensorId left, right, output;
    BinaryOp operation;
};

enum class RmsMath {
    qwen_f32,
    sequential_f32,
    arm_cascade_f32,
    f64_sum,
    qwen_compensated,
    grouped_bf16, ///< 每四项分组累加平方和，结果按 BF16 舍入。
};

enum class RmsGain {
    ordinary, ///< 直接使用增益张量。
    centered, ///< 先计算 1 + gain。
};

struct RmsOptions {
    float epsilon;
    RmsMath math = RmsMath::qwen_f32;
    RmsGain gain = RmsGain::ordinary;
};

/** @brief 沿最后一轴归一化，增益按该轴广播。缺省增益为 1。 */
struct RmsNorm {
    TensorId input, output;
    std::optional<TensorId> gain;
    RmsOptions options;
};

struct SplitHalvesOutput {
    TensorId first, second;
};

/** @brief 按最后一轴的两个连续半区复制，输出保持原存储和前置轴。 */
struct SplitHalves {
    TensorId input;
    SplitHalvesOutput output;
};

enum class FloatCast {
    f16_storage,
    bf16_storage,
    bf16_rounded_f32, ///< 最近偶数舍入至 BF16，仍占用一个 F32 字。
};

struct Cast {
    TensorId input, output;
    FloatCast conversion;
};

/** @brief 从词表逐行取值，按令牌顺序输出 F32。MXFP8 词表含独立尺度。 */
struct Embedding {
    TensorId weights, indices, output;
    std::optional<TensorId> scales;
};

enum class RotaryPairing {
    split_halves,
    interleaved,
};

enum class RotaryProducts {
    separate,
    fused,
};

enum class RotaryMath {
    standard,
    native_bf16, ///< 128 维、基底 500000，输入和输出按 BF16 舍入。
    eager_bf16,  ///< 同一几何配置，三角函数和乘加各步按 BF16 舍入。
};

struct RopeOptions {
    uint32_t width;
    std::variant<TensorId, float> phase; ///< [L,width]余弦及正弦，或计算频率的基底。
    RotaryPairing pairing = RotaryPairing::split_halves;
    RotaryProducts products = RotaryProducts::separate;
    bool consecutive_positions = false; ///< 一个 U32 起始位置，后续行按一递增。
    RotaryMath math = RotaryMath::standard;
};

/** @brief 对 [T,H,D] 每头的前 width 项旋转，保留其余通道。 */
struct Rope {
    TensorId input, positions, output;
    RopeOptions options;
};

enum class KvLayout {
    linear,
    ring,
};

enum class AttentionMath {
    ieee_f32,
    split_sdpa_bf16, ///< 单词元分区归约，32 个查询头、2 个 KV 头、头宽 128。
    qwen_arm_f16,  ///< ARM32 F16 点积及 F16 概率，softmax 使用 F64 求和。
    sdk_f32_128, ///< 按现有 SDK 顺序对 F32 点积除以 sqrt(128)。
    tiled_sdpa_bf16, ///< Metal 分块 SDPA，BF16 操作数与 FP32 在线 softmax 和累加。
};

inline constexpr float qwen_arm_attention_scale = 1.f / 16.f;
inline constexpr float sdk128_attention_scale = 0x1.6a09e6p-4f;

/** @brief 历史和本次未提交的 K/V 视图。每次提交包含一段连续的绝对词元位置。
 * @details 历史在首个位置之前；线性缓存按绝对位置索引，环形缓存按容量取模。
 * positions 是每行的 U32 位置；consecutive_positions 为真时仅传入首个位置。
 */
struct AttentionCache {
    TensorId keys, values, pending_keys, pending_values, positions;
    KvLayout layout = KvLayout::linear;
    uint32_t window = 0; ///< 零使用全部因果历史。
    bool consecutive_positions = false;
};

/** @brief 读取因果历史和本次 K/V，结果为 [T,QH,VD]。只读取历史资源。 */
struct CausalAttention {
    TensorId query, output;
    AttentionCache cache;
    float scale;
    AttentionMath math;
};

/** @brief 单词元注意力的完整 K/V 快照。K/V 按原物理顺序提供，起始有效行数和 QK 比例在执行时绑定。 */
struct SnapshotAttentionInput {
    TensorId query, keys, values, count, scale;
};

struct SnapshotAttentionOutput {
    TensorId values, pre_cast;
};

/** @brief 读取已含当前词元的快照，分别返回原 F32 合并值和舍入后数值。 */
struct SnapshotAttention {
    SnapshotAttentionInput input;
    SnapshotAttentionOutput output;
    AttentionMath math;
};

enum class DecayStorage {
    f32,
    compensated_f32,
};

enum class GdnGateMath {
    stable,
    arm_reference,
    qwen_reference,
};

struct GdnGateInputs {
    TensorId alpha, beta_logits, dt_bias, negative_a;
    GdnGateMath math;
    DecayStorage storage = DecayStorage::f32;
};

struct GdnGateOutput {
    TensorId log_decay, beta, decay;
};

/** @brief 逐词元和头计算对数衰减、更新率和衰减。偏置与负 A 按头广播。 */
struct GdnGates {
    GdnGateInputs input;
    GdnGateOutput output;
};

enum class GdnNormMath {
    sequential_f32,
    f64_sum,
    qwen_reference,
};

struct GdnNormOptions {
    uint32_t key_heads, value_heads;
    float epsilon;
    GdnNormMath math = GdnNormMath::sequential_f32;
};

struct GdnQkv {
    TensorId query, key, value;
};

/** @brief 分离 [T,2*KH+VH,128]。归一化 Q/K 并保留 V 的原始位。 */
struct GdnQkvNorm {
    TensorId input;
    GdnQkv output;
    GdnNormOptions options;
};

enum class GatedDeltaMath {
    fma16,
    qwen_reference,
    qwen_reference_vector,
};

struct GatedDeltaInputs {
    TensorId query, key, value, decay, beta, initial_state;
    DecayStorage decay_storage = DecayStorage::f32;
    GatedDeltaMath math = GatedDeltaMath::fma16;
};

struct GatedDeltaOutput {
    TensorId values, next_state;
};

/** @brief 时间轴上顺序递推。状态轴为 [VH,VD,KD]，下个状态单独写入。 */
struct GatedDelta {
    GatedDeltaInputs input;
    GatedDeltaOutput output;
};

/** @brief 沿最后一轴选取最大元素下标。同分时取较小下标。 */
struct Argmax {
    TensorId input, output;
};

enum class RoutingProfile {
    stable_bits,     ///< 顺序 F32 softmax，同分取小编号。
    qwen_arm_vector, ///< 固定 ARM 指数与参考排序。
    qwen_reference,  ///< 256 个专家、8 个槽，Qwen 参考 F32 整图算术。
};

struct Routing {
    uint32_t top_k;
    moe::WeightPolicy weights = moe::WeightPolicy::normalized_selected;
    RoutingProfile profile = RoutingProfile::stable_bits;
};

struct RoutingOutput {
    TensorId probabilities, weights, experts;
};

/** @brief 对 [T,E] 路由，按槽顺序写入 [T,S] 权重及专家编号。 */
struct Route {
    TensorId logits;
    RoutingOutput output;
    Routing routing;
};

enum class ActivationOp {
    silu,
    sigmoid,
    swiglu,
};

enum class ActivationMath {
    stable_bits,
    arm_reference,
    qwen_reference,
};

struct ActivationSpec {
    ActivationOp operation;
    ActivationMath math;
};

struct Activate {
    TensorId input, output;
    std::optional<TensorId> other;
    ActivationSpec spec;
};

/** @brief 独立量化末轴的每个 Q8_0 或 Q8_K 块，保留源张量的逻辑形状。 */
struct QuantizeActivation {
    TensorId input, output;
};

/** @brief 对输入的每行乘一个独立标量。尺度形状为输入去掉最后一轴。 */
enum class RowScaleMath {
    f32,
    routing_probability, ///< 仅允许位模式为非负且 <= 1 的权重。
};

struct ScaleRows {
    TensorId input, scales, output;
    RowScaleMath math;
};

enum class CausalConvMath {
    separate_f32,
    qwen_silu,
};

struct CausalConvOutput {
    TensorId values, next_history;
};

/** @brief 因果逐通道卷积，输入 [T,C]、权重 [C,K]、历史 [C,K-1]。历史从最旧项排列。 */
struct CausalConv1d {
    TensorId input, weight, initial_history;
    CausalConvOutput output;
    CausalConvMath math;
};

using Operation = std::variant<Matmul, MatmulId, MatmulMxfp8, Binary, RmsNorm, Cast, Embedding, Rope, CausalAttention,
                               GatedDelta, Argmax, Route, Activate, QuantizeActivation, ScaleRows, CausalConv1d,
                               GdnGates, GdnQkvNorm, SnapshotAttention, SplitHalves>;

/** @brief 张量与语义操作的建图入口。逻辑视图共享同一个根资源。 */
class Graph {
    std::vector<Value> values_;
    std::vector<Operation> operations_;
    std::vector<TensorId> outputs_;

    [[nodiscard]]
    const Value& at(TensorId id) const;
    TensorId add_root(Layout layout, Storage kind, std::optional<Tensor> weight = {});
    TensorId add_view(const Value& source, Layout layout, uint64_t offset);
    template <class MakeOperation>
    TensorId add_operation(Layout layout, MakeOperation make);
    template <size_t N, class MakeOperation>
    std::array<TensorId, N> add_operation(std::array<Layout, N> layouts, MakeOperation make);
    TensorId add_projection(TensorId input, TensorId weight, std::optional<TensorId> experts, Projection projection);

public:
    Graph() = default;
    Graph(const Graph&) = delete;
    Graph& operator=(const Graph&) = delete;

    /** @brief 声明具有已验证布局的外部输入。 */
    Result<TensorId> input(Layout layout);
    /** @brief 保留映射租约并校验原始权重区间，不展开量化块。 */
    Result<TensorId> import_weight(const Tensor& weight, WeightLayout layout);
    /** @brief 截取各轴的区间。量化轴的起点和长度须落在块边界。 */
    Result<TensorId> view(TensorId source, std::span<const uint64_t> starts, std::span<const uint64_t> extents);
    /** @brief 重塑连续视图，保留物理字节顺序。 */
    Result<TensorId> reshape(TensorId source, std::span<const uint64_t> shape);
    /** @brief 交换逻辑轴及其步长，保留底层资源。 */
    Result<TensorId> transpose(TensorId source, size_t first, size_t second);

    Result<TensorId> matmul(TensorId input, TensorId weight, Projection projection = {});
    /** @brief 按设备端 ID 选择 [E,N,K] 专家，返回 [T,S,N]。
     * @param input [T,K] 共享激活，或 [T,S,K] 逐槽激活。
     * @param weight 连续专家权重，可使用 BF16。
     * @param expert_ids [T,S] U32 专家 ID，槽位顺序保留。
     * @param projection 可选择 F32 输出和 ARM FMA64 归约。 */
    Result<TensorId> matmul_id(TensorId input, TensorId weight, TensorId expert_ids, Projection projection = {});
    Result<TensorId> matmul_mxfp8(TensorId input, TensorId codes, TensorId scales, Projection projection = {},
                                  Mxfp8Writeback writeback = Mxfp8Writeback::f32);
    Result<TensorId> quantize_activation(TensorId input, DType format);
    Result<TensorId> binary(TensorId left, TensorId right, BinaryOp operation);
    Result<TensorId> scale_rows(TensorId input, TensorId scales, RowScaleMath math = RowScaleMath::f32);
    Result<TensorId> rms_norm(TensorId input, std::optional<TensorId> gain, RmsOptions options);
    Result<SplitHalvesOutput> split_halves(TensorId input);
    Result<TensorId> cast(TensorId input, FloatCast conversion);
    Result<TensorId> embedding(TensorId weights, TensorId indices, std::optional<TensorId> scales = {});
    Result<TensorId> rope(TensorId input, TensorId positions, RopeOptions options);
    Result<TensorId> causal_attention(TensorId query, AttentionCache cache, float scale, DType output_type = DType::f32,
                                      AttentionMath math = AttentionMath::ieee_f32);
    Result<SnapshotAttentionOutput> snapshot_attention(SnapshotAttentionInput input, AttentionMath math);
    Result<CausalConvOutput> causal_conv1d(TensorId input, TensorId weight, TensorId history,
                                           CausalConvMath math = CausalConvMath::separate_f32);
    Result<GatedDeltaOutput> gated_delta(GatedDeltaInputs input);
    Result<GdnGateOutput> gdn_gates(GdnGateInputs input);
    Result<GdnQkv> gdn_qkv_norm(TensorId input, GdnNormOptions options);
    Result<TensorId> argmax(TensorId input);
    Result<RoutingOutput> route(TensorId logits, Routing routing);
    Result<TensorId> activate(TensorId input, ActivationSpec spec, std::optional<TensorId> other = {});

    /** @brief 按调用顺序标记可发布的结果张量。 */
    Result<void> output(TensorId id);
    /** @brief 按值返回的视图仅借用图，建图修改可能使此前借用失效。 */
    [[nodiscard]]
    Result<std::reference_wrapper<const Value>> value(TensorId id) const;
    [[nodiscard]]
    std::span<const Value> values() const noexcept {
        return values_;
    }
    [[nodiscard]]
    std::span<const Operation> operations() const noexcept {
        return operations_;
    }
    [[nodiscard]]
    std::span<const TensorId> outputs() const noexcept {
        return outputs_;
    }
};

} // namespace engine::tensor
