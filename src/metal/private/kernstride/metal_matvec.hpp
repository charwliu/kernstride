/** @file
 * @brief 可选MSL4常驻浮点/量化权重投影；不包含完整模型GPU会话。 */
#pragma once
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>
#include "kernstride/metal_attention.hpp"
#include "kernstride/metal_bf16.hpp"
#include "kernstride/metal_conv.hpp"
#include "kernstride/metal_delta.hpp"
#include "kernstride/metal_f16_attention.hpp"
#include "kernstride/metal_gdn_cache.hpp"
#include "kernstride/metal_gdn_gates.hpp"
#include "kernstride/metal_gdn_norm.hpp"
#include "kernstride/metal_graph.hpp"
#include "kernstride/metal_half.hpp"
#include "kernstride/metal_head_norm.hpp"
#include "kernstride/metal_mxfp8.hpp"
#include "kernstride/metal_qwen_moe.hpp"
#include "kernstride/metal_reference_math.hpp"
#include "kernstride/metal_routing.hpp"
#include "kernstride/metal_vector.hpp"
#include "kernstride/ops.hpp"
#include "kernstride/tensor.hpp"

namespace engine::gpu {
/** @brief GPU范围归约指数下的稳定SiLU身份；不宣称与SDK expf逐位一致。 */
inline constexpr std::string_view metal_stable_silu_math_profile = "msl400-range-exp-stable-silu-f32-v1";
namespace detail {
    /** @brief 内部共享设备、队列、管线及预算；公共头不暴露 SDK 类型。 */
    struct MetalContext;
} // namespace detail
class MetalMatvec;
/**
 * @brief Metal 共享缓冲区中的不可复制行主序权重。
 * @note 持有原设备状态，映射权重同时持有文件映射。
 * 同一设备状态的调用及这些权重的析构必须由调用方串行执行。
 */
class MetalMatrix {
    struct Impl;
    std::unique_ptr<Impl> impl_;
    explicit MetalMatrix(std::unique_ptr<Impl> impl);
    friend class MetalMatvec;

public:
    /** @brief 创建空权重句柄；只能用于移动赋值或容器占位。 */
    MetalMatrix() noexcept;
    /** @brief 禁止复制。 @param other 原对象。 */
    MetalMatrix(const MetalMatrix& other) = delete;
    /** @brief 禁止复制赋值。 @param other 原对象。 @return 不可用。 */
    MetalMatrix& operator=(const MetalMatrix& other) = delete;
    /** @brief 转移缓冲区所有权。 @param other 原对象。 */
    MetalMatrix(MetalMatrix&& other) noexcept;
    /** @brief 释放旧权重并转移所有权。 @param other 原对象。 @return 当前对象。 */
    MetalMatrix& operator=(MetalMatrix&& other) noexcept;
    /** @brief 释放已无在途使用的缓冲区并归还预算。 */
    ~MetalMatrix();
    /** @brief 是否持有权重；执行器的失败状态另行查询。 @return 有效句柄标志。 */
    bool valid() const noexcept;
    /** @brief 矩阵行数。 @return 空或被移动对象为零。 */
    uint64_t rows() const noexcept;
    /** @brief 矩阵列数。 @return 空或被移动对象为零。 */
    uint64_t columns() const noexcept;
    /** @brief 实际存储格式。 @return F32/BF16或受支持量化格式；空对象为不支持的U8。 */
    DType storage_type() const noexcept;
};
/** @brief 一次投影的连续行区间及归约；可用于已上传专家权重片段。 */
struct MetalMatvecRange {
    uint64_t first_row = 0;                                                    ///< 权重首行；不改变列数或行内布局。
    uint64_t rows = 0;                                                         ///< 输出行数；零表示从首行到矩阵末尾。
    tensor::ProjectionOrder order = tensor::ProjectionOrder::arm_matrix_fma64; ///< 使用投影张量的归约顺序。
};
/** @brief packed量化投影的连续行区间；算术顺序固定，不能借用浮点投影的归约配置。 */
struct MetalQuantizedRange {
    uint64_t first_row = 0; ///< 首个输出行。
    uint64_t rows = 0;      ///< 行数；零表示从首行到矩阵末尾。
};
/** @brief 单次归一化投影组实际确认成功的原顺序前缀；失败也保留已确认项。 */
struct MetalNormProjectionActivity {
    uint64_t norms = 0;       ///< 成功RMS次数；每组最多1。
    uint64_t projections = 0; ///< 成功投影数；每组最多4。
};
/** @brief 同一真实命令完成后才发布的归一化结果及有序投影；不包含主机数据。 */
struct MetalNormProjectionOutput {
    MetalVector normalized;               ///< 原ordinary/f64_sum RMS完整出口。
    std::vector<MetalVector> projections; ///< 与输入矩阵顺序相同的完整出口。
};
/** @brief 共用输入的一个MXFP8投影请求；句柄仅借用至同步批次完成。 */
struct MetalMxfp8Projection {
    const MetalMxfp8Matrix* matrix = nullptr; ///< 同上下文权重，不允许空指针。
    MetalQuantizedRange range;                ///< 各请求独立的连续输出行。
};
/** @brief packed投影临时激活的产生位置。 */
enum class MetalActivationSource {
    cpu_reference,
    gpu_ieee_bits
};
/** @brief 可选RMS诊断；仅显式请求时复制这24字节到主机。 */
struct MetalRmsDiagnostics {
    float square_sum = 0;             ///< 平方和转为F32；F64模式允许此诊断值溢出而均值仍有限。
    float mean = 0;                   ///< F32平方均值。
    float root = 0;                   ///< F32 sqrt(mean+epsilon)。
    float scale = 0;                  ///< F32 1/root。
    uint64_t square_sum_f64_bits = 0; ///< F64模式的精确累加位；F32模式为指定F32和的精确扩展。
};
/** @brief 并行RMS的均值区间证书；只在整次操作成功后发布，不代替原F64和诊断。 */
struct MetalRmsCertificate {
    uint64_t floor_sum = 0;       ///< 逐项定点截断后精确整数和。
    int32_t base_exponent = 0;    ///< 定点单位2^base_exponent。
    uint32_t lower_mean_bits = 0; ///< 包含旧F64舍入误差的下端点F32位。
    uint32_t upper_mean_bits = 0; ///< 包含旧F64舍入误差的上端点F32位。
    bool accepted = false;        ///< 同位端点证明旧均值，假则已经执行旧精确核。
};
/**
 * @brief 以一条队列同步执行16/64路浮点投影、packed投影及常驻算子的独占执行器。
 * @details 浮点入口支持F32/BF16权重；packed入口支持Q8_0/Q4_K/Q5_K/Q6_K。
 * 两种入口均接收/返回F32；上传复制一次，可重复投影及选取连续专家行区间。
 * 所有提交均等待完成，权重及工作缓冲区保持到完成后才释放；使用Shared/Tracked资源。
 * @note 原64路投影采用MSL4 默认浮点模式和显式FMA树，不声明任意数值域与CPU逐位相同。
 * 该原生浮点路径在M4 Max上会清零最小正F32非正规乘积；arm_fma16及整数IEEE常驻算子
 * 按各自接口所列的逐操作舍入和有限性契约处理非正规数。
 * GPU浮点行为不随主机舍入模式改变；packed入口可显式选择GPU整数模拟激活量化，要求最近偶数舍入。
 * 默认三参数入口保持CPU激活量化；完整GPU模型和异步调度须另行实现/验收。
 * @note 不自动回退CPU。参数、分配和提交前拒绝不使对象失效；临时Q8激活的明确输入拒绝也保持可用。
 * 提交后的设备、输出数值或未知状态错误永久隔离上下文。
 */
class MetalMatvec {
    std::shared_ptr<detail::MetalContext> impl_;
    explicit MetalMatvec(std::shared_ptr<detail::MetalContext> impl);
    /** @brief 在调用方自动释放池中分配并计入常驻预算。 @param count F32元素数。 @return 独立向量。 */
    MetalVector allocate_vector(uint64_t count);
    Result<MetalVector> activate(const MetalVector& input, tensor::ActivationSpec spec);
    /** @brief 输入投影组的共同同步事务，保留旧入口及其二进制符号。
     * @param input 原输入。 @param weight 普通增益。 @param matrices 有序矩阵。
     * @param epsilon 稳定项。 @param activity 已确认成功前缀。 @param certified 是否嵌入原RMS证书。
     * @return 所有阶段成功后的拥有型出口。
     */
    Result<MetalNormProjectionOutput>
    rms_project_packed_group_impl(const MetalVector& input, const MetalVector& weight,
                                  std::span<const MetalMatrix* const> matrices, float epsilon,
                                  MetalNormProjectionActivity* activity, bool certified);
    /** @brief 完整MoE单命令图；旧库或保守预算不足时返回空值供原路径执行。
     * @param input 已验证同上下文输入。 @param weights 入口已完整校验的八份权重。
     * @param shape 已验证形状。 @param activity 仅接受真实完成前缀的累计器。
     * @param attention 非空时先与input相加，组末再加该残差。 @param gain 配套普通RMS增益。
     * @param epsilon 配套RMS稳定项。 @param ffn_activity 可选外层成功前缀。
     * @return 整图成功的常驻输出/编号，空值，或原SDK/数值错误。 */
    Result<std::optional<MetalDeviceQwenMoeOutput>>
    qwen_moe_graph(const MetalVector& input, const MetalQwenMoeParameters& weights, MetalQwenMoeShape shape,
                   MetalQwenMoeActivity* activity, const MetalVector* attention = nullptr,
                   const MetalVector* gain = nullptr, float epsilon = 1e-6f,
                   MetalQwenFfnActivity* ffn_activity = nullptr);
    /** @brief 同输入gate/up波次的拥有型出口；各投影按原消费顺序再接受状态。 */
    struct ExpertPairBatch {
        std::vector<MetalVector> values; ///< gate0/up0/gate1/up1；空表示使用旧逐项路径。
        std::vector<uint32_t> flags;     ///< 各投影完整原状态位，不提前覆盖更早阶段的错误。
    };
    /** @brief 内部单提交gate/up投影波次，一次量化共用输入；旧库或紧预算返回空批次。
     * @param gate 全专家gate权重。 @param up 全专家up权重。 @param input 共用GPU输入。
     * @param indices 原GPU编号。 @param rows 单专家输出行数。 @param reserve 后续阶段保守预算余量。
     * @return 完成波次的所有出口/状态，或前置、SDK及驱动错误；不提前计入逻辑投影活动。 */
    Result<ExpertPairBatch>
    project_expert_pairs_gpu(const MetalMatrix& gate, const MetalMatrix& up, const MetalVector& input,
                             const MetalExpertIndices& indices, uint32_t rows, uint64_t reserve);
    /** @brief 嵌入输出分配和设备提交的共用路径，保留旧浮点入口的格式拒绝。
     * @param matrix 同上下文矩阵。 @param row 行号。 @param q8 是否选择独立Q8_0解码入口。
     * @return 常驻F32行或前置/设备错误。 */
    Result<MetalVector> embedding_row(const MetalMatrix& matrix, uint64_t row, bool q8);
    /** @brief 同步执行常驻逐项内核的共同路径。
     * @param left 左输入。 @param right 二元右输入，缩放时与left相同。
     * @param operation 零加法、一乘法、二缩放。 @param scalar 缩放因子。
     * @return 独立常驻输出或错误。
     */
    Result<MetalVector> pointwise(const MetalVector& left, const MetalVector& right, uint32_t operation, float scalar);

public:
    /** @brief 查询整图使用的实际上下文代际；上下文重建后失效旧计划。
     * @return 非零唯一代际，空执行器为0。 */
    [[nodiscard]]
    uint64_t graph_device_generation() const noexcept;
    /** @brief 一次创建持久图资源；图与调用者共享同一预算租约，不重复计费。
     * @param kind 外部资源类别，不允许temporary。 @param bytes 完整字节数。
     * @param initial 为空则完整清零，否则必须覆盖全部资源；运行时不重新上传权重。
     * @return 新图资源；此入口不提交GPU工作。
     */
    Result<MetalGraphBuffer>
    create_graph_buffer(graph::ResourceKind kind, uint64_t bytes, std::span<const std::byte> initial = {});
    Result<MetalGraphBuffer> mapped_expert_buffer(uint64_t offset, uint64_t bytes);
    /** @brief 将只读文件张量映射直接包装为共享权重，不复制或展开内容。
     * @param tensor 持有完整文件映射的不可变张量；文件在租约期间不得修改或截断。
     * @return 保持映射所有权的权重租约；页对齐包装费用只计一次，故障时不回退复制。
     * @note 仅用于统一内存设备；GPU绑定包含张量页内偏移，图编译器禁止权重写入。
     * 文件张量可能不满足标量/向量对齐，调用方的着色器必须使用相应字节对齐载入。 */
    Result<MetalGraphBuffer> create_graph_mapped_weight(const Tensor& tensor);
    /** @brief 同设备图输出的只读子范围，持有原缓冲租约且不复制、不重复计费。 */
    Result<MetalGraphBuffer> read_only_graph_output(const MetalGraphBuffer& output, uint64_t offset, uint64_t bytes);
    /** @brief 创建整图的唯一arena、静态参数和全部PSO，运行时不再逐算子分配。
     * @param plan 设备无关的已编译完整计划。 @param bindings 使用中的全部外部资源。
     * @return 已完成静态准备的执行图；缺能力或预算拒绝不提交GPU工作。
     */
    Result<MetalGraph> compile_graph(graph::Plan plan, std::span<const MetalGraphBinding> bindings);
    /** @brief 显式共用scratch arena，图仍独立拥有参数与PSO；调用方须串行执行这些图。
     * @param plan 完整计划。 @param bindings 外部资源。 @param workspace 同上下文、足够长且不别名外部资源的state租约。
     * @return 强持有workspace的图；空租约沿用独占arena。 */
    Result<MetalGraph>
    compile_graph(graph::Plan plan, std::span<const MetalGraphBinding> bindings, const MetalGraphBuffer& workspace);

    /** @brief 显式诊断已同步的持久图状态；正常前向不调用此接口。
     * @param resource 本上下文state资源。 @param offset 读取起点。 @param bytes 完整读取长度。
     * @return 独立快照；失败上下文不读未知状态，不隐式提交命令。
     */
    [[nodiscard]]
    Result<std::vector<std::byte>>
    snapshot_graph_state(const MetalGraphBuffer& resource, uint64_t offset, uint64_t bytes) const;
    /** @brief Borrow shared state only between submissions on the owning serial context. */
    Result<std::span<std::byte>> idle_graph_state(const MetalGraphBuffer& resource);
    /** @brief 上传MXFP8 码字节和独立尺度，各复制一次，不进行主机F32展开。
     * @param packed 连续行主序码字节，大小为rows*columns。
     * @param scales 每连续32列一个无符号尺度，大小为rows*columns/32。
     * @param rows 正行数且为8倍数。 @param columns 正列数且为256倍数。
     * @return 两份副本的同上下文句柄；能力/形状/尺度/预算拒绝不使执行器失效。
     * @note 尺度255拒绝；不以完整权重解码溢出拒绝未展开的矩阵，实际分步投影的非有限值在设备拒绝。
     */
    Result<MetalMxfp8Matrix>
    upload_mxfp8(std::span<const std::byte> packed, std::span<const std::byte> scales, uint64_t rows, uint64_t columns);
    /** @brief 执行 MXFP8 连续行投影，按显式写回配置输出 F32 或 BF16 精度的 F32。 */
    Result<MetalVector>
    matmul_mxfp8(const MetalMxfp8Matrix& matrix, const MetalVector& input,
                 tensor::Mxfp8Writeback writeback = tensor::Mxfp8Writeback::f32, MetalQuantizedRange range = {});
    /** @brief 最多64个共用输入的投影成组提交，全部检查成功后发布独立向量。
     * @details 提交前完整检查请求及总预算。仅数值域状态2可精确重放。投影和 BF16 写回分别记录状态。 */
    Result<std::vector<MetalVector>> matmul_mxfp8_group(std::span<const MetalMxfp8Projection> requests,
                                                        const MetalVector& input, tensor::Mxfp8Writeback writeback);
    /** @brief 离线库是否包含明确MXFP8入口，不查询健康。 @return 能力标志。 */
    [[nodiscard]]
    bool has_mxfp8_kernel() const noexcept;
    /** @brief 从同上下文MXFP8矩阵直接解码一行至设备F32，不进行BF16回写。
     * @param matrix 独立码/尺度句柄。 @param row 0..rows-1。
     * @return 精确解码行；提交前所有权/范围/能力/预算拒绝保持健康，提交后非有限或设备错误隔离。
     * @note 不展开或检查其他行的解码结果，主机只读取4字节状态；要求最近偶数主机配置。
     */
    Result<MetalVector> embedding_mxfp8(const MetalMxfp8Matrix& matrix, uint64_t row);
    /** @brief 离线库是否含MXFP8行解码入口，不查询健康。 @return 能力标志。 */
    [[nodiscard]]
    bool has_mxfp8_embedding_kernel() const noexcept;
    /** @brief 在设备执行F32到BF16的最近偶数阶段回写，再以F32存储。
     * @param input 同上下文非空有限F32向量。 @param conversion 本入口使用BF16舍入的F32载体。
     * @return 独立常驻F32结果，数值具有BF16精度；不下载F32、不返回物理BF16缓冲区。
     * @note 保留有符号零和可表示非正规数，拒绝非有限输入及BF16溢出；提交后错误隔离上下文。
     * 能力/所有权/预算/非最近偶数主机配置拒绝在提交前保持健康。
     */
    Result<MetalVector> cast(const MetalVector& input, tensor::FloatCast conversion);
    /** @brief 离线库是否含BF16阶段回写入口，不查询健康。 @return 能力标志。 */
    [[nodiscard]]
    bool has_bf16_round_kernel() const noexcept;
    /** @brief 离线库是否支持单数据参数的原地BF16回写，不查询健康。 @return 能力标志。 */
    [[nodiscard]]
    bool has_bf16_inplace_kernel() const noexcept;
    /** @brief 同上下文参考候选激活，不下载输入或回退CPU。
     * @param input 非空有限F32。 @param operation 明确标量函数或ARM激活。
     * @return 独立设备输出；参数/能力/预算拒绝保持健康，提交后域/数值/设备失败隔离。
     * @note 标量函数按固定系统表与软件F64执行；Q112仅供对照，不宣称全F32域逐位兼容。 */
    Result<MetalVector> reference_activation(const MetalVector& input, MetalReferenceOperation operation);
    /** @brief 是否具备参考候选激活入口。 @return 能力标志。 */
    [[nodiscard]]
    bool has_reference_activation_kernel() const noexcept;
    /** @brief 明确候选算术身份。 @return 缺少入口时为空。 */
    [[nodiscard]]
    std::string_view reference_math_profile() const noexcept;
    /** @brief 逐头 RMSNorm，按坐标广播同一普通增益。
     * @param shape 词元数和头数。 @param input [tokens,heads,width] 有限 F32。
     * @param weight [width] 增益。 @param width 128 或 256。
     * @param options 原始正 epsilon 及顺序 F32 或软件 F64 的平方和。
     * @return 独立常驻输出，按 (input*inverse)*weight 两次舍入。仅回读状态。
     * @details 参数、能力或预算拒绝保持健康，提交后数值或设备错误隔离上下文。
     */
    Result<MetalVector> head_rms_norm(MetalHeadNormShape shape, const MetalVector& input, const MetalVector& weight,
                                      uint32_t width, tensor::RmsOptions options);
    /** @brief 离线库是否支持 128 维逐头 RMSNorm。 @return 能力标志。 */
    [[nodiscard]]
    bool has_head_norm_kernel() const noexcept;
    /** @brief 查询 128 维数学身份。 @param math 平方和配置。 @return 不支持时为空。 */
    [[nodiscard]]
    std::string_view head_norm_math_profile(tensor::RmsMath math) const noexcept;
    /** @brief 查询独立 256 维离线入口。 @return 能力标志。 */
    [[nodiscard]]
    bool has_head_norm256_kernel() const noexcept;
    /** @brief 查询 256 维数学身份。 @param math 平方和配置。 @return 不支持时为空。 */
    [[nodiscard]]
    std::string_view head_norm256_math_profile(tensor::RmsMath math) const noexcept;
    /** @brief 拆分逐头交错的Q/G等宽两半，单次设备命令产生两个独立常驻向量。
     * @param input [heads,2,head_dim]有限F32，输入保持不变。
     * @param heads 正头数，可包含调用方已展平的词元维。 @param head_dim 每一半的正宽度。
     * @return first为Q、second为G；逐位复制零与次正规数，不依赖主机舍入模式。
     * @details 不下载中间F32；只同步读取4字节状态。前置拒绝保持健康，提交后错误隔离上下文。 */
    Result<std::pair<MetalVector, MetalVector>>
    split_halves(const MetalVector& input, uint32_t heads, uint32_t head_dim);
    /** @brief 查询交错Q/G拆分离线入口。 @return 是否存在，不查询健康状态。 */
    [[nodiscard]]
    bool has_head_split_kernel() const noexcept;
    /** @brief Qwen16:2完整注意力的非投影设备链；不下载任何中间F32或自动提交KV。
     * @param cache 同上下文16查询头/2 KV头、256维完整缓存。
     * @param query_gate [16,2,256]交错投影。 @param key [2,256]键投影。 @param value 同形值投影。
     * @param query_gain [256]Q增益。 @param key_gain [256]K增益。
     * @param phases 容量内逐位置的64项cos/sin，调用方负责验证ARM相位生成。
     * @param position 当前缓存位置，必须相等。 @param plan 编译后的张量图配置。
     * @return 常驻拆分/RMS/ARM RoPE/F16注意力/sigmoid/乘法结果及pending。
     * @details 所有权/形状/能力/位置前置拒绝保持健康。链内只读取各命令状态；提交后数值/设备错误隔离。
     * 这是注意力块非投影链，不包含Qwen全部40层、MoE、异步调度或完整模型验收。 */
    Result<MetalQwenAttentionFront>
    prepare_qwen_attention_front(const MetalF16AttentionCache& cache, const MetalVector& query_gate,
                                 const MetalVector& key, const MetalVector& value, const MetalVector& query_gain,
                                 const MetalVector& key_gain, const MetalVector& phases, uint64_t position,
                                 const MetalQwenAttentionPlan& plan);
    /** @brief 创建全零、独占的单层GDN状态；不分配整段历史序列。
     * @param key_heads 正Q/K头数。 @param value_heads 正V头数，须为key_heads整数倍。
     * @param capacity 最大提交词元数，1..4096。 @return 卷积历史和递推状态均在GPU的缓存。
     */
    Result<MetalGdnCache> create_gdn_cache(uint32_t key_heads, uint32_t value_heads, uint32_t capacity);
    /** @brief 单词元非投影GDN完整设备链；成功前后均不修改缓存或推进位置。
     * @param cache 同上下文且未满容量的缓存。 @param mixed [channels]已投影QKV。
     * @param z [value_heads*128]已投影输出门控。 @param alpha [value_heads]原始alpha。
     * @param beta_logits 同形beta分数。 @param conv_kernel [channels,4]卷积权重。
     * @param dt_bias [value_heads]偏置。 @param negative_a 同形已变换负A。
     * @param norm_gain [128]广播输出增益。 @param plan 已编译的单词元 GDN 张量图。
     * @return 独立待提交结果，输出可用于 ssm_out 投影。
     */
    Result<MetalGdnPending>
    prepare_gdn(const MetalGdnCache& cache, const MetalVector& mixed, const MetalVector& z, const MetalVector& alpha,
                const MetalVector& beta_logits, const MetalVector& conv_kernel, const MetalVector& dt_bias,
                const MetalVector& negative_a, const MetalVector& norm_gain, const MetalGdnPlan& plan);
    /** @brief 校验身份/位置后，无GPU操作地提交新历史和状态，位置加一。
     * @param cache 原缓存。 @param pending 同一缓存/代际的未提交结果，成功后ready=false，输出仍可用。
     * @return 成功或前置错误；旧代际、已提交、跨缓存/上下文结果拒绝且不改变状态。
     */
    Result<void> commit_gdn(MetalGdnCache& cache, MetalGdnPending& pending);
    /** @brief 全部前置校验后一次发布多层新状态，无GPU命令或提交后分配。
     * @param caches 非空缓存指针列表，同一上下文且不得重复。
     * @param pending 等长待提交结果列表，不得重复；各项须匹配缓存身份和位置。
     * @return 成功或前置错误；任一无效项都不提交任何缓存。 */
    Result<void> commit_gdn_batch(std::span<MetalGdnCache* const> caches, std::span<MetalGdnPending* const> pending);
    /** @brief 新分配全零状态并替换缓存身份，旧pending失效；分配失败保留旧缓存。
     * @param cache 同上下文缓存。 @return 成功或预算/参数错误；失败上下文须重建执行器。
     */
    Result<void> reset_gdn_cache(MetalGdnCache& cache);
    /** @brief 显式下载完整状态用于诊断；执行路径不自动调用。
     * @param cache 同上下文且上下文健康的缓存。 @return 完整卷积/递推状态及已提交位置。
     */
    Result<MetalGdnSnapshot> snapshot_gdn(const MetalGdnCache& cache);
    /** @brief GPU计算GDN对数门控、sigmoid更新率及exp衰减，结果全部常驻。
     * @param shape 单序列词元数和正值头数。
     * @param alpha [tokens,heads]的有限原始alpha。
     * @param beta_logits 同形原始beta分数。
     * @param dt_bias [heads]偏置，按词元复用。
     * @param negative_a [heads]有限严格负A；GGUF已保存-exp(A_log)，不可再次指数化。
     * @return 独立log_decay/beta/decay；只隐式回读4字节状态，输入只读。
     * @details 使用GPU范围归约exp和固定19阶atanh展开，保留F32分步舍入及次正规。
     * 不承诺与CPU stable/arm_vector逐位相同。要求同上下文、精确形状、最近偶数舍入。
     * 参数/能力/预算拒绝保持健康；设备发现非法A域时释放输出并保持健康，优先于同批算术拒绝。
     * 合法A域下偏置加法、乘积或设备失败隔离上下文；未知状态也隔离。不自动CPU回退或提交模型状态。
     */
    /** @brief 明确选择稳定或ARM参考候选门控，其余契约与原入口相同。
     * @param shape 词元/头。 @param alpha 原分数。 @param beta_logits 更新分数。
     * @param dt_bias 偏置。 @param negative_a 已变换负A。 @param math 非线性规则。
     * @return 常驻门控/更新率/衰减；不自动CPU回退。 */
    Result<MetalGdnGates> gdn_gates(MetalGdnGateShape shape, const MetalVector& alpha, const MetalVector& beta_logits,
                                    const MetalVector& dt_bias, const MetalVector& negative_a,
                                    tensor::GdnGateMath math = tensor::GdnGateMath::stable);
    /** @brief 查询指定规则的门控入口。 @param math 规则。 @return 能力。 */
    [[nodiscard]]
    bool has_gdn_gates_kernel(tensor::GdnGateMath math) const noexcept;
    /** @brief 查询指定规则的身份。 @param math 规则。 @return 身份或空。 */
    [[nodiscard]]
    std::string_view gdn_gates_math_profile(tensor::GdnGateMath math) const noexcept;
    /** @brief 离线库是否具备GDN门控/指数核。 @return 能力标志。 */
    [[nodiscard]]
    bool has_gdn_gates_kernel() const noexcept;
    /** @brief 查询GPU稳定门控配置。 @return 缺少能力时为空。 */
    [[nodiscard]]
    std::string_view gdn_gates_math_profile() const noexcept;
    /** @brief 固定128维混合QKV的Q/K逐头归一化与V分离，全程留在GPU。
     * @param tokens 词元数。V 头数须为 Q/K 头数的正整数倍。
     * @param mixed [tokens,2*key_heads+value_heads,128]，每词元依次Q、K、V。
     * @param options 头数、正 epsilon 和归约。sequential_f32 直接平方和加 epsilon，f64_sum 先 F32 平方、顺序软件 F64
     * 求和， 除128后窄化，加F32 epsilon/128、开方取倒数，先乘输入再乘F32 1/sqrt(128)。
     * @return 独立常驻Q/K/V，仅隐式回读4字节状态；V逐位复制，输入只读。
     * @details 保留次正规、符号零及分步舍入，要求最近偶数。参数/能力/预算拒绝保持健康；
     * 提交后的平方/归约/除法或输出非有限、设备错误隔离上下文。软件F64使用ulong整数，不使用FP64指令。
     * f64_sum要求epsilon/128仍为正；缩放下溢按CPU前提在提交前拒绝，不隔离上下文。不提交模型状态。
     */
    Result<MetalGdnQkv> gdn_qkv_norm128(uint32_t tokens, const MetalVector& mixed, tensor::GdnNormOptions options);
    /** @brief 离线库是否包含GDN逐头归一化与分离核。 @return 能力标志。 */
    [[nodiscard]]
    bool has_gdn_norm_kernel() const noexcept;
    /** @brief 查询明确归约配置的数值身份。 @param math 顺序 F32 或软件 F64。
     * @return 缺少能力或配置不支持时为空。 */
    [[nodiscard]]
    std::string_view gdn_norm_math_profile(tensor::GdnNormMath math) const noexcept;
    /** @brief 四抽头因果卷积，返回独立设备输出与历史，不修改输入。
     * @param shape 单序列词元数和通道数；抽头数固定四。
     * @param input [tokens,channels]的同上下文常驻F32输入。
     * @param kernel [channels,4]权重，每通道从最旧抽头到当前抽头排列。
     * @param initial [channels,3]历史，每通道从最旧到最新排列。
     * @return 原始输出与最终历史；只隐式回读4字节状态，不执行CPU卷积或历史影子。
     * @details 各抽头先F32乘法再F32加法，从正零依序累加，不融合FMA或激活。
     * 要求最近偶数舍入。形状/所有权/能力/预算拒绝保持健康；提交后非有限算术或设备失败隔离上下文。
     * 调用方在成功后提交新历史，可将raw传给独立SiLU；不保证真实驱动故障的物理回滚。
     */
    Result<MetalConvOutput>
    causal_conv4(MetalConvShape shape, const MetalVector& input, const MetalVector& kernel, const MetalVector& initial);
    /** @brief 离线库是否包含四抽头卷积。 @return 能力标志。 */
    [[nodiscard]]
    bool has_conv4_kernel() const noexcept;
    /** @brief 查询分步F32卷积身份。 @return 缺少能力时为空。 */
    [[nodiscard]]
    std::string_view conv4_math_profile() const noexcept;
    /** @brief 固定128维GDN状态递推；输入状态只读，返回独立常驻状态。
     * @param shape 连续词元和Q/K、V头数；值头使用h%key_heads映射。
     * @param query 已归一化Q，[tokens,key_heads,128]。
     * @param key 已归一化K，与query同形；不在此检查单位范数。
     * @param value V，[tokens,value_heads,128]。
     * @param decay 已计算的exp(log_decay)，[tokens,value_heads]，须在[0,1]。
     * @param beta 更新率，与decay同形，须在[0,1]。
     * @param initial 初始状态，[value_heads,128,128]，末轴为键坐标。
     * @return 输出和最终状态；只回读4字节状态，不执行CPU递推或隐式下载。
     * @details 先逐项衰减，再按ARM16树点积、单独减法/乘beta、FMA秩一更新，
     * 最后按同一树投影Q并乘F32的1/sqrt(128)。要求同上下文和主机最近偶数舍入。
     * 参数/能力/预算拒绝保持可用；提交后越界门控、非有限算术或设备失败隔离上下文。
     * 不包含卷积、Q/K归一化、exp、输出门控或模型会话状态提交，不保证真实驱动错误的物理回滚。
     */
    Result<MetalDeltaOutput>
    delta_recur128(MetalDeltaShape shape, const MetalVector& query, const MetalVector& key, const MetalVector& value,
                   const MetalVector& decay, const MetalVector& beta, const MetalVector& initial);
    /** @brief 离线库是否具备固定128维递推核。 @return 能力标志。 */
    [[nodiscard]]
    bool has_delta_kernel() const noexcept;
    /** @brief 查询已计算衰减值的固定递推身份。 @return 缺少能力时为空。 */
    [[nodiscard]]
    std::string_view delta_math_profile() const noexcept;
    /** @brief 创建完整历史的256维F16 KV缓存，容量1至4096，GQA连续分组。
     * @param query_heads 查询头数。 @param kv_heads KV头数，整除查询头数。 @param capacity 最大词元数。
     * @return 零位置、设备清零且无主机影子的独占缓存。 */
    Result<MetalF16AttentionCache>
    create_f16_attention_cache(uint32_t query_heads, uint32_t kv_heads, uint32_t capacity);
    /** @brief GPU转换并加载空缓存的连续前缀，输入保持只读。
     * @param cache 同上下文空缓存。 @param keys 位置/KV头/256维F32键。 @param values 同布局F32值。
     * @param tokens 前缀词元数。 @return 成功或错误，提交后数值/设备失败隔离上下文。 */
    Result<void> load_f16_attention_prefix(MetalF16AttentionCache& cache, const MetalVector& keys,
                                           const MetalVector& values, uint32_t tokens);
    /** @brief 只读缓存，GPU完成当前K/V转换、QK、256填充softmax与PV，生成延迟提交状态。
     * @param cache 本上下文未满缓存。 @param query 查询头乘256的F32查询。
     * @param key KV头乘256的F32当前键。 @param value 同布局当前值。 @param math Qwen ARM F16 数学。
     * @return 常驻输出及未提交F16 K/V；单一命令缓冲区，仅回读4字节状态，要求最近偶数舍入。
     * @details 固定缩放1/16，不执行原生FP64。拒绝或丢弃不修改旧缓存；提交后失败隔离上下文。 */
    Result<MetalF16AttentionPending>
    prepare_attention(const MetalF16AttentionCache& cache, const MetalVector& query, const MetalVector& key,
                      const MetalVector& value, tensor::AttentionMath math);
    /** @brief 成功后复制当前F16 KV到原缓存并前进一位，输出保留。
     * @param cache 原缓存。 @param pending 同身份及位置的待提交结果。 @return 成功或错误。 */
    Result<void> commit_attention(MetalF16AttentionCache& cache, MetalF16AttentionPending& pending);
    /** @brief 一次预检后，以同一GPU命令提交多层F16 KV；设备失败隔离整个上下文。
     * @param caches 非空且无重复的同上下文缓存列表。 @param pending 一一对应、未过期的结果列表。
     * @return 所有位置一起前进或全部不前进；GPU故障时物理状态不可再访问。 */
    Result<void> commit_attention_batch(std::span<MetalF16AttentionCache* const> caches,
                                        std::span<MetalF16AttentionPending* const> pending);
    /** @brief 同一词元的GDN与F16 KV混合提交；全量预检后先完成设备KV复制，再无抛出交换GDN状态。
     * @param gdn_caches 非空且不重复的GDN缓存。 @param gdn_pending 对应待提交结果。
     * @param attention_caches 非空且不重复的F16缓存。 @param attention_pending 对应待提交结果。
     * @return 所有层同时前进或全部拒绝；要求共同上下文/位置，设备失败使整个上下文不可用。 */
    Result<void>
    commit_qwen_state_batch(std::span<MetalGdnCache* const> gdn_caches, std::span<MetalGdnPending* const> gdn_pending,
                            std::span<MetalF16AttentionCache* const> attention_caches,
                            std::span<MetalF16AttentionPending* const> attention_pending);
    /** @brief 设备清零并使所有旧pending过期。 @param cache 本上下文缓存。 @return 成功或错误。 */
    Result<void> reset_f16_attention_cache(MetalF16AttentionCache& cache);
    /** @brief 显式导出原始F16位，计算不使用此副本。 @param cache 本上下文健康缓存。
     * @param physical 是否导出全部容量。 @return 完整快照。 */
    Result<MetalF16AttentionSnapshot>
    snapshot_f16_attention(const MetalF16AttentionCache& cache, bool physical = false);
    /**
     * @brief 查询256维F16完整注意力离线能力。
     * @return 所有四入口是否齐全，不检查健康。
     */
    [[nodiscard]]
    bool has_f16_attention_kernel() const noexcept;
    /**
     * @brief 查询256维F16注意力规则。
     * @return 支持时固定身份，否则空。
     */
    [[nodiscard]]
    std::string_view f16_attention_math_profile() const noexcept;

    /** @brief 创建GPU全零KV；固定头宽128、完整历史，不接受滑窗。
     * @param query_heads 查询头数。 @param kv_heads KV头数，须整除查询头数。
     * @param capacity 最大词元数，1..4096。
     * @return 独占缓存；全部KV存储在分配/提交前统一检查预算。
     */
    Result<MetalAttentionCache> create_attention_cache(uint32_t query_heads, uint32_t kv_heads, uint32_t capacity);
    /** @brief 向空缓存GPU复制已计算的有限F32历史前缀；不执行批量注意力。
     * @param cache 同上下文、位置为零的缓存。 @param keys 位置、KV头、128维的完整前缀。
     * @param values 与keys同形状。 @param tokens 1..capacity个已完成位置。
     * @return 成功后推进位置；预检拒绝不提交，提交后失败隔离上下文。
     */
    Result<void> load_attention_prefix(MetalAttentionCache& cache, const MetalVector& keys, const MetalVector& values,
                                       uint32_t tokens);
    /** @brief 计算QK、GPU范围归约指数/四路softmax和PV，成功后提交当前K/V。
     * @param cache 同一上下文的健康缓存。 @param query 查询头×128。
     * @param key 当前KV头×128。 @param value 当前KV头×128。
     * @return 独立常驻输出、分数和概率；只回读4字节状态。
     * @details 计算阶段只读旧KV与当前输入；成功后单独GPU复制并推进位置。
     * 预检拒绝保持状态；任意提交后失败隔离整个上下文，不承诺驱动错误时物理回滚。
     * 指数具有独立数值身份，不宣称与macOS expf逐位相同；要求最近偶数舍入。
     */
    Result<MetalAttentionOutput> append_causal_attention(const MetalAttentionCache& cache, const MetalVector& query,
                                                         const MetalVector& key, const MetalVector& value);
    /** @brief GPU清零完整物理KV后重置位置，不接受失败上下文。
     * @param cache 本上下文缓存。 @return 成功或错误；提交后错误隔离上下文。
     */
    Result<void> reset_attention_cache(MetalAttentionCache& cache);
    /** @brief 显式下载KV用于验收；不参与GPU注意力计算。
     * @param cache 本上下文健康缓存。 @param physical 是否包含尚未提交的物理槽。
     * @return 独立主机副本；失败上下文拒绝导出。
     */
    Result<MetalAttentionSnapshot> snapshot_attention(const MetalAttentionCache& cache, bool physical = false);
    /** @brief 查询离线库是否具有QK、softmax、PV全部入口。 @return 完整能力标志。 */
    [[nodiscard]]
    bool has_attention_kernel() const noexcept;
    /** @brief 禁止复制队列状态。 @param other 原对象。 */
    MetalMatvec(const MetalMatvec& other) = delete;
    /** @brief 禁止复制赋值。 @param other 原对象。 @return 不可用。 */
    MetalMatvec& operator=(const MetalMatvec& other) = delete;
    /** @brief 转移执行器，既有权重仍属于同一设备状态。 @param other 原对象。 */
    MetalMatvec(MetalMatvec&& other) noexcept;
    /** @brief 转移执行器所有权。 @param other 原对象。 @return 当前对象。 */
    MetalMatvec& operator=(MetalMatvec&& other) noexcept;
    /** @brief 释放执行器引用；仍由权重持有的设备状态继续有效。 */
    ~MetalMatvec();
    /**
     * @brief 加载离线MSL4库并创建统一内存设备、队列与管线。
     * @param library 空路径加载可执行文件内置的 metallib。外部库路径须为有效 UTF-8 且不含 NUL。
     * @param max_buffer_bytes 全部常驻权重/向量/数学表与一次调用的临时工作缓冲区字节之和的预算。
     * 不含SDK元数据、驱动分配、主机返回向量及编译缓存，不能当作进程物理内存上限。
     * @param workspace_cache_bytes 可选精确长度工作区空闲上限，默认0；创建时全额预扣共同预算。
     * 缓存对象不超过512个，借出后的活跃费用仍照常收取，保持保守上界，不改变同步合同。
     * @return 可用执行器或设备/文件/管线/预算错误。
     */
    static Result<MetalMatvec>
    create(const std::filesystem::path& library, uint64_t max_buffer_bytes = uint64_t{8} << 30,
           uint64_t workspace_cache_bytes = 0);
    /**
     * @brief 验证有限的原始权重并复制到持久共享缓冲区。
     * @param type F32/BF16/Q8_0/Q4_K/Q5_K/Q6_K，小端连续存储；支持未对齐主机视图。
     * @param weights 精确rows*columns个元素，不借用此视图。
     * @param rows 正数且不超过UINT32_MAX。
     * @param columns 正数且不超过UINT32_MAX，量化格式须为对应块宽的倍数。
     * @return 不可复制的权重句柄；失败不计入常驻预算。
     */
    Result<MetalMatrix> upload(DType type, std::span<const std::byte> weights, uint64_t rows, uint64_t columns);
    /** @brief 直接绑定不可变文件中的二维行主序权重，供同步 evaluate 系列使用。 */
    Result<MetalMatrix> map_matrix(const Tensor& weight);
    /** @brief 将分立F32/BF16专家各复制一次到连续设备权重，不构造主机拼接副本或展开F32。
     * @param type F32或BF16。 @param weights 按专家编号排列的1至256份完整字节视图。
     * @param rows_per_expert 每专家的共同正行数。 @param columns 共同正列数。
     * @return 独立矩阵；形状、完整有限性及峰值预算均在复制之前检查，不借用任何视图。 */
    Result<MetalMatrix> upload_experts(DType type, std::span<const std::span<const std::byte>> weights,
                                       uint64_t rows_per_expert, uint64_t columns);
    /**
     * @brief 投影指定区间，完整等待命令结束后返回有限F32输出。
     * @param matrix 由本执行器或其移动前对象上传的有效F32/BF16权重。
     * @param input 全部有限且长度等于列数的输入。
     * @param range 连续行区间；64路矩阵分派按逻辑rows*columns判断2^21阈值，16路要求主机最近偶数配置。
     * @return 各行结果或参数、预算、提交/数值错误。
     * @note arm_fma16要求离线库含独立整数IEEE入口，不回退到64路；按CPU参考保留四项尾部乘后加及余项FMA。
     */
    Result<std::vector<float>>
    evaluate(const MetalMatrix& matrix, std::span<const float> input, MetalMatvecRange range = {});
    /** @brief 最多四个 2048 维输入共享 BF16 权重读取，返回依次排列的结果。 */
    Result<std::vector<float>> evaluate_bf16_tile(const MetalMatrix& matrix, std::span<const float> input);
    /**
     * @brief CPU临时量化激活后，在GPU执行冻结packed单列整数投影并完整等待。
     * @param matrix 本上下文上传的Q8_0/Q4_K/Q5_K/Q6_K权重。
     * @param input 有限F32向量，长度等于列数；要求主机FE_TONEAREST。
     * @param range 连续行区间，不重排物理权重。
     * @return 有限F32结果；激活量化/参数拒绝保持可用，提交后错误隔离整个共享上下文。
     * @details 整数求和不溢出I32；Q8_0逐块FMA，Q4_K/Q5_K按64项分组FMA再扣偏置，
     * Q6_K整块乘积先舍入再相加；尺度、FMA及块间累计使用整数IEEE助手，保留非正规数和零符号。
     * 当前库优先使用v2入口；旧库仅含v1时保持历史原生浮点配置，须用has_packed_ieee_kernel明确查询。
     */
    Result<std::vector<float>>
    evaluate_packed(const MetalMatrix& matrix, std::span<const float> input, MetalQuantizedRange range = {});
    /** @brief 显式选择激活量化位置，GPU模式在同一命令缓冲中依序量化和投影。
     * @param matrix 量化权重。 @param input 输入。 @param range 行区间。 @param source 激活来源。
     * @return 有限F32输出；GPU明确输入尺度拒绝不使无持久修改的上下文失效。
     * @note GPU量化以整数模拟F32最近偶数运算，主机仍要求FE_TONEAREST。
     */
    Result<std::vector<float>> evaluate_packed(const MetalMatrix& matrix, std::span<const float> input,
                                               MetalQuantizedRange range, MetalActivationSource source);
    /** @brief 独立执行GPU激活量化并导出完整字节，供布局/数值诊断使用。
     * @param input 非空有限F32，长度为对应块宽倍数。 @param format Q8_0 或 Q8_K。
     * @return 完整临时块字节；不产生常驻权重，不调用CPU量化实现。
     */
    Result<std::vector<std::byte>> quantize_activation_gpu(std::span<const float> input, DType format);
    /** @brief 验证并复制有限F32到常驻向量。 @param input 非空且不超过UINT32_MAX个元素。
     * @return 同一上下文拥有的独立副本；不借用输入，不自动回退CPU。
     */
    Result<MetalVector> upload_vector(std::span<const float> input);
    /** @brief 用GPU填充创建全正零的常驻F32，不上传主机零数组。
     * @param count 1..UINT32_MAX个元素。 @return 独立向量或参数/预算/设备错误。
     * @details 只计入输出存储；提交后错误隔离上下文并归还失败输出预算。
     */
    Result<MetalVector> zeros(uint64_t count);
    /** @brief 从已上传的F32/BF16嵌入矩阵读取一行，输出保持在GPU。
     * @param matrix 本上下文的有限F32/BF16行主序权重。
     * @param row 小于矩阵行数的词元ID，不接受负数转换后的大整数。
     * @return 独立常驻F32；F32原位模式复制，BF16按位扩展，包含次正规数和有符号零。
     * @details 不执行浮点算术、不受主机舍入影响，仅回读4字节状态；不回传行数据。
     * 参数、格式、能力及预算拒绝保持健康；提交后设备/数值错误隔离上下文。
     * 此组件不自动改变已有模型入口的CPU嵌入路径。
     */
    Result<MetalVector> embedding(const MetalMatrix& matrix, uint64_t row);
    /** @brief 直接在GPU解码已上传Q8_0嵌入矩阵的一行，输出保持常驻。
     * @param matrix 本上下文的Q8_0行主序权重，列宽为32的倍数。 @param row 小于矩阵行数的词元ID。
     * @return 独立常驻F32输出；不下载行数据，只读取完成状态。
     * @details 以原始有限F16尺度乘有符号I8逐项解码，整数IEEE F32最近偶数舍入，保留零符号。
     * 要求主机FE_TONEAREST及专用离线入口；不回退CPU，不改变旧embedding对Q8_0的格式拒绝。
     * 此组件不自动切换现有Qwen会话的CPU嵌入；完整设备执行链另行接线。 */
    Result<MetalVector> embedding_q8_0(const MetalMatrix& matrix, uint64_t row);
    /** @brief 显式下载常驻向量；向量之间的算子串接不调用此入口。
     * @param input 本上下文的有限F32向量。 @return 独立主机副本。
     */
    Result<std::vector<float>> download(const MetalVector& input);
    /** @brief 在GPU对常驻F32向量做贪心最大值归约，只回读下标和状态。
     * @param input 同一上下文的1..UINT32_MAX项有限F32。
     * @return 最大值的最小原始下标；正负零视为相等，非正规值按实际IEEE值比较。
     * @details 256项分块和最终合并在同一命令内执行，输入只读，不下载F32。
     * 参数/预算/旧库拒绝保持健康；提交后设备或数值失败隔离上下文，不回退CPU。 */
    Result<uint32_t> argmax(const MetalVector& input);
    /** @brief 离线库是否含完整分块及最终argmax入口，不查询健康。 @return 能力标志。 */
    [[nodiscard]]
    bool has_argmax_kernel() const noexcept;
    /** @brief 由常驻向量执行浮点投影，输出保留在GPU；只读取完成状态，不回传F32。
     * @param matrix 本上下文的F32/BF16权重。 @param input 常驻F32输入。
     * @param range 连续行及64路或arm_fma16归约；16路要求主机最近偶数配置及对应离线入口。
     * @return 新的常驻F32输出。同步等待，不覆盖输入；提交后设备/输出错误隔离整个上下文。
     */
    Result<MetalVector> project(const MetalMatrix& matrix, const MetalVector& input, MetalMatvecRange range = {});
    /** @brief 常驻输入经GPU临时量化后执行packed投影，输出保留在GPU。
     * @param matrix 本上下文的四种量化格式权重。 @param input 常驻F32输入。 @param range 连续行区间。
     * @return 新的常驻F32输出；要求GPU激活ABI及主机最近偶数配置，不提供CPU量化回退。
     */
    Result<MetalVector>
    project_packed_gpu(const MetalMatrix& matrix, const MetalVector& input, MetalQuantizedRange range = {});
    /** @brief 显式将普通增益F64平方和RMS及1..4个输入侧packed投影合为一次同步提交。
     * @param input 同上下文的非空F32输入。 @param weight 等长普通增益。
     * @param matrices 同上下文、同列宽的有序Q8_0/Q4_K/Q5_K/Q6_K完整矩阵，不允许空指针。
     * @param epsilon 正有限稳定项。 @param activity 可选累计器，正常SDK终态后按原顺序结算成功前缀。
     * @return 完整拥有型设备出口；不读回向量，不接受observer或RMS diagnostics。
     * @details 保留原RMS和每次独立量化/native/精确投影的计算、几何及状态合并；不复用量化结果。
     * 同时存活量可能大于串行API，预算或SDK分配拒绝在当前组零提交且执行器健康；不静默回退。
     * 提交后数值/SDK错误隔离，原纯Q8输入拒绝保留健康。SDK非成功终态不确认组内未知前缀。
     */
    Result<MetalNormProjectionOutput>
    rms_project_packed_group(const MetalVector& input, const MetalVector& weight,
                             std::span<const MetalMatrix* const> matrices, float epsilon = 1e-6f,
                             MetalNormProjectionActivity* activity = nullptr);
    /** @brief 将已验收的RMS均值证书及原精确回退嵌入同一输入投影组，不增加提交或主机等待。
     * @param input 同上下文F32输入。 @param weight 等长普通增益。 @param matrices 有序packed矩阵。
     * @param epsilon 正有限稳定项。 @param activity SDK终态后按原顺序确认的成功前缀。
     * @return 完整拥有型出口；证书无法证明时在当前命令内执行原精确RMS。
     * @details 保留原增益、舍入、量化、投影及首错顺序；最多额外占用64字节证书缓冲。
     * 超过4096项时在同一组内使用原RMS，不要求证书核。预算拒绝、隔离及所有权合同同旧入口。
     */
    Result<MetalNormProjectionOutput>
    rms_project_packed_group_certified(const MetalVector& input, const MetalVector& weight,
                                       std::span<const MetalMatrix* const> matrices, float epsilon = 1e-6f,
                                       MetalNormProjectionActivity* activity = nullptr);
    /** @brief 对常驻F32行执行RMSNorm，输入、增益和输出均保持在GPU。
     * @param input 本上下文非空向量。 @param weight 普通/中心化增益；nullptr 表示无增益。
     * @param options 稳定项、增益策略和张量归约数学。
     * @param diagnostics 可选四阶段及原始F64和诊断，只在成功时写入；默认不回传中间数值。
     * @return 独立输出；要求主机FE_TONEAREST。运算或输出非有限时隔离上下文。
     * @note F64平方和窄化到F32诊断可为无穷；只要实际均值与后续运算有限，该诊断溢出不算失败。
     * @note MSL的long/ulong是64位整数，不是double；F64归约表示软件模拟的数值语义，不是原生FP64指令。
     */
    Result<MetalVector> rms_norm(const MetalVector& input, const MetalVector* weight, tensor::RmsOptions options,
                                 MetalRmsDiagnostics* diagnostics = nullptr);
    /** @brief 显式并行证明顺序F64均值后执行原RMS收尾，不确定时在同命令回退旧精确核。
     * @param input 本上下文非空F32向量；超过4096项直接使用原f64_sum路径。
     * @param weight 普通/中心化增益；nullptr 表示无增益。
     * @param options 稳定项、增益策略及 f64_sum 归约。 @param certificate 可选区间证书，只在成功时写入。
     * @return 独立常驻输出；均值、后续舍入和错误合同保持，要求FE_TONEAREST。
     * @details 不改变默认rms_norm或其diagnostics。使用额外有界控制缓冲，域拒绝不增加主机等待；
     * 真实SDK失败保留原错误并隔离，不读取未知证书。新可选着色器缺失时显式拒绝该入口。
     */
    Result<MetalVector> rms_norm_certified(const MetalVector& input, const MetalVector* weight,
                                           tensor::RmsOptions options, MetalRmsCertificate* certificate = nullptr);
    /** @brief 常驻等长向量逐项加法或乘法，输入可为同一个只读句柄。
     * @param left 本上下文非空输入。 @param right 同形状、同上下文右输入。
     * @param operation 显式二元运算。 @return 独立常驻输出，仅同步读取4字节状态。
     * @details 整数模拟F32最近偶数运算，包含非正规数和有符号零；要求FE_TONEAREST配置。
     * 参数、能力及预算拒绝保持健康；提交后非有限输出或设备错误隔离上下文，归还新输出预算。
     */
    Result<MetalVector> binary(const MetalVector& left, const MetalVector& right, tensor::BinaryOp operation);
    /** @brief 常驻向量乘有限标量，供有序MoE专家加权使用，不融合相邻加法。
     * @param input 本上下文非空F32。 @param factor 有限F32因子。
     * @return 独立常驻输出；所有权、预算、舍入及故障语义同binary。
     */
    Result<MetalVector> scale(const MetalVector& input, float factor);
    /** @brief 常驻稳定SiLU，计算x乘以稳定sigmoid(x)，全程不下载输入或激活输出。
     * @param input 本上下文非空有限F32向量。
     * @return 独立常驻输出；只同步回读4字节状态。
     * @details 使用exp(-abs(x))及分符号公式；GPU指数具有独立数值身份。
     * 加/除/乘采用整数IEEE最近偶数运算，保留次正规数和有符号零；不使用原生FP64。
     * 参数/能力/预算拒绝保持健康，提交后设备或非有限结果错误隔离上下文。
     */
    Result<MetalVector> silu_stable(const MetalVector& input);
    /** @brief 查询稳定SiLU数学身份，不检查上下文健康。 @return 支持时固定身份，否则空视图。 */
    [[nodiscard]]
    std::string_view stable_silu_math_profile() const noexcept;
    /** @brief 常驻等长向量执行一次融合F32乘加，保留次正规数、有符号零和精确抵消。
     * @param left 乘数。 @param right 被乘数。 @param addend 加数；三者均须属于本上下文。
     * @return 独立输出，仅回读4字节状态；要求最近偶数舍入配置。
     * @details 先以整数保留完整乘积，再统一舍入，不等价于先乘后加，不使用原生FP64。
     * 参数/预算/能力拒绝保持健康；提交后非有限结果或设备错误隔离上下文。
     */
    Result<MetalVector>
    fused_multiply_add(const MetalVector& left, const MetalVector& right, const MetalVector& addend);
    /** @brief 先GPU舍入三输入到F16，再做一次F16融合乘加，返回其精确F32表示。
     * @param left 乘数F32向量。 @param right 被乘数F32向量。 @param addend 加数F32向量。
     * @return 独立常驻F32输出，只回读4字节状态；三输入须同属本上下文且等长。
     * @details 有符号零/次正规和舍入顺序明确，不经F32 FMA后二次舍入，不使用原生FP64。
     * 参数、能力、预算及非最近偶数拒绝保持健康；转换/结果溢出或设备失败在提交后隔离上下文。
     */
    Result<MetalVector>
    half_fused_multiply_add(const MetalVector& left, const MetalVector& right, const MetalVector& addend);
    /** @brief 查询F16 FMA离线能力，不检查健康。 @return 是否具备所需入口。 */
    [[nodiscard]]
    bool has_half_fma_kernel() const noexcept;
    /** @brief 查询单次舍入F16融合规则。 @return 支持时固定身份，其他情况为空。 */
    [[nodiscard]]
    std::string_view half_fma_math_profile() const noexcept;

    /** @brief 常驻行矩阵与向量执行固定ARM F16点积，输出保留在GPU。
     * @param matrix 行主序F32矩阵，长度必须为rows乘vector长度。 @param vector 本上下文非空F32向量。
     * @param rows 正输出行数。 @return 独立常驻F32向量，只回读4字节状态。
     * @details 输入各自舍入F16；32路F16融合累加及半精度归约后按固定F32树收尾，余数用F64相加。
     * 不使用GPU原生FP64。参数、能力、预算及舍入拒绝保持健康；提交后数值失败隔离上下文。
     */
    Result<MetalVector> half_dot_rows(const MetalVector& matrix, const MetalVector& vector, uint64_t rows);
    /** @brief 查询F16点积离线能力。 @return 是否存在固定入口，不检查健康。 */
    [[nodiscard]]
    bool has_half_dot_kernel() const noexcept;
    /** @brief 查询F16点积规则。 @return 支持时固定身份，否则空。 */
    [[nodiscard]]
    std::string_view half_dot_math_profile() const noexcept;

    /** @brief 通过显式 F32 相位表执行半区配对 RoPE，保留未旋转尾部。
     * @param input 同上下文 F32 输入。 @param phases 每位置依次存余弦和正弦半区。
     * @param head_dim 头宽。 @param rotary 旋转宽。 @param position 相位表位置。
     * @param products 分步乘加或 ARM 单独乘法后 FMA。 @return 独立常驻输出。
     */
    Result<MetalVector> rope_table(const MetalVector& input, const MetalVector& phases, uint64_t head_dim,
                                   uint64_t rotary, uint64_t position, tensor::RotaryProducts products);
    /** @brief 查询独立ARM RoPE离线入口。 @return 是否存在。 */
    [[nodiscard]]
    bool has_arm_rope_kernel() const noexcept;
    /** @brief 查询乘法后FMA数学身份，不包含主机相位生成。 @return 不支持时为空。 */
    [[nodiscard]]
    std::string_view arm_rope_math_profile() const noexcept;
    /** @brief 常驻权重、F32向量、KV/pending存储与数学表的逻辑缓冲区字节数，不含一次调用的临时工作区。
     * @return 被移动对象为零；既有仅权重后端不创建常驻向量，统计保持原有含义。 */
    [[nodiscard]]
    uint64_t resident_bytes() const noexcept;
    /** @brief 查询是否被移动或已因提交后错误失效。 @return 失败标记。 */
    [[nodiscard]]
    bool failed() const noexcept;
    /** @brief 实际设备名称。 @return 在执行器引用存活期间有效的UTF8视图；被移动对象为空。 */
    [[nodiscard]]
    std::string_view device_name() const noexcept;
    /** @brief Maximum allocation size for one Metal buffer. */
    [[nodiscard]]
    uint64_t max_graph_buffer_bytes() const noexcept;
    /** @brief Number of GPU cores published by the selected device, or zero if unavailable. */
    [[nodiscard]]
    uint32_t gpu_core_count() const noexcept;
    /** @brief Highest Apple GPU family supported by the selected device, or zero. */
    [[nodiscard]]
    uint32_t apple_gpu_family() const noexcept;
    /** @brief Maximum route rows per tile for grouped affine expert kernels on this GPU. */
    [[nodiscard]]
    uint32_t max_adaptive_expert_rows() const noexcept;
    /** @brief 离线库是否包含packed量化ABI入口；不编译管线或提交GPU工作。
     * @return 库能力，不表示上下文健康；被移动对象为false。 */
    [[nodiscard]]
    bool has_packed_kernel() const noexcept;
    /** @brief 离线库是否含修正尺度及累计非正规数的整数IEEE v2入口。 @return 能力标志，不查询健康。 */
    [[nodiscard]]
    bool has_packed_ieee_kernel() const noexcept;
    /** @brief 离线库是否含GPU激活量化入口。 @return 库能力，被移动对象为false。 */
    [[nodiscard]]
    bool has_gpu_activation_kernel() const noexcept;
    /** @brief 空健康上下文显式启用块内SIMD量化，预编译新管线后才改变配置。
     * @return 缺入口／几何或原SDK创建错误，不提交GPU；不兼容融合守卫模式。
     * @note 工作区预留及空闲缓存不算活跃数据；仍持有向量、权重等资源时拒绝切换。 */
    Result<void> enable_activation_simd();
    /** @brief 查询显式SIMD量化配置，失败上下文也保留身份。 @return 是否启用。 */
    [[nodiscard]]
    bool activation_simd_enabled() const noexcept;
    /** @brief 查询可选量化入口能力，不检查执行器健康。 @return 新入口是否存在。 */
    [[nodiscard]]
    bool has_activation_simd_kernel() const noexcept;
    /** @brief 离线库是否含常驻RMS入口；不表示上下文健康。 @return 被移动对象返回false。 */
    [[nodiscard]]
    bool has_rms_kernel() const noexcept;
    /** @brief 离线库是否含显式并行RMS证书入口；不代表PSO创建已成功。 @return 入口存在标志。 */
    [[nodiscard]]
    bool has_certified_rms_kernel() const noexcept;
    /** @brief 离线库是否含常驻逐项入口，不表示上下文健康。 @return 被移动对象返回false。 */
    [[nodiscard]]
    bool has_pointwise_kernel() const noexcept;
    /** @brief 离线库是否含分步F32半区RoPE入口；不表示上下文健康。 @return 能力标志。 */
    [[nodiscard]]
    bool has_rope_kernel() const noexcept;
    /** @brief 离线库是否含F32/BF16嵌入行读取入口；不表示上下文健康。 @return 能力标志。 */
    [[nodiscard]]
    bool has_embedding_kernel() const noexcept;
    /** @brief 离线库是否含Q8_0嵌入行解码入口；不查询健康状态。 @return 能力标志。 */
    [[nodiscard]]
    bool has_q8_embedding_kernel() const noexcept;
    /** @brief 离线库是否含严格F32融合乘加入口；不表示上下文健康。 @return 能力标志。 */
    [[nodiscard]]
    bool has_fma_kernel() const noexcept;
    /** @brief 离线库是否含严格IEEE ARM16路浮点投影入口；不表示上下文健康。 @return 能力标志。 */
    [[nodiscard]]
    bool has_matvec16_kernel() const noexcept;
    /** @brief 离线库是否含独立稳定SiLU入口；不表示上下文健康。 @return 能力标志。 */
    [[nodiscard]]
    bool has_stable_silu_kernel() const noexcept;
    /** @brief GPU 单行 softmax 与 Top-K，概率和权重常驻，仅回读编号及状态。
     * @param logits 本上下文 1 至 256 项有限 F32 分数。
     * @param routing Top-K、权重策略及稳定 F32 或 Qwen ARM 路由精度。
     * @return 常驻概率、权重及编号。参数和预算拒绝保持健康，提交后失败隔离上下文。
     */
    Result<MetalRouting> route(const MetalVector& logits, tensor::Routing routing);
    /** @brief GPU 单行路由并验证编号，将 U32 结果保留在设备。
     * @param logits 本上下文的有限分数。 @param routing 与 route 相同的数学规则。
     * @return 常驻概率、权重和索引。仅回读失败状态。
     */
    Result<MetalDeviceRouting> route_device(const MetalVector& logits, tensor::Routing routing);
    /** @brief 离线库是否含稳定路由和编号验证入口。 @return 能力标志。 */
    [[nodiscard]]
    bool has_device_routing_kernel() const noexcept;
    /** @brief 显式诊断下载专家编号，不用于普通设备MoE的调度。
     * @param indices 同上下文、已验证的设备路由。 @return 原选中顺序的U32编号。
     */
    Result<std::vector<uint32_t>> download(const MetalExpertIndices& indices);
    /** @brief 由设备索引选择一个专家的连续packed行，算术与原投影一致。
     * @param matrix 全专家展平权重。 @param input 同上下文F32输入。
     * @param indices 同上下文已验证路由。 @param selected 选中列表下标。
     * @param rows_per_expert 每个专家的输出行数，矩阵须恰好含全部专家。
     * @return 独立常驻出口；任何坏ID在权重寻址前拒绝，提交后异常隔离上下文。
     */
    Result<MetalVector>
    project_packed_expert_gpu(const MetalMatrix& matrix, const MetalVector& input, const MetalExpertIndices& indices,
                              uint32_t selected, uint32_t rows_per_expert);
    /** @brief 用设备编号选择F32/BF16专家，重用原ARM16或64路投影算术，不下载编号。
     * @param matrix 全专家连续行主序权重。 @param input 同上下文F32输入。
     * @param indices 同上下文已验证路由。 @param selected 所选列表下标。
     * @param rows_per_expert 单专家输出行数，全部行须恰好覆盖路由专家数。
     * @param order 与project相同的四种ARM归约；矩阵阈值按单专家逻辑行数计算。
     * @return 独立常驻出口；坏编号在权重寻址前拒绝，提交后错误隔离上下文。 */
    Result<MetalVector>
    project_expert_gpu(const MetalMatrix& matrix, const MetalVector& input, const MetalExpertIndices& indices,
                       uint32_t selected, uint32_t rows_per_expert,
                       tensor::ProjectionOrder order = tensor::ProjectionOrder::arm_matrix_fma64);
    /** @brief 是否含指定归约的浮点间接专家入口，不依赖packed或其他归约入口。
     * @param order ARM16或三种ARM64配置。 @return 对空对象或不支持的配置返回false。 */
    [[nodiscard]]
    bool has_floating_expert_kernel(
        tensor::ProjectionOrder order = tensor::ProjectionOrder::arm_matrix_fma64) const noexcept;
    /** @brief 当前离线库是否含设备索引验证及间接packed投影。 @return 能力标志，不代表健康。 */
    [[nodiscard]]
    bool has_device_expert_kernels() const noexcept;
    /** @brief 离线库是否含Qwen专用路由入口；不查询健康状态。 @return 能力标志。 */
    [[nodiscard]]
    bool has_qwen_routing_kernel() const noexcept;
    /** @brief 查询Qwen专用路由数学身份，无入口时为空。 @return 固定身份或空串。 */
    [[nodiscard]]
    std::string_view qwen_routing_math_profile() const noexcept;
    /** @brief 执行完整常驻MoE块：ARM16路由投影、Qwen路由、所选packed专家、共享专家及顺序聚合。
     * @param input 同一上下文的[hidden]常驻F32归一化输入。 @param weights 同一上下文的八份已上传权重。
     * @param shape 明确块形状；各packed矩阵的列宽须满足其格式的块宽。 @param observer 可选同步阶段诊断。
     * @param activity 可空的同步累计器；即使失败也累加已完成投影及诊断下载，不在入口清零。
     * @return 全块成功后发布的独立常驻输出、专家编号及实际调用计数；没有隐式状态提交。
     * @details 普通执行不下载F32，只读取路由编号和算子状态；以GPU填充的+0启动选中顺序的乘后加。
     * 所有算子均同步等待。输入/权重不被覆盖；映射身份与模型预算由上层适配器负责。
     * @note 首条命令前检查全部权重形状/上下文及库能力；不回退CPU。
     * 诊断异常不发布块输出；设备/数值故障按底层算子隔离上下文。本块不代表整模型GPU路径已接通。 */
    Result<MetalQwenMoeOutput>
    qwen_moe_block(const MetalVector& input, const MetalQwenMoeParameters& weights, MetalQwenMoeShape shape = {},
                   const MetalQwenMoeObserver& observer = {}, MetalQwenMoeActivity* activity = nullptr);
    /** @brief 普通Qwen MoE使用设备索引选择权重行，不回读专家编号；保持原顺序乘后加。
     * @param input 同上下文F32输入。 @param weights 八份完整设备权重。
     * @param shape 固定或组件形状。 @param activity 可选已完成投影累计器。
     * @return 常驻出口及设备专家索引，不提供隐式观察器或诊断下载。
     */
    Result<MetalDeviceQwenMoeOutput>
    qwen_moe_block_device(const MetalVector& input, const MetalQwenMoeParameters& weights, MetalQwenMoeShape shape = {},
                          MetalQwenMoeActivity* activity = nullptr);
    /** @brief 将注意力残差、证书RMS、完整MoE及输出残差合成一次同步提交；旧入口保持。
     * @param input 原层输入，不覆盖。 @param attention 注意力或GDN输出，同宽同上下文。
     * @param gain 普通RMS增益，同宽同上下文。 @param weights 完整八份MoE设备权重。
     * @param shape 块形状，hidden不超过4096且selected不超过16。 @param epsilon 正有限稳定项。
     * @param activity 可选累计器，错误返回时仅累计已确认的成功前缀。
     * @return 全组成功后的独立常驻最终残差及专家编号；不回读F32或隐式提交模型状态。
     * @note 必须具有完整图和RMS证书能力，不与前序守卫融合共用；预算拒绝不提交。
     * 设备首错阻止后续计算，SDK错误优先；仅原Q8明确输入拒绝可保持执行器健康。
     */
    Result<MetalDeviceQwenMoeOutput>
    qwen_ffn_group(const MetalVector& input, const MetalVector& attention, const MetalVector& gain,
                   const MetalQwenMoeParameters& weights, MetalQwenMoeShape shape = {}, float epsilon = 1e-6f,
                   MetalQwenFfnActivity* activity = nullptr);
    /** @brief 查询FFN组所需MoE、设备索引、图守卫及RMS证书入口；不查询健康。 @return 能力是否齐全。 */
    [[nodiscard]]
    bool has_qwen_ffn_group_kernels() const noexcept;
    /** @brief 离线库是否具有完整Qwen MoE所需的算子集合；不查询健康。 @return 能力标志。 */
    [[nodiscard]]
    bool has_qwen_moe_kernels() const noexcept;
    /** @brief 仅在空健康上下文显式启用实验性Qwen前序守卫融合；旧默认不变。
     * @return 预编译全部新入口成功才启用；缺少能力或SDK错误不提交GPU计算。
     * @note 同一检查点的连续派发仍保留旧间接守卫，不改变完整状态OR及原有数学。
     */
    Result<void> enable_qwen_fused_graph_guards();
    /** @brief 查询显式执行配置，失败上下文也保留配置身份。 @return 是否启用。 */
    [[nodiscard]]
    bool qwen_fused_graph_guards_enabled() const noexcept;
    /** @brief 查询Qwen完整MoE块数学身份，无算子能力时为空。 @return 固定身份或空串。 */
    [[nodiscard]]
    std::string_view qwen_moe_math_profile() const noexcept;
    /** @brief 用常驻路由权重的一项缩放专家输出，无权重下载或重传。
     * @param input 本上下文有限F32专家输出。 @param weights 本上下文1至256项权重，各项在[0,1]。
     * @param index 要读取的权重索引。 @return 独立常驻向量或错误。
     * @note 采用整数IEEE F32乘法，保留次正规数；提交后非有限值/非法权重使上下文隔离。
     */
    Result<MetalVector> scale_by_weight(const MetalVector& input, const MetalVector& weights, uint32_t index);
    /** @brief 离线库是否同时含路由和常驻权重缩放入口；不查询健康状态。 @return 能力标志。 */
    [[nodiscard]]
    bool has_routing_kernel() const noexcept;
    /** @brief 查询独立路由数学身份；无能力时为空。 @return 固定身份或空串。 */
    [[nodiscard]]
    std::string_view routing_math_profile() const noexcept;
};
} // namespace engine::gpu
