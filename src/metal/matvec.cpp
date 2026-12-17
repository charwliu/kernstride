/**
 * @file
 * @brief 通用同步Metal投影、常驻权重所有权、缓冲区预算与提交后故障隔离。
 */

#include <Foundation/Foundation.hpp>
#include <IOKit/IOKitLib.h>
#include <Metal/Metal.hpp>
#include <dispatch/dispatch.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <format>
#include <future>
#include <map>
#include <mutex>
#include <sys/resource.h>
#include <type_traits>
#include <unistd.h>

#include "../runtime/tensor_projection_internal.hpp"
#include "../runtime/tensor_routing_internal.hpp"

#include "command_completion.hpp"
#include "floating_expert_layout.hpp"
#include "graph_residency_internal.hpp"
#include "kernstride/activation_quant.hpp"
#include "kernstride/json.hpp"
#include "kernstride/metal_matvec.hpp"
#include "library_identity_internal.hpp"
#include "sdk_command_completion.hpp"
#include "sdk_creation.hpp"
#include "sdk_diagnostics.hpp"
#include "submission_isolation.hpp"
#include "tensor_dispatch_internal.hpp"

namespace engine::gpu {
namespace {
    constexpr std::array floating_expert_names{"matvec64_expert_msl400_v1",
                                               "matvec16_expert_ieee_msl400_v1"}; ///< 独立浮点间接入口。
    /** @brief 固定32字节逐项ABI；所有数值均按原始位传递。 */
    struct PointwiseParams {
        uint32_t count;       ///< 向量长度。
        uint32_t operation;   ///< 零加法、一乘法、二缩放。
        uint32_t scalar;      ///< F32标量原始位。
        uint32_t reserved[5]; ///< 固定零。
    };
    static_assert(sizeof(PointwiseParams) == 32 && offsetof(PointwiseParams, scalar) == 8);
    /** @brief 固定32字节交错Q/G拆分参数；count为每个输出的元素数。 */
    /** @brief 固定32字节半区RoPE参数，索引均为已校验的元素数。 */
    struct RotaryParams {
        uint32_t count;       ///< 输入元素数。
        uint32_t head_dim;    ///< 每头宽度。
        uint32_t rotary;      ///< 旋转宽度。
        uint32_t offset;      ///< 相位表行首。
        uint32_t reserved[4]; ///< 固定零。
    };
    static_assert(sizeof(RotaryParams) == 32 && offsetof(RotaryParams, offset) == 12);
    /** @brief 固定32字节嵌入ABI；行号/列数均经主机范围验证。 */
    struct EmbeddingParams {
        uint32_t columns;     ///< 输出元素数。
        uint32_t row;         ///< 零基行号。
        uint32_t storage;     ///< 零F32，一BF16。
        uint32_t reserved[5]; ///< 固定零。
    };
    static_assert(sizeof(EmbeddingParams) == 32 && offsetof(EmbeddingParams, storage) == 8);
    /** @brief 固定32字节贪心选择ABI。 */
    struct ArgmaxParams {
        uint32_t count;       ///< 原始非空向量长度。
        uint32_t reserved[7]; ///< 固定零。
    };
    static_assert(sizeof(ArgmaxParams) == 32);
    /** @brief 固定32字节融合乘加ABI。 */
    struct FusedParams {
        uint32_t count;       ///< 输出元素数。
        uint32_t reserved[7]; ///< 固定零。
    };
    static_assert(sizeof(FusedParams) == 32);
    /** @brief 固定32字节F16行点积ABI。 */
    struct HalfDotParams {
        uint32_t rows;        ///< 输出行数。
        uint32_t columns;     ///< 每行及向量宽度。
        uint32_t reserved[6]; ///< 固定零。
    };
    static_assert(sizeof(HalfDotParams) == 32);
    /** @brief 固定32字节稳定SiLU ABI。 */
    struct SiluParams {
        uint32_t count;       ///< 输出元素数。
        uint32_t reserved[7]; ///< 固定零。
    };
    static_assert(sizeof(SiluParams) == 32);
    /** @brief 固定32字节路由/设备权重缩放ABI。 */
    struct RoutingParams {
        uint32_t count;       ///< 专家数或输入宽度。
        uint32_t selected;    ///< top-k或权重宽度。
        uint32_t policy;      ///< 权重策略或选中权重索引。
        uint32_t reserved[5]; ///< 固定零。
    };
    static_assert(sizeof(RoutingParams) == 32);
    /** @brief 固定32字节参考激活参数。 */
    struct ReferenceActivationParams {
        uint32_t count;       ///< 元素数。
        uint32_t operation;   ///< 明确操作。
        uint32_t reserved[6]; ///< 固定零。
    };
    static_assert(sizeof(ReferenceActivationParams) == 32);
    /** @brief 路由及设备权重缩放管线名称。 */
    constexpr std::array routing_names{"engine_routing_f32_msl400_v1", "engine_routing_scale_f32_msl400_v1"};
    /** @brief 固定32字节注意力ABI。 */
    struct AttentionParams {
        uint32_t query_heads; ///< 查询头数。
        uint32_t kv_heads;    ///< KV头数。
        uint32_t position;    ///< 当前尚未提交的位置。
        uint32_t reserved[5]; ///< 固定零。
    };
    static_assert(sizeof(AttentionParams) == 32);
    /** @brief 离线注意力管线顺序为QK、softmax、PV。 */
    constexpr std::array attention_names{"engine_attention_qk128_msl400_v1",
                                         "engine_attention_softmax128_msl400_v1",
                                         "engine_attention_pv128_msl400_v1"};
    static_assert(sizeof(MetalRmsDiagnostics) == 24 && offsetof(MetalRmsDiagnostics, root) == 8 &&
                  offsetof(MetalRmsDiagnostics, square_sum_f64_bits) == 16);
    static_assert(sizeof(cpu::ActivationQ8_0) == 34 && offsetof(cpu::ActivationQ8_0, codes) == 2);
    static_assert(sizeof(cpu::ActivationQ8_K) == 292 && offsetof(cpu::ActivationQ8_K, codes) == 4 &&
                  offsetof(cpu::ActivationQ8_K, sums) == 260);
    static_assert(std::endian::native == std::endian::little);
    /** @brief 核对已等待命令及SDK函数日志，原生失败保留其状态和错误。
     * @param command 生命周期仍有效的非空命令。 @param operation 不含末尾冒号的操作名称。
     * @throws Failure 原生命令失败或存在函数日志时为io；提交隔离策略保持。 */
    void require_completed_command(MTL::CommandBuffer* command, std::string_view operation) {
        detail::require_sdk_completed_command(command, operation, detail::sdk_diagnostic);
    }
    void submit_and_wait(MTL::CommandBuffer* command, bool& submitted, std::string_view operation) {
        submitted = true;
        command->commit();
        command->waitUntilCompleted();
        require_completed_command(command, operation);
    }

    void submit_and_check_status(MTL::CommandBuffer* command, MTL::Buffer* status, bool& submitted,
                                 std::string_view operation, std::string_view message) {
        submit_and_wait(command, submitted, operation);
        require(*static_cast<uint32_t*>(status->contents()) == 0, ErrorCode::numerical, message);
    }

    /** @brief SDK已返回空管线时报告执行错误；成功不构造错误说明。
     * @param pipeline SDK实际结果。 @param error 可空底层错误。 @param operation 原操作名称。
     * @throws Failure 创建失败为io，明确线程组限制仍由调用方报告unsupported。 */
    void require_created_pipeline(MTL::ComputePipelineState* pipeline, NS::Error* error, std::string_view operation) {
        detail::require_sdk_creation(pipeline,
                                     [&] { return std::format("{}: {}", operation, detail::sdk_diagnostic(error)); });
    }
    /** @brief 创建池内字符串。 @param text 零终止UTF8。 @return SDK字符串。 */
    NS::String* string(const char* text) {
        return NS::String::string(text, NS::UTF8StringEncoding);
    }
} // namespace
namespace detail {
    namespace {
        std::atomic<uint64_t> graph_generation{1}; ///< 实际上下文代际；原计划持有旧上下文，不复用地址作身份。
    } // namespace
    /** @brief 由执行器与其所有权重共享的串行状态。 */
    struct MetalContext {
        std::map<std::string, NS::SharedPtr<MTL::ComputePipelineState>> warmed;
        uint64_t graph_device_generation = graph_generation.fetch_add(1, std::memory_order_relaxed); ///< 非零图代际。
        /** @brief 空闲对象与已知精确长度，查找时不反复调用SDK length方法。 */
        struct CachedBuffer {
            NS::SharedPtr<MTL::Buffer> value; ///< 已过终态且无活跃引擎所有者。
            uint64_t bytes = 0;               ///< 原始资源长度。
        };
        static constexpr size_t workspace_cache_slots = 512; ///< 与vector实际capacity无关的固定对象上限。
        std::vector<CachedBuffer> workspace_cache;           ///< 有界空闲缓冲，不持有上下文自身。
        uint64_t workspace_cache_limit = 0;                  ///< 创建时预扣的最大空闲字节数。
        uint64_t workspace_cached_bytes = 0;                 ///< 实际空闲对象字节数，不冒称物理页峰值。
        /** @brief 丢弃所有空闲缓冲；逻辑预留仍保留到上下文销毁。 */
        void clear_workspace_cache() noexcept {
            workspace_cache.clear();
            workspace_cached_bytes = 0;
        }
        /** @brief 接受已无引擎所有者且已过真实终态的缓冲；缓存失败不能覆盖原错误。
         * @param value 允许丢弃的独占归还引用。
         */
        void cache_buffer(NS::SharedPtr<MTL::Buffer> value) noexcept {
            if (!value || failed || !workspace_cache_limit || workspace_cache.size() >= workspace_cache_slots) {
                return;
            }
            const auto bytes = value->length();
            if (bytes > workspace_cache_limit - workspace_cached_bytes) {
                return;
            }
            try {
                workspace_cache.push_back({std::move(value), bytes});
                workspace_cached_bytes += bytes;
            }
            catch (...) {
                // 可选复用不改变原API结果，也不在析构中发布第二个错误。
            }
        }
        /** @brief 归还已同步完成的独占向量缓冲。
         * @param value 所有者实际持有的缓冲。
         */
        void release_buffer(NS::SharedPtr<MTL::Buffer>& value) noexcept {
            if (!value || !workspace_cache_limit) {
                value.reset();
                return;
            }
            if (failed) {
                clear_workspace_cache();
                value.reset();
                return;
            }
            cache_buffer(std::move(value));
        }
        NS::SharedPtr<MTL::Device> device;                          ///< 统一内存设备。
        NS::SharedPtr<MTL::CommandQueue> queue;                     ///< 唯一队列。
        unsigned graph_in_flight = 0;                               ///< 异步图票据独占输入、状态和arena，直到wait。
        std::shared_ptr<GraphResidency> graph_residency;            ///< 图之间保持资源驻留，不加入命令队列。
        NS::SharedPtr<MTL::ComputePipelineState> pipeline;          ///< 固定MSL4管线。
        NS::SharedPtr<MTL::ComputePipelineState> matvec16_pipeline; ///< 严格IEEE ARM16路投影。
        std::array<NS::SharedPtr<MTL::ComputePipelineState>, 2>
            matvec16_native_pipelines;                           ///< 原生SIMD行及独立精确回退。
        bool matvec16_native_checked = false;                    ///< 已探测可选成对入口；SDK创建失败不伪装为缺失。
        NS::SharedPtr<MTL::ComputePipelineState> mxfp8_pipeline; ///< 固定独立尺度MXFP8投影。
        NS::SharedPtr<MTL::ComputePipelineState> mxfp8_native_pipeline;    ///< 正常数快速投影，状态2须精确重放。
        NS::SharedPtr<MTL::ComputePipelineState> mxfp8_embedding_pipeline; ///< MXFP8逐行完整解码。
        NS::SharedPtr<MTL::ComputePipelineState> bf16_inplace_pipeline;    ///< 单数据参数的原地BF16回写。
        NS::SharedPtr<MTL::ComputePipelineState> bf16_tile_pipeline;       ///< 多个输入共读 BF16 权重的管线。
        NS::SharedPtr<MTL::ComputePipelineState> bf16_round_pipeline;      ///< BF16阶段回写。
        bool mxfp8_embedding_available = false;                            ///< 离线库含MXFP8嵌入。
        bool bf16_inplace_available = false;                               ///< 离线库包含原地BF16入口。
        bool bf16_round_available = false;                                 ///< 离线库含BF16阶段回写。
        bool mxfp8_available = false;                                      ///< 离线库含明确MXFP8入口。
        bool mxfp8_native_available = false;                               ///< 离线库可选精确域原生入口。
        bool matvec16_available = false;                                   ///< 离线库含16路投影入口。
        NS::SharedPtr<MTL::Library> library;                               ///< 保留离线库供量化管线延迟创建。
        NS::SharedPtr<MTL::ComputePipelineState> quantized_pipeline;       ///< 延迟创建的packed量化管线。
        uint32_t quantized_threads = 64; ///< 所选packed管线的实际线程组尺寸，旧库保持64。
        std::array<NS::SharedPtr<MTL::ComputePipelineState>, 4>
            packed_native_pipelines;                                  ///< 普通/专家各原生及精确回退。
        bool packed_native_checked = false;                           ///< 可选完整入口已探测；真实SDK失败不缓存为缺失。
        NS::SharedPtr<MTL::ComputePipelineState> activation_pipeline; ///< GPU临时激活量化管线。
        bool activation_simd_available = false;                       ///< 离线库含可选块内SIMD量化入口。
        bool activation_simd_enabled = false;                  ///< 显式选择两个SIMD协作两个块，失败后仍保留配置。
        NS::SharedPtr<MTL::ComputePipelineState> rms_pipeline; ///< 常驻RMS管线。
        NS::SharedPtr<MTL::ComputePipelineState> rms_certified_pipeline;           ///< 显式并行均值证书。
        NS::SharedPtr<MTL::ComputePipelineState> pointwise_pipeline;               ///< 常驻逐项运算管线。
        NS::SharedPtr<MTL::ComputePipelineState> rope_pipeline;                    ///< 分步F32半区RoPE管线。
        NS::SharedPtr<MTL::ComputePipelineState> embedding_pipeline;               ///< F32/BF16按位嵌入行读取。
        NS::SharedPtr<MTL::ComputePipelineState> q8_embedding_pipeline;            ///< Q8_0嵌入行精确解码。
        std::array<NS::SharedPtr<MTL::ComputePipelineState>, 2> argmax_pipelines;  ///< 分块及最终贪心归约。
        bool argmax_available = false;                                             ///< 离线库含完整贪心归约。
        NS::SharedPtr<MTL::ComputePipelineState> fma_pipeline;                     ///< 严格F32融合乘加。
        NS::SharedPtr<MTL::ComputePipelineState> half_fma_pipeline;                ///< 单次舍入F16融合乘加。
        NS::SharedPtr<MTL::ComputePipelineState> silu_pipeline;                    ///< 独立稳定SiLU。
        std::array<NS::SharedPtr<MTL::ComputePipelineState>, 2> routing_pipelines; ///< 路由和设备权重缩放。
        NS::SharedPtr<MTL::ComputePipelineState> qwen_routing_pipeline;            ///< Qwen ARM/LLVM23专用路由。
        uint32_t qwen_routing_threads = 1;                                   ///< 可选并行指数入口128线程，旧库仍为1。
        NS::SharedPtr<MTL::ComputePipelineState> expert_projection_pipeline; ///< 设备编号选择packed权重行。
        NS::SharedPtr<MTL::ComputePipelineState> expert_validation_pipeline; ///< 验证全部设备编号范围/唯一性。
        NS::SharedPtr<MTL::ComputePipelineState> expert_wave_pipeline;       ///< 守卫共享激活状态的gate/up波次。
        bool expert_wave_checked = false;                                    ///< 可选入口已探测；缺失时保持逐项兼容。
        std::array<NS::SharedPtr<MTL::ComputePipelineState>, 2> qwen_graph_pipelines; ///< 间接派发守卫与正零填充。
        bool qwen_graph_checked = false; ///< 可选整图入口已探测，不吞真实SDK创建错误。
        std::array<NS::SharedPtr<MTL::ComputePipelineState>, 13> qwen_fused_graph_pipelines; ///< 实验性前序融合管线。
        bool qwen_fused_graph = false; ///< 显式启用，旧默认及同检查点间接派发保持。
        NS::SharedPtr<MTL::ComputePipelineState> input_projection_guard_pipeline; ///< 显式RMS投影组的旧守卫管线。
        std::array<NS::SharedPtr<MTL::ComputePipelineState>, 2> floating_expert_pipelines; ///< 64路及ARM16间接投影。
        std::array<bool, 2> floating_expert_available{};                                   ///< 两种入口分别探测。
        bool device_experts_available = false;                                       ///< 离线库含两个设备索引入口。
        bool expert_indices_available = false;                                       ///< 编号验证不依赖packed投影。
        bool qwen_routing_available = false;                                         ///< 离线库含Qwen路由入口。
        std::array<NS::SharedPtr<MTL::ComputePipelineState>, 3> attention_pipelines; ///< QK、softmax及PV。
        std::string name;                                                            ///< 实际设备名。
        uint64_t budget = 0;                                                         ///< 缓冲区总预算。
        uint64_t resident = 0;                                                       ///< 常驻权重及向量的逻辑字节数。
        bool failed = false;                                                         ///< 提交后失败隔离标志。
        bool packed_available = false;                                               ///< 离线库含量化入口。
        bool packed_ieee_available = false;                         ///< 离线库含整数IEEE尺度/累计的v2入口。
        bool activation_available = false;                          ///< 离线库含GPU激活入口。
        bool rms_available = false;                                 ///< 离线库含常驻RMS入口。
        bool rms_certified_available = false;                       ///< 离线库含可选均值证书入口。
        bool qwen_graph_available = false;                          ///< 离线库含完整图所需的守卫和零填充入口。
        bool pointwise_available = false;                           ///< 离线库含常驻逐项入口。
        NS::SharedPtr<MTL::ComputePipelineState> arm_rope_pipeline; ///< ARM乘法后FMA旋转管线。
        bool arm_rope_available = false;                            ///< 离线库含ARM旋转入口。
        bool rope_available = false;                                ///< 离线库含分步F32半区RoPE入口。
        bool embedding_available = false;                           ///< 离线库含嵌入行入口。
        bool q8_embedding_available = false;                        ///< 离线库含Q8_0嵌入行入口。
        bool fma_available = false;                                 ///< 离线库含融合乘加入口。
        NS::SharedPtr<MTL::ComputePipelineState> half_dot_pipeline; ///< F16点积管线。
        std::array<NS::SharedPtr<MTL::ComputePipelineState>, 4> f16_attention_pipelines; ///< F16注意力四管线。
        bool f16_attention_available = false;                              ///< 四个F16注意力离线入口齐全。
        bool half_dot_available = false;                                   ///< 离线库含F16点积。
        bool half_fma_available = false;                                   ///< 离线库含F16融合乘加。
        bool attention_available = false;                                  ///< 离线库含全部注意力入口。
        bool routing_available = false;                                    ///< 离线库含路由及权重缩放入口。
        bool routing_scores_available = false;                             ///< 独立路由入口，不要求权重缩放。
        NS::SharedPtr<MTL::ComputePipelineState> delta_pipeline;           ///< 固定128维GDN递推管线。
        NS::SharedPtr<MTL::ComputePipelineState> conv_pipeline;            ///< 四抽头卷积管线。
        NS::SharedPtr<MTL::ComputePipelineState> gdn_norm_pipeline;        ///< Q/K归一化及V分离管线。
        NS::SharedPtr<MTL::ComputePipelineState> gdn_gates_pipeline;       ///< GDN门控/指数管线。
        NS::SharedPtr<MTL::ComputePipelineState> head_norm_pipeline;       ///< 逐头RMS广播增益管线。
        NS::SharedPtr<MTL::ComputePipelineState> head_norm256_pipeline;    ///< 完整注意力256维逐头RMS。
        NS::SharedPtr<MTL::ComputePipelineState> head_split_pipeline;      ///< 交错Q/G拆分。
        bool head_norm256_available = false;                               ///< 离线库含256维RMS。
        bool head_split_available = false;                                 ///< 离线库含Q/G拆分。
        bool head_norm_available = false;                                  ///< 离线库含逐头RMS核。
        NS::SharedPtr<MTL::ComputePipelineState> reference_pipeline;       ///< Q112/ARM激活。
        NS::SharedPtr<MTL::ComputePipelineState> reference_gates_pipeline; ///< ARM候选门控。
        bool reference_available = false;                                  ///< 离线库含参考激活。
        bool reference_gates_available = false;                            ///< 离线库含候选门控。
        bool gdn_gates_available = false;                                  ///< 离线库含门控/指数核。
        bool gdn_norm_available = false;                                   ///< 离线库含归一化核。
        bool conv_available = false;                                       ///< 离线库含四抽头卷积。
        bool delta_available = false;                                      ///< 离线库含递推入口。
        bool silu_available = false;                                       ///< 离线库含稳定SiLU入口。
        /** @brief 在自动释放池内释放设备对象；所有提交此前已经等待结束。 */
        ~MetalContext() {
            auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
            // Stop the heartbeat and release its SDK objects inside this
            // pool, before the queue/device and the pool itself are released.
            graph_residency.reset();
            clear_workspace_cache();
            resident -= workspace_cache_limit;
            pipeline.reset();
            expert_projection_pipeline.reset();
            expert_validation_pipeline.reset();
            for (auto& floating : floating_expert_pipelines) {
                floating.reset();
            }
            qwen_routing_pipeline.reset();
            expert_wave_pipeline.reset();
            for (auto& graph_pipeline : qwen_graph_pipelines) {
                graph_pipeline.reset();
            }
            for (auto& graph_pipeline : qwen_fused_graph_pipelines) {
                graph_pipeline.reset();
            }
            input_projection_guard_pipeline.reset();
            matvec16_pipeline.reset();
            for (auto& item : matvec16_native_pipelines) {
                item.reset();
            }
            mxfp8_pipeline.reset();
            mxfp8_native_pipeline.reset();
            mxfp8_embedding_pipeline.reset();
            bf16_inplace_pipeline.reset();
            bf16_round_pipeline.reset();
            quantized_pipeline.reset();
            for (auto& item : packed_native_pipelines) {
                item.reset();
            }
            activation_pipeline.reset();
            rms_pipeline.reset();
            rms_certified_pipeline.reset();
            pointwise_pipeline.reset();
            rope_pipeline.reset();
            arm_rope_pipeline.reset();
            embedding_pipeline.reset();
            q8_embedding_pipeline.reset();
            for (auto& item : argmax_pipelines) {
                item.reset();
            }
            fma_pipeline.reset();
            half_fma_pipeline.reset();
            half_dot_pipeline.reset();
            for (auto& item : f16_attention_pipelines) {
                item.reset();
            }
            silu_pipeline.reset();
            reference_pipeline.reset();
            reference_gates_pipeline.reset();
            delta_pipeline.reset();
            conv_pipeline.reset();
            gdn_norm_pipeline.reset();
            gdn_gates_pipeline.reset();
            head_norm_pipeline.reset();
            head_norm256_pipeline.reset();
            head_split_pipeline.reset();
            for (auto& rp : routing_pipelines) {
                rp.reset();
            }
            for (auto& ap : attention_pipelines) {
                ap.reset();
            }
            library.reset();
            queue.reset();
            device.reset();
        }
    };
} // namespace detail
/** @brief 持久权重及预算归还；上下文在权重释放前保持有效。 */
struct MetalMatrix::Impl {
    std::shared_ptr<detail::MetalContext> context; ///< 上传所属状态。
    NS::SharedPtr<MTL::Buffer> buffer;             ///< 独立副本或由文件映射支撑的权重缓冲区。
    std::shared_ptr<const MappedFile> mapping;     ///< 使用 NoCopy 时保持文件映射有效。
    uint64_t origin = 0;                           ///< 逻辑矩阵在缓冲区中的偏移量。
    uint64_t rows = 0;                             ///< 实际行数。
    uint64_t columns = 0;                          ///< 实际列数。
    uint64_t charge = 0;                           ///< 已计入的预算字节。
    DType type = DType::u8;                        ///< 实际浮点格式。
    /** @brief 先释放已完成使用的缓冲区，再归还逻辑预算。 */
    ~Impl() {
        auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        buffer.reset();
        if (context) {
            context->resident -= charge;
        }
    }
};
/** @brief 两份MXFP8持久缓冲区和共同预算归还；不借用映射文件。 */
struct MetalMxfp8Matrix::Impl {
    std::shared_ptr<detail::MetalContext> context; ///< 所属串行上下文。
    NS::SharedPtr<MTL::Buffer> packed;             ///< 每项一码的独立副本。
    NS::SharedPtr<MTL::Buffer> scales;             ///< 每32项一个尺度的独立副本。
    uint64_t rows = 0;                             ///< 实际行数。
    uint64_t columns = 0;                          ///< 逻辑列数。
    uint64_t charge = 0;                           ///< 两缓冲区已收取的总预算。

    /** @brief 释放已经完成使用的存储后归还预算。 */
    ~Impl() {
        auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        packed.reset();
        scales.reset();
        if (context) {
            context->resident -= charge;
        }
    }
};
/** @brief 常驻F32向量及预算归还；缓冲区在上下文释放前销毁。 */
struct MetalVector::Impl {
    std::shared_ptr<detail::MetalContext> context; ///< 所属串行状态。
    NS::SharedPtr<MTL::Buffer> buffer;             ///< 拥有的F32缓冲区。
    uint64_t count = 0;                            ///< F32元素数。
    uint64_t charge = 0;                           ///< 已计入的逻辑预算。

    /** @brief 所有提交均已等待完成后释放资源。 */
    ~Impl() {
        auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        if (context) {
            context->release_buffer(buffer);
            context->resident -= charge;
        } else {
            buffer.reset();
        }
    }
};

/** @brief 常驻U32专家编号与所属上下文的预算所有权。 */
struct MetalExpertIndices::Impl {
    std::shared_ptr<detail::MetalContext> context; ///< 原串行上下文。
    NS::SharedPtr<MTL::Buffer> buffer;             ///< GPU写入的索引，普通路径不读contents。
    uint32_t count = 0;                            ///< 列表长度。
    uint32_t experts = 0;                          ///< 原专家总数。
    uint64_t charge = 0;                           ///< 已计入逻辑预算的U32字节数。

    /** @brief 已无在途使用后先释放缓冲，再归还预算。 */
    ~Impl() {
        auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        buffer.reset();
        if (context) {
            context->resident -= charge;
        }
    }
};

namespace detail {
    namespace {
        /** @brief pending持有身份令牌，阻止缓存销毁/重建后的地址重用被误认。 */
        struct GdnIdentity {};
    } // namespace
} // namespace detail

/** @brief 独占设备状态及提交位置，不保留CPU历史。 */
struct MetalGdnCache::Impl {
    std::shared_ptr<detail::MetalContext> context; ///< 串行上下文。
    std::shared_ptr<detail::GdnIdentity> identity; ///< 跨reset不重用的身份。
    MetalVector convolution;                       ///< 通道、三项历史。
    MetalVector recurrent;                         ///< V头、值坐标、键坐标。
    uint32_t key_heads = 0;                        ///< Q/K头数。
    uint32_t value_heads = 0;                      ///< V头数。
    uint32_t capacity = 0;                         ///< 声明容量。
    uint32_t position = 0;                         ///< 已提交位置。
};

/** @brief 未提交新状态及其原缓存代际；只读共享身份不延长旧GPU状态寿命。 */
struct MetalGdnPending::Impl {
    std::shared_ptr<detail::MetalContext> context; ///< 原上下文。
    std::shared_ptr<detail::GdnIdentity> identity; ///< 原缓存身份。
    uint32_t position = 0;                         ///< prepare时的提交位置。
    MetalVector convolution;                       ///< 新卷积历史。
    MetalVector recurrent;                         ///< 新递推状态。
};

MetalGdnCache::MetalGdnCache() noexcept = default;

MetalGdnCache::MetalGdnCache(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {
}

MetalGdnCache::MetalGdnCache(MetalGdnCache&&) noexcept = default;

MetalGdnCache& MetalGdnCache::operator=(MetalGdnCache&&) noexcept = default;

MetalGdnCache::~MetalGdnCache() = default;

bool MetalGdnCache::valid() const noexcept {
    return static_cast<bool>(impl_);
}

uint32_t MetalGdnCache::size() const noexcept {
    return impl_ ? impl_->position : 0;
}

uint32_t MetalGdnCache::capacity() const noexcept {
    return impl_ ? impl_->capacity : 0;
}

MetalGdnPending::MetalGdnPending() noexcept = default;

MetalGdnPending::MetalGdnPending(MetalGdnPending&&) noexcept = default;

MetalGdnPending& MetalGdnPending::operator=(MetalGdnPending&&) noexcept = default;

MetalGdnPending::~MetalGdnPending() = default;

bool MetalGdnPending::ready() const noexcept {
    return static_cast<bool>(impl_);
}

const MetalVector& MetalGdnPending::output() const noexcept {
    return output_;
}

/** @brief 独占KV及其共享上下文；向量负责预算归还。 */
struct MetalAttentionCache::Impl {
    std::shared_ptr<detail::MetalContext> context; ///< 创建时的上下文。
    MetalVector keys;                              ///< 完整物理键槽。
    MetalVector values;                            ///< 完整物理值槽。
    uint32_t query_heads = 0;                      ///< 查询头数。
    uint32_t kv_heads = 0;                         ///< KV头数。
    uint32_t capacity = 0;                         ///< 最大词元数。
    uint32_t position = 0;                         ///< 成功提交词元数。
};

MetalAttentionCache::MetalAttentionCache() noexcept = default;

MetalAttentionCache::MetalAttentionCache(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {
}

MetalAttentionCache::MetalAttentionCache(MetalAttentionCache&& other) noexcept = default;

MetalAttentionCache& MetalAttentionCache::operator=(MetalAttentionCache&& other) noexcept = default;

MetalAttentionCache::~MetalAttentionCache() = default;

bool MetalAttentionCache::valid() const noexcept {
    return static_cast<bool>(impl_);
}

uint64_t MetalAttentionCache::size() const noexcept {
    return impl_ ? impl_->position : 0;
}

uint64_t MetalAttentionCache::capacity() const noexcept {
    return impl_ ? impl_->capacity : 0;
}

namespace {
    /**
     * @brief 在当前自动释放池内创建32线程位运算管线；不提交GPU。
     * @param state 串行上下文。 @param name 明确离线函数名。
     * @param simd32 是否额外要求32路硬件归约。 @return 已校验管线。
     */
    NS::SharedPtr<MTL::ComputePipelineState> bits_pipeline(detail::MetalContext& state, const char* name, bool simd32) {
        const auto function = NS::TransferPtr(state.library->newFunction(string(name)));
        require(static_cast<bool>(function), ErrorCode::unsupported, "Metal bit operation function missing");
        NS::Error* error = nullptr;
        auto pipeline = NS::TransferPtr(state.device->newComputePipelineState(function.get(), &error));
        require_created_pipeline(pipeline.get(), error, "Metal bit operation pipeline");
        require(pipeline->maxTotalThreadsPerThreadgroup() >= 32 &&
                    (!simd32 || pipeline->threadExecutionWidth() == 32) &&
                    pipeline->staticThreadgroupMemoryLength() <= state.device->maxThreadgroupMemoryLength(),
                ErrorCode::unsupported,
                "Metal bit operation threadgroup limits");
        return pipeline;
    }

    /**
     * @brief 按调用需要创建路由管线，失败时尚未提交。
     * @param state 串行上下文。
     * @param scores_only 是否只创建路由、不加载独立权重缩放。
     */
    void routing_pipelines(detail::MetalContext& state, bool scores_only = false) {
        require(scores_only ? state.routing_scores_available : state.routing_available,
                ErrorCode::unsupported,
                "MSL4 routing entrypoints missing");
        const auto count = scores_only ? size_t{1} : routing_names.size();
        for (size_t i = 0; i < count; ++i) {
            if (state.routing_pipelines[i]) {
                continue;
            }
            auto function = NS::TransferPtr(state.library->newFunction(string(routing_names[i])));
            require(static_cast<bool>(function), ErrorCode::unsupported, "MSL4 routing function missing");
            NS::Error* error = nullptr;
            auto pipeline = NS::TransferPtr(state.device->newComputePipelineState(function.get(), &error));
            require_created_pipeline(pipeline.get(), error, "Metal routing pipeline");
            require(pipeline->maxTotalThreadsPerThreadgroup() >= (i == 0 ? 1u : 64u) &&
                        pipeline->staticThreadgroupMemoryLength() <= state.device->maxThreadgroupMemoryLength(),
                    ErrorCode::unsupported,
                    "Metal routing threadgroup limits");
            state.routing_pipelines[i] = std::move(pipeline);
        }
    }

    /**
     * @brief 事务式创建贪心分块/合并管线，缺任一入口则提交前拒绝。
     * @param state 串行上下文。
     */
    void argmax_pipelines(detail::MetalContext& state) {
        require(state.argmax_available, ErrorCode::unsupported, "MSL4 argmax entrypoints missing");
        if (state.argmax_pipelines[0] && state.argmax_pipelines[1]) {
            return;
        }
        constexpr std::array names{"engine_argmax_tiles_f32_bits_msl400_v1", "engine_argmax_final_f32_bits_msl400_v1"};
        decltype(state.argmax_pipelines) pipelines;
        for (size_t i = 0; i < names.size(); ++i) {
            auto function = NS::TransferPtr(state.library->newFunction(string(names[i])));
            require(static_cast<bool>(function), ErrorCode::unsupported, "MSL4 argmax function missing");
            NS::Error* error = nullptr;
            auto pipeline = NS::TransferPtr(state.device->newComputePipelineState(function.get(), &error));
            require_created_pipeline(pipeline.get(), error, "Metal argmax pipeline");
            require(pipeline->maxTotalThreadsPerThreadgroup() >= (i ? 1u : 64u) &&
                        pipeline->staticThreadgroupMemoryLength() <= state.device->maxThreadgroupMemoryLength(),
                    ErrorCode::unsupported,
                    "Metal argmax threadgroup limits");
            pipelines[i] = std::move(pipeline);
        }
        state.argmax_pipelines = std::move(pipelines);
    }

    /**
     * @brief 延迟创建Q8_0嵌入行管线，旧库缺失时明确拒绝。
     * @param state 串行上下文。
     *
     */
    void q8_embedding_pipeline(detail::MetalContext& state) {
        require(state.q8_embedding_available, ErrorCode::unsupported, "MSL4 Q8 embedding entrypoint missing");
        if (state.q8_embedding_pipeline) {
            return;
        }
        const auto function =
            NS::TransferPtr(state.library->newFunction(string("engine_embedding_q8_0_ieee_msl400_v1")));
        require(static_cast<bool>(function), ErrorCode::unsupported, "MSL4 Q8 embedding function missing");
        NS::Error* error = nullptr;
        auto pipeline = NS::TransferPtr(state.device->newComputePipelineState(function.get(), &error));
        require_created_pipeline(pipeline.get(), error, "Metal Q8 embedding pipeline");
        require(pipeline->maxTotalThreadsPerThreadgroup() >= 64 &&
                    pipeline->staticThreadgroupMemoryLength() <= state.device->maxThreadgroupMemoryLength(),
                ErrorCode::unsupported,
                "Metal Q8 embedding threadgroup limits");
        state.q8_embedding_pipeline = std::move(pipeline);
    }

    /**
     * @brief 优先选择可选128线程指数路由，旧库或几何不匹配回退原单线程入口。
     * @param state 串行上下文；真实SDK管线创建nil仍报io，不吞错误或重试。
     */
    void qwen_routing_pipeline(detail::MetalContext& state) {
        require(state.qwen_routing_available, ErrorCode::unsupported, "MSL4 Qwen routing entrypoint missing");
        if (state.qwen_routing_pipeline) {
            return;
        }
        const auto parallel =
            NS::TransferPtr(state.library->newFunction(string("engine_qwen_routing_parallel128_arm_llvm23_msl400_v1")));
        if (parallel) {
            NS::Error* error = nullptr;
            auto pipeline = NS::TransferPtr(state.device->newComputePipelineState(parallel.get(), &error));
            require_created_pipeline(pipeline.get(), error, "Metal Qwen parallel128 routing pipeline");
            const auto width = pipeline->threadExecutionWidth();
            if (width > 0 && 128 % width == 0 && pipeline->maxTotalThreadsPerThreadgroup() >= 128 &&
                pipeline->staticThreadgroupMemoryLength() <= state.device->maxThreadgroupMemoryLength()) {
                state.qwen_routing_pipeline = std::move(pipeline);
                state.qwen_routing_threads = 128;
                return;
            }
        }
        const auto function =
            NS::TransferPtr(state.library->newFunction(string("engine_qwen_routing_arm_llvm23_msl400_v1")));
        require(static_cast<bool>(function), ErrorCode::unsupported, "MSL4 Qwen routing function missing");
        NS::Error* error = nullptr;
        auto pipeline = NS::TransferPtr(state.device->newComputePipelineState(function.get(), &error));
        require_created_pipeline(pipeline.get(), error, "Metal Qwen routing pipeline");
        require(pipeline->maxTotalThreadsPerThreadgroup() > 0 &&
                    pipeline->staticThreadgroupMemoryLength() <= state.device->maxThreadgroupMemoryLength(),
                ErrorCode::unsupported,
                "Metal Qwen routing threadgroup limits");
        state.qwen_routing_pipeline = std::move(pipeline);
    }

    /**
     * @brief 延迟创建ARM16路投影管线；旧库缺失时在提交前明确拒绝。
     * @param state 串行上下文。
     */
    void matvec16_pipeline(detail::MetalContext& state) {
        require(state.matvec16_available, ErrorCode::unsupported, "MSL4 ARM16 matvec entrypoint missing");
        if (state.matvec16_pipeline) {
            return;
        }
        const auto function = NS::TransferPtr(state.library->newFunction(string("engine_matvec16_ieee_msl400_v1")));
        require(static_cast<bool>(function), ErrorCode::unsupported, "MSL4 ARM16 matvec function missing");
        NS::Error* error = nullptr;
        auto pipeline = NS::TransferPtr(state.device->newComputePipelineState(function.get(), &error));
        require_created_pipeline(pipeline.get(), error, "Metal ARM16 matvec pipeline");
        require(pipeline->maxTotalThreadsPerThreadgroup() >= 64 &&
                    pipeline->staticThreadgroupMemoryLength() <= state.device->maxThreadgroupMemoryLength(),
                ErrorCode::unsupported,
                "Metal ARM16 matvec threadgroup limits");
        state.matvec16_pipeline = std::move(pipeline);
    }

    /**
     * @brief 探测原生ARM16及精确回退两入口；真实SDK拒绝原样返回，不缓存为兼容性缺失。
     * @param state 原串行上下文。
     * @return 是否可用完整32路管线对。
     */
    bool matvec16_native_pipelines(detail::MetalContext& state) {
        if (!state.matvec16_native_checked) {
            constexpr std::array names{"engine_matvec16_native32_msl400_v1",
                                       "engine_matvec16_exact_fallback32_msl400_v1"};
            decltype(state.matvec16_native_pipelines) pipelines;
            bool compatible = true;
            for (size_t i = 0; i < names.size(); ++i) {
                auto function = NS::TransferPtr(state.library->newFunction(string(names[i])));
                if (!function) {
                    compatible = false;
                    break;
                }
                NS::Error* error = nullptr;
                auto pipeline = NS::TransferPtr(state.device->newComputePipelineState(function.get(), &error));
                require_created_pipeline(pipeline.get(), error, "Metal ARM16 native/fallback pipeline");
                if (pipeline->threadExecutionWidth() != 32 || pipeline->maxTotalThreadsPerThreadgroup() < 32 ||
                    pipeline->staticThreadgroupMemoryLength() > state.device->maxThreadgroupMemoryLength()) {
                    compatible = false;
                    break;
                }
                pipelines[i] = std::move(pipeline);
            }
            if (compatible) {
                state.matvec16_native_pipelines = std::move(pipelines);
            }
            state.matvec16_native_checked = true;
        }
        return static_cast<bool>(state.matvec16_native_pipelines[0]);
    }

    /**
     * @brief 原命令内先原生行再独立精确行，域字只在设备内消费，不新增主机等待。
     * @param state 上下文。
     * @param command 原命令。
     * @param weight 权重。
     * @param input 输入。
     * @param output 出口。
     * @param status 原数值状态。
     * @param domain 独立逐行域。
     * @param params 原参数。
     */
    void encode_matvec16_native(detail::MetalContext& state, MTL::CommandBuffer* command, MTL::Buffer* weight,
                                MTL::Buffer* input, MTL::Buffer* output, MTL::Buffer* status, MTL::Buffer* domain,
                                const detail::DenseProjectionParameters& params) {
        for (size_t i = 0; i < 2; ++i) {
            auto* encoder = command->computeCommandEncoder();
            require(encoder, ErrorCode::resource_limit, "Metal native ARM16 encoder allocation");
            encoder->setComputePipelineState(state.matvec16_native_pipelines[i].get());
            encoder->setBuffer(weight, 0, 0);
            encoder->setBuffer(input, 0, 1);
            encoder->setBuffer(output, 0, 2);
            encoder->setBuffer(status, 0, 3);
            encoder->setBytes(&params, sizeof(params), 4);
            encoder->setBuffer(domain, 0, 5);
            encoder->dispatchThreadgroups(MTL::Size(params.rows, 1, 1), MTL::Size(32, 1, 1));
            encoder->endEncoding();
        }
    }

    /**
     * @brief 延迟创建稳定SiLU管线，创建失败不提交设备操作。
     * @param state 串行上下文。
     */
    void silu_pipeline(detail::MetalContext& state) {
        require(state.silu_available, ErrorCode::unsupported, "MSL4 stable SiLU entrypoint missing");
        if (state.silu_pipeline) {
            return;
        }
        const auto function = NS::TransferPtr(state.library->newFunction(string("engine_silu_stable_f32_msl400_v1")));
        require(static_cast<bool>(function), ErrorCode::unsupported, "MSL4 stable SiLU function missing");
        NS::Error* error = nullptr;
        auto pipeline = NS::TransferPtr(state.device->newComputePipelineState(function.get(), &error));
        require_created_pipeline(pipeline.get(), error, "Metal stable SiLU pipeline");
        require(pipeline->maxTotalThreadsPerThreadgroup() >= 64 &&
                    pipeline->staticThreadgroupMemoryLength() <= state.device->maxThreadgroupMemoryLength(),
                ErrorCode::unsupported,
                "Metal stable SiLU threadgroup limits");
        state.silu_pipeline = std::move(pipeline);
    }

    /**
     * @brief 创建参考激活或门控管线。
     * @param state 上下文。
     * @param gates 是否门控。
     */
    void reference_pipeline(detail::MetalContext& state, bool gates) {
        require(gates ? state.reference_gates_available : state.reference_available,
                ErrorCode::unsupported,
                "Reference math entrypoint missing");
        auto& target = gates ? state.reference_gates_pipeline : state.reference_pipeline;
        if (target) {
            return;
        }
        const auto function = NS::TransferPtr(state.library->newFunction(string(
            gates ? "engine_gdn_gates_arm_table_f64_msl400_v1" : "engine_reference_activation_table_f64_msl400_v1")));
        require(static_cast<bool>(function), ErrorCode::unsupported, "Reference math function missing");
        NS::Error* error = nullptr;
        auto pipeline = NS::TransferPtr(state.device->newComputePipelineState(function.get(), &error));
        require_created_pipeline(pipeline.get(), error, "Reference math pipeline");
        require(pipeline->maxTotalThreadsPerThreadgroup() >= 64 &&
                    pipeline->staticThreadgroupMemoryLength() <= state.device->maxThreadgroupMemoryLength(),
                ErrorCode::unsupported,
                "Reference math threadgroup limits");
        target = std::move(pipeline);
    }

    /**
     * @brief 延迟创建固定128维递推管线。
     * @param state 串行设备上下文。
     */
    void delta_pipeline(detail::MetalContext& state) {
        require(state.delta_available, ErrorCode::unsupported, "MSL4 delta128 entrypoint missing");
        if (state.delta_pipeline) {
            return;
        }
        const auto function = NS::TransferPtr(state.library->newFunction(string("engine_delta128_fma16_msl400_v1")));
        require(static_cast<bool>(function), ErrorCode::unsupported, "MSL4 delta128 function missing");
        NS::Error* error = nullptr;
        auto pipeline = NS::TransferPtr(state.device->newComputePipelineState(function.get(), &error));
        require_created_pipeline(pipeline.get(), error, "Metal delta128 pipeline");
        require(pipeline->maxTotalThreadsPerThreadgroup() >= 64 &&
                    pipeline->staticThreadgroupMemoryLength() <= state.device->maxThreadgroupMemoryLength(),
                ErrorCode::unsupported,
                "Metal delta128 threadgroup limits");
        state.delta_pipeline = std::move(pipeline);
    }

    /**
     * @brief 延迟创建四抽头卷积管线。
     * @param state 串行设备上下文。
     */
    void conv_pipeline(detail::MetalContext& state) {
        require(state.conv_available, ErrorCode::unsupported, "MSL4 conv4 entrypoint missing");
        if (state.conv_pipeline) {
            return;
        }
        const auto function = NS::TransferPtr(state.library->newFunction(string("engine_conv4_separate_msl400_v1")));
        require(static_cast<bool>(function), ErrorCode::unsupported, "MSL4 conv4 function missing");
        NS::Error* error = nullptr;
        auto pipeline = NS::TransferPtr(state.device->newComputePipelineState(function.get(), &error));
        require_created_pipeline(pipeline.get(), error, "Metal conv4 pipeline");
        require(pipeline->maxTotalThreadsPerThreadgroup() >= 64 &&
                    pipeline->staticThreadgroupMemoryLength() <= state.device->maxThreadgroupMemoryLength(),
                ErrorCode::unsupported,
                "Metal conv4 threadgroup limits");
        state.conv_pipeline = std::move(pipeline);
    }

    /**
     * @brief 延迟创建GDN归一化管线。 @param state 串行设备上下文。
     *
     */
    void gdn_norm_pipeline(detail::MetalContext& state) {
        require(state.gdn_norm_available, ErrorCode::unsupported, "MSL4 gdn_norm128 entrypoint missing");
        if (state.gdn_norm_pipeline) {
            return;
        }
        const auto function = NS::TransferPtr(state.library->newFunction(string("engine_gdn_qkv_norm128_msl400_v1")));
        require(static_cast<bool>(function), ErrorCode::unsupported, "MSL4 gdn_norm128 function missing");
        NS::Error* error = nullptr;
        auto pipeline = NS::TransferPtr(state.device->newComputePipelineState(function.get(), &error));
        require_created_pipeline(pipeline.get(), error, "Metal gdn_norm128 pipeline");
        require(pipeline->maxTotalThreadsPerThreadgroup() >= 64 &&
                    pipeline->staticThreadgroupMemoryLength() <= state.device->maxThreadgroupMemoryLength(),
                ErrorCode::unsupported,
                "Metal gdn_norm128 threadgroup limits");
        state.gdn_norm_pipeline = std::move(pipeline);
    }

    /** @brief 延迟创建GDN门控管线。 @param state 串行设备上下文。 */
    void gdn_gates_pipeline(detail::MetalContext& state) {
        require(state.gdn_gates_available, ErrorCode::unsupported, "MSL4 gdn_gates entrypoint missing");
        if (state.gdn_gates_pipeline) {
            return;
        }
        const auto function =
            NS::TransferPtr(state.library->newFunction(string("engine_gdn_gates_range_exp_atanh19_msl400_v1")));
        require(static_cast<bool>(function), ErrorCode::unsupported, "MSL4 gdn_gates function missing");
        NS::Error* error = nullptr;
        auto pipeline = NS::TransferPtr(state.device->newComputePipelineState(function.get(), &error));
        require_created_pipeline(pipeline.get(), error, "Metal gdn_gates pipeline");
        require(pipeline->maxTotalThreadsPerThreadgroup() >= 64 &&
                    pipeline->staticThreadgroupMemoryLength() <= state.device->maxThreadgroupMemoryLength(),
                ErrorCode::unsupported,
                "Metal gdn_gates threadgroup limits");
        state.gdn_gates_pipeline = std::move(pipeline);
    }

    /**
     * @brief 按固定宽度延迟创建逐头RMS管线。
     * @param state 上下文。
     * @param wide 是否256维。
     */
    void head_norm_pipeline(detail::MetalContext& state, bool wide = false) {
        require(wide ? state.head_norm256_available : state.head_norm_available,
                ErrorCode::unsupported,
                "MSL4 head RMS entrypoint missing");
        auto& slot = wide ? state.head_norm256_pipeline : state.head_norm_pipeline;
        if (slot) {
            return;
        }
        const auto function = NS::TransferPtr(state.library->newFunction(
            string(wide ? "engine_head_rms256_gain_msl400_v1" : "engine_head_rms128_gain_msl400_v1")));
        require(static_cast<bool>(function), ErrorCode::unsupported, "MSL4 head RMS function missing");
        NS::Error* error = nullptr;
        auto pipeline = NS::TransferPtr(state.device->newComputePipelineState(function.get(), &error));
        require_created_pipeline(pipeline.get(), error, "Metal head RMS pipeline");
        require(pipeline->maxTotalThreadsPerThreadgroup() >= 64 &&
                    pipeline->staticThreadgroupMemoryLength() <= state.device->maxThreadgroupMemoryLength(),
                ErrorCode::unsupported,
                "Metal head RMS threadgroup limits");
        slot = std::move(pipeline);
    }

    /**
     * @brief 延迟创建Q/G拆分管线。
     * @param state 上下文。 */
    void head_split_pipeline(detail::MetalContext& state) {
        require(state.head_split_available, ErrorCode::unsupported, "MSL4 head split entrypoint missing");
        if (state.head_split_pipeline) {
            return;
        }
        const auto function =
            NS::TransferPtr(state.library->newFunction(string("engine_split_interleaved_heads_msl400_v1")));
        require(static_cast<bool>(function), ErrorCode::unsupported, "MSL4 head split function missing");
        NS::Error* error = nullptr;
        auto pipeline = NS::TransferPtr(state.device->newComputePipelineState(function.get(), &error));
        require_created_pipeline(pipeline.get(), error, "Metal head split pipeline");
        require(pipeline->maxTotalThreadsPerThreadgroup() >= 64 &&
                    pipeline->staticThreadgroupMemoryLength() <= state.device->maxThreadgroupMemoryLength(),
                ErrorCode::unsupported,
                "Metal head split threadgroup limits");
        state.head_split_pipeline = std::move(pipeline);
    }

    /**
     * @brief 延迟创建三条管线；创建失败不提交设备操作。
     * @param state 上下文。 */
    void attention_pipelines(detail::MetalContext& state) {
        require(state.attention_available, ErrorCode::unsupported, "MSL4 complete attention entrypoints missing");
        for (size_t i = 0; i < attention_names.size(); ++i) {
            if (state.attention_pipelines[i]) {
                continue;
            }
            auto function = NS::TransferPtr(state.library->newFunction(string(attention_names[i])));
            require(static_cast<bool>(function), ErrorCode::unsupported, "MSL4 attention function missing");
            NS::Error* error = nullptr;
            auto pipeline = NS::TransferPtr(state.device->newComputePipelineState(function.get(), &error));
            require_created_pipeline(pipeline.get(), error, "Metal attention pipeline");
            require(pipeline->maxTotalThreadsPerThreadgroup() >= 64 &&
                        pipeline->staticThreadgroupMemoryLength() <= state.device->maxThreadgroupMemoryLength(),
                    ErrorCode::unsupported,
                    "Metal attention threadgroup limits");
            state.attention_pipelines[i] = std::move(pipeline);
        }
    }

    /**
     * @brief 延迟创建严格融合乘加管线；旧库明确拒绝。
     * @param state 串行上下文。 */
    void fma_pipeline(detail::MetalContext& state) {
        require(state.fma_available, ErrorCode::unsupported, "MSL4 FMA entrypoint missing");
        if (state.fma_pipeline) {
            return;
        }
        const auto function = NS::TransferPtr(state.library->newFunction(string("engine_fma_f32_ieee_msl400_v1")));
        require(static_cast<bool>(function), ErrorCode::unsupported, "MSL4 FMA function missing");
        NS::Error* error = nullptr;
        auto pipeline = NS::TransferPtr(state.device->newComputePipelineState(function.get(), &error));
        require_created_pipeline(pipeline.get(), error, "Metal FMA pipeline");
        require(pipeline->maxTotalThreadsPerThreadgroup() >= 64 &&
                    pipeline->staticThreadgroupMemoryLength() <= state.device->maxThreadgroupMemoryLength(),
                ErrorCode::unsupported,
                "Metal FMA threadgroup limits");
        state.fma_pipeline = std::move(pipeline);
    }

    /**
     * @brief 延迟创建单次F16舍入融合乘加管线。
     * @param state 串行上下文。
     */
    void half_fma_pipeline(detail::MetalContext& state) {
        require(state.half_fma_available, ErrorCode::unsupported, "MSL4 F16 FMA entrypoint missing");
        if (state.half_fma_pipeline) {
            return;
        }
        const auto function =
            NS::TransferPtr(state.library->newFunction(string("engine_fma_f16_single_round_msl400_v1")));
        require(static_cast<bool>(function), ErrorCode::unsupported, "MSL4 F16 FMA function missing");
        NS::Error* error = nullptr;
        auto pipeline = NS::TransferPtr(state.device->newComputePipelineState(function.get(), &error));
        require_created_pipeline(pipeline.get(), error, "Metal F16 FMA pipeline");
        require(pipeline->maxTotalThreadsPerThreadgroup() >= 64 &&
                    pipeline->staticThreadgroupMemoryLength() <= state.device->maxThreadgroupMemoryLength(),
                ErrorCode::unsupported,
                "Metal F16 FMA threadgroup limits");
        state.half_fma_pipeline = std::move(pipeline);
    }

    /**
     * @brief 延迟创建F16点积管线。
     * @param state 串行上下文。
     */
    void half_dot_pipeline(detail::MetalContext& state) {
        require(state.half_dot_available, ErrorCode::unsupported, "MSL4 F16 dot entrypoint missing");
        if (state.half_dot_pipeline) {
            return;
        }
        const auto function = NS::TransferPtr(state.library->newFunction(string("engine_dot_f16_arm32_msl400_v1")));
        require(static_cast<bool>(function), ErrorCode::unsupported, "MSL4 F16 dot entrypoint missing");
        NS::Error* error = nullptr;
        auto pipeline = NS::TransferPtr(state.device->newComputePipelineState(function.get(), &error));
        require_created_pipeline(pipeline.get(), error, "Metal F16 dot pipeline");
        require(pipeline->maxTotalThreadsPerThreadgroup() >= 64 &&
                    pipeline->staticThreadgroupMemoryLength() <= state.device->maxThreadgroupMemoryLength(),
                ErrorCode::unsupported,
                "Metal F16 dot threadgroup limits");
        state.half_dot_pipeline = std::move(pipeline);
    }

    /**
     * @brief 延迟创建嵌入管线；旧库缺少入口时明确拒绝。
     * @param state 串行上下文。
     */
    void embedding_pipeline(detail::MetalContext& state) {
        require(state.embedding_available, ErrorCode::unsupported, "MSL4 embedding entrypoint missing");
        if (state.embedding_pipeline) {
            return;
        }
        const auto function =
            NS::TransferPtr(state.library->newFunction(string("engine_embedding_f32_bf16_bits_msl400_v1")));
        require(static_cast<bool>(function), ErrorCode::unsupported, "MSL4 embedding function missing");
        NS::Error* error = nullptr;
        auto pipeline = NS::TransferPtr(state.device->newComputePipelineState(function.get(), &error));
        require_created_pipeline(pipeline.get(), error, "Metal embedding pipeline");
        require(pipeline->maxTotalThreadsPerThreadgroup() >= 64 &&
                    pipeline->staticThreadgroupMemoryLength() <= state.device->maxThreadgroupMemoryLength(),
                ErrorCode::unsupported,
                "Metal embedding threadgroup limits");
        state.embedding_pipeline = std::move(pipeline);
    }

    /**
     * @brief 延迟创建半区RoPE管线，旧库明确返回unsupported。
     * @param state 串行上下文。
     * @param arm 是否选择ARM乘法后FMA顺序。
     */
    void rope_pipeline(detail::MetalContext& state, bool arm = false) {
        require((arm ? state.arm_rope_available : state.rope_available),
                ErrorCode::unsupported,
                "MSL4 RoPE entrypoint missing");
        auto& slot = arm ? state.arm_rope_pipeline : state.rope_pipeline;
        if (slot) {
            return;
        }
        const auto function = NS::TransferPtr(state.library->newFunction(
            string(arm ? "engine_rope_half_split_arm_fma_msl400_v1" : "engine_rope_half_split_f32_ieee_msl400_v1")));
        require(static_cast<bool>(function), ErrorCode::unsupported, "MSL4 RoPE function missing");
        NS::Error* error = nullptr;
        auto pipeline = NS::TransferPtr(state.device->newComputePipelineState(function.get(), &error));
        require_created_pipeline(pipeline.get(), error, "Metal RoPE pipeline");
        require(pipeline->maxTotalThreadsPerThreadgroup() >= 64 &&
                    pipeline->staticThreadgroupMemoryLength() <= state.device->maxThreadgroupMemoryLength(),
                ErrorCode::unsupported,
                "Metal RoPE threadgroup limits");
        slot = std::move(pipeline);
    }

    /**
     * @brief 延迟创建常驻逐项管线，旧库缺少入口时明确拒绝。
     * @param state 串行上下文。
     */
    void pointwise_pipeline(detail::MetalContext& state) {
        require(state.pointwise_available, ErrorCode::unsupported, "MSL4 pointwise entrypoint missing");
        if (state.pointwise_pipeline) {
            return;
        }
        const auto function =
            NS::TransferPtr(state.library->newFunction(string("engine_pointwise_f32_ieee_msl400_v1")));
        require(static_cast<bool>(function), ErrorCode::unsupported, "MSL4 pointwise function missing");
        NS::Error* error = nullptr;
        auto pipeline = NS::TransferPtr(state.device->newComputePipelineState(function.get(), &error));
        require_created_pipeline(pipeline.get(), error, "Metal pointwise pipeline");
        require(pipeline->maxTotalThreadsPerThreadgroup() >= 64 &&
                    pipeline->staticThreadgroupMemoryLength() <= state.device->maxThreadgroupMemoryLength(),
                ErrorCode::unsupported,
                "Metal pointwise threadgroup limits");
        state.pointwise_pipeline = std::move(pipeline);
    }

    /**
     * @brief 延迟创建常驻RMS管线。
     * @param state 串行上下文。
     */
    void rms_pipeline(detail::MetalContext& state) {
        require(state.rms_available, ErrorCode::unsupported, "MSL4 RMS entrypoint missing");
        if (state.rms_pipeline) {
            return;
        }
        const auto function = NS::TransferPtr(state.library->newFunction(string("engine_rms_f32_ieee_msl400_v1")));
        require(static_cast<bool>(function), ErrorCode::unsupported, "MSL4 RMS function missing");
        NS::Error* error = nullptr;
        auto pipeline = NS::TransferPtr(state.device->newComputePipelineState(function.get(), &error));
        require_created_pipeline(pipeline.get(), error, "Metal RMS pipeline");
        require(pipeline->maxTotalThreadsPerThreadgroup() >= 64 &&
                    pipeline->staticThreadgroupMemoryLength() <= state.device->maxThreadgroupMemoryLength(),
                ErrorCode::unsupported,
                "Metal RMS threadgroup limits");
        state.rms_pipeline = std::move(pipeline);
    }

    /**
     * @brief 延迟创建原均值证书管线，所有分组共用相同SDK错误与能力门。
     * @param state 串行上下文。
     */
    void certified_rms_pipeline(detail::MetalContext& state) {
        if (state.rms_certified_pipeline) {
            return;
        }
        const auto function = NS::TransferPtr(state.library->newFunction(string("engine_rms_certified_f64_msl400_v1")));
        require(static_cast<bool>(function), ErrorCode::unsupported, "MSL4 certified RMS function missing");
        NS::Error* error = nullptr;
        auto pipeline = NS::TransferPtr(state.device->newComputePipelineState(function.get(), &error));
        require_created_pipeline(pipeline.get(), error, "Metal certified RMS pipeline");
        require(pipeline->maxTotalThreadsPerThreadgroup() >= 64 &&
                    pipeline->staticThreadgroupMemoryLength() <= state.device->maxThreadgroupMemoryLength(),
                ErrorCode::unsupported,
                "Metal certified RMS threadgroup limits");
        state.rms_certified_pipeline = std::move(pipeline);
    }

    /**
     * @brief 延迟创建packed投影管线。
     * @param state 上下文。
     */
    void packed_pipeline(detail::MetalContext& state) {
        if (state.quantized_pipeline) {
            return;
        }
        // 可选入口仅改变有界整数归约，浮点累计次序和旧库回退合同不变。
        if (state.packed_ieee_available) {
            const auto simd_function =
                NS::TransferPtr(state.library->newFunction(string("engine_quantized_packed_simd32_ieee_msl400_v1")));
            if (simd_function) {
                NS::Error* error = nullptr;
                auto simd_pipeline =
                    NS::TransferPtr(state.device->newComputePipelineState(simd_function.get(), &error));
                require_created_pipeline(simd_pipeline.get(), error, "Metal packed SIMD32 pipeline");
                if (simd_pipeline->threadExecutionWidth() == 32 &&
                    simd_pipeline->maxTotalThreadsPerThreadgroup() >= 32 &&
                    simd_pipeline->staticThreadgroupMemoryLength() <= state.device->maxThreadgroupMemoryLength()) {
                    state.quantized_pipeline = std::move(simd_pipeline);
                    state.quantized_threads = 32;
                    return;
                }
            }
        }
        const auto function = NS::TransferPtr(
            state.library->newFunction(string(state.packed_ieee_available ? "engine_quantized_packed_ieee_msl400_v2"
                                                                          : "engine_quantized_packed_msl400_v1")));
        require(static_cast<bool>(function), ErrorCode::unsupported, "MSL4 packed quantization entrypoint missing");
        NS::Error* error = nullptr;
        auto pipeline = NS::TransferPtr(state.device->newComputePipelineState(function.get(), &error));
        require_created_pipeline(pipeline.get(), error, "Metal packed pipeline");
        require(pipeline->maxTotalThreadsPerThreadgroup() >= 64 &&
                    pipeline->staticThreadgroupMemoryLength() <= state.device->maxThreadgroupMemoryLength(),
                ErrorCode::unsupported,
                "Metal packed threadgroup limits");
        state.quantized_pipeline = std::move(pipeline);
    }

    /**
     * @brief 可选原生正常数域和独立精确回退必须同时可用，保持旧库和SDK错误合同。
     * @param state 串行上下文。
     * @return 是否可用完整32路管线组。
     */
    bool packed_native_pipelines(detail::MetalContext& state) {
        if (!state.packed_native_checked) {
            constexpr std::array names{"engine_quantized_packed_native32_msl400_v1",
                                       "engine_quantized_packed_exact_fallback32_msl400_v1",
                                       "engine_quantized_expert_native32_msl400_v1",
                                       "engine_quantized_expert_exact_fallback32_msl400_v1"};
            decltype(state.packed_native_pipelines) values;
            auto compatible = true;
            for (size_t i = 0; i < names.size(); ++i) {
                auto function = NS::TransferPtr(state.library->newFunction(string(names[i])));
                if (!function) {
                    compatible = false;
                    break;
                }
                NS::Error* error = nullptr;
                auto pipeline = NS::TransferPtr(state.device->newComputePipelineState(function.get(), &error));
                require_created_pipeline(pipeline.get(), error, "Metal packed native/fallback pipeline");
                if (pipeline->threadExecutionWidth() != 32 || pipeline->maxTotalThreadsPerThreadgroup() < 32 ||
                    pipeline->staticThreadgroupMemoryLength() > state.device->maxThreadgroupMemoryLength()) {
                    compatible = false;
                    break;
                }
                values[i] = std::move(pipeline);
            }
            if (compatible) {
                state.packed_native_pipelines = std::move(values);
            }
            state.packed_native_checked = true;
        }
        return static_cast<bool>(state.packed_native_pipelines[0]);
    }

    /**
     * @brief 在同一命令编码普通原生投影及设备内精确回退；不读取任何GPU标志。
     * @param state 上下文。
     * @param command 原命令。
     * @param weight 权重。
     * @param input Q8激活。
     * @param output 出口。
     * @param status 原错误。
     * @param domain 逐行独占域。
     * @param params 原参数。
     */
    void encode_packed_native(detail::MetalContext& state, MTL::CommandBuffer* command, MTL::Buffer* weight,
                              MTL::Buffer* input, MTL::Buffer* output, MTL::Buffer* status, MTL::Buffer* domain,
                              const detail::PackedProjectionParameters& params) {
        for (size_t i = 0; i < 2; ++i) {
            auto* encoder = command->computeCommandEncoder();
            require(encoder, ErrorCode::resource_limit, "Metal native packed encoder allocation");
            encoder->setComputePipelineState(state.packed_native_pipelines[i].get());
            encoder->setBuffer(weight, 0, 0);
            encoder->setBuffer(input, 0, 1);
            encoder->setBuffer(output, 0, 2);
            encoder->setBuffer(status, 0, 3);
            encoder->setBytes(&params, sizeof(params), 4);
            encoder->setBuffer(domain, 0, 5);
            encoder->dispatchThreadgroups(MTL::Size(params.rows, 1, 1), MTL::Size(32, 1, 1));
            encoder->endEncoding();
        }
    }

    /**
     * @brief 分配或复用精确长度的共享/自动跟踪缓冲区。
     * @param state 设备状态。
     * @param bytes 字节数。
     * @param reusable 是否允许工作区复用；持久矩阵和数学表明确禁用。
     * @return 拥有的缓冲区；错误保持原resource_limit合同。
     */
    NS::SharedPtr<MTL::Buffer> buffer(detail::MetalContext& state, uint64_t bytes, bool reusable = true) {
        require(bytes > 0 && bytes <= state.device->maxBufferLength(),
                ErrorCode::resource_limit,
                "Metal buffer size limit");
        NS::SharedPtr<MTL::Buffer> value;
        if (reusable && !state.failed && state.workspace_cache_limit) {
            for (size_t i = state.workspace_cache.size(); i > 0; --i) {
                if (state.workspace_cache[i - 1].bytes == bytes) {
                    value = std::move(state.workspace_cache[i - 1].value);
                    if (i != state.workspace_cache.size()) {
                        state.workspace_cache[i - 1] = std::move(state.workspace_cache.back());
                    }
                    state.workspace_cache.pop_back();
                    state.workspace_cached_bytes -= bytes;
                    break;
                }
            }
        }
        if (!value) {
            value = NS::TransferPtr(budgeted_buffer(state.device.get(), bytes, [&] {
                return state.device->newBuffer(bytes,
                                               MTL::ResourceStorageModeShared | MTL::ResourceHazardTrackingModeTracked);
            }));
        }
        require(
            static_cast<bool>(value) && value->contents(), ErrorCode::resource_limit, "Metal shared buffer allocation");
        return value;
    }

    /**
     * @brief 不做浮点运算地检查全部权重有限性，支持未对齐的主机字节视图。
     * @param type 受支持的浮点或量化类型。
     * @param data 原始连续字节。
     */
    void finite_weights(DType type, std::span<const std::byte> data) {
        if (type != DType::f32 && type != DType::bf16) {
            const auto info = type_info(type);
            for (size_t block = 0; block < data.size(); block += info.block_bytes) {
                const auto finite_half = [&](size_t offset) {
                    const auto bits = std::to_integer<uint16_t>(data[block + offset]) |
                                      (std::to_integer<uint16_t>(data[block + offset + 1]) << 8);
                    require(
                        (bits & 0x7c00u) != 0x7c00u, ErrorCode::numerical, "Metal nonfinite quantized weight scale");
                };
                finite_half(type == DType::q6_k ? 208 : 0);
                if (type == DType::q4_k || type == DType::q5_k) {
                    finite_half(2);
                }
            }
            return;
        }
        const size_t width = type == DType::f32 ? 4 : 2;
        for (size_t i = 0; i < data.size(); i += width) {
            uint32_t bits = 0;
            std::memcpy(&bits, data.data() + i, width);
            require(type == DType::f32 ? (bits & 0x7f800000u) != 0x7f800000u : (bits & 0x7f80u) != 0x7f80u,
                    ErrorCode::numerical,
                    "Metal nonfinite weight");
        }
    }
} // namespace

namespace {
    /**
     * @brief 延迟创建GPU激活管线。
     * @param state 上下文。
     */
    void activation_pipeline(detail::MetalContext& state) {
        require(state.activation_available, ErrorCode::unsupported, "MSL4 GPU activation entrypoint missing");
        if (state.activation_pipeline) {
            return;
        }
        const auto function = NS::TransferPtr(state.library->newFunction(
            string(state.activation_simd_enabled ? "engine_activation_q8_simd32_ieee_msl400_v1"
                                                 : "engine_activation_q8_ieee_msl400_v1")));
        require(static_cast<bool>(function), ErrorCode::unsupported, "MSL4 GPU activation function missing");
        NS::Error* error = nullptr;
        auto pipeline = NS::TransferPtr(state.device->newComputePipelineState(function.get(), &error));
        require_created_pipeline(pipeline.get(), error, "Metal activation pipeline");
        require(pipeline->maxTotalThreadsPerThreadgroup() >= 64,
                ErrorCode::unsupported,
                "Metal activation threadgroup limits");
        require(!state.activation_simd_enabled || pipeline->threadExecutionWidth() == 32,
                ErrorCode::unsupported,
                "SIMD activation requires execution width32");
        state.activation_pipeline = std::move(pipeline);
    }

    /**
     * @brief 同一量化管线的统一派发几何，独立路径、MoE与输入投影组共用。
     * @param state 固定执行模式。
     * @param blocks 完整激活块数。
     * @return 64线程组对应的三维组数。
     */
    MTL::Size activation_groups(const detail::MetalContext& state, uint32_t blocks) {
        const uint64_t blocks_per_group = state.activation_simd_enabled ? 2 : 64;
        return {(static_cast<uint64_t>(blocks) + blocks_per_group - 1) / blocks_per_group, 1, 1};
    }

    /**
     * @brief 在单独串行编码器中写临时激活；后续编码器通过Tracked资源观察结果。
     * @param state 上下文。
     * @param command 命令。
     * @param input F32位输入。
     * @param output 临时块。
     * @param status 状态。
     * @param blocks 块数。
     * @param format Q8_0 或 Q8_K。
     */
    void encode_activation(const detail::MetalContext& state, MTL::CommandBuffer* command, const MTL::Buffer* input,
                           const MTL::Buffer* output, const MTL::Buffer* status, uint32_t blocks, DType format) {
        auto* encoder = command->computeCommandEncoder();
        require(encoder, ErrorCode::resource_limit, "Metal activation encoder allocation");
        const auto dispatch = detail::activation_quant_dispatch(format, blocks);
        encoder->setComputePipelineState(state.activation_pipeline.get());
        encoder->setBuffer(input, 0, 0);
        encoder->setBuffer(output, 0, 1);
        encoder->setBuffer(status, 0, 2);
        encoder->setBytes(dispatch.parameters.data(), sizeof(dispatch.parameters), 3);
        encoder->dispatchThreadgroups(activation_groups(state, blocks), MTL::Size(dispatch.threads, 1, 1));
        encoder->endEncoding();
    }
} // namespace

MetalVector::MetalVector() noexcept = default;

MetalVector::MetalVector(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {
}

MetalVector::MetalVector(MetalVector&& other) noexcept = default;

MetalVector& MetalVector::operator=(MetalVector&& other) noexcept = default;

MetalVector::~MetalVector() = default;

bool MetalVector::valid() const noexcept {
    return static_cast<bool>(impl_);
}

uint64_t MetalVector::size() const noexcept {
    return impl_ ? impl_->count : 0;
}

MetalExpertIndices::MetalExpertIndices() noexcept = default;

MetalExpertIndices::MetalExpertIndices(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {
}

MetalExpertIndices::MetalExpertIndices(MetalExpertIndices&& other) noexcept = default;

MetalExpertIndices& MetalExpertIndices::operator=(MetalExpertIndices&& other) noexcept = default;

MetalExpertIndices::~MetalExpertIndices() = default;

bool MetalExpertIndices::valid() const noexcept {
    return static_cast<bool>(impl_);
}

uint32_t MetalExpertIndices::size() const noexcept {
    return impl_ ? impl_->count : 0;
}

uint32_t MetalExpertIndices::expert_count() const noexcept {
    return impl_ ? impl_->experts : 0;
}

MetalMxfp8Matrix::MetalMxfp8Matrix() noexcept = default;

MetalMxfp8Matrix::MetalMxfp8Matrix(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {
}

MetalMxfp8Matrix::MetalMxfp8Matrix(MetalMxfp8Matrix&& other) noexcept = default;

MetalMxfp8Matrix& MetalMxfp8Matrix::operator=(MetalMxfp8Matrix&& other) noexcept = default;

MetalMxfp8Matrix::~MetalMxfp8Matrix() = default;

bool MetalMxfp8Matrix::valid() const noexcept {
    return static_cast<bool>(impl_);
}

uint64_t MetalMxfp8Matrix::rows() const noexcept {
    return impl_ ? impl_->rows : 0;
}

uint64_t MetalMxfp8Matrix::columns() const noexcept {
    return impl_ ? impl_->columns : 0;
}

MetalMatrix::MetalMatrix() noexcept = default;

MetalMatrix::MetalMatrix(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {
}

MetalMatrix::MetalMatrix(MetalMatrix&& other) noexcept = default;

MetalMatrix& MetalMatrix::operator=(MetalMatrix&& other) noexcept = default;

MetalMatrix::~MetalMatrix() = default;

bool MetalMatrix::valid() const noexcept {
    return static_cast<bool>(impl_);
}

uint64_t MetalMatrix::rows() const noexcept {
    return impl_ ? impl_->rows : 0;
}

uint64_t MetalMatrix::columns() const noexcept {
    return impl_ ? impl_->columns : 0;
}

DType MetalMatrix::storage_type() const noexcept {
    return impl_ ? impl_->type : DType::u8;
}

MetalMatvec::MetalMatvec(std::shared_ptr<detail::MetalContext> impl) : impl_(std::move(impl)) {
}

MetalMatvec::MetalMatvec(MetalMatvec&& other) noexcept = default;

MetalMatvec& MetalMatvec::operator=(MetalMatvec&& other) noexcept = default;

MetalMatvec::~MetalMatvec() = default;

// ReSharper disable once CppMemberFunctionMayBeConst
Result<void> MetalMatvec::enable_qwen_fused_graph_guards() {
    auto result = attempt([&] {
        require(impl_ && !impl_->failed && impl_->resident == impl_->workspace_cache_limit,
                ErrorCode::invalid_argument,
                "Qwen fused guards require empty healthy context");
        require(!impl_->activation_simd_enabled,
                ErrorCode::invalid_argument,
                "Fused guards do not support the SIMD activation profile");
        if (impl_->qwen_fused_graph) {
            return true;
        }
        const auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        require(static_cast<bool>(pool), ErrorCode::resource_limit, "Qwen fused guard pipeline autorelease pool");
        constexpr std::array names{"engine_matvec16_native32_qwen_fused_msl400_v1",
                                   "engine_matvec16_ieee_qwen_fused_msl400_v1",
                                   "engine_qwen_routing_parallel128_arm_llvm23_qwen_fused_msl400_v1",
                                   "engine_expert_indices_validate_qwen_fused_msl400_v1",
                                   "engine_qwen_moe_zero_qwen_fused_msl400_v1",
                                   "engine_activation_q8_ieee_qwen_fused_msl400_v1",
                                   "engine_quantized_packed_native32_qwen_fused_msl400_v1",
                                   "engine_quantized_expert_native32_qwen_fused_msl400_v1",
                                   "engine_quantized_packed_simd32_ieee_qwen_fused_msl400_v1",
                                   "engine_quantized_expert_ieee_qwen_fused_msl400_v1",
                                   "engine_reference_activation_table_f64_qwen_fused_msl400_v1",
                                   "engine_pointwise_f32_ieee_qwen_fused_msl400_v1",
                                   "engine_routing_scale_f32_qwen_fused_msl400_v1"};
        decltype(impl_->qwen_fused_graph_pipelines) pipelines;
        for (size_t i = 0; i < names.size(); ++i) {
            constexpr std::array<uint32_t, 13> threads{32, 64, 128, 1, 64, 64, 32, 32, 32, 64, 64, 64, 64};
            auto function = NS::TransferPtr(impl_->library->newFunction(string(names[i])));
            require(static_cast<bool>(function), ErrorCode::unsupported, "Qwen fused guard entry missing");
            NS::Error* error = nullptr;
            auto pipeline = NS::TransferPtr(impl_->device->newComputePipelineState(function.get(), &error));
            require_created_pipeline(pipeline.get(), error, "Qwen fused guard pipeline");
            const bool simd32 = i == 0 || i == 2 || i == 6 || i == 7 || i == 8;
            require(pipeline->maxTotalThreadsPerThreadgroup() >= threads[i] &&
                        (!simd32 || pipeline->threadExecutionWidth() == 32) &&
                        pipeline->staticThreadgroupMemoryLength() <= impl_->device->maxThreadgroupMemoryLength(),
                    ErrorCode::unsupported,
                    "Qwen fused guard threadgroup capability");
            pipelines[i] = std::move(pipeline);
        }
        impl_->qwen_fused_graph_pipelines = std::move(pipelines);
        impl_->qwen_fused_graph = true;
        return true;
    });
    if (!result) {
        return std::unexpected(std::move(result).error());
    }
    return {};
}

bool MetalMatvec::qwen_fused_graph_guards_enabled() const noexcept {
    return impl_ && impl_->qwen_fused_graph;
}

Result<MetalMatvec>
MetalMatvec::create(const std::filesystem::path& library, uint64_t max_buffer_bytes, uint64_t workspace_cache_bytes) {
    return attempt([&] {
        require(max_buffer_bytes > 0, ErrorCode::invalid_argument, "Metal buffer budget must be positive");
        require(workspace_cache_bytes <= max_buffer_bytes, ErrorCode::resource_limit, "Metal workspace cache budget");
        require(library.native().find('\0') == std::string::npos,
                ErrorCode::invalid_argument,
                "Metal library path must not contain NUL");
        require(
            json::valid_utf8(library.native()), ErrorCode::invalid_argument, "Metal library path must be valid UTF8");
        auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        require(static_cast<bool>(pool), ErrorCode::resource_limit, "Metal autorelease pool allocation");
        auto state = std::make_shared<detail::MetalContext>();
        state->device = NS::TransferPtr(MTL::CreateSystemDefaultDevice());
        require(static_cast<bool>(state->device), ErrorCode::unsupported, "Metal device unavailable");
        require(state->device->hasUnifiedMemory(), ErrorCode::unsupported, "Metal requires unified-memory device");
        state->name = detail::sdk_string(state->device->name(), "unknown Metal device");
        NS::Error* error = nullptr;
        auto lib = [&] {
            if (!library.empty()) {
                auto* path = string(library.c_str());
                require(path, ErrorCode::invalid_argument, "Metal library path must be valid UTF8");
                return NS::TransferPtr(state->device->newLibrary(path, &error));
            }
            const auto bytes = detail::embedded_metal_library();
            // The executable mapping outlives the device library.
            auto data = dispatch_data_create(bytes.data(),
                                             bytes.size(),
                                             nullptr,
                                             ^{
                                             });
            require(data, ErrorCode::resource_limit, "Embedded Metal library data");
            auto result = NS::TransferPtr(state->device->newLibrary(data, &error));
            dispatch_release(data);
            return result;
        }();
        detail::require_sdk_creation(
            lib.get(), [&] { return std::format("Metal library load: {}", detail::sdk_diagnostic(error)); });
        auto mxfp8 = NS::TransferPtr(lib->newFunction(string("engine_mxfp8_simd32_separate_ieee_msl400_v1")));
        state->mxfp8_available = static_cast<bool>(mxfp8);
        auto native_mxfp8 = NS::TransferPtr(lib->newFunction(string("engine_mxfp8_simd32_native4_guarded_msl400_v1")));
        state->mxfp8_native_available = static_cast<bool>(native_mxfp8);
        auto mxfp8_embedding = NS::TransferPtr(lib->newFunction(string("engine_mxfp8_embedding_ieee_msl400_v1")));
        state->mxfp8_embedding_available = static_cast<bool>(mxfp8_embedding);
        auto bf16_round = NS::TransferPtr(lib->newFunction(string("engine_bf16_round_rne_f32_msl400_v1")));
        state->bf16_round_available = static_cast<bool>(bf16_round);
        auto bf16_inplace = NS::TransferPtr(lib->newFunction(string("engine_bf16_round_inplace_rne_f32_msl400_v1")));
        state->bf16_inplace_available = static_cast<bool>(bf16_inplace);
        auto matvec16 = NS::TransferPtr(lib->newFunction(string("engine_matvec16_ieee_msl400_v1")));
        state->matvec16_available = static_cast<bool>(matvec16);
        auto qwen_routing = NS::TransferPtr(lib->newFunction(string("engine_qwen_routing_arm_llvm23_msl400_v1")));
        state->qwen_routing_available = static_cast<bool>(qwen_routing);
        auto indirect_expert = NS::TransferPtr(lib->newFunction(string("engine_quantized_expert_ieee_msl400_v1")));
        auto expert_validation = NS::TransferPtr(lib->newFunction(string("engine_expert_indices_validate_msl400_v1")));
        state->device_experts_available = static_cast<bool>(indirect_expert) && static_cast<bool>(expert_validation);
        state->expert_indices_available = static_cast<bool>(expert_validation);
        for (size_t i = 0; i < floating_expert_names.size(); ++i) {
            auto function = NS::TransferPtr(lib->newFunction(string(floating_expert_names[i])));
            state->floating_expert_available[i] = static_cast<bool>(function);
        }

        auto packed = NS::TransferPtr(lib->newFunction(string("engine_quantized_packed_msl400_v1")));
        auto packed_ieee = NS::TransferPtr(lib->newFunction(string("engine_quantized_packed_ieee_msl400_v2")));
        state->packed_ieee_available = static_cast<bool>(packed_ieee);
        state->packed_available = static_cast<bool>(packed) || static_cast<bool>(packed_ieee);
        auto activation = NS::TransferPtr(lib->newFunction(string("engine_activation_q8_ieee_msl400_v1")));
        state->activation_available = static_cast<bool>(activation);
        state->activation_simd_available =
            static_cast<bool>(NS::TransferPtr(lib->newFunction(string("engine_activation_q8_simd32_ieee_msl400_v1"))));
        auto rms = NS::TransferPtr(lib->newFunction(string("engine_rms_f32_ieee_msl400_v1")));
        state->rms_available = static_cast<bool>(rms);
        auto rms_certified = NS::TransferPtr(lib->newFunction(string("engine_rms_certified_f64_msl400_v1")));
        state->rms_certified_available = static_cast<bool>(rms_certified);
        state->qwen_graph_available =
            static_cast<bool>(NS::TransferPtr(lib->newFunction(string("engine_qwen_moe_dispatch_guard_msl400_v1")))) &&
            static_cast<bool>(NS::TransferPtr(lib->newFunction(string("engine_qwen_moe_zero_msl400_v1"))));
        auto pointwise = NS::TransferPtr(lib->newFunction(string("engine_pointwise_f32_ieee_msl400_v1")));
        state->pointwise_available = static_cast<bool>(pointwise);
        auto rope = NS::TransferPtr(lib->newFunction(string("engine_rope_half_split_f32_ieee_msl400_v1")));
        state->rope_available = static_cast<bool>(rope);
        auto arm_rope = NS::TransferPtr(lib->newFunction(string("engine_rope_half_split_arm_fma_msl400_v1")));
        state->arm_rope_available = static_cast<bool>(arm_rope);
        auto embedding = NS::TransferPtr(lib->newFunction(string("engine_embedding_f32_bf16_bits_msl400_v1")));
        state->embedding_available = static_cast<bool>(embedding);
        auto q8_embedding = NS::TransferPtr(lib->newFunction(string("engine_embedding_q8_0_ieee_msl400_v1")));
        state->q8_embedding_available = static_cast<bool>(q8_embedding);
        auto argmax_tiles = NS::TransferPtr(lib->newFunction(string("engine_argmax_tiles_f32_bits_msl400_v1")));
        auto argmax_final = NS::TransferPtr(lib->newFunction(string("engine_argmax_final_f32_bits_msl400_v1")));
        state->argmax_available = static_cast<bool>(argmax_tiles) && static_cast<bool>(argmax_final);
        auto fused = NS::TransferPtr(lib->newFunction(string("engine_fma_f32_ieee_msl400_v1")));
        state->fma_available = static_cast<bool>(fused);
        auto half_fused = NS::TransferPtr(lib->newFunction(string("engine_fma_f16_single_round_msl400_v1")));
        state->half_fma_available = static_cast<bool>(half_fused);
        auto half_dot = NS::TransferPtr(lib->newFunction(string("engine_dot_f16_arm32_msl400_v1")));
        state->half_dot_available = static_cast<bool>(half_dot);
        state->f16_attention_available = true;
        for (const auto* name : {"engine_pack_f16_msl400_v1",
                                 "engine_attention_qk256_f16_msl400_v1",
                                 "engine_attention_softmax_f16_arm_msl400_v1",
                                 "engine_attention_pv256_f16_msl400_v1"}) {
            auto function = NS::TransferPtr(lib->newFunction(string(name)));
            state->f16_attention_available = state->f16_attention_available && static_cast<bool>(function);
        }
        auto silu = NS::TransferPtr(lib->newFunction(string("engine_silu_stable_f32_msl400_v1")));
        state->silu_available = static_cast<bool>(silu);
        auto reference = NS::TransferPtr(lib->newFunction(string("engine_reference_activation_table_f64_msl400_v1")));
        state->reference_available = static_cast<bool>(reference);
        auto reference_gates = NS::TransferPtr(lib->newFunction(string("engine_gdn_gates_arm_table_f64_msl400_v1")));
        state->reference_gates_available = static_cast<bool>(reference_gates);
        auto delta = NS::TransferPtr(lib->newFunction(string("engine_delta128_fma16_msl400_v1")));
        state->delta_available = static_cast<bool>(delta);
        auto conv = NS::TransferPtr(lib->newFunction(string("engine_conv4_separate_msl400_v1")));
        state->conv_available = static_cast<bool>(conv);
        auto norm = NS::TransferPtr(lib->newFunction(string("engine_gdn_qkv_norm128_msl400_v1")));
        state->gdn_norm_available = static_cast<bool>(norm);
        auto gates = NS::TransferPtr(lib->newFunction(string("engine_gdn_gates_range_exp_atanh19_msl400_v1")));
        state->gdn_gates_available = static_cast<bool>(gates);
        auto head_norm = NS::TransferPtr(lib->newFunction(string("engine_head_rms128_gain_msl400_v1")));
        state->head_norm_available = static_cast<bool>(head_norm);
        auto wide_head_norm = NS::TransferPtr(lib->newFunction(string("engine_head_rms256_gain_msl400_v1")));
        state->head_norm256_available = static_cast<bool>(wide_head_norm);
        auto head_split = NS::TransferPtr(lib->newFunction(string("engine_split_interleaved_heads_msl400_v1")));
        state->head_split_available = static_cast<bool>(head_split);
        state->routing_available = true;
        for (size_t i = 0; i < routing_names.size(); ++i) {
            auto function = NS::TransferPtr(lib->newFunction(string(routing_names[i])));
            if (i == 0) {
                state->routing_scores_available = static_cast<bool>(function);
            }
            state->routing_available = state->routing_available && static_cast<bool>(function);
        }
        state->attention_available = true;
        for (const auto* name : attention_names) {
            auto entry = NS::TransferPtr(lib->newFunction(string(name)));
            state->attention_available = state->attention_available && static_cast<bool>(entry);
        }
        auto function = NS::TransferPtr(lib->newFunction(string("engine_matvec64_msl400_v1")));
        require(static_cast<bool>(function), ErrorCode::unsupported, "MSL4 matvec ABI entrypoint missing");
        error = nullptr;
        state->pipeline = NS::TransferPtr(state->device->newComputePipelineState(function.get(), &error));
        require_created_pipeline(state->pipeline.get(), error, "Metal matvec pipeline");
        require(state->pipeline->maxTotalThreadsPerThreadgroup() >= 64 &&
                    state->pipeline->staticThreadgroupMemoryLength() <= state->device->maxThreadgroupMemoryLength(),
                ErrorCode::unsupported,
                "Metal matvec threadgroup limits");
        state->library = std::move(lib);
        if (const auto* limit = std::getenv("KS_WORKER_COMPILE_MIB")) {
            const auto start = std::chrono::steady_clock::now();
            const auto peak = []() -> size_t {
                rusage usage{};
                return getrusage(RUSAGE_SELF, &usage) == 0 ? usage.ru_maxrss : 0;
            };
            const auto baseline = peak();
            const size_t budget = std::stoul(limit) << 20;
            auto* names = state->library->functionNames();
            require(names, ErrorCode::resource_limit, "Metal function inventory");
            // Graph constants are bound as ordinary buffers. The compiled
            // specialization is uniquely identified by its library entry.
            for (NS::UInteger i = 0; i < names->count(); ++i) {
                auto* name = names->object<NS::String>(i);
                require(name && name->utf8String(), ErrorCode::invalid_format, "Metal entry name");
                state->warmed.try_emplace(name->utf8String());
            }
            auto next = state->warmed.begin();
            size_t estimate = 8u << 20, parallel = 0;
            // Probe serially, then bound each wave by the observed process high-water growth.
            for (size_t wave = 0; next != state->warmed.end(); ++wave) {
                const auto before = peak();
                const auto growth = before - std::min(before, baseline);
                const auto available = budget - std::min(budget, growth);
                const auto width = wave < 3 ? 1 : std::clamp<size_t>(available / estimate, 1, 8);
                std::vector<std::future<void>> jobs;
                for (size_t i = 0; i < width && next != state->warmed.end(); ++i) {
                    jobs.push_back(std::async(std::launch::async, [&, entry = next++] {
                        auto& [name, pipeline] = *entry;
                        auto scope = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
                        auto fn = NS::TransferPtr(state->library->newFunction(string(name.c_str())));
                        require(bool(fn), ErrorCode::unsupported, "Metal warmup function " + name);
                        NS::Error* failure = nullptr;
                        pipeline = NS::TransferPtr(state->device->newComputePipelineState(fn.get(), &failure));
                        require_created_pipeline(pipeline.get(), failure, "Metal pipeline warmup");
                    }));
                }
                for (auto& job : jobs) {
                    job.get();
                }
                parallel = std::max(parallel, jobs.size());
                const auto after = peak();
                estimate = std::max(estimate, (after - std::min(after, before)) / jobs.size());
            }
            const auto high = peak();
            std::fprintf(
                stderr,
                "warmup_pipelines=%zu parallel=%zu compile_budget_bytes=%zu peak_rss_growth=%zu compile_ms=%.2f\n",
                state->warmed.size(),
                parallel,
                budget,
                high - std::min(high, baseline),
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
        }
        state->queue = NS::TransferPtr(state->device->newCommandQueue());
        require(static_cast<bool>(state->queue), ErrorCode::resource_limit, "Metal queue allocation");
        state->budget = max_buffer_bytes;
        if (workspace_cache_bytes) {
            state->workspace_cache.reserve(detail::MetalContext::workspace_cache_slots);
        }
        state->workspace_cache_limit = workspace_cache_bytes;
        state->resident = workspace_cache_bytes;
        return MetalMatvec(std::move(state));
    });
}

// ReSharper disable once CppMemberFunctionMayBeConst
Result<MetalMxfp8Matrix> MetalMatvec::upload_mxfp8(std::span<const std::byte> packed, std::span<const std::byte> scales,
                                                   uint64_t rows, uint64_t columns) {
    return attempt([&] {
        require(impl_ && !impl_->failed, ErrorCode::invalid_argument, "Metal MXFP8 executor moved or failed");
        require(impl_->mxfp8_available, ErrorCode::unsupported, "MSL4 MXFP8 projection entrypoint missing");
        require(rows && columns && rows % 8 == 0 && columns % 256 == 0,
                ErrorCode::invalid_argument,
                "Metal MXFP8 requires positive 8-row/256-column alignment");
        require(rows <= UINT32_MAX && columns <= UINT32_MAX, ErrorCode::unsupported, "Metal MXFP8 index range");
        const auto bytes = checked_mul(rows, columns), scale_bytes = bytes / 32;
        require(
            bytes == packed.size() && scale_bytes == scales.size(), ErrorCode::bounds, "Metal MXFP8 storage mismatch");
        const auto charge = checked_add(bytes, scale_bytes);
        require(charge <= impl_->budget - impl_->resident, ErrorCode::resource_limit, "Metal MXFP8 resident budget");
        require(bytes <= impl_->device->maxBufferLength() && scale_bytes <= impl_->device->maxBufferLength(),
                ErrorCode::resource_limit,
                "Metal MXFP8 buffer limit");
        for (auto scale : scales) {
            require(scale != std::byte{255}, ErrorCode::numerical, "Metal MXFP8 nonfinite scale");
        }
        const auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        require(static_cast<bool>(pool), ErrorCode::resource_limit, "Metal MXFP8 upload autorelease pool");
        auto storage = std::make_unique<MetalMxfp8Matrix::Impl>();
        storage->context = impl_;
        storage->packed = buffer(*impl_, bytes, false);
        storage->scales = buffer(*impl_, scale_bytes, false);
        std::memcpy(storage->packed->contents(), packed.data(), packed.size());
        std::memcpy(storage->scales->contents(), scales.data(), scales.size());
        storage->rows = rows;
        storage->columns = columns;
        impl_->resident += charge;
        storage->charge = charge;
        return MetalMxfp8Matrix(std::move(storage));
    });
}
Result<MetalVector> MetalMatvec::matmul_mxfp8(const MetalMxfp8Matrix& matrix, const MetalVector& input,
                                              tensor::Mxfp8Writeback writeback, MetalQuantizedRange range) {
    const std::array requests{MetalMxfp8Projection{&matrix, range}};
    return matmul_mxfp8_group(requests, input, writeback).transform([](std::vector<MetalVector>&& values) {
        return std::move(values.front());
    });
}

Result<std::vector<MetalVector>>
MetalMatvec::matmul_mxfp8_group(std::span<const MetalMxfp8Projection> requests, const MetalVector& input,
                                tensor::Mxfp8Writeback writeback) {
    using MatrixImpl = MetalMxfp8Matrix::Impl; ///< 在友元成员作用域解析私有权重类型。
    auto submitted = false;
    detail::SubmissionIsolation isolation(impl_ ? &impl_->failed : nullptr, submitted);
    auto result = attempt([&] {
        require(impl_ && !impl_->failed && input.impl_ && input.impl_->context == impl_,
                ErrorCode::invalid_argument,
                "Metal MXFP8 projection ownership/state");
        require(!requests.empty() && requests.size() <= 64,
                ErrorCode::invalid_argument,
                "Metal MXFP8 batch requires 1..64 requests");
        require(writeback == tensor::Mxfp8Writeback::f32 || writeback == tensor::Mxfp8Writeback::bf16_rounded_f32,
                ErrorCode::invalid_argument,
                "Unknown Metal MXFP8 writeback");
        const bool bf16 = writeback == tensor::Mxfp8Writeback::bf16_rounded_f32;
        require(impl_->mxfp8_available, ErrorCode::unsupported, "MSL4 MXFP8 projection entrypoint missing");
        require(!bf16 || impl_->bf16_round_available, ErrorCode::unsupported, "MSL4 BF16 rounding entrypoint missing");
        require(std::fegetround() == FE_TONEAREST,
                ErrorCode::unsupported,
                "Metal MXFP8 requires nearest-even host profile");
        /** @brief 同步批次的每项独占状态；所有资源保持到命令终态。 */
        struct Slot {
            const MatrixImpl* weight;                ///< 借用至同步完成的权重。
            tensor::detail::ProjectionWindow window; ///< 已验证的独立行区间。
            NS::SharedPtr<MTL::Buffer> projection;   ///< 原核状态，2仅允许数值重放。
            NS::SharedPtr<MTL::Buffer> rounding;     ///< 独立BF16状态，不覆盖投影主错误。
            MetalVector raw;                         ///< 旧库使用独立F32暂存，禁止两个数据参数重叠。
        };
        std::vector<Slot> slots;
        slots.reserve(requests.size());
        uint64_t workspace = 0;
        // 全部请求和合计预算在任何输出分配或提交之前核查，晚请求拒绝不执行前面的请求。
        for (const auto& request : requests) {
            require(request.matrix && request.matrix->impl_ && request.matrix->impl_->context == impl_,
                    ErrorCode::invalid_argument,
                    "Metal MXFP8 projection ownership/state");
            const auto& weight = *request.matrix->impl_;
            const auto projection = tensor::detail::projection_window(input.size(),
                                                                      weight.rows,
                                                                      weight.columns,
                                                                      request.range.first_row,
                                                                      request.range.rows,
                                                                      "Metal MXFP8 projection shape/origin",
                                                                      "Metal MXFP8 row range");
            const auto rows = projection.rows;
            workspace = checked_add(
                workspace,
                checked_add(checked_mul(rows, bf16 && !impl_->bf16_inplace_available ? 8 : 4), bf16 ? 8 : 4));
            slots.push_back(Slot{.weight = &weight, .window = projection, .projection = {}, .rounding = {}, .raw = {}});
        }
        require(workspace <= impl_->budget - impl_->resident, ErrorCode::resource_limit, "Metal MXFP8 output budget");
        const auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        require(static_cast<bool>(pool), ErrorCode::resource_limit, "Metal MXFP8 submit autorelease pool");
        const bool use_native = impl_->mxfp8_native_available;
        auto& first_pipeline = use_native ? impl_->mxfp8_native_pipeline : impl_->mxfp8_pipeline;
        if (!first_pipeline) {
            const auto kernel = use_native ? detail::Mxfp8Kernel::native_host_replay : detail::Mxfp8Kernel::exact;
            first_pipeline = bits_pipeline(*impl_, detail::mxfp8_function(kernel), true);
        }
        auto& round_pipeline =
            impl_->bf16_inplace_available ? impl_->bf16_inplace_pipeline : impl_->bf16_round_pipeline;
        if (bf16 && !round_pipeline) {
            round_pipeline = bits_pipeline(*impl_,
                                           impl_->bf16_inplace_available ? "engine_bf16_round_inplace_rne_f32_msl400_v1"
                                                                         : "engine_bf16_round_rne_f32_msl400_v1",
                                           false);
        }
        std::vector<MetalVector> outputs;
        outputs.reserve(slots.size());
        for (auto& slot : slots) {
            outputs.push_back(allocate_vector(slot.window.rows));
            if (bf16 && !impl_->bf16_inplace_available) {
                slot.raw = allocate_vector(slot.window.rows);
            }
            slot.projection = buffer(*impl_, 4);
            if (bf16) {
                slot.rounding = buffer(*impl_, 4);
            }
        }
        // 投影和回写分别使用结束的串行encoder；Shared/Tracked资源提供跨encoder依赖。
        // 仅自有输出原地回写；调用者输入及其他输出均不别名，暂存资源保持至同步批次结束。
        const auto dispatch = [&](size_t first, size_t last, MTL::ComputePipelineState* pipeline, bool native) {
            require(!native ||
                        (pipeline->threadExecutionWidth() == 32 && pipeline->maxTotalThreadsPerThreadgroup() >= 32),
                    ErrorCode::unsupported,
                    "MXFP8 native SIMD32/threadgroup capability");
            const auto command = NS::RetainPtr(impl_->queue->commandBuffer());
            require(static_cast<bool>(command), ErrorCode::resource_limit, "Metal MXFP8 command allocation");
            for (size_t i = first; i < last; ++i) {
                auto& slot = slots[i];
                const auto kernel = native ? detail::Mxfp8Kernel::native_host_replay : detail::Mxfp8Kernel::exact;
                const auto projection = detail::mxfp8_dispatch(slot.window, kernel);
                *static_cast<uint32_t*>(slot.projection->contents()) = 0;
                if (bf16) {
                    *static_cast<uint32_t*>(slot.rounding->contents()) = 0;
                }
                auto* encoder = command->computeCommandEncoder();
                require(encoder, ErrorCode::resource_limit, "Metal MXFP8 encoder allocation");
                encoder->setComputePipelineState(pipeline);
                encoder->setBuffer(slot.weight->packed.get(), 0, 0);
                encoder->setBuffer(slot.weight->scales.get(), 0, 1);
                encoder->setBuffer(input.impl_->buffer.get(), 0, 2);
                encoder->setBuffer(
                    slot.raw.valid() ? slot.raw.impl_->buffer.get() : outputs[i].impl_->buffer.get(), 0, 3);
                encoder->setBuffer(slot.projection.get(), 0, 4);
                encoder->setBytes(projection.parameters.data(), sizeof(projection.parameters), 5);
                encoder->dispatchThreadgroups(MTL::Size(projection.groups, 1, 1), MTL::Size(projection.threads, 1, 1));
                encoder->endEncoding();
                if (bf16) {
                    auto* round = command->computeCommandEncoder();
                    require(round, ErrorCode::resource_limit, "Metal BF16 rounding encoder allocation");
                    const auto rounding = detail::elementwise_dispatch(static_cast<uint32_t>(slot.window.rows), 32);
                    round->setComputePipelineState(round_pipeline.get());
                    if (impl_->bf16_inplace_available) {
                        round->setBuffer(outputs[i].impl_->buffer.get(), 0, 0);
                        round->setBuffer(slot.rounding.get(), 0, 1);
                        round->setBytes(rounding.parameters.data(), sizeof(rounding.parameters), 2);
                    } else {
                        round->setBuffer(slot.raw.impl_->buffer.get(), 0, 0);
                        round->setBuffer(outputs[i].impl_->buffer.get(), 0, 1);
                        round->setBuffer(slot.rounding.get(), 0, 2);
                        round->setBytes(rounding.parameters.data(), sizeof(rounding.parameters), 3);
                    }
                    round->dispatchThreadgroups(MTL::Size(rounding.groups, 1, 1), MTL::Size(rounding.threads, 1, 1));
                    round->endEncoding();
                }
            }
            submit_and_wait(command.get(), submitted, bf16 ? "Metal MXFP8/BF16 command" : "Metal MXFP8 command");
        };
        dispatch(0, slots.size(), first_pipeline.get(), use_native);
        for (size_t i = 0; i < slots.size(); ++i) {
            auto& slot = slots[i];
            if (use_native && *static_cast<uint32_t*>(slot.projection->contents()) == 2) {
                if (!impl_->mxfp8_pipeline) {
                    impl_->mxfp8_pipeline =
                        bits_pipeline(*impl_, detail::mxfp8_function(detail::Mxfp8Kernel::exact), true);
                }
                // 丢弃该项的暂存回写状态，只重放这一项；SDK严格完成检查已先于此分支。
                dispatch(i, i + 1, impl_->mxfp8_pipeline.get(), false);
            }
            require(*static_cast<uint32_t*>(slot.projection->contents()) == 0,
                    ErrorCode::numerical,
                    "Metal MXFP8 nonfinite projection");
            require(!bf16 || *static_cast<uint32_t*>(slot.rounding->contents()) == 0,
                    ErrorCode::numerical,
                    "Metal BF16 nonfinite input or rounding overflow");
        }
        return outputs;
    });
    if (result) {
        isolation.succeeded();
    }
    return result;
}
Result<MetalVector> MetalMatvec::embedding_mxfp8(const MetalMxfp8Matrix& matrix, uint64_t row) {
    bool submitted = false;
    detail::SubmissionIsolation isolation(impl_ ? &impl_->failed : nullptr, submitted);
    auto result = attempt([&] {
        require(impl_ && !impl_->failed && matrix.impl_ && matrix.impl_->context == impl_,
                ErrorCode::invalid_argument,
                "Metal MXFP8 embedding ownership/state");
        require(impl_->mxfp8_embedding_available, ErrorCode::unsupported, "MSL4 MXFP8 embedding entrypoint missing");
        require(std::fegetround() == FE_TONEAREST,
                ErrorCode::unsupported,
                "Metal MXFP8 embedding requires nearest-even host profile");
        const auto& weight = *matrix.impl_;
        require(row < weight.rows, ErrorCode::bounds, "Metal MXFP8 embedding row out of bounds");
        const auto workspace = checked_add(checked_mul(weight.columns, 4), sizeof(uint32_t));
        require(workspace <= impl_->budget - impl_->resident,
                ErrorCode::resource_limit,
                "Metal MXFP8 embedding workspace budget");
        const auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        require(static_cast<bool>(pool), ErrorCode::resource_limit, "Metal MXFP8 embedding autorelease pool");
        if (!impl_->mxfp8_embedding_pipeline) {
            impl_->mxfp8_embedding_pipeline = bits_pipeline(*impl_, "engine_mxfp8_embedding_ieee_msl400_v1", false);
        }
        auto output = allocate_vector(weight.columns);
        const auto status = buffer(*impl_, sizeof(uint32_t));
        *static_cast<uint32_t*>(status->contents()) = 0;
        const auto params = detail::mxfp8_dispatch({row, 1, weight.columns}, detail::Mxfp8Kernel::exact).parameters;
        const auto command = NS::RetainPtr(impl_->queue->commandBuffer());
        require(static_cast<bool>(command), ErrorCode::resource_limit, "Metal MXFP8 embedding command allocation");
        auto* encoder = command->computeCommandEncoder();
        require(encoder, ErrorCode::resource_limit, "Metal MXFP8 embedding encoder allocation");
        encoder->setComputePipelineState(impl_->mxfp8_embedding_pipeline.get());
        encoder->setBuffer(weight.packed.get(), 0, 0);
        encoder->setBuffer(weight.scales.get(), 0, 1);
        encoder->setBuffer(output.impl_->buffer.get(), 0, 2);
        encoder->setBuffer(status.get(), 0, 3);
        encoder->setBytes(&params, sizeof(params), 4);
        encoder->dispatchThreadgroups(MTL::Size((weight.columns + 31) / 32, 1, 1), MTL::Size(32, 1, 1));
        encoder->endEncoding();
        submitted = true;
        command->commit();
        command->waitUntilCompleted();
        require_completed_command(command.get(), "Metal MXFP8 embedding command");
        require(*static_cast<uint32_t*>(status->contents()) == 0,
                ErrorCode::numerical,
                "Metal MXFP8 embedding nonfinite output");
        return output;
    });
    if (result) {
        isolation.succeeded();
    }
    return result;
}

Result<MetalVector> MetalMatvec::cast(const MetalVector& input, tensor::FloatCast conversion) {
    auto submitted = false;
    detail::SubmissionIsolation isolation(impl_ ? &impl_->failed : nullptr, submitted);
    auto result = attempt([&] {
        require(impl_ && !impl_->failed && input.impl_ && input.impl_->context == impl_,
                ErrorCode::invalid_argument,
                "Metal BF16 rounding ownership/state");
        require(conversion == tensor::FloatCast::bf16_rounded_f32,
                ErrorCode::unsupported,
                "Eager vector cast requires F32 storage");
        require(impl_->bf16_round_available, ErrorCode::unsupported, "MSL4 BF16 rounding entrypoint missing");
        require(std::fegetround() == FE_TONEAREST,
                ErrorCode::unsupported,
                "Metal BF16 rounding requires nearest-even host profile");
        require(input.size() && input.size() <= UINT32_MAX,
                ErrorCode::invalid_argument,
                "Metal BF16 rounding element range");
        const auto workspace = checked_add(checked_mul(input.size(), 4), sizeof(uint32_t));
        require(workspace <= impl_->budget - impl_->resident,
                ErrorCode::resource_limit,
                "Metal BF16 rounding workspace budget");
        const auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        require(static_cast<bool>(pool), ErrorCode::resource_limit, "Metal BF16 rounding autorelease pool");
        if (!impl_->bf16_round_pipeline) {
            impl_->bf16_round_pipeline = bits_pipeline(*impl_, "engine_bf16_round_rne_f32_msl400_v1", false);
        }
        auto output = allocate_vector(input.size());
        const auto status = buffer(*impl_, sizeof(uint32_t));
        *static_cast<uint32_t*>(status->contents()) = 0;
        const auto dispatch = detail::elementwise_dispatch(static_cast<uint32_t>(input.size()), 32);
        const auto command = NS::RetainPtr(impl_->queue->commandBuffer());
        require(static_cast<bool>(command), ErrorCode::resource_limit, "Metal BF16 rounding command allocation");
        auto* encoder = command->computeCommandEncoder();
        require(encoder, ErrorCode::resource_limit, "Metal BF16 rounding encoder allocation");
        encoder->setComputePipelineState(impl_->bf16_round_pipeline.get());
        encoder->setBuffer(input.impl_->buffer.get(), 0, 0);
        encoder->setBuffer(output.impl_->buffer.get(), 0, 1);
        encoder->setBuffer(status.get(), 0, 2);
        encoder->setBytes(dispatch.parameters.data(), sizeof(dispatch.parameters), 3);
        encoder->dispatchThreadgroups(MTL::Size(dispatch.groups, 1, 1), MTL::Size(dispatch.threads, 1, 1));
        encoder->endEncoding();
        submit_and_check_status(command.get(),
                                status.get(),
                                submitted,
                                "Metal BF16 rounding command",
                                "Metal BF16 nonfinite input or rounding overflow");
        return output;
    });
    if (result) {
        isolation.succeeded();
    }
    return result;
}

Result<MetalVector> MetalMatvec::activate(const MetalVector& input, tensor::ActivationSpec spec) {
    if (spec.operation == tensor::ActivationOp::silu && spec.math == tensor::ActivationMath::stable_bits) {
        return silu_stable(input);
    }
    if (spec.math == tensor::ActivationMath::arm_reference) {
        if (spec.operation == tensor::ActivationOp::silu) {
            return reference_activation(input, MetalReferenceOperation::arm_silu);
        }
        if (spec.operation == tensor::ActivationOp::sigmoid) {
            return reference_activation(input, MetalReferenceOperation::arm_sigmoid);
        }
    }
    return unexpected_error(ErrorCode::unsupported, "Unsupported eager activation");
}

bool MetalMatvec::has_mxfp8_embedding_kernel() const noexcept {
    return impl_ && impl_->mxfp8_embedding_available;
}

bool MetalMatvec::has_bf16_inplace_kernel() const noexcept {
    return impl_ && impl_->bf16_inplace_available;
}

bool MetalMatvec::has_bf16_round_kernel() const noexcept {
    return impl_ && impl_->bf16_round_available;
}

bool MetalMatvec::has_mxfp8_kernel() const noexcept {
    return impl_ && impl_->mxfp8_available;
}

// ReSharper disable once CppMemberFunctionMayBeConst
Result<MetalMatrix>
MetalMatvec::upload(DType type, std::span<const std::byte> weights, uint64_t rows, uint64_t columns) {
    return attempt([&] {
        require(impl_ && !impl_->failed, ErrorCode::invalid_argument, "Metal executor moved or failed");
        require(type == DType::f32 || type == DType::bf16 || type == DType::q8_0 || type == DType::q4_k ||
                    type == DType::q5_k || type == DType::q6_k,
                ErrorCode::unsupported,
                "Metal matvec unsupported weight format");
        require(rows > 0 && columns > 0, ErrorCode::invalid_argument, "Metal matrix dimensions must be positive");
        require(rows <= UINT32_MAX && columns <= UINT32_MAX, ErrorCode::unsupported, "Metal matrix index range");
        const auto info = type_info(type);
        require(columns % info.block_elements == 0, ErrorCode::invalid_argument, "Metal weight block alignment");
        const auto bytes = checked_mul(checked_mul(rows, columns / info.block_elements), info.block_bytes);
        require(bytes == weights.size(), ErrorCode::bounds, "Metal matrix storage size mismatch");
        require(bytes <= impl_->budget - impl_->resident, ErrorCode::resource_limit, "Metal resident buffer budget");
        require(bytes <= impl_->device->maxBufferLength(), ErrorCode::resource_limit, "Metal weight buffer limit");
        finite_weights(type, weights);
        const auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        require(static_cast<bool>(pool), ErrorCode::resource_limit, "Metal upload autorelease pool");
        auto storage = std::make_unique<MetalMatrix::Impl>();
        storage->context = impl_;
        storage->buffer = buffer(*impl_, bytes, false);
        std::memcpy(storage->buffer->contents(), weights.data(), weights.size());
        storage->rows = rows;
        storage->columns = columns;
        storage->type = type;
        impl_->resident += bytes;
        storage->charge = bytes;
        return MetalMatrix(std::move(storage));
    });
}

// ReSharper disable once CppMemberFunctionMayBeConst
Result<MetalMatrix> MetalMatvec::map_matrix(const Tensor& weight) {
    return attempt([&] {
        require(impl_ && !impl_->failed && weight.owner && weight.shape.size() == 2,
                ErrorCode::invalid_argument,
                "Metal mapped matrix arguments");
        require(impl_->device->hasUnifiedMemory(), ErrorCode::unsupported, "Metal mapped matrix needs unified memory");
        const auto rows = weight.shape[0], columns = weight.shape[1];
        const auto info = type_info(weight.dtype);
        require(rows && columns && rows <= UINT32_MAX && columns <= UINT32_MAX && columns % info.block_elements == 0 &&
                    weight.offset % 4 == 0,
                ErrorCode::invalid_argument,
                "Metal mapped matrix dimensions or alignment");
        require(weight.dtype == DType::f32 || weight.dtype == DType::bf16 ||
                    tensor::detail::packed_activation_type(weight.dtype).has_value(),
                ErrorCode::unsupported,
                "Metal mapped matrix weight format");
        require(weight.bytes == checked_mul(checked_mul(rows, columns / info.block_elements), info.block_bytes),
                ErrorCode::bounds,
                "Metal mapped matrix size mismatch");
        (void)weight.data();
        const auto page = static_cast<uint64_t>(getpagesize());
        const auto origin = weight.offset % page;
        const auto charge = align_up(checked_add(origin, weight.bytes), page);
        require(charge <= impl_->device->maxBufferLength() && charge <= impl_->budget - impl_->resident,
                ErrorCode::resource_limit,
                "Metal mapped matrix budget");
        const auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        require(static_cast<bool>(pool), ErrorCode::resource_limit, "Metal mapped matrix autorelease pool");
        const auto* base = weight.owner->slice(weight.offset - origin, 0).data();
        auto storage = std::make_unique<MetalMatrix::Impl>();
        storage->context = impl_;
        storage->buffer = NS::TransferPtr(budgeted_buffer(impl_->device.get(), charge, [&] {
            return impl_->device->newBuffer(base, charge, MTL::ResourceStorageModeShared, nullptr);
        }));
        require(static_cast<bool>(storage->buffer), ErrorCode::resource_limit, "Metal mapped matrix NoCopy allocation");
        storage->mapping = weight.owner;
        storage->origin = origin;
        storage->rows = rows;
        storage->columns = columns;
        storage->type = weight.dtype;
        impl_->resident += charge;
        storage->charge = charge;
        return MetalMatrix(std::move(storage));
    });
}

// ReSharper disable once CppMemberFunctionMayBeConst
Result<std::vector<float>>
MetalMatvec::evaluate(const MetalMatrix& matrix, std::span<const float> input, MetalMatvecRange range) {
    auto submitted = false;
    detail::SubmissionIsolation isolation(impl_ ? &impl_->failed : nullptr, submitted);
    auto result = attempt([&] {
        require(impl_ && !impl_->failed, ErrorCode::invalid_argument, "Metal executor moved or failed");
        require(matrix.impl_ && matrix.impl_->context == impl_,
                ErrorCode::invalid_argument,
                "Metal matrix belongs to another or empty executor");
        const auto& weight = *matrix.impl_;
        require(weight.type == DType::f32 || weight.type == DType::bf16,
                ErrorCode::unsupported,
                "Metal floating evaluate requires F32/BF16 weights");
        const auto projection = tensor::detail::projection_window(input.size(),
                                                                  weight.rows,
                                                                  weight.columns,
                                                                  range.first_row,
                                                                  range.rows,
                                                                  "Metal matvec input or row origin",
                                                                  "Metal matvec row interval");
        const auto rows = projection.rows;
        const auto order = range.order;
        const bool arm16 = order == tensor::ProjectionOrder::arm_fma16;
        require(
            arm16 || detail::dense_arm64(order), ErrorCode::unsupported, "Metal matvec requires ARM16/64 FMA profile");
        if (arm16) {
            require(std::fegetround() == FE_TONEAREST,
                    ErrorCode::unsupported,
                    "Metal ARM16 requires nearest-even host profile");
            require(impl_->matvec16_available, ErrorCode::unsupported, "MSL4 ARM16 matvec entrypoint missing");
        }
        for (const float x : input) {
            require(std::isfinite(x), ErrorCode::numerical, "Metal nonfinite input");
        }
        const auto xbytes = checked_mul(projection.columns, 4), ybytes = checked_mul(rows, 4);
        const auto workspace = checked_add(checked_add(xbytes, ybytes), sizeof(uint32_t));
        require(
            workspace <= impl_->budget - impl_->resident, ErrorCode::resource_limit, "Metal workspace buffer budget");
        require(xbytes <= impl_->device->maxBufferLength() && ybytes <= impl_->device->maxBufferLength(),
                ErrorCode::resource_limit,
                "Metal input/output buffer limit");
        std::vector<float> output(static_cast<size_t>(rows));
        const auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        require(static_cast<bool>(pool), ErrorCode::resource_limit, "Metal submit autorelease pool");
        if (arm16) {
            matvec16_pipeline(*impl_);
        }
        const bool native = arm16 && weight.origin == 0 && projection.columns <= 4096 &&
                            ybytes <= impl_->budget - impl_->resident - workspace && matvec16_native_pipelines(*impl_);
        const auto x = buffer(*impl_, xbytes);
        const auto y = buffer(*impl_, ybytes);
        const auto status = buffer(*impl_, sizeof(uint32_t));
        std::memcpy(x->contents(), input.data(), input.size_bytes());
        const auto domain = native ? buffer(*impl_, ybytes) : NS::SharedPtr<MTL::Buffer>{};
        *static_cast<uint32_t*>(status->contents()) = 0;
        const auto params = detail::dense_projection_parameters(weight.type, projection, order);
        const auto command = NS::RetainPtr(impl_->queue->commandBuffer());
        require(static_cast<bool>(command), ErrorCode::resource_limit, "Metal command buffer allocation");
        if (native) {
            encode_matvec16_native(
                *impl_, command.get(), weight.buffer.get(), x.get(), y.get(), status.get(), domain.get(), params);
        } else {
            auto* encoder = command->computeCommandEncoder();
            require(encoder, ErrorCode::resource_limit, "Metal compute encoder allocation");
            encoder->setComputePipelineState(arm16 ? impl_->matvec16_pipeline.get() : impl_->pipeline.get());
            encoder->setBuffer(weight.buffer.get(), weight.origin, 0);
            encoder->setBuffer(x.get(), 0, 1);
            encoder->setBuffer(y.get(), 0, 2);
            encoder->setBuffer(status.get(), 0, 3);
            encoder->setBytes(&params, sizeof(params), 4);
            if (arm16) {
                encoder->dispatchThreads(MTL::Size(rows, 1, 1), MTL::Size(std::min<uint64_t>(64, rows), 1, 1));
            } else {
                encoder->dispatchThreadgroups(MTL::Size(rows, 1, 1), MTL::Size(64, 1, 1));
            }
            encoder->endEncoding();
        }
        submitted = true;
        command->commit();
        command->waitUntilCompleted();
        require_completed_command(command.get(), "Metal matvec command");
        require(
            *static_cast<uint32_t*>(status->contents()) == 0, ErrorCode::numerical, "Metal matvec nonfinite output");
        std::memcpy(output.data(), y->contents(), static_cast<size_t>(ybytes));
        for (const float value : output) {
            require(std::isfinite(value), ErrorCode::numerical, "Metal matvec invalid readback");
        }
        return output;
    });
    if (result) {
        isolation.succeeded();
    }
    return result;
}

// ReSharper disable once CppMemberFunctionMayBeConst
Result<std::vector<float>> MetalMatvec::evaluate_bf16_tile(const MetalMatrix& matrix, std::span<const float> input) {
    bool submitted = false;
    detail::SubmissionIsolation isolation(impl_ ? &impl_->failed : nullptr, submitted);
    auto result = attempt([&] {
        constexpr uint64_t columns = 2048;
        require(impl_ && !impl_->failed && matrix.impl_ && matrix.impl_->context == impl_,
                ErrorCode::invalid_argument,
                "Metal BF16 tile matrix ownership");
        const auto& weight = *matrix.impl_;
        require(weight.type == DType::bf16 && weight.columns == columns && weight.rows % 4 == 0 &&
                    weight.rows <= UINT32_MAX / columns && input.size() % columns == 0 && !input.empty() &&
                    input.size() <= columns * 4,
                ErrorCode::invalid_argument,
                "Metal BF16 tile dimensions");
        require(std::ranges::all_of(input, [](float x) { return std::isfinite(x); }),
                ErrorCode::numerical,
                "Metal BF16 tile nonfinite input");
        const auto tokens = static_cast<uint32_t>(input.size() / columns);
        std::vector<float> output(weight.rows * tokens);
        require(input.size_bytes() + output.size() * sizeof(float) + sizeof(uint32_t) <=
                    impl_->budget - impl_->resident,
                ErrorCode::resource_limit,
                "Metal BF16 tile workspace");
        const auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        require(static_cast<bool>(pool), ErrorCode::resource_limit, "Metal BF16 tile autorelease pool");
        if (!impl_->bf16_tile_pipeline) {
            auto pipeline = bits_pipeline(*impl_, "tensor_bf16_qkv_tile4_msl400_v1", true);
            require(pipeline->maxTotalThreadsPerThreadgroup() >= 128,
                    ErrorCode::unsupported,
                    "Metal BF16 tile requires 128-thread groups");
            impl_->bf16_tile_pipeline = std::move(pipeline);
        }
        auto x = buffer(*impl_, input.size_bytes());
        auto y = buffer(*impl_, output.size() * sizeof(float));
        auto status = buffer(*impl_, sizeof(uint32_t));
        std::memcpy(x->contents(), input.data(), input.size_bytes());
        *static_cast<uint32_t*>(status->contents()) = 0;
        const auto params = detail::dense_projection_parameters(
            weight.type, {0, weight.rows, columns}, tensor::ProjectionOrder::arm_matrix_fma64);
        const auto command = NS::RetainPtr(impl_->queue->commandBuffer());
        require(static_cast<bool>(command), ErrorCode::resource_limit, "Metal BF16 tile command allocation");
        auto* encoder = command->computeCommandEncoder();
        require(encoder, ErrorCode::resource_limit, "Metal BF16 tile encoder allocation");
        encoder->setComputePipelineState(impl_->bf16_tile_pipeline.get());
        encoder->setBuffer(weight.buffer.get(), weight.origin, 0);
        encoder->setBuffer(x.get(), 0, 1);
        encoder->setBuffer(y.get(), 0, 2);
        encoder->setBuffer(status.get(), 0, 3);
        encoder->setBytes(&params, sizeof(params), 4);
        encoder->setBytes(&tokens, sizeof(tokens), 5);
        encoder->dispatchThreadgroups(MTL::Size(weight.rows / 4, 1, 1), MTL::Size(128, 1, 1));
        encoder->endEncoding();
        submitted = true;
        command->commit();
        command->waitUntilCompleted();
        require_completed_command(command.get(), "Metal BF16 tile command");
        require(
            *static_cast<uint32_t*>(status->contents()) == 0, ErrorCode::numerical, "Metal BF16 tile nonfinite output");
        std::memcpy(output.data(), y->contents(), output.size() * sizeof(float));
        return output;
    });
    if (result) {
        isolation.succeeded();
    }
    return result;
}

Result<std::vector<float>>
MetalMatvec::evaluate_packed(const MetalMatrix& matrix, std::span<const float> input, MetalQuantizedRange range) {
    return evaluate_packed(matrix, input, range, MetalActivationSource::cpu_reference);
}

// ReSharper disable once CppMemberFunctionMayBeConst
Result<std::vector<float>> MetalMatvec::evaluate_packed(const MetalMatrix& matrix, std::span<const float> input,
                                                        MetalQuantizedRange range, MetalActivationSource source) {
    auto submitted = false;
    detail::SubmissionIsolation isolation(impl_ ? &impl_->failed : nullptr, submitted);
    auto input_rejected = false;
    auto result = attempt([&] {
        require(impl_ && !impl_->failed, ErrorCode::invalid_argument, "Metal executor moved or failed");
        require(impl_->packed_available, ErrorCode::unsupported, "MSL4 packed quantization entrypoint missing");
        require(matrix.impl_ && matrix.impl_->context == impl_,
                ErrorCode::invalid_argument,
                "Metal matrix belongs to another or empty executor");
        const auto& weight = *matrix.impl_;
        require(source == MetalActivationSource::cpu_reference || source == MetalActivationSource::gpu_ieee_bits,
                ErrorCode::invalid_argument,
                "Unknown Metal activation source");
        const bool gpu_activation = source == MetalActivationSource::gpu_ieee_bits;
        const auto format = tensor::detail::packed_activation_type(weight.type);
        require(format.has_value(), ErrorCode::unsupported, "Metal packed evaluate requires quantized weights");
        const auto projection = tensor::detail::projection_window(input.size(),
                                                                  weight.rows,
                                                                  weight.columns,
                                                                  range.first_row,
                                                                  range.rows,
                                                                  "Metal packed input or row origin",
                                                                  "Metal packed row interval");
        const auto rows = projection.rows;
        const auto storage = type_info(*format);
        const bool q8 = *format == DType::q8_0;
        const uint64_t blocks = projection.columns / storage.block_elements;
        const auto xbytes = checked_mul(blocks, storage.block_bytes);
        const auto ybytes = checked_mul(rows, sizeof(float));
        const auto original_bytes = gpu_activation ? input.size_bytes() : 0;
        const auto workspace = checked_add(checked_add(checked_add(xbytes, ybytes), sizeof(uint32_t)), original_bytes);
        require(
            workspace <= impl_->budget - impl_->resident, ErrorCode::resource_limit, "Metal packed workspace budget");
        require(xbytes <= impl_->device->maxBufferLength() && ybytes <= impl_->device->maxBufferLength(),
                ErrorCode::resource_limit,
                "Metal packed input/output buffer limit");
        std::vector<cpu::ActivationQ8_0> activation0;
        std::vector<cpu::ActivationQ8_K> activationk;
        std::span<const std::byte> activation;
        if (gpu_activation) {
            require(
                std::fegetround() == FE_TONEAREST, ErrorCode::unsupported, "GPU Q8 requires nearest-even host profile");
            for (float value : input) {
                require(std::isfinite(value), ErrorCode::numerical, "Metal nonfinite activation input");
            }
        } else if (q8) {
            auto value = cpu::quantize_activation_q8_0(input);
            if (!value) {
                fail_owned(std::move(value).error());
            }
            activation0 = std::move(*value);
            activation = std::as_bytes(std::span(activation0));
        } else {
            auto value = cpu::quantize_activation_q8_k(input);
            if (!value) {
                fail_owned(std::move(value).error());
            }
            activationk = std::move(*value);
            activation = std::as_bytes(std::span(activationk));
        }
        require(gpu_activation || activation.size() == xbytes, ErrorCode::bounds, "Metal packed activation ABI size");
        std::vector<float> output(rows);
        auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        require(static_cast<bool>(pool), ErrorCode::resource_limit, "Metal packed autorelease pool");
        if (gpu_activation) {
            activation_pipeline(*impl_);
        }
        packed_pipeline(*impl_);
        const bool native = weight.origin == 0 && blocks <= 256 &&
                            ybytes <= impl_->budget - impl_->resident - workspace && packed_native_pipelines(*impl_);
        auto domain = native ? buffer(*impl_, ybytes) : NS::SharedPtr<MTL::Buffer>{};
        auto x = buffer(*impl_, xbytes), y = buffer(*impl_, ybytes), status = buffer(*impl_, sizeof(uint32_t));
        NS::SharedPtr<MTL::Buffer> original;
        if (gpu_activation) {
            original = buffer(*impl_, original_bytes);
            std::memcpy(original->contents(), input.data(), input.size_bytes());
        } else {
            std::memcpy(x->contents(), activation.data(), activation.size());
        }
        *static_cast<uint32_t*>(status->contents()) = 0;
        const auto params = detail::packed_projection_parameters(weight.type, projection);
        auto command = NS::RetainPtr(impl_->queue->commandBuffer());
        require(static_cast<bool>(command), ErrorCode::resource_limit, "Metal packed command allocation");
        if (gpu_activation) {
            encode_activation(
                *impl_, command.get(), original.get(), x.get(), status.get(), static_cast<uint32_t>(blocks), *format);
        }
        if (native) {
            encode_packed_native(
                *impl_, command.get(), weight.buffer.get(), x.get(), y.get(), status.get(), domain.get(), params);
        } else {
            auto* encoder = command->computeCommandEncoder();
            require(encoder, ErrorCode::resource_limit, "Metal packed encoder allocation");
            encoder->setComputePipelineState(impl_->quantized_pipeline.get());
            encoder->setBuffer(weight.buffer.get(), weight.origin, 0);
            encoder->setBuffer(x.get(), 0, 1);
            encoder->setBuffer(y.get(), 0, 2);
            encoder->setBuffer(status.get(), 0, 3);
            encoder->setBytes(&params, sizeof(params), 4);
            encoder->dispatchThreadgroups(MTL::Size(rows, 1, 1), MTL::Size(impl_->quantized_threads, 1, 1));
            encoder->endEncoding();
        }
        submitted = true;
        command->commit();
        command->waitUntilCompleted();
        require_completed_command(command.get(), "Metal packed command");
        const auto flags = *static_cast<uint32_t*>(status->contents());
        if (gpu_activation && (flags & 2u) && !(flags & ~3u)) {
            input_rejected = true;
            fail(ErrorCode::numerical, "GPU Q8 activation scale or code rejected");
        }
        require(flags == 0, ErrorCode::numerical, "Metal packed nonfinite output");
        std::memcpy(output.data(), y->contents(), static_cast<size_t>(ybytes));
        for (float value : output) {
            require(std::isfinite(value), ErrorCode::numerical, "Metal packed invalid readback");
        }
        return output;
    });
    if (result || input_rejected) {
        isolation.succeeded();
    }
    return result;
}

// ReSharper disable once CppMemberFunctionMayBeConst
Result<void> MetalMatvec::enable_activation_simd() {
    auto result = attempt([&] {
        require(impl_ && !impl_->failed && impl_->resident == impl_->workspace_cache_limit && !impl_->qwen_fused_graph,
                ErrorCode::invalid_argument,
                "SIMD activation requires empty healthy unfused context");
        require(impl_->activation_available && impl_->activation_simd_available,
                ErrorCode::unsupported,
                "SIMD activation capability missing");
        // 先创建并验证完整新管线，失败时保留原配置和原管线，不提交命令。
        const auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        require(static_cast<bool>(pool), ErrorCode::resource_limit, "SIMD activation pipeline autorelease pool");
        const auto function =
            NS::TransferPtr(impl_->library->newFunction(string("engine_activation_q8_simd32_ieee_msl400_v1")));
        require(static_cast<bool>(function), ErrorCode::unsupported, "SIMD activation function missing");
        NS::Error* error = nullptr;
        auto pipeline = NS::TransferPtr(impl_->device->newComputePipelineState(function.get(), &error));
        require_created_pipeline(pipeline.get(), error, "Metal SIMD activation pipeline");
        require(pipeline->threadExecutionWidth() == 32 && pipeline->maxTotalThreadsPerThreadgroup() >= 64,
                ErrorCode::unsupported,
                "SIMD activation geometry unsupported");
        impl_->activation_pipeline = std::move(pipeline);
        impl_->activation_simd_enabled = true;
        return true;
    });
    if (!result) {
        return std::unexpected(std::move(result).error());
    }
    return {};
}

bool MetalMatvec::activation_simd_enabled() const noexcept {
    return impl_ && impl_->activation_simd_enabled;
}

bool MetalMatvec::has_activation_simd_kernel() const noexcept {
    return impl_ && impl_->activation_simd_available;
}

// ReSharper disable once CppMemberFunctionMayBeConst
Result<std::vector<std::byte>> MetalMatvec::quantize_activation_gpu(std::span<const float> input, DType format) {
    auto submitted = false, input_rejected = false;
    detail::SubmissionIsolation isolation(impl_ ? &impl_->failed : nullptr, submitted);
    auto result = attempt([&] {
        require(impl_ && !impl_->failed, ErrorCode::invalid_argument, "Metal executor moved or failed");
        require(
            format == DType::q8_0 || format == DType::q8_k, ErrorCode::invalid_argument, "Unknown GPU activation kind");
        require(std::fegetround() == FE_TONEAREST, ErrorCode::unsupported, "GPU Q8 requires nearest-even host profile");
        const auto storage = type_info(format);
        require(!input.empty() && input.size() <= UINT32_MAX && input.size() % storage.block_elements == 0,
                ErrorCode::invalid_argument,
                "GPU activation shape");
        for (const float value : input) {
            require(std::isfinite(value), ErrorCode::numerical, "Nonfinite GPU activation input");
        }
        const auto blocks = input.size() / storage.block_elements;
        const auto bytes = checked_mul(blocks, storage.block_bytes);
        const auto workspace = checked_add(checked_add(input.size_bytes(), bytes), sizeof(uint32_t));
        require(
            workspace <= impl_->budget - impl_->resident, ErrorCode::resource_limit, "GPU activation workspace budget");
        const auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        require(static_cast<bool>(pool), ErrorCode::resource_limit, "GPU activation autorelease pool");
        activation_pipeline(*impl_);
        const auto x = buffer(*impl_, input.size_bytes()), y = buffer(*impl_, bytes),
                   status = buffer(*impl_, sizeof(uint32_t));
        std::vector<std::byte> output(static_cast<size_t>(bytes));
        std::memcpy(x->contents(), input.data(), input.size_bytes());
        *static_cast<uint32_t*>(status->contents()) = 0;
        const auto command = NS::RetainPtr(impl_->queue->commandBuffer());
        require(static_cast<bool>(command), ErrorCode::resource_limit, "GPU activation command allocation");
        encode_activation(*impl_, command.get(), x.get(), y.get(), status.get(), static_cast<uint32_t>(blocks), format);
        submitted = true;
        command->commit();
        command->waitUntilCompleted();
        require_completed_command(command.get(), "GPU activation command");
        const auto flags = *static_cast<uint32_t*>(status->contents());
        if (flags == 2) {
            input_rejected = true;
            fail(ErrorCode::numerical, "GPU Q8 activation scale or code rejected");
        }
        require(flags == 0, ErrorCode::numerical, "GPU activation invalid status");
        std::memcpy(output.data(), y->contents(), output.size());
        return output;
    });
    if (result || input_rejected) {
        isolation.succeeded();
    }
    return result;
}

// ReSharper disable once CppMemberFunctionMayBeConst
MetalVector MetalMatvec::allocate_vector(uint64_t count) {
    require(impl_ && !impl_->failed, ErrorCode::invalid_argument, "Metal executor moved or failed");
    require(count > 0 && count <= UINT32_MAX, ErrorCode::invalid_argument, "Metal vector size");
    const auto bytes = checked_mul(count, 4);
    require(bytes <= impl_->budget - impl_->resident, ErrorCode::resource_limit, "Metal resident vector budget");
    auto out = std::make_unique<MetalVector::Impl>();
    out->context = impl_;
    out->count = count;
    out->buffer = buffer(*impl_, bytes);
    out->charge = bytes;
    impl_->resident += bytes;
    return MetalVector(std::move(out));
}

Result<MetalVector> MetalMatvec::upload_vector(std::span<const float> input) {
    return attempt([&] {
        require(impl_ && !impl_->failed, ErrorCode::invalid_argument, "Metal executor moved or failed");
        require(!input.empty() && input.size() <= UINT32_MAX, ErrorCode::invalid_argument, "Metal vector size");
        for (const float value : input) {
            require(std::isfinite(value), ErrorCode::numerical, "Metal vector nonfinite input");
        }
        const auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        require(static_cast<bool>(pool), ErrorCode::resource_limit, "Metal vector autorelease pool");
        auto output = allocate_vector(input.size());
        std::memcpy(output.impl_->buffer->contents(), input.data(), input.size_bytes());
        return output;
    });
}

// ReSharper disable once CppMemberFunctionMayBeConst
Result<std::vector<float>> MetalMatvec::download(const MetalVector& input) {
    auto result = attempt([&] {
        require(impl_ && !impl_->failed && input.impl_ && input.impl_->context == impl_,
                ErrorCode::invalid_argument,
                "Metal vector belongs to another, empty or failed executor");
        std::vector<float> output(static_cast<size_t>(input.impl_->count));
        std::memcpy(output.data(), input.impl_->buffer->contents(), output.size() * sizeof(float));
        for (const float value : output) {
            require(std::isfinite(value), ErrorCode::numerical, "Metal resident vector nonfinite data");
        }
        return output;
    });
    if (!result && result.error().code == ErrorCode::numerical && impl_) {
        impl_->failed = true;
    }
    return result;
}

Result<MetalVector> MetalMatvec::project(const MetalMatrix& matrix, const MetalVector& input, MetalMatvecRange range) {
    auto submitted = false;
    detail::SubmissionIsolation isolation(impl_ ? &impl_->failed : nullptr, submitted);
    auto result = attempt([&] {
        require(impl_ && !impl_->failed && matrix.impl_ && matrix.impl_->context == impl_ && input.impl_ &&
                    input.impl_->context == impl_,
                ErrorCode::invalid_argument,
                "Metal device projection ownership/state");
        const auto& weight = *matrix.impl_;
        require(weight.type == DType::f32 || weight.type == DType::bf16,
                ErrorCode::unsupported,
                "Metal resident floating projection requires F32/BF16");
        const auto projection = tensor::detail::projection_window(input.size(),
                                                                  weight.rows,
                                                                  weight.columns,
                                                                  range.first_row,
                                                                  range.rows,
                                                                  "Metal resident projection shape/origin",
                                                                  "Metal resident row range");
        const auto rows = projection.rows;
        const auto order = range.order;
        const bool arm16 = order == tensor::ProjectionOrder::arm_fma16;
        require(arm16 || detail::dense_arm64(order),
                ErrorCode::unsupported,
                "Metal resident projection requires ARM16/64 FMA profile");
        if (arm16) {
            require(std::fegetround() == FE_TONEAREST,
                    ErrorCode::unsupported,
                    "Metal ARM16 requires nearest-even host profile");
            require(impl_->matvec16_available, ErrorCode::unsupported, "MSL4 ARM16 matvec entrypoint missing");
        }
        const auto workspace = checked_add(checked_mul(rows, 4), sizeof(uint32_t));
        require(
            workspace <= impl_->budget - impl_->resident, ErrorCode::resource_limit, "Metal resident output budget");
        const auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        require(static_cast<bool>(pool), ErrorCode::resource_limit, "Metal resident submit autorelease pool");
        if (arm16) {
            matvec16_pipeline(*impl_);
        }
        const bool native = arm16 && projection.columns <= 4096 &&
                            checked_mul(rows, 4) <= impl_->budget - impl_->resident - workspace &&
                            matvec16_native_pipelines(*impl_);
        auto output = allocate_vector(rows);
        const auto status = buffer(*impl_, sizeof(uint32_t));
        const auto domain = native ? buffer(*impl_, checked_mul(rows, 4)) : NS::SharedPtr<MTL::Buffer>{};
        *static_cast<uint32_t*>(status->contents()) = 0;
        const auto params = detail::dense_projection_parameters(weight.type, projection, order);
        const auto command = NS::RetainPtr(impl_->queue->commandBuffer());
        require(static_cast<bool>(command), ErrorCode::resource_limit, "Metal resident command allocation");
        if (native) {
            encode_matvec16_native(*impl_,
                                   command.get(),
                                   weight.buffer.get(),
                                   input.impl_->buffer.get(),
                                   output.impl_->buffer.get(),
                                   status.get(),
                                   domain.get(),
                                   params);
        } else {
            auto* encoder = command->computeCommandEncoder();
            require(encoder, ErrorCode::resource_limit, "Metal resident encoder allocation");
            encoder->setComputePipelineState(arm16 ? impl_->matvec16_pipeline.get() : impl_->pipeline.get());
            encoder->setBuffer(weight.buffer.get(), 0, 0);
            encoder->setBuffer(input.impl_->buffer.get(), 0, 1);
            encoder->setBuffer(output.impl_->buffer.get(), 0, 2);
            encoder->setBuffer(status.get(), 0, 3);
            encoder->setBytes(&params, sizeof(params), 4);
            if (arm16) {
                encoder->dispatchThreads(MTL::Size(rows, 1, 1), MTL::Size(std::min<uint64_t>(64, rows), 1, 1));
            } else {
                encoder->dispatchThreadgroups(MTL::Size(rows, 1, 1), MTL::Size(64, 1, 1));
            }
            encoder->endEncoding();
        }
        submitted = true;
        command->commit();
        command->waitUntilCompleted();
        require_completed_command(command.get(), "Metal resident command");
        require(*static_cast<uint32_t*>(status->contents()) == 0,
                ErrorCode::numerical,
                "Metal resident projection nonfinite output");
        return output;
    });
    if (result) {
        isolation.succeeded();
    }
    return result;
}

Result<MetalVector>
MetalMatvec::project_packed_gpu(const MetalMatrix& matrix, const MetalVector& input, MetalQuantizedRange range) {
    auto submitted = false, input_rejected = false;
    detail::SubmissionIsolation isolation(impl_ ? &impl_->failed : nullptr, submitted);
    auto result = attempt([&] {
        require(impl_ && !impl_->failed && matrix.impl_ && matrix.impl_->context == impl_ && input.impl_ &&
                    input.impl_->context == impl_,
                ErrorCode::invalid_argument,
                "Metal resident packed ownership/state");
        const auto& weight = *matrix.impl_;
        const auto format = tensor::detail::packed_activation_type(weight.type);
        require(format.has_value(), ErrorCode::unsupported, "Metal resident packed format");
        require(std::fegetround() == FE_TONEAREST, ErrorCode::unsupported, "GPU Q8 requires nearest-even host profile");
        const auto projection = tensor::detail::projection_window(input.size(),
                                                                  weight.rows,
                                                                  weight.columns,
                                                                  range.first_row,
                                                                  range.rows,
                                                                  "Metal resident packed shape/origin",
                                                                  "Metal resident packed row range");
        const auto rows = projection.rows;
        const auto storage = type_info(*format);
        const auto blocks = projection.columns / storage.block_elements;
        const auto xbytes = checked_mul(blocks, storage.block_bytes);
        const auto workspace = checked_add(checked_add(xbytes, checked_mul(rows, 4)), sizeof(uint32_t));
        require(
            workspace <= impl_->budget - impl_->resident, ErrorCode::resource_limit, "Metal resident packed budget");
        const auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        require(static_cast<bool>(pool), ErrorCode::resource_limit, "Metal resident packed autorelease pool");
        activation_pipeline(*impl_);
        packed_pipeline(*impl_);
        const bool native = blocks <= 256 && checked_mul(rows, 4) <= impl_->budget - impl_->resident - workspace &&
                            packed_native_pipelines(*impl_);
        const auto domain = native ? buffer(*impl_, checked_mul(rows, 4)) : NS::SharedPtr<MTL::Buffer>{};
        auto output = allocate_vector(rows);
        const auto temporary = buffer(*impl_, xbytes);
        const auto status = buffer(*impl_, sizeof(uint32_t));
        *static_cast<uint32_t*>(status->contents()) = 0;
        const auto params = detail::packed_projection_parameters(weight.type, projection);
        const auto command = NS::RetainPtr(impl_->queue->commandBuffer());
        require(static_cast<bool>(command), ErrorCode::resource_limit, "Metal resident packed command allocation");
        encode_activation(*impl_,
                          command.get(),
                          input.impl_->buffer.get(),
                          temporary.get(),
                          status.get(),
                          static_cast<uint32_t>(blocks),
                          *format);
        if (native) {
            encode_packed_native(*impl_,
                                 command.get(),
                                 weight.buffer.get(),
                                 temporary.get(),
                                 output.impl_->buffer.get(),
                                 status.get(),
                                 domain.get(),
                                 params);
        } else {
            auto* encoder = command->computeCommandEncoder();
            require(encoder, ErrorCode::resource_limit, "Metal resident packed encoder allocation");
            encoder->setComputePipelineState(impl_->quantized_pipeline.get());
            encoder->setBuffer(weight.buffer.get(), 0, 0);
            encoder->setBuffer(temporary.get(), 0, 1);
            encoder->setBuffer(output.impl_->buffer.get(), 0, 2);
            encoder->setBuffer(status.get(), 0, 3);
            encoder->setBytes(&params, sizeof(params), 4);
            encoder->dispatchThreadgroups(MTL::Size(rows, 1, 1), MTL::Size(impl_->quantized_threads, 1, 1));
            encoder->endEncoding();
        }
        submitted = true;
        command->commit();
        command->waitUntilCompleted();
        require_completed_command(command.get(), "Metal resident packed command");
        const auto flags = *static_cast<uint32_t*>(status->contents());
        if ((flags & 2u) && !(flags & ~3u)) {
            input_rejected = true;
            fail(ErrorCode::numerical, "GPU Q8 activation scale or code rejected");
        }
        require(flags == 0, ErrorCode::numerical, "Metal resident packed nonfinite output");
        return output;
    });
    if (result || input_rejected) {
        isolation.succeeded();
    }
    return result;
}

Result<MetalVector> MetalMatvec::rms_norm(const MetalVector& input, const MetalVector* weight,
                                          tensor::RmsOptions options, MetalRmsDiagnostics* diagnostics) {
    auto submitted = false;
    detail::SubmissionIsolation isolation(impl_ ? &impl_->failed : nullptr, submitted);
    auto result = attempt([&] {
        require(impl_ && !impl_->failed && input.impl_ && input.impl_->context == impl_,
                ErrorCode::invalid_argument,
                "Metal RMS input ownership/state");
        require(std::isfinite(options.epsilon) && options.epsilon > 0,
                ErrorCode::invalid_argument,
                "Metal RMS positive finite epsilon required");
        require(options.gain == tensor::RmsGain::ordinary || (options.gain == tensor::RmsGain::centered && weight),
                ErrorCode::invalid_argument,
                "Metal RMS unknown gain");
        require(detail::ieee_rms_math(options.math), ErrorCode::invalid_argument, "Metal RMS unknown reduction");
        require(!weight || (weight->impl_ && weight->impl_->context == impl_ && weight->size() == input.size()),
                ErrorCode::invalid_argument,
                "Metal RMS gain shape/ownership");
        require(
            std::fegetround() == FE_TONEAREST, ErrorCode::unsupported, "Metal RMS requires nearest-even host profile");
        const auto workspace =
            checked_add(checked_mul(input.size(), 4), sizeof(uint32_t) + sizeof(MetalRmsDiagnostics));
        require(workspace <= impl_->budget - impl_->resident, ErrorCode::resource_limit, "Metal RMS workspace budget");
        const auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        require(static_cast<bool>(pool), ErrorCode::resource_limit, "Metal RMS autorelease pool");
        rms_pipeline(*impl_);
        auto output = allocate_vector(input.size());
        const auto status = buffer(*impl_, sizeof(uint32_t)), diagnostic = buffer(*impl_, sizeof(MetalRmsDiagnostics));
        *static_cast<uint32_t*>(status->contents()) = 0;
        const auto params = detail::ieee_rms_parameters(
            static_cast<uint32_t>(input.size()), detail::rms_gain_code(weight != nullptr, options.gain), options);
        const auto command = NS::RetainPtr(impl_->queue->commandBuffer());
        require(static_cast<bool>(command), ErrorCode::resource_limit, "Metal RMS command allocation");
        auto* encoder = command->computeCommandEncoder();
        require(encoder, ErrorCode::resource_limit, "Metal RMS encoder allocation");
        encoder->setComputePipelineState(impl_->rms_pipeline.get());
        encoder->setBuffer(input.impl_->buffer.get(), 0, 0);
        encoder->setBuffer(weight ? weight->impl_->buffer.get() : input.impl_->buffer.get(), 0, 1);
        encoder->setBuffer(output.impl_->buffer.get(), 0, 2);
        encoder->setBuffer(status.get(), 0, 3);
        encoder->setBytes(params.data(), sizeof(params), 4);
        encoder->setBuffer(diagnostic.get(), 0, 5);
        encoder->dispatchThreadgroups(MTL::Size(1, 1, 1), MTL::Size(64, 1, 1));
        encoder->endEncoding();
        submitted = true;
        command->commit();
        command->waitUntilCompleted();
        require_completed_command(command.get(), "Metal RMS command");
        require(*static_cast<uint32_t*>(status->contents()) == 0,
                ErrorCode::numerical,
                "Metal RMS nonfinite arithmetic/output");
        if (diagnostics) {
            std::memcpy(diagnostics, diagnostic->contents(), sizeof(MetalRmsDiagnostics));
        }
        return output;
    });
    if (result) {
        isolation.succeeded();
    }
    return result;
}

Result<MetalVector> MetalMatvec::zeros(uint64_t count) {
    auto submitted = false;
    detail::SubmissionIsolation isolation(impl_ ? &impl_->failed : nullptr, submitted);
    auto result = attempt([&] {
        require(impl_ && !impl_->failed, ErrorCode::invalid_argument, "Metal zero vector executor moved or failed");
        require(count > 0 && count <= UINT32_MAX, ErrorCode::invalid_argument, "Metal zero vector element count");
        const auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        require(static_cast<bool>(pool), ErrorCode::resource_limit, "Metal zero vector autorelease pool");
        auto output = allocate_vector(count);
        const auto command = NS::RetainPtr(impl_->queue->commandBuffer());
        require(static_cast<bool>(command), ErrorCode::resource_limit, "Metal zero vector command allocation");
        auto* encoder = command->blitCommandEncoder();
        require(encoder, ErrorCode::resource_limit, "Metal zero vector blit allocation");
        encoder->fillBuffer(output.impl_->buffer.get(), NS::Range(0, checked_mul(count, 4)), 0);
        encoder->endEncoding();
        submitted = true;
        command->commit();
        command->waitUntilCompleted();
        require_completed_command(command.get(), "Metal zero vector command");
        return output;
    });
    if (result) {
        isolation.succeeded();
    }
    return result;
}

// ReSharper disable once CppMemberFunctionMayBeConst
Result<uint32_t> MetalMatvec::argmax(const MetalVector& input) {
    auto submitted = false;
    detail::SubmissionIsolation isolation(impl_ ? &impl_->failed : nullptr, submitted);
    auto result = attempt([&] {
        require(impl_ && !impl_->failed && input.impl_ && input.impl_->context == impl_,
                ErrorCode::invalid_argument,
                "Metal argmax ownership/state");
        require(input.size() && input.size() <= UINT32_MAX, ErrorCode::invalid_argument, "Metal argmax input count");
        require(has_argmax_kernel(), ErrorCode::unsupported, "MSL4 argmax entrypoints missing");
        const uint64_t groups = (input.size() - 1) / 256 + 1, partial_bytes = checked_mul(groups, 8);
        const auto workspace = checked_add(partial_bytes, 8);
        require(workspace <= impl_->budget - impl_->resident && partial_bytes <= impl_->device->maxBufferLength(),
                ErrorCode::resource_limit,
                "Metal argmax workspace budget");
        const auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        require(static_cast<bool>(pool), ErrorCode::resource_limit, "Metal argmax autorelease pool");
        argmax_pipelines(*impl_);
        const auto partials = buffer(*impl_, partial_bytes), output = buffer(*impl_, 4), status = buffer(*impl_, 4);
        *static_cast<uint32_t*>(status->contents()) = 0;
        const ArgmaxParams params{static_cast<uint32_t>(input.size()), {0, 0, 0, 0, 0, 0, 0}};
        const auto command = NS::RetainPtr(impl_->queue->commandBuffer());
        require(static_cast<bool>(command), ErrorCode::resource_limit, "Metal argmax command allocation");
        auto* tiles = command->computeCommandEncoder();
        require(tiles, ErrorCode::resource_limit, "Metal argmax tile encoder allocation");
        tiles->setComputePipelineState(impl_->argmax_pipelines[0].get());
        tiles->setBuffer(input.impl_->buffer.get(), 0, 0);
        tiles->setBuffer(partials.get(), 0, 1);
        tiles->setBuffer(status.get(), 0, 2);
        tiles->setBytes(&params, sizeof(params), 3);
        tiles->dispatchThreadgroups(MTL::Size(groups, 1, 1), MTL::Size(64, 1, 1));
        tiles->endEncoding();
        auto* final = command->computeCommandEncoder();
        require(final, ErrorCode::resource_limit, "Metal argmax final encoder allocation");
        final->setComputePipelineState(impl_->argmax_pipelines[1].get());
        final->setBuffer(partials.get(), 0, 0);
        final->setBuffer(output.get(), 0, 1);
        final->setBuffer(status.get(), 0, 2);
        final->setBytes(&params, sizeof(params), 3);
        final->dispatchThreadgroups(MTL::Size(1, 1, 1), MTL::Size(1, 1, 1));
        final->endEncoding();
        submitted = true;
        command->commit();
        command->waitUntilCompleted();
        require_completed_command(command.get(), "Metal argmax command");
        require(*static_cast<uint32_t*>(status->contents()) == 0, ErrorCode::numerical, "Metal argmax nonfinite input");
        const uint32_t index = *static_cast<const uint32_t*>(output->contents());
        require(index < input.size(), ErrorCode::numerical, "Metal argmax invalid device index");
        return index;
    });
    if (result) {
        isolation.succeeded();
    }
    return result;
}

Result<MetalVector> MetalMatvec::embedding(const MetalMatrix& matrix, uint64_t row) {
    return embedding_row(matrix, row, false);
}

Result<MetalVector> MetalMatvec::embedding_q8_0(const MetalMatrix& matrix, uint64_t row) {
    return embedding_row(matrix, row, true);
}

Result<MetalVector> MetalMatvec::embedding_row(const MetalMatrix& matrix, uint64_t row, bool q8) {
    auto submitted = false;
    detail::SubmissionIsolation isolation(impl_ ? &impl_->failed : nullptr, submitted);
    auto result = attempt([&] {
        require(impl_ && !impl_->failed && matrix.impl_ && matrix.impl_->context == impl_,
                ErrorCode::invalid_argument,
                "Metal embedding weight ownership/state");
        const auto& weight = *matrix.impl_;
        require(q8 ? weight.type == DType::q8_0 : (weight.type == DType::f32 || weight.type == DType::bf16),
                ErrorCode::unsupported,
                "Metal embedding selected storage format");
        require(!q8 || std::fegetround() == FE_TONEAREST,
                ErrorCode::unsupported,
                "Metal Q8 embedding requires nearest-even host profile");
        require(row < weight.rows, ErrorCode::bounds, "Metal embedding row out of bounds");
        const auto workspace = checked_add(checked_mul(weight.columns, 4), sizeof(uint32_t));
        require(workspace <= impl_->budget - impl_->resident,
                ErrorCode::resource_limit,
                "Metal embedding workspace budget");
        const auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        require(static_cast<bool>(pool), ErrorCode::resource_limit, "Metal embedding autorelease pool");
        if (q8) {
            q8_embedding_pipeline(*impl_);
        } else {
            embedding_pipeline(*impl_);
        }
        auto output = allocate_vector(weight.columns);
        auto status = buffer(*impl_, sizeof(uint32_t));
        *static_cast<uint32_t*>(status->contents()) = 0;
        const EmbeddingParams params{static_cast<uint32_t>(weight.columns),
                                     static_cast<uint32_t>(row),
                                     static_cast<uint32_t>(weight.type == DType::bf16),
                                     {0, 0, 0, 0, 0}};
        const auto command = NS::RetainPtr(impl_->queue->commandBuffer());
        require(static_cast<bool>(command), ErrorCode::resource_limit, "Metal embedding command allocation");
        auto* encoder = command->computeCommandEncoder();
        require(encoder, ErrorCode::resource_limit, "Metal embedding encoder allocation");
        encoder->setComputePipelineState(q8 ? impl_->q8_embedding_pipeline.get() : impl_->embedding_pipeline.get());
        encoder->setBuffer(weight.buffer.get(), 0, 0);
        encoder->setBuffer(output.impl_->buffer.get(), 0, 1);
        encoder->setBuffer(status.get(), 0, 2);
        encoder->setBytes(&params, sizeof(params), 3);
        encoder->dispatchThreadgroups(MTL::Size((weight.columns + 63) / 64, 1, 1), MTL::Size(64, 1, 1));
        encoder->endEncoding();
        submitted = true;
        command->commit();
        command->waitUntilCompleted();
        require_completed_command(command.get(), "Metal embedding command");
        require(
            *static_cast<uint32_t*>(status->contents()) == 0, ErrorCode::numerical, "Metal embedding nonfinite output");
        return output;
    });
    if (result) {
        isolation.succeeded();
    }
    return result;
}

Result<MetalVector> MetalMatvec::binary(const MetalVector& left, const MetalVector& right, tensor::BinaryOp operation) {
    return pointwise(left, right, detail::binary_f32_code(operation), 0);
}

Result<MetalVector> MetalMatvec::scale(const MetalVector& input, float factor) {
    return pointwise(input, input, 2, factor);
}

Result<MetalVector>
MetalMatvec::fused_multiply_add(const MetalVector& left, const MetalVector& right, const MetalVector& addend) {
    auto submitted = false;
    detail::SubmissionIsolation isolation(impl_ ? &impl_->failed : nullptr, submitted);
    auto result = attempt([&] {
        require(impl_ && !impl_->failed && left.impl_ && right.impl_ && addend.impl_ && left.impl_->context == impl_ &&
                    right.impl_->context == impl_ && addend.impl_->context == impl_ && left.size() == right.size() &&
                    left.size() == addend.size(),
                ErrorCode::invalid_argument,
                "Metal FMA input ownership/shape/state");
        require(std::fegetround() == FE_TONEAREST, ErrorCode::unsupported, "Metal FMA requires nearest-even profile");
        const auto workspace = checked_add(checked_mul(left.size(), 4), sizeof(uint32_t));
        require(workspace <= impl_->budget - impl_->resident, ErrorCode::resource_limit, "Metal FMA workspace budget");
        const auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        require(static_cast<bool>(pool), ErrorCode::resource_limit, "Metal FMA autorelease pool");
        fma_pipeline(*impl_);
        auto output = allocate_vector(left.size());
        const auto status = buffer(*impl_, sizeof(uint32_t));
        *static_cast<uint32_t*>(status->contents()) = 0;
        const FusedParams params{static_cast<uint32_t>(left.size()), {0, 0, 0, 0, 0, 0, 0}};
        const auto command = NS::RetainPtr(impl_->queue->commandBuffer());
        require(static_cast<bool>(command), ErrorCode::resource_limit, "Metal FMA command allocation");
        auto* encoder = command->computeCommandEncoder();
        require(encoder, ErrorCode::resource_limit, "Metal FMA encoder allocation");
        encoder->setComputePipelineState(impl_->fma_pipeline.get());
        encoder->setBuffer(left.impl_->buffer.get(), 0, 0);
        encoder->setBuffer(right.impl_->buffer.get(), 0, 1);
        encoder->setBuffer(addend.impl_->buffer.get(), 0, 2);
        encoder->setBuffer(output.impl_->buffer.get(), 0, 3);
        encoder->setBuffer(status.get(), 0, 4);
        encoder->setBytes(&params, sizeof(params), 5);
        encoder->dispatchThreadgroups(MTL::Size((left.size() + 63) / 64, 1, 1), MTL::Size(64, 1, 1));
        encoder->endEncoding();
        submitted = true;
        command->commit();
        command->waitUntilCompleted();
        require_completed_command(command.get(), "Metal FMA command");
        require(*static_cast<uint32_t*>(status->contents()) == 0, ErrorCode::numerical, "Metal FMA nonfinite result");
        return output;
    });
    if (result) {
        isolation.succeeded();
    }
    return result;
}

Result<MetalVector>
MetalMatvec::half_fused_multiply_add(const MetalVector& left, const MetalVector& right, const MetalVector& addend) {
    auto submitted = false;
    detail::SubmissionIsolation isolation(impl_ ? &impl_->failed : nullptr, submitted);
    auto result = attempt([&] {
        require(impl_ && !impl_->failed && left.impl_ && right.impl_ && addend.impl_ && left.impl_->context == impl_ &&
                    right.impl_->context == impl_ && addend.impl_->context == impl_ && left.size() == right.size() &&
                    left.size() == addend.size(),
                ErrorCode::invalid_argument,
                "Metal F16 FMA input ownership/shape/state");
        require(
            std::fegetround() == FE_TONEAREST, ErrorCode::unsupported, "Metal F16 FMA requires nearest-even profile");
        const auto workspace = checked_add(checked_mul(left.size(), 4), sizeof(uint32_t));
        require(
            workspace <= impl_->budget - impl_->resident, ErrorCode::resource_limit, "Metal F16 FMA workspace budget");
        const auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        require(static_cast<bool>(pool), ErrorCode::resource_limit, "Metal F16 FMA autorelease pool");
        half_fma_pipeline(*impl_);
        auto output = allocate_vector(left.size());
        const auto status = buffer(*impl_, sizeof(uint32_t));
        *static_cast<uint32_t*>(status->contents()) = 0;
        const FusedParams params{static_cast<uint32_t>(left.size()), {0, 0, 0, 0, 0, 0, 0}};
        const auto command = NS::RetainPtr(impl_->queue->commandBuffer());
        require(static_cast<bool>(command), ErrorCode::resource_limit, "Metal F16 FMA command allocation");
        auto* encoder = command->computeCommandEncoder();
        require(encoder, ErrorCode::resource_limit, "Metal F16 FMA encoder allocation");
        encoder->setComputePipelineState(impl_->half_fma_pipeline.get());
        encoder->setBuffer(left.impl_->buffer.get(), 0, 0);
        encoder->setBuffer(right.impl_->buffer.get(), 0, 1);
        encoder->setBuffer(addend.impl_->buffer.get(), 0, 2);
        encoder->setBuffer(output.impl_->buffer.get(), 0, 3);
        encoder->setBuffer(status.get(), 0, 4);
        encoder->setBytes(&params, sizeof(params), 5);
        encoder->dispatchThreadgroups(MTL::Size((left.size() + 63) / 64, 1, 1), MTL::Size(64, 1, 1));
        encoder->endEncoding();
        submitted = true;
        command->commit();
        command->waitUntilCompleted();
        require_completed_command(command.get(), "Metal F16 FMA command");
        require(
            *static_cast<uint32_t*>(status->contents()) == 0, ErrorCode::numerical, "Metal F16 FMA nonfinite result");
        return output;
    });
    if (result) {
        isolation.succeeded();
    }
    return result;
}

bool MetalMatvec::has_half_fma_kernel() const noexcept {
    return impl_ && impl_->half_fma_available;
}

std::string_view MetalMatvec::half_fma_math_profile() const noexcept {
    return has_half_fma_kernel() ? metal_half_fma_math_profile : std::string_view{};
}

Result<MetalVector> MetalMatvec::half_dot_rows(const MetalVector& matrix, const MetalVector& vector, uint64_t rows) {
    auto submitted = false;
    detail::SubmissionIsolation isolation(impl_ ? &impl_->failed : nullptr, submitted);
    auto result = attempt([&] {
        require(impl_ && !impl_->failed && matrix.impl_ && vector.impl_ && matrix.impl_->context == impl_ &&
                    vector.impl_->context == impl_ && rows > 0 && rows <= UINT32_MAX &&
                    checked_mul(rows, vector.size()) == matrix.size(),
                ErrorCode::invalid_argument,
                "Metal F16 dot input ownership/shape/state");
        require(std::fegetround() == FE_TONEAREST, ErrorCode::unsupported, "Metal F16 dot requires nearest-even");
        const auto workspace = checked_add(checked_mul(rows, 4), sizeof(uint32_t));
        require(
            workspace <= impl_->budget - impl_->resident, ErrorCode::resource_limit, "Metal F16 dot workspace budget");
        const auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        require(static_cast<bool>(pool), ErrorCode::resource_limit, "Metal F16 dot autorelease pool");
        half_dot_pipeline(*impl_);
        auto output = allocate_vector(rows);
        const auto status = buffer(*impl_, sizeof(uint32_t));
        *static_cast<uint32_t*>(status->contents()) = 0;
        const HalfDotParams params{
            static_cast<uint32_t>(rows), static_cast<uint32_t>(vector.size()), {0, 0, 0, 0, 0, 0}};
        const auto command = NS::RetainPtr(impl_->queue->commandBuffer());
        require(static_cast<bool>(command), ErrorCode::resource_limit, "Metal F16 dot command allocation");
        auto* encoder = command->computeCommandEncoder();
        require(encoder, ErrorCode::resource_limit, "Metal F16 dot encoder allocation");
        encoder->setComputePipelineState(impl_->half_dot_pipeline.get());
        encoder->setBuffer(matrix.impl_->buffer.get(), 0, 0);
        encoder->setBuffer(vector.impl_->buffer.get(), 0, 1);
        encoder->setBuffer(output.impl_->buffer.get(), 0, 2);
        encoder->setBuffer(status.get(), 0, 3);
        encoder->setBytes(&params, sizeof(params), 4);
        encoder->dispatchThreadgroups(MTL::Size((rows + 63) / 64, 1, 1), MTL::Size(64, 1, 1));
        encoder->endEncoding();
        submitted = true;
        command->commit();
        command->waitUntilCompleted();
        require_completed_command(command.get(), "Metal F16 dot command");
        require(
            *static_cast<uint32_t*>(status->contents()) == 0, ErrorCode::numerical, "Metal F16 dot nonfinite stage");
        return output;
    });
    if (result) {
        isolation.succeeded();
    }
    return result;
}

bool MetalMatvec::has_half_dot_kernel() const noexcept {
    return impl_ && impl_->half_dot_available;
}

std::string_view MetalMatvec::half_dot_math_profile() const noexcept {
    return has_half_dot_kernel() ? metal_half_dot_math_profile : std::string_view{};
}

Result<MetalVector> MetalMatvec::rope_table(const MetalVector& input, const MetalVector& phases, uint64_t head_dim,
                                            uint64_t rotary, uint64_t position, tensor::RotaryProducts products) {
    const bool arm = products == tensor::RotaryProducts::fused;
    auto submitted = false;
    detail::SubmissionIsolation isolation(impl_ ? &impl_->failed : nullptr, submitted);
    auto result = attempt([&] {
        require(impl_ && !impl_->failed && input.impl_ && input.impl_->context == impl_ && phases.impl_ &&
                    phases.impl_->context == impl_,
                ErrorCode::invalid_argument,
                "Metal RoPE input/table ownership/state");
        require(head_dim > 0 && head_dim <= UINT32_MAX && input.size() % head_dim == 0 && rotary > 0 &&
                    rotary <= head_dim && rotary % 2 == 0 && phases.size() % rotary == 0 &&
                    position < phases.size() / rotary,
                ErrorCode::invalid_argument,
                "Metal RoPE shape/table/position");
        require(
            std::fegetround() == FE_TONEAREST, ErrorCode::unsupported, "Metal RoPE requires nearest-even host profile");
        require(arm || products == tensor::RotaryProducts::separate,
                ErrorCode::invalid_argument,
                "Metal RoPE product ordering");
        const auto workspace = checked_add(checked_mul(input.size(), 4), sizeof(uint32_t));
        require(workspace <= impl_->budget - impl_->resident, ErrorCode::resource_limit, "Metal RoPE workspace budget");
        const auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        require(static_cast<bool>(pool), ErrorCode::resource_limit, "Metal RoPE autorelease pool");
        rope_pipeline(*impl_, arm);
        auto output = allocate_vector(input.size());
        const auto status = buffer(*impl_, sizeof(uint32_t));
        *static_cast<uint32_t*>(status->contents()) = 0;
        const RotaryParams params{static_cast<uint32_t>(input.size()),
                                  static_cast<uint32_t>(head_dim),
                                  static_cast<uint32_t>(rotary),
                                  static_cast<uint32_t>(position * rotary),
                                  {0, 0, 0, 0}};
        const auto command = NS::RetainPtr(impl_->queue->commandBuffer());
        require(static_cast<bool>(command), ErrorCode::resource_limit, "Metal RoPE command allocation");
        auto* encoder = command->computeCommandEncoder();
        require(encoder, ErrorCode::resource_limit, "Metal RoPE encoder allocation");
        encoder->setComputePipelineState((arm ? impl_->arm_rope_pipeline : impl_->rope_pipeline).get());
        encoder->setBuffer(input.impl_->buffer.get(), 0, 0);
        encoder->setBuffer(phases.impl_->buffer.get(), 0, 1);
        encoder->setBuffer(output.impl_->buffer.get(), 0, 2);
        encoder->setBuffer(status.get(), 0, 3);
        encoder->setBytes(&params, sizeof(params), 4);
        encoder->dispatchThreadgroups(MTL::Size((input.size() + 63) / 64, 1, 1), MTL::Size(64, 1, 1));
        encoder->endEncoding();
        submitted = true;
        command->commit();
        command->waitUntilCompleted();
        require_completed_command(command.get(), "Metal RoPE command");
        require(*static_cast<uint32_t*>(status->contents()) == 0,
                ErrorCode::numerical,
                "Metal RoPE nonfinite arithmetic/output");
        return output;
    });
    if (result) {
        isolation.succeeded();
    }
    return result;
}

bool MetalMatvec::has_arm_rope_kernel() const noexcept {
    return impl_ && impl_->arm_rope_available;
}

std::string_view MetalMatvec::arm_rope_math_profile() const noexcept {
    return has_arm_rope_kernel() ? "msl400-rope-half-split-arm-f32-fma-uploaded-phases-v1" : std::string_view{};
}

Result<MetalVector>
MetalMatvec::pointwise(const MetalVector& left, const MetalVector& right, uint32_t operation, float scalar) {
    auto submitted = false;
    detail::SubmissionIsolation isolation(impl_ ? &impl_->failed : nullptr, submitted);
    auto result = attempt([&] {
        require(operation <= 2, ErrorCode::invalid_argument, "Metal unknown pointwise operation");
        require(impl_ && !impl_->failed && left.impl_ && left.impl_->context == impl_ && right.impl_ &&
                    right.impl_->context == impl_ && left.size() == right.size(),
                ErrorCode::invalid_argument,
                "Metal pointwise input ownership/shape/state");
        require(operation != 2 || std::isfinite(scalar), ErrorCode::invalid_argument, "Metal nonfinite scale factor");
        require(std::fegetround() == FE_TONEAREST,
                ErrorCode::unsupported,
                "Metal pointwise requires nearest-even host profile");
        const auto workspace = checked_add(checked_mul(left.size(), 4), sizeof(uint32_t));
        require(workspace <= impl_->budget - impl_->resident,
                ErrorCode::resource_limit,
                "Metal pointwise workspace budget");
        const auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        require(static_cast<bool>(pool), ErrorCode::resource_limit, "Metal pointwise autorelease pool");
        pointwise_pipeline(*impl_);
        auto output = allocate_vector(left.size());
        const auto status = buffer(*impl_, sizeof(uint32_t));
        *static_cast<uint32_t*>(status->contents()) = 0;
        const PointwiseParams params{
            static_cast<uint32_t>(left.size()), operation, std::bit_cast<uint32_t>(scalar), {0, 0, 0, 0, 0}};
        const auto command = NS::RetainPtr(impl_->queue->commandBuffer());
        require(static_cast<bool>(command), ErrorCode::resource_limit, "Metal pointwise command allocation");
        auto* encoder = command->computeCommandEncoder();
        require(encoder, ErrorCode::resource_limit, "Metal pointwise encoder allocation");
        encoder->setComputePipelineState(impl_->pointwise_pipeline.get());
        encoder->setBuffer(left.impl_->buffer.get(), 0, 0);
        encoder->setBuffer(right.impl_->buffer.get(), 0, 1);
        encoder->setBuffer(output.impl_->buffer.get(), 0, 2);
        encoder->setBuffer(status.get(), 0, 3);
        encoder->setBytes(&params, sizeof(params), 4);
        encoder->dispatchThreadgroups(MTL::Size((left.size() + 63) / 64, 1, 1), MTL::Size(64, 1, 1));
        encoder->endEncoding();
        submit_and_check_status(command.get(),
                                status.get(),
                                submitted,
                                "Metal pointwise command",
                                "Metal pointwise nonfinite arithmetic/output");
        return output;
    });
    if (result) {
        isolation.succeeded();
    }
    return result;
}

bool MetalMatvec::has_head_split_kernel() const noexcept {
    return impl_ && impl_->head_split_available;
}

Result<std::pair<MetalVector, MetalVector>>
MetalMatvec::split_halves(const MetalVector& input, uint32_t heads, uint32_t head_dim) {
    auto submitted = false;
    detail::SubmissionIsolation isolation(impl_ ? &impl_->failed : nullptr, submitted);
    auto result = attempt([&] {
        require(impl_ && !impl_->failed && input.impl_ && input.impl_->context == impl_,
                ErrorCode::invalid_argument,
                "Metal head split ownership/state");
        require(heads && head_dim, ErrorCode::invalid_argument, "Metal head split positive shape");
        const auto count = checked_mul(heads, head_dim), total = checked_mul(count, 2);
        require(total <= UINT32_MAX, ErrorCode::bounds, "Metal head split U32 index range");
        require(input.size() == total, ErrorCode::invalid_argument, "Metal head split exact shape");
        require(has_head_split_kernel(), ErrorCode::unsupported, "MSL4 head split entrypoint missing");
        require(checked_add(checked_mul(total, 4), 4) <= impl_->budget - impl_->resident,
                ErrorCode::resource_limit,
                "Metal head split workspace budget");
        const auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        require(static_cast<bool>(pool), ErrorCode::resource_limit, "Metal head split autorelease pool");
        head_split_pipeline(*impl_);
        std::pair output{allocate_vector(count), allocate_vector(count)};
        const auto status = buffer(*impl_, 4);
        *static_cast<uint32_t*>(status->contents()) = 0;
        const auto params = detail::split_halves_parameters(static_cast<uint32_t>(count), head_dim);
        const auto command = NS::RetainPtr(impl_->queue->commandBuffer());
        require(static_cast<bool>(command), ErrorCode::resource_limit, "Metal head split command allocation");
        auto* encoder = command->computeCommandEncoder();
        require(encoder, ErrorCode::resource_limit, "Metal head split encoder allocation");
        encoder->setComputePipelineState(impl_->head_split_pipeline.get());
        const std::array buffers{input.impl_->buffer.get(),
                                 output.first.impl_->buffer.get(),
                                 output.second.impl_->buffer.get(),
                                 status.get()};
        for (size_t n = 0; n < buffers.size(); ++n) {
            encoder->setBuffer(buffers[n], 0, n);
        }
        encoder->setBytes(params.data(), sizeof(params), 4);
        encoder->dispatchThreadgroups(MTL::Size((count + 63) / 64, 1, 1), MTL::Size(64, 1, 1));
        encoder->endEncoding();
        submitted = true;
        command->commit();
        command->waitUntilCompleted();
        require_completed_command(command.get(), "Metal head split command");
        require(
            *static_cast<uint32_t*>(status->contents()) == 0, ErrorCode::numerical, "Metal head split nonfinite input");
        return output;
    });
    if (result) {
        isolation.succeeded();
    }
    return result;
}

Result<MetalVector> MetalMatvec::head_rms_norm(MetalHeadNormShape shape, const MetalVector& input,
                                               const MetalVector& weight, uint32_t width, tensor::RmsOptions options) {
    auto submitted = false;
    detail::SubmissionIsolation isolation(impl_ ? &impl_->failed : nullptr, submitted);
    auto result = attempt([&] {
        require(impl_ && !impl_->failed && input.impl_ && weight.impl_ && input.impl_->context == impl_ &&
                    weight.impl_->context == impl_,
                ErrorCode::invalid_argument,
                "Metal head RMS ownership/state");
        require(shape.tokens && shape.tokens <= 4096 && shape.heads && (width == 128 || width == 256) &&
                    std::isfinite(options.epsilon) && options.epsilon > 0 &&
                    options.gain == tensor::RmsGain::ordinary &&
                    (options.math == tensor::RmsMath::sequential_f32 || options.math == tensor::RmsMath::f64_sum),
                ErrorCode::invalid_argument,
                "Metal head RMS parameters");
        const auto count = checked_mul(checked_mul(shape.tokens, shape.heads), width);
        require(count <= UINT32_MAX, ErrorCode::bounds, "Metal head RMS element index range");
        require(input.size() == count && weight.size() == width, ErrorCode::invalid_argument, "Metal head RMS shape");
        require(std::fegetround() == FE_TONEAREST, ErrorCode::unsupported, "Metal head RMS requires nearest-even");
        require(width == 256 ? has_head_norm256_kernel() : has_head_norm_kernel(),
                ErrorCode::unsupported,
                "MSL4 head RMS entrypoint missing");
        require(checked_add(checked_mul(count, 4), 4) <= impl_->budget - impl_->resident,
                ErrorCode::resource_limit,
                "Metal head RMS workspace budget");
        const auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        require(static_cast<bool>(pool), ErrorCode::resource_limit, "Metal head RMS pool");
        head_norm_pipeline(*impl_, width == 256);
        auto output = allocate_vector(count);
        auto status = buffer(*impl_, 4);
        *static_cast<uint32_t*>(status->contents()) = 0;
        const auto p = detail::head_rms_parameters(shape.tokens, shape.heads, options);
        const auto command = NS::RetainPtr(impl_->queue->commandBuffer());
        require(static_cast<bool>(command), ErrorCode::resource_limit, "Metal head RMS command");
        auto* encoder = command->computeCommandEncoder();
        require(encoder, ErrorCode::resource_limit, "Metal head RMS encoder");
        encoder->setComputePipelineState(width == 256 ? impl_->head_norm256_pipeline.get()
                                                      : impl_->head_norm_pipeline.get());
        encoder->setBuffer(input.impl_->buffer.get(), 0, 0);
        encoder->setBuffer(weight.impl_->buffer.get(), 0, 1);
        encoder->setBuffer(output.impl_->buffer.get(), 0, 2);
        encoder->setBuffer(status.get(), 0, 3);
        encoder->setBytes(&p, sizeof(p), 4);
        encoder->dispatchThreadgroups(MTL::Size((count / width + 63) / 64, 1, 1), MTL::Size(64, 1, 1));
        encoder->endEncoding();
        submitted = true;
        command->commit();
        command->waitUntilCompleted();
        require_completed_command(command.get(), "Metal head RMS command");
        require(*static_cast<uint32_t*>(status->contents()) == 0,
                ErrorCode::numerical,
                "Metal head RMS nonfinite arithmetic");
        return output;
    });
    if (result) {
        isolation.succeeded();
    }
    return result;
}
bool MetalMatvec::has_head_norm_kernel() const noexcept {
    return impl_ && impl_->head_norm_available;
}
std::string_view MetalMatvec::head_norm_math_profile(tensor::RmsMath math) const noexcept {
    if (!has_head_norm_kernel()) {
        return {};
    }
    if (math == tensor::RmsMath::sequential_f32) {
        return metal_head_norm_f32_math_profile;
    }
    if (math == tensor::RmsMath::f64_sum) {
        return metal_head_norm_f64_math_profile;
    }
    return {};
}
bool MetalMatvec::has_head_norm256_kernel() const noexcept {
    return impl_ && impl_->head_norm256_available;
}
std::string_view MetalMatvec::head_norm256_math_profile(tensor::RmsMath math) const noexcept {
    if (!has_head_norm256_kernel()) {
        return {};
    }
    if (math == tensor::RmsMath::sequential_f32) {
        return metal_head_norm256_f32_math_profile;
    }
    if (math == tensor::RmsMath::f64_sum) {
        return metal_head_norm256_f64_math_profile;
    }
    return {};
}
Result<MetalGdnCache> MetalMatvec::create_gdn_cache(uint32_t key_heads, uint32_t value_heads, uint32_t capacity) {
    return attempt([&] {
        require(impl_ && !impl_->failed, ErrorCode::invalid_argument, "GDN cache executor state");
        require(key_heads && value_heads && value_heads % key_heads == 0 && capacity && capacity <= 4096,
                ErrorCode::invalid_argument,
                "GDN cache shape/capacity");
        require(has_gdn_gates_kernel() && has_conv4_kernel() && has_stable_silu_kernel() && has_gdn_norm_kernel() &&
                    has_delta_kernel() && has_head_norm_kernel() && has_pointwise_kernel(),
                ErrorCode::unsupported,
                "GDN cache complete component capability missing");
        const auto channels = checked_mul(checked_add(checked_mul(key_heads, 2), value_heads), 128);
        const auto history = checked_mul(channels, 3), state = checked_mul(value_heads, 128 * 128);
        require(history <= UINT32_MAX && state <= UINT32_MAX && checked_mul(channels, 4) <= UINT32_MAX,
                ErrorCode::bounds,
                "GDN cache element index range");
        require(checked_mul(checked_add(history, state), 4) <= impl_->budget - impl_->resident,
                ErrorCode::resource_limit,
                "GDN cache state budget");
        auto c = std::make_unique<MetalGdnCache::Impl>();
        c->context = impl_;
        c->identity = std::make_shared<detail::GdnIdentity>();
        c->key_heads = key_heads;
        c->value_heads = value_heads;
        c->capacity = capacity;
        auto h = zeros(history);
        if (!h) {
            fail_owned(std::move(h).error());
        }
        c->convolution = std::move(*h);
        auto s = zeros(state);
        if (!s) {
            fail_owned(std::move(s).error());
        }
        c->recurrent = std::move(*s);
        return MetalGdnCache(std::move(c));
    });
}

MetalGdnPlan::MetalGdnPlan(tensor::GdnNormOptions qkv, tensor::GdnGateMath gates, tensor::ActivationSpec silu,
                           tensor::RmsOptions output_norm) :
    qkv_(qkv), gates_(gates), silu_(silu), output_norm_(output_norm) {
}

Result<MetalGdnPlan> MetalGdnPlan::compile(tensor::GdnNormOptions qkv, tensor::GdnGateMath gates) {
    return attempt([&] {
        require(gates == tensor::GdnGateMath::stable || gates == tensor::GdnGateMath::arm_reference,
                ErrorCode::invalid_argument,
                "GDN sequential gate arithmetic");
        require(qkv.math == tensor::GdnNormMath::sequential_f32 || qkv.math == tensor::GdnNormMath::f64_sum,
                ErrorCode::invalid_argument,
                "GDN sequential normalization");
        const auto take = []<class T>(Result<T> r) {
            if (!r) {
                fail_owned(std::move(r).error());
            }
            if constexpr (!std::is_void_v<T>) {
                return std::move(*r);
            }
        };
        tensor::Graph graph;
        const auto input = [&](std::initializer_list<uint64_t> axes) {
            return take(graph.input(take(tensor::Layout::contiguous(DType::f32, axes))));
        };
        const uint64_t heads = static_cast<uint64_t>(qkv.key_heads) * 2 + qkv.value_heads;
        const uint64_t channels = heads * 128;
        require(channels <= UINT32_MAX, ErrorCode::bounds, "GDN tensor plan channels");
        const auto mixed = input({1, channels}), z = input({1, qkv.value_heads, 128});
        const auto alpha = input({1, qkv.value_heads}), beta = input({1, qkv.value_heads});
        const auto bias = input({qkv.value_heads}), a = input({qkv.value_heads});
        const auto weights = input({channels, 4}), history = input({channels, 3});
        const auto recurrent = input({qkv.value_heads, 128, 128}), gain = input({128});

        // 固定逐算子降低沿用卷积历史、递推状态和输出的三个独立发布资源。
        const auto gate = take(graph.gdn_gates({alpha, beta, bias, a, gates}));
        const auto gate_math = std::get<tensor::GdnGates>(graph.operations().back()).input.math;
        const auto convolution = take(graph.causal_conv1d(mixed, weights, history));
        const tensor::ActivationSpec activation{tensor::ActivationOp::silu,
                                                gate_math == tensor::GdnGateMath::stable
                                                    ? tensor::ActivationMath::stable_bits
                                                    : tensor::ActivationMath::arm_reference};
        const auto activated = take(graph.activate(convolution.values, activation));
        const auto silu = std::get<tensor::Activate>(graph.operations().back()).spec;
        const auto separated =
            take(graph.gdn_qkv_norm(take(graph.reshape(activated, std::array<uint64_t, 3>{1, heads, 128})), qkv));
        const auto normalization = std::get<tensor::GdnQkvNorm>(graph.operations().back()).options;
        const auto delta = take(
            graph.gated_delta({separated.query, separated.key, separated.value, gate.decay, gate.beta, recurrent}));
        const auto normalized = take(graph.rms_norm(
            delta.values,
            gain,
            {qkv.epsilon,
             qkv.math == tensor::GdnNormMath::f64_sum ? tensor::RmsMath::f64_sum : tensor::RmsMath::sequential_f32}));
        const auto rms = std::get<tensor::RmsNorm>(graph.operations().back()).options;
        const auto output = take(graph.binary(normalized, take(graph.activate(z, silu)), tensor::BinaryOp::multiply));
        take(graph.output(output));
        take(graph.output(convolution.next_history));
        take(graph.output(delta.next_state));
        return MetalGdnPlan(normalization, gate_math, silu, rms);
    });
}

Result<MetalGdnPending>
MetalMatvec::prepare_gdn(const MetalGdnCache& cache, const MetalVector& mixed, const MetalVector& z,
                         const MetalVector& alpha, const MetalVector& beta_logits, const MetalVector& conv_kernel,
                         const MetalVector& dt_bias, const MetalVector& negative_a, const MetalVector& norm_gain,
                         const MetalGdnPlan& plan) {
    return attempt([&] {
        require(impl_ && !impl_->failed && cache.impl_ && cache.impl_->context == impl_,
                ErrorCode::invalid_argument,
                "GDN prepare cache ownership/state");
        require(has_gdn_gates_kernel(plan.gates_) &&
                    (plan.gates_ != tensor::GdnGateMath::arm_reference || has_reference_activation_kernel()),
                ErrorCode::unsupported,
                "GDN selected math capability");
        const auto& c = *cache.impl_;
        require(c.key_heads == plan.qkv_.key_heads && c.value_heads == plan.qkv_.value_heads,
                ErrorCode::invalid_argument,
                "GDN tensor plan/cache shape");
        require(c.position < c.capacity, ErrorCode::bounds, "GDN prepare capacity exhausted");
        for (const auto* v : {&mixed, &z, &alpha, &beta_logits, &conv_kernel, &dt_bias, &negative_a, &norm_gain}) {
            require(
                v->impl_ && v->impl_->context == impl_, ErrorCode::invalid_argument, "GDN prepare tensor ownership");
        }
        const uint64_t channels = (static_cast<uint64_t>(c.key_heads) * 2 + c.value_heads) * 128,
                       values = static_cast<uint64_t>(c.value_heads) * 128;
        require(mixed.size() == channels && z.size() == values && alpha.size() == c.value_heads &&
                    beta_logits.size() == c.value_heads && conv_kernel.size() == channels * 4 &&
                    dt_bias.size() == c.value_heads && negative_a.size() == c.value_heads && norm_gain.size() == 128,
                ErrorCode::invalid_argument,
                "GDN prepare tensor shapes");
        require(std::fegetround() == FE_TONEAREST, ErrorCode::unsupported, "GDN prepare requires nearest-even");
        const auto take = []<class T>(Result<T> r) {
            if (!r) {
                fail_owned(std::move(r).error());
            }
            return std::move(*r);
        };
        auto gates = take(gdn_gates({1, c.value_heads}, alpha, beta_logits, dt_bias, negative_a, plan.gates_));
        auto conv = take(causal_conv4({1, static_cast<uint32_t>(channels)}, mixed, conv_kernel, c.convolution));
        auto activated = take(activate(conv.raw, plan.silu_));
        auto qkv = take(gdn_qkv_norm128(1, activated, plan.qkv_));
        auto delta = take(delta_recur128(
            {1, c.key_heads, c.value_heads}, qkv.query, qkv.key, qkv.value, gates.decay, gates.beta, c.recurrent));
        auto normalized = take(head_rms_norm({1, c.value_heads}, delta.values, norm_gain, 128, plan.output_norm_));
        auto gate_z = take(activate(z, plan.silu_));
        auto output = take(binary(normalized, gate_z, tensor::BinaryOp::multiply));
        auto p = std::make_unique<MetalGdnPending::Impl>();
        p->context = impl_;
        p->identity = c.identity;
        p->position = c.position;
        p->convolution = std::move(conv.history);
        p->recurrent = std::move(delta.state);
        MetalGdnPending pending;
        pending.impl_ = std::move(p);
        pending.output_ = std::move(output);
        return pending;
    });
}

Result<void> MetalMatvec::commit_gdn(MetalGdnCache& cache, MetalGdnPending& pending) {
    std::array caches{&cache};
    std::array results{&pending};
    return commit_gdn_batch(caches, results);
}

// ReSharper disable once CppMemberFunctionMayBeConst
Result<void>
MetalMatvec::commit_gdn_batch(std::span<MetalGdnCache* const> caches, std::span<MetalGdnPending* const> pending) {
    auto r = attempt([&] {
        require(impl_ && !impl_->failed && !caches.empty() && caches.size() == pending.size(),
                ErrorCode::invalid_argument,
                "GDN batch commit executor/count");
        for (size_t i = 0; i < caches.size(); ++i) {
            require(caches[i] && pending[i] && caches[i]->impl_ && pending[i]->impl_,
                    ErrorCode::invalid_argument,
                    "GDN batch commit empty handle");
            const auto& c = *caches[i]->impl_;
            const auto& p = *pending[i]->impl_;
            require(c.context == impl_ && p.context == impl_ && c.identity == p.identity && c.position == p.position &&
                        c.position < c.capacity,
                    ErrorCode::invalid_argument,
                    "GDN batch commit ownership/stale/capacity");
            for (size_t j = 0; j < i; ++j) {
                require(caches[j] != caches[i] && pending[j] != pending[i],
                        ErrorCode::invalid_argument,
                        "GDN batch commit duplicate handle");
            }
        }
        static_assert(std::is_nothrow_move_assignable_v<MetalVector>);
        for (size_t i = 0; i < caches.size(); ++i) {
            auto& c = *caches[i]->impl_;
            auto& p = *pending[i]->impl_;
            c.convolution = std::move(p.convolution);
            c.recurrent = std::move(p.recurrent);
            ++c.position;
            pending[i]->impl_.reset();
        }
        return true;
    });
    if (!r) {
        return std::unexpected(std::move(r).error());
    }
    return {};
}

Result<void> MetalMatvec::reset_gdn_cache(MetalGdnCache& cache) {
    auto r = attempt([&] {
        require(impl_ && !impl_->failed && cache.impl_ && cache.impl_->context == impl_,
                ErrorCode::invalid_argument,
                "GDN reset ownership/state");
        auto fresh = create_gdn_cache(cache.impl_->key_heads, cache.impl_->value_heads, cache.impl_->capacity);
        if (!fresh) {
            fail_owned(std::move(fresh).error());
        }
        cache = std::move(*fresh);
        return true;
    });
    if (!r) {
        return std::unexpected(std::move(r).error());
    }
    return {};
}

Result<MetalGdnSnapshot> MetalMatvec::snapshot_gdn(const MetalGdnCache& cache) {
    return attempt([&] {
        require(impl_ && !impl_->failed && cache.impl_ && cache.impl_->context == impl_,
                ErrorCode::invalid_argument,
                "GDN snapshot ownership/state");
        auto h = download(cache.impl_->convolution);
        if (!h) {
            fail_owned(std::move(h).error());
        }
        auto s = download(cache.impl_->recurrent);
        if (!s) {
            fail_owned(std::move(s).error());
        }
        return MetalGdnSnapshot{std::move(*h), std::move(*s), cache.impl_->position};
    });
}

Result<MetalGdnGates>
MetalMatvec::gdn_gates(MetalGdnGateShape shape, const MetalVector& alpha, const MetalVector& beta_logits,
                       const MetalVector& dt_bias, const MetalVector& negative_a, tensor::GdnGateMath math) {
    bool submitted = false, input_rejected = false;
    detail::SubmissionIsolation isolation(impl_ ? &impl_->failed : nullptr, submitted);
    auto result = attempt([&] {
        require(impl_ && !impl_->failed, ErrorCode::invalid_argument, "Metal GDN gates executor state");
        for (const auto* vector : {&alpha, &beta_logits, &dt_bias, &negative_a}) {
            require(vector->impl_ && vector->impl_->context == impl_,
                    ErrorCode::invalid_argument,
                    "Metal GDN gates input ownership");
        }
        const auto dispatch = detail::gdn_gate_dispatch(shape.tokens, shape.heads, tensor::DecayStorage::f32);
        const auto count = static_cast<uint64_t>(shape.tokens) * shape.heads;
        require(alpha.size() == count && beta_logits.size() == count && dt_bias.size() == shape.heads &&
                    negative_a.size() == shape.heads,
                ErrorCode::invalid_argument,
                "Metal GDN gates input shape");
        require(std::fegetround() == FE_TONEAREST, ErrorCode::unsupported, "Metal GDN gates requires nearest-even");
        require(math == tensor::GdnGateMath::stable || math == tensor::GdnGateMath::arm_reference,
                ErrorCode::invalid_argument,
                "GDN math profile");
        require(has_gdn_gates_kernel(math), ErrorCode::unsupported, "MSL4 GDN gates entrypoint missing");
        const auto workspace = checked_add(checked_mul(count, 12), 4);
        require(workspace <= impl_->budget - impl_->resident,
                ErrorCode::resource_limit,
                "Metal GDN gates workspace budget");
        const auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        require(static_cast<bool>(pool), ErrorCode::resource_limit, "Metal GDN gates autorelease pool");
        if (math == tensor::GdnGateMath::stable) {
            gdn_gates_pipeline(*impl_);
        } else {
            reference_pipeline(*impl_, true);
        }
        MetalGdnGates output{allocate_vector(count), allocate_vector(count), allocate_vector(count)};
        const auto status = buffer(*impl_, 4);
        *static_cast<uint32_t*>(status->contents()) = 0;
        const auto command = NS::RetainPtr(impl_->queue->commandBuffer());
        require(static_cast<bool>(command), ErrorCode::resource_limit, "Metal GDN gates command allocation");
        auto* encoder = command->computeCommandEncoder();
        require(encoder, ErrorCode::resource_limit, "Metal GDN gates encoder allocation");
        encoder->setComputePipelineState(math == tensor::GdnGateMath::stable ? impl_->gdn_gates_pipeline.get()
                                                                             : impl_->reference_gates_pipeline.get());
        const std::array buffers{alpha.impl_->buffer.get(),
                                 beta_logits.impl_->buffer.get(),
                                 dt_bias.impl_->buffer.get(),
                                 negative_a.impl_->buffer.get(),
                                 output.log_decay.impl_->buffer.get(),
                                 output.beta.impl_->buffer.get(),
                                 output.decay.impl_->buffer.get(),
                                 status.get()};
        for (size_t i = 0; i < buffers.size(); ++i) {
            encoder->setBuffer(buffers[i], 0, i);
        }
        encoder->setBytes(dispatch.parameters.data(), sizeof(dispatch.parameters), 8);
        encoder->dispatchThreadgroups(MTL::Size(dispatch.groups, 1, 1), MTL::Size(dispatch.threads, 1, 1));
        encoder->endEncoding();
        submitted = true;
        command->commit();
        command->waitUntilCompleted();
        require_completed_command(command.get(), "Metal GDN gates command");
        const auto flags = *static_cast<uint32_t*>(status->contents());
        require(!(flags & ~3u), ErrorCode::numerical, "Metal GDN gates unknown device status");
        if (flags & 2u) {
            input_rejected = true;
            fail(ErrorCode::invalid_argument, "Metal GDN gates A must already be strictly negative");
        }
        require(flags == 0, ErrorCode::numerical, "Metal GDN gates nonfinite arithmetic");
        return output;
    });
    if (result || input_rejected) {
        isolation.succeeded();
    }
    return result;
}

bool MetalMatvec::has_gdn_gates_kernel() const noexcept {
    return impl_ && impl_->gdn_gates_available;
}

std::string_view MetalMatvec::gdn_gates_math_profile() const noexcept {
    return has_gdn_gates_kernel() ? metal_gdn_gates_math_profile : std::string_view{};
}

bool MetalMatvec::has_gdn_gates_kernel(tensor::GdnGateMath math) const noexcept {
    return math == tensor::GdnGateMath::stable
               ? has_gdn_gates_kernel()
               : math == tensor::GdnGateMath::arm_reference && impl_ && impl_->reference_gates_available;
}

std::string_view MetalMatvec::gdn_gates_math_profile(tensor::GdnGateMath math) const noexcept {
    if (!has_gdn_gates_kernel(math)) {
        return {};
    }
    return math == tensor::GdnGateMath::stable ? metal_gdn_gates_math_profile
                                               : std::string_view("msl400-arm-formula-table-software-f64-gdn-gates-v1");
}

Result<MetalGdnQkv>
MetalMatvec::gdn_qkv_norm128(uint32_t tokens, const MetalVector& mixed, tensor::GdnNormOptions options) {
    const auto [key_heads, value_heads, epsilon, math] = options;
    auto submitted = false;
    detail::SubmissionIsolation isolation(impl_ ? &impl_->failed : nullptr, submitted);
    auto result = attempt([&] {
        require(impl_ && !impl_->failed && mixed.impl_ && mixed.impl_->context == impl_,
                ErrorCode::invalid_argument,
                "Metal GDN norm executor/input ownership");
        require(tokens && tokens <= 4096 && key_heads && value_heads && value_heads % key_heads == 0,
                ErrorCode::invalid_argument,
                "Metal GDN norm shape");
        require(std::isfinite(epsilon) && epsilon > 0 &&
                    (math == tensor::GdnNormMath::sequential_f32 || math == tensor::GdnNormMath::f64_sum),
                ErrorCode::invalid_argument,
                "Metal GDN norm epsilon/reduction");
        const auto heads = checked_add(checked_mul(key_heads, 2), value_heads);
        const auto count = checked_mul(checked_mul(tokens, heads), 128);
        const auto qn = checked_mul(checked_mul(tokens, key_heads), 128);
        const auto vn = checked_mul(checked_mul(tokens, value_heads), 128);
        require(count <= UINT32_MAX, ErrorCode::bounds, "Metal GDN norm element index range");
        require(mixed.size() == count, ErrorCode::invalid_argument, "Metal GDN norm input shape");
        require(std::fegetround() == FE_TONEAREST, ErrorCode::unsupported, "Metal GDN norm requires nearest-even");
        // 最近偶数下epsilon/128在位模式1..64舍入为零；与CPU RMS正epsilon前提一致。
        require(math != tensor::GdnNormMath::f64_sum || std::bit_cast<uint32_t>(epsilon) > 64u,
                ErrorCode::invalid_argument,
                "Metal GDN norm epsilon/128 must remain positive");
        require(has_gdn_norm_kernel(), ErrorCode::unsupported, "MSL4 GDN norm entrypoint missing");
        const auto workspace = checked_add(checked_mul(count, 4), 4);
        require(
            workspace <= impl_->budget - impl_->resident, ErrorCode::resource_limit, "Metal GDN norm workspace budget");
        const auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        require(static_cast<bool>(pool), ErrorCode::resource_limit, "Metal GDN norm autorelease pool");
        gdn_norm_pipeline(*impl_);
        MetalGdnQkv output{allocate_vector(qn), allocate_vector(qn), allocate_vector(vn)};
        auto status = buffer(*impl_, 4);
        *static_cast<uint32_t*>(status->contents()) = 0;
        const auto dispatch = detail::gdn_norm_dispatch(tokens, options);
        const auto command = NS::RetainPtr(impl_->queue->commandBuffer());
        require(static_cast<bool>(command), ErrorCode::resource_limit, "Metal GDN norm command allocation");
        auto* encoder = command->computeCommandEncoder();
        require(encoder, ErrorCode::resource_limit, "Metal GDN norm encoder allocation");
        encoder->setComputePipelineState(impl_->gdn_norm_pipeline.get());
        const std::array buffers{mixed.impl_->buffer.get(),
                                 output.query.impl_->buffer.get(),
                                 output.key.impl_->buffer.get(),
                                 output.value.impl_->buffer.get(),
                                 status.get()};
        for (size_t i = 0; i < buffers.size(); ++i) {
            encoder->setBuffer(buffers[i], 0, i);
        }
        encoder->setBytes(dispatch.parameters.data(), sizeof(dispatch.parameters), 5);
        encoder->dispatchThreadgroups(MTL::Size(dispatch.groups, 1, 1), MTL::Size(dispatch.threads, 1, 1));
        encoder->endEncoding();
        submitted = true;
        command->commit();
        command->waitUntilCompleted();
        require_completed_command(command.get(), "Metal GDN norm command");
        require(*static_cast<uint32_t*>(status->contents()) == 0,
                ErrorCode::numerical,
                "Metal GDN norm nonfinite arithmetic");
        return output;
    });
    if (result) {
        isolation.succeeded();
    }
    return result;
}

bool MetalMatvec::has_gdn_norm_kernel() const noexcept {
    return impl_ && impl_->gdn_norm_available;
}

std::string_view MetalMatvec::gdn_norm_math_profile(tensor::GdnNormMath math) const noexcept {
    if (!has_gdn_norm_kernel()) {
        return {};
    }
    if (math == tensor::GdnNormMath::sequential_f32) {
        return metal_gdn_norm_f32_math_profile;
    }
    if (math == tensor::GdnNormMath::f64_sum) {
        return metal_gdn_norm_f64_math_profile;
    }
    return {};
}

Result<MetalConvOutput> MetalMatvec::causal_conv4(MetalConvShape shape, const MetalVector& input,
                                                  const MetalVector& kernel, const MetalVector& initial) {
    bool submitted = false;
    detail::SubmissionIsolation isolation(impl_ ? &impl_->failed : nullptr, submitted);
    auto result = attempt([&] {
        require(impl_ && !impl_->failed, ErrorCode::invalid_argument, "Metal conv4 executor state");
        for (const auto* vector : {&input, &kernel, &initial}) {
            require(vector->impl_ && vector->impl_->context == impl_,
                    ErrorCode::invalid_argument,
                    "Metal conv4 input ownership");
        }
        const auto dispatch = detail::causal_conv4_dispatch(shape.tokens, shape.channels, 64);
        const auto count = checked_mul(shape.tokens, shape.channels);
        const auto weights = checked_mul(shape.channels, 4), history = checked_mul(shape.channels, 3);
        require(input.size() == count && kernel.size() == weights && initial.size() == history,
                ErrorCode::invalid_argument,
                "Metal conv4 input shape");
        require(std::fegetround() == FE_TONEAREST, ErrorCode::unsupported, "Metal conv4 requires nearest-even");
        require(has_conv4_kernel(), ErrorCode::unsupported, "MSL4 conv4 entrypoint missing");
        const auto workspace = checked_add(checked_mul(checked_add(count, history), 4), 4);
        require(
            workspace <= impl_->budget - impl_->resident, ErrorCode::resource_limit, "Metal conv4 workspace budget");
        const auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        require(static_cast<bool>(pool), ErrorCode::resource_limit, "Metal conv4 autorelease pool");
        conv_pipeline(*impl_);
        MetalConvOutput output{allocate_vector(count), allocate_vector(history)};
        auto status = buffer(*impl_, 4);
        *static_cast<uint32_t*>(status->contents()) = 0;
        const auto command = NS::RetainPtr(impl_->queue->commandBuffer());
        require(static_cast<bool>(command), ErrorCode::resource_limit, "Metal conv4 command allocation");
        auto* encoder = command->computeCommandEncoder();
        require(encoder, ErrorCode::resource_limit, "Metal conv4 encoder allocation");
        encoder->setComputePipelineState(impl_->conv_pipeline.get());
        const std::array buffers{input.impl_->buffer.get(),
                                 kernel.impl_->buffer.get(),
                                 initial.impl_->buffer.get(),
                                 output.raw.impl_->buffer.get(),
                                 output.history.impl_->buffer.get(),
                                 status.get()};
        for (size_t i = 0; i < buffers.size(); ++i) {
            encoder->setBuffer(buffers[i], 0, i);
        }
        encoder->setBytes(dispatch.parameters.data(), sizeof(dispatch.parameters), 6);
        encoder->dispatchThreadgroups(MTL::Size(dispatch.groups, 1, 1), MTL::Size(dispatch.threads, 1, 1));
        encoder->endEncoding();
        submitted = true;
        command->commit();
        command->waitUntilCompleted();
        require_completed_command(command.get(), "Metal conv4 command");
        require(*static_cast<uint32_t*>(status->contents()) == 0,
                ErrorCode::numerical,
                "Metal conv4 nonfinite input/arithmetic");
        return output;
    });
    if (result) {
        isolation.succeeded();
    }
    return result;
}

bool MetalMatvec::has_conv4_kernel() const noexcept {
    return impl_ && impl_->conv_available;
}

std::string_view MetalMatvec::conv4_math_profile() const noexcept {
    return has_conv4_kernel() ? metal_conv4_math_profile : std::string_view{};
}

Result<MetalDeltaOutput>
MetalMatvec::delta_recur128(MetalDeltaShape shape, const MetalVector& query, const MetalVector& key,
                            const MetalVector& value, const MetalVector& decay, const MetalVector& beta,
                            const MetalVector& initial) {
    bool submitted = false;
    detail::SubmissionIsolation isolation(impl_ ? &impl_->failed : nullptr, submitted);
    auto result = attempt([&] {
        require(impl_ && !impl_->failed, ErrorCode::invalid_argument, "Metal delta128 executor state");
        for (const auto* input : {&query, &key, &value, &decay, &beta, &initial}) {
            require(input->impl_ && input->impl_->context == impl_,
                    ErrorCode::invalid_argument,
                    "Metal delta128 input ownership");
        }
        require(shape.tokens && shape.tokens <= 4096 && shape.key_heads && shape.value_heads &&
                    shape.value_heads % shape.key_heads == 0,
                ErrorCode::invalid_argument,
                "Metal delta128 shape");
        const auto qn = checked_mul(checked_mul(shape.tokens, shape.key_heads), 128);
        const auto vn = checked_mul(checked_mul(shape.tokens, shape.value_heads), 128);
        const auto gn = checked_mul(shape.tokens, shape.value_heads);
        const auto sn = checked_mul(checked_mul(shape.value_heads, 128), 128);
        require(qn <= UINT32_MAX && vn <= UINT32_MAX && sn <= UINT32_MAX,
                ErrorCode::bounds,
                "Metal delta128 element index range");
        require(query.size() == qn && key.size() == qn && value.size() == vn && decay.size() == gn &&
                    beta.size() == gn && initial.size() == sn,
                ErrorCode::invalid_argument,
                "Metal delta128 input shape");
        require(std::fegetround() == FE_TONEAREST, ErrorCode::unsupported, "Metal delta128 requires nearest-even");
        require(has_delta_kernel(), ErrorCode::unsupported, "MSL4 delta128 entrypoint missing");
        const auto workspace = checked_add(checked_mul(checked_add(vn, sn), 4), 4);
        require(
            workspace <= impl_->budget - impl_->resident, ErrorCode::resource_limit, "Metal delta128 workspace budget");
        const auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        require(static_cast<bool>(pool), ErrorCode::resource_limit, "Metal delta128 autorelease pool");
        delta_pipeline(*impl_);
        MetalDeltaOutput output{allocate_vector(vn), allocate_vector(sn)};
        const auto status = buffer(*impl_, 4);
        *static_cast<uint32_t*>(status->contents()) = 0;
        const auto dispatch = detail::gated_delta_dispatch(
            shape.tokens, shape.key_heads, shape.value_heads, tensor::DecayStorage::f32, tensor::GatedDeltaMath::fma16);
        const auto command = NS::RetainPtr(impl_->queue->commandBuffer());
        require(static_cast<bool>(command), ErrorCode::resource_limit, "Metal delta128 command allocation");
        auto* encoder = command->computeCommandEncoder();
        require(encoder, ErrorCode::resource_limit, "Metal delta128 encoder allocation");
        encoder->setComputePipelineState(impl_->delta_pipeline.get());
        const std::array buffers{query.impl_->buffer.get(),
                                 key.impl_->buffer.get(),
                                 value.impl_->buffer.get(),
                                 decay.impl_->buffer.get(),
                                 beta.impl_->buffer.get(),
                                 initial.impl_->buffer.get(),
                                 output.values.impl_->buffer.get(),
                                 output.state.impl_->buffer.get(),
                                 status.get()};
        for (size_t i = 0; i < buffers.size(); ++i) {
            encoder->setBuffer(buffers[i], 0, i);
        }
        encoder->setBytes(dispatch.parameters.data(), sizeof(dispatch.parameters), 9);
        encoder->dispatchThreadgroups(MTL::Size(dispatch.groups, 1, 1), MTL::Size(dispatch.threads, 1, 1));
        encoder->endEncoding();
        submitted = true;
        command->commit();
        command->waitUntilCompleted();
        require_completed_command(command.get(), "Metal delta128 command");
        require(*static_cast<uint32_t*>(status->contents()) == 0,
                ErrorCode::numerical,
                "Metal delta128 invalid gates/nonfinite arithmetic");
        return output;
    });
    if (result) {
        isolation.succeeded();
    }
    return result;
}
bool MetalMatvec::has_delta_kernel() const noexcept {
    return impl_ && impl_->delta_available;
}
std::string_view MetalMatvec::delta_math_profile() const noexcept {
    return has_delta_kernel() ? metal_delta_math_profile : std::string_view{};
}
bool MetalMatvec::has_qwen_routing_kernel() const noexcept {
    return impl_ && impl_->qwen_routing_available;
}
std::string_view MetalMatvec::qwen_routing_math_profile() const noexcept {
    return has_qwen_routing_kernel() ? metal_qwen_routing_math_profile : std::string_view{};
}
Result<MetalRouting> MetalMatvec::route(const MetalVector& logits, tensor::Routing routing) {
    bool submitted = false;
    detail::SubmissionIsolation isolation(impl_ ? &impl_->failed : nullptr, submitted);
    auto result = attempt([&] {
        require(impl_ && !impl_->failed && logits.impl_ && logits.impl_->context == impl_,
                ErrorCode::invalid_argument,
                "Metal routing ownership/state");
        tensor::detail::validate_routing(logits.size(),
                                         routing,
                                         "Metal routing requires 1 <= top-k <= experts <= 256",
                                         "Metal routing weight policy");
        const auto top_k = routing.top_k;
        const bool qwen = routing.profile == tensor::RoutingProfile::qwen_arm_vector;
        require(qwen || routing.profile == tensor::RoutingProfile::stable_bits,
                ErrorCode::unsupported,
                "Metal resident routing profile");
        require(std::fegetround() == FE_TONEAREST,
                ErrorCode::unsupported,
                "Metal routing requires nearest-even host profile");
        require(qwen ? has_qwen_routing_kernel() : has_routing_kernel(),
                ErrorCode::unsupported,
                "MSL4 selected routing entrypoints missing");
        const auto workspace = checked_add(checked_add(checked_mul(logits.size(), 4), checked_mul(top_k, 8)), 4);
        require(
            workspace <= impl_->budget - impl_->resident, ErrorCode::resource_limit, "Metal routing workspace budget");
        auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        require(static_cast<bool>(pool), ErrorCode::resource_limit, "Metal routing autorelease pool");
        if (qwen) {
            qwen_routing_pipeline(*impl_);
        } else {
            routing_pipelines(*impl_);
        }
        MetalRouting output{allocate_vector(logits.size()), allocate_vector(top_k), std::vector<uint32_t>(top_k)};
        auto ids = buffer(*impl_, checked_mul(top_k, 4));
        auto status = buffer(*impl_, 4);
        *static_cast<uint32_t*>(status->contents()) = 0;
        const auto params = detail::routing_parameters(static_cast<uint32_t>(logits.size()), routing);
        const auto command = NS::RetainPtr(impl_->queue->commandBuffer());
        require(static_cast<bool>(command), ErrorCode::resource_limit, "Metal routing command allocation");
        auto* encoder = command->computeCommandEncoder();
        require(encoder, ErrorCode::resource_limit, "Metal routing encoder allocation");
        encoder->setComputePipelineState(qwen ? impl_->qwen_routing_pipeline.get() : impl_->routing_pipelines[0].get());
        encoder->setBuffer(logits.impl_->buffer.get(), 0, 0);
        encoder->setBuffer(output.probabilities.impl_->buffer.get(), 0, 1);
        encoder->setBuffer(output.weights.impl_->buffer.get(), 0, 2);
        encoder->setBuffer(ids.get(), 0, 3);
        encoder->setBuffer(status.get(), 0, 4);
        encoder->setBytes(params.data(), sizeof(params), 5);
        encoder->dispatchThreadgroups(MTL::Size(1, 1, 1), MTL::Size(qwen ? impl_->qwen_routing_threads : 1, 1, 1));
        encoder->endEncoding();
        submitted = true;
        command->commit();
        command->waitUntilCompleted();
        require_completed_command(command.get(), "Metal routing command");
        require(*static_cast<uint32_t*>(status->contents()) == 0,
                ErrorCode::numerical,
                "Metal routing nonfinite input/output");
        std::memcpy(output.experts.data(), ids->contents(), top_k * sizeof(uint32_t));
        std::array<bool, 256> seen{};
        for (auto id : output.experts) {
            require(id < logits.size() && !seen[id], ErrorCode::numerical, "Metal routing invalid device expert ID");
            seen[id] = true;
        }
        return output;
    });
    if (result) {
        isolation.succeeded();
    }
    return result;
}
Result<MetalVector> MetalMatvec::scale_by_weight(const MetalVector& input, const MetalVector& weights, uint32_t index) {
    bool submitted = false;
    detail::SubmissionIsolation isolation(impl_ ? &impl_->failed : nullptr, submitted);
    auto result = attempt([&] {
        require(impl_ && !impl_->failed && input.impl_ && weights.impl_ && input.impl_->context == impl_ &&
                    weights.impl_->context == impl_,
                ErrorCode::invalid_argument,
                "Metal routing scale ownership/state");
        require(weights.size() <= 256 && index < weights.size(),
                ErrorCode::invalid_argument,
                "Metal routing scale weight index");
        require(std::fegetround() == FE_TONEAREST,
                ErrorCode::unsupported,
                "Metal routing scale requires nearest-even host profile");
        require(has_routing_kernel(), ErrorCode::unsupported, "MSL4 routing entrypoints missing");
        require(checked_add(checked_mul(input.size(), 4), 4) <= impl_->budget - impl_->resident,
                ErrorCode::resource_limit,
                "Metal routing scale workspace budget");
        const auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        require(static_cast<bool>(pool), ErrorCode::resource_limit, "Metal routing scale autorelease pool");
        routing_pipelines(*impl_);
        auto output = allocate_vector(input.size());
        auto status = buffer(*impl_, 4);
        *static_cast<uint32_t*>(status->contents()) = 0;
        const RoutingParams params{
            static_cast<uint32_t>(input.size()), static_cast<uint32_t>(weights.size()), index, {0, 0, 0, 0, 0}};
        const auto command = NS::RetainPtr(impl_->queue->commandBuffer());
        require(static_cast<bool>(command), ErrorCode::resource_limit, "Metal routing scale command allocation");
        auto* encoder = command->computeCommandEncoder();
        require(encoder, ErrorCode::resource_limit, "Metal routing scale encoder allocation");
        encoder->setComputePipelineState(impl_->routing_pipelines[1].get());
        encoder->setBuffer(input.impl_->buffer.get(), 0, 0);
        encoder->setBuffer(weights.impl_->buffer.get(), 0, 1);
        encoder->setBuffer(output.impl_->buffer.get(), 0, 2);
        encoder->setBuffer(status.get(), 0, 3);
        encoder->setBytes(&params, sizeof(params), 4);
        encoder->dispatchThreadgroups(MTL::Size((input.size() + 63) / 64, 1, 1), MTL::Size(64, 1, 1));
        encoder->endEncoding();
        submitted = true;
        command->commit();
        command->waitUntilCompleted();
        require_completed_command(command.get(), "Metal routing scale command");
        require(*static_cast<uint32_t*>(status->contents()) == 0,
                ErrorCode::numerical,
                "Metal routing scale invalid weight/input/output");
        return output;
    });
    if (result) {
        isolation.succeeded();
    }
    return result;
}
bool MetalMatvec::has_routing_kernel() const noexcept {
    return impl_ && impl_->routing_available;
}
std::string_view MetalMatvec::routing_math_profile() const noexcept {
    return has_routing_kernel() ? metal_routing_math_profile : std::string_view{};
}
Result<MetalVector> MetalMatvec::reference_activation(const MetalVector& input, MetalReferenceOperation operation) {
    bool submitted = false;
    detail::SubmissionIsolation isolation(impl_ ? &impl_->failed : nullptr, submitted);
    auto result = attempt([&] {
        require(static_cast<uint32_t>(operation) <= 6, ErrorCode::invalid_argument, "Reference math operation");
        require(impl_ && !impl_->failed && input.impl_ && input.impl_->context == impl_,
                ErrorCode::invalid_argument,
                "Metal reference activation input ownership/state");
        require(std::fegetround() == FE_TONEAREST,
                ErrorCode::unsupported,
                "Metal reference activation requires nearest-even host profile");
        require(
            has_reference_activation_kernel(), ErrorCode::unsupported, "MSL4 reference activation entrypoint missing");
        const auto workspace = checked_add(checked_mul(input.size(), 4), sizeof(uint32_t));
        require(workspace <= impl_->budget - impl_->resident,
                ErrorCode::resource_limit,
                "Metal reference activation workspace budget");
        const auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        require(static_cast<bool>(pool), ErrorCode::resource_limit, "Metal reference activation autorelease pool");
        reference_pipeline(*impl_, false);
        auto output = allocate_vector(input.size());
        const auto status = buffer(*impl_, sizeof(uint32_t));
        *static_cast<uint32_t*>(status->contents()) = 0;
        const ReferenceActivationParams params{
            static_cast<uint32_t>(input.size()), static_cast<uint32_t>(operation), {0, 0, 0, 0, 0, 0}};
        const auto command = NS::RetainPtr(impl_->queue->commandBuffer());
        require(static_cast<bool>(command), ErrorCode::resource_limit, "Metal reference activation command allocation");
        auto* encoder = command->computeCommandEncoder();
        require(encoder, ErrorCode::resource_limit, "Metal reference activation encoder allocation");
        encoder->setComputePipelineState(impl_->reference_pipeline.get());
        encoder->setBuffer(input.impl_->buffer.get(), 0, 0);
        encoder->setBuffer(output.impl_->buffer.get(), 0, 1);
        encoder->setBuffer(status.get(), 0, 2);
        encoder->setBytes(&params, sizeof(params), 3);
        encoder->dispatchThreadgroups(MTL::Size((input.size() + 63) / 64, 1, 1), MTL::Size(64, 1, 1));
        encoder->endEncoding();
        submitted = true;
        command->commit();
        command->waitUntilCompleted();
        require_completed_command(command.get(), "Metal reference activation command");
        require(*static_cast<uint32_t*>(status->contents()) == 0,
                ErrorCode::numerical,
                "Metal reference activation nonfinite input/output");
        return output;
    });
    if (result) {
        isolation.succeeded();
    }
    return result;
}
bool MetalMatvec::has_reference_activation_kernel() const noexcept {
    return impl_ && impl_->reference_available;
}
std::string_view MetalMatvec::reference_math_profile() const noexcept {
    return has_reference_activation_kernel() ? metal_reference_math_profile : std::string_view{};
}
Result<MetalVector> MetalMatvec::silu_stable(const MetalVector& input) {
    bool submitted = false;
    detail::SubmissionIsolation isolation(impl_ ? &impl_->failed : nullptr, submitted);
    auto result = attempt([&] {
        require(impl_ && !impl_->failed && input.impl_ && input.impl_->context == impl_,
                ErrorCode::invalid_argument,
                "Metal stable SiLU input ownership/state");
        require(std::fegetround() == FE_TONEAREST,
                ErrorCode::unsupported,
                "Metal stable SiLU requires nearest-even host profile");
        require(has_stable_silu_kernel(), ErrorCode::unsupported, "MSL4 stable SiLU entrypoint missing");
        const auto workspace = checked_add(checked_mul(input.size(), 4), sizeof(uint32_t));
        require(workspace <= impl_->budget - impl_->resident,
                ErrorCode::resource_limit,
                "Metal stable SiLU workspace budget");
        const auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        require(static_cast<bool>(pool), ErrorCode::resource_limit, "Metal stable SiLU autorelease pool");
        silu_pipeline(*impl_);
        auto output = allocate_vector(input.size());
        const auto status = buffer(*impl_, sizeof(uint32_t));
        *static_cast<uint32_t*>(status->contents()) = 0;
        const SiluParams params{static_cast<uint32_t>(input.size()), {0, 0, 0, 0, 0, 0, 0}};
        const auto command = NS::RetainPtr(impl_->queue->commandBuffer());
        require(static_cast<bool>(command), ErrorCode::resource_limit, "Metal stable SiLU command allocation");
        auto* encoder = command->computeCommandEncoder();
        require(encoder, ErrorCode::resource_limit, "Metal stable SiLU encoder allocation");
        encoder->setComputePipelineState(impl_->silu_pipeline.get());
        encoder->setBuffer(input.impl_->buffer.get(), 0, 0);
        encoder->setBuffer(output.impl_->buffer.get(), 0, 1);
        encoder->setBuffer(status.get(), 0, 2);
        encoder->setBytes(&params, sizeof(params), 3);
        encoder->dispatchThreadgroups(MTL::Size((input.size() + 63) / 64, 1, 1), MTL::Size(64, 1, 1));
        encoder->endEncoding();
        submitted = true;
        command->commit();
        command->waitUntilCompleted();
        require_completed_command(command.get(), "Metal stable SiLU command");
        require(*static_cast<uint32_t*>(status->contents()) == 0,
                ErrorCode::numerical,
                "Metal stable SiLU nonfinite input/output");
        return output;
    });
    if (result) {
        isolation.succeeded();
    }
    return result;
}
std::string_view MetalMatvec::stable_silu_math_profile() const noexcept {
    return has_stable_silu_kernel() ? metal_stable_silu_math_profile : std::string_view{};
}
Result<MetalAttentionCache>
MetalMatvec::create_attention_cache(uint32_t query_heads, uint32_t kv_heads, uint32_t capacity) {
    return attempt([&] {
        require(impl_ && !impl_->failed, ErrorCode::invalid_argument, "Metal attention executor moved or failed");
        require(impl_->attention_available, ErrorCode::unsupported, "MSL4 complete attention entrypoints missing");
        require(query_heads && kv_heads && query_heads % kv_heads == 0 && capacity && capacity <= 4096,
                ErrorCode::invalid_argument,
                "Metal attention heads/capacity");
        const auto count = checked_mul(checked_mul(capacity, kv_heads), 128);
        require(count <= UINT32_MAX && checked_mul(query_heads, 128) <= UINT32_MAX,
                ErrorCode::bounds,
                "Metal attention element index range");
        require(checked_mul(count, 8) <= impl_->budget - impl_->resident,
                ErrorCode::resource_limit,
                "Metal complete KV budget");
        // 先按 Tensor 语义建立此缓存使用的单词元线性注意力。
        tensor::Graph graph;
        const auto input = [&]<size_t N>(DType type, const std::array<uint64_t, N>& extents) {
            auto layout = tensor::Layout::contiguous(type, extents);
            if (!layout) {
                fail_owned(std::move(layout).error());
            }
            auto value = graph.input(std::move(*layout));
            if (!value) {
                fail_owned(std::move(value).error());
            }
            return *value;
        };
        const auto query = input(DType::f32, std::array<uint64_t, 3>{1, query_heads, 128});
        const auto history = std::array<uint64_t, 3>{capacity, kv_heads, 128};
        const auto pending = std::array<uint64_t, 3>{1, kv_heads, 128};
        auto operation = graph.causal_attention(query,
                                                {input(DType::f32, history),
                                                 input(DType::f32, history),
                                                 input(DType::f32, pending),
                                                 input(DType::f32, pending),
                                                 input(DType::u32, std::array<uint64_t, 1>{1})},
                                                tensor::sdk128_attention_scale,
                                                DType::f32,
                                                tensor::AttentionMath::sdk_f32_128);
        if (!operation) {
            fail_owned(std::move(operation).error());
        }
        const auto& attention = std::get<tensor::CausalAttention>(graph.operations().back());
        const auto& keys = graph.values()[attention.cache.keys.index()].layout;
        const auto& out_layout = graph.values()[attention.output.index()].layout;
        const auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        require(static_cast<bool>(pool), ErrorCode::resource_limit, "Metal attention autorelease pool");
        attention_pipelines(*impl_);
        auto cache = std::make_unique<MetalAttentionCache::Impl>();
        cache->context = impl_;
        cache->query_heads = static_cast<uint32_t>(out_layout.axes()[1].extent);
        cache->kv_heads = static_cast<uint32_t>(keys.axes()[1].extent);
        cache->capacity = static_cast<uint32_t>(keys.axes()[0].extent);
        cache->keys = allocate_vector(count);
        cache->values = allocate_vector(count);
        auto output = MetalAttentionCache(std::move(cache));
        auto reset = reset_attention_cache(output);
        if (!reset) {
            fail_owned(std::move(reset).error());
        }
        return output;
    });
}

// ReSharper disable once CppMemberFunctionMayBeConst
Result<void> MetalMatvec::load_attention_prefix(MetalAttentionCache& cache, const MetalVector& keys,
                                                const MetalVector& values, uint32_t tokens) {
    bool submitted = false;
    detail::SubmissionIsolation isolation(impl_ ? &impl_->failed : nullptr, submitted);
    auto result = attempt([&] {
        require(impl_ && !impl_->failed && cache.impl_ && cache.impl_->context == impl_ && keys.impl_ &&
                    keys.impl_->context == impl_ && values.impl_ && values.impl_->context == impl_,
                ErrorCode::invalid_argument,
                "Metal attention prefix ownership/state");
        auto& c = *cache.impl_;
        require(c.position == 0 && tokens > 0 && tokens <= c.capacity,
                ErrorCode::bounds,
                "Metal attention prefix position/capacity");
        const auto count = static_cast<uint64_t>(tokens) * c.kv_heads * 128;
        require(keys.size() == count && values.size() == count,
                ErrorCode::invalid_argument,
                "Metal attention prefix shape");
        const auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        require(static_cast<bool>(pool), ErrorCode::resource_limit, "Metal attention prefix autorelease pool");
        const auto command = NS::RetainPtr(impl_->queue->commandBuffer());
        require(static_cast<bool>(command), ErrorCode::resource_limit, "Metal attention prefix command");
        auto* blit = command->blitCommandEncoder();
        require(blit, ErrorCode::resource_limit, "Metal attention prefix blit");
        blit->copyFromBuffer(keys.impl_->buffer.get(), 0, c.keys.impl_->buffer.get(), 0, count * 4);
        blit->copyFromBuffer(values.impl_->buffer.get(), 0, c.values.impl_->buffer.get(), 0, count * 4);
        blit->endEncoding();
        submitted = true;
        command->commit();
        command->waitUntilCompleted();
        require_completed_command(command.get(), "Metal attention prefix");
        c.position = tokens;
        return true;
    });
    if (result) {
        isolation.succeeded();
    }
    if (!result) {
        return std::unexpected(std::move(result).error());
    }
    return {};
}

// ReSharper disable once CppMemberFunctionMayBeConst
Result<void> MetalMatvec::reset_attention_cache(MetalAttentionCache& cache) {
    auto submitted = false;
    detail::SubmissionIsolation isolation(impl_ ? &impl_->failed : nullptr, submitted);
    auto result = attempt([&] {
        require(impl_ && !impl_->failed && cache.impl_ && cache.impl_->context == impl_,
                ErrorCode::invalid_argument,
                "Metal attention reset ownership/state");
        const auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        require(static_cast<bool>(pool), ErrorCode::resource_limit, "Metal attention reset autorelease pool");
        const auto command = NS::RetainPtr(impl_->queue->commandBuffer());
        require(static_cast<bool>(command), ErrorCode::resource_limit, "Metal attention reset command");
        auto* encoder = command->blitCommandEncoder();
        require(encoder, ErrorCode::resource_limit, "Metal attention reset blit");
        const auto bytes = cache.impl_->keys.size() * 4;
        encoder->fillBuffer(cache.impl_->keys.impl_->buffer.get(), NS::Range(0, bytes), 0);
        encoder->fillBuffer(cache.impl_->values.impl_->buffer.get(), NS::Range(0, bytes), 0);
        encoder->endEncoding();
        submitted = true;
        command->commit();
        command->waitUntilCompleted();
        require_completed_command(command.get(), "Metal attention reset");
        cache.impl_->position = 0;
        return true;
    });
    if (result) {
        isolation.succeeded();
    }
    if (!result) {
        return std::unexpected(std::move(result).error());
    }
    return {};
}

// ReSharper disable once CppMemberFunctionMayBeConst
Result<MetalAttentionSnapshot> MetalMatvec::snapshot_attention(const MetalAttentionCache& cache, bool physical) {
    return attempt([&] {
        require(impl_ && !impl_->failed && cache.impl_ && cache.impl_->context == impl_,
                ErrorCode::invalid_argument,
                "Metal attention snapshot ownership/state");
        const auto& c = *cache.impl_;
        const uint64_t count = static_cast<uint64_t>(physical ? c.capacity : c.position) * c.kv_heads * 128;
        MetalAttentionSnapshot output;
        output.size = c.position;
        output.keys.resize(count);
        output.values.resize(count);
        if (count) {
            std::memcpy(output.keys.data(), c.keys.impl_->buffer->contents(), count * 4);
            std::memcpy(output.values.data(), c.values.impl_->buffer->contents(), count * 4);
        }
        return output;
    });
}

Result<MetalAttentionOutput>
MetalMatvec::append_causal_attention(const MetalAttentionCache& cache, const MetalVector& query, const MetalVector& key,
                                     const MetalVector& value) {
    auto submitted = false;
    detail::SubmissionIsolation isolation(impl_ ? &impl_->failed : nullptr, submitted);
    auto result = attempt([&] {
        require(impl_ && !impl_->failed && cache.impl_ && cache.impl_->context == impl_ && query.impl_ &&
                    query.impl_->context == impl_ && key.impl_ && key.impl_->context == impl_ && value.impl_ &&
                    value.impl_->context == impl_,
                ErrorCode::invalid_argument,
                "Metal attention input/cache ownership/state");
        auto& c = *cache.impl_;
        require(std::fegetround() == FE_TONEAREST, ErrorCode::unsupported, "Metal attention requires nearest-even");
        require(c.position < c.capacity, ErrorCode::bounds, "Metal attention capacity exhausted");
        require(query.size() == static_cast<uint64_t>(c.query_heads) * 128 &&
                    key.size() == static_cast<uint64_t>(c.kv_heads) * 128 && value.size() == key.size(),
                ErrorCode::invalid_argument,
                "Metal attention input shape");
        const auto count = static_cast<uint64_t>(c.query_heads) * (c.position + 1);
        require(count <= UINT32_MAX, ErrorCode::bounds, "Metal attention score index range");
        const auto workspace = checked_add(checked_add(checked_mul(count, 8), checked_mul(query.size(), 4)), 4);
        require(
            workspace <= impl_->budget - impl_->resident, ErrorCode::resource_limit, "Metal attention output budget");
        const auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        require(static_cast<bool>(pool), ErrorCode::resource_limit, "Metal attention submit autorelease pool");
        attention_pipelines(*impl_);
        MetalAttentionOutput output{allocate_vector(query.size()), allocate_vector(count), allocate_vector(count)};
        const auto status = buffer(*impl_, 4);
        *static_cast<uint32_t*>(status->contents()) = 0;
        const AttentionParams params{c.query_heads, c.kv_heads, c.position, {0, 0, 0, 0, 0}};
        const auto command = NS::RetainPtr(impl_->queue->commandBuffer());
        require(static_cast<bool>(command), ErrorCode::resource_limit, "Metal attention compute command");
        for (uint32_t stage = 0; stage < 3; ++stage) {
            auto* encoder = command->computeCommandEncoder();
            require(encoder, ErrorCode::resource_limit, "Metal attention compute encoder");
            encoder->setComputePipelineState(impl_->attention_pipelines[stage].get());
            uint64_t threads;
            if (stage == 1) {
                encoder->setBuffer(output.scores.impl_->buffer.get(), 0, 0);
                encoder->setBuffer(output.probabilities.impl_->buffer.get(), 0, 1);
                encoder->setBuffer(status.get(), 0, 2);
                encoder->setBytes(&params, sizeof(params), 3);
                threads = c.query_heads;
            } else {
                encoder->setBuffer(
                    stage == 0 ? query.impl_->buffer.get() : output.probabilities.impl_->buffer.get(), 0, 0);
                encoder->setBuffer(stage == 0 ? c.keys.impl_->buffer.get() : c.values.impl_->buffer.get(), 0, 1);
                encoder->setBuffer(stage == 0 ? key.impl_->buffer.get() : value.impl_->buffer.get(), 0, 2);
                encoder->setBuffer(
                    stage == 0 ? output.scores.impl_->buffer.get() : output.values.impl_->buffer.get(), 0, 3);
                encoder->setBuffer(status.get(), 0, 4);
                encoder->setBytes(&params, sizeof(params), 5);
                threads = stage == 0 ? count : query.size();
            }
            encoder->dispatchThreadgroups(MTL::Size((threads + 63) / 64, 1, 1), MTL::Size(64, 1, 1));
            encoder->endEncoding();
        }
        submitted = true;
        command->commit();
        command->waitUntilCompleted();
        require_completed_command(command.get(), "Metal attention compute");
        require(*static_cast<uint32_t*>(status->contents()) == 0,
                ErrorCode::numerical,
                "Metal attention nonfinite arithmetic");
        const auto commit = NS::RetainPtr(impl_->queue->commandBuffer());
        require(static_cast<bool>(commit), ErrorCode::resource_limit, "Metal attention KV commit command");
        auto* blit = commit->blitCommandEncoder();
        require(blit, ErrorCode::resource_limit, "Metal attention KV commit blit");
        const auto bytes = key.size() * 4, offset = static_cast<uint64_t>(c.position) * bytes;
        blit->copyFromBuffer(key.impl_->buffer.get(), 0, c.keys.impl_->buffer.get(), offset, bytes);
        blit->copyFromBuffer(value.impl_->buffer.get(), 0, c.values.impl_->buffer.get(), offset, bytes);
        blit->endEncoding();
        commit->commit();
        commit->waitUntilCompleted();
        require_completed_command(commit.get(), "Metal attention KV commit");
        ++c.position;
        return output;
    });
    if (result) {
        isolation.succeeded();
    }
    return result;
}

bool MetalMatvec::has_attention_kernel() const noexcept {
    return impl_ && impl_->attention_available;
}

uint64_t MetalMatvec::resident_bytes() const noexcept {
    return impl_ ? impl_->resident : 0;
}

bool MetalMatvec::failed() const noexcept {
    return !impl_ || impl_->failed;
}

std::string_view MetalMatvec::device_name() const noexcept {
    return impl_ ? std::string_view(impl_->name) : std::string_view{};
}

uint64_t MetalMatvec::max_graph_buffer_bytes() const noexcept {
    return impl_ && impl_->device ? impl_->device->maxBufferLength() : 0;
}

uint32_t MetalMatvec::gpu_core_count() const noexcept {
    if (!impl_ || !impl_->device) {
        return 0;
    }
    const auto service =
        IOServiceGetMatchingService(kIOMainPortDefault, IORegistryEntryIDMatching(impl_->device->registryID()));
    if (!service) {
        return 0;
    }
    const auto value = IORegistryEntrySearchCFProperty(service,
                                                       kIOServicePlane,
                                                       CFSTR("gpu-core-count"),
                                                       kCFAllocatorDefault,
                                                       kIORegistryIterateParents | kIORegistryIterateRecursively);
    IOObjectRelease(service);
    if (!value) {
        return 0;
    }
    int32_t cores = 0;
    if (CFGetTypeID(value) == CFNumberGetTypeID()) {
        CFNumberGetValue(static_cast<CFNumberRef>(value), kCFNumberSInt32Type, &cores);
    }
    CFRelease(value);
    return cores > 0 && cores <= 4096 ? static_cast<uint32_t>(cores) : 0;
}

uint32_t MetalMatvec::apple_gpu_family() const noexcept {
    if (!impl_ || !impl_->device) {
        return 0;
    }
    uint32_t family = 0;
    while (impl_->device->supportsFamily(static_cast<MTL::GPUFamily>(static_cast<uint64_t>(1001 + family)))) {
        ++family;
    }
    return family;
}

uint32_t MetalMatvec::max_adaptive_expert_rows() const noexcept {
    return impl_ && impl_->device->supportsFamily(MTL::GPUFamilyApple9) ? 64 : 32;
}

bool MetalMatvec::has_packed_kernel() const noexcept {
    return impl_ && impl_->packed_available;
}

bool MetalMatvec::has_packed_ieee_kernel() const noexcept {
    return impl_ && impl_->packed_ieee_available;
}

bool MetalMatvec::has_gpu_activation_kernel() const noexcept {
    return impl_ && impl_->activation_available;
}

bool MetalMatvec::has_rms_kernel() const noexcept {
    return impl_ && impl_->rms_available;
}

bool MetalMatvec::has_certified_rms_kernel() const noexcept {
    return impl_ && impl_->rms_certified_available;
}

bool MetalMatvec::has_pointwise_kernel() const noexcept {
    return impl_ && impl_->pointwise_available;
}

bool MetalMatvec::has_rope_kernel() const noexcept {
    return impl_ && impl_->rope_available;
}

bool MetalMatvec::has_embedding_kernel() const noexcept {
    return impl_ && impl_->embedding_available;
}

bool MetalMatvec::has_q8_embedding_kernel() const noexcept {
    return impl_ && impl_->q8_embedding_available;
}

bool MetalMatvec::has_argmax_kernel() const noexcept {
    return impl_ && impl_->argmax_available;
}

bool MetalMatvec::has_fma_kernel() const noexcept {
    return impl_ && impl_->fma_available;
}

bool MetalMatvec::has_matvec16_kernel() const noexcept {
    return impl_ && impl_->matvec16_available;
}

bool MetalMatvec::has_stable_silu_kernel() const noexcept {
    return impl_ && impl_->silu_available;
}
} // namespace engine::gpu

// ReSharper disable CppUnusedIncludeDirective
// F16缓存及事务复用本翻译单元私有Metal上下文和分配助手。
#include "f16_attention_internal.hpp"

// 常驻U32路由及间接packed专家投影共用相同上下文与严格预算。
#include "expert_indices_internal.hpp"

// 分立浮点专家一次上传，设备编号选择权重行；不读取专家编号。
#include "floating_expert_internal.hpp"

// 同输入专家gate/up独立波次保持资源到单命令终态，数值状态按原消费顺序接受。
#include "expert_wave_internal.hpp"

// 完整MoE单命令图仅在真实终态后发布；间接派发阻断错误后的读操作。
#include "tensor_moe_dispatch_internal.hpp"

// 入口RMS及输入侧投影只合并提交，所有数学入口和逻辑状态保持原顺序。
#include "tensor_input_projection_internal.hpp"

// 并行整数区间证明旧RMS均值，拒绝时同命令间接派发原精确核。
#include "rms_certified_internal.hpp"

// MoE编排复用本翻译单元的私有上下文和已校验的设备矩阵身份。
#include "tensor_moe_internal.hpp"

// 整图预编译布局与静态参数，运行时单命令及末端同步；不改变旧同步算子入口。
#include "graph_executor_internal.hpp"

// ReSharper restore CppUnusedIncludeDirective
