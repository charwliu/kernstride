/** @file
 * @brief 张量图同CB阶段诊断：预建descriptor、末端校准与counter拥有副本，不代理SDK编码状态。
 */
#pragma once
#include <array>
#include <cstring>
#include "../../src/metal/tensor_graph_regions_internal.hpp"
#include "../../src/metal/sdk_diagnostics.hpp"
#include "command_timing_ledger.hpp"
#include "graph_stage_observer.hpp"

namespace engine::test::graph_stages {
/** @brief 三条诊断对照；learn只在未计时预热收集实际图和设备。 */
enum class Mode {
    learn,  ///< 未计时预热只登记原图与设备。
    plain,  ///< 保留原单compute encoder，不采counter。
    split,  ///< 同CB分段但不附counter。
    sampled ///< 同CB分段并附独占起止槽。
};
/** @brief 原设备同时采集的CPU／GPU时钟，不按queryTimestampFrequency缩放legacy counter。 */
struct ClockPair {
    uint64_t cpu = 0; ///< 设备API的原CPU时钟。
    uint64_t gpu = 0; ///< 设备API的原GPU时钟。
};
/** @brief 一次公开消费的完整阶段原字及原SDK终态，不持有命令对象。 */
struct Snapshot {
    uint64_t call_sequence = 0;                 ///< 本观察器实际begin代次，用于拒绝把上一窗口原件当作当前失败。
    ClockPair before;                           ///< 编码前配对。
    ClockPair after;                            ///< 成功wait及数学检查后的配对。
    std::array<uint64_t, 512> raw{};            ///< 只使用前2*region_count项；每次重新复制，历史不借用共享buffer。
    uint64_t status = 0;                        ///< 原SDK终态。
    bool error = false;                         ///< 原NSError存在性。
    int64_t error_code = 0;                     ///< 原NSError码。
    std::array<char, 256> error_domain{};       ///< 有界UTF8原字，长度单独记录以保留嵌入零。
    std::array<char, 1024> error_description{}; ///< 有界UTF8说明，完整性单独记录。
    size_t error_domain_bytes = 0;              ///< 实际复制长度。
    size_t error_description_bytes = 0;         ///< 实际复制说明长度。
    bool error_domain_complete = false;         ///< 未截断或转换失败。
    bool error_description_complete = false;    ///< 未截断或转换失败。
    bool retained_references = false;           ///< 原SDK公开属性。
    double GPU_begin = 0;                       ///< 原GPUStartTime秒，不与C++steady epoch对齐。
    double GPU_end = 0;                         ///< 原GPUEndTime秒。
    size_t encoded = 0;                         ///< 包括初始blit的实际成功编码指令数。
    size_t compute_passes = 0;                  ///< 成功请求的实际分段compute descriptor数。
    int64_t resolve_begin_ns = 0;               ///< 原SDK成功及数学检查后才resolve。
    int64_t resolve_end_ns = 0;                 ///< 完整原字复制完成；随后校验仍可能拒绝。
    bool terminal = false;                      ///< terminal回调确实到达。
    bool terminal_observation_failed = false;   ///< 观察getter或转换抛出；不能覆盖原错误。
    size_t raw_samples = 0;                     ///< 已完整复制的counter槽数；零表示尚无可导出的原字。
    int64_t first_invalid_sample = -1;          ///< 首个拒绝的起始槽，-1表示未发现或尚未校验。
    bool accepted = false;                      ///< 全部必要的诊断检查已通过。
};
/** @brief 在同一个实际Metal设备／图上预热，然后仅指定窗口分段；正常库不含此类型。 */
class TensorSampler final : public Observer {
    using Region = gpu::detail::TensorGraphRegion;  ///< 原lowering区域。
    using StagePlan = gpu::detail::TensorStagePlan; ///< 完整编译步骤映射。
    /** @brief 宿主持有原图期间使用的非拥有身份；重建上下文必须另建sampler。 */
    struct Cached {
        const graph::Plan* plan = nullptr; ///< 同一已编译图的非拥有身份。
        graph::Key key;                    ///< 冷时复制完整代际身份，采样时只比较。
    };
    std::vector<Region> logical_;                                      ///< 同lowering附加的完整节点分区。
    std::array<Cached, 2> cached_{};                                   ///< 两套full GDN方向，必须在计时前均预热。
    size_t cached_count_ = 0;                                          ///< 已独立检查的实际图数。
    StagePlan stages_;                                                 ///< 只在第一次learn建立，后续方向验证一致。
    NS::SharedPtr<MTL::Device> device_;                                ///< 原execute实际设备，不用另一个示例设备替代。
    NS::SharedPtr<MTL::CounterSampleBuffer> counter_;                  ///< 唯一512槽诊断资源，覆盖原wait和resolve。
    std::vector<NS::SharedPtr<MTL::ComputePassDescriptor>> split_{};   ///< 未附counter的预建concurrent descriptors。
    std::vector<NS::SharedPtr<MTL::ComputePassDescriptor>> sampled_{}; ///< 每阶段起止槽互不重叠。
    Mode mode_ = Mode::learn;                                          ///< 活动前由宿主显式选择。
    Snapshot snapshot_;                                                ///< 当前窗口只保存POD原件。
    bool detail_ = false;   ///< 仅拆分代表性0层GDN/MoE及3层Attention，正常阶段诊断保持原分区。
    bool running_ = false;  ///< 禁止重入或在失败／未完成时复用counter。
    bool prepared_ = false; ///< 所有诊断分配是否在窗口之前完成。
    uint64_t begins_ = 0;   ///< 实际begin次数，只用于同一宿主内的观察关联。
    /** @brief 复制原设备配对，不与其他主机时钟相减。 @return 原值。 */
    ClockPair clocks() const {
        MTL::Timestamp cpu = 0, gpu = 0;
        device_->sampleTimestamps(&cpu, &gpu);
        return {uint64_t(cpu), uint64_t(gpu)};
    }
    /** @brief 在固定缓冲内转换SDK字符串；不分配，不把截断称为完整。
     * @tparam N 缓冲容量。 @param value 原NSString。 @param output 原字目标。
     * @param bytes 实际字节数。 @return 完整转换为true。 */
    template <size_t N>
    static bool error_text(const NS::String* value, std::array<char, N>& output, size_t& bytes) {
        bytes = 0;
        if (!value) {
            return false;
        }
        const auto source = reinterpret_cast<CFStringRef>(value);
        const auto length = CFStringGetLength(source);
        CFIndex copied = 0;
        const auto units = CFStringGetBytes(source,
                                            CFRangeMake(0, length),
                                            kCFStringEncodingUTF8,
                                            0,
                                            false,
                                            reinterpret_cast<UInt8*>(output.data()),
                                            N,
                                            &copied);
        if (copied < 0 || uint64_t(copied) > N) {
            return false;
        }
        bytes = size_t(copied);
        return units == length;
    }

    /** @brief 细分代表层，guard随算子；独立条件fallback保持成组，无条件fallback单独采样。
     * @param plan 已由原83区合同核验的实际计划。 @param stages 原完整分区，原位细分。
     * @note 不拆开可能零网格的fallback单独计时；保留原指令、绑定及单CB。
     */
    static void refine(const graph::Plan& plan, gpu::detail::TensorStagePlan& stages) {
        auto original = std::move(stages.regions);
        stages.regions.clear();
        const auto function = [&](size_t i) -> const std::string& {
            return std::get<graph::Kernel>(plan.description().nodes[plan.steps()[i].node].operation).function;
        };
        const auto conditional_fallback = [&](size_t native, size_t fallback) {
            const auto& a = std::get<graph::Kernel>(plan.description().nodes[plan.steps()[native].node].operation);
            const auto& b = std::get<graph::Kernel>(plan.description().nodes[plan.steps()[fallback].node].operation);
            return b.indirect && (!a.indirect || b.indirect->resource != a.indirect->resource ||
                                  b.indirect->offset != a.indirect->offset);
        };
        const auto append = [&](gpu::detail::TensorStageRegion region) {
            const auto index = stages.regions.size();
            for (size_t i = region.instruction_begin; i < region.instruction_end; ++i) {
                stages.region_for_instruction[i] = index;
            }
            stages.regions.push_back(std::move(region));
        };
        for (const auto& region : original) {
            if (!((region.logical.layer == 0 && (region.logical.name == "gdn" || region.logical.name == "moe")) ||
                  (region.logical.layer == 3 && region.logical.name == "attention"))) {
                append(region);
                continue;
            }
            for (size_t begin = region.instruction_begin; begin < region.instruction_end;) {
                size_t operation = begin;
                if (function(operation) == "engine_qwen_moe_dispatch_guard_msl400_v1") {
                    ++operation;
                }
                const auto& name = function(operation);
                size_t end = operation + 1;
                if (end < region.instruction_end &&
                    (((name.find("_native32_") != name.npos || name.find("_native128_") != name.npos) &&
                      function(end).find("fallback32_") != name.npos && conditional_fallback(operation, end)) ||
                     (name == "engine_rms_certified_f64_msl400_v1" &&
                      function(end) == "engine_rms_f32_ieee_msl400_v1") ||
                     (name == "engine_qwen_routing_top8_unique_msl400_v1" &&
                      function(end) == "engine_qwen_routing_parallel128_arm_llvm23_qwen_fused_msl400_v1"))) {
                    ++end;
                }
                if (name == "engine_qwen_moe_pipeline_consume_msl400_v1") {
                    while (end < region.instruction_end && function(end) == name) {
                        ++end;
                    }
                }
                Region logical{region.logical.name + "/" + name, region.logical.layer, begin, end};
                append({std::move(logical), begin, end, begin, end - begin});
                begin = end;
            }
        }
    }

public:
    std::array<bool, 5> capabilities{}; ///< 本次实际stage/draw/dispatch/tile/blit能力。
    uint64_t queried_frequency = 0;     ///< 本次SDK频率原值，独立于legacy校准比例。
    /** @brief 在模型外准备CPU语义分区。 @param logical 原lowering的全节点覆盖。
     * @param detail 是否细分代表层，保留其余完整阶段。
     */
    explicit TensorSampler(std::vector<Region> logical, bool detail = false) :
        logical_(std::move(logical)), detail_(detail) {
    }
    /** @brief 禁止复制设备和TLS关联。 @param other 原对象。 */
    TensorSampler(const TensorSampler& other) = delete;
    /** @brief 禁止覆盖活动对象。 @param other 原对象。 @return 不可用。 */
    TensorSampler& operator=(const TensorSampler& other) = delete;
    /** @brief 原两方向full均预热后创建一次counter及全部descriptors，不在服务时钟里分配。 */
    void prepare() {
        require(!running_ && !prepared_ && cached_count_ == 2 && device_ &&
                    stages_.regions.size() <= snapshot_.raw.size() / 2,
                ErrorCode::invalid_argument,
                "Prime both full tensor graphs before stage preparation");
        constexpr std::array points{MTL::CounterSamplingPointAtStageBoundary,
                                    MTL::CounterSamplingPointAtDrawBoundary,
                                    MTL::CounterSamplingPointAtDispatchBoundary,
                                    MTL::CounterSamplingPointAtTileDispatchBoundary,
                                    MTL::CounterSamplingPointAtBlitBoundary};
        for (size_t i = 0; i < points.size(); ++i) {
            capabilities[i] = device_->supportsCounterSampling(points[i]);
        }
        require(capabilities[0], ErrorCode::unsupported, "Actual stage-boundary sampling unavailable");
        queried_frequency = device_->queryTimestampFrequency();
        MTL::CounterSet* timestamp = nullptr;
        if (auto* sets = device_->counterSets()) {
            for (NS::UInteger i = 0; i < sets->count(); ++i) {
                auto* set = sets->object<MTL::CounterSet>(i);
                if (set && set->name() && set->name()->isEqualToString(MTL::CommonCounterSetTimestamp)) {
                    timestamp = set;
                }
            }
        }
        require(timestamp, ErrorCode::unsupported, "Actual timestamp counter set unavailable");
        auto descriptor = NS::TransferPtr(MTL::CounterSampleBufferDescriptor::alloc()->init());
        require(bool(descriptor), ErrorCode::resource_limit, "Stage counter descriptor allocation");
        descriptor->setCounterSet(timestamp);
        descriptor->setStorageMode(MTL::StorageModeShared);
        descriptor->setSampleCount(512);
        NS::Error* error = nullptr;
        counter_ = NS::TransferPtr(device_->newCounterSampleBuffer(descriptor.get(), &error));
        if (!counter_ || error) {
            fail_owned(Error{ErrorCode::resource_limit,
                             std::format("Stage counter buffer: {}", gpu::detail::sdk_diagnostic(error))});
        }
        require(counter_->sampleCount() == 512 && counter_->device() == device_.get(),
                ErrorCode::resource_limit,
                "Actual stage counter buffer allocation/device/sample count");
        split_.reserve(stages_.regions.size());
        sampled_.reserve(stages_.regions.size());
        for (size_t i = 0; i < stages_.regions.size(); ++i) {
            auto plain = NS::TransferPtr(MTL::ComputePassDescriptor::alloc()->init());
            auto sample = NS::TransferPtr(MTL::ComputePassDescriptor::alloc()->init());
            require(bool(plain) && bool(sample), ErrorCode::resource_limit, "Preallocated stage pass descriptors");
            plain->setDispatchType(MTL::DispatchTypeConcurrent);
            sample->setDispatchType(MTL::DispatchTypeConcurrent);
            auto* attachment = sample->sampleBufferAttachments()->object(0);
            require(attachment, ErrorCode::resource_limit, "Stage counter attachment");
            attachment->setSampleBuffer(counter_.get());
            attachment->setStartOfEncoderSampleIndex(2 * i);
            attachment->setEndOfEncoderSampleIndex(2 * i + 1);
            split_.push_back(std::move(plain));
            sampled_.push_back(std::move(sample));
        }
        prepared_ = true;
    }
    /** @brief 前一窗口成功后才允许切换。 @param mode 本次显式对照模式。 */
    void mode(Mode mode) {
        require(!running_ && (mode == Mode::learn || prepared_),
                ErrorCode::invalid_argument,
                "Stage mode needs completed prepared observer");
        mode_ = mode;
    }
    /** @brief 只在learn第一次方向遇到时分配CPU映射；采样窗口拒绝冷计划。
     * @param plan 原实际编译图。 @param device 原上下文设备。 */
    void begin(const graph::Plan& plan, MTL::Device* device) override {
        require(!running_, ErrorCode::invalid_argument, "Stage observer cannot be reused after incomplete failure");
        snapshot_ = Snapshot{};
        snapshot_.call_sequence = ++begins_;
        require(device && plan.key().output == graph::OutputMode::full_logits && (!device_ || device_.get() == device),
                ErrorCode::invalid_argument,
                "Stage actual full graph/device/reentry");
        size_t index = 0;
        while (index < cached_count_ && cached_[index].plan != &plan) {
            ++index;
        }
        if (index == cached_count_) {
            require(mode_ == Mode::learn && cached_count_ < cached_.size(),
                    ErrorCode::invalid_argument,
                    "Cold graph in stage capture");
            auto current = gpu::detail::make_tensor_stage_plan(plan, logical_);
            if (detail_) {
                refine(plan, current);
            }
            if (!cached_count_) {
                stages_ = std::move(current);
                device_ = NS::RetainPtr(device);
            } else {
                require(current.region_for_instruction == stages_.region_for_instruction &&
                            current.kernels == stages_.kernels && current.blits == stages_.blits &&
                            current.regions.size() == stages_.regions.size(),
                        ErrorCode::invalid_format,
                        "Tensor graph directions have different stage structure");
            }
            cached_[cached_count_++] = Cached{.plan = &plan, .key = plan.key()};
        }
        require(cached_[index].key == plan.key(), ErrorCode::invalid_argument, "Stage cached graph generation changed");
        snapshot_.before = clocks();
        running_ = true;
    }
    /** @brief 仅段首要求原执行器直接换pass，所有实际绑定仍由原编译指令重放。
     * @param instruction 原步骤。 @return 预建descriptor或空。 */
    MTL::ComputePassDescriptor* pass_descriptor(size_t instruction) override {
        require(running_ && snapshot_.encoded == instruction && instruction < stages_.region_for_instruction.size(),
                ErrorCode::invalid_argument,
                "Stage kernel instruction order");
        if (mode_ == Mode::plain || mode_ == Mode::learn) {
            return nullptr;
        }
        const auto region = stages_.region_for_instruction[instruction];
        if (instruction != stages_.regions[region].first_kernel) {
            return nullptr;
        }
        require(region == snapshot_.compute_passes, ErrorCode::invalid_argument, "Stage pass ordinal");
        ++snapshot_.compute_passes;
        return (mode_ == Mode::split ? split_ : sampled_)[region].get();
    }
    /** @brief 原SDK编码后检查完整连续指令覆盖。 @param instruction 原步骤。 */
    void encoded(size_t instruction) override {
        require(running_ && instruction == snapshot_.encoded && instruction < stages_.region_for_instruction.size(),
                ErrorCode::invalid_argument,
                "Stage encoded sequence mismatch");
        ++snapshot_.encoded;
    }
    /** @brief 原wait后保存原件；正常错误判断仍由原执行器完成。 @param command 原命令。 */
    void terminal(MTL::CommandBuffer* command) noexcept override {
        snapshot_.terminal = true;
        try {
            snapshot_.status = uint64_t(command->status());
            auto* error = command->error();
            snapshot_.error = error != nullptr;
            if (error) {
                snapshot_.error_code = int64_t(error->code());
                snapshot_.error_domain_complete =
                    error_text(error->domain(), snapshot_.error_domain, snapshot_.error_domain_bytes);
                snapshot_.error_description_complete = error_text(
                    error->localizedDescription(), snapshot_.error_description, snapshot_.error_description_bytes);
            }
            snapshot_.retained_references = command->retainedReferences();
            if (snapshot_.status == 4 && !snapshot_.error) {
                snapshot_.GPU_begin = command->GPUStartTime();
                snapshot_.GPU_end = command->GPUEndTime();
            }
        }
        catch (...) {
            // 原SDK／数学检查仍继续，观察失败只在原检查成功后的accepted中报告。
            snapshot_.terminal_observation_failed = true;
        }
    }
    /** @brief 原SDK／数学成功后才处理采样；任何失败会在原execute输出和状态提交之前传播。 */
    void accepted() override {
        require(!snapshot_.terminal_observation_failed, ErrorCode::io, "Stage original terminal observation failed");
        require(running_ && snapshot_.terminal && snapshot_.status == 4 && !snapshot_.error &&
                    snapshot_.retained_references && std::isfinite(snapshot_.GPU_begin) &&
                    std::isfinite(snapshot_.GPU_end) && snapshot_.GPU_begin > 0 &&
                    snapshot_.GPU_end > snapshot_.GPU_begin &&
                    snapshot_.encoded == stages_.region_for_instruction.size() &&
                    snapshot_.compute_passes ==
                        ((mode_ == Mode::sampled || mode_ == Mode::split) ? stages_.regions.size() : 0),
                ErrorCode::invalid_format,
                "Stage successful original terminal/full coverage required");
        snapshot_.after = clocks();
        require(snapshot_.before.cpu < snapshot_.after.cpu && snapshot_.before.gpu < snapshot_.after.gpu,
                ErrorCode::invalid_format,
                "Stage paired clocks must advance");
        if (mode_ == Mode::sampled) {
            snapshot_.resolve_begin_ns = command_timing::tick();
            auto data = NS::RetainPtr(counter_->resolveCounterRange(NS::Range::Make(0, 2 * stages_.regions.size())));
            require(data && data->bytes() && data->length() == 16 * stages_.regions.size(),
                    ErrorCode::io,
                    "Complete stage counter resolve required after original success");
            std::memcpy(snapshot_.raw.data(), data->bytes(), data->length());
            snapshot_.raw_samples = 2 * stages_.regions.size();
            snapshot_.resolve_end_ns = command_timing::tick();
            for (size_t i = 0; i < stages_.regions.size(); ++i) {
                const auto begin = snapshot_.raw[2 * i], end = snapshot_.raw[2 * i + 1];
                if (!(begin && end && begin != MTL::CounterErrorValue && end != MTL::CounterErrorValue &&
                      snapshot_.before.gpu <= begin && begin < end && end <= snapshot_.after.gpu)) {
                    snapshot_.first_invalid_sample = int64_t(2 * i);
                    fail(ErrorCode::numerical, "Stage counter invalid/missing/stale/unbracketed sample");
                }
            }
        }
        snapshot_.accepted = true;
        running_ = false;
    }
    /** @brief API成功返回后读取拥有型快照，不能读取未完成／失败窗口。 @return 完整POD记录。 */
    const Snapshot& snapshot() const {
        require(
            !running_ && snapshot_.accepted, ErrorCode::invalid_argument, "Stage snapshot needs successful execute");
        return snapshot_;
    }
    /** @brief 同步失败返回后导出可用原件；不把部分值称为完整，也不解除running隔离。
     * @return 当前原件及terminal／accepted／完整性标志。 */
    const Snapshot& failure_observation() const noexcept {
        return snapshot_;
    }
    /** @brief 借用代次数，不将API前置拒绝冒充当前GPU观察。 @return 实际begin计数。 */
    uint64_t invocations() const noexcept {
        return begins_;
    }
    /** @brief 借用只读阶段计划。 @return 预热后稳定的逻辑／指令映射。 */
    const StagePlan& stages() const noexcept {
        return stages_;
    }
    /** @brief 只在实际后端仍存活时读取首个预热计划；不取得新SDK所有权。
     * @return 原不可变编译计划。 */
    const graph::Plan& plan() const {
        require(cached_count_ > 0, ErrorCode::invalid_argument, "No learned graph stage plan");
        return *cached_[0].plan;
    }
};
} // namespace engine::test::graph_stages
