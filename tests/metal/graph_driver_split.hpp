/** @file
 * @brief 测试专用的图内event边界；切分后原encoder方法透明转发，失败仍来自原驱动。
 */
#pragma once
#include <array>
#include <cstring>
#include <unordered_map>
#include "sdk_fault_source.hpp"

namespace engine::test::graph_driver {
namespace sdk = sdk_fault;
/** @brief 注入边界，不修改任何status／NSError返回值。 */
enum class Place {
    front,  ///< 原图第一个encoder之前。
    middle, ///< layer20的第16次Delta派发之后，采用测试专用切分。
    tail    ///< 原图最后一个encoder结束之后、commit之前。
};
/** @brief 单次真实命令观察与编码器状态快照。 */
struct Attempt {
    Place place = Place::front;                                          ///< 注入位置。
    MTL::SharedEvent* event = nullptr;                                   ///< 独占事件。
    NS::SharedPtr<MTL::CommandBuffer> command;                           ///< 原命令，报告后释放。
    MTL::ComputeCommandEncoder* original = nullptr;                      ///< 原图持有的encoder，不转移所有权。
    NS::SharedPtr<MTL::ComputeCommandEncoder> replacement;               ///< middle边界后真实新encoder。
    MTL::ComputePipelineState* pipeline = nullptr;                       ///< 最后实际PSO。
    std::string function;                                                ///< 实际原函数名。
    std::string_view delta_function = "engine_delta128_fma16_msl400_v1"; ///< 被测工厂实际Delta入口。
    std::string hit_function;                                            ///< 命中见证时的原函数名。
    std::array<MTL::Buffer*, 31> buffers{};                              ///< 最后原绑定，不延长所有权。
    std::array<NS::UInteger, 31> offsets{};                              ///< 对应原偏移。
    uint64_t dispatches = 0;                                             ///< 实际编码调用数。
    uint64_t occurrences = 0;                                            ///< Delta实际派发序号。
    uint64_t hit_dispatch = 0;                                           ///< 命中时的编码调用序号。
    uint64_t target = 16;            ///< middle为layer20的第16次Delta，tail为最后第30次。
    bool hit = false;                ///< event确实编码。
    bool original_closed = false;    ///< 防止异常路径重复关闭旧encoder。
    bool replacement_closed = false; ///< 最终旧句柄结束时关闭真实新encoder。
    MTL::Buffer* witness = nullptr;  ///< 待提交状态的非公开观察，不用于推理。
    uint64_t witness_offset = 0;     ///< 原状态资源偏移。
    std::vector<std::byte> before;   ///< 注入的固定4KiB标记，证明此前GPU写入发生。
};
inline thread_local Attempt* active = nullptr;                            ///< 只路由当前测试线程。
inline thread_local bool own_thread = false;                              ///< 仅记录本宿主创建的PSO。
inline std::unordered_map<MTL::ComputePipelineState*, std::string> names; ///< 弱指针标签，冷创建更新。
inline std::array<std::atomic<IMP>, 8> originals{};                       ///< 原方法，保持安装顺序。

/** @brief 将旧句柄转发到真实replacement，其他对象不变。 @param object 原接收者。 @return 实际对象。 */
inline id target(id object) {
    return active && active->original == reinterpret_cast<MTL::ComputeCommandEncoder*>(object) && active->replacement
               ? reinterpret_cast<id>(active->replacement.get())
               : object;
}
/** @brief 原SDK工厂并添加图首边界。 @param object 队列。 @param selector 方法。 @return 原命令。 */
inline MTL::CommandBuffer* command(id object, SEL selector) {
    auto* result = reinterpret_cast<MTL::CommandBuffer* (*)(id, SEL)>(originals[0].load())(object, selector);
    if (active && result) {
        require(!active->command, ErrorCode::invalid_argument, "Multiple commands in graph fault window");
        active->command = NS::RetainPtr(result);
        if (active->place == Place::front) {
            result->encodeWait(active->event, 1);
            active->hit = true;
        }
    }
    return result;
}
/** @brief 原PSO创建后记原函数名；无测试TLS的SDK线程完全直通。
 * @param object 设备。 @param selector 方法。 @param function 原函数。 @param error 原错误。 @return 原PSO。 */
inline MTL::ComputePipelineState* pipeline(id object, SEL selector, MTL::Function* function, NS::Error** error) {
    auto* result = reinterpret_cast<MTL::ComputePipelineState* (*)(id, SEL, MTL::Function*, NS::Error**)>(
        originals[1].load())(object, selector, function, error);
    if (result && own_thread) {
        try {
            names[result] = gpu::detail::sdk_string(function ? function->name() : nullptr, "");
        }
        catch (...) {
            result->release();
            throw;
        }
    }
    return result;
}
/** @brief 记录PSO并路由旧encoder。 @param object encoder。 @param selector 方法。 @param pso 原PSO。 */
inline void set_pipeline(id object, SEL selector, MTL::ComputePipelineState* pso) {
    if (active && (!active->original || active->original == reinterpret_cast<MTL::ComputeCommandEncoder*>(object))) {
        if (!active->original) {
            active->original = reinterpret_cast<MTL::ComputeCommandEncoder*>(object);
        }
        active->pipeline = pso;
        const auto found = names.find(pso);
        active->function = found == names.end() ? "" : found->second;
    }
    reinterpret_cast<void (*)(id, SEL, MTL::ComputePipelineState*)>(originals[2].load())(target(object), selector, pso);
}
/** @brief 保存原buffer绑定并转发。 @param object encoder。 @param selector 方法。
 * @param buffer 原资源。 @param offset 原偏移。 @param index 原槽。 */
inline void set_buffer(id object, SEL selector, MTL::Buffer* buffer, NS::UInteger offset, NS::UInteger index) {
    if (active && active->original == reinterpret_cast<MTL::ComputeCommandEncoder*>(object) && index < 31) {
        active->buffers[index] = buffer;
        active->offsets[index] = offset;
    }
    reinterpret_cast<void (*)(id, SEL, MTL::Buffer*, NS::UInteger, NS::UInteger)>(originals[3].load())(
        target(object), selector, buffer, offset, index);
}
/** @brief 记录真实Delta边界，提交前只污染待提交目标的见证片段。 @param object 原encoder。 */
inline void before_dispatch(id object) {
    if (!active || active->original != reinterpret_cast<MTL::ComputeCommandEncoder*>(object)) {
        return;
    }
    ++active->dispatches;
    if (active->function == active->delta_function && ++active->occurrences == active->target) {
        auto* buffer = active->buffers[7];
        const auto offset = active->offsets[7];
        require(buffer && offset <= buffer->length() && buffer->length() - offset >= 4096 && buffer->contents(),
                ErrorCode::bounds,
                "Delta witness resource range");
        require(buffer != active->buffers[5] || offset != active->offsets[5],
                ErrorCode::invalid_argument,
                "Witness must never overwrite committed input state");
        active->witness = buffer;
        active->witness_offset = offset;
        active->before.assign(4096, std::byte{0xa5});
        std::memcpy(static_cast<std::byte*>(buffer->contents()) + offset, active->before.data(), 4096);
        active->hit_dispatch = active->dispatches;
        active->hit_function = active->function;
    }
}
/** @brief 在指定Delta原派发后结束旧encoder、编码event，再无损恢复绑定。 @param object 旧encoder。 */
inline void after_dispatch(id object) {
    if (!active || active->original != reinterpret_cast<MTL::ComputeCommandEncoder*>(object) ||
        active->place != Place::middle || active->hit || active->occurrences != active->target ||
        active->function != active->delta_function) {
        return;
    }
    auto& a = *active;
    a.original_closed = true;
    reinterpret_cast<void (*)(id, SEL)>(originals[7].load())(object, sel_registerName("endEncoding"));
    a.command->encodeWait(a.event, 1);
    a.hit = true;
    a.replacement = NS::RetainPtr(a.command->computeCommandEncoder(MTL::DispatchTypeConcurrent));
    require(bool(a.replacement), ErrorCode::resource_limit, "Fault-boundary replacement encoder");
    reinterpret_cast<void (*)(id, SEL, MTL::ComputePipelineState*)>(originals[2].load())(
        reinterpret_cast<id>(a.replacement.get()), sel_registerName("setComputePipelineState:"), a.pipeline);
    for (NS::UInteger index = 0; index < 31; ++index) {
        if (a.buffers[index]) {
            reinterpret_cast<void (*)(id, SEL, MTL::Buffer*, NS::UInteger, NS::UInteger)>(originals[3].load())(
                reinterpret_cast<id>(a.replacement.get()),
                sel_registerName("setBuffer:offset:atIndex:"),
                a.buffers[index],
                a.offsets[index],
                index);
        }
    }
}
/** @brief 直通直接派发。 @param object encoder。 @param selector 方法。 @param groups 网格。 @param threads 组。 */
inline void direct(id object, SEL selector, MTL::Size groups, MTL::Size threads) {
    before_dispatch(object);
    reinterpret_cast<void (*)(id, SEL, MTL::Size, MTL::Size)>(originals[4].load())(
        target(object), selector, groups, threads);
    after_dispatch(object);
}
/** @brief 直通间接派发。 @param object encoder。 @param selector 方法。 @param buffer 参数。
 * @param offset 原偏移。 @param threads 组。 */
inline void indirect(id object, SEL selector, MTL::Buffer* buffer, NS::UInteger offset, MTL::Size threads) {
    before_dispatch(object);
    reinterpret_cast<void (*)(id, SEL, MTL::Buffer*, NS::UInteger, MTL::Size)>(originals[5].load())(
        target(object), selector, buffer, offset, threads);
    after_dispatch(object);
}
/** @brief 旧encoder屏障转发到实际encoder。 @param object encoder。 @param selector 方法。 @param scope 范围。 */
inline void barrier(id object, SEL selector, MTL::BarrierScope scope) {
    reinterpret_cast<void (*)(id, SEL, MTL::BarrierScope)>(originals[6].load())(target(object), selector, scope);
}
/** @brief 最终关闭实际encoder并可添加整图尾部event。 @param object encoder。 @param selector 方法。 */
inline void end(id object, SEL selector) {
    if (active && active->original == reinterpret_cast<MTL::ComputeCommandEncoder*>(object)) {
        auto& a = *active;
        if (a.original_closed) {
            if (a.replacement && !a.replacement_closed) {
                a.replacement_closed = true;
                reinterpret_cast<void (*)(id, SEL)>(originals[7].load())(reinterpret_cast<id>(a.replacement.get()),
                                                                         selector);
            }
            return;
        }
        a.original_closed = true;
        reinterpret_cast<void (*)(id, SEL)>(originals[7].load())(object, selector);
        if (a.place == Place::tail && !a.hit) {
            a.command->encodeWait(a.event, 1);
            a.hit = true;
        }
        return;
    }
    reinterpret_cast<void (*)(id, SEL)>(originals[7].load())(object, selector);
}
/** @brief 八个测试方法的独占安装，SDK Source必须先构造、后销毁。 */
class Hooks {
    std::array<std::unique_ptr<sdk::Method>, 8> methods_; ///< 析构时自动恢复真实方法。
public:
    /** @brief 只创建用于获取实际类的对象，不提交GPU工作。 */
    Hooks() {
        require(!own_thread, ErrorCode::invalid_argument, "Graph fault hooks already owned");
        auto device = NS::TransferPtr(MTL::CreateSystemDefaultDevice());
        require(bool(device), ErrorCode::unsupported, "Graph fault hook device");
        auto queue = NS::TransferPtr(device->newCommandQueue());
        require(bool(queue), ErrorCode::resource_limit, "Graph fault hook queue");
        auto cmd = NS::RetainPtr(queue->commandBuffer());
        require(bool(cmd), ErrorCode::resource_limit, "Graph fault hook command");
        auto encoder = NS::RetainPtr(cmd->computeCommandEncoder(MTL::DispatchTypeConcurrent));
        require(device && queue && cmd && encoder, ErrorCode::resource_limit, "Graph fault hook exemplars");
        encoder->endEncoding();
        methods_[0] =
            std::make_unique<sdk::Method>(queue.get(), "commandBuffer", reinterpret_cast<IMP>(&command), originals[0]);
        methods_[1] = std::make_unique<sdk::Method>(
            device.get(), "newComputePipelineStateWithFunction:error:", reinterpret_cast<IMP>(&pipeline), originals[1]);
        const std::array<const char*, 6> selectors{
            "setComputePipelineState:",
            "setBuffer:offset:atIndex:",
            "dispatchThreadgroups:threadsPerThreadgroup:",
            "dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:",
            "memoryBarrierWithScope:",
            "endEncoding"};
        const std::array<IMP, 6> replacements{reinterpret_cast<IMP>(&set_pipeline),
                                              reinterpret_cast<IMP>(&set_buffer),
                                              reinterpret_cast<IMP>(&direct),
                                              reinterpret_cast<IMP>(&indirect),
                                              reinterpret_cast<IMP>(&barrier),
                                              reinterpret_cast<IMP>(&end)};
        for (size_t i = 0; i < selectors.size(); ++i) {
            methods_[i + 2] =
                std::make_unique<sdk::Method>(encoder.get(), selectors[i], replacements[i], originals[i + 2]);
        }
        own_thread = true;
    }
    /** @brief 禁止复制。 @param other 原对象。 */
    Hooks(const Hooks& other) = delete;
    /** @brief 结束当前测试线程记录；方法字段随后恢复。 */
    ~Hooks() {
        own_thread = false;
        names.clear();
    }
};
/** @brief 有界event故障或已放行正对照，必须在完成原命令后导出报告。 */
class Fault {
    NS::SharedPtr<MTL::SharedEvent> event_; ///< 生命周期覆盖原命令及释放线程。
    Attempt attempt_;                       ///< 当前真实编码观察。
    std::mutex mutex_;                      ///< 定时线程保护。
    std::condition_variable_any wake_;      ///< 请求停止时立即结束。
    bool fallback_ = false;                 ///< 仅join后读取。
    bool signaled_;                         ///< 正对照不期望驱动错误。
    std::jthread release_;                  ///< 最后构造，最先停止。
public:
    /** @brief 安装本线程一次故障。 @param source 真实SDK事件源。 @param place 位置。
     * @param signaled 是否预先放行，用于无损切分正对照。
     * @param delta_function 被测工厂实际Delta函数，旧工厂默认保持。 */
    Fault(sdk::Source& source, Place place, bool signaled = false,
          std::string_view delta_function = "engine_delta128_fma16_msl400_v1") :
        event_(source.event()), signaled_(signaled) {
        require(!active, ErrorCode::invalid_argument, "Nested graph driver fault");
        attempt_.place = place;
        attempt_.delta_function = delta_function;
        attempt_.event = event_.get();
        attempt_.target = place == Place::tail ? 30 : 16;
        if (signaled) {
            event_->setSignaledValue(1);
        } else {
            release_ = std::jthread([this](std::stop_token stop) {
                std::unique_lock lock(mutex_);
                wake_.wait_for(lock, stop, std::chrono::seconds(15), [] { return false; });
                if (!stop.stop_requested()) {
                    event_->setSignaledValue(1);
                    fallback_ = true;
                }
            });
        }
        active = &attempt_;
    }
    /** @brief 停止线程及路由，保留原观察供报告；异常路径也不会留下阻塞事件。 */
    void finish() noexcept {
        active = nullptr;
        release_.request_stop();
        wake_.notify_all();
        if (release_.joinable()) {
            release_.join();
        }
        event_->setSignaledValue(1);
    }
    /** @brief 不抛出并先停止释放线程。 */
    ~Fault() {
        finish();
    }
    /** @brief 导出见证原字节，只供诊断，不能作为成功推理状态。 @return 0或4096字节。 */
    std::vector<std::byte> witness() const {
        require(active != &attempt_ && !release_.joinable(),
                ErrorCode::invalid_argument,
                "Finish graph fault before witness read");
        require(!attempt_.command || attempt_.command->status() == MTL::CommandBufferStatusCompleted ||
                    attempt_.command->status() == MTL::CommandBufferStatusError,
                ErrorCode::io,
                "Never read witness before original command terminal");
        if (!attempt_.witness) {
            return {};
        }
        const auto* bytes = static_cast<const std::byte*>(attempt_.witness->contents()) + attempt_.witness_offset;
        return {bytes, bytes + attempt_.before.size()};
    }
    /** @brief finish后复制原状态并释放旧command／encoder引用，避免污染后续重建寿命。
     * @return 原SDK错误及明确测试切分元数据。 */
    sdk::V report() {
        require(active != &attempt_ && !release_.joinable(),
                ErrorCode::invalid_argument,
                "Finish graph fault before report");
        auto data = witness();
        auto cmd = std::move(attempt_.command);
        auto encoder = std::move(attempt_.replacement);
        auto* error = cmd ? cmd->error() : nullptr;
        return sdk::V(
            sdk::V::Object{{"status", json::number(uint64_t(cmd ? cmd->status() : 0))},
                           {"domain", sdk::V(gpu::detail::sdk_string(error ? error->domain() : nullptr, "none"))},
                           {"code", json::number(int64_t(error ? error->code() : 0))},
                           {"diagnostic", sdk::V(gpu::detail::sdk_diagnostic(error))},
                           {"wait_encoded", sdk::V(attempt_.hit)},
                           {"host_fallback_released", sdk::V(fallback_)},
                           {"host_release_bound_seconds", json::number(uint64_t{15})},
                           {"signaled_positive_control", sdk::V(signaled_)},
                           {"delta_occurrences", json::number(attempt_.occurrences)},
                           {"target_delta", json::number(attempt_.target)},
                           {"hit_encoded_dispatch", json::number(attempt_.hit_dispatch)},
                           {"encoded_dispatches", json::number(attempt_.dispatches)},
                           {"hit_function", sdk::V(attempt_.hit_function)},
                           {"replacement_encoder", sdk::V(bool(encoder))},
                           {"replacement_closed", sdk::V(attempt_.replacement_closed)},
                           {"witness_bytes", json::number(uint64_t(data.size()))},
                           {"witness_canary_changed", sdk::V(!data.empty() && data != attempt_.before)},
                           {"test_only_encoder_split", sdk::V(attempt_.place == Place::middle)}});
    }
};
} // namespace engine::test::graph_driver
