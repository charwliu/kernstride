/** @file
 * @brief 仅手动探针使用的真实SDK故障来源：有界事件超时和小heap耗尽，不伪造返回状态。
 */
#pragma once
#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <objc/runtime.h>
#include <thread>
#include "../../src/metal/sdk_diagnostics.hpp"
#include "kernstride/error.hpp"
#include "kernstride/json.hpp"

namespace engine::test::sdk_fault {
using V = json::Value; ///< 真实SDK观察的独占记录。
inline constexpr auto options =
    MTL::ResourceStorageModeShared | MTL::ResourceHazardTrackingModeTracked; ///< 小heap与原请求的固定选项。
inline std::atomic<IMP> original_buffer{};  ///< 安装前发布，未命中的线程总是调用原SDK。
inline std::atomic<IMP> original_command{}; ///< 不替换SDK命令对象、status或NSError方法。
/** @brief 仅当前测试线程的一次真实heap分配请求。 */
struct HeapAttempt {
    MTL::Heap* heap = nullptr; ///< 本次已被填满的小heap。
    uint64_t remaining = 0;    ///< 指定第几次长度/选项SDK调用。
    uint64_t calls = 0;        ///< 实际观察调用数。
    uint64_t bytes = 0;        ///< 原请求字节数，不改写参数。
    uint64_t returned = 0;     ///< 实际heap SDK返回的指针值。
    bool hit = false;          ///< 是否真的调用heap SDK。
    bool mismatch = false;     ///< 选项不匹配时拒绝宣称测试通过。
};
inline thread_local HeapAttempt* heap_attempt = nullptr; ///< 后台SDK线程不进入本测试路由。
/** @brief 仅当前线程下一条真实命令增加有界event依赖。 */
struct WaitAttempt {
    MTL::SharedEvent* event = nullptr;         ///< 独占事件，主机最迟15秒释放。
    NS::SharedPtr<MTL::CommandBuffer> command; ///< 保留原SDK命令供完成后检查。
    uint64_t remaining = 1;                    ///< 指定第几次原SDK命令请求。
    uint64_t calls = 0;                        ///< 命中前实际成功创建的命令请求数。
    bool hit = false;                          ///< 只编码一次，不自动重试故障命令。
};
inline thread_local WaitAttempt* wait_attempt = nullptr;  ///< 测试线程专属，不影响其他线程。
inline thread_local uint64_t* command_requests = nullptr; ///< 仅观察本线程公开commandBuffer请求，不改变SDK结果。

/** @brief 限定本测试线程的公开命令请求计数；不将请求次数冒充独立GPU提交证明。 */
class CommandRequests {
    uint64_t count_ = 0; ///< 实际经过路由的本线程请求数，包含返回nil的请求。
public:
    /** @brief 启用一次独占计数，必须在Source安装方法转发之后构造。 */
    CommandRequests() {
        require(!command_requests, ErrorCode::invalid_argument, "Nested SDK command observation");
        command_requests = &count_;
    }
    /** @brief 禁止复制，避免悬空TLS地址。 @param other 原观察器。 */
    CommandRequests(const CommandRequests& other) = delete;
    /** @brief 禁止赋值，保持TLS观察地址和计数所有权。 @param other 原观察器。 @return 不可用。 */
    CommandRequests& operator=(const CommandRequests& other) = delete;
    /** @brief 退出观察，不改写命令或等待任何GPU作业。 */
    ~CommandRequests() noexcept {
        command_requests = nullptr;
    }
    /** @brief 查询本线程原SDK方法请求数。 @return 实际观察次数。 */
    uint64_t count() const noexcept {
        return count_;
    }
};

/** @brief 转发真实SDK或在指定一次调用中返回真实已满heap的结果。
 * @param object 原设备。 @param selector 原选择器。 @param bytes 原长度。 @param flags 原选项。
 * @return 原SDK实际返回值，绝不直接生成空指针或假对象。
 */
inline MTL::Buffer* allocate(id object, SEL selector, NS::UInteger bytes, MTL::ResourceOptions flags) {
    auto* attempt = heap_attempt;
    if (attempt && !attempt->hit) {
        ++attempt->calls;
        if (--attempt->remaining == 0) {
            attempt->mismatch = flags != options || bytes == 0 || bytes > attempt->heap->size();
            if (!attempt->mismatch) {
                attempt->hit = true;
                attempt->bytes = bytes;
                auto* actual = attempt->heap->newBuffer(bytes, flags);
                attempt->returned = reinterpret_cast<uintptr_t>(actual);
                return actual;
            }
        }
    }
    using Call = MTL::Buffer* (*)(id, SEL, NS::UInteger, MTL::ResourceOptions);
    return reinterpret_cast<Call>(original_buffer.load(std::memory_order_acquire))(object, selector, bytes, flags);
}
/** @brief 返回原命令，仅在该命令开头增加等待事件；完成状态仍全部来自驱动。
 * @param object 原队列。 @param selector 原选择器。 @return 原SDK自动释放命令。
 */
inline MTL::CommandBuffer* command(id object, SEL selector) {
    if (command_requests) {
        ++*command_requests;
    }
    using Call = MTL::CommandBuffer* (*)(id, SEL);
    auto* actual = reinterpret_cast<Call>(original_command.load(std::memory_order_acquire))(object, selector);
    if (auto* attempt = wait_attempt; actual && attempt && !attempt->hit) {
        ++attempt->calls;
        if (--attempt->remaining == 0) {
            attempt->hit = true;
            attempt->command = NS::RetainPtr(actual);
            actual->encodeWait(attempt->event, 1);
        }
    }
    return actual;
}
/** @brief 仅本测试进程的公开ObjC方法转发；不改引擎和vendor源码。 */
class Method {
    Class type_;   ///< 实际SDK类。
    SEL selector_; ///< 原公开SDK方法。
    IMP original_; ///< 真实原实现；析构恢复。
public:
    /** @brief 保留ABI和原实现，再安装一次测试路由。
     * @param object 实际SDK对象。 @param name 方法名。 @param replacement 路由。
     * @param original 供后台线程调用的原函数原子槽。
     */
    Method(void* object, const char* name, IMP replacement, std::atomic<IMP>& original) :
        type_(object_getClass(reinterpret_cast<id>(object))), selector_(sel_registerName(name)) {
        auto method = class_getInstanceMethod(type_, selector_);
        require(method, ErrorCode::unsupported, "SDK test method unavailable");
        original_ = method_getImplementation(method);
        original.store(original_, std::memory_order_release);
        // 继承方法只在实际子类增加转发，不能改掉其他SDK类的父实现。
        if (!class_addMethod(type_, selector_, replacement, method_getTypeEncoding(method))) {
            method_setImplementation(class_getInstanceMethod(type_, selector_), replacement);
        }
    }
    /** @brief 禁止复制，避免提前恢复方法。 @param other 原对象。 */
    Method(const Method& other) = delete;
    /** @brief 测试入口已结束时恢复真实SDK方法，不抛异常。 */
    ~Method() noexcept {
        method_setImplementation(class_getInstanceMethod(type_, selector_), original_);
    }
};
/** @brief 只拥有小型SDK资源；所有探针与模型操作均串行。 */
class Source {
    NS::SharedPtr<MTL::Device> device_;      ///< 真实设备。
    NS::SharedPtr<MTL::CommandQueue> queue_; ///< 仅用于确认同类公开队列方法。
    NS::SharedPtr<MTL::Heap> heap_;          ///< 默认1MiB、最多4MiB，绝不耗尽整机内存。
    NS::SharedPtr<MTL::Buffer> held_;        ///< 占满heap；从不设aliasable。
    std::unique_ptr<Method> buffer_method_;  ///< 后创建先恢复。
    std::unique_ptr<Method> command_method_; ///< 命令路由仅在局部TLS启用。
public:
    /** @brief 创建已满heap，验证释放后可重新分配，最后安装公开方法转发。
     * @param capacity 独立heap容量，默认1MiB，最大4MiB；不耗尽整机内存。 */
    explicit Source(uint64_t capacity = uint64_t{1} << 20) {
        auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        device_ = NS::TransferPtr(MTL::CreateSystemDefaultDevice());
        require(bool(device_), ErrorCode::unsupported, "SDK fault test device unavailable");
        queue_ = NS::TransferPtr(device_->newCommandQueue());
        const auto info = device_->heapBufferSizeAndAlign(256, options);
        require(info.align && info.size && info.size <= 65536 && info.align <= 65536,
                ErrorCode::unsupported,
                "SDK small heap geometry");
        auto desc = NS::TransferPtr(MTL::HeapDescriptor::alloc()->init());
        desc->setResourceOptions(options);
        require(capacity >= 65536 && capacity <= (uint64_t{4} << 20) && capacity % info.align == 0,
                ErrorCode::unsupported,
                "SDK bounded heap alignment/capacity");
        desc->setSize(capacity);
        heap_ = NS::TransferPtr(device_->newHeap(desc.get()));
        require(bool(queue_) && bool(heap_) && heap_->size() == capacity,
                ErrorCode::resource_limit,
                "SDK small heap creation");
        held_ = NS::TransferPtr(heap_->newBuffer(heap_->size(), options));
        auto refused = NS::TransferPtr(heap_->newBuffer(256, options));
        require(bool(held_) && !refused && heap_->maxAvailableSize(info.align) == 0,
                ErrorCode::numerical,
                "SDK heap must really be full");
        held_.reset();
        auto released = NS::TransferPtr(heap_->newBuffer(256, options));
        require(bool(released), ErrorCode::numerical, "SDK heap did not recover after release");
        released.reset();
        held_ = NS::TransferPtr(heap_->newBuffer(heap_->size(), options));
        require(bool(held_), ErrorCode::resource_limit, "SDK heap refill");
        buffer_method_ = std::make_unique<Method>(
            device_.get(), "newBufferWithLength:options:", reinterpret_cast<IMP>(&allocate), original_buffer);
        command_method_ =
            std::make_unique<Method>(queue_.get(), "commandBuffer", reinterpret_cast<IMP>(&command), original_command);
    }
    /** @brief 查询已填满的小heap。 @return 不转移所有权。 */
    MTL::Heap* heap() const noexcept {
        return heap_.get();
    }
    /** @brief 释放原满heap的占用者，保留同一个heap对象供恢复请求使用。
     * @return 实际SDK释放前后使用量及最大可用长度，不创建替代heap或改变路由。
     */
    V release_heap_fill() {
        require(bool(held_) && !heap_attempt, ErrorCode::invalid_argument, "Heap fill already released/route active");
        const auto before = uint64_t(heap_->usedSize());
        const auto alignment = device_->heapBufferSizeAndAlign(256, options).align;
        held_.reset();
        const auto after = uint64_t(heap_->usedSize());
        const auto available = uint64_t(heap_->maxAvailableSize(alignment));
        require(before == heap_->size() && after == 0 && available == heap_->size(),
                ErrorCode::numerical,
                "Original SDK heap did not release its complete fill");
        return V(V::Object{{"schema", V(std::string("sdk-same-heap-release-v1"))},
                           {"heap_bytes", json::number(uint64_t(heap_->size()))},
                           {"used_before", json::number(before)},
                           {"used_after", json::number(after)},
                           {"available_after", json::number(available)},
                           {"fill_buffer_released", V(true)}});
    }
    /** @brief 释放并完成重试后重新填满同一heap，供后续故障场景使用。 */
    void refill_heap() {
        require(!held_ && !heap_attempt && heap_->usedSize() == 0,
                ErrorCode::invalid_argument,
                "SDK heap refill needs completely released source");
        held_ = NS::TransferPtr(heap_->newBuffer(heap_->size(), options));
        require(held_ && heap_->usedSize() == heap_->size(), ErrorCode::resource_limit, "SDK bounded heap refill");
    }
    /** @brief 创建本次故障的独占事件。 @return 真实SDK对象。 */
    NS::SharedPtr<MTL::SharedEvent> event() {
        auto event = NS::TransferPtr(device_->newSharedEvent());
        require(bool(event), ErrorCode::resource_limit, "SDK test event allocation");
        return event;
    }
};
/** @brief 在当前线程指定第N次分配改用真实已满heap；不吞引擎原错误。 */
class HeapFailure {
    HeapAttempt attempt_; ///< 单次调用记录。
public:
    /** @brief 启用定点路由。 @param source 已满heap来源。 @param ordinal 第N次SDK调用。 */
    HeapFailure(Source& source, uint64_t ordinal) : attempt_{.heap = source.heap(), .remaining = ordinal} {
        require(!heap_attempt && ordinal > 0, ErrorCode::invalid_argument, "Nested SDK heap test");
        heap_attempt = &attempt_;
    }
    /** @brief 退出本次路由。 */
    ~HeapFailure() noexcept {
        heap_attempt = nullptr;
    }
    /** @brief 导出原参数及真实SDK结果。 @return 完整观察记录。 */
    V report() const {
        return V(V::Object{{"calls", json::number(attempt_.calls)},
                           {"requested_bytes", json::number(attempt_.bytes)},
                           {"heap_bytes", json::number(uint64_t(attempt_.heap->size()))},
                           {"heap_used_bytes", json::number(uint64_t(attempt_.heap->usedSize()))},
                           {"actual_heap_call", V(attempt_.hit)},
                           {"options_mismatch", V(attempt_.mismatch)},
                           {"SDK_returned_nil", V(attempt_.hit && attempt_.returned == 0)},
                           {"device_wide_memory_exhausted", V(false)}});
    }
};
/** @brief 下一条真实命令等待独占事件；驱动若未超时，15秒后主机放行并让测试失败。 */
class DriverTimeout {
    NS::SharedPtr<MTL::SharedEvent> event_; ///< 活到命令及主机线程均结束。
    WaitAttempt attempt_;                   ///< 真实命令对象。
    std::mutex mutex_;                      ///< 仅主机定时线程使用。
    std::condition_variable_any wake_;      ///< 支持停止请求，不等待满15秒。
    bool fallback_ = false;                 ///< 仅join后读取。
    std::jthread release_;                  ///< 最后构造，先停止再释放SDK对象。
public:
    /** @brief 预热后在第N个实际命令增加等待。 @param source SDK来源。 @param ordinal 正命令序号，默认下一条。 */
    explicit DriverTimeout(Source& source, uint64_t ordinal = 1) :
        event_(source.event()), attempt_{.event = event_.get(), .command = {}, .remaining = ordinal} {
        require(!wait_attempt && ordinal > 0, ErrorCode::invalid_argument, "Nested/invalid SDK event test");
        release_ = std::jthread([this](std::stop_token stop) {
            std::unique_lock lock(mutex_);
            wake_.wait_for(lock, stop, std::chrono::seconds(15), [] { return false; });
            if (!stop.stop_requested()) {
                event_->setSignaledValue(1);
                fallback_ = true;
            }
        });
        wait_attempt = &attempt_;
    }
    /** @brief 结束定时与路由；未提交或异常路径也释放等待依赖，不杀进程或伪造完成。 */
    void finish() noexcept {
        wait_attempt = nullptr;
        release_.request_stop();
        wake_.notify_all();
        if (release_.joinable()) {
            release_.join();
        }
        event_->setSignaledValue(1);
    }
    /** @brief 先停止并join，不让事件晚于定时线程释放。 */
    ~DriverTimeout() noexcept {
        finish();
    }
    /** @brief 查询到命中等待为止的原SDK命令数。 @return 实际前缀长度，不替代CommandRequests总计。 */
    uint64_t observed_prefix() const noexcept {
        return attempt_.calls;
    }
    /** @brief 一次性复制真实终态并释放本探针命令引用；调用前必须finish。
     * @return 原状态、完整CF域、码和fallback，不让观察器延长reset期间的旧资源寿命。
     */
    V report() {
        auto original = std::move(attempt_.command);
        auto* cmd = original.get();
        auto* error = cmd ? cmd->error() : nullptr;
        return V(V::Object{{"wait_encoded", V(attempt_.hit)},
                           {"host_fallback_released", V(fallback_)},
                           {"host_release_bound_seconds", json::number(uint64_t{15})},
                           {"status", json::number(uint64_t(cmd ? cmd->status() : 0))},
                           {"domain", V(gpu::detail::sdk_string(error ? error->domain() : nullptr, "none"))},
                           {"code", json::number(int64_t(error ? error->code() : 0))}});
    }
};
} // namespace engine::test::sdk_fault
