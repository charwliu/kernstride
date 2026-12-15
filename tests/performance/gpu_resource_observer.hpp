/** @file
 * @brief QA资源请求观察器：原样转发三类公开SDK缓冲创建，记录请求与实际设备分配读数。
 */
#pragma once
#include <Metal/Metal.hpp>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <libproc.h>
#include <string_view>
#include <sys/resource.h>
#include <unistd.h>
#include "../metal/sdk_fault_source.hpp"
#include "kernstride/error.hpp"
#include "kernstride/json.hpp"

/** @brief 当前线程资源请求的独立QA实现；不进入生产执行器。 */
namespace engine::test::resource_observer {
namespace {
    using Clock = std::chrono::steady_clock; ///< 只测原始SDK调用区间，不称为纯CPU计算时间。
    using V = json::Value;                   ///< 拥有型原始读数。
    constexpr size_t capacity = 8192;        ///< 有界观察存储，溢出不截断为成功。
    /** @brief 公开创建选择器，copy请求和no-copy映射分别记录。 */
    enum class Kind : uint32_t {
        length, ///< 只指定长度的公开创建。
        copy,   ///< 从原指针复制的公开创建。
        alias   ///< 保留原no-copy指针及释放block。
    };
    /** @brief 一次最外层公开SDK创建的原参数与返回读数。 */
    struct Event {
        Kind kind{};                   ///< 真实选择器类别。
        uint64_t requested = 0;        ///< 原请求字节，不等于物理页数。
        uint64_t options = 0;          ///< 原资源选项位。
        uint64_t device = 0;           ///< SDK实际接收对象的地址，仅供代际关联。
        uint64_t returned = 0;         ///< 原返回对象地址，nil为0，不额外持有。
        uint64_t returned_length = 0;  ///< 非nil原对象的公开length。
        uint64_t host_begin = 0;       ///< 原SDK调用前稳态时钟纳秒。
        uint64_t host_end = 0;         ///< 原SDK返回后稳态时钟纳秒。
        uint64_t device_allocated = 0; ///< 对实际接收device查询currentAllocatedSize，不是进程footprint。
    };
    /** @brief 一个同步采样窗口的记录；后台线程和递归转发不计入本线程请求。 */
    struct Trace {
        std::array<Event, capacity> rows{}; ///< 不在SDK转发里分配内存。
        uint64_t calls = 0;                 ///< 全部已进入的最外层调用数，溢出后仍累计。
        size_t count = 0;                   ///< 实际保存的有界记录数。
        bool overflow = false;              ///< 超出容量即不允许成功发布。
    };
    thread_local Trace* active = nullptr; ///< 当前线程窗口，不伪装覆盖后台SDK分配。
    thread_local bool recursion = false;  ///< 同一公开调用内部转发只记一次。
    std::atomic<IMP> original_length{};   ///< newBufferWithLength的原实现。
    std::atomic<IMP> original_copy{};     ///< newBufferWithBytes的原实现。
    std::atomic<IMP> original_alias{};    ///< newBufferWithBytesNoCopy的原实现。
    std::atomic<bool> installed = false;  ///< 禁止同一进程叠加本观察器，防止覆盖原方法槽。

    /** @brief 构造失败也释放安装权，不允许空设备或嵌套安装。 */
    class Claim {
    public:
        /** @brief 在任何方法变更前领取唯一安装权。 @param device 原实际设备。 */
        explicit Claim(MTL::Device* device) {
            require(device, ErrorCode::invalid_argument, "Resource observer requires actual SDK device");
            bool expected = false;
            require(installed.compare_exchange_strong(expected, true),
                    ErrorCode::invalid_argument,
                    "Resource observer already installed");
        }
        /** @brief 不复制唯一安装权。 @param other 原持有者。 */
        Claim(const Claim& other) = delete;
        /** @brief 全部方法恢复后释放权利。 */
        ~Claim() noexcept {
            installed.store(false);
        }
    };

    /** @brief 稳态时钟原始纳秒。 @return 当前时刻；不与其他时钟epoch相减。 */
    uint64_t now() noexcept {
        return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count());
    }
    /** @brief 只追加原件，容量满时保留明确拒绝标记。 @param trace 窗口。 @param event 原事件。 */
    void append(Trace& trace, Event event) noexcept {
        ++trace.calls;
        if (trace.count == trace.rows.size()) {
            trace.overflow = true;
        } else {
            trace.rows[trace.count++] = event;
        }
    }
    /** @brief 恢复递归标志，SDK异常传播时不吞掉主错误。 */
    struct Recursion {
        /** @brief 进入最外层观察。 */
        Recursion() noexcept {
            recursion = true;
        }
        /** @brief 恢复当前线程。 */
        ~Recursion() noexcept {
            recursion = false;
        }
    };
    /** @brief 原调用后才查询实际返回对象，nil不解引用。
     * @tparam Call 原调用封装。 @param kind 选择器。 @param object 原设备。 @param bytes 请求。
     * @param options 原选项。 @param call 原方法。 @return 原样+1结果，不retain或release。
     */
    template <class Call>
    MTL::Buffer* observe(Kind kind, id object, NS::UInteger bytes, MTL::ResourceOptions options, Call&& call) {
        auto* trace = active;
        if (!trace || recursion) {
            return call();
        }
        Recursion guard;
        const auto begin = now();
        auto* result = call();
        const auto end = now();
        append(*trace,
               Event{kind,
                     uint64_t(bytes),
                     uint64_t(options),
                     uint64_t(reinterpret_cast<uintptr_t>(object)),
                     uint64_t(reinterpret_cast<uintptr_t>(result)),
                     result ? uint64_t(result->length()) : 0,
                     begin,
                     end,
                     uint64_t(reinterpret_cast<MTL::Device*>(object)->currentAllocatedSize())});
        return result;
    }
    /** @brief 原样转发公开长度创建。 @param object 原设备。 @param selector 原选择器。
     * @param bytes 字节。 @param options 原选项。 @return 原返回值。
     */
    MTL::Buffer* length(id object, SEL selector, NS::UInteger bytes, MTL::ResourceOptions options) {
        using Call = MTL::Buffer* (*)(id, SEL, NS::UInteger, MTL::ResourceOptions);
        const auto call = reinterpret_cast<Call>(original_length.load(std::memory_order_acquire));
        return observe(Kind::length, object, bytes, options, [&] { return call(object, selector, bytes, options); });
    }
    /** @brief 原样转发公开复制创建，不读取借用源指针。 @param object 原设备。 @param selector 原选择器。
     * @param pointer 原字节指针。 @param bytes 字节。 @param options 原选项。 @return 原返回值。
     */
    MTL::Buffer* copy(id object, SEL selector, const void* pointer, NS::UInteger bytes, MTL::ResourceOptions options) {
        using Call = MTL::Buffer* (*)(id, SEL, const void*, NS::UInteger, MTL::ResourceOptions);
        const auto call = reinterpret_cast<Call>(original_copy.load(std::memory_order_acquire));
        return observe(
            Kind::copy, object, bytes, options, [&] { return call(object, selector, pointer, bytes, options); });
    }
    /** @brief 原样转发no-copy创建及原block，不调用、复制或保留借用block。
     * @param object 原设备。 @param selector 原选择器。 @param pointer 原指针。 @param bytes 字节。
     * @param options 原选项。 @param deallocator 原SDK block。 @return 原返回值。
     */
    MTL::Buffer* alias(id object, SEL selector, const void* pointer, NS::UInteger bytes, MTL::ResourceOptions options,
                       void (^deallocator)(void*, NS::UInteger)) {
        using Call =
            MTL::Buffer* (*)(id, SEL, const void*, NS::UInteger, MTL::ResourceOptions, void (^)(void*, NS::UInteger));
        const auto call = reinterpret_cast<Call>(original_alias.load(std::memory_order_acquire));
        return observe(Kind::alias, object, bytes, options, [&] {
            return call(object, selector, pointer, bytes, options, deallocator);
        });
    }
    /** @brief 安装和恢复真实SDK方法；窗口外仍只转发原方法。 */
    class Installation {
        Claim claim_;              ///< 最先建立、最后销毁的安装权。
        sdk_fault::Method length_; ///< 最外层长度创建。
        sdk_fault::Method copy_;   ///< 最外层复制创建。
        sdk_fault::Method alias_;  ///< 最外层no-copy创建。
    public:
        /** @brief 绑定实际原设备类。 @param device 仍存活的SDK设备。 */
        explicit Installation(MTL::Device* device) :
            claim_(device),
            length_(device, "newBufferWithLength:options:", reinterpret_cast<IMP>(&length), original_length),
            copy_(device, "newBufferWithBytes:length:options:", reinterpret_cast<IMP>(&copy), original_copy),
            alias_(device, "newBufferWithBytesNoCopy:length:options:deallocator:", reinterpret_cast<IMP>(&alias),
                   original_alias) {
        }
    };
    /** @brief 只开启一次当前线程采样；异常时恢复TLS。 */
    class Window {
    public:
        /** @brief 安装有界表。 @param trace 已预分配的空表。 */
        explicit Window(Trace& trace) {
            require(!active && !recursion, ErrorCode::invalid_argument, "Nested resource observation");
            active = &trace;
        }
        /** @brief 禁止借用窗口复制。 @param other 原窗口。 */
        Window(const Window& other) = delete;
        /** @brief 同步调用结束后清除借用。 */
        ~Window() noexcept {
            active = nullptr;
        }
    };
    /** @brief 当前进程的OS物理footprint，不与共享Metal资源字节相加。 @return 成功读数或原errno。 */
    V process_memory() {
        rusage_info_v4 info{};
        const auto code = proc_pid_rusage(getpid(), RUSAGE_INFO_V4, reinterpret_cast<rusage_info_t*>(&info));
        const auto error = code == 0 ? 0 : errno;
        return V(V::Object{
            {"proc_pid_rusage_return", json::number(int64_t(code))},
            {"errno", json::number(int64_t(error))},
            {"physical_footprint_bytes", code == 0 ? json::number(info.ri_phys_footprint) : V()},
            {"lifetime_max_physical_footprint_bytes",
             code == 0 ? json::number(info.ri_lifetime_max_phys_footprint) : V()},
            {"resident_size_bytes", code == 0 ? json::number(info.ri_resident_size) : V()},
            {"scope",
             V(std::string(
                 "whole current process; lifetime maximum includes setup/warmup; overlaps shared Metal memory"))}});
    }
    /** @brief 有界原件和明确盲区，不将请求数、别名或SDK分配量当作物理峰值。
     * @param trace 原表。 @return 拥有型JSON；溢出仍保留原件并标记不完整。
     */
    V document(const Trace& trace) {
        V::Array rows;
        for (size_t i = 0; i < trace.count; ++i) {
            const auto& r = trace.rows[i];
            const std::string_view selector = r.kind == Kind::length ? "newBufferWithLength:options:"
                                              : r.kind == Kind::copy
                                                  ? "newBufferWithBytes:length:options:"
                                                  : "newBufferWithBytesNoCopy:length:options:deallocator:";
            rows.emplace_back(
                V::Object{{"selector", V(std::string(selector))},
                          {"requested_bytes", json::number(r.requested)},
                          {"resource_options", json::number(r.options)},
                          {"device_address", json::number(r.device)},
                          {"returned_buffer_address", json::number(r.returned)},
                          {"returned_nil", V(r.returned == 0)},
                          {"returned_buffer_length", r.returned ? json::number(r.returned_length) : V()},
                          {"host_begin_ns", json::number(r.host_begin)},
                          {"host_end_ns", json::number(r.host_end)},
                          {"device_current_allocated_bytes_after_call", json::number(r.device_allocated)}});
        }
        return V(V::Object{{"schema", V(std::string("GPU-SDK-resource-requests-v1"))},
                           {"calls", json::number(trace.calls)},
                           {"saved_events", json::number(uint64_t(trace.count))},
                           {"capacity", json::number(uint64_t(capacity))},
                           {"overflow", V(trace.overflow)},
                           {"scope",
                            V(std::string("current thread top-level three ordinary newBuffer selectors only; excludes "
                                          "sparse/heap and internal paths"))},
                           {"complete_current_thread_requests", V(!trace.overflow && trace.calls == trace.count)},
                           {"events", V(std::move(rows))},
                           {"background_threads_observed", V(false)},
                           {"heap_texture_and_driver_internal_allocations_observed", V(false)},
                           {"deallocations_or_live_buffer_inventory_observed", V(false)},
                           {"SDK_request_bytes_are_physical_pages", V(false)},
                           {"alias_bytes_are_upload_copy_bytes", V(false)},
                           {"device_allocated_bytes_are_process_footprint", V(false)},
                           {"all_CPU_copy_bytes", V()},
                           {"complete_instantaneous_physical_peak_bytes", V()},
                           {"instrumentation_overhead_present", V(true)},
                           {"performance_acceptance", V(false)}});
    }
} // namespace
} // namespace engine::test::resource_observer
