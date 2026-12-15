/** @file
 * @brief 当前完整服务的有界SDK缓冲创建观察；只发布采样高水位，不发布逐事件表。
 */
#pragma once
#include <algorithm>
#include <array>
#include <memory>
#include <print>
#include <set>
#include <string>
#include <string_view>
// 原头还定义逐事件JSON/footprint辅助函数，本探针不调用，保留其原文件字节。
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-function"
#include "gpu_resource_observer.hpp"
#pragma clang diagnostic pop

namespace engine::test::current_resources {
namespace observed = resource_observer; ///< 原样转发三种公开SDK缓冲创建。
using Hooks = observed::Installation;   ///< 既有观察器实际安装类，不新实现SDK拦截。
using BaseMain = int (*)(int, char**);  ///< 原宿主入口，返回码不得由观测完整性替换。

/** @brief 将既有有界表归约为一个小JSON，不分配或保存逐事件JSON。
 * @param trace 原表。 @param family 当前服务名称。 @param code 原宿主返回码。
 * @return 独立计数及明确限定的采样峰值。
 */
inline json::Value summary(const observed::Trace& trace, std::string_view family, int code) {
    using V = json::Value;
    std::array<uint64_t, 3> calls{};
    std::set<uint64_t> devices;
    uint64_t high_water = 0, nil_count = 0;
    for (size_t i = 0; i < trace.count; ++i) {
        const auto& event = trace.rows[i];
        ++calls[static_cast<size_t>(event.kind)];
        devices.insert(event.device);
        high_water = std::max(high_water, event.device_allocated);
        nil_count += event.returned == 0;
    }
    const bool complete = !trace.overflow && trace.count == trace.calls && trace.calls != 0;
    rusage usage{};
    const auto rss_code = getrusage(RUSAGE_SELF, &usage);
    const auto rss_error = rss_code == 0 ? 0 : errno;
    return V(V::Object{
        {"record", V(std::string("sdk_memory"))},
        {"schema", V(std::string("current-service-buffer-sampled-memory-v1"))},
        {"service", V(std::string(family))},
        {"base_main_return", json::number(int64_t(code))},
        {"complete_observation", V(complete)},
        {"buffer_creation_sampled_device_high_water_bytes", trace.count ? json::number(high_water) : V()},
        {"metric", V(std::string("buffer-creation sampled device high-water"))},
        {"sdk_calls", json::number(trace.calls)},
        {"sampled_events", json::number(uint64_t(trace.count))},
        {"event_capacity", json::number(uint64_t(observed::capacity))},
        {"observer_trace_storage_bytes", json::number(uint64_t(sizeof(observed::Trace)))},
        {"event_overflow", V(trace.overflow)},
        {"length_calls", json::number(calls[0])},
        {"copy_calls", json::number(calls[1])},
        {"no_copy_calls", json::number(calls[2])},
        {"sampled_nil_returns", json::number(nil_count)},
        {"sampled_device_count", json::number(uint64_t(devices.size()))},
        {"getrusage_self_return", json::number(int64_t(rss_code))},
        {"getrusage_self_errno", json::number(int64_t(rss_error))},
        {"process_peak_rss_bytes", rss_code == 0 ? json::number(uint64_t(usage.ru_maxrss)) : V()},
        {"rss_source", V(std::string("Darwin getrusage(RUSAGE_SELF).ru_maxrss; bytes; includes observer"))},
        {"scope",
         V(std::string(
             "current-thread outermost three public newBuffer selectors around original main; "
             "timing mode includes fresh session create, lazy prepare, resets, seven requests and teardown"))},
        {"limitations",
         V(std::string("max of post-buffer-creation device.currentAllocatedSize readings; "
                       "not all background/heap/texture allocations, not instantaneous physical peak; "
                       "overflow means only retained prefix sampled; per-device maximum, not sum"))},
        {"instrumentation_overhead_present", V(true)},
        {"observer_device_created_before_base_main", V(true)},
        {"physical_peak_bytes", V()},
        {"performance_acceptance", V(false)}});
}

/** @brief 在原宿主完整生命周期外开启一个观察窗口；所有原SDK方法及TLS由RAII恢复。
 * @param argc 原参数数。 @param argv 原参数。 @param base 原宿主入口。
 * @param family 当前服务名称。 @return 原宿主返回码；未能调用宿主时为1。
 */
inline int run(int argc, char** argv, BaseMain base, std::string_view family) {
    int code = 1;
    bool returned = false;
    try {
        auto trace = std::make_unique<observed::Trace>();
        auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        auto device = NS::TransferPtr(MTL::CreateSystemDefaultDevice());
        require(device.get(), ErrorCode::unsupported, "Current resource probe needs actual Metal device");
        {
            Hooks hooks(device.get());
            observed::Window window(*trace);
            code = base(argc, argv);
            returned = true;
        }
        std::println("{}", json::dump(summary(*trace, family, code)));
    }
    catch (const std::exception& error) {
        std::println(stderr, "Current resource observation: {}", error.what());
        // 观察表或JSON发布失败也不能将已返回的原main成功/错误码改写为另一个结果。
        return returned ? code : 1;
    }
    return code;
}
} // namespace engine::test::current_resources
