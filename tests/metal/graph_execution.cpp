/** @file
 * @brief 原生Boost.UT整图执行组件；完整小数组、真实SDK调用及有界驱动错误证据。
 * @note 无模型或性能结论；默认不执行GPU，--run仅供父串行调度。
 */
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <boost/ut.hpp>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <print>

#include "kernstride/json.hpp"
#include "kernstride/metal_matvec.hpp"
#include "runtime.hpp"
#include "sdk_fault_source.hpp"

namespace {
using namespace engine;
using namespace boost::ut;
namespace g = engine::graph;
namespace fs = std::filesystem;
namespace sdk = engine::test::sdk_fault;
using V = json::Value;                          ///< 原始拥有型记录。
constexpr uint64_t budget = uint64_t{32} << 20; ///< 仅逻辑资源预算，不签物理内存上限。
constexpr std::string_view pointwise = "engine_pointwise_f32_ieee_msl400_v1";
constexpr std::string_view gate = "engine_qwen_moe_dispatch_guard_msl400_v1";
constexpr std::array<int32_t, 8> first_x{-8, -4, -2, 0, 2, 4, 8, 16};
constexpr std::array<int32_t, 8> first_y{1, 2, 3, 4, 5, 6, 7, 8};
constexpr std::array<int32_t, 8> second_x{-16, -8, -4, 0, 4, 8, 16, 32};
constexpr std::array<int32_t, 8> second_y{8, 7, 6, 5, 4, 3, 2, 1};
static_assert(sizeof(float) == 4 && std::endian::native == std::endian::little);

/** @brief 提取成功结果，失败由Boost.UT终止当前案例。 @tparam T 结果类型。 @param value 实际返回。 @return 值。 */
template <class T>
T take(Result<T> value) {
    expect(value.has_value()) << (value ? "" : value.error().message) << fatal;
    return std::move(*value);
}
/** @brief 仅独占发布原始字节。 @param path 全新文件。 @param bytes 完整内容。 */
void save_bytes(const fs::path& path, std::span<const std::byte> bytes) {
    std::ofstream file(path, std::ios::binary | std::ios::out | std::ios::noreplace);
    require(file.is_open(), ErrorCode::io, "Exclusive graph capture file");
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    file.close();
}
/** @brief 独占保存JSON。 @param path 全新文件。 @param value 原件。 */
void save_json(const fs::path& path, const V& value) {
    const auto text = json::dump(value) + "\n";
    save_bytes(path, std::as_bytes(std::span(text.data(), text.size())));
}
/** @brief 复制真实小参数的完整位。 @tparam T 平凡值。 @param value 原值。 @return 拥有型字节。 */
template <class T>
std::vector<std::byte> bytes_of(const T& value) {
    const auto view = std::as_bytes(std::span(&value, 1));
    return {view.begin(), view.end()};
}
/** @brief 精确小整数转换，不依赖设备运算求参考。 @param values 小整数。 @return F32完整位。 */
std::array<uint32_t, 8> float_bits(const std::array<int32_t, 8>& values) {
    std::array<uint32_t, 8> result{};
    for (size_t i = 0; i < values.size(); ++i) {
        result[i] = std::bit_cast<uint32_t>(static_cast<float>(values[i]));
    }
    return result;
}
/** @brief 实际公开SDK选择器类别。 */
enum class Kind : size_t {
    factory,
    commit,
    wait,
    buffer,
    pipeline,
    concurrent,
    serial,
    blit,
    bind,
    direct,
    indirect,
    barrier,
    end_compute,
    end_blit,
    copy,
    fill,
    buffer_binding,
    buffer_batch,
    count
};
constexpr std::array<std::string_view, static_cast<size_t>(Kind::count)> kind_names{"command_factory",
                                                                                    "commit",
                                                                                    "wait",
                                                                                    "newBuffer",
                                                                                    "newPSO",
                                                                                    "concurrent_encoder",
                                                                                    "serial_encoder",
                                                                                    "blit_encoder",
                                                                                    "set_pipeline",
                                                                                    "direct_dispatch",
                                                                                    "indirect_dispatch",
                                                                                    "buffer_barrier",
                                                                                    "end_compute",
                                                                                    "end_blit",
                                                                                    "copy",
                                                                                    "fill",
                                                                                    "buffer_binding",
                                                                                    "buffer_batch"};
/** @brief 一次SDK原方法入口和正常返回；异常不伪装成nil。 */
struct Event {
    std::array<std::array<uint64_t, 2>, 31> batch{};
    Kind kind{};                      ///< 原选择器。
    uint64_t object = 0;              ///< 原接收对象。
    std::array<uint64_t, 8> args{};   ///< 原参数、尺寸和偏移。
    uint64_t result = 0;              ///< 原返回指针／已观察的真实状态。
    bool returned = false;            ///< 原方法已正常返回。
    bool injected = false;            ///< 原返回后注入宿主异常，不冒充驱动错误。
    std::array<char, 128> function{}; ///< 实际SDK函数名，截断使原件失效。
};
/** @brief 窗口外预分配，不在原方法回调中扩容。 */
struct Trace {
    std::array<Event, 512> events{};                                ///< 有界完整原始记录。
    std::array<uint64_t, static_cast<size_t>(Kind::count)> calls{}; ///< 原方法入口数。
    std::array<unsigned, static_cast<size_t>(Kind::count)> depth{}; ///< 同选择器重入深度。
    size_t used = 0;                                                ///< 实际已记录项数。
    bool overflow = false;                                          ///< 不足时仍转发，但禁止宣称通过。
    bool reentry = false;                                           ///< 同线程同选择器重入使诊断失效。
    bool throw_bind = false;                                        ///< 一次真实bind返回后抛原主错。
    bool throw_end = false;                                         ///< 一次真实compute end返回后抛清理错。
    bool bind_injected = false;                                     ///< 主错已命中。
    bool end_injected = false;                                      ///< 清理错已命中。
    NS::SharedPtr<MTL::CommandBuffer> command;                      ///< 仅保留真实命令以在窗口外读取原NSError。
};
thread_local Trace* active = nullptr;                                      ///< 只观察父串行宿主线程。
std::array<std::atomic<IMP>, static_cast<size_t>(Kind::count)> original{}; ///< 每选择器独立原实现。
/** @brief 窗口及异常路径均保持深度正确，不构造SDK错误文本。 */
struct Call {
    Trace* trace = active;  ///< 当前独占窗口。
    Kind kind;              ///< 真实选择器。
    Event* event = nullptr; ///< 预分配槽。
    /** @brief 先登记入口。 @param value 选择器。 @param object 原接收者。 */
    Call(Kind value, id object) : kind(value) {
        if (!trace) {
            return;
        }
        const auto index = static_cast<size_t>(kind);
        ++trace->calls[index];
        trace->reentry |= trace->depth[index]++ != 0;
        if (trace->used < trace->events.size()) {
            event = &trace->events[trace->used++];
            event->kind = kind;
            event->object = reinterpret_cast<uintptr_t>(object);
        } else {
            trace->overflow = true;
        }
    }
    /** @brief 记录原方法正常返回。 @param result 指针或真实状态。 */
    void returned(uint64_t result = 0) noexcept {
        if (event) {
            event->returned = true;
            event->result = result;
        }
    }
    /** @brief 退出所有C++路径，不覆盖原错。 */
    ~Call() noexcept {
        if (trace) {
            --trace->depth[static_cast<size_t>(kind)];
        }
    }
};
/** @brief 取已安装的原ABI。 @tparam F 函数指针。 @param kind 选择器。 @return 原实现。 */
template <class F>
F implementation(Kind kind) {
    return reinterpret_cast<F>(original[static_cast<size_t>(kind)].load(std::memory_order_acquire));
}
/** @brief 原命令工厂透传一次，不创建替代命令。 @param object 队列。 @param selector 选择器。 @return 原+0对象。 */
MTL::CommandBuffer* factory(id object, SEL selector) {
    Call call(Kind::factory, object);
    auto* result = implementation<MTL::CommandBuffer* (*)(id, SEL)>(Kind::factory)(object, selector);
    call.returned(reinterpret_cast<uintptr_t>(result));
    if (call.trace && result) {
        call.trace->command = NS::RetainPtr(result);
    }
    return result;
}
/** @brief 无参数原方法透传。 @tparam K 选择器。 @param object 原对象。 @param selector 方法。 */
template <Kind K>
void no_args(id object, SEL selector) {
    Call call(K, object);
    implementation<void (*)(id, SEL)>(K)(object, selector);
    call.returned();
    if constexpr (K == Kind::wait) {
        if (call.event) {
            call.event->result = uint64_t(reinterpret_cast<MTL::CommandBuffer*>(object)->status());
        }
    }
    if constexpr (K == Kind::end_compute) {
        if (call.trace && call.trace->throw_end && !call.trace->end_injected) {
            call.trace->end_injected = true;
            if (call.event) {
                call.event->injected = true;
            }
            fail(ErrorCode::io, "graph-host-cleanup-sentinel");
        }
    }
}
/** @brief 原compute工厂透传。 @param object 命令。 @param selector 方法。 @param type 原派发类型。
 * @return 原encoder，不retain。 */
MTL::ComputeCommandEncoder* concurrent(id object, SEL selector, MTL::DispatchType type) {
    Call call(Kind::concurrent, object);
    if (call.event) {
        call.event->args[0] = uint64_t(type);
    }
    auto* result = implementation<MTL::ComputeCommandEncoder* (*)(id, SEL, MTL::DispatchType)>(Kind::concurrent)(
        object, selector, type);
    call.returned(reinterpret_cast<uintptr_t>(result));
    return result;
}
/** @brief 原无参数encoder工厂。 @tparam K 类别。 @param object 命令。 @param selector 方法。
 * @return 原自动释放对象。 */
template <Kind K>
void* encoder(id object, SEL selector) {
    Call call(K, object);
    auto* result = implementation<void* (*)(id, SEL)>(K)(object, selector);
    call.returned(reinterpret_cast<uintptr_t>(result));
    return result;
}
/** @brief 原+1 buffer返回透传，不retain或改写参数。 @param object 设备。 @param selector 方法。
 * @param length 原长度。 @param options 原选项。 @return 原SDK资源。 */
MTL::Buffer* buffer(id object, SEL selector, NS::UInteger length, MTL::ResourceOptions options) {
    Call call(Kind::buffer, object);
    if (call.event) {
        call.event->args = {length, uint64_t(options)};
    }
    auto* result = implementation<MTL::Buffer* (*)(id, SEL, NS::UInteger, MTL::ResourceOptions)>(Kind::buffer)(
        object, selector, length, options);
    call.returned(reinterpret_cast<uintptr_t>(result));
    return result;
}
/** @brief 原PSO创建透传。 @param object 设备。 @param selector 方法。 @param function 原函数。
 * @param error 原错误输出。 @return 原+1 PSO。 */
MTL::ComputePipelineState* pipeline(id object, SEL selector, MTL::Function* function, NS::Error** error) {
    Call call(Kind::pipeline, object);
    if (call.event) {
        call.event->args[0] = reinterpret_cast<uintptr_t>(function);
    }
    if (call.event && function) {
        const auto name = reinterpret_cast<CFStringRef>(function->name());
        const auto length = CFStringGetLength(name);
        CFIndex needed = 0;
        CFStringGetBytes(name, CFRangeMake(0, length), kCFStringEncodingUTF8, 0, false, nullptr, 0, &needed);
        if (needed < 0 || uint64_t(needed) >= call.event->function.size()) {
            call.trace->overflow = true;
        } else {
            CFIndex actual = 0;
            const auto converted = CFStringGetBytes(name,
                                                    CFRangeMake(0, length),
                                                    kCFStringEncodingUTF8,
                                                    0,
                                                    false,
                                                    reinterpret_cast<UInt8*>(call.event->function.data()),
                                                    needed,
                                                    &actual);
            call.trace->overflow |= converted != length || actual != needed;
        }
    }
    auto* result = implementation<MTL::ComputePipelineState* (*)(id, SEL, MTL::Function*, NS::Error**)>(Kind::pipeline)(
        object, selector, function, error);
    call.returned(reinterpret_cast<uintptr_t>(result));
    return result;
}
/** @brief 原绑定执行一次后可注入有身份的宿主主错。 @param object encoder。 @param selector 方法。
 * @param value 原PSO。 */
void bind(id object, SEL selector, MTL::ComputePipelineState* value) {
    Call call(Kind::bind, object);
    if (call.event) {
        call.event->args[0] = reinterpret_cast<uintptr_t>(value);
    }
    implementation<void (*)(id, SEL, MTL::ComputePipelineState*)>(Kind::bind)(object, selector, value);
    call.returned();
    if (call.trace && call.trace->throw_bind && !call.trace->bind_injected) {
        call.trace->bind_injected = true;
        if (call.event) {
            call.event->injected = true;
        }
        fail(ErrorCode::bounds, "graph-host-primary-sentinel");
    }
}
/** @brief 实际buffer地址、偏移和槽位完整透传。 @param object encoder。 @param selector 方法。
 * @param value 原buffer。 @param offset 原偏移。 @param index 原槽位。 */
void bind_buffer(id object, SEL selector, MTL::Buffer* value, NS::UInteger offset, NS::UInteger index) {
    Call call(Kind::buffer_binding, object);
    if (call.event) {
        call.event->args = {reinterpret_cast<uintptr_t>(value), offset, index};
    }
    implementation<void (*)(id, SEL, MTL::Buffer*, NS::UInteger, NS::UInteger)>(Kind::buffer_binding)(
        object, selector, value, offset, index);
    call.returned();
}
// Snapshot the arrays before forwarding. Metal may consume the caller's stack storage immediately.
void bind_batch(id object, SEL selector, MTL::Buffer* const* buffers, const NS::UInteger* offsets, NS::Range range) {
    Call call(Kind::buffer_batch, object);
    if (call.event) {
        call.event->args = {range.location, range.length};
        for (size_t i = 0; i < range.length && i < call.event->batch.size(); ++i)
            call.event->batch[i] = {reinterpret_cast<uintptr_t>(buffers[i]), offsets[i]};
    }
    implementation<decltype(&bind_batch)>(Kind::buffer_batch)(object, selector, buffers, offsets, range);
    call.returned();
}
/** @brief 完整直接网格原样透传。 @param object encoder。 @param selector 方法。
 * @param groups 原线程组数。 @param threads 原线程组形状。 */
void direct(id object, SEL selector, MTL::Size groups, MTL::Size threads) {
    Call call(Kind::direct, object);
    if (call.event) {
        call.event->args = {groups.width, groups.height, groups.depth, threads.width, threads.height, threads.depth};
    }
    implementation<void (*)(id, SEL, MTL::Size, MTL::Size)>(Kind::direct)(object, selector, groups, threads);
    call.returned();
}
/** @brief 完整间接参数地址及几何透传。 @param object encoder。 @param selector 方法。
 * @param args 原buffer。 @param offset 原偏移。 @param threads 原形状。 */
void indirect(id object, SEL selector, MTL::Buffer* args, NS::UInteger offset, MTL::Size threads) {
    Call call(Kind::indirect, object);
    if (call.event) {
        call.event->args = {reinterpret_cast<uintptr_t>(args), offset, threads.width, threads.height, threads.depth};
    }
    implementation<void (*)(id, SEL, MTL::Buffer*, NS::UInteger, MTL::Size)>(Kind::indirect)(
        object, selector, args, offset, threads);
    call.returned();
}
/** @brief 原buffer屏障。 @param object encoder。 @param selector 方法。 @param scope 原作用域。 */
void barrier(id object, SEL selector, MTL::BarrierScope scope) {
    Call call(Kind::barrier, object);
    if (call.event) {
        call.event->args[0] = uint64_t(scope);
    }
    implementation<void (*)(id, SEL, MTL::BarrierScope)>(Kind::barrier)(object, selector, scope);
    call.returned();
}
/** @brief 原完整设备拷贝。 @param object encoder。 @param selector 方法。 @param source 源资源。
 * @param source_offset 源偏移。 @param destination 目标资源。 @param destination_offset 目标偏移。 @param size 长度。
 */
void copy(id object, SEL selector, MTL::Buffer* source, NS::UInteger source_offset, MTL::Buffer* destination,
          NS::UInteger destination_offset, NS::UInteger size) {
    Call call(Kind::copy, object);
    if (call.event) {
        call.event->args = {reinterpret_cast<uintptr_t>(source),
                            source_offset,
                            reinterpret_cast<uintptr_t>(destination),
                            destination_offset,
                            size};
    }
    implementation<void (*)(id, SEL, MTL::Buffer*, NS::UInteger, MTL::Buffer*, NS::UInteger, NS::UInteger)>(Kind::copy)(
        object, selector, source, source_offset, destination, destination_offset, size);
    call.returned();
}
/** @brief 原完整fill。 @param object encoder。 @param selector 方法。 @param destination 资源。
 * @param range 原范围。 @param value 原填充值。 */
void fill(id object, SEL selector, MTL::Buffer* destination, NS::Range range, uint8_t value) {
    Call call(Kind::fill, object);
    if (call.event) {
        call.event->args = {reinterpret_cast<uintptr_t>(destination), range.location, range.length, value};
    }
    implementation<void (*)(id, SEL, MTL::Buffer*, NS::Range, uint8_t)>(Kind::fill)(
        object, selector, destination, range, value);
    call.returned();
}
/** @brief 一次有界的宿主合成nil，仅覆盖已知声明的pointwise函数，不伪称真实SDK耗尽。 */
struct FunctionNil {
    uint32_t hits = 0; ///< 当前窗口实际命中数，最多一次。
};
thread_local FunctionNil* function_nil = nullptr; ///< 仅当前测试线程启用。
std::atomic<IMP> original_new_function{};         ///< 原公开newFunctionWithName:实现。
/** @brief 精确命中一次后恢复原转发。 @param object 原库。 @param selector 原方法。
 * @param name 实际函数名。 @return 合成nil或原SDK函数。
 */
MTL::Function* declared_function_nil(id object, SEL selector, NS::String* name) {
    const auto* text = name ? name->utf8String() : nullptr;
    if (function_nil && function_nil->hits == 0 && text && pointwise == text) {
        ++function_nil->hits;
        return nullptr;
    }
    using Original = MTL::Function* (*)(id, SEL, NS::String*);
    return reinterpret_cast<Original>(original_new_function.load(std::memory_order_acquire))(object, selector, name);
}
/** @brief 所有方法均从真实SDK原型取得；buffer最后装最先恢复，不能晚于Source恢复。 */
struct Hooks {
    std::vector<std::unique_ptr<sdk::Method>> methods; ///< 逆序显式恢复。
    /** @brief 安装前无窗口，无提交或等待原型命令。 */
    Hooks() {
        auto device = NS::TransferPtr(MTL::CreateSystemDefaultDevice());
        auto queue = NS::TransferPtr(device ? device->newCommandQueue() : nullptr);
        auto command = NS::RetainPtr(queue ? queue->commandBuffer() : nullptr);
        require(device && queue && command, ErrorCode::resource_limit, "Graph SDK observer prototypes");
        auto* compute = command->computeCommandEncoder(MTL::DispatchTypeConcurrent);
        require(compute, ErrorCode::resource_limit, "Graph concurrent observer prototype");
        compute->endEncoding();
        auto* blit = command->blitCommandEncoder();
        require(blit, ErrorCode::resource_limit, "Graph blit observer prototype");
        blit->endEncoding();
        const auto install = [&](void* object, const char* name, IMP replacement, Kind kind) {
            methods.push_back(
                std::make_unique<sdk::Method>(object, name, replacement, original[static_cast<size_t>(kind)]));
        };
        install(queue.get(), "commandBuffer", reinterpret_cast<IMP>(&factory), Kind::factory);
        install(command.get(), "commit", reinterpret_cast<IMP>(&no_args<Kind::commit>), Kind::commit);
        install(command.get(), "waitUntilCompleted", reinterpret_cast<IMP>(&no_args<Kind::wait>), Kind::wait);
        install(command.get(),
                "computeCommandEncoderWithDispatchType:",
                reinterpret_cast<IMP>(&concurrent),
                Kind::concurrent);
        install(command.get(), "computeCommandEncoder", reinterpret_cast<IMP>(&encoder<Kind::serial>), Kind::serial);
        install(command.get(), "blitCommandEncoder", reinterpret_cast<IMP>(&encoder<Kind::blit>), Kind::blit);
        install(compute, "setComputePipelineState:", reinterpret_cast<IMP>(&bind), Kind::bind);
        install(compute, "setBuffers:offsets:withRange:", reinterpret_cast<IMP>(&bind_batch), Kind::buffer_batch);
        install(compute, "setBuffer:offset:atIndex:", reinterpret_cast<IMP>(&bind_buffer), Kind::buffer_binding);
        install(compute, "dispatchThreadgroups:threadsPerThreadgroup:", reinterpret_cast<IMP>(&direct), Kind::direct);
        install(compute,
                "dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:",
                reinterpret_cast<IMP>(&indirect),
                Kind::indirect);
        install(compute, "memoryBarrierWithScope:", reinterpret_cast<IMP>(&barrier), Kind::barrier);
        install(compute, "endEncoding", reinterpret_cast<IMP>(&no_args<Kind::end_compute>), Kind::end_compute);
        install(blit, "endEncoding", reinterpret_cast<IMP>(&no_args<Kind::end_blit>), Kind::end_blit);
        install(blit,
                "copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:",
                reinterpret_cast<IMP>(&copy),
                Kind::copy);
        install(blit, "fillBuffer:range:value:", reinterpret_cast<IMP>(&fill), Kind::fill);
        install(device.get(),
                "newComputePipelineStateWithFunction:error:",
                reinterpret_cast<IMP>(&pipeline),
                Kind::pipeline);
        install(device.get(), "newBufferWithLength:options:", reinterpret_cast<IMP>(&buffer), Kind::buffer);
    }
    /** @brief 逆安装顺序恢复，异常展开也不留测试路由。 */
    ~Hooks() noexcept {
        while (!methods.empty()) {
            methods.pop_back();
        }
    }
};
/** @brief CLI完整配置，不借用argv生命周期外数据。 */
struct Config {
    fs::path library;              ///< 原离线库。
    fs::path root;                 ///< 全新捕获根。
    sdk::Source* source = nullptr; ///< 只由--run创建的真实故障来源。
    uint64_t sequence = 0;         ///< 独占原件编号。
    uint64_t fixture = 0;          ///< 夹具编号。
    V::Array records;              ///< 各原始测量文件路径，不替代Boost.UT结果。
};
Config config; ///< 注册suite执行前初始化。
/** @brief 生成原始调用JSON。 @param trace 完整窗口。 @return 全部事件与计数。 */
V trace_json(const Trace& trace) {
    V::Object counts;
    for (size_t i = 0; i < kind_names.size(); ++i) {
        counts.emplace(std::string(kind_names[i]), json::number(trace.calls[i]));
    }
    V::Array events;
    for (size_t i = 0; i < trace.used; ++i) {
        const auto& e = trace.events[i];
        V::Array args;
        for (auto value : e.args) {
            args.push_back(json::number(value));
        }
        events.emplace_back(V::Object{{"kind", V(std::string(kind_names[static_cast<size_t>(e.kind)]))},
                                      {"object", json::number(e.object)},
                                      {"arguments", V(std::move(args))},
                                      {"original_returned", V(e.returned)},
                                      {"original_result", json::number(e.result)},
                                      {"host_exception_injected_after_original_return", V(e.injected)},
                                      {"actual_function", V(std::string(e.function.data()))}});
    }
    return V(V::Object{{"counts", V(std::move(counts))},
                       {"events", V(std::move(events))},
                       {"overflow", V(trace.overflow)},
                       {"reentry", V(trace.reentry)},
                       {"bind_injected", V(trace.bind_injected)},
                       {"end_injected", V(trace.end_injected)}});
}
/** @brief 测量Result返回值，先保存实际原件再做任何UT结论。 @tparam F 调用类型。
 * @param name 完整阶段名。 @param action 单次公开调用。 @param throw_bind 是否注入主错。 @param throw_end
 * 是否注入清理错。
 * @return 原Result及仍持有真实命令的原记录。 */
template <class F>
auto measure(std::string_view name, F action, bool throw_bind = false, bool throw_end = false) {
    auto trace = std::make_unique<Trace>();
    trace->throw_bind = throw_bind;
    trace->throw_end = throw_end;
    require(!active, ErrorCode::invalid_argument, "Nested graph SDK observation");
    auto result = [&] {
        struct Window {
            /** @brief 安装唯一TLS窗口。 @param value 预分配记录。 */
            explicit Window(Trace* value) {
                active = value;
            }
            /** @brief 所有退出路径移除借用。 */
            ~Window() noexcept {
                active = nullptr;
            }
        } window(trace.get());
        return action();
    }();
    const auto prefix = std::format("{:04}-{}", config.sequence++, name);
    V::Array raw;
    if constexpr (std::same_as<typename decltype(result)::value_type, std::vector<std::vector<std::byte>>>) {
        if (result) {
            for (size_t i = 0; i < result->size(); ++i) {
                const auto file = prefix + std::format("-output-{}.bin", i);
                save_bytes(config.root / file, (*result)[i]);
                raw.emplace_back(V::Object{{"path", V(file)}, {"bytes", json::number(uint64_t((*result)[i].size()))}});
            }
        }
    }
    V::Object terminal{{"returned_success", V(result.has_value())}, {"outputs", V(std::move(raw))}};
    if (!result) {
        terminal.emplace("error_code", json::number(uint64_t(result.error().code)));
        terminal.emplace("error_message", V(result.error().message));
    }
    if (trace->command) {
        terminal.emplace("actual_sdk_status", json::number(uint64_t(trace->command->status())));
        terminal.emplace("actual_sdk_diagnostic", V(gpu::detail::sdk_diagnostic(trace->command->error())));
    }
    const auto file = prefix + ".json";
    save_json(config.root / file,
              V(V::Object{{"schema", V(std::string("metal-graph-sdk-observation-v1"))},
                          {"stage", V(std::string(name))},
                          {"sdk", trace_json(*trace)},
                          {"terminal", V(std::move(terminal))}}));
    config.records.emplace_back(file);
    expect(!trace->overflow && !trace->reentry) << "SDK trace overflow/reentry invalidates evidence" << fatal;
    return std::pair{std::move(result), std::move(trace)};
}
/** @brief 读取原选择器入口数。 @param trace 原件。 @param kind 类别。 @return 实际次数。 */
uint64_t calls(const Trace& trace, Kind kind) {
    return trace.calls[static_cast<size_t>(kind)];
}
/** @brief 运行期不能再建buffer或PSO；正常提交等待必须各一次。 @param trace 原件。 @param submitted 是否实际提交。 */
void run_counts(const Trace& trace, bool submitted) {
    expect(calls(trace, Kind::factory) == 1 && calls(trace, Kind::commit) == uint64_t(submitted) &&
           calls(trace, Kind::wait) == uint64_t(submitted))
        << "Actual factory/commit/wait mismatch" << fatal;
    expect(calls(trace, Kind::buffer) == 0 && calls(trace, Kind::pipeline) == 0)
        << "Execution recreated buffer or PSO" << fatal;
    if (submitted) {
        expect(calls(trace, Kind::serial) == 0 && calls(trace, Kind::concurrent) > 0)
            << "Execution did not use observed concurrent encoder" << fatal;
    }
}
/** @brief 拒绝发生在任何SDK命令前。 @param trace 原件。 */
void no_commands(const Trace& trace) {
    expect(calls(trace, Kind::factory) == 0 && calls(trace, Kind::commit) == 0 && calls(trace, Kind::wait) == 0 &&
           calls(trace, Kind::buffer) == 0 && calls(trace, Kind::pipeline) == 0)
        << "Rejected call performed SDK command/allocation work" << fatal;
}
/** @brief 原32字节pointwise／guard参数。 */
using Params = std::array<uint32_t, 8>;
/** @brief 逻辑夹具的稳定资源编号。 */
enum Resource : uint32_t {
    x,
    y,
    weight,
    data,
    root_status,
    status_a,
    status_scale,
    status_b,
    status_out,
    arguments_output,
    diagnostic_output,
    hidden_output,
    block_input,
    temp_a,
    temp_b,
    arguments,
    failure_flags
};
/** @brief 添加拥有型节点。 @tparam T 操作。 @param d 图。 @param label 名。 @param operation 原操作。 */
template <class T>
void node(g::Description& d, std::string label, T operation) {
    d.nodes.push_back({std::move(label), std::move(operation), {}});
}
/** @brief 原pointwise绑定，右输入即使scale不读取也使用有效完整weight。 @param left 源编号。
 * @param destination 目标编号。 @param offset 目标偏移。 @param status 独立状态。 @param operation 原算术。
 * @return 完整ABI节点。 */
g::Kernel
point(g::ResourceId left, g::ResourceId destination, uint64_t offset, g::ResourceId status, uint32_t operation) {
    g::Kernel k;
    k.function = pointwise;
    k.bindings = {{0, left, 0, 32, g::Access::read},
                  {1, weight, 0, 32, g::Access::read},
                  {2, destination, offset, 32, g::Access::write},
                  {3, status, 0, 4, g::Access::read_write}};
    k.constants = {{4, bytes_of(Params{8, operation, 0x3f000000, 0, 0, 0, 0, 0})}};
    k.threads = {32, 1, 1};
    return k;
}
/** @brief 同一数学的分pass／紧邻间接参数对照，只有encoder边界位置不同。
 * @param generation 实际设备代际。 @param split 是否先Copy间接参数以建立pass边界。
 * @param check_root 是否把root纳入终态错误，用于成功的零网格canary对照。
 * @param indexed 是否显式验证合成flags的indexed拒绝策略，不等价真实GDN/Q8数学。
 * @return 不含主机回调的完整小图。 */
g::Description description(uint64_t generation, bool split, bool check_root = true, bool indexed = false) {
    g::Description d;
    d.key = {"synthetic-eight-f32",
             "integer-ieee-pointwise-v1",
             "metal-whole-graph-test-v1",
             generation,
             1,
             8,
             g::OutputMode::full_logits};
    d.resources = {{"x", 32, 16, g::ResourceKind::input},
                   {"y", 32, 16, g::ResourceKind::input},
                   {"weight", 32, 16, g::ResourceKind::weight},
                   {"data", 112, 16, g::ResourceKind::output},
                   {"root", 4, 4, g::ResourceKind::state},
                   {"status-a", 4, 4, g::ResourceKind::state},
                   {"status-scale", 4, 4, g::ResourceKind::state},
                   {"status-b", 4, 4, g::ResourceKind::state},
                   {"status-out", 4, 4, g::ResourceKind::state},
                   {"arguments-output", 12, 4, g::ResourceKind::output},
                   {"diagnostic-output", 20, 4, g::ResourceKind::output},
                   {"hidden", 4, 4, g::ResourceKind::output},
                   {"block", 4, 4, g::ResourceKind::input},
                   {"temp-a", 32, 16, g::ResourceKind::temporary},
                   {"temp-b", 32, 16, g::ResourceKind::temporary},
                   {"arguments", 12, 4, g::ResourceKind::temporary}};
    if (indexed) {
        d.resources.push_back({"failure-flags", 8, 4, g::ResourceKind::input});
    }
    for (auto resource : {data, arguments_output, diagnostic_output, hidden_output}) {
        node(d, "canary-fill-" + std::to_string(resource), g::Fill{resource, 0, d.resources[resource].bytes, 0xa5});
    }
    for (auto resource : {root_status, status_a, status_scale, status_b, status_out}) {
        node(d, "status-clear-" + std::to_string(resource), g::Fill{resource, 0, 4, 0});
    }
    node(d, "block-input", g::Copy{block_input, root_status, 0, 0, 4});
    node(d, "add", point(x, temp_a, 0, status_a, 0));
    node(d, "scale", point(temp_a, data, 16, status_scale, 2));
    node(d, "multiply", point(y, temp_b, 0, status_b, 1));
    g::Kernel guard;
    guard.function = gate;
    guard.bindings = {{0, root_status, 0, 4, g::Access::read_write},
                      {1, status_b, 0, 4, g::Access::read},
                      {2, arguments, 0, 12, g::Access::write}};
    guard.constants = {{3, bytes_of(Params{3, 1, 1, 1, 0, 0, 0, 0})}};
    node(d, "GPU-indirect-producer", guard);
    if (split) {
        node(d, "arguments-copy-before-consumer", g::Copy{arguments, arguments_output, 0, 0, 12});
    }
    auto consumer = point(temp_b, data, 64, status_out, 0);
    consumer.indirect = g::Indirect{arguments, 0};
    node(d, "GPU-indirect-consumer", consumer);
    if (!split) {
        node(d, "arguments-copy-after-consumer", g::Copy{arguments, arguments_output, 0, 0, 12});
    }
    if (indexed) {
        node(d, "GPU-flags-A", g::Copy{failure_flags, status_a, 0, 0, 4});
        node(d, "GPU-flags-B", g::Copy{failure_flags, status_b, 4, 0, 4});
    }
    for (auto resource : {root_status, status_a, status_scale, status_b, status_out}) {
        node(d,
             "diagnostic-copy-" + std::to_string(resource),
             g::Copy{resource, diagnostic_output, 0, 4 * (resource - root_status), 4});
    }
    d.observables = {data, arguments_output, diagnostic_output};
    d.statuses = {{status_a, 0, "pointwise add"},
                  {status_scale, 0, "pointwise scale"},
                  {status_b, 0, "pointwise multiply"},
                  {status_out, 0, "pointwise indirect add"}};
    if (check_root) {
        d.statuses.push_back({root_status, 0, "dispatch guard root"});
    }
    if (indexed) {
        d.statuses = {
            {root_status,
             0,
             "indexed root",
             {{status_a,
               0,
               "synthetic raw flags A",
               2,
               2,
               ErrorCode::invalid_argument,
               "synthetic gates flags2 refusal"},
              {status_b, 0, "synthetic raw flags B", 1, 1, ErrorCode::numerical, "synthetic Q8 flags1 refusal"}}}};
    }
    return d;
}
/** @brief 保存可独立重建的原图，常量不丢成摘要。 @param d 原图。 @param plan 布局。
 * @return 完整描述和布局，不含运行结果。 */
V plan_json(const g::Description& d, const g::Plan& plan) {
    V::Array resources, nodes, steps, statuses, observables;
    for (size_t i = 0; i < d.resources.size(); ++i) {
        const auto& r = d.resources[i];
        const auto& p = plan.placements()[i];
        V::Object row{{"id", json::number(uint64_t(i))},
                      {"label", V(r.label)},
                      {"kind", json::number(uint64_t(r.kind))},
                      {"bytes", json::number(r.bytes)},
                      {"alignment", json::number(r.alignment)}};
        row.emplace("arena_offset", p.arena_offset ? json::number(*p.arena_offset) : V());
        row.emplace("first_use", p.first_use ? json::number(uint64_t(*p.first_use)) : V());
        row.emplace("last_use", p.last_use ? json::number(uint64_t(*p.last_use)) : V());
        resources.emplace_back(std::move(row));
    }
    for (const auto& n : d.nodes) {
        V::Object row{{"label", V(n.label)}};
        V::Array dependencies;
        for (auto dep : n.dependencies) {
            dependencies.push_back(json::number(uint64_t(dep)));
        }
        row.emplace("dependencies", V(std::move(dependencies)));
        std::visit(
            [&](const auto& op) {
                using T = std::remove_cvref_t<decltype(op)>;
                if constexpr (std::same_as<T, g::Kernel>) {
                    V::Array bindings, constants, groups, threads;
                    for (const auto& b : op.bindings) {
                        bindings.emplace_back(V::Object{{"slot", json::number(uint64_t(b.index))},
                                                        {"resource", json::number(uint64_t(b.resource))},
                                                        {"offset", json::number(b.offset)},
                                                        {"bytes", json::number(b.bytes)},
                                                        {"access", json::number(uint64_t(b.access))}});
                    }
                    for (const auto& c : op.constants) {
                        V::Array bytes;
                        for (auto b : c.bytes) {
                            bytes.push_back(json::number(uint64_t(std::to_integer<uint8_t>(b))));
                        }
                        constants.emplace_back(
                            V::Object{{"slot", json::number(uint64_t(c.index))}, {"bytes", V(std::move(bytes))}});
                    }
                    for (auto v : op.groups) {
                        groups.push_back(json::number(uint64_t(v)));
                    }
                    for (auto v : op.threads) {
                        threads.push_back(json::number(uint64_t(v)));
                    }
                    row.emplace("kind", V(std::string("kernel")));
                    row.emplace("function", V(op.function));
                    row.emplace("bindings", V(std::move(bindings)));
                    row.emplace("constants", V(std::move(constants)));
                    row.emplace("groups", V(std::move(groups)));
                    row.emplace("threads", V(std::move(threads)));
                    if (op.indirect) {
                        row.emplace("indirect",
                                    V(V::Object{{"resource", json::number(uint64_t(op.indirect->resource))},
                                                {"offset", json::number(op.indirect->offset)}}));
                    }
                } else if constexpr (std::same_as<T, g::Copy>) {
                    row.emplace("kind", V(std::string("copy")));
                    row.emplace("source", json::number(uint64_t(op.source)));
                    row.emplace("destination", json::number(uint64_t(op.destination)));
                    row.emplace("source_offset", json::number(op.source_offset));
                    row.emplace("destination_offset", json::number(op.destination_offset));
                    row.emplace("bytes", json::number(op.bytes));
                } else {
                    row.emplace("kind", V(std::string("fill")));
                    row.emplace("resource", json::number(uint64_t(op.resource)));
                    row.emplace("offset", json::number(op.offset));
                    row.emplace("bytes", json::number(op.bytes));
                    row.emplace("value", json::number(uint64_t(op.value)));
                }
            },
            n.operation);
        nodes.emplace_back(std::move(row));
    }
    for (auto step : plan.steps()) {
        steps.emplace_back(
            V::Object{{"node", json::number(uint64_t(step.node))}, {"barrier_before", V(step.barrier_before)}});
    }
    for (auto r : d.observables) {
        observables.push_back(json::number(uint64_t(r)));
    }
    for (const auto& s : d.statuses) {
        V::Array failures;
        for (const auto& failure : s.indexed_failures) {
            failures.emplace_back(V::Object{{"resource", json::number(uint64_t(failure.resource))},
                                            {"offset", json::number(failure.offset)},
                                            {"message", V(failure.message)},
                                            {"input_required", json::number(uint64_t(failure.input_required))},
                                            {"input_allowed", json::number(uint64_t(failure.input_allowed))},
                                            {"input_code", json::number(uint64_t(failure.input_code))},
                                            {"input_message", V(failure.input_message)}});
        }
        statuses.emplace_back(V::Object{{"resource", json::number(uint64_t(s.resource))},
                                        {"offset", json::number(s.offset)},
                                        {"message", V(s.message)},
                                        {"indexed_failures", V(std::move(failures))}});
    }
    return V(V::Object{{"resources", V(std::move(resources))},
                       {"nodes", V(std::move(nodes))},
                       {"steps", V(std::move(steps))},
                       {"observables", V(std::move(observables))},
                       {"statuses", V(std::move(statuses))},
                       {"arena_bytes", json::number(plan.arena_bytes())},
                       {"key",
                        V(V::Object{{"model", V(d.key.model_identity)},
                                    {"math", V(d.key.math_profile)},
                                    {"execution", V(d.key.execution_profile)},
                                    {"device_generation", json::number(d.key.device_generation)},
                                    {"weight_generation", json::number(d.key.weight_generation)},
                                    {"capacity", json::number(d.key.capacity)},
                                    {"output", json::number(uint64_t(d.key.output))}})}});
}
/** @brief 一张独立图及外部租约；图强拥有资源，调用方可提前释放租约。 */
struct Fixture {
    gpu::MetalMatvec gpu;                         ///< 独占健康／隔离状态。
    g::Description d;                             ///< 独立构造的原图。
    std::vector<gpu::MetalGraphBinding> bindings; ///< 调用方原租约。
    std::optional<gpu::MetalGraph> graph;         ///< 已完成全部静态准备的执行计划。
    std::string prefix;                           ///< 原件唯一名称。
    /** @brief 准备全部持久资源和两种PSO，不执行GPU命令。 @param split 间接参数pass边界。
     * @param check_root 是否检查root。 @param seed_status 驱动命令前预置数值错误。
     * @param indexed 是否启用合成indexed策略夹具。 */
    explicit Fixture(bool split = true, bool check_root = true, bool seed_status = false, bool indexed = false) :
        gpu(take(gpu::MetalMatvec::create(config.library, budget))),
        d(description(gpu.graph_device_generation(), split, check_root, indexed)),
        prefix(std::format("fixture-{}", config.fixture++)) {
        const auto a = float_bits(first_x), b = float_bits(first_y);
        std::array<uint32_t, 8> weights;
        weights.fill(0x40000000);
        for (uint32_t resource = 0; resource < d.resources.size(); ++resource) {
            const auto& r = d.resources[resource];
            if (r.kind == g::ResourceKind::temporary) {
                continue;
            }
            std::vector<std::byte> initial(r.bytes);
            if (resource == x) {
                initial = bytes_of(a);
            }
            if (resource == y) {
                initial = bytes_of(b);
            }
            if (resource == weight) {
                initial = bytes_of(weights);
            }
            if (seed_status && resource == status_a) {
                initial = bytes_of(uint32_t{1});
            }
            save_bytes(config.root / (prefix + std::format("-initial-{}.bin", resource)), initial);
            bindings.push_back({resource, take(gpu.create_graph_buffer(r.kind, r.bytes, initial))});
        }
        auto plan = take(g::compile(d, 128));
        expect(plan.placements()[temp_a].arena_offset == plan.placements()[temp_b].arena_offset)
            << "Fixture did not actually exercise retired arena storage" << fatal;
        save_json(config.root / (prefix + "-plan.json"), plan_json(d, plan));
        auto [compiled, trace] =
            measure(prefix + "-compile", [&] { return gpu.compile_graph(std::move(plan), bindings); });
        expect(calls(*trace, Kind::factory) == 0 && calls(*trace, Kind::commit) == 0 && calls(*trace, Kind::wait) == 0)
            << "Static graph compilation submitted work" << fatal;
        // Each fixture creates a fresh device context. Its first compilation also
        // creates GraphResidency's four-byte private heartbeat target on macOS 15+.
        size_t heartbeat = 0;
        for (size_t i = 0; i < trace->used; ++i) {
            const auto& event = trace->events[i];
            if (event.kind == Kind::buffer && event.args[0] == 4 &&
                event.args[1] == MTL::ResourceStorageModePrivate) ++heartbeat;
        }
        if (__builtin_available(macOS 15.0, *)) expect(heartbeat == 1u) << fatal;
        expect(calls(*trace, Kind::pipeline) == 2 && calls(*trace, Kind::buffer) == 2 + heartbeat)
            << "Expected two unique graph PSOs and arena/static-parameter preparation" << fatal;
        std::vector<std::string> names;
        for (size_t i = 0; i < trace->used; ++i) {
            if (trace->events[i].kind == Kind::pipeline) {
                names.emplace_back(trace->events[i].function.data());
            }
        }
        expect(names.size() == 2 && names[0] == pointwise && names[1] == gate)
            << "Actual SDK PSO entry identity differs from the graph fixture" << fatal;
        graph.emplace(take(std::move(compiled)));
    }
    /** @brief 请求全部公开诊断输出，不借用state或temporary下载。 @return 三个完整输出。 */
    std::array<gpu::MetalGraphRead, 3> reads() const {
        return {{{data, 0, 112}, {arguments_output, 0, 12}, {diagnostic_output, 0, 20}}};
    }
};
/** @brief 独占保存本次完整input字节、复用键及输出请求后执行。 @param f 图。
 * @param name 观测身份。 @param key 实际复用键。 @param inputs 原input更新。 @param outputs 原读回请求。
 * @param throw_bind 是否注入主错。 @param throw_end 是否注入清理错。 @return 原Result及SDK记录。 */
auto observe_execute(Fixture& f, std::string_view name, const g::Key& key, std::span<const gpu::MetalGraphInput> inputs,
                     std::span<const gpu::MetalGraphRead> outputs, bool throw_bind = false, bool throw_end = false) {
    V::Array input_rows, output_rows;
    const auto prefix = std::format("request-{:04}", config.sequence);
    for (size_t i = 0; i < inputs.size(); ++i) {
        const auto file = prefix + std::format("-input-{}.bin", i);
        save_bytes(config.root / file, inputs[i].data);
        input_rows.emplace_back(V::Object{{"resource", json::number(uint64_t(inputs[i].resource))},
                                          {"offset", json::number(inputs[i].offset)},
                                          {"bytes", json::number(uint64_t(inputs[i].data.size()))},
                                          {"raw", V(file)}});
    }
    for (auto output : outputs) {
        output_rows.emplace_back(V::Object{{"resource", json::number(uint64_t(output.resource))},
                                           {"offset", json::number(output.offset)},
                                           {"bytes", json::number(output.bytes)}});
    }
    const auto file = prefix + ".json";
    save_json(config.root / file,
              V(V::Object{{"schema", V(std::string("metal-graph-execute-request-v1"))},
                          {"stage", V(std::string(name))},
                          {"fixture", V(f.prefix)},
                          {"key",
                           V(V::Object{{"model", V(key.model_identity)},
                                       {"math", V(key.math_profile)},
                                       {"execution", V(key.execution_profile)},
                                       {"device_generation", json::number(key.device_generation)},
                                       {"weight_generation", json::number(key.weight_generation)},
                                       {"capacity", json::number(key.capacity)},
                                       {"output", json::number(uint64_t(key.output))}})},
                          {"inputs", V(std::move(input_rows))},
                          {"outputs", V(std::move(output_rows))},
                          {"host_bind_exception", V(throw_bind)},
                          {"host_end_exception", V(throw_end)}}));
    config.records.emplace_back(file);
    const auto before = f.gpu.resident_bytes();
    const auto healthy_before = !f.gpu.failed();
    auto observed = measure(name, [&] { return f.graph->execute(key, inputs, outputs); }, throw_bind, throw_end);
    save_json(config.root / (prefix + "-ledger.json"),
              V(V::Object{{"resident_before", json::number(before)},
                          {"resident_after", json::number(f.gpu.resident_bytes())},
                          {"healthy_before", V(healthy_before)},
                          {"healthy_after", V(!f.gpu.failed())}}));
    return observed;
}
/** @brief 独立整型算术给出完整F32位和全部canary。 @param xs 原小整数。 @param ys 原小整数。
 * @param blocked 是否零网格。 @return 三份完整预期数组。 */
std::vector<std::vector<std::byte>>
expected(const std::array<int32_t, 8>& xs, const std::array<int32_t, 8>& ys, bool blocked = false) {
    std::vector<std::vector<std::byte>> result{
        std::vector<std::byte>(112, std::byte{0xa5}), std::vector<std::byte>(12), std::vector<std::byte>(20)};
    for (size_t i = 0; i < 8; ++i) {
        const auto first = std::bit_cast<uint32_t>(static_cast<float>((xs[i] + 2) / 2));
        const auto second = std::bit_cast<uint32_t>(static_cast<float>(ys[i] * 2 + 2));
        std::memcpy(result[0].data() + 16 + 4 * i, &first, 4);
        if (!blocked) {
            std::memcpy(result[0].data() + 64 + 4 * i, &second, 4);
        }
    }
    const std::array<uint32_t, 3> args = blocked ? std::array<uint32_t, 3>{0, 0, 0} : std::array<uint32_t, 3>{1, 1, 1};
    result[1] = bytes_of(args);
    if (blocked) {
        const uint32_t one = 1;
        std::memcpy(result[2].data(), &one, 4);
    }
    return result;
}
/** @brief 两次运行只更新小input，完整比较全部返回位。 @param f 已编译图。 @param second 是否第二组输入。
 * @param blocked 是否成功零网格对照。 */
void execute_ok(Fixture& f, bool second = false, bool blocked = false) {
    const auto& xs = second ? second_x : first_x;
    const auto& ys = second ? second_y : first_y;
    const auto a = float_bits(xs), b = float_bits(ys);
    const uint32_t block = blocked ? 1 : 0;
    const std::array<gpu::MetalGraphInput, 3> updates{{{x, 0, std::as_bytes(std::span(a))},
                                                       {y, 0, std::as_bytes(std::span(b))},
                                                       {block_input, 0, std::as_bytes(std::span(&block, 1))}}};
    save_bytes(config.root / std::format("run-{}-x.bin", config.sequence), std::as_bytes(std::span(a)));
    save_bytes(config.root / std::format("run-{}-y.bin", config.sequence), std::as_bytes(std::span(b)));
    const auto reference = expected(xs, ys, blocked);
    for (size_t i = 0; i < reference.size(); ++i) {
        save_bytes(config.root / std::format("run-{}-expected-{}.bin", config.sequence, i), reference[i]);
    }
    auto [result, trace] = observe_execute(f, f.prefix + "-execute", f.d.key, updates, f.reads());
    run_counts(*trace, true);
    expect(calls(*trace, Kind::direct) == 4 && calls(*trace, Kind::indirect) == 1 && calls(*trace, Kind::barrier) > 0)
        << "Original pointwise/guard/indirect command sequence missing" << fatal;
    using BufferRange = std::array<uint64_t, 2>;
    std::array<BufferRange, 5> sources{}, destinations{}, bound{};
    std::array<uint64_t, 5> pipelines{};
    uint64_t encoder = 0, pipeline = 0;
    size_t stage = 0;
    const Event* indirect_call = nullptr;
    for (size_t i = 0; i < trace->used; ++i) {
        const auto& event = trace->events[i];
        expect(event.returned && !event.injected) << "Successful run contains an incomplete SDK call" << fatal;
        if (event.kind == Kind::concurrent || event.kind == Kind::serial) {
            encoder = event.result;
            pipeline = 0;
            bound = {};
        } else if (event.kind == Kind::end_compute) {
            expect(encoder == event.object) << "Unexpected compute encoder close" << fatal;
            encoder = 0;
        } else if (event.kind == Kind::bind) {
            expect(encoder != 0 && encoder == event.object) << "Pipeline bound to an unexpected encoder" << fatal;
            pipeline = event.args[0];
        } else if (event.kind == Kind::buffer_batch) {
            const auto first = event.args[0], count = event.args[1];
            expect(encoder != 0 && encoder == event.object && count && count <= event.batch.size() &&
                   first + count <= bound.size()) << "Unexpected batch buffer slots" << fatal;
            for (size_t j = 0; j < count; ++j) bound[first + j] = event.batch[j];
        } else if (event.kind == Kind::buffer_binding) {
            expect(encoder != 0 && encoder == event.object && event.args[2] < bound.size())
                << "Unexpected encoder or buffer slot" << fatal;
            bound[event.args[2]] = {event.args[0], event.args[1]};
        } else if (event.kind == Kind::direct || event.kind == Kind::indirect) {
            expect(stage < pipelines.size() && encoder != 0 && encoder == event.object && pipeline != 0 &&
                   bound[0][0] != 0 && bound[2][0] != 0)
                << "Dispatch lacks effective pipeline or buffer state" << fatal;
            pipelines[stage] = pipeline;
            sources[stage] = bound[0];
            destinations[stage] = bound[2];
            if (event.kind == Kind::direct) {
                expect(stage < 4 && event.args[0] == 1 && event.args[1] == 1 && event.args[2] == 1 &&
                       event.args[3] == (stage == 3 ? 1u : 32u) && event.args[4] == 1 && event.args[5] == 1)
                    << "Actual direct dispatch geometry differs from the independent fixture" << fatal;
            } else {
                expect(stage == 4) << "Indirect dispatch occurred before its producer" << fatal;
                indirect_call = &event;
            }
            ++stage;
        }
    }
    expect(stage == pipelines.size() && indirect_call && pipelines[0] == pipelines[1] &&
           pipelines[0] == pipelines[2] && pipelines[0] == pipelines[4] && pipelines[0] != pipelines[3])
        << "Actual dispatch-time pipeline sequence is incomplete" << fatal;
    expect(bool(destinations[0] == destinations[2]) && bool(sources[1] == destinations[0]) &&
           bool(sources[4] == destinations[2]))
        << "Actual SDK bindings did not reuse the retired arena interval" << fatal;
    expect(destinations[1][0] == destinations[4][0] && destinations[1][1] == 16 && destinations[4][1] == 64)
        << "Actual output buffer offsets do not preserve both complete canaries" << fatal;
    expect(indirect_call->args[0] == destinations[3][0] && indirect_call->args[1] == destinations[3][1] &&
           indirect_call->args[2] == 32 && indirect_call->args[3] == 1 && indirect_call->args[4] == 1)
        << "Indirect consumer did not use the actual producer buffer/offset/geometry" << fatal;
    expect(bool(take(std::move(result)) == reference)) << "Complete F32/indirect/status/canary bytes differ" << fatal;
    expect(!f.gpu.failed()) << "Healthy execution isolated context" << fatal;
}
/** @brief 原生Boost.UT真实GPU案例；只有--run显式注册。 */
void gpu_cases() {
    "compile-all-once-and-reuse-two-inputs-both-indirect-boundaries"_test = [] {
        for (bool split : {true, false}) {
            Fixture f(split);
            execute_ok(f);
            execute_ok(f, true);
        }
    };
    "GPU-zero-indirect-grid-preserves-complete-output-canary"_test = [] {
        Fixture f(true, false);
        execute_ok(f, false, true);
        execute_ok(f, true, false);
    };
    "graph-owns-lease-after-caller-release-and-move"_test = [] {
        Fixture f;
        const auto resident = f.gpu.resident_bytes();
        f.bindings.clear();
        expect(f.gpu.resident_bytes() == resident) << "Caller release prematurely refunded graph lease" << fatal;
        auto moved = std::move(*f.graph);
        f.graph.reset();
        f.graph.emplace(std::move(moved));
        execute_ok(f);
        f.graph.reset();
        expect(f.gpu.resident_bytes() == 0) << "Final graph release leaked logical resource charge" << fatal;
    };
    "all-key-changes-reject-before-SDK-command"_test = [] {
        Fixture f;
        const auto resident = f.gpu.resident_bytes();
        for (unsigned field = 0; field < 7; ++field) {
            auto key = f.d.key;
            switch (field) {
            case 0:
                key.model_identity += "-wrong";
                break;
            case 1:
                key.math_profile += "-wrong";
                break;
            case 2:
                key.execution_profile += "-wrong";
                break;
            case 3:
                ++key.device_generation;
                break;
            case 4:
                ++key.weight_generation;
                break;
            case 5:
                ++key.capacity;
                break;
            case 6:
                key.output = g::OutputMode::prefix;
                break;
            }
            auto [result, trace] = observe_execute(f, f.prefix + "-bad-key", key, {}, f.reads());
            expect(!result && result.error().code == ErrorCode::invalid_argument)
                << "Wrong reuse key accepted" << fatal;
            no_commands(*trace);
            expect(!f.gpu.failed() && f.gpu.resident_bytes() == resident)
                << "Preflight rejection changed health/ledger" << fatal;
        }
        execute_ok(f);
    };
    "invalid-reads-including-nonobservable-reject-before-input-update"_test = [] {
        Fixture f;
        const auto replacement = float_bits(second_x);
        const std::array<gpu::MetalGraphInput, 1> updates{{{x, 0, std::as_bytes(std::span(replacement))}}};
        for (const auto read : std::array{gpu::MetalGraphRead{data, 112, 1},
                                          gpu::MetalGraphRead{data, 0, 0},
                                          gpu::MetalGraphRead{root_status, 0, 4},
                                          gpu::MetalGraphRead{hidden_output, 0, 4},
                                          gpu::MetalGraphRead{temp_a, 0, 4},
                                          gpu::MetalGraphRead{999, 0, 4},
                                          gpu::MetalGraphRead{data, std::numeric_limits<uint64_t>::max(), 4}}) {
            const std::array reads{read};
            auto [result, trace] = observe_execute(f, f.prefix + "-bad-read", f.d.key, updates, reads);
            expect(!result && result.error().code == ErrorCode::invalid_argument)
                << "Invalid/nonobservable read accepted" << fatal;
            no_commands(*trace);
            expect(!f.gpu.failed()) << "Invalid read poisoned healthy context" << fatal;
        }
        auto [result, trace] = observe_execute(f, f.prefix + "-unchanged-input-after-bad-read", f.d.key, {}, f.reads());
        run_counts(*trace, true);
        expect(bool(take(std::move(result)) == expected(first_x, first_y)))
            << "Rejected output updated an earlier valid input" << fatal;
    };
    "invalid-input-kind-range-and-overlap-have-no-SDK-work"_test = [] {
        Fixture f;
        const auto a = float_bits(second_x);
        const auto bytes = std::as_bytes(std::span(a));
        const std::vector<std::vector<gpu::MetalGraphInput>> invalid{
            {{x, 32, bytes.first(4)}},
            {{x, 0, {}}},
            {{weight, 0, bytes}},
            {{999, 0, bytes.first(4)}},
            {{x, std::numeric_limits<uint64_t>::max(), bytes.first(4)}},
            {{x, 0, bytes.first(16)}, {x, 12, bytes.first(16)}}};
        for (const auto& updates : invalid) {
            auto [result, trace] = observe_execute(f, f.prefix + "-bad-input", f.d.key, updates, f.reads());
            expect(!result && result.error().code == ErrorCode::invalid_argument) << "Invalid input accepted" << fatal;
            no_commands(*trace);
            expect(!f.gpu.failed()) << "Input preflight poisoned context" << fatal;
        }
        execute_ok(f);
    };
    "compile-binding-alias-missing-and-stale-generation-refuse-without-commands"_test = [] {
        Fixture f;
        const auto resident = f.gpu.resident_bytes();
        for (unsigned kind = 0; kind < 4; ++kind) {
            auto d = f.d;
            auto bindings = f.bindings;
            if (kind == 0) {
                bindings.push_back(bindings.front());
            }
            if (kind == 1) {
                bindings.erase(bindings.begin() + y);
            }
            if (kind == 2) {
                bindings[status_scale].buffer = bindings[status_a].buffer;
            }
            if (kind == 3) {
                ++d.key.device_generation;
            }
            auto plan = take(g::compile(d, 128));
            auto [result, trace] = measure(f.prefix + "-bad-compile-binding",
                                           [&] { return f.gpu.compile_graph(std::move(plan), bindings); });
            expect(!result) << "Invalid graph binding/generation accepted" << fatal;
            no_commands(*trace);
            expect(!f.gpu.failed() && f.gpu.resident_bytes() == resident)
                << "Compile preflight changed health/ledger" << fatal;
        }
    };
    "compile-missing-kernel-refunds-static-storage-without-submit"_test = [] {
        Fixture f;
        auto d = f.d;
        for (auto& n : d.nodes) {
            if (auto* k = std::get_if<g::Kernel>(&n.operation)) {
                k->function = "no_such_graph_fixture_kernel";
                break;
            }
        }
        auto plan = take(g::compile(d, 128));
        const auto resident = f.gpu.resident_bytes();
        auto [result, trace] =
            measure(f.prefix + "-missing-entry", [&] { return f.gpu.compile_graph(std::move(plan), f.bindings); });
        expect(!result) << "Missing shader entry silently fell back" << fatal;
        expect(result.error().code == ErrorCode::unsupported &&
               result.error().message == "Graph kernel entry missing no_such_graph_fixture_kernel")
            << "Missing shader entry must identify the function" << fatal;
        expect(calls(*trace, Kind::factory) == 0 && calls(*trace, Kind::commit) == 0 && calls(*trace, Kind::wait) == 0)
            << "Failed static preparation submitted work" << fatal;
        expect(!f.gpu.failed() && f.gpu.resident_bytes() == resident)
            << "Failed preparation leaked charge or isolated context" << fatal;
    };
    "compile-declared-function-nil-is-resource-not-missing-entry"_test = [] {
        Fixture f;
        auto device = NS::TransferPtr(MTL::CreateSystemDefaultDevice());
        expect(bool(device)) << fatal;
        NS::Error* error = nullptr;
        auto library = NS::TransferPtr(
            device->newLibrary(NS::String::string(config.library.c_str(), NS::UTF8StringEncoding), &error));
        expect(bool(library)) << fatal;
        auto* names = library->functionNames();
        expect(names != nullptr) << fatal;
        bool declared = false;
        for (NS::UInteger i = 0; i < names->count(); ++i) {
            const auto* name = names->object<NS::String>(i);
            const auto* text = name ? name->utf8String() : nullptr;
            declared = declared || (text && pointwise == text);
        }
        auto positive =
            NS::TransferPtr(library->newFunction(NS::String::string(pointwise.data(), NS::UTF8StringEncoding)));
        expect(declared && bool(positive)) << fatal;
        const auto resident = f.gpu.resident_bytes();
        FunctionNil fault;
        {
            sdk::Method method(library.get(),
                               "newFunctionWithName:",
                               reinterpret_cast<IMP>(&declared_function_nil),
                               original_new_function);
            /** @brief 所有异常路径解除TLS借用，再由Method恢复原方法。 */
            struct Window {
                /** @brief 安装单次窗口。 @param value 栈内观测。 */
                explicit Window(FunctionNil& value) {
                    require(!function_nil, ErrorCode::invalid_argument, "Nested graph function nil injection");
                    function_nil = &value;
                }
                /** @brief 退出时不留下注入状态。 */
                ~Window() noexcept {
                    function_nil = nullptr;
                }
            } window(fault);
            auto plan = take(g::compile(f.d, 128));
            auto [result, trace] = measure(f.prefix + "-declared-function-nil",
                                           [&] { return f.gpu.compile_graph(std::move(plan), f.bindings); });
            save_json(config.root / (f.prefix + "-declared-function-nil-injection.json"),
                      V(V::Object{{"synthetic_host_nil", V(true)},
                                  {"real_SDK_exhaustion", V(false)},
                                  {"function", V(std::string(pointwise))},
                                  {"declared_in_actual_library", V(declared)},
                                  {"hits", json::number(uint64_t(fault.hits))}}));
            expect(!result) << fatal;
            expect(result.error().code == ErrorCode::resource_limit &&
                   result.error().message == "Graph kernel function allocation")
                << fatal;
            expect(fault.hits == 1u && calls(*trace, Kind::factory) == 0 && calls(*trace, Kind::commit) == 0 &&
                   calls(*trace, Kind::wait) == 0 && calls(*trace, Kind::pipeline) == 0)
                << fatal;
            expect(!f.gpu.failed() && f.gpu.resident_bytes() == resident) << fatal;
        }
        execute_ok(f); // 方法已恢复；原成功图仍可执行，失败未隔离上下文。
    };
    "buffer-contract-and-budget-rejections-precede-SDK-allocation"_test = [] {
        Fixture f;
        const auto resident = f.gpu.resident_bytes();
        const std::array<std::byte, 1> short_initial{};
        auto [partial, t0] = measure(f.prefix + "-partial-initial", [&] {
            return f.gpu.create_graph_buffer(g::ResourceKind::input, 4, short_initial);
        });
        expect(!partial) << "Partial resource initialization accepted" << fatal;
        no_commands(*t0);
        auto [temporary, t1] = measure(f.prefix + "-external-temporary",
                                       [&] { return f.gpu.create_graph_buffer(g::ResourceKind::temporary, 4); });
        expect(!temporary) << "External temporary allocation accepted" << fatal;
        no_commands(*t1);
        auto [large, t2] = measure(f.prefix + "-over-budget",
                                   [&] { return f.gpu.create_graph_buffer(g::ResourceKind::input, budget + 1); });
        expect(!large && large.error().code == ErrorCode::resource_limit)
            << "Logical resource budget bypassed" << fatal;
        no_commands(*t2);
        expect(!f.gpu.failed() && f.gpu.resident_bytes() == resident)
            << "Buffer rejection changed health/ledger" << fatal;
    };
    "ordered-numerical-status-publishes-no-result-and-isolates-context"_test = [] {
        Fixture f;
        auto a = float_bits(first_x), b = float_bits(first_y);
        a[0] = 0x7fc01234;
        b[0] = 0x7f800000;
        const std::array<gpu::MetalGraphInput, 2> updates{
            {{x, 0, std::as_bytes(std::span(a))}, {y, 0, std::as_bytes(std::span(b))}}};
        auto [result, trace] = observe_execute(f, f.prefix + "-ordered-numerical-errors", f.d.key, updates, f.reads());
        run_counts(*trace, true);
        expect(!result && result.error().code == ErrorCode::numerical &&
               result.error().message == "pointwise add: status=1")
            << "Ordered first numerical diagnostic was replaced or partial output published" << fatal;
        expect(f.gpu.failed()) << "Submitted numerical failure did not isolate context" << fatal;
        auto [retry, blocked] = observe_execute(f, f.prefix + "-numerical-retry", f.d.key, {}, f.reads());
        expect(!retry && retry.error().code == ErrorCode::invalid_argument) << "Failed context accepted retry" << fatal;
        no_commands(*blocked);
    };
    "host-endEncoding-exception-isolation-and-primary-preservation"_test = [] {
        for (bool primary : {false, true}) {
            Fixture f;
            auto [result, trace] =
                observe_execute(f, f.prefix + "-host-exception", f.d.key, {}, f.reads(), primary, true);
            run_counts(*trace, false);
            expect(!result && result.error().code == (primary ? ErrorCode::bounds : ErrorCode::io) &&
                   result.error().message == (primary ? "graph-host-primary-sentinel" : "graph-host-cleanup-sentinel"))
                << "Cleanup replaced primary exception or direct close failed to return its error" << fatal;
            expect(trace->end_injected && trace->bind_injected == primary && calls(*trace, Kind::end_compute) == 1 &&
                   f.gpu.failed())
                << "Injected host exception was missed, closed twice, or left context healthy" << fatal;
            auto [retry, blocked] = observe_execute(f, f.prefix + "-host-exception-retry", f.d.key, {}, f.reads());
            expect(!retry) << "Host cleanup failure allowed context reuse" << fatal;
            no_commands(*blocked);
        }
    };
    "indexed-known-input-refusals-return-original-error-and-keep-backend-healthy"_test = [] {
        Fixture f(true, true, false, true);
        for (uint32_t index : {1u, 2u}) {
            const std::array<uint32_t, 2> flags =
                index == 1 ? std::array<uint32_t, 2>{2, 0} : std::array<uint32_t, 2>{0, 1};
            const std::array<gpu::MetalGraphInput, 2> updates{{{block_input, 0, std::as_bytes(std::span(&index, 1))},
                                                               {failure_flags, 0, std::as_bytes(std::span(flags))}}};
            auto [result, trace] = observe_execute(f, f.prefix + "-indexed-known-refusal", f.d.key, updates, f.reads());
            run_counts(*trace, true);
            expect(!result &&
                   result.error().code == (index == 1 ? ErrorCode::invalid_argument : ErrorCode::numerical) &&
                   result.error().message ==
                       (index == 1 ? "synthetic gates flags2 refusal" : "synthetic Q8 flags1 refusal"))
                << "Indexed known-input policy changed original code/message or published output" << fatal;
            expect(!f.gpu.failed()) << "Explicit known-input refusal isolated healthy backend" << fatal;
            const std::array<uint32_t, 2> zero{};
            const uint32_t root = 0;
            const std::array<gpu::MetalGraphInput, 2> reset{{{block_input, 0, std::as_bytes(std::span(&root, 1))},
                                                             {failure_flags, 0, std::as_bytes(std::span(zero))}}};
            auto [retry, replayed] = observe_execute(f, f.prefix + "-indexed-healthy-retry", f.d.key, reset, f.reads());
            run_counts(*replayed, true);
            expect(bool(take(std::move(retry)) == expected(first_x, first_y)))
                << "Known-input rejection prevented healthy generic graph replay" << fatal;
        }
    };
    "indexed-forbidden-missing-and-out-of-range-flags-isolate"_test = [] {
        for (unsigned kind = 0; kind < 3; ++kind) {
            Fixture f(true, true, false, true);
            const uint32_t index = kind == 2 ? 3 : 1;
            const std::array<uint32_t, 2> flags{kind == 0 ? 0u : 3u, 0};
            const std::array<gpu::MetalGraphInput, 2> updates{{{block_input, 0, std::as_bytes(std::span(&index, 1))},
                                                               {failure_flags, 0, std::as_bytes(std::span(flags))}}};
            auto [result, trace] = observe_execute(f, f.prefix + "-indexed-numerical", f.d.key, updates, f.reads());
            run_counts(*trace, true);
            expect(!result && result.error().code == ErrorCode::numerical &&
                   result.error().message == (kind == 2 ? "indexed root: status=3" : "synthetic raw flags A"))
                << "Unknown/missing raw flags were misclassified as healthy input refusal" << fatal;
            expect(f.gpu.failed()) << "Indexed numerical failure did not isolate context" << fatal;
            auto [retry, blocked] = observe_execute(f, f.prefix + "-indexed-numerical-retry", f.d.key, {}, f.reads());
            expect(!retry) << fatal;
            no_commands(*blocked);
        }
    };
    // 真实驱动故障最后执行；独立SharedEvent有界等待，不伪造status或NSError。
    "real-SDK-status5-precedes-preexisting-numerical-status"_test = [] {
        Fixture f(true, true, true);
        sdk::DriverTimeout fault(*config.source);
        auto [result, trace] = observe_execute(f, f.prefix + "-SDK-status5", f.d.key, {}, f.reads());
        fault.finish();
        const auto original = fault.report();
        save_json(config.root / (f.prefix + "-SDK-source.json"), original);
        run_counts(*trace, true);
        expect(original.at("wait_encoded").boolean() && !original.at("host_fallback_released").boolean() &&
               original.at("status").u64() == 5 && original.at("domain").string() == "MTLCommandBufferErrorDomain" &&
               original.at("code").u64() == 2)
            << "Actual bounded driver status5/domain/code2 not observed" << fatal;
        expect(bool(trace->command)) << "Missing original observed SDK command" << fatal;
        const auto diagnostic = std::format("Metal complete graph ticket: status=5; {}",
                                            gpu::detail::sdk_diagnostic(trace->command->error()));
        expect(!result && result.error().code == ErrorCode::io && result.error().message == diagnostic &&
               f.gpu.failed())
            << "SDK original error was masked by numerical status or context remained healthy" << fatal;
        auto [retry, blocked] = observe_execute(f, f.prefix + "-SDK-retry", f.d.key, {}, f.reads());
        expect(!retry && retry.error().code == ErrorCode::invalid_argument)
            << "Driver-failed context accepted retry" << fatal;
        no_commands(*blocked);
    };
}
/** @brief 只验证宿主ABI及独立夹具，绝不创建设备或替代GPU证据。 */
void cpu_cases() {
    "host-parameter-ABI-and-complete-reference-layout"_test = [] {
        expect(sizeof(Params) == 32) << fatal;
        const auto full = expected(first_x, first_y);
        expect(full.size() == 3 && full[0].size() == 112 && full[1].size() == 12 && full[2].size() == 20) << fatal;
        uint32_t first = 0, last = 0;
        std::memcpy(&first, full[0].data() + 16, 4);
        std::memcpy(&last, full[0].data() + 64 + 7 * 4, 4);
        expect(first == 0xc0400000 && last == 0x41900000) << "Independent small-integer F32 oracle boundary" << fatal;
        const auto blocked = expected(first_x, first_y, true);
        expect(std::ranges::all_of(std::span(blocked[0]).subspan(64, 32), [](auto b) { return b == std::byte{0xa5}; }))
            << "Blocked output oracle overwrote canary" << fatal;
    };
    "fixture-CPU-plan-proves-real-alias-and-indirect-lifetime"_test = [] {
        for (bool split : {false, true}) {
            const auto d = description(1, split);
            const auto plan = take(g::compile(d, 128));
            expect(plan.placements()[temp_a].arena_offset == plan.placements()[temp_b].arena_offset &&
                   *plan.placements()[temp_a].last_use < *plan.placements()[temp_b].first_use)
                << fatal;
            expect(plan.steps()[*plan.placements()[temp_b].first_use].barrier_before) << fatal;
            expect(plan.placements()[arguments].first_use && plan.placements()[arguments].last_use) << fatal;
        }
    };
    "graph-handle-public-move-and-ownership-types"_test = [] {
        expect(std::is_nothrow_move_constructible_v<gpu::MetalGraph> &&
               !std::is_copy_constructible_v<gpu::MetalGraph> && std::is_copy_constructible_v<gpu::MetalGraphBuffer>)
            << fatal;
    };
    "indexed-policy-CPU-validation-preserves-complete-raw-policy"_test = [] {
        const auto d = description(1, true, true, true);
        const auto plan = take(g::compile(d, 128));
        const auto& policies = plan.description().statuses.front().indexed_failures;
        expect(policies.size() == 2 && policies[0].input_required == 2 && policies[0].input_allowed == 2 &&
               policies[0].input_code == ErrorCode::invalid_argument && policies[1].input_code == ErrorCode::numerical)
            << fatal;
        for (unsigned kind = 0; kind < 4; ++kind) {
            auto bad = d;
            auto& policy = bad.statuses[0].indexed_failures[0];
            if (kind == 0) {
                policy.offset = 1;
            }
            if (kind == 1) {
                policy.input_allowed = 1;
            }
            if (kind == 2) {
                policy.input_message.clear();
            }
            if (kind == 3) {
                policy.resource = block_input;
            }
            const auto rejected = g::compile(bad, 128);
            expect(!rejected) << "Invalid indexed flags policy accepted by CPU compiler" << fatal;
        }
    };
}
} // namespace

/** @brief CPU入口均在任何SDK设备创建前返回；GPU只由显式--run启动。
 * @param argc 参数数。 @param argv --help|--runtime-identity|--cpu-self-test|--run LIBRARY NEW_ROOT。
 * @return 原生Boost.UT真实终态，未覆盖的驱动行为不冒充通过。 */
int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--help") {
            std::println("--run LIBRARY NEW_ROOT: explicit model-free Metal Boost.UT capture; --cpu-self-test; "
                         "--runtime-identity. No default GPU run.");
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--runtime-identity") {
            engine::test::gpu_runtime_identity(KS_EXPECTED_LLVM_ROOT);
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--cpu-self-test") {
            suite<"Metal graph host CPU only"> tests = [] { cpu_cases(); };
            return cfg<>.run() ? 1 : 0;
        }
#ifdef KS_GRAPH_HOST_CPU_ONLY
        fail(ErrorCode::unsupported,
             "This auxiliary CPU-only link cannot execute GPU; rebuild the canonical target with matching current "
             "core/metal archives");
#endif
        require(argc == 4 && std::string_view(argv[1]) == "--run",
                ErrorCode::invalid_argument,
                "Explicit --run LIBRARY NEW_ROOT required; no default GPU execution");
        config.library = fs::canonical(argv[2]);
        config.root = fs::absolute(argv[3]);
        require(
            fs::create_directory(config.root), ErrorCode::io, "New exclusive graph execution capture root required");
        engine::test::gpu_runtime_identity(KS_EXPECTED_LLVM_ROOT);
        auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        require(bool(pool), ErrorCode::resource_limit, "Graph host autorelease pool");
        sdk::Source source;
        config.source = &source;
        Hooks hooks;
        suite<"Metal whole graph SDK component"> tests = [] { gpu_cases(); };
        const bool failed = cfg<>.run();
        V::Object environment;
        for (const char* key : {"MTL_DEBUG_LAYER",
                                "MTL_SHADER_VALIDATION",
                                "MTL_SHADER_VALIDATION_ENABLE_PIPELINES",
                                "DYLD_INSERT_LIBRARIES"}) {
            const char* value = std::getenv(key);
            environment.emplace(key, value ? V(std::string(value)) : V());
        }
        save_json(config.root / "manifest.json",
                  V(V::Object{{"schema", V(std::string("metal-whole-graph-execution-v1"))},
                              {"library", V(config.library.string())},
                              {"boost_ut_actual_failure", V(failed)},
                              {"records", V(config.records)},
                              {"environment", V(std::move(environment))},
                              {"scope",
                               V(std::string("generic graph executor only; synthetic eight-element pointwise; host "
                                             "exception injection separately labeled"))},
                              {"whole_model", V(false)},
                              {"performance_acceptance", V(false)},
                              {"physical_memory_bound", V(false)},
                              {"failure_private_output_write_extent", V(false)}}));
        config.source = nullptr;
        return failed ? 1 : 0;
    }
    catch (const std::exception& error) {
        std::println(stderr, "{}", error.what());
        return 1;
    }
}
