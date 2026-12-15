/** @file
 * @brief 测试专用SDK选择器直通计数；只观察当前同步调用，不作为物理分配或GPU时间。
 */
#pragma once
#include <Metal/Metal.hpp>
#include <array>
#include <cstring>
#include <dlfcn.h>
#include <execinfo.h>
#include <objc/runtime.h>
#include <unordered_map>
#include <vector>
#include "../../src/metal/sdk_diagnostics.hpp"
#include "kernstride/error.hpp"

namespace engine::test::graph_sdk {
/** @brief 真实SDK方法入口数，错误路径也保留已发生调用。 */
struct Counts {
    bool trace = false;                            ///< 仅诊断窗口记录调用栈，不用于正式性能计时。
    std::vector<std::vector<std::string>> origins; ///< 方法名、接收类及原调用栈映像／符号。
    uint64_t factories = 0;                        ///< 队列commandBuffer入口。
    uint64_t commits = 0;                          ///< 原command commit入口。
    uint64_t waits = 0;                            ///< 原command wait入口。
    uint64_t buffers = 0;                          ///< 设备newBuffer入口，不等同物理分配。
    uint64_t pipelines = 0;                        ///< 设备newPSO入口。
    uint64_t head_dispatches = 0;                  ///< 编码的248320行输出投影派发，native／fallback各计一次。
    uint64_t argmax_dispatches = 0;                ///< 编码的argmax tiles／final派发。
    uint64_t rms_certificate_dispatches = 0;       ///< 编码的外层RMS证书派发。
    uint64_t dispatches = 0;                       ///< 所有已观察编码派发，不代表间接零网格实际执行。
};
/** @brief 离线原函数名称识别，不从期望测试角色推断执行。 */
enum class Tag {
    other,
    projection,
    argmax,
    certificate
};
inline std::unordered_map<MTL::ComputePipelineState*, Tag> tags; ///< 仅冷创建PSO时更新。
inline thread_local Tag current = Tag::other;                    ///< 当前已绑定原PSO类别。
inline thread_local MTL::Buffer* parameters = nullptr;           ///< 当前投影原参数资源。
inline thread_local uint64_t parameter_offset = 0;               ///< 当前投影参数原偏移。
/** @brief 当前线程显式窗口，空值表示初始化或窗口外工作。 */
inline thread_local Counts* active = nullptr;
/** @brief 九个原方法，hook不会重复调用原SDK。 */
inline std::array<IMP, 9> originals{};
inline bool installed = false;               ///< 测试进程独占hook所有权。
inline thread_local bool own_thread = false; ///< 后台SDK线程直通，不读写测试PSO标签表。
/** @brief 只在实际接收类安装测试方法，继承父类与validation底层对象保持原实现。
 * @param object 实际SDK对象。 @param name 选择器。 @param hook 测试方法。
 * @param original 返回原继承或局部实现。 @return 实际类局部Method，调用方负责还原。 */
inline Method install_local(const void* object, const char* name, IMP hook, IMP& original) {
    const auto type = object_getClass(reinterpret_cast<id>(const_cast<void*>(object)));
    const auto selector = sel_registerName(name);
    const auto inherited = class_getInstanceMethod(type, selector);
    require(inherited, ErrorCode::unsupported, "Tensor graph SDK selector missing");
    original = method_getImplementation(inherited);
    require(original && original != hook, ErrorCode::invalid_argument, "Tensor graph SDK hook ownership");
    if (!class_addMethod(type, selector, hook, method_getTypeEncoding(inherited))) {
        method_setImplementation(class_getInstanceMethod(type, selector), hook);
    }
    return class_getInstanceMethod(type, selector);
}
/** @brief 可选保存真实SDK入口来源，不改变计数归因。 @param kind 方法。 @param object 原接收者。 */
inline void origin(const char* kind, id object) {
    if (!active || !active->trace) {
        return;
    }
    std::vector<std::string> rows{kind, class_getName(object_getClass(object))};
    std::array<void*, 14> frames{};
    const auto count = backtrace(frames.data(), int(frames.size()));
    for (int index = 1; index < count; ++index) {
        Dl_info info{};
        if (dladdr(frames[index], &info)) {
            rows.emplace_back(std::string(info.dli_fname ? info.dli_fname : "") + " | " +
                              (info.dli_sname ? info.dli_sname : ""));
        }
    }
    active->origins.push_back(std::move(rows));
}
/** @brief 直通队列工厂。 @param object 原接收者。 @param selector 原方法。 @return 原命令对象。 */
inline MTL::CommandBuffer* factory(id object, SEL selector) {
    if (active) {
        ++active->factories;
        origin("commandBuffer", object);
    }
    return reinterpret_cast<MTL::CommandBuffer* (*)(id, SEL)>(originals[0])(object, selector);
}
/** @brief 直通提交。 @param object 原对象。 @param selector 原方法。 */
inline void commit(id object, SEL selector) {
    if (active) {
        ++active->commits;
        origin("commit", object);
    }
    reinterpret_cast<void (*)(id, SEL)>(originals[1])(object, selector);
}
/** @brief 直通同步。 @param object 原对象。 @param selector 原方法。 */
inline void wait(id object, SEL selector) {
    if (active) {
        ++active->waits;
        origin("waitUntilCompleted", object);
    }
    reinterpret_cast<void (*)(id, SEL)>(originals[2])(object, selector);
}
/** @brief 直通缓冲创建。 @param object 设备。 @param selector 原方法。 @param bytes 字节。
 * @param options 资源选项。 @return 原对象，保留nil及所有权。 */
inline MTL::Buffer* buffer(id object, SEL selector, NS::UInteger bytes, MTL::ResourceOptions options) {
    if (active) {
        ++active->buffers;
        origin("newBuffer", object);
    }
    return reinterpret_cast<MTL::Buffer* (*)(id, SEL, NS::UInteger, MTL::ResourceOptions)>(originals[3])(
        object, selector, bytes, options);
}
/** @brief 直通PSO创建。 @param object 设备。 @param selector 原方法。 @param function 原函数。
 * @param error 原SDK错误地址。 @return 原PSO。 */
inline MTL::ComputePipelineState* pipeline(id object, SEL selector, MTL::Function* function, NS::Error** error) {
    if (active) {
        ++active->pipelines;
        origin("newPSO", object);
    }
    auto* result = reinterpret_cast<MTL::ComputePipelineState* (*)(id, SEL, MTL::Function*, NS::Error**)>(originals[4])(
        object, selector, function, error);
    if (result && own_thread) {
        try {
            const auto entry = gpu::detail::sdk_string(function ? function->name() : nullptr, "");
            tags[result] = entry.starts_with("engine_quantized_packed_")   ? Tag::projection
                           : entry.starts_with("engine_argmax_")           ? Tag::argmax
                           : entry == "engine_rms_certified_f64_msl400_v1" ? Tag::certificate
                                                                           : Tag::other;
        }
        catch (...) {
            result->release();
            throw;
        }
    }
    return result;
}
/** @brief 直通原PSO绑定，记录其冷创建原函数类别。 @param object 编码器。 @param selector 原方法。
 * @param pso 原实际PSO。 */
inline void set_pipeline(id object, SEL selector, MTL::ComputePipelineState* pso) {
    if (active) {
        const auto found = tags.find(pso);
        current = found == tags.end() ? Tag::other : found->second;
        parameters = nullptr;
    }
    reinterpret_cast<void (*)(id, SEL, MTL::ComputePipelineState*)>(originals[5])(object, selector, pso);
}
/** @brief 直通原资源绑定，仅保留投影静态参数槽4。 @param object 编码器。 @param selector 原方法。
 * @param buffer 原资源。 @param offset 原偏移。 @param index 原槽。 */
inline void set_buffer(id object, SEL selector, MTL::Buffer* buffer, NS::UInteger offset, NS::UInteger index) {
    if (active && current == Tag::projection && index == 4) {
        parameters = buffer;
        parameter_offset = offset;
    }
    reinterpret_cast<void (*)(id, SEL, MTL::Buffer*, NS::UInteger, NS::UInteger)>(originals[6])(
        object, selector, buffer, offset, index);
}
/** @brief 读取原静态行数识别输出头；不读取运行中的GPU动态控制字。 */
inline void dispatched() {
    if (!active) {
        return;
    }
    ++active->dispatches;
    if (current == Tag::argmax) {
        ++active->argmax_dispatches;
    }
    if (current == Tag::certificate) {
        ++active->rms_certificate_dispatches;
    }
    if (current == Tag::projection && parameters && parameter_offset <= parameters->length() &&
        parameters->length() - parameter_offset >= 4 && parameters->contents()) {
        uint32_t rows;
        std::memcpy(&rows, static_cast<const std::byte*>(parameters->contents()) + parameter_offset, 4);
        active->head_dispatches += rows == 248320;
    }
}
/** @brief 直通直接派发。 @param object 编码器。 @param selector 方法。 @param groups 组数。
 * @param threads 线程组。 */
inline void direct(id object, SEL selector, MTL::Size groups, MTL::Size threads) {
    dispatched();
    reinterpret_cast<void (*)(id, SEL, MTL::Size, MTL::Size)>(originals[7])(object, selector, groups, threads);
}
/** @brief 直通间接派发。 @param object 编码器。 @param selector 方法。 @param args 原参数。
 * @param offset 原偏移。 @param threads 原线程组。 */
inline void indirect(id object, SEL selector, MTL::Buffer* args, NS::UInteger offset, MTL::Size threads) {
    dispatched();
    reinterpret_cast<void (*)(id, SEL, MTL::Buffer*, NS::UInteger, MTL::Size)>(originals[8])(
        object, selector, args, offset, threads);
}
/** @brief 安装并异常安全恢复当前进程的九个实际方法实现；仅独占测试进程使用。 */
class Hooks {
    std::array<Method, 9> methods_{}; ///< 持有原class Method，不修改SDK对象寿命。
    /** @brief 精确安装方法。 @param object 实际对象。 @param name 选择器。 @param hook 测试入口。
     * @param index 原实现槽。 */
    void install(const void* object, const char* name, IMP hook, size_t index) {
        methods_[index] = install_local(object, name, hook, originals[index]);
    }
    /** @brief 构造失败或正常销毁时还原全部已安装方法。 */
    void restore() noexcept {
        own_thread = false;
        for (size_t index = 0; index < methods_.size(); ++index) {
            if (methods_[index]) {
                method_setImplementation(methods_[index], originals[index]);
            }
        }
        installed = false;
        tags.clear();
    }

public:
    /** @brief 只创建用于获知实际类的命令对象，不编码、提交或等待。 */
    Hooks() {
        require(!installed, ErrorCode::invalid_argument, "Tensor graph SDK hooks already owned");
        auto device = NS::TransferPtr(MTL::CreateSystemDefaultDevice());
        require(bool(device), ErrorCode::unsupported, "Tensor graph SDK device");
        auto queue = NS::TransferPtr(device->newCommandQueue());
        require(bool(queue), ErrorCode::resource_limit, "Tensor graph SDK queue");
        auto command = NS::RetainPtr(queue->commandBuffer());
        require(bool(command), ErrorCode::resource_limit, "Tensor graph SDK class exemplar");
        auto encoder = NS::RetainPtr(command->computeCommandEncoder(MTL::DispatchTypeConcurrent));
        require(bool(encoder), ErrorCode::resource_limit, "Tensor graph SDK encoder exemplar");
        encoder->endEncoding();
        installed = true;
        try {
            install(queue.get(), "commandBuffer", reinterpret_cast<IMP>(&factory), 0);
            install(command.get(), "commit", reinterpret_cast<IMP>(&commit), 1);
            install(command.get(), "waitUntilCompleted", reinterpret_cast<IMP>(&wait), 2);
            install(device.get(), "newBufferWithLength:options:", reinterpret_cast<IMP>(&buffer), 3);
            install(device.get(), "newComputePipelineStateWithFunction:error:", reinterpret_cast<IMP>(&pipeline), 4);
            install(encoder.get(), "setComputePipelineState:", reinterpret_cast<IMP>(&set_pipeline), 5);
            install(encoder.get(), "setBuffer:offset:atIndex:", reinterpret_cast<IMP>(&set_buffer), 6);
            install(encoder.get(), "dispatchThreadgroups:threadsPerThreadgroup:", reinterpret_cast<IMP>(&direct), 7);
            install(encoder.get(),
                    "dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:",
                    reinterpret_cast<IMP>(&indirect),
                    8);
        }
        catch (...) {
            restore();
            throw;
        }
        own_thread = true;
    }
    /** @brief 禁止复制。 @param other 原对象。 */
    Hooks(const Hooks& other) = delete;
    /** @brief 禁止复制赋值。 @param other 原对象。 @return 不可用。 */
    Hooks& operator=(const Hooks& other) = delete;
    /** @brief 无在途同步调用时还原。 */
    ~Hooks() {
        restore();
    }
};
/** @brief 有界TLS观察窗口，不分配记录，不吞执行错误。 */
class Window {
public:
    /** @brief 借用一次同步调用的计数。 @param counts 原件。 */
    explicit Window(Counts& counts) {
        require(active == nullptr, ErrorCode::invalid_argument, "Nested Tensor graph SDK window");
        active = &counts;
    }
    /** @brief 禁止复制。 @param other 原对象。 */
    Window(const Window& other) = delete;
    /** @brief 禁止复制赋值。 @param other 原对象。 @return 不可用。 */
    Window& operator=(const Window& other) = delete;
    /** @brief 所有退出路径恢复TLS。 */
    ~Window() {
        active = nullptr;
    }
};
} // namespace engine::test::graph_sdk
