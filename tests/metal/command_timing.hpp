/** @file
 * @brief 诊断专用原命令时间观察；只在原wait返回时读取SDK时间，不延长资源寿命。
 * @note 正式服务基准不包含本观察器；不将命令时间冒充kernel热点或CPU等待分解。
 */
#pragma once
#include <array>
#include "command_timing_ledger.hpp"
#include "sdk_fault_source.hpp"

namespace engine::test::command_timing {
static_assert(uint64_t(MTL::CommandBufferStatusCompleted) == 4);
inline thread_local State* active = nullptr;       ///< 后台SDK线程直接调用原实现。
inline std::array<std::atomic<IMP>, 3> original{}; ///< 实际原工厂、提交和等待方法。
inline std::atomic_bool installed = false;         ///< 同进程只允许一组方法安装，避免hook自身递归。
/** @brief 原工厂返回后记录非拥有身份，不retain命令。
 * @param object 原队列。 @param selector 原选择器。 @return 原SDK自动释放结果。 */
inline MTL::CommandBuffer* factory(id object, SEL selector) {
    const auto begin = active ? tick() : 0;
    auto* result = reinterpret_cast<MTL::CommandBuffer* (*)(id, SEL)>(original[0].load())(object, selector);
    const auto end = active ? tick() : 0;
    if (active) {
        require(result &&
                    reinterpret_cast<uintptr_t>(object_getClass(reinterpret_cast<id>(result))) == active->command_class,
                ErrorCode::unsupported,
                "Timing command class coverage differs");
        require(
            active->rows.size() < active->rows.capacity(), ErrorCode::resource_limit, "Timing command bound exceeded");
        active->rows.push_back(
            Row{.object = reinterpret_cast<uintptr_t>(result), .factory_begin = begin, .factory_end = end});
    }
    return result;
}
/** @brief 原提交入口前后采集主机时钟。 @param object 原命令。 @param selector 原选择器。 */
inline void commit(id object, SEL selector) {
    if (active) {
        auto& row = active->find(reinterpret_cast<uintptr_t>(object));
        require(!row.committed, ErrorCode::invalid_argument, "Duplicate SDK commit in timing window");
        row.committed = true;
        row.commit_begin = tick();
    }
    reinterpret_cast<void (*)(id, SEL)>(original[1].load())(object, selector);
    if (active) {
        active->find(reinterpret_cast<uintptr_t>(object)).commit_end = tick();
    }
}
/** @brief 原wait后立即复制原GPU时间，不持有命令对象。
 * @param object 原命令。 @param selector 原选择器。 */
inline void wait(id object, SEL selector) {
    if (active) {
        auto& row = active->find(reinterpret_cast<uintptr_t>(object));
        require(row.committed && row.commit_end > 0, ErrorCode::invalid_argument, "SDK wait before observed commit");
        row.wait_begin = tick();
    }
    reinterpret_cast<void (*)(id, SEL)>(original[2].load())(object, selector);
    if (active) {
        auto& row = active->find(reinterpret_cast<uintptr_t>(object));
        row.wait_end = tick();
        auto* command = reinterpret_cast<MTL::CommandBuffer*>(object);
        const auto status = command->status();
        row.status = uint64_t(status);
        row.error = command->error() != nullptr;
        if (status == MTL::CommandBufferStatusCompleted && !row.error) {
            row.gpu_begin = command->GPUStartTime();
            row.gpu_end = command->GPUEndTime();
        }
        row.observed_end = tick();
        row.waited = true;
    }
}
/** @brief 构造失败也撤销安装占用；本成员比所有Method先构造、后销毁。 */
class Claim {
public:
    /** @brief 声明唯一诊断宿主，不创建SDK对象。 */
    Claim() {
        require(!installed.exchange(true), ErrorCode::invalid_argument, "Command timing hooks already installed");
    }
    /** @brief 禁止复制安装所有权。 @param other 原对象。 */
    Claim(const Claim& other) = delete;
    /** @brief 禁止复制安装责任。 @param other 原对象。 @return 不可用。 */
    Claim& operator=(const Claim& other) = delete;
    /** @brief 方法已还原后才释放占用。 */
    ~Claim() {
        installed.store(false);
    }
};
/** @brief 实际接收类局部安装；只用于独立诊断进程。 */
class Hooks {
    Claim claim_;                                               ///< 必须最后销毁。
    std::array<std::unique_ptr<sdk_fault::Method>, 3> methods_; ///< 自动逆序还原。
    Class command_class_ = nullptr;                             ///< 当前实际设备的命令类。
public:
    /** @brief 创建未提交的示例命令以绑定实际类，不在服务调用中途安装。 */
    Hooks() {
        require(!active, ErrorCode::invalid_argument, "Active command timing window");
        auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        auto device = NS::TransferPtr(MTL::CreateSystemDefaultDevice());
        require(bool(pool) && bool(device), ErrorCode::unsupported, "Timing SDK device/pool");
        auto queue = NS::TransferPtr(device->newCommandQueue());
        require(bool(queue), ErrorCode::resource_limit, "Timing SDK queue");
        auto command = NS::RetainPtr(queue->commandBuffer());
        require(bool(command), ErrorCode::resource_limit, "Timing SDK command exemplar");
        command_class_ = object_getClass(reinterpret_cast<id>(command.get()));
        methods_[0] = std::make_unique<sdk_fault::Method>(
            queue.get(), "commandBuffer", reinterpret_cast<IMP>(&factory), original[0]);
        methods_[1] =
            std::make_unique<sdk_fault::Method>(command.get(), "commit", reinterpret_cast<IMP>(&commit), original[1]);
        methods_[2] = std::make_unique<sdk_fault::Method>(
            command.get(), "waitUntilCompleted", reinterpret_cast<IMP>(&wait), original[2]);
    }
    /** @brief 禁止复制安装责任。 @param other 原观察器。 */
    Hooks(const Hooks& other) = delete;
    /** @brief 供窗口绑定实际类身份。 @return 非拥有runtime身份。 */
    uintptr_t command_class() const noexcept {
        return reinterpret_cast<uintptr_t>(command_class_);
    }
};
/** @brief 公共同步调用窗口；不进行额外wait、提交或SDK资源保留。 */
class Window {
    State state_; ///< 只拥有预分配POD账本。
public:
    /** @brief 分配完成后才记录服务起点。 @param hooks 本进程唯一观察器。 */
    explicit Window(const Hooks& hooks) {
        require(!active, ErrorCode::invalid_argument, "Nested command timing window");
        state_.rows.reserve(command_bound);
        state_.command_class = hooks.command_class();
        state_.begin = tick();
        active = &state_;
    }
    /** @brief 禁止复制TLS地址。 @param other 原窗口。 */
    Window(const Window& other) = delete;
    /** @brief 禁止覆盖活动TLS地址。 @param other 原窗口。 @return 不可用。 */
    Window& operator=(const Window& other) = delete;
    /** @brief 关闭TLS路由后保留终点，不读命令对象。 */
    void finish() noexcept {
        if (active == &state_) {
            state_.end = tick();
            active = nullptr;
        }
    }
    /** @brief 异常退出也清除TLS，无额外SDK调用。 */
    ~Window() {
        finish();
    }
    /** @brief 只能在时钟外读取、验证和格式化。 @return 原始时钟账本。 */
    const State& state() const {
        require(active != &state_ && state_.end > 0, ErrorCode::invalid_argument, "Finish timing before read");
        return state_;
    }
};
} // namespace engine::test::command_timing
