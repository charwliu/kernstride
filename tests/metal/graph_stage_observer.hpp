/** @file
 * @brief 仅诊断静态库编入的直接执行器观察接口；正常engine_metal不包含本头或TLS分支。
 */
#pragma once
#include <Metal/Metal.hpp>
#include "kernstride/graph.hpp"

namespace engine::test::graph_stages {
/** @brief 本线程同步execute的测试观察器；不改原PSO、资源绑定、dispatch或首错判断。 */
class Observer {
public:
    /** @brief 结束观察器，调用方确保原execute已经同步结束。 */
    virtual ~Observer() = default;
    /** @brief 在原输入更新之后、编码之前确认实际图和设备，不自行提交。
     * @param plan 原编译计划。 @param device 原上下文设备。 */
    virtual void begin(const graph::Plan& plan, MTL::Device* device) = 0;
    /** @brief 借用本次有独立租约的原绑定，不换buffer；arena临时资源不回调。
     * @param id 原逻辑资源号。 @param buffer 原实际资源，寿命覆盖同步execute。 */
    virtual void resource(graph::ResourceId id, MTL::Buffer* buffer) {
        (void)id;
        (void)buffer;
    }
    /** @brief 原SDK新建并验证compute encoder后通知，不替换返回对象。
     * @param instruction 首条使用该encoder的原步骤。 @param encoder 原SDK返回对象。 */
    virtual void compute_encoder(size_t instruction, MTL::ComputeCommandEncoder* encoder) {
        (void)instruction;
        (void)encoder;
    }
    /** @brief 原endEncoding成功返回后通知；异常时不伪造关闭成功。
     * @param encoder 已由原执行器关闭的原对象。 */
    virtual void compute_encoder_closed(MTL::ComputeCommandEncoder* encoder) {
        (void)encoder;
    }
    /** @brief 请求开始一个新compute pass；空表示保留原编码器。
     * @param instruction 当前实际编译指令编号。 @return 预先创建的descriptor或空。 */
    virtual MTL::ComputePassDescriptor* pass_descriptor(size_t instruction) = 0;
    /** @brief 原SDK编码成功之后记录进度，包括原blit。
     * @param instruction 当前实际编译指令编号。 */
    virtual void encoded(size_t instruction) = 0;
    /** @brief 请求原执行器结束当前encoder；默认保持原图。
     * @param instruction 已成功编码的实际步骤。 @return 是否需要显式测试边界。 */
    virtual bool end_after(size_t instruction) const {
        (void)instruction;
        return false;
    }
    /** @brief 全部命令终态后逐一保存SDK时间；禁止抛出覆盖SDK或数学错误。
     * @param command 当前命令，仅借用到本次回调返回。 */
    virtual void terminal(MTL::CommandBuffer* command) noexcept = 0;
    /** @brief 原SDK和全部数学status成功后resolve；失败会阻止输出及外层状态提交。 */
    virtual void accepted() = 0;
};
inline thread_local Observer* active = nullptr; ///< 非本线程和正常构建均没有观察路径。
/** @brief 同步调用范围的TLS注册，异常展开也清理；不拥有模型或SDK资源。 */
class Active {
    Observer* observer_; ///< 当前借用对象。
public:
    /** @brief 安装一次不可嵌套观察。 @param observer 比本范围寿命更长的观察器。 */
    explicit Active(Observer& observer) : observer_(&observer) {
        require(!active, ErrorCode::invalid_argument, "Nested graph stage observer");
        active = observer_;
    }
    /** @brief 禁止复制TLS责任。 @param other 原范围。 */
    Active(const Active& other) = delete;
    /** @brief 禁止复制赋值。 @param other 原范围。 @return 不可用。 */
    Active& operator=(const Active& other) = delete;
    /** @brief 不提交、不等待、不抛出，仅清除本范围的注册。 */
    ~Active() {
        if (active == observer_) {
            active = nullptr;
        }
    }
};
} // namespace engine::test::graph_stages
