/** @file
 * @brief 同步命令完成检查；成功路径不构造错误说明，失败保留实际命令状态。
 */
#pragma once
#include <cstddef>
#include <format>
#include <functional>
#include <span>
#include <string_view>
#include <utility>
#include "kernstride/error.hpp"

namespace engine::gpu::detail {
/** @brief 读取已完成命令的第一条函数日志；不获取其所有权或读取后续条目。
 * @tparam Container 提供countByEnumerating的容器类型。
 * @tparam State 提供itemsPtr的枚举状态类型，调用方须零初始化。
 * @tparam Object SDK或CPU夹具中的对象类型。
 * @tparam Extent 临时指针缓冲的span长度。
 * @param logs 可空日志容器。 @param state 本次调用专用的枚举状态。
 * @param buffer 非空临时指针缓冲，允许SDK在itemsPtr返回自己的存储。
 * @return 没有日志时为nullptr，否则为容器仍拥有的首条日志。
 * @throws Failure 非空容器收到空缓冲或非空枚举缺失首对象时为io。
 * @note 调用方持有已等待命令和自动释放池，串行使用；不继续枚举、不检查未访问项。
 */
template <class Container, class State, class Object, std::size_t Extent>
Object* first_command_log(Container* logs, State& state, std::span<Object*, Extent> buffer) {
    if (!logs) {
        return nullptr;
    }
    require(!buffer.empty(), ErrorCode::io, "Metal function-log enumeration buffer is empty");
    if (!logs->countByEnumerating(&state, buffer.data(), buffer.size())) {
        return nullptr;
    }
    require(state.itemsPtr && state.itemsPtr[0], ErrorCode::io, "Metal function-log enumeration has no first object");
    return state.itemsPtr[0];
}

/** @brief 检查已经等待结束的命令，原生成功后再检查执行日志。
 * @tparam Command 提供status()和error()的命令类型。
 * @tparam Status 命令状态枚举。
 * @tparam Describe 接收底层错误指针并返回可格式化说明的可调用对象。
 * @tparam Verify 接收命令及已读取状态的同步检查器，可抛出执行错误。
 * @param command 非空命令；调用方须完成同步等待并持有其生命周期。
 * @param completed 成功结束的状态值。
 * @param operation 不含末尾冒号的操作名称。
 * @param describe 底层错误描述器；必须接受空错误指针。
 * @param verify 仅在完成且无原生错误时调用，不替代原生状态/错误优先级。
 * @throws Failure 未完整成功时使用io错误；诊断分配失败由外层attempt处理。
 * @note 不等待、不提交、不回滚或改变上下文；检查器异常原样传播，由SubmissionIsolation负责提交后隔离。
 */
template <class Command, class Status, class Describe, class Verify>
void require_completed_command(Command* command, Status completed, std::string_view operation, Describe&& describe,
                               Verify&& verify) {
    const auto status = command->status();
    auto* error = command->error();
    if (status == completed && !error) {
        std::invoke(verify, command, status);
        return;
    }
    fail(ErrorCode::io,
         std::format("{}: status={}; {}", operation, std::to_underlying(status), std::invoke(describe, error)));
}

/** @brief 保留旧四参数完成合同，不额外查询日志。
 * @tparam Command 提供status/error的命令类型。 @tparam Status 状态枚举。
 * @tparam Describe 底层错误描述器类型。
 * @param command 已等待且仍拥有的命令。 @param completed 完成状态。
 * @param operation 操作名称。 @param describe 仅失败时调用的错误描述器。
 * @throws Failure 原生命令未成功时为io。
 */
template <class Command, class Status, class Describe>
void require_completed_command(Command* command, Status completed, std::string_view operation, Describe&& describe) {
    require_completed_command(command, completed, operation, std::forward<Describe>(describe), [](auto*, auto) {});
}
} // namespace engine::gpu::detail
