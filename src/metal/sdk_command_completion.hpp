/** @file
 * @brief 真实 SDK 命令的完成及函数日志检查。
 */
#pragma once
#include <Metal/Metal.hpp>
#include <array>

#include "command_completion.hpp"

namespace engine::gpu::detail {
/**
 * @brief 等待由调用者完成；原生命令成功后仍拒绝SDK函数日志，保留调用方错误说明。
 * @tparam Describe 接收可空NSError的原错误描述器。
 * @param command 已等待且生命周期仍有效的命令。
 * @param operation 不含末尾冒号的操作名。
 * @param describe 仅原生失败时调用，保留不同入口既有的空错误说明。
 * @throws Failure 原生状态/错误或函数日志失败时为io，分配异常仍交由外层attempt处理。
 * @note 调用者持有自动释放池并串行访问；不提交、不重试、不回滚，提交后隔离仍由外层守卫负责。
 */
template <class Describe>
void require_sdk_completed_command(MTL::CommandBuffer* command, std::string_view operation, Describe&& describe) {
    require_completed_command(command,
                              MTL::CommandBufferStatusCompleted,
                              operation,
                              std::forward<Describe>(describe),
                              [operation](auto* completed, auto status) {
                                  NS::FastEnumerationState state{};
                                  std::array<NS::Object*, 1> storage{};
                                  auto* first = first_command_log(completed->logs(), state, std::span(storage));
                                  if (!first) {
                                      return;
                                  }
                                  const auto type = static_cast<MTL::FunctionLog*>(first)->type();
                                  const auto kind = type == MTL::FunctionLogTypeValidation ? "shader-validation"
                                                                                           : "unrecognized-shader-log";
                                  fail(ErrorCode::io,
                                       std::format("{}: status={}; {} type={}; command_error=none",
                                                   operation,
                                                   std::to_underlying(status),
                                                   kind,
                                                   std::to_underlying(type)));
                              });
}
} // namespace engine::gpu::detail
