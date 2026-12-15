/** @file
 * @brief 超时候选只接受生产执行器给出的传统Metal命令错误域与timeout码，不混淆Metal4或观察超时。
 */
#pragma once
#include <string_view>
#include "kernstride/error.hpp"
namespace engine::test::command_timeout {
/** @brief 同时核对操作、完成状态、SDK域和码。
 * @param error 实际嵌入返回错误。 @return 仅io、status5及MTLCommandBufferErrorDomain/2为真。
 * @note 匹配实际生产诊断，不把校验日志、主机wait超时或其他GPU错误当作本候选成功。
 */
inline bool embedding_timeout(const Error& error) noexcept {
    constexpr std::string_view prefix =
        "Metal MXFP8 embedding command: status=5; domain=MTLCommandBufferErrorDomain code=2; ";
    return error.code == ErrorCode::io && std::string_view(error.message).starts_with(prefix) &&
           error.message.size() > prefix.size();
}
} // namespace engine::test::command_timeout
