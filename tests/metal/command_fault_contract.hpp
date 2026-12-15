/** @file
 * @brief 手动故障探针的严格命令失败识别，防止把数值拒绝、建库失败或普通错误误报为GPU命令失败。
 */
#pragma once
#include <string_view>
#include "kernstride/error.hpp"

namespace engine::test::metal_command_fault {
/** @brief 只接受公开完成检查器给出的实际嵌入命令Error状态。
 * @param error 实际consume错误。 @return io且嵌入命令状态为SDK的Error值5。
 * @note 不猜测NSError域/码，不把Shader Validation日志或其他失败当作命令错误。
 */
inline bool embedding_command_error(const Error& error) noexcept {
    return error.code == ErrorCode::io &&
           std::string_view(error.message).starts_with("Metal MXFP8 embedding command: status=5; ");
}
} // namespace engine::test::metal_command_fault
