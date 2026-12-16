/** @file
 * @brief 模型专用CLI的进程内入口；统一工具复用同一会话和输出实现。
 */
#pragma once

#include <string_view>

namespace engine {
class GenerationMetrics;
class Qwen4Session;
} // namespace engine
namespace engine::cli {
struct GenerationRequest; ///< 拥有型统一请求的前置声明。
/** @brief 执行 Qwen4 原生 CPU 文本生成。 */
int run_qwen4(const GenerationRequest& request, GenerationMetrics* metrics);
/** @brief 按请求配置 Qwen4 CPU 或 Metal 会话。 */
Qwen4Session open_qwen4_session(const GenerationRequest& request);
/** @brief 运行交互式聊天。 @param request 已验证请求。 @return 退出码。 */
int run_chat(const GenerationRequest& request);
} // namespace engine::cli
