#pragma once
#include "kernstride/container.hpp"
namespace engine::detail {
/** @brief 仅在根词表不存在时返回 false。异常路径由调用方的 attempt 捕获。 */
bool has_qwen_tiktoken(const std::filesystem::path& directory);
/** @brief 识别 Qwen4 官方快照并读取其兼容词表，也支持原有 MLX 目录。 */
Result<json::Value> read_qwen_directory_vocab(const std::filesystem::path& directory);
} // namespace engine::detail
