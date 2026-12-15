#pragma once
#include "kernstride/container.hpp"
namespace engine::detail {
/** @brief 识别 Qwen4 官方快照并读取其兼容词表，也支持原有 MLX 目录。 */
Result<json::Value> read_qwen_directory_vocab(const std::filesystem::path& directory);
} // namespace engine::detail
