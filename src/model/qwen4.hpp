#pragma once
#include "kernstride/model_config.hpp"

namespace engine::detail {

/** @brief 校验 Qwen4 文本 GGUF 的元数据、必需张量和层顺序。 */
void bind_qwen4(Model& model);
/** @brief 校验官方 Qwen4 Safetensors 并绑定原文件中的文本张量视图。 */
void bind_qwen4_safetensors(Model& model);

} // namespace engine::detail
