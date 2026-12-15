#pragma once
#include "kernstride/qwen4_model.hpp"

namespace engine::gpu::detail {

/** @brief 创建独占的 Qwen4 Metal 权重投影后端。 */
Result<std::unique_ptr<Qwen4ProjectionBackend>> create_qwen4_projection();

} // namespace engine::gpu::detail
