#pragma once
#include "kernstride/qwen4_model.hpp"

namespace engine::gpu::detail {
inline constexpr char qwen4_graph_math[] = "qwen4-affine-bf16-v1";
std::unique_ptr<Qwen4GraphBackend> create_qwen4_graph(std::filesystem::path draft = {},
                                                     Qwen4KvFormat kv_format = Qwen4KvFormat::bf16,
                                                     bool trace = false);
}
