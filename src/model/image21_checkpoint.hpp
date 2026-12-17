#pragma once
#include "image21_layout.hpp"

namespace engine::image21 {
inline constexpr unsigned condition_limit = 8192;

// Shared by the offline packer and the Metal runtime. Validation reads only
// tensor descriptors, never the mapped matrix contents.
struct Weights {
    Container text, dit, vae;
    std::vector<float> stats;
    json::Value transformer;
    bool mlx = false, panels = false, direct_mma = false;
    explicit Weights(const std::filesystem::path& root);
    void validate_tensors() const;
};
} // namespace engine::image21
