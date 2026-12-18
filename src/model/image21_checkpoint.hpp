#pragma once
#include "image21_layout.hpp"
#include <map>

namespace engine::image21 {
inline constexpr unsigned condition_limit = 8192;

struct QuantizationPlan {
    // Component -> source matrix -> use uniform importance instead of calibration.
    std::map<std::string, std::map<std::string, bool>> matrices;
    std::map<std::string, std::string> vae;
};

// Shared by the offline packer and the Metal runtime. Validation reads only
// tensor descriptors, never the mapped matrix contents.
struct Weights {
    Container text, dit, vae;
    std::vector<float> stats;
    std::vector<std::string> decoder_convolutions;
    json::Value transformer;
    bool mlx = false, panels = false, direct_mma = false;
    explicit Weights(const std::filesystem::path& root, QuantizationPlan* plan = nullptr);
    void validate_tensors(QuantizationPlan* plan = nullptr,
                          std::vector<std::string>* decoder = nullptr) const;
};
} // namespace engine::image21
