#pragma once
#include <filesystem>
#include <string>
#include <vector>


namespace kernstride {

struct ImageGenerationRequest {
    std::filesystem::path output;
    std::string prompt, negative_prompt;
    unsigned width = 1024, height = 1024, steps = 40;
    uint64_t seed = 0;
    float guidance = 1;
    bool rgba = false;
    // Explicit effective schedule, including the terminal zero.
    std::vector<float> sigmas;
    std::filesystem::path noise_f32; // optional little-endian [H/16,W/16,64]
};

struct ImageEditingRequest : ImageGenerationRequest {
    std::vector<std::filesystem::path> images;
    unsigned reference_resolution = 1024;
};
} // namespace kernstride
