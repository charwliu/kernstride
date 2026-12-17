#pragma once
#include <filesystem>
#include <functional>
#include <span>
namespace engine::gpu {
inline constexpr unsigned speech_codec_eos = 2150;
inline constexpr unsigned speech_code_groups = 16;
inline constexpr unsigned speech_samples_per_frame = 1920;
inline constexpr unsigned speech_min_frames = 2;
inline constexpr unsigned speech_step_limit = 8192;

void speech(const std::filesystem::path&, const std::string&, unsigned, unsigned, std::span<const float>,
            const std::string&, const std::function<void(std::span<const float>)>&);
}
