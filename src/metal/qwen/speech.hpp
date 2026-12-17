#pragma once
#include <filesystem>
#include <functional>
#include <span>
namespace engine::gpu {
inline constexpr unsigned speech_im_start = 151644;
inline constexpr unsigned speech_assistant = 77091;
inline constexpr unsigned speech_tts_pad = 151671;
inline constexpr unsigned speech_tts_bos = 151672;
inline constexpr unsigned speech_tts_eos = 151673;
inline constexpr unsigned speech_codec_pad = 2148;
inline constexpr unsigned speech_codec_bos = 2149;
inline constexpr unsigned speech_codec_eos = 2150;
inline constexpr unsigned speech_codec_think = 2154;
inline constexpr unsigned speech_codec_think_bos = 2156;
inline constexpr unsigned speech_codec_think_eos = 2157;
inline constexpr unsigned speech_sample_rate = 24000;
inline constexpr unsigned speech_code_groups = 16;
inline constexpr unsigned speech_samples_per_frame = 1920;
inline constexpr unsigned speech_min_frames = 2;
inline constexpr unsigned speech_step_limit = 8192;

void speech(const std::filesystem::path&, const std::string&, unsigned, unsigned, std::span<const float>,
            const std::string&, const std::function<void(std::span<const float>)>&);
}
