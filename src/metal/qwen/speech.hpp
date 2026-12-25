#pragma once
#include <array>
#include <filesystem>
#include <functional>
#include <span>
namespace engine::gpu {
inline constexpr char speech_int8_file[] = "model.int8.safetensors";
inline constexpr char speech_int8_format[] = "tts-int8-symmetric-128-v1";
inline constexpr unsigned speech_im_start = 151644;
inline constexpr unsigned speech_im_end = 151645;
inline constexpr unsigned speech_newline = 198;
inline constexpr unsigned speech_assistant = 77091;
inline constexpr unsigned speech_tts_pad = 151671;
inline constexpr unsigned speech_tts_bos = 151672;
inline constexpr unsigned speech_tts_eos = 151673;
inline constexpr unsigned speech_codec_pad = 2148;
inline constexpr unsigned speech_codec_bos = 2149;
inline constexpr unsigned speech_codec_eos = 2150;
inline constexpr unsigned speech_codec_think = 2154;
inline constexpr unsigned speech_codec_nothink = 2155;
inline constexpr unsigned speech_codec_think_bos = 2156;
inline constexpr unsigned speech_codec_think_eos = 2157;
inline constexpr unsigned speech_sample_rate = 24000;
inline constexpr unsigned speech_text_vocab_size = 151936;
inline constexpr unsigned speech_talker_vocab_size = 3072;
// The predictor emits one index into the same codebook used by both codec stages.
inline constexpr unsigned speech_codebook_size = 2048;
inline constexpr unsigned speech_code_groups = 16;
inline constexpr unsigned speech_samples_per_frame = 1920;
inline constexpr unsigned speech_min_frames = 2;
inline constexpr unsigned speech_step_limit = 8192;
inline constexpr unsigned speech_context = 8704;
// Limit retained FP32 Talker keys and values on devices sharing memory with
// the host App. A 2048-position cache uses at most 448 MiB across 28 layers.
inline constexpr unsigned speech_embedded_context = 2048;
inline constexpr unsigned speech_top_k = 50;
inline constexpr double speech_temperature = 0.9;
inline constexpr double speech_repetition_penalty = 1.05;
inline constexpr double speech_language_eps = 1e-6;
inline constexpr double speech_codec_eps = 1e-5;

inline constexpr unsigned speech_encoder_quantizers = 32;
inline constexpr unsigned speech_semantic_quantizers = 1;
// Snapshot order. The encoder applies its ratios in reverse.
inline constexpr std::array speech_encoder_ratios{8u, 6u, 5u, 4u};
inline constexpr std::array speech_decoder_ratios{2u, 2u};
inline constexpr std::array speech_decoder_rates{8u, 5u, 4u, 3u};

struct SpeechTransformer {
    unsigned hidden, intermediate, layers, heads, kv_heads, head_dim, rope_theta;
};
inline constexpr SpeechTransformer speech_talker{2048, 6144, 28, 16, 8, 128, 1000000};
inline constexpr SpeechTransformer speech_predictor{1024, 3072, 5, 16, 8, 128, 1000000};
inline constexpr SpeechTransformer speech_encoder{512, 2048, 8, 8, 8, 64, 10000};
inline constexpr SpeechTransformer speech_decoder{512, 1024, 8, 16, 16, 64, 10000};

struct SpeechContinuation {
    unsigned position = 0;
    unsigned language = 0;
    unsigned speaker = 0;
    unsigned resets = 0;
};

void speech(const std::filesystem::path&, const std::string&, unsigned language, bool chinese, unsigned speaker, std::span<const float>,
            const std::string&, const std::function<void(std::span<const float>)>&, bool packed, unsigned samplingSeed,
            SpeechContinuation* continuation = nullptr);
}
