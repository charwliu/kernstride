#pragma once
#include <arm_neon.h>
#include <cmath>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace engine::gpu {
// Pack one 128-element BF16 block at a time. Never allocate a full FP32 matrix.
inline void pack_speech_int8(std::span<const std::byte> input, int8_t* weights, float* scales) {
    if (input.size() % 256) throw std::runtime_error("Incomplete Qwen3-TTS quantization block");
    for (size_t block = 0; block < input.size() / 256; ++block) {
        float32x4_t values[32];
        auto maximum = vdupq_n_f32(0);
        for (unsigned i = 0; i < 32; ++i) {
            auto bits = vld1_u8(reinterpret_cast<const uint8_t*>(input.data()) + block * 256 + i * 8);
            values[i] = vreinterpretq_f32_u32(vshll_n_u16(vreinterpret_u16_u8(bits), 16));
            maximum = vmaxq_f32(maximum, vabsq_f32(values[i]));
        }
        float peak = vmaxvq_f32(maximum);
        if (!std::isfinite(peak)) throw std::runtime_error("Nonfinite Qwen3-TTS weights");
        scales[block] = peak > 1e-30f ? peak / 127.f : 1.f;
        float gain = 1.f / scales[block];
        auto quantize = [&](unsigned i) { return vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(values[i], gain))); };
        for (unsigned i = 0; i < 32; i += 2) {
            vst1_s8(weights + 128 * block + 4 * i, vqmovn_s16(vcombine_s16(quantize(i), quantize(i + 1))));
        }
    }
}
}
