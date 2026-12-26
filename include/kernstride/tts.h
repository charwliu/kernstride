#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
// One caller per session. Only cancel may run concurrently with speak.
// The borrowed mono 24 kHz float samples are valid until the callback returns.
// Return zero to continue or nonzero to cancel the utterance.
typedef struct ks_tts ks_tts;
typedef int (*ks_tts_pcm)(void *context, const float *samples, size_t count);
// INT8 maps KernStride model.int8.safetensors when present. Direct C clients
// may also provide a BF16-only snapshot for packing on first use.
// BF16 always maps the official CustomVoice model.safetensors.
typedef enum { KS_TTS_INT8 = 8, KS_TTS_BF16 = 16 } ks_tts_precision;
ks_tts *ks_tts_open(const char *checkpoint, ks_tts_precision precision, char *error, size_t capacity);
// Opens the BF16 Qwen3-TTS 1.7B Base snapshot for voice cloning.
ks_tts *ks_tts_open_clone(const char *checkpoint, char *error, size_t capacity);
// Names are the checkpoint keys (e.g. "chinese" and "vivian").
// Returns 0 on success, 1 on cancellation and -1 on failure.
int ks_tts_speak(ks_tts *session, const char *text, const char *language, const char *speaker,
                 ks_tts_pcm emit, void *context, char *error, size_t capacity);
// Reference is mono 24 kHz float PCM, 1 to 30 seconds, borrowed for this call.
// A null or empty transcript uses only the reference speaker embedding.
int ks_tts_speak_clone(ks_tts *session, const char *text, const char *language,
                       const float *reference, size_t reference_frames, const char *transcript,
                       ks_tts_pcm emit, void *context, char *error, size_t capacity);
// First paragraph is 1. A new sequence starts a fresh context with the same weights.
// Each callback identifies the paragraph and its zero-based PCM frame offset.
typedef int (*ks_tts_paragraph_pcm)(void *context, uint32_t paragraph, uint64_t start_frame,
                                    const float *samples, size_t count);
int ks_tts_speak_paragraph(ks_tts *session, const char *text, const char *language, const char *speaker,
                           uint32_t paragraph, ks_tts_paragraph_pcm emit, void *context, char *error, size_t capacity);
// Arm a reader request on the model's serial queue before exposing cancellation.
// Unlike the other speak calls, speak_reader preserves cancellation set after arming.
void ks_tts_arm_request(ks_tts *session);
int ks_tts_speak_reader(ks_tts *session, const char *text, const char *language, const char *speaker,
                        uint32_t paragraph, int expanded_standalone_letters,
                        const float *reference, size_t reference_frames, const char *transcript,
                        ks_tts_paragraph_pcm emit, void *context, char *error, size_t capacity);
typedef struct { uint32_t positions; uint32_t resets; uint32_t budget; } ks_tts_context_info;
// Query between requests. The reset count applies to the last paragraph.
ks_tts_context_info ks_tts_get_context_info(const ks_tts *session);
void ks_tts_reset_context(ks_tts *session);
void ks_tts_cancel(ks_tts *session);
void ks_tts_close(ks_tts *session);
#ifdef __cplusplus
}
#endif
