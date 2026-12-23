#pragma once
#include <stddef.h>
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
// Names are the checkpoint keys (e.g. "chinese" and "vivian").
// Returns 0 on success, 1 on cancellation and -1 on failure.
int ks_tts_speak(ks_tts *session, const char *text, const char *language, const char *speaker,
                 ks_tts_pcm emit, void *context, char *error, size_t capacity);
void ks_tts_cancel(ks_tts *session);
void ks_tts_close(ks_tts *session);
#ifdef __cplusplus
}
#endif
