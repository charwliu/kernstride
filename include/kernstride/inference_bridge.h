#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
// Owned handles. String results are borrowed until the next call on their owner.
// Errors are local to the calling thread. Cancel may race with next or pending admission. Concurrent begin calls consume at most one permit. Keep handles alive until calls return.
typedef struct KSModel KSModel;
typedef struct KSPrepared KSPrepared;
typedef struct KSPermit KSPermit;
typedef struct KSGeneration KSGeneration;
const char* ks_error_message(void);
int ks_error_code(void);
// Maximum serialized request body size in bytes, excluding the terminating NUL.
size_t ks_request_body_limit(void);
// Check UTF-8 JSON including duplicate object keys before Foundation creates dictionaries.
int ks_validate_json(const void* bytes, size_t length);
// Copy each result before the next call on the same thread. NULL reports a bridge error.
// A null host key preserves all argument fields.
const char* ks_tool_history_json(const char* input, const char* host_key);
const char* ks_tool_payload_json(const char* input, const char* host_key, const char* credential);
const char* ks_tool_payload_credential(const char* input, const char* host_key);
// Compare JSON values using byte-exact strings and exact decimal equality.
int ks_tool_payload_equal(const char* left, const char* right);
// A non-null host key is reserved in root tool declarations for ledger-backed requests.
const char* ks_foundation_request_json(const char* input, const char* host_key);
int ks_foundation_check_tool_field(const char* input, const char* host_key);
const char* ks_foundation_unique_titles_json(const char* input);
KSModel* ks_model_open(const char* executable, const char* checkpoint, uint32_t context, const char* mode, const char* kv);
KSModel* ks_speech_open(const char* executable);
const char* ks_model_descriptor(const KSModel*);
// Runs a synthetic call and continuation on this checkpoint, without invoking host tools.
enum { KS_PROBE_AUTO, KS_PROBE_PARALLEL, KS_PROBE_REQUIRED, KS_PROBE_NAMED };
int ks_model_probe_tools(const KSModel*, int probe);
uint32_t ks_context_limit(const KSModel*);
/* Returns zero and sets the thread-local error if the session is not resident. */
uint32_t ks_session_context_limit(const KSModel*, const char* session);
// Exactly one payload is borrowed during prepare. Image tasks use a null session.
typedef enum {
    KS_CHAT,
    KS_IMAGE_GENERATE,
    KS_IMAGE_EDIT,
    KS_SPEECH_RECOGNIZE,
    KS_SPEECH_SYNTHESIZE
} KSTask;
typedef struct {
    const char *output, *prompt, *negative_prompt, *noise_f32;
    const char* const* images;
    size_t image_count;
    uint32_t width, height, reference_resolution, steps;
    uint64_t seed;
    float guidance;
    int rgba;
    const float* sigmas;
    size_t sigma_count;
} KSImageRequest;
KSPrepared* ks_prepare(const KSModel*, KSTask, const char* responses_json, const KSImageRequest*);
// input is an audio file for recognition, UTF-8 text for synthesis.
// A null or empty output selects PCM streaming. No chat session is used.
KSPrepared* ks_prepare_speech(const KSModel*, KSTask, const char* input, const char* locale,
                              const char* voice, double speed, const char* output);
// Ordered, nonzero paragraph IDs belong to one resident CustomVoice stream.
KSPrepared* ks_prepare_speech_paragraph(const KSModel*, const char* text, const char* locale,
                                        const char* voice, uint32_t paragraph, int expanded_standalone_letters);
// The reader already expanded at least one standalone letter in this text.
KSPrepared* ks_prepare_reader_letters(const KSModel*, const char* text, const char* locale, const char* voice);
KSPrepared* ks_prepare_voice_clone(const KSModel*, const char* text, const char* locale, const char* reference,
                                   const char* transcript, const char* output);
typedef struct {
    uint64_t estimated_bytes;
    uint32_t input_tokens, steps, latent_tokens, references;
} KSResources;
KSResources ks_resources(const KSPrepared*);
// Supplemental queries leave KSResources unchanged. Zero for non-chat tasks.
// State and media reservations are components of estimated_bytes, not additions.
typedef struct {
    uint64_t state_bytes, media_workspace_bytes, decoded_bytes, input_pixels;
    uint32_t input_tokens, output_tokens, context, visual_tokens, media_count, video_frames;
} KSChatResources;
KSChatResources ks_chat_resources(const KSPrepared*);
// One entry per media occurrence, in input order. The grid is post-merge.
// sampled_frames excludes overlap and padding. temporal_groups includes both.
// An out-of-range index returns a zero record.
typedef struct {
    uint32_t width, height, grid_width, grid_height;
    uint32_t video, sampled_frames, temporal_groups, visual_tokens;
} KSMediaResources;
KSMediaResources ks_media_resources(const KSPrepared*, uint32_t index);
// Prepared raster format (after orientation and color conversion). Video
// intervals are half-open source microseconds, including resolved defaults.
typedef struct {
    uint32_t channels;
    const char* color_format;
    int64_t start_us, end_us;
} KSMediaFormat;
KSMediaFormat ks_media_format(const KSPrepared*, uint32_t index);
// Presentation time in source microseconds, excluding overlap and padding.
// Returns -1 for a non-video item or an out-of-range item or frame.
int64_t ks_media_timestamp_us(const KSPrepared*, uint32_t index, uint32_t frame);
// Keep KSResources' by-value ABI unchanged. Zero for tasks without audio input.
typedef struct {
    uint64_t audio_frames;
    uint32_t sample_rate, channels;
} KSAudioFormat;
KSAudioFormat ks_audio_format(const KSPrepared*);
// Sticky cancellation for admission and activation. Cancel a running generation with ks_cancel.
void ks_cancel_prepared(KSPrepared*);
// A null chat session creates a fresh anonymous target. Named sessions support reset and capacity queries.
KSPermit* ks_admit(KSPrepared*, const char* session);
// Lifetime starts after admission. Range 1..60000 ms. Close expired handles normally.
KSPermit* ks_admit_for(KSPrepared*, const char* session, uint32_t permit_ms);
KSGeneration* ks_begin(KSPrepared*, KSPermit*);
const char* ks_next(KSGeneration*);
void ks_cancel(KSGeneration*);
int ks_reset(const KSModel*, const char* session);
void ks_model_close(KSModel*);
void ks_prepared_close(KSPrepared*);
void ks_permit_close(KSPermit*);
void ks_generation_close(KSGeneration*);
#ifdef __cplusplus
}
#endif
