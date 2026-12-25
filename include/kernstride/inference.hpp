#pragma once
#include <expected>
#include <optional>
#include "json.hpp"
#include <memory>
#include <string>
#include <utility>
#include <variant>
#include "image.hpp"
#include "inference_bridge.h"
namespace kernstride {
struct Error {
    int code;
    std::string message;
};
inline Error lastError() {
    return {ks_error_code(), ks_error_message()};
}
template <class T>
using Result = std::expected<T, Error>;
template <class T, void (*Close)(T*)>
struct Owner {
    std::unique_ptr<T, decltype(Close)> handle;
    explicit Owner(T* p) : handle(p, Close) {
    }
};
enum class ToolProbe { automatic, parallel, required, named };
enum class KVFormat { bf16, int8 };
struct ModelDescriptor {
    std::string json;
    uint32_t context;
};
enum class Role { system, user, assistant, developer };
enum class ImageDetail { automatic, low, high, original };
enum class TemporalMode { automatic, paired };
struct ImageInput {
    std::string dataURL;
    ImageDetail detail = ImageDetail::automatic;
};
struct VideoInput {
    std::string dataURL;
    struct Interval { int64_t startUs, endUs; };
    std::optional<Interval> interval;
    TemporalMode temporal = TemporalMode::automatic;
};
using ContentPart = std::variant<std::string, ImageInput, VideoInput>;
struct Message {
    Role role;
    std::vector<ContentPart> content;
};
using Fields = engine::json::Value::Object;
struct FunctionTool {
    std::string name, description;
    Fields parameters;
    std::optional<bool> strict;
};
struct ToolCall {
    std::string id, name;
    Fields arguments;
};
struct ToolResult {
    std::string id, output;
};
using ChatItem = std::variant<Message, ToolCall, ToolResult>;
enum class ToolChoice { automatic, none, required };
struct GenerationOptions {
    std::optional<uint32_t> maxOutputTokens;
    double temperature = 0, topP = 1;
    bool reasoning = false, parallelTools = false;
    // A string selects a specific function.
    std::variant<ToolChoice, std::string> toolChoice = ToolChoice::automatic;
};
struct ChatRequest {
    std::vector<ChatItem> input;
    std::vector<FunctionTool> tools;
    GenerationOptions options;
    static ChatRequest text(std::string prompt, std::optional<uint32_t> limit = {}) {
        ChatRequest result;
        result.input.emplace_back(Message{Role::user, {std::move(prompt)}});
        result.options.maxOutputTokens = limit;
        return result;
    }
    Result<std::string> encode() const;
};
struct SpeechRecognitionRequest {
    std::filesystem::path audio;
    std::string locale = "zh-CN";
};
struct SpeechSynthesisRequest {
    std::string text;
    std::string locale = "zh-CN";
    std::string voice{};
    double speed = 1;
    std::filesystem::path output{};
    std::filesystem::path referenceAudio{};
    std::string referenceText{};
    uint32_t paragraph = 0;
};
using InferenceRequest = std::variant<ChatRequest, ImageGenerationRequest, ImageEditingRequest,
                                      SpeechRecognitionRequest, SpeechSynthesisRequest>;
struct PreparedRequest : Owner<KSPrepared, ks_prepared_close> {
    using Owner::Owner;
    void cancel() const {
        ks_cancel_prepared(handle.get());
    }
    KSResources resources() const {
        return ks_resources(handle.get());
    }
    KSChatResources chatResources() const {
        return ks_chat_resources(handle.get());
    }
    KSMediaResources mediaResources(uint32_t index) const {
        return ks_media_resources(handle.get(), index);
    }
    KSMediaFormat mediaFormat(uint32_t index) const {
        return ks_media_format(handle.get(), index);
    }
    std::optional<int64_t> mediaTimestampUs(uint32_t index, uint32_t frame) const {
        auto time = ks_media_timestamp_us(handle.get(), index, frame);
        if (time < 0) return std::nullopt;
        return time;
    }
    KSAudioFormat audioFormat() const {
        return ks_audio_format(handle.get());
    }
    uint64_t estimatedBytes() const {
        return resources().estimated_bytes;
    }
    uint32_t countInputTokens() const {
        return resources().input_tokens;
    }
};
struct Permit : Owner<KSPermit, ks_permit_close> {
    using Owner::Owner;
};
struct Generation : Owner<KSGeneration, ks_generation_close> {
    using Owner::Owner;
    Result<std::string> next() {
        if (auto event = ks_next(handle.get())) {
            return std::string(event);
        }
        return std::unexpected(lastError());
    }
    void cancel() {
        ks_cancel(handle.get());
    }
};
struct Model : Owner<KSModel, ks_model_close> {
    using Owner::Owner;
    static Result<Model> openSpeech(const std::string& executable) {
        if (executable.contains('\0')) {
            return std::unexpected(Error{400, "Embedded NUL in executable path"});
        }
        if (auto p = ks_speech_open(executable.c_str())) {
            return Model(p);
        }
        return std::unexpected(lastError());
    }
    static Result<Model> open(const std::string& executable, const std::string& checkpoint, uint32_t context = 0,
                              const std::string& mode = "native", KVFormat kv = KVFormat::bf16) {
        if (executable.contains('\0') || checkpoint.contains('\0') || mode.contains('\0') ||
            (kv != KVFormat::bf16 && kv != KVFormat::int8)) {
            return std::unexpected(Error{400, "Invalid model configuration"});
        }
        const auto* format = kv == KVFormat::int8 ? "int8" : "bf16";
        if (auto p = ks_model_open(executable.c_str(), checkpoint.c_str(), context, mode.c_str(), format)) {
            return Model(p);
        }
        return std::unexpected(lastError());
    }
    ModelDescriptor descriptor() const {
        return {ks_model_descriptor(handle.get()), ks_context_limit(handle.get())};
    }
    bool probeTools(ToolProbe probe = ToolProbe::automatic) const {
        return ks_model_probe_tools(handle.get(), int(probe)) == 1;
    }
    Result<PreparedRequest> prepare(const InferenceRequest& request) const {
        std::string body;
        if (auto chat = std::get_if<ChatRequest>(&request)) {
            auto encoded = chat->encode();
            if (!encoded) return std::unexpected(encoded.error());
            body = std::move(*encoded);
        }
        auto valid = [](auto& value) { return value.find('\0') == std::string::npos; };
        bool strings = std::visit(
            [&](const auto& q) {
                using T = std::decay_t<decltype(q)>;
                if constexpr (std::is_same_v<T, ChatRequest>) {
                    return true;
                } else if constexpr (std::is_same_v<T, SpeechRecognitionRequest>) {
                    return valid(q.audio.native()) && valid(q.locale);
                } else if constexpr (std::is_same_v<T, SpeechSynthesisRequest>) {
                    return valid(q.text) && valid(q.locale) && valid(q.voice) && valid(q.output.native()) &&
                           valid(q.referenceAudio.native()) && valid(q.referenceText);
                } else {
                    if constexpr (std::is_same_v<T, ImageEditingRequest>) {
                        for (auto& f : q.images) {
                            if (!valid(f.native())) {
                                return false;
                            }
                        }
                    }
                    return valid(q.output.native()) && valid(q.noise_f32.native()) && valid(q.prompt) &&
                           valid(q.negative_prompt);
                }
            },
            request);
        if (!strings) {
            return std::unexpected(Error{400, "Embedded NUL in request"});
        }
        if (auto q = std::get_if<SpeechSynthesisRequest>(&request);
            q && q->paragraph && (q->speed != 1 || !q->output.empty())) {
            return std::unexpected(Error{400, "Paragraph synthesis requires native-speed PCM streaming"});
        }
        if (auto q = std::get_if<SpeechSynthesisRequest>(&request);
            q && (!q->referenceAudio.empty() || !q->referenceText.empty())) {
            if (q->referenceAudio.empty() || !q->voice.empty() || q->speed != 1 || q->paragraph) {
                return std::unexpected(
                    Error{400, "Cloning requires reference audio, native speed and no preset voice"});
            }
            if (auto p = ks_prepare_voice_clone(handle.get(),
                                                q->text.c_str(),
                                                q->locale.c_str(),
                                                q->referenceAudio.c_str(),
                                                q->referenceText.c_str(),
                                                q->output.c_str())) {
                return PreparedRequest(p);
            }
            return std::unexpected(lastError());
        }
        KSPrepared* p = std::visit(
            [&](const auto& q) -> KSPrepared* {
                using T = std::decay_t<decltype(q)>;
                if constexpr (std::is_same_v<T, ChatRequest>) {
                    return ks_prepare(handle.get(), KS_CHAT, body.c_str(), nullptr);
                } else if constexpr (std::is_same_v<T, SpeechRecognitionRequest>) {
                    return ks_prepare_speech(
                        handle.get(), KS_SPEECH_RECOGNIZE, q.audio.c_str(), q.locale.c_str(), nullptr, 1, nullptr);
                } else if constexpr (std::is_same_v<T, SpeechSynthesisRequest>) {
                    if (q.paragraph) {
                        return ks_prepare_speech_paragraph(handle.get(), q.text.c_str(), q.locale.c_str(),
                                                           q.voice.c_str(), q.paragraph, 0);
                    }
                    return ks_prepare_speech(handle.get(), KS_SPEECH_SYNTHESIZE, q.text.c_str(), q.locale.c_str(),
                                             q.voice.c_str(), q.speed, q.output.c_str());
                } else {
                    KSImageRequest r{};
                    r.output = q.output.c_str();
                    r.prompt = q.prompt.c_str();
                    r.negative_prompt = q.negative_prompt.c_str();
                    r.noise_f32 = q.noise_f32.c_str();
                    r.width = q.width;
                    r.height = q.height;
                    r.steps = q.steps;
                    r.seed = q.seed;
                    r.guidance = q.guidance;
                    r.rgba = q.rgba;
                    r.sigmas = q.sigmas.data();
                    r.sigma_count = q.sigmas.size();
                    std::vector<const char*> paths;
                    constexpr bool edit = std::is_same_v<T, ImageEditingRequest>;
                    if constexpr (edit) {
                        for (auto& f : q.images) {
                            paths.push_back(f.c_str());
                        }
                        r.images = paths.data();
                        r.image_count = paths.size();
                        r.reference_resolution = q.reference_resolution;
                    }
                    const auto task = edit ? KS_IMAGE_EDIT : KS_IMAGE_GENERATE;
                    return ks_prepare(handle.get(), task, nullptr, &r);
                }
            },
            request);
        if (p) {
            return PreparedRequest(p);
        }
        return std::unexpected(lastError());
    }
};
struct Runtime {
    static Result<Permit> admit(PreparedRequest& request, const std::string& session = {}, uint32_t permit_ms = 60000) {
        if (session.contains('\0')) return std::unexpected(Error{400, "session"});
        if (auto p = ks_admit_for(request.handle.get(), session.empty() ? nullptr : session.c_str(), permit_ms)) {
            return Permit(p);
        }
        return std::unexpected(lastError());
    }
    static Result<Generation> begin(PreparedRequest& request, Permit&& permit) {
        if (auto p = ks_begin(request.handle.get(), permit.handle.get())) {
            return Generation(p);
        }
        return std::unexpected(lastError());
    }
    static uint32_t contextLimit(const Model& model) {
        return ks_context_limit(model.handle.get());
    }
    static Result<uint32_t> contextLimit(const Model& model, const std::string& session) {
        if (session.contains('\0')) return std::unexpected(Error{400, "session"});
        if (auto limit = ks_session_context_limit(model.handle.get(), session.c_str())) return limit;
        return std::unexpected(lastError());
    }
    static Result<void> reset(const Model& model, const std::string& session) {
        if (session.contains('\0')) return std::unexpected(Error{400, "session"});
        if (!ks_reset(model.handle.get(), session.c_str())) {
            return std::unexpected(lastError());
        }
        return {};
    }
};
} // namespace kernstride
