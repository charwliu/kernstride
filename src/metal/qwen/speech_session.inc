// Compiled alongside the private TTS implementation for in-process clients.
#include "kernstride/tts.h"
#include "speech_layout.hpp"
#include <cstdio>

namespace {
#ifdef KS_EMBEDDED_TTS
constexpr auto sessionContext = engine::gpu::speech_embedded_context;
#else
constexpr auto sessionContext = engine::gpu::speech_context;
#endif
}

struct ks_tts {
    std::filesystem::path root;
    engine::json::Value config;
    engine::QwenTokenizer tokenizer;
    std::unique_ptr<engine::gpu::TTS> model;
    ks_tts_precision precision;
    bool clone;
    std::atomic_bool cancelled{false};
    engine::gpu::SpeechContinuation continuation;
    uint32_t preceding = 0;

    void load() {
        bool packed = precision == KS_TTS_INT8 && std::filesystem::exists(root / engine::gpu::speech_int8_file);
#ifndef KS_EMBEDDED_TTS
        engine::gpu::ensure(precision == KS_TTS_BF16 || packed, "INT8 requires a prequantized speech snapshot");
#endif
        auto next = std::make_unique<engine::gpu::TTS>(root, packed ? engine::gpu::speech_int8_file : "model.safetensors");
        using Layout = engine::gpu::SpeechLayout<std::runtime_error>;
        if (packed) next->validatePacked();
        else Layout{next->model}.talker();
        Layout{next->codec}.decoder();
        if (clone) {
            Layout{next->model}.speaker();
            Layout{next->codec}.encoder();
        }
        next->int8 = precision == KS_TTS_INT8;
        model = std::move(next);
    }
};

namespace {
void report(char* error, size_t capacity, const char* message) {
    if (error && capacity) std::snprintf(error, capacity, "%s", message);
}
ks_tts* open(const char* checkpoint, ks_tts_precision precision, bool clone, char* error, size_t capacity) {
    using namespace engine;
    try {
        auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        gpu::ensure(checkpoint && *checkpoint, "Missing checkpoint path");
        gpu::ensure(precision == KS_TTS_INT8 || precision == KS_TTS_BF16, "Unsupported precision");
        std::filesystem::path root(checkpoint);
        auto config = read_json_file(root / "config.json");
        gpu::ensure(config && config->at("tts_model_type").string() == (clone ? "base" : "custom_voice") &&
                    config->at("tts_model_size").string() == "1b7",
                    clone ? "Expected Qwen3-TTS 1.7B Base" : "Expected Qwen3-TTS 1.7B CustomVoice");
        auto tokenizer = QwenTokenizer::load_qwen3_vl(root);
        gpu::ensure(bool(tokenizer), "Invalid speech tokenizer vocabulary");
        std::unique_ptr<ks_tts> session(
            new ks_tts{root, std::move(*config), std::move(*tokenizer), nullptr, precision, clone});
        session->load();
        return session.release();
    } catch (const std::exception& e) {
        report(error, capacity, e.what());
    } catch (...) {
        report(error, capacity, "Could not open Qwen3-TTS");
    }
    return nullptr;
}

int speak(ks_tts* s, const char* text, const char* language, const char* speaker, uint32_t paragraph,
          std::span<const float> reference, std::string_view transcript,
          const std::function<int(std::span<const float>, uint64_t)>& emit, char* error, size_t capacity,
          bool reader = false, bool expandedStandaloneLetters = false) {
    using namespace engine::gpu;
    if (!s || !text || !*text || !language || !emit || s->clone != !reference.empty() ||
        (s->clone ? paragraph != 0 : speaker == nullptr)) {
        report(error, capacity, "Invalid speech request");
        return -1;
    }
    if (std::strlen(text) > 8192) {
        report(error, capacity, "Speech input exceeds 8192 UTF-8 bytes");
        return -1;
    }
    if (!reader) s->cancelled = false;
    if (s->cancelled) return 1;
    try {
        auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        auto& talker = s->config.at("talker_config");
        auto lang = talker.at("codec_language_id").at(language).u64();
        auto voice = s->clone ? 0 : talker.at("spk_id").at(speaker).u64();
        ensure(lang < speech_talker_vocab_size && voice < speech_talker_vocab_size, "Invalid voice or language");
        if (!s->model) s->load();
        auto& m = *s->model;
        const auto seed = reader ? speechSamplingSeed(text, language, s->clone ? "clone" : speaker,
                                                       s->precision == KS_TTS_INT8, expandedStandaloneLetters)
                                 : speech_default_seed;
        if (paragraph <= 1 || s->preceding == UINT32_MAX || paragraph != s->preceding + 1) s->continuation = {};
        uint64_t frames = 0;
        try {
            synthesize(m, s->tokenizer, text, lang, std::string_view(language) == "chinese",
                       voice, reference, std::string(transcript), [&](auto samples) {
                if (!s->cancelled && emit(samples, frames)) s->cancelled = true;
                frames += samples.size();
            }, &s->cancelled, paragraph ? &s->continuation : nullptr, seed, sessionContext);
            if (s->cancelled) ks_tts_reset_context(s);
            else s->preceding = paragraph;
        } catch (...) {
            m.commands = nullptr;
            m.pool.reset();
            s->model.reset();
            s->continuation = {};
            s->preceding = 0;
            throw;
        }
        return s->cancelled ? 1 : 0;
    } catch (const std::exception& e) {
        report(error, capacity, e.what());
    } catch (...) {
        report(error, capacity, "Qwen3-TTS generation failed");
    }
    return -1;
}

bool validReference(std::span<const float> samples, std::string_view transcript, char* error, size_t capacity) {
    using namespace engine::gpu;
    if (samples.size() < speech_sample_rate || samples.size() > 30 * speech_sample_rate) {
        report(error, capacity, "Expected 1 to 30 seconds of reference speech for Qwen3-TTS Base");
        return false;
    }
    if (transcript.size() > 8192 || !engine::json::valid_utf8(transcript) ||
        !std::ranges::all_of(samples, [](float sample) { return std::isfinite(sample); }) ||
        !std::ranges::any_of(samples, [](float sample) { return std::abs(sample) > 0.0001f; })) {
        report(error, capacity, "Invalid reference speech or transcript");
        return false;
    }
    return true;
}
} // namespace

ks_tts* ks_tts_open(const char* checkpoint, ks_tts_precision precision, char* error, size_t capacity) {
    return open(checkpoint, precision, false, error, capacity);
}

ks_tts* ks_tts_open_clone(const char* checkpoint, char* error, size_t capacity) {
    return open(checkpoint, KS_TTS_BF16, true, error, capacity);
}

int ks_tts_speak(ks_tts* s, const char* text, const char* language, const char* speaker,
                 ks_tts_pcm emit, void* context, char* error, size_t capacity) {
    if (!emit) {
        report(error, capacity, "Missing speech callback");
        return -1;
    }
    return speak(s, text, language, speaker, 0, {}, {}, [&](auto samples, auto) {
        return emit(context, samples.data(), samples.size());
    }, error, capacity);
}

int ks_tts_speak_clone(ks_tts* s, const char* text, const char* language,
                       const float* reference, size_t referenceFrames, const char* transcript,
                       ks_tts_pcm emit, void* context, char* error, size_t capacity) {
    if (!s || !s->clone || !emit || !reference) {
        report(error, capacity, "Expected 1 to 30 seconds of reference speech for Qwen3-TTS Base");
        return -1;
    }
    std::span<const float> samples(reference, referenceFrames);
    auto referenceText = std::string_view(transcript ? transcript : "");
    if (!validReference(samples, referenceText, error, capacity)) return -1;
    return speak(s, text, language, nullptr, 0, samples, referenceText, [&](auto pcm, auto) {
        return emit(context, pcm.data(), pcm.size());
    }, error, capacity);
}

void ks_tts_arm_request(ks_tts* s) {
    if (s) s->cancelled = false;
}

int ks_tts_speak_reader(ks_tts* s, const char* text, const char* language, const char* speaker,
                        uint32_t paragraph, int expandedStandaloneLetters, const float* reference,
                        size_t referenceFrames, const char* transcript, ks_tts_paragraph_pcm emit,
                        void* context, char* error, size_t capacity) {
    if (!emit || (!reference && referenceFrames)) {
        report(error, capacity, "Invalid reader request");
        return -1;
    }
    const auto samples = reference ? std::span(reference, referenceFrames) : std::span<const float>{};
    const auto referenceText = std::string_view(transcript ? transcript : "");
    if (reference && !validReference(samples, referenceText, error, capacity)) return -1;
    return speak(s, text, language, speaker, paragraph, samples, referenceText, [&](auto pcm, auto start) {
        return emit(context, paragraph, start, pcm.data(), pcm.size());
    }, error, capacity, true, expandedStandaloneLetters != 0);
}

int ks_tts_speak_paragraph(ks_tts* s, const char* text, const char* language, const char* speaker,
                           uint32_t paragraph, ks_tts_paragraph_pcm emit, void* context, char* error, size_t capacity) {
    if (!paragraph || !emit) {
        report(error, capacity, "Missing paragraph ID or speech callback");
        return -1;
    }
    return speak(s, text, language, speaker, paragraph, {}, {}, [&](auto samples, auto start) {
        return emit(context, paragraph, start, samples.data(), samples.size());
    }, error, capacity);
}

ks_tts_context_info ks_tts_get_context_info(const ks_tts* s) {
    return s ? ks_tts_context_info{s->continuation.position, s->continuation.resets, sessionContext}
             : ks_tts_context_info{};
}

void ks_tts_reset_context(ks_tts* s) {
    if (!s) return;
    auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
    s->continuation = {};
    s->preceding = 0;
    if (auto& model = s->model) {
        // Reuse the vector allocation to keep the reset allocation-free.
        for (auto& kv : model->talker) kv = {};
        model->freeBuffers.clear();
        model->cached = 0;
    }
}

void ks_tts_cancel(ks_tts* session) {
    if (session) session->cancelled = true;
}

void ks_tts_close(ks_tts* session) {
    auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
    delete session;
}
