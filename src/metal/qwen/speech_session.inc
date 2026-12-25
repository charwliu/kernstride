// Compiled alongside the private TTS implementation for in-process clients.
#include "kernstride/tts.h"
#include "speech_layout.hpp"
#include <cstdio>

struct ks_tts {
    std::filesystem::path root;
    engine::json::Value config;
    engine::QwenTokenizer tokenizer;
    std::unique_ptr<engine::gpu::TTS> model;
    ks_tts_precision precision;
    std::atomic_bool cancelled{false};

    void load() {
        bool packed = precision == KS_TTS_INT8 && std::filesystem::exists(root / engine::gpu::speech_int8_file);
        auto next = std::make_unique<engine::gpu::TTS>(root, packed ? engine::gpu::speech_int8_file : "model.safetensors");
        using Layout = engine::gpu::SpeechLayout<std::runtime_error>;
        if (packed) next->validatePacked();
        else Layout{next->model}.talker();
        Layout{next->codec}.decoder();
        next->int8 = precision == KS_TTS_INT8;
        model = std::move(next);
    }
};

namespace {
void report(char* error, size_t capacity, const char* message) {
    if (error && capacity) std::snprintf(error, capacity, "%s", message);
}
}

ks_tts* ks_tts_open(const char* checkpoint, ks_tts_precision precision, char* error, size_t capacity) {
    using namespace engine;
    try {
        auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        gpu::ensure(checkpoint && *checkpoint, "Missing checkpoint path");
        gpu::ensure(precision == KS_TTS_INT8 || precision == KS_TTS_BF16, "Unsupported precision");
        std::filesystem::path root(checkpoint);
        auto config = read_json_file(root / "config.json");
        gpu::ensure(config && config->at("tts_model_type").string() == "custom_voice" &&
                    config->at("tts_model_size").string() == "1b7", "Expected Qwen3-TTS 1.7B CustomVoice");
        auto tokenizer = QwenTokenizer::load_qwen3_vl(root);
        gpu::ensure(bool(tokenizer), "Invalid speech tokenizer vocabulary");
        std::unique_ptr<ks_tts> session(new ks_tts{root, std::move(*config), std::move(*tokenizer), nullptr, precision});
        session->load();
        return session.release();
    } catch (const std::exception& e) {
        report(error, capacity, e.what());
    } catch (...) {
        report(error, capacity, "Could not open Qwen3-TTS");
    }
    return nullptr;
}

int ks_tts_speak(ks_tts* s, const char* text, const char* language, const char* speaker,
                 ks_tts_pcm emit, void* context, char* error, size_t capacity) {
    using namespace engine::gpu;
    if (!s || !text || !*text || std::strlen(text) > 4096 || !language || !speaker || !emit) {
        report(error, capacity, "Invalid speech request");
        return -1;
    }
    s->cancelled = false;
    try {
        auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        auto& talker = s->config.at("talker_config");
        auto lang = talker.at("codec_language_id").at(language).u64();
        auto voice = talker.at("spk_id").at(speaker).u64();
        ensure(lang < speech_talker_vocab_size && voice < speech_talker_vocab_size, "Invalid voice or language");
        if (!s->model) s->load();
        auto& m = *s->model;
        m.random.seed(42);
        try {
            generate(m, s->tokenizer, text, lang, std::string_view(language) == "chinese", voice, {}, {}, [&](auto samples) {
                if (!s->cancelled && emit(context, samples.data(), samples.size())) s->cancelled = true;
            }, &s->cancelled);
            m.talker = Cache(speech_talker.layers);
            m.predictor = Cache(speech_predictor.layers);
            m.freeBuffers.clear();
            m.cached = 0;
        } catch (...) {
            m.commands = nullptr;
            m.pool.reset();
            s->model.reset();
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

void ks_tts_cancel(ks_tts* session) {
    if (session) session->cancelled = true;
}

void ks_tts_close(ks_tts* session) {
    auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
    delete session;
}
