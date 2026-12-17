#pragma once
#include <future>
#include "kernstride/container.hpp"
#include "speech_text.hpp"

namespace embedded {
using namespace ks;

// The worker indexes both tables by the exact keys in the snapshot.
struct QwenSpeechOptions {
    std::map<S, S> languages;
    std::map<S, S> voice_names;
    A voices;

    static S lowercase(S name) {
        for (auto& c : name) {
            if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
        }
        return name;
    }

    QwenSpeechOptions(const O& talker, bool base) {
        auto valid_id = [](const V& id) {
            return (id.is_int64() && id.as_int64() >= 0 && id.as_int64() < 3072) ||
                   (id.is_uint64() && id.as_uint64() < 3072);
        };
        static const std::map<S, S> supported{{"zh", "chinese"},
                                              {"en", "english"},
                                              {"ja", "japanese"},
                                              {"ko", "korean"},
                                              {"fr", "french"},
                                              {"de", "german"},
                                              {"es", "spanish"},
                                              {"pt", "portuguese"},
                                              {"it", "italian"},
                                              {"ru", "russian"}};
        const auto* codes = talker.if_contains("codec_language_id");
        check(codes && codes->is_object(), "missing Qwen3-TTS languages");
        for (const auto& [name, id] : codes->as_object()) {
            check(valid_id(id), "invalid language id");
        }
        for (const auto& [code, name] : supported) {
            if (codes->as_object().contains(name)) languages.emplace(code, name);
        }
        check(!languages.empty(), "no supported Qwen3-TTS languages");
        if (base) return;
        const auto* speakers = talker.if_contains("spk_id");
        check(speakers && speakers->is_object() && !speakers->as_object().empty(), "missing Qwen3-TTS voices");
        for (const auto& [name, id] : speakers->as_object()) {
            check(valid_id(id), "invalid speaker id");
            check(name.size() <= 256 && valid_speech_text(name), "invalid Qwen3-TTS voice");
            auto key = lowercase(S(name));
            check(key != "clone", "reserved Qwen3-TTS voice");
            check(voice_names.emplace(key, name).second, "ambiguous Qwen3-TTS voice");
            voices.emplace_back(name);
        }
    }

    const S& language(std::string_view locale) const {
        auto it = languages.find(lowercase(S(locale.substr(0, locale.find('-')))));
        check(it != languages.end(), "language");
        return it->second;
    }

    const S& voice(const S& requested) const {
        const auto it = voice_names.find(requested.empty() ? "vivian" : lowercase(requested));
        check(it != voice_names.end(), "voice");
        return it->second;
    }
};

// CustomVoice and Base share the same 1.7B Talker and Code Predictor.
// Shapes use Safetensors order (output rows, input columns for dense weights).
inline void validate_talker(const engine::Container& main) {
    auto expect = [&](const S& name, std::initializer_list<uint64_t> shape) {
        const auto it = main.tensors.find(name);
        if (it == main.tensors.end() || !std::ranges::equal(it->second.shape, shape)) {
            throw Error("missing or invalid Qwen3-TTS tensor: " + name);
        }
    };
    auto transformer = [&](const S& prefix, unsigned layers, uint64_t width) {
        expect(prefix + ".norm.weight", {width});
        for (unsigned i = 0; i < layers; ++i) {
            const auto layer = prefix + ".layers." + std::to_string(i) + ".";
            expect(layer + "input_layernorm.weight", {width});
            expect(layer + "post_attention_layernorm.weight", {width});
            expect(layer + "self_attn.q_norm.weight", {128});
            expect(layer + "self_attn.k_norm.weight", {128});
            expect(layer + "self_attn.q_proj.weight", {2048, width});
            expect(layer + "self_attn.k_proj.weight", {1024, width});
            expect(layer + "self_attn.v_proj.weight", {1024, width});
            expect(layer + "self_attn.o_proj.weight", {width, 2048});
            expect(layer + "mlp.gate_proj.weight", {3 * width, width});
            expect(layer + "mlp.up_proj.weight", {3 * width, width});
            expect(layer + "mlp.down_proj.weight", {width, 3 * width});
        }
    };
    transformer("talker.model", 28, 2048);
    transformer("talker.code_predictor.model", 5, 1024);
    expect("talker.model.text_embedding.weight", {151936, 2048});
    expect("talker.model.codec_embedding.weight", {3072, 2048});
    expect("talker.codec_head.weight", {3072, 2048});
    for (const S prefix : {"talker.text_projection.linear_fc1", "talker.text_projection.linear_fc2"}) {
        expect(prefix + ".weight", {2048, 2048});
        expect(prefix + ".bias", {2048});
    }
    expect("talker.code_predictor.small_to_mtp_projection.weight", {1024, 2048});
    expect("talker.code_predictor.small_to_mtp_projection.bias", {1024});
    for (unsigned i = 0; i < 15; ++i) {
        const auto suffix = std::to_string(i) + ".weight";
        expect("talker.code_predictor.lm_head." + suffix, {2048, 1024});
        expect("talker.code_predictor.model.codec_embedding." + suffix, {2048, 2048});
    }
}

// A Qwen3-TTS snapshot has two independently versioned safetensors bundles.
// Bind both (including symlink targets) before reporting synthesis capabilities.
struct QwenSpeech {
    // The admission mutex protects residency, media_busy and the retry queue together.
    static inline const QwenSpeech* resident = nullptr;
    mutable Child worker;
    // Caller holds runtime.mutex and has confirmed that the worker exited.
    static void release_reservation() {
        resident = nullptr;
        {
            SharedMemory::Lease ledger(shared_memory, 0);
            shared_memory.data->workers[9] = {};
        }
        runtime.queue.released();
        runtime.changed.notify_all();
    }
    // Caller holds runtime.mutex. Only idle workers can be replaced.
    static void evict(std::unique_lock<std::mutex>& lock, std::optional<AdmissionQueue::Ticket> ticket = {}) {
        if (resident) {
            // The last model reference can disappear while waiting. Detach the
            // transport under the mutex and keep the slot charged until exit.
            Child retiring;
            retiring.fd = std::exchange(resident->worker.fd, -1);
            retiring.pid = std::exchange(resident->worker.pid, -1);
            resident->worker.pending.clear();
            resident = nullptr;
            runtime.media_busy[1] = true;
            if (ticket) {
                (*ticket)->reclaiming = true;
            }
            runtime.changed.notify_all();
            lock.unlock();
            retiring.close();
            lock.lock();
            if (ticket) {
                (*ticket)->reclaiming = false;
            }
            runtime.media_busy[1] = false;
            release_reservation();
        }
    }
    ~QwenSpeech() {
        std::unique_lock admission(runtime.mutex);
        if (resident == this) {
            evict(admission);
        }
    }
    P root, codec;
    S executable;
    Files mainFiles, codecFiles;
    S identity;
    bool base;
    QwenSpeechOptions options;
    uint64_t deviceBytes = 0;

    static const O& talker_config(const O& config) {
        const auto* talker = config.if_contains("talker_config");
        check(talker && talker->is_object(), "missing Qwen3-TTS talker configuration");
        check(get(talker->as_object(), "hidden_size") == 2048, "unsupported Qwen3-TTS hidden size");
        return talker->as_object();
    }

    QwenSpeech(P model, const O& config, S binary) :
        root(fs::canonical(model)), codec(root / "speech_tokenizer"), executable(std::move(binary)),
        mainFiles(inventory(root)), codecFiles(inventory(codec)), base(field(config, "tts_model_type") == "base"),
        options(talker_config(config), base) {
        check(field(config, "model_type") == "qwen3_tts" && field(config, "tts_model_size") == "1b7" &&
                  (base || field(config, "tts_model_type") == "custom_voice"),
              "expected Qwen3-TTS 12Hz 1.7B Base or CustomVoice");
        for (auto name : {"model.safetensors", "vocab.json", "merges.txt", "tokenizer_config.json", "config.json"}) {
            check(mainFiles.contains(name), "missing Qwen3-TTS file: "s + name);
        }
        check(codecFiles.contains("model.safetensors") && codecFiles.contains("config.json"),
              "missing speech tokenizer");
        const auto cfg = object(codec / "config.json");
        check(field(cfg, "model_type") == "qwen3_tts_tokenizer_12hz" && get(cfg, "output_sample_rate") == 24000,
              "expected Qwen3-TTS 12Hz tokenizer");
        auto inspect = [](const P& directory, const Files& files, engine::DType dtype) {
            for (const auto& [name, _] : files) {
                check(!name.ends_with(".safetensors") || name == "model.safetensors",
                      "expected one weight file per component");
            }
            auto weights = engine::read_safetensors(directory / "model.safetensors");
            check(bool(weights), "invalid Qwen3-TTS weights");
            for (const auto& [name, tensor] : weights->tensors) {
                check(tensor.dtype == dtype, "invalid Qwen3-TTS precision");
            }
            return std::move(*weights);
        };
        check(bool(engine::QwenTokenizer::load_qwen3_vl(root)), "invalid Qwen3-TTS vocabulary");
        auto main = inspect(root, mainFiles, engine::DType::bf16);
        validate_talker(main);
        auto tokenizer = inspect(codec, codecFiles, engine::DType::f32);
        auto count = [](const auto& weights, S prefix) {
            return std::ranges::count_if(weights.tensors,
                                         [&](const auto& entry) { return entry.first.starts_with(prefix); });
        };
        check(count(main, "talker.") == 404 && count(main, "speaker_encoder.") == (base ? 76 : 0) &&
                  (!base || main.tensors.contains("speaker_encoder.fc.weight")) &&
                  count(tokenizer, "decoder.") == 271 && count(tokenizer, "encoder.") == 225,
              "incomplete Qwen3-TTS talker, speaker encoder or codec");
        // Match TTS::weight expansion and page rounding. The audio allocator
        // retains up to 512 MiB. Reserve room for growing K/V and live tiles.
        const uint64_t page = getpagesize();
        for (auto& [key, t] : main.tensors) {
            auto bytes = t.bytes * (t.shape.size() == 2 ? 1 : 2);
            deviceBytes += (bytes + page - 1) / page * page;
            if (key.starts_with("talker.model.layers.") && key.ends_with("self_attn.k_proj.weight")) {
                deviceBytes += 2 * 2 * 8704 * t.shape[1] * sizeof(float);
            }
        }
        for (auto& [key, t] : tokenizer.tensors) {
            if (base || key.starts_with("decoder.")) {
                deviceBytes += (t.bytes + page - 1) / page * page;
            }
        }
        deviceBytes += (512ULL + 256ULL) << 20;
        // Hash the two independent bundles concurrently, preserving manifest order.
        auto codecSeal = std::async(std::launch::async, [this] { return seal(codec, codecFiles); });
        auto mainSeal = seal(root, mainFiles);
        identity = sha(serialize(A{std::move(mainSeal), codecSeal.get()}));
        check(object(root / "config.json") == config, "Qwen3-TTS config changed", 409);
        verify();
    }
    void verify() const {
        check(inventory(root) == mainFiles && inventory(codec) == codecFiles, "Qwen3-TTS snapshot changed", 409);
    }
    S descriptor() const {
        return serialize(O{{"architecture", "Qwen3-TTS"},
                           {"backend", "metal-tensor"},
                           {"identity", identity},
                           {"variant", base ? "base" : "custom_voice"},
                           {"sample_rate", 24000},
                           {"tasks", A{"speech.synthesize"}},
                           {"inputs", base ? A{"text", "audio"} : A{"text"}},
                           {"outputs", A{"pcm_s16le", "wav"}},
                           {"voices", options.voices},
                           {"clone_modes", base ? A{"x-vector", "icl", "icl-auto"} : A{}},
                           {"device_reservation_bytes", deviceBytes},
                           {"max_text_bytes", 8192}});
    }
};
} // namespace embedded
