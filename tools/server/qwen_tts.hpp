#pragma once
#include <charconv>
#include <future>
#include <set>
#include "../../src/metal/qwen/speech.hpp"
#include "qwen_tts_tensors.hpp"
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
            return (id.is_int64() && id.as_int64() >= 0 && id.as_int64() < engine::gpu::speech_talker_vocab_size) ||
                   (id.is_uint64() && id.as_uint64() < engine::gpu::speech_talker_vocab_size);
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

// A Qwen3-TTS snapshot has two independently versioned safetensors bundles.
// Bind both (including symlink targets) before reporting synthesis capabilities.
struct QwenSpeech {
    // The admission mutex protects residency, media_busy and the retry queue together.
    static inline const QwenSpeech* resident = nullptr;
    mutable Child worker;
    // Only the active speech task advances this counter. A new process starts at zero.
    mutable uint64_t completed_generations = 0;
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

    static O config_object(const P& path) {
        const auto data = read(path);
        boost::system::error_code ec;
        auto value = j::parse(data, ec);
        // Reject duplicate keys before using the mapping selected by Boost.JSON.
        check(!ec && value.is_object() && engine::json::parse(data), "invalid Qwen3-TTS " + path.filename().string());
        return std::move(value.as_object());
    }

    static void require_value(const O& config, const char* key, const V& expected) {
        check(get(config, key) == expected, "unsupported Qwen3-TTS "s + key);
    }

    static const O& section(const O& config, const char* key) {
        const auto* value = config.if_contains(key);
        check(value && value->is_object(), "invalid Qwen3-TTS "s + key);
        return value->as_object();
    }

    static void check_tokenizer(const P& root) {
        const auto cfg = config_object(root / "tokenizer_config.json");
        require_value(cfg, "tokenizer_class", "Qwen2Tokenizer");
        require_value(cfg, "add_bos_token", false);
        require_value(cfg, "add_prefix_space", false);
        require_value(cfg, "split_special_tokens", false);
        require_value(cfg, "eos_token", "<|im_end|>");
        require_value(cfg, "pad_token", "<|endoftext|>");
        const auto& added = section(cfg, "added_tokens_decoder");
        // Added tokens must not shadow the two ordinary pieces of the prompt.
        std::set<S> contents{"assistant", "\n"};
        for (const auto& [key, token] : added) {
            unsigned id = 0;
            const auto [end, error] = std::from_chars(key.data(), key.data() + key.size(), id);
            check(error == std::errc{} && end == key.data() + key.size() && key == std::to_string(id) &&
                      id >= 151643 && id < engine::gpu::speech_text_vocab_size && token.is_object(),
                  "invalid Qwen3-TTS added_tokens_decoder entry");
            const auto content = get(token.as_object(), "content");
            check(content.is_string() && !content.as_string().empty() && contents.emplace(str(content)).second,
                  "invalid Qwen3-TTS added token content");
        }
        auto special = [&](unsigned id, const char* text) {
            const auto key = std::to_string(id);
            const auto& token = section(added, key.c_str());
            check(get(token, "content") == text && get(token, "special") == true &&
                      get(token, "lstrip") == false && get(token, "rstrip") == false &&
                      get(token, "normalized") == false && get(token, "single_word") == false,
                  "invalid Qwen3-TTS special token " + key);
        };
        special(151643, "<|endoftext|>");
        special(engine::gpu::speech_im_start, "<|im_start|>");
        special(engine::gpu::speech_im_end, "<|im_end|>");
        special(engine::gpu::speech_tts_pad, "<tts_pad>");
        special(engine::gpu::speech_tts_bos, "<tts_text_bos>");
        special(engine::gpu::speech_tts_eos, "<tts_text_eod>");

        const auto tokenizer = engine::QwenTokenizer::load_qwen3_vl(root);
        check(bool(tokenizer), "invalid Qwen3-TTS vocabulary");
        const auto prompt = tokenizer->encode("assistant\n");
        check(prompt && *prompt == std::vector<uint32_t>{engine::gpu::speech_assistant, engine::gpu::speech_newline},
              "invalid Qwen3-TTS assistant or newline vocabulary mapping");
    }

    static void require_rates(const O& cfg, const char* key, std::span<const unsigned> expected) {
        const auto* value = cfg.if_contains(key);
        check(value && value->is_array() &&
                  std::ranges::equal(value->as_array(), expected, [](const V& v, unsigned n) { return v == n; }),
              "unsupported Qwen3-TTS "s + key);
    }

    static void check_transformer(const O& cfg, const engine::gpu::SpeechTransformer& spec,
                                  const char* activation) {
        require_value(cfg, "hidden_act", activation);
        require_value(cfg, "attention_bias", false);
        require_value(cfg, "hidden_size", spec.hidden);
        require_value(cfg, "intermediate_size", spec.intermediate);
        require_value(cfg, "num_hidden_layers", spec.layers);
        require_value(cfg, "num_attention_heads", spec.heads);
        require_value(cfg, "num_key_value_heads", spec.kv_heads);
        require_value(cfg, "head_dim", spec.head_dim);
        // The official encoder serializes its RoPE base as 10000.0.
        const auto theta = get(cfg, "rope_theta");
        check(theta == spec.rope_theta || (theta.is_double() && theta.as_double() == spec.rope_theta),
              "unsupported Qwen3-TTS rope_theta");
    }

    static bool is_base(const O& config) {
        const auto type = get(config, "tts_model_type");
        check(type == "base" || type == "custom_voice", "unsupported Qwen3-TTS tts_model_type");
        return type == "base";
    }

    static const O& talker_config(const O& config) {
        const auto& cfg = section(config, "talker_config");
        require_value(config, "architectures", A{"Qwen3TTSForConditionalGeneration"});
        require_value(config, "tokenizer_type", "qwen3_tts_tokenizer_12hz");
        require_value(cfg, "model_type", "qwen3_tts_talker");
        require_value(config, "im_end_token_id", engine::gpu::speech_im_end);
        require_value(config, "im_start_token_id", engine::gpu::speech_im_start);
        require_value(config, "assistant_token_id", engine::gpu::speech_assistant);
        require_value(config, "tts_pad_token_id", engine::gpu::speech_tts_pad);
        require_value(config, "tts_bos_token_id", engine::gpu::speech_tts_bos);
        require_value(config, "tts_eos_token_id", engine::gpu::speech_tts_eos);
        check_transformer(cfg, engine::gpu::speech_talker, "silu");
        require_value(cfg, "text_vocab_size", engine::gpu::speech_text_vocab_size);
        require_value(cfg, "text_hidden_size", engine::gpu::speech_talker.hidden);
        require_value(cfg, "vocab_size", engine::gpu::speech_talker_vocab_size);
        require_value(cfg, "codec_pad_id", engine::gpu::speech_codec_pad);
        require_value(cfg, "codec_bos_id", engine::gpu::speech_codec_bos);
        require_value(cfg, "codec_eos_token_id", engine::gpu::speech_codec_eos);
        require_value(cfg, "codec_think_id", engine::gpu::speech_codec_think);
        require_value(cfg, "codec_think_bos_id", engine::gpu::speech_codec_think_bos);
        require_value(cfg, "codec_think_eos_id", engine::gpu::speech_codec_think_eos);
        require_value(cfg, "num_code_groups", engine::gpu::speech_code_groups);
        const auto& predictor = section(cfg, "code_predictor_config");
        require_value(predictor, "model_type", "qwen3_tts_talker_code_predictor");
        check_transformer(predictor, engine::gpu::speech_predictor, "silu");
        require_value(predictor, "vocab_size", engine::gpu::speech_codebook_size);
        check(get(predictor, "num_code_groups") == engine::gpu::speech_code_groups,
              "unsupported Qwen3-TTS code_predictor_config.num_code_groups");
        return cfg;
    }

    static void check_codec(const O& cfg) {
        require_value(cfg, "architectures", A{"Qwen3TTSTokenizerV2Model"});
        require_value(cfg, "model_type", "qwen3_tts_tokenizer_12hz");
        require_value(cfg, "input_sample_rate", engine::gpu::speech_sample_rate);
        require_value(cfg, "output_sample_rate", engine::gpu::speech_sample_rate);
        require_value(cfg, "encode_downsample_rate", engine::gpu::speech_samples_per_frame);
        require_value(cfg, "decode_upsample_rate", engine::gpu::speech_samples_per_frame);
        // The encoder declares 32 quantizers but only 16 are used for speech.
        require_value(cfg, "encoder_valid_num_quantizers", engine::gpu::speech_code_groups);
        const auto& encoder = section(cfg, "encoder_config");
        const auto& decoder = section(cfg, "decoder_config");
        require_value(encoder, "sampling_rate", engine::gpu::speech_sample_rate);
        require_value(encoder, "codebook_size", engine::gpu::speech_codebook_size);
        require_value(decoder, "codebook_size", engine::gpu::speech_codebook_size);
        require_value(encoder, "num_quantizers", engine::gpu::speech_encoder_quantizers);
        require_value(decoder, "num_quantizers", engine::gpu::speech_code_groups);
        require_value(encoder, "num_semantic_quantizers", engine::gpu::speech_semantic_quantizers);
        require_value(decoder, "num_semantic_quantizers", engine::gpu::speech_semantic_quantizers);
        require_rates(encoder, "upsampling_ratios", engine::gpu::speech_encoder_ratios);
        require_rates(decoder, "upsampling_ratios", engine::gpu::speech_decoder_ratios);
        require_rates(decoder, "upsample_rates", engine::gpu::speech_decoder_rates);
        check_transformer(encoder, engine::gpu::speech_encoder, "gelu");
        check_transformer(decoder, engine::gpu::speech_decoder, "silu");
    }

    QwenSpeech(P model, const O& config, S binary) :
        root(fs::canonical(model)), codec(root / "speech_tokenizer"), executable(std::move(binary)),
        mainFiles(inventory(root)), codecFiles(inventory(codec)), base(is_base(config)),
        options(talker_config(config), base) {
        require_value(config, "model_type", "qwen3_tts");
        require_value(config, "tts_model_size", "1b7");
        if (base) {
            const auto& speaker = section(config, "speaker_encoder_config");
            require_value(speaker, "enc_dim", engine::gpu::speech_talker.hidden);
            require_value(speaker, "sample_rate", engine::gpu::speech_sample_rate);
        }
        for (auto name : {"model.safetensors", "vocab.json", "merges.txt", "tokenizer_config.json", "config.json"}) {
            check(mainFiles.contains(name), "missing Qwen3-TTS file: "s + name);
        }
        check(codecFiles.contains("model.safetensors") && codecFiles.contains("config.json"),
              "missing speech tokenizer");
        check_codec(config_object(codec / "config.json"));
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
        check_tokenizer(root);
        auto main = inspect(root, mainFiles, engine::DType::bf16);
        SpeechTensors{main}.talker();
        if (base) SpeechTensors{main}.speaker();
        auto tokenizer = inspect(codec, codecFiles, engine::DType::f32);
        SpeechTensors{tokenizer}.encoder();
        SpeechTensors{tokenizer}.decoder();
        check(main.tensors.size() == (base ? 480 : 404) && tokenizer.tensors.size() == 496,
              "unexpected Qwen3-TTS tensors");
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
        check(config_object(root / "config.json") == config, "Qwen3-TTS config changed", 409);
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
                           {"sample_rate", engine::gpu::speech_sample_rate},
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
