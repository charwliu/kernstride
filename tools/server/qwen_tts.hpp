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
            using namespace engine::gpu;
            if (!id.is_uint64() && !(id.is_int64() && id.as_int64() >= 0)) return false;
            const auto n = id.to_number<uint64_t>();
            return n < speech_talker_vocab_size && n != speech_codec_pad && n != speech_codec_bos &&
                   n != speech_codec_eos && n != speech_codec_think && n != speech_codec_nothink &&
                   n != speech_codec_think_bos && n != speech_codec_think_eos;
        };
        const auto* codes = talker.if_contains("codec_language_id");
        check(codes && codes->is_object(), "missing Qwen3-TTS languages");
        // Language and speaker IDs index the same Talker embedding table.
        std::set<unsigned> assigned;
        for (const auto& [name, id] : codes->as_object()) {
            check(valid_speech_text(name) && valid_id(id) && assigned.insert(id.to_number<unsigned>()).second,
                  "invalid language id");
        }
        for (const auto& [code, name] : ks_speech_languages) {
            if (codes->as_object().contains(name)) languages.emplace(code, name);
        }
        check(!languages.empty(), "no supported Qwen3-TTS languages");
        if (base) return;
        const auto* speakers = talker.if_contains("spk_id");
        check(speakers && speakers->is_object() && !speakers->as_object().empty(), "missing Qwen3-TTS voices");
        for (const auto& [name, id] : speakers->as_object()) {
            check(valid_id(id) && assigned.insert(id.to_number<unsigned>()).second, "invalid speaker id");
            check(name.size() <= 256 && valid_speech_text(name), "invalid Qwen3-TTS voice");
            auto key = lowercase(S(name));
            check(key != "clone", "reserved Qwen3-TTS voice");
            check(voice_names.emplace(key, name).second, "ambiguous Qwen3-TTS voice");
            voices.emplace_back(name);
        }
        // A snapshot may expose only a subset of the original voices.
        if (const auto* dialects = talker.if_contains("spk_is_dialect")) {
            check(dialects->is_object(), "invalid spk_is_dialect");
            std::set<S> seen;
            for (const auto& [name, dialect] : dialects->as_object()) {
                auto key = lowercase(S(name));
                if (!voice_names.contains(key)) continue;
                check(seen.insert(key).second, "ambiguous spk_is_dialect");
                if (dialect == false) continue;
                check(dialect.is_string(), "invalid spk_is_dialect");
                const auto target = str(dialect);
                check(codes->as_object().contains(target) &&
                          std::ranges::none_of(languages, [&](const auto& entry) { return entry.second == target; }),
                      "invalid spk_is_dialect");
            }
        }
    }

    const S& language(std::string_view locale) const {
        check(ks_speech_locale(locale.data(), locale.size()), "language");
        auto it = languages.find(lowercase(S(locale.substr(0, locale.find_first_of("-_")))));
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
    static void release_reservation(const SharedMemory::Lease&) {
        resident = nullptr;
        shared_memory.data->workers[9] = {};
        runtime.queue.released();
        runtime.changed.notify_all();
    }
    // Caller holds runtime.mutex. Only idle workers can be replaced.
    static void evict(std::unique_lock<std::timed_mutex>& lock, std::optional<AdmissionQueue::Ticket> ticket = {}) {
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
            std::optional<SharedMemory::Lease> ledger;
            runtime.cleanup_ledger(lock, ledger);
            if (ticket) {
                (*ticket)->reclaiming = false;
            }
            release_reservation(*ledger);
            runtime.media_busy[1] = false;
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
    bool base, packed;
    QwenSpeechOptions options;
    uint64_t deviceBytes = 0;

    static O config_object(const P& path) {
        const auto data = read(path);
        boost::system::error_code ec;
        auto value = j::parse(data, ec, {}, {.numbers = j::number_precision::precise});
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

    static void require_number(const O& cfg, const char* key, double expected) {
        const auto* value = cfg.if_contains(key);
        check(value && value->is_number() && value->to_number<double>() == expected, "unsupported Qwen3-TTS "s + key);
    }

    static void check_precision(const O& cfg, const char* expected) {
        for (auto key : {"dtype", "torch_dtype"}) {
            if (!get(cfg, key).is_null()) require_value(cfg, key, expected);
        }
    }

    static void check_generation(const O& cfg) {
        // Omitted sampling options inherit the native worker's fixed defaults.
        using namespace engine::gpu;
        for (const auto& [key, value] : cfg) {
            if (key == "transformers_version" || key == "_from_model_config") continue;
            bool valid = false;
            if (key == "do_sample" || key == "subtalker_dosample") valid = value == true;
            else if (key == "top_k" || key == "subtalker_top_k") valid = value == speech_top_k;
            else if (key == "top_p" || key == "subtalker_top_p") valid = value.is_number() && value.to_number<double>() == 1;
            else if (key == "temperature" || key == "subtalker_temperature") valid = value == speech_temperature;
            else if (key == "repetition_penalty") valid = value == speech_repetition_penalty;
            else if (key == "max_new_tokens") valid = value == speech_step_limit;
            else if (key == "min_new_tokens") {
                valid = (value.is_int64() && value.as_int64() >= 0 && value.as_int64() <= speech_min_frames) ||
                        (value.is_uint64() && value.as_uint64() <= speech_min_frames);
            } else if (key == "num_beams" || key == "num_beam_groups" || key == "num_return_sequences") valid = value == 1;
            else if (key == "no_repeat_ngram_size") valid = value == 0;
            else if (key == "eos_token_id") valid = value == speech_codec_eos || value == A{speech_codec_eos};
            // The worker has no generic generation-options interpreter. Never silently
            // accept an unknown decoding constraint.
            check(valid, "unsupported Qwen3-TTS generation option "s + S(key));
        }
    }

    static void check_vocabulary_digest(const S& ranked) {
        check(sha(ranked) == "60a117084c8d00c323d318ca390e52dd455fafda25c730b974583abe39cfabad",
              "unsupported Qwen3-TTS vocabulary ranks");
    }

    static void check_merges(const P& root) {
        // The native tokenizer derives BPE ranks from vocab.json. Verify that the
        // explicit merge table defines the same ordered vocabulary.
        const auto vocab = config_object(root / "vocab.json");
        // All ByteLevel glyphs are present and unique after load_qwen3_vl.
        // Qwen ranks the 256 single-byte pieces in Unicode scalar order, which
        // UTF-8 preserves. Merges alone cannot detect swaps within this prefix.
        std::array<std::string_view, 256> alphabet{};
        for (const auto& [piece, value] : vocab) {
            const auto id = value.to_number<uint64_t>();
            if (id < alphabet.size()) alphabet[id] = piece;
        }
        check(std::ranges::is_sorted(alphabet), "invalid Qwen3-TTS byte alphabet");
        // Both native 1.7B snapshots use the same embedding row order. Hash
        // NUL-delimited ByteLevel glyphs in ID order, independent of JSON layout.
        S ranked;
        for (const auto piece : alphabet) {
            ranked.append(piece);
            ranked.push_back('\0');
        }
        std::ifstream input(root / "merges.txt");
        S line;
        size_t rank = alphabet.size();
        bool first = true;
        while (std::getline(input, line)) {
            if (line.ends_with('\r')) line.pop_back();
            if (std::exchange(first, false) && line == "#version: 0.2") continue;
            const auto split = line.find(' ');
            check(split != S::npos && split && split + 1 < line.size(), "invalid Qwen3-TTS merges.txt");
            const auto left = vocab.if_contains(line.substr(0, split));
            const auto right = vocab.if_contains(line.substr(split + 1));
            line.erase(split, 1);
            // load_qwen3_vl has already verified the integer IDs and alphabet.
            check(left && right && left->to_number<uint64_t>() < rank && right->to_number<uint64_t>() < rank &&
                      get(vocab, line) == rank, "inconsistent Qwen3-TTS merges.txt");
            ranked.append(line);
            ranked.push_back('\0');
            ++rank;
        }
        check(input.eof() && !input.bad() && rank == vocab.size(), "incomplete Qwen3-TTS merges.txt");
        check_vocabulary_digest(ranked);
    }

    static void check_compact_vocabulary(const P& root) {
        const auto vocab = config_object(root / "vocab.json");
        std::vector<std::string_view> pieces(vocab.size());
        for (const auto& [piece, value] : vocab) {
            check(value.is_int64() || value.is_uint64(), "invalid Qwen3-TTS vocabulary rank");
            const auto rank = value.to_number<uint64_t>();
            check(rank < pieces.size() && !piece.empty() && piece.find('\0') == std::string_view::npos && pieces[rank].empty(), "invalid Qwen3-TTS vocabulary rank");
            pieces[rank] = piece;
        }
        S ranked;
        for (const auto piece : pieces) {
            ranked.append(piece);
            ranked.push_back('\0');
        }
        check_vocabulary_digest(ranked);
    }

    static void check_preprocessor(const P& path, bool audio) {
        const auto cfg = config_object(path);
        if (audio) {
            if (cfg.contains("feature_extractor_type")) require_value(cfg, "feature_extractor_type", "EncodecFeatureExtractor");
            if (cfg.contains("sampling_rate")) require_value(cfg, "sampling_rate", engine::gpu::speech_sample_rate);
            if (cfg.contains("feature_size")) require_value(cfg, "feature_size", 1);
        } else if (cfg.contains("processor_class")) {
            require_value(cfg, "processor_class", "Qwen3TTSProcessor");
        }
    }

    static void check_tokenizer_config(const P& root) {
        const auto cfg = config_object(root / "tokenizer_config.json");
        require_value(cfg, "tokenizer_class", "Qwen2Tokenizer");
        require_value(cfg, "add_bos_token", false);
        require_value(cfg, "add_prefix_space", false);
        require_value(cfg, "split_special_tokens", false);
        require_value(cfg, "eos_token", "<|im_end|>");
        require_value(cfg, "pad_token", "<|endoftext|>");
        for (auto key : {"bos_token", "unk_token"}) {
            check(get(cfg, key).is_null(), "unsupported Qwen3-TTS "s + key);
        }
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

        special(151674, "<tts_text_bos_single>");
        // Optional multimodal aliases must agree with their registered tokens.
        const auto* aliases = cfg.if_contains("extra_special_tokens");
        check(!aliases || aliases->is_object(), "invalid extra_special_tokens");
        auto alias = [&](const char* name, unsigned id, const char* text) {
            if (cfg.contains(name)) require_value(cfg, name, text);
            if (aliases && aliases->as_object().contains(name)) require_value(aliases->as_object(), name, text);
            if (cfg.contains(name) || (aliases && aliases->as_object().contains(name))) special(id, text);
        };
        alias("audio_bos_token", 151669, "<|audio_start|>");
        alias("audio_eos_token", 151670, "<|audio_end|>");
        alias("audio_token", 151675, "<|audio_pad|>");
        alias("vision_bos_token", 151652, "<|vision_start|>");
        alias("vision_eos_token", 151653, "<|vision_end|>");
        alias("image_token", 151655, "<|image_pad|>");
        alias("video_token", 151656, "<|video_pad|>");
        const auto* extra = cfg.if_contains("additional_special_tokens");
        check(extra && extra->is_array(), "invalid additional_special_tokens");
        std::set<S> listed;
        for (const auto& name : extra->as_array()) {
            check(name.is_string() && listed.insert(str(name)).second, "invalid additional_special_tokens");
        }
        for (const auto& [_, entry] : added) {
            const auto& token = entry.as_object();
            const auto name = field(token, "content");
            const auto flag = get(token, "special");
            check(flag.is_bool(), "invalid added token special flag");
            if (listed.erase(name)) {
                check(flag.as_bool(), "invalid additional_special_tokens");
            } else if (flag.as_bool()) {
                check(name == "<|endoftext|>" || name == "<tts_text_eod>", "incomplete additional_special_tokens");
            }
        }
        check(listed.empty(), "unknown additional_special_tokens");
    }

    static void check_tokenizer(const P& root, bool compact) {
        if (!compact || fs::exists(root / "tokenizer_config.json")) check_tokenizer_config(root);
        const auto tokenizer = engine::QwenTokenizer::load_qwen3_vl(root);
        check(bool(tokenizer), "invalid Qwen3-TTS vocabulary");
        const auto prompt = tokenizer->encode("assistant\n");
        check(prompt && *prompt == std::vector<uint32_t>{engine::gpu::speech_assistant, engine::gpu::speech_newline},
              "invalid Qwen3-TTS assistant or newline vocabulary mapping");
        if (!compact || fs::exists(root / "merges.txt")) check_merges(root);
        else check_compact_vocabulary(root);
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
        for (auto key : {"add_cross_attention", "tie_word_embeddings", "tie_encoder_decoder", "is_encoder_decoder"}) {
            if (cfg.contains(key)) require_value(cfg, key, false);
        }
        if (cfg.contains("pruned_heads")) require_value(cfg, "pruned_heads", O{});
        require_value(cfg, "hidden_size", spec.hidden);
        require_value(cfg, "intermediate_size", spec.intermediate);
        require_value(cfg, "num_hidden_layers", spec.layers);
        require_value(cfg, "num_attention_heads", spec.heads);
        require_value(cfg, "num_key_value_heads", spec.kv_heads);
        require_value(cfg, "head_dim", spec.head_dim);
        require_number(cfg, "rope_theta", spec.rope_theta);
    }

    static bool is_base(const O& config) {
        const auto type = get(config, "tts_model_type");
        check(type == "base" || type == "custom_voice", "unsupported Qwen3-TTS tts_model_type");
        return type == "base";
    }

    static const O& talker_config(const O& config) {
        const auto& cfg = section(config, "talker_config");
        check_precision(config, "bfloat16");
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
        const auto& rope = section(cfg, "rope_scaling");
        require_value(rope, "rope_type", "default");
        require_value(rope, "type", "default");
        require_value(rope, "interleaved", true);
        require_value(rope, "mrope_section", A{24, 20, 20});
        require_value(cfg, "codec_nothink_id", engine::gpu::speech_codec_nothink);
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
        check(get(predictor, "rope_scaling").is_null(), "unsupported predictor rope_scaling");
        for (const O* part : {&cfg, &predictor}) {
            check_precision(*part, "bfloat16");
            require_number(*part, "rms_norm_eps", engine::gpu::speech_language_eps);
            require_value(*part, "use_sliding_window", false);
            check(get(*part, "sliding_window").is_null(), "unsupported sliding_window");
            const auto capacity = get(*part, "max_position_embeddings");
            const auto limit = part == &cfg ? engine::gpu::speech_context : engine::gpu::speech_code_groups;
            check((capacity.is_uint64() && capacity.as_uint64() >= limit) ||
                      (capacity.is_int64() && capacity.as_int64() >= limit), "insufficient max_position_embeddings");
            if (part == &predictor || part->contains("layer_types")) {
                const auto types = get(*part, "layer_types");
                check(types.is_array() && types.as_array().size() == part->at("num_hidden_layers").to_number<size_t>() &&
                          std::ranges::all_of(types.as_array(), [](const V& v) { return v == "full_attention"; }),
                      "unsupported Qwen3-TTS layer_types");
            }
        }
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
        for (const O* part : {&cfg, &encoder, &decoder}) check_precision(*part, "float32");
        require_number(encoder, "norm_eps", engine::gpu::speech_codec_eps);
        require_number(decoder, "rms_norm_eps", engine::gpu::speech_codec_eps);
        require_value(encoder, "audio_channels", 1);
        require_value(encoder, "normalize", false);
        require_value(encoder, "use_causal_conv", true);
        require_value(encoder, "pad_mode", "constant");
        require_value(encoder, "use_conv_shortcut", false);
        require_value(encoder, "dtype", "float32");
        require_number(encoder, "_frame_rate",
                       double(engine::gpu::speech_sample_rate) / engine::gpu::speech_samples_per_frame);
        require_value(encoder, "kernel_size", 7);
        require_value(encoder, "last_kernel_size", 3);
        require_value(encoder, "residual_kernel_size", 3);
        require_value(encoder, "num_filters", 64);
        require_value(encoder, "num_residual_layers", 1);
        require_value(encoder, "compress", 2);
        require_value(encoder, "codebook_dim", 256);
        require_value(encoder, "vector_quantization_hidden_dimension", 256);
        require_value(decoder, "latent_dim", 1024);
        require_value(decoder, "decoder_dim", 1536);
        require_value(decoder, "codebook_dim", 512);
        require_value(decoder, "vector_quantization_hidden_dimension", 512);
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

    QwenSpeech(P model, const O& config, S binary, const std::function<void()>& probe = {}) :
        root(fs::canonical(model)), codec(root / "speech_tokenizer"), executable(std::move(binary)),
        mainFiles(inventory(root, probe)), codecFiles(inventory(codec, probe)), base(is_base(config)),
        packed(mainFiles.contains(engine::gpu::speech_int8_file)), options(talker_config(config), base) {
        require_value(config, "model_type", "qwen3_tts");
        require_value(config, "tts_model_size", "1b7");
        check(!base || !packed, "Qwen3-TTS INT8 requires CustomVoice");
        if (base) {
            const auto& speaker = section(config, "speaker_encoder_config");
            check_precision(speaker, "bfloat16");
            require_value(speaker, "enc_dim", engine::gpu::speech_talker.hidden);
            require_value(speaker, "sample_rate", engine::gpu::speech_sample_rate);
        }
        const auto* mainWeight = packed ? engine::gpu::speech_int8_file : "model.safetensors";
        check(mainFiles.contains(mainWeight), "missing Qwen3-TTS weights");
        for (auto name : {"vocab.json", "config.json"}) {
            check(mainFiles.contains(name), "missing Qwen3-TTS file: "s + name);
        }
        if (!packed) {
            for (auto name : {"merges.txt", "tokenizer_config.json"}) {
                check(mainFiles.contains(name), "missing Qwen3-TTS file: "s + name);
            }
        }
        check(codecFiles.contains("model.safetensors") && codecFiles.contains("config.json"),
              "missing speech tokenizer");
        check_codec(config_object(codec / "config.json"));
        if (mainFiles.contains("preprocessor_config.json")) check_preprocessor(root / "preprocessor_config.json", false);
        if (codecFiles.contains("preprocessor_config.json")) check_preprocessor(codec / "preprocessor_config.json", true);
        if (mainFiles.contains("generation_config.json")) {
            check_generation(config_object(root / "generation_config.json"));
        }
        auto inspect = [](const P& directory, const Files& files, const char* filename,
                          std::optional<engine::DType> dtype) {
            for (const auto& [name, _] : files) {
                check(!name.ends_with(".safetensors") || name == filename,
                      "expected one weight file per component");
            }
            auto weights = engine::read_safetensors(directory / filename);
            check(bool(weights), "invalid Qwen3-TTS weights");
            for (const auto& [name, tensor] : weights->tensors) {
                check(!dtype || tensor.dtype == *dtype, "invalid Qwen3-TTS precision");
            }
            return std::move(*weights);
        };
        check_tokenizer(root, packed);
        auto main = inspect(root, mainFiles, mainWeight, packed ? std::nullopt : std::optional{engine::DType::bf16});
        if (packed) SpeechTensors{main}.packedTalker();
        else SpeechTensors{main}.talker();
        if (base) SpeechTensors{main}.speaker();
        auto tokenizer = inspect(codec, codecFiles, "model.safetensors", engine::DType::f32);
        SpeechTensors{tokenizer}.encoder();
        SpeechTensors{tokenizer}.decoder();
        check((packed || main.tensors.size() == (base ? 480 : 404)) && tokenizer.tensors.size() == 496,
              "unexpected Qwen3-TTS tensors");
        // Include the leading partial page of eligible mapped projections. The audio allocator
        // retains up to 512 MiB. Reserve room for growing K/V and live tiles.
        const uint64_t page = getpagesize();
        for (auto& [key, t] : main.tensors) {
            auto bytes = t.bytes * (t.shape.size() == 2 ? 1 : 2);
            const bool predictorEmbedding = key.starts_with("talker.code_predictor.model.codec_embedding.");
            if (t.dtype == engine::DType::u8 || key.ends_with(".scales") ||
                (t.shape.size() == 2 && key.starts_with("talker.") && key.ends_with(".weight") &&
                 (predictorEmbedding || key.find("embedding") == S::npos) && t.offset % 8 == 0)) {
                bytes += t.offset % page;
            }
            deviceBytes += (bytes + page - 1) / page * page;
            if (key.starts_with("talker.model.layers.") && key.ends_with("self_attn.k_proj.weight")) {
                deviceBytes += 2 * 2 * engine::gpu::speech_context * t.shape[1] * sizeof(float);
            }
        }
        for (auto& [key, t] : tokenizer.tensors) {
            if (base || key.starts_with("decoder.")) {
                deviceBytes += (t.bytes + page - 1) / page * page;
            }
        }
        deviceBytes += (512ULL + 256ULL) << 20;
        // Hash the two independent bundles concurrently, preserving manifest order.
        // Only the request thread probes the connection. Interrupt the sibling
        // before joining it on cancellation or a failed main manifest.
        std::atomic<bool> stop{false};
        auto codecSeal = std::async(std::launch::async, [&] {
            return seal(codec, codecFiles, nullptr, [&] {
                if (stop.load()) throw Error("cancelled", 499, "cancelled");
            });
        });
        try {
            auto mainSeal = seal(root, mainFiles, nullptr, probe);
            while (probe && codecSeal.wait_for(std::chrono::milliseconds(20)) != std::future_status::ready) probe();
            identity = sha(serialize(A{std::move(mainSeal), codecSeal.get()}));
        }
        catch (...) {
            stop = true;
            throw;
        }
        check(config_object(root / "config.json") == config, "Qwen3-TTS config changed", 409);
        verify(probe);
    }
    void verify(const std::function<void()>& probe = {}) const {
        if (probe) probe();
        const bool same = inventory(root, probe) == mainFiles && inventory(codec, probe) == codecFiles;
        if (probe) probe();
        check(same, "Qwen3-TTS snapshot changed", 409);
    }
    S descriptor() const {
        return serialize(O{{"architecture", "Qwen3-TTS"},
                           {"backend", "metal-tensor"},
                           {"identity", identity},
                           {"variant", base ? "base" : "custom_voice"},
                           {"precision", packed ? "int8" : "bf16"},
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
