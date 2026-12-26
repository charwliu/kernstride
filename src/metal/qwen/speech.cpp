#include "speech_layout.hpp"
#include "speech_text.hpp"
#ifdef KS_EMBEDDED_TTS
#include "speech_int8.hpp"
#include <TargetConditionals.h>
#endif
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <ranges>
#include <set>
#include <tuple>
#include "../tensor_audio.hpp"
#include "kernstride/container.hpp"
#include "kernstride/json.hpp"
#include "kernstride/qwen_tokenizer.hpp"

namespace engine::gpu {
namespace {
    using S = std::string;
    using std::to_string;
    enum class EndHint { None, Ranked, BriefPause, Near };
    using Frame = std::array<unsigned, speech_code_groups>;
    using Codes = std::vector<Frame>;
    using Cache = std::vector<AudioTensor::KV>;
#ifdef KS_EMBEDDED_TTS
    struct ClonePrefix {
        AudioTensor::F reference;
        S transcript;
        unsigned language = 0;
        AudioTensor::F speaker;
        Codes codes;
        std::vector<AudioTensor::KV::Compact> layers;
    };
#endif
    // Qwen3-TTS 12Hz, native checkpoint order. Conditioning and codec topology
    // checked against speech-swift (1f54e56cf137078ed681a03e0955e777f7314610),
    // via the local Qwen3ASR package. Independent C++ and Metal implementation.
    struct TTS : AudioTensor {
#ifdef KS_TTS_AUDIT
        bool tracing = false;
        bool profile = false;
        bool detail = false;
        double gpuMs = 0;
        void sync() {
            auto* submitted = commands;
            finish();
            gpuMs = (submitted->GPUEndTime() - submitted->GPUStartTime()) * 1000;
            pool.reset();
        }
        std::chrono::steady_clock::time_point last;
        void tap(const S& label, X x) {
            if (profile) {
                sync();
                auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - last).count();
                std::cout << (detail ? "detail " : "layer ") << label << " " << ms << " " << gpuMs << std::endl;
                last = std::chrono::steady_clock::now();
                start();
            }
            if (tracing) {
                sync();
                compareAudio(label, {x.data(), size_t(x.n) * x.c});
                start();
            }
        }
#else
        void tap(const S&, const X&) {
        }
#endif
        Container model, codec;
        std::map<S, Buffer> weights;
        std::map<S, ConvFilter> filters;
#ifndef KS_EMBEDDED_TTS
        struct Projection {
            Buffer buffer;
            size_t offset = 0;
        };
        std::map<S, Projection> projections;
#endif
        std::mt19937 random{speech_default_seed};
        Cache talker{speech_talker.layers}, predictor{speech_predictor.layers};
#ifdef KS_EMBEDDED_TTS
        std::array<ClonePrefix, 2> clonePrefixes;
        unsigned mostRecentClonePrefix = 0;

        ClonePrefix& clonePrefix(std::span<const float> ref, const S& transcript, unsigned language) {
            for (unsigned i = 0; i < clonePrefixes.size(); ++i) {
                auto& entry = clonePrefixes[i];
                if (entry.language == language && entry.transcript == transcript &&
                    entry.reference.size() == ref.size() &&
                    std::memcmp(entry.reference.data(), ref.data(), ref.size_bytes()) == 0) {
                    mostRecentClonePrefix = i;
                    return entry;
                }
            }
            const unsigned slot = 1 - mostRecentClonePrefix;
            auto& entry = clonePrefixes[slot];
            entry = {};
            auto codes = encode(ref);
            auto voice = speaker(ref);
            entry = {F(ref.begin(), ref.end()), transcript, language, std::move(voice), std::move(codes), {}};
            mostRecentClonePrefix = slot;
            return entry;
        }

        void saveClonePrefix(ClonePrefix& entry, unsigned rows) {
            const size_t bytes = size_t(rows) * speech_talker.kv_heads * speech_talker.head_dim * sizeof(uint16_t);
            std::vector<KV::Compact> layers;
            layers.reserve(talker.size());
            for (const auto& layer : talker) {
                ensure(layer.compact.capacity >= rows, "Missing clone Talker prefix");
                KV::Compact prefix{buffer(bytes), buffer(bytes), rows};
                std::memcpy(prefix.key->contents(), layer.compact.key->contents(), bytes);
                std::memcpy(prefix.value->contents(), layer.compact.value->contents(), bytes);
                layers.push_back(std::move(prefix));
            }
            entry.layers = std::move(layers);
        }
#endif
        TTS(const std::filesystem::path& root, const char* filename = "model.safetensors") {
            auto a = read_safetensors(root / filename),
                 b = read_safetensors(root / "speech_tokenizer/model.safetensors");
            ensure(a && b, "Invalid speech weights");
            model = std::move(*a);
            codec = std::move(*b);
        }
        const Tensor& tensor(const S& key) {
            auto& map = (key.starts_with("talker.") || key.starts_with("speaker_encoder.") ? model : codec).tensors;
            auto it = map.find(key);
            if (it == map.end()) {
                throw std::runtime_error("Missing " + key);
            }
            auto& t = it->second;
            ensure(t.dtype == (&map == &model.tensors ? DType::bf16 : DType::f32), "Speech dtype");
            return t;
        }
        static float bf(const std::byte* data) {
            uint16_t b;
            std::memcpy(&b, data, sizeof(b));
            return std::bit_cast<float>(unsigned(b) << 16);
        }
        static float bf(const Tensor& t, size_t j) {
            return bf(t.data().data() + sizeof(uint16_t) * j);
        }
        Buffer weight(const S& key) {
            auto& b = weights[key];
            if (!b.get()) {
                auto& t = tensor(key);
                bool expand = t.dtype == DType::bf16 && t.shape.size() != 2;
                b = buffer(t.bytes * (expand ? 2 : 1));
                if (expand) {
                    for (size_t i = 0; i < t.bytes / 2; ++i) {
                        static_cast<float*>(b->contents())[i] = bf(t, i);
                    }
                } else {
                    memcpy(b->contents(), t.data().data(), t.bytes);
                }
            }
            return b;
        }
#ifndef KS_EMBEDDED_TTS
        const Projection& projection(const S& key, const Tensor& t) {
            auto& entry = projections[key];
            if (!entry.buffer) {
                const auto data = t.data();
                // Metal binds whole VM pages, while the BF16 kernel reads bfloat4.
                if (device->hasUnifiedMemory() && t.offset % 8 == 0) {
                    const auto page = size_t(getpagesize());
                    const auto offset = t.offset % page;
                    const auto length = align_up(checked_add(offset, data.size()), page);
                    if (length <= device->maxBufferLength()) {
                        const auto owner = t.owner;
                        const auto* base = owner->slice(t.offset - offset, 0).data();
                        auto release = ^(void*, NS::UInteger) { (void)owner; };
                        entry.buffer = NS::TransferPtr(budgeted_buffer<BudgetFailure::optional>(device.get(), length, [&] {
                            return device->newBuffer(base, length, MTL::ResourceStorageModeShared, release);
                        }));
                        if (entry.buffer) {
                            entry.offset = offset;
                        }
                    }
                }
                if (!entry.buffer) {
                    entry.buffer = buffer(data.size());
                    std::memcpy(entry.buffer->contents(), data.data(), data.size());
                }
            }
            return entry;
        }
#endif
        Buffer vector(const S& key, unsigned c) {
            ensure(tensor(key).shape == std::vector<uint64_t>{c}, "Speech vector extent");
            return weight(key);
        }
        X row(const S& key, unsigned c) {
            return {std::make_shared<Buffer>(vector(key, c)), 1, c};
        }
        X conv(X x, const S& key, unsigned stride = 1, unsigned dilation = 1, bool tr = false, bool centered = false,
               bool dw = false, bool bias = true, bool edge = false) {
            auto& a = tensor(key + ".weight").shape;
            ensure((a.size() == 3 || a.size() == 2) && a[0] <= 16384 && a[1] <= 16384 &&
                       a[tr ? 0 : 1] == (dw ? 1 : x.c) && (a.size() == 2 || a[2] <= 32),
                   "Speech conv extent");
            unsigned out = a[tr ? 1 : 0];
            auto it = filters.find(key);
            if (it == filters.end()) {
                auto name = key + ".weight";
                auto filter = prepareConv(weight(name), x.c, out, a.size() == 2 ? 1 : a[2], tr, dw);
                it = filters.emplace(key, std::move(filter)).first;
                weights.erase(name);
            }
            ensure(it->second.transposed == tr && it->second.depthwise == dw, "Inconsistent convolution layout");
            return convolution(
                x, it->second, bias ? vector(key + ".bias", out) : Buffer{}, stride, dilation, centered, edge);
        }
        bool int8 = false;
        bool prepacked = false;
        void validatePacked() {
            SpeechLayout<std::runtime_error>{model}.packedTalker();
            int8 = prepacked = true;
        }
        // The checkpoint mapping outlives these buffers. Bind the containing
        // VM pages, then address only the original matrix from the shader.
        std::pair<Buffer, unsigned> mapped(const S& key, unsigned stride) {
            const auto& t = model.tensors.at(key);
            const size_t page = getpagesize();
            const size_t prefix = t.offset % page;
            auto& b = weights[key];
            if (!b) {
                ensure(prefix % stride == 0, "Unaligned speech projection");
                const auto owner = t.owner;
                const auto* base = owner->slice(t.offset - prefix, 0).data();
                const auto bytes = align_up(checked_add(prefix, t.bytes), page);
                auto release = ^(void*, NS::UInteger) { (void)owner; };
                b = NS::TransferPtr(budgeted_buffer<BudgetFailure::signal>(device.get(), bytes, [&] {
                    return device->newBuffer(base, bytes, MTL::ResourceStorageModeShared, release);
                }));
                ensure(b.get(), "Cannot map speech matrix into Metal");
            }
            return {b, unsigned(prefix / stride)};
        }
        X denseMapped(X x, const S& key, unsigned out, bool lastRow = false) {
            auto [b, offset] = mapped(key, prepacked ? 4 : 8);
            const size_t inputOffset = lastRow ? size_t(x.n - 1) * x.c * sizeof(float) : 0;
            auto y = allocate(lastRow ? 1 : x.n, out);
            if (prepacked) {
                auto [scales, scaleOffset] = mapped(key + ".scales", 4);
                const bool decode = y.n == 1 && (x.c == 1024 || x.c == 2048 || x.c == 3072 || x.c == 6144);
                run(decode ? "audio_dense_int8_decode" : "audio_dense_int8", {x.buf(), b, y.buf(), scales},
                    {x.c, y.c, offset, scaleOffset}, size_t(y.n) * y.c * 32, 128, 0, 0, {}, 0, inputOffset);
#if defined(KS_EMBEDDED_TTS) && TARGET_OS_IOS
            } else if (y.n >= 32) {
                constexpr unsigned rowsPerGroup = 4;
                const auto rowGroups = (y.n + rowsPerGroup - 1) / rowsPerGroup;
                run("audio_dense_mapped_rows4", {x.buf(), b, y.buf()},
                    {x.c, y.c, offset, y.n}, size_t(rowGroups) * y.c * 32, 128);
#endif
            } else {
                run("audio_dense_mapped", {x.buf(), b, y.buf()},
                    {x.c, y.c, offset}, size_t(y.n) * y.c * 32, 128, 0, 0, {}, 0, inputOffset);
            }
            return y;
        }
#ifdef KS_EMBEDDED_TTS
        struct Packed { Buffer values, scales; };
        std::map<S, Packed> packed;
        X denseInt8(X x, const S& key, unsigned out, bool lastRow = false) {
            ensure(x.c % 128 == 0, "Qwen3-TTS block alignment");
            auto& entry = packed[key];
            if (!entry.values) {
                const auto& t = tensor(key);
                size_t count = t.bytes / sizeof(uint16_t);
                Packed next{buffer(count), buffer(count / 128 * sizeof(float))};
                pack_speech_int8(t.data(), static_cast<int8_t*>(next.values->contents()),
                                 static_cast<float*>(next.scales->contents()));
                entry = std::move(next);
            }
            const size_t inputOffset = lastRow ? size_t(x.n - 1) * x.c * sizeof(float) : 0;
            auto y = allocate(lastRow ? 1 : x.n, out);
            run("audio_dense_int8", {x.buf(), entry.values, y.buf(), entry.scales},
                {x.c, y.c, 0, 0}, size_t(y.n) * y.c * 32, 128, 0, 0, {}, 0, inputOffset);
            return y;
        }
#endif
        X fc(X x, const S& key, bool bias = false) {
            if (!key.starts_with("talker.")) {
                return conv(x, key, 1, 1, false, false, false, bias);
            }
            S k = key + ".weight";
            if (prepacked) {
                const auto& shape = model.tensors.at(k).shape;
                ensure(shape.size() == 2 && shape[1] == x.c && shape[0] <= 16384, "Packed speech dense extent");
                auto y = denseMapped(x, k, shape[0]);
                return bias ? point(y, Bias, row(key + ".bias", y.c)) : y;
            }
            const auto& weightTensor = tensor(k);
            const auto& a = weightTensor.shape;
            ensure(a.size() == 2 && a[1] == x.c && x.c % 4 == 0 && a[0] <= 16384 &&
                       weightTensor.bytes == a[0] * x.c * 2,
                   "Speech dense extent");
#ifdef KS_EMBEDDED_TTS
            auto y = int8 ? denseInt8(x, k, a[0]) : denseMapped(x, k, a[0]);
#else
            const auto& w = projection(k, weightTensor);
            auto y = denseBF16(x, w.buffer, a[0], w.offset);
#endif
            return bias ? point(y, Bias, row(key + ".bias", y.c)) : y;
        }
        X talkerLogits(X x, bool allowEnd) {
            const S key = "talker.codec_head.weight";
            // Sampling reads the final position and only codebook IDs or EOS.
            const auto out = allowEnd ? speech_codec_eos + 1 : speech_codebook_size;
            if (prepacked) {
                return denseMapped(x, key, out, true);
            }
#ifdef KS_EMBEDDED_TTS
            if (!int8) return fc(x, "talker.codec_head");
            const auto& t = tensor(key);
            ensure(t.shape.size() == 2 && t.shape[0] == speech_talker_vocab_size && t.shape[1] == x.c &&
                       x.c % 128 == 0 && t.bytes == t.shape[0] * x.c * 2,
                   "Speech codec head extent");
            return denseInt8(x, key, out, true);
#else
            const auto& t = tensor(key);
            ensure(t.shape.size() == 2 && t.shape[0] == speech_talker_vocab_size &&
                       t.shape[1] == x.c && x.c % 4 == 0 && t.bytes == t.shape[0] * x.c * 2,
                   "Speech codec head extent");
            const auto& w = projection(key, t);
            return denseBF16(x, w.buffer, out, w.offset, true);
#endif
        }
        std::array<X, 3> packedQKV(X x, const S& prefix, const SpeechTransformer& spec) {
            static_assert(speech_predictor.hidden == 1024 && speech_predictor.heads == 2 * speech_predictor.kv_heads);
            static_assert(speech_talker.hidden == 2048 && speech_talker.heads == 2 * speech_talker.kv_heads);
            const auto packedProjection = [&](const char* name) {
                const auto key = prefix + name;
                const auto [weight, weightOffset] = mapped(key, 4);
                const auto [scales, scaleOffset] = mapped(key + ".scales", 4);
                ensure(weightOffset <= UINT16_MAX && scaleOffset <= UINT16_MAX, "Packed speech QKV offset");
                return std::tuple{weight, scales, weightOffset | (scaleOffset << 16)};
            };
            const auto [qw, qs, qOffset] = packedProjection("q_proj.weight");
            const auto [kw, ks, kOffset] = packedProjection("k_proj.weight");
            const auto [vw, vs, vOffset] = packedProjection("v_proj.weight");
            auto q = allocate(1, spec.heads * spec.head_dim);
            auto k = allocate(1, spec.kv_heads * spec.head_dim);
            auto v = allocate(1, k.c);
            run(&spec == &speech_talker ? "audio_talker_int8_qkv" : "audio_predictor_int8_qkv",
                {x.buf(), qw, qs, kw, ks, vw, vs, q.buf(), k.buf(), v.buf()},
                {qOffset, kOffset, vOffset}, size_t(k.c) * 32);
            return {std::move(q), std::move(k), std::move(v)};
        }
        X packedSwiGLU(X x, const S& prefix, const SpeechTransformer& spec) {
            static_assert(speech_predictor.hidden == 1024 && speech_talker.hidden == 2048);
            const auto gate = prefix + "gate_proj.weight", up = prefix + "up_proj.weight";
            const auto [g, gOffset] = mapped(gate, 4);
            const auto [gs, gsOffset] = mapped(gate + ".scales", 4);
            const auto [u, uOffset] = mapped(up, 4);
            const auto [us, usOffset] = mapped(up + ".scales", 4);
            auto y = allocate(1, spec.intermediate);
            const bool talker = &spec == &speech_talker;
#if defined(KS_EMBEDDED_TTS) && TARGET_OS_IOS
            const unsigned group = talker ? 128 : 64;
#else
            constexpr unsigned group = 128;
#endif
            run(talker ? "audio_talker_int8_swiglu" : "audio_predictor_int8_swiglu",
                {x.buf(), g, gs, u, us, y.buf()},
                {gOffset, gsOffset, uOffset, usOffset}, size_t(y.c) * 32, group);
            return y;
        }
        X norm(X x, const S& key, unsigned width = 0, bool ln = false) {
            if (!width) {
                width = x.c;
            }
            return normRows(x,
                            vector(key + ".weight", width),
                            ln ? vector(key + ".bias", width) : Buffer{},
                            width,
                            key.starts_with("talker.") ? float(speech_language_eps) : float(speech_codec_eps));
        }
        std::pair<X, X> predictorAddRms(X x, X delta, const S& normKey) {
            static_assert(speech_predictor.hidden == 1024);
            auto residual = allocate(1, x.c), normalized = allocate(1, x.c);
            run("audio_predictor_add_rms",
                {x.buf(), delta.buf(), vector(normKey + ".weight", x.c), residual.buf(), normalized.buf()},
                {std::bit_cast<unsigned>(float(speech_language_eps))}, 32);
            return {std::move(residual), std::move(normalized)};
        }
        X transformer(X x, const S& prefix, Cache& cache, unsigned pos, unsigned limit, unsigned history = 0,
                      [[maybe_unused]] std::span<const KV::Compact> immutablePrefix = {}) {
            bool lang = prefix.starts_with("talker."), enc = prefix.starts_with("encoder.");
            const auto& spec = lang ? (prefix == "talker.model" ? speech_talker : speech_predictor)
                                    : (enc ? speech_encoder : speech_decoder);
            const bool fusedProjections = prepacked && lang && x.n == 1;
            const bool fusedPredictor = fusedProjections && &spec == &speech_predictor;
            X nextNormalized;
            for (unsigned i = 0; i < cache.size(); i++) {
                S p = prefix + ".layers." + to_string(i) + ".", s = p + "self_attn.", m = p + "mlp.";
                auto u = nextNormalized.storage ? std::move(nextNormalized) : norm(x, p + "input_layernorm", 0, enc);
                auto [q, k, v] = fusedProjections ? packedQKV(u, s, spec)
                    : std::array{fc(u, s + "q_proj"), fc(u, s + "k_proj"), fc(u, s + "v_proj")};
                Buffer qNorm, kNorm;
                if (fusedPredictor) {
                    static_assert(speech_language_eps == 1e-6);
                    qNorm = vector(s + "q_norm.weight", spec.head_dim);
                    kNorm = vector(s + "k_norm.weight", spec.head_dim);
                } else if (lang) {
                    q = norm(q, s + "q_norm", spec.head_dim);
                    k = norm(k, s + "k_norm", spec.head_dim);
                }
                X a;
#if defined(KS_EMBEDDED_TTS)
                if (&spec == &speech_talker) {
                    a = attentionHalfKV(q, k, v, cache[i].compact, pos, limit, spec.rope_theta,
                                        limit, history, speech_embedded_context,
                                        immutablePrefix.empty() ? nullptr : &immutablePrefix[i]);
                } else
#endif
                {
                    a = attention(q, k, v, cache[i], pos, limit, spec.head_dim, spec.rope_theta,
                                  limit, qNorm, kNorm, history);
                }
                auto residual = [&](X delta, S name) {
                    return lang ? point(x, Add, delta)
                                : point(x, ScaledAdd, delta, vector(p + name + "_layer_scale.scale", x.c));
                };
                auto delta = fc(a, s + "o_proj");
                if (fusedPredictor) {
                    std::tie(x, u) = predictorAddRms(x, delta, p + "post_attention_layernorm");
                } else {
                    x = residual(delta, "self_attn");
                    u = norm(x, p + "post_attention_layernorm", 0, enc);
                }
                X h;
                if (enc) {
                    h = fc(point(fc(u, m + "fc1"), Gelu), m + "fc2");
                } else {
                    auto gate = fusedProjections
                        ? packedSwiGLU(u, m, spec)
                        : point(fc(u, m + "gate_proj"), SwiGLU, fc(u, m + "up_proj"));
                    h = fc(gate, m + "down_proj");
                }
                if (fusedPredictor) {
                    const auto nextNormKey = i + 1 == cache.size()
                        ? prefix + ".norm"
                        : prefix + ".layers." + to_string(i + 1) + ".input_layernorm";
                    std::tie(x, nextNormalized) = predictorAddRms(x, h, nextNormKey);
                } else {
                    x = residual(h, "mlp");
                }
                tap(prefix + "." + to_string(i), x);
            }
            if (fusedPredictor) return nextNormalized;
            return enc ? x : norm(x, prefix + ".norm");
        }
        std::span<const std::byte> embeddingRow(unsigned id, int group) {
            S key = group < 0    ? "talker.model.text_embedding.weight"
                    : group == 0 ? "talker.model.codec_embedding.weight"
                                 : "talker.code_predictor.model.codec_embedding." + to_string(group - 1) + ".weight";
            auto& t = tensor(key);
            ensure(t.shape.size() == 2 && t.shape[1] == speech_talker.hidden && id < t.shape[0],
                   "Speech embedding extent");
            constexpr size_t rowBytes = speech_talker.hidden * sizeof(uint16_t);
            return t.data().subspan(id * rowBytes, rowBytes);
        }
        F embedding(unsigned id, int group = 0) {
            const auto row = embeddingRow(id, group);
            F f(speech_talker.hidden);
            for (size_t i = 0; i < f.size(); ++i) {
                f[i] = bf(row.data() + i * sizeof(uint16_t));
            }
            return f;
        }
        void addEmbedding(F& sum, unsigned id, int group) {
            ensure(sum.size() == speech_talker.hidden, "Speech embedding size");
            const auto row = embeddingRow(id, group);
            for (size_t i = 0; i < sum.size(); ++i) {
                sum[i] += bf(row.data() + i * sizeof(uint16_t));
            }
        }
        static void add(F& a, const F& b) {
            ensure(a.size() == b.size(), "Speech embedding size");
            for (unsigned i = 0; i < a.size(); i++) {
                a[i] += b[i];
            }
        }
        static bool verifyPredictorRanks(const float* values, std::span<const uint32_t> ranks) {
            float previous = std::numeric_limits<float>::infinity();
            for (const auto id : ranks) {
                if (id >= speech_codebook_size || !(values[id] < previous)) {
                    return false;
                }
                previous = values[id];
            }
            // Strict order makes every supplied ID distinct. Counting all
            // logits at or above the cutoff proves membership and rejects
            // ties at the boundary, where partial_sort may differ.
            unsigned atOrAbove = 0;
            bool finite = true;
            for (unsigned j = 0; j < speech_codebook_size; ++j) {
                const float value = values[j];
                atOrAbove += value >= previous;
                finite &= std::isfinite(value);
            }
            ensure(finite, "Nonfinite speech logits");
            return atOrAbove == speech_top_k;
        }
        unsigned drawSpeechRanks(const float* v, std::span<const uint32_t> ranks) {
            float w[speech_top_k];
            for (unsigned i = 0; i < speech_top_k; i++) {
                w[i] = std::exp((v[ranks[i]] - v[ranks[0]]) / float(speech_temperature));
            }
            return ranks[std::discrete_distribution<unsigned>(w, w + speech_top_k)(random)];
        }
        unsigned sample(X logits, const std::set<unsigned>* history = nullptr, bool allowEnd = false,
                        std::span<const uint32_t> ranks = {}, EndHint* endHint = nullptr) {
            const auto eligible = history && allowEnd ? speech_codec_eos + 1 : speech_codebook_size;
            ensure(logits.c == eligible || (history && logits.c == speech_talker_vocab_size), "Speech logits extent");
            auto v = logits.data() + (logits.n - 1) * logits.c;
            if (!history && ranks.size() == speech_top_k && verifyPredictorRanks(v, ranks)) {
                return drawSpeechRanks(v, ranks);
            }
            std::vector<uint32_t> ids(speech_codebook_size);
            std::iota(ids.begin(), ids.end(), 0);
            if (history) {
                if (allowEnd) {
                    ids.push_back(speech_codec_eos);
                }
                for (auto j : *history) {
                    v[j] *= v[j] < 0 ? float(speech_repetition_penalty) : 1 / float(speech_repetition_penalty);
                }
            }
            for (auto j : ids) {
                ensure(std::isfinite(v[j]), "Nonfinite speech logits");
            }
            std::partial_sort(ids.begin(), ids.begin() + speech_top_k, ids.end(),
                              [&](auto a, auto b) { return v[a] > v[b]; });
            if (endHint) {
                constexpr unsigned endRank = 8;
                constexpr float endMargin = 3.5f;
                const auto top = std::span(ids).first(endRank);
                if (std::ranges::find(top, speech_codec_eos) != top.end()) {
                    constexpr float briefPauseMargin = 5;
                    const float margin = v[ids.front()] - v[speech_codec_eos];
                    *endHint = margin <= endMargin ? EndHint::Near
                        : margin <= briefPauseMargin ? EndHint::BriefPause : EndHint::Ranked;
                }
            }
            return drawSpeechRanks(v, ids);
        }
        X predictorStep(X input, unsigned group) {
            const S prefix = "talker.code_predictor.";
            auto x = fc(input, prefix + "small_to_mtp_projection", true);
            x = transformer(x, prefix + "model", predictor, group == 1 ? 0 : group, speech_code_groups);
            return fc(x, prefix + "lm_head." + to_string(group - 1));
        }
#if !defined(KS_TTS_AUDIT) && defined(_LIBCPP_VERSION)
        unsigned predictBatch(Frame& frame, F& input, F& sum) {
            // libc++ discrete_distribution draws one uniform double per step.
            // Preview those draws and verify every proposal with the original
            // sampler, which alone advances the request's RNG.
            auto preview = random;
            std::uniform_real_distribution<double> uniform;
            std::array<float, speech_code_groups - 2> draws;
            for (auto& u : draws) {
                u = float(uniform(preview));
            }

            start();
            auto x = upload(input, speech_talker.hidden);
            auto uniforms = upload(draws, 1);
            auto proposals = allocate(1, speech_code_groups);
            X ranked;
            if (int8) ranked = allocate(speech_code_groups - 2, speech_top_k);
            std::array<X, speech_code_groups - 1> logits;
            for (unsigned g = 1; g < speech_code_groups; ++g) {
                auto& scores = logits[g - 1];
                scores = predictorStep(x, g);
                ensure(scores.c == speech_codebook_size, "Speech logits extent");
                if (g + 1 == speech_code_groups) {
                    break;
                }
                run("audio_predictor_propose",
                    {scores.buf(), uniforms.buf(), proposals.buf(), int8 ? ranked.buf() : proposals.buf()},
                    {(scores.n - 1) * scores.c, g, unsigned(int8)}, 256, 256);
                const auto key = "talker.code_predictor.model.codec_embedding." + to_string(g - 1) + ".weight";
                const auto& t = tensor(key);
                ensure(t.shape.size() == 2 && t.shape[0] >= speech_codebook_size &&
                           t.shape[1] == speech_talker.hidden, "Speech embedding extent");
#ifdef KS_EMBEDDED_TTS
                auto [weights, offset] = t.offset % 8 == 0 ? mapped(key, 8) : std::pair{weight(key), 0u};
                const size_t weightOffset = size_t(offset) * 8;
#else
                const auto& w = projection(key, t);
                const auto& weights = w.buffer;
                const size_t weightOffset = w.offset;
#endif
                x = allocate(1, speech_talker.hidden);
                run("audio_predictor_embed", {proposals.buf(), weights, x.buf()},
                    {g, x.c}, x.c, 128, 0, 0, {}, weightOffset);
            }
            sync();

            const auto* ids = static_cast<const uint32_t*>(proposals.buf()->contents());
            const auto* topIds = int8 ? static_cast<const uint32_t*>(ranked.buf()->contents()) : nullptr;
            for (unsigned g = 1; g < speech_code_groups; ++g) {
                std::span<const uint32_t> ranks;
                if (topIds && g + 1 < speech_code_groups) {
                    ranks = {topIds + (g - 1) * speech_top_k, speech_top_k};
                }
                frame[g] = sample(logits[g - 1], nullptr, false, ranks);
                const bool mismatch = g + 1 < speech_code_groups && frame[g] != ids[g];
                if (int8 && !mismatch) {
                    addEmbedding(sum, frame[g], g);
                } else {
                    input = embedding(frame[g], g);
                    add(sum, input);
                }
                if (mismatch) {
                    // The KV prefix through this step used verified inputs.
                    // The scalar continuation overwrites later speculative rows.
                    return g + 1;
                }
            }
            return speech_code_groups;
        }
#endif
        F predict(Frame& frame, X hidden) {
            ensure(hidden.c == speech_talker.hidden, "Speech hidden extent");
            auto h = hidden.data() + (hidden.n - 1) * hidden.c;
            F sum = embedding(frame[0]), input(h, h + hidden.c);
            input.insert(input.end(), sum.begin(), sum.end());
            unsigned g = 1;
#if !defined(KS_TTS_AUDIT) && defined(_LIBCPP_VERSION)
#ifdef KS_EMBEDDED_TTS
            if (int8)
#endif
                g = predictBatch(frame, input, sum);
#endif
            for (; g < speech_code_groups; ++g) {
                start();
                auto logits = predictorStep(upload(input, speech_talker.hidden), g);
                sync();
                frame[g] = sample(logits);
                input = embedding(frame[g], g);
                add(sum, input);
            }
            return sum;
        }
        F speaker(std::span<const float>);
        Codes encode(std::span<const float>);
        X snake(X x, const S& key) {
            return point(x, Snake, row(key + ".alpha", x.c), vector(key + ".beta", x.c));
        }
        struct Stream {
            Cache kv{speech_decoder.layers};
            unsigned position = 0;
            X latents;
        };
        // Keep the Transformer prefix independently of the finite convolution
        // history. Only the last two codes are needed before the three-tap conv.
        X decode(std::span<const Frame> codes, Stream& state, unsigned requested) {
            ensure(codes.size() > state.position && requested && requested <= codes.size() - state.position,
                   "Invalid speech stream position");
            unsigned history = std::min(2u, state.position);
            codes = codes.subspan(state.position - history);
            S p = "decoder.";
            X x;
            for (auto& frame : codes) {
                for (unsigned id : frame) {
                    ensure(id < speech_codebook_size, "Speech code");
                }
            }
            auto ids = buffer(codes.size_bytes());
            memcpy(ids->contents(), codes.data(), codes.size_bytes());
            for (unsigned g = 0; g < speech_code_groups;) {
                S a = p + "quantizer.rvq_" + (g ? "rest" : "first");
                auto values = allocate(codes.size(), 256);
                unsigned end = g ? speech_code_groups : 1;
                for (; g < end; g++) {
                    S b = a + ".vq.layers." + to_string(g ? g - 1 : 0) + "._codebook.";
                    ensure(tensor(b + "embedding_sum").shape == std::vector<uint64_t>{speech_codebook_size, 256},
                           "Speech codebook extent");
                    run("audio_dequantize",
                        {ids, weight(b + "embedding_sum"), vector(b + "cluster_usage", speech_codebook_size), values.buf()},
                        {256, speech_code_groups, g, unsigned(g > 1)},
                        values.n * 256);
                }
                auto y = fc(values, a + ".output_proj");
                x = x.storage ? point(x, Add, y) : y;
            }
            x = conv(x, p + "pre_conv.conv");
            tap("preconv", x);
            if (history) {
                auto fresh = allocate(x.n - history, x.c);
                run("audio_store",
                    {x.buf(), fresh.buf()},
                    {0},
                    fresh.n * fresh.c,
                    128,
                    0,
                    0,
                    {},
                    0,
                    size_t(history) * x.c * 4);
                x = fresh;
            }
            x = fc(x, p + "pre_transformer.input_proj", true);
            x = transformer(x, p + "pre_transformer", state.kv, state.position, speech_context);
            state.position += x.n;
            x = fc(x, p + "pre_transformer.output_proj", true);
            // The first chunk can contain hundreds of reference frames. Never
            // materialize their entire waveform just to discard its samples.
            if (state.latents.storage) {
                auto& past = state.latents;
                ensure(x.c == past.c, "Decoder history width");
                auto joined = allocate(past.n + x.n, x.c);
                run("audio_store", {past.buf(), joined.buf()}, {0}, past.n * past.c);
                run("audio_store", {x.buf(), joined.buf()}, {past.n * past.c}, x.n * x.c);
                x = joined;
            }
            auto tail = [&](unsigned count) {
                if (x.n <= count) {
                    return x;
                }
                auto y = allocate(count, x.c);
                run("audio_store",
                    {x.buf(), y.buf()},
                    {0},
                    count * x.c,
                    128,
                    0,
                    0,
                    {},
                    0,
                    size_t(x.n - count) * x.c * 4);
                return y;
            };
            state.latents = tail(16);
            x = tail(16 + requested);
            for (unsigned i = 0; i < speech_decoder_ratios.size(); i++) {
                auto s = p + "upsample." + to_string(i) + ".";
                x = conv(x, s + "0.conv", speech_decoder_ratios[i], 1, true);
                s += "1.";
                auto y = norm(conv(x, s + "dwconv.conv", 1, 1, false, false, true), s + "norm", 0, true);
                y = fc(point(fc(y, s + "pwconv1", true), Gelu), s + "pwconv2", true);
                x = point(x, ScaledAdd, y, vector(s + "gamma", x.c));
                tap("up." + to_string(i), x);
            }
            p += "decoder.";
            x = conv(x, p + "0.conv");
#ifdef KS_TTS_AUDIT
            if (detail) {
                tap("entry", x);
            }
#endif
            int i = 0;
            for (auto stride : speech_decoder_rates) {
                S s = p + to_string(++i) + ".block.";
                x = conv(snake(x, s + "0"), s + "1.conv", stride, 1, true);
#ifdef KS_TTS_AUDIT
                if (detail && i == 1) {
                    tap("transpose", x);
                }
#endif
                int r = 1;
                for (auto d : {1, 3, 9}) {
                    S u = s + to_string(++r) + ".";
                    auto y = conv(snake(x, u + "act1"), u + "conv1.conv", 1, d);
#ifdef KS_TTS_AUDIT
                    if (detail && i == 1) {
                        tap("dilated." + to_string(d), y);
                    }
#endif
                    x = point(x, Add, conv(snake(y, u + "act2"), u + "conv2.conv"));
#ifdef KS_TTS_AUDIT
                    if (detail && i == 1) {
                        tap("pointwise." + to_string(d), x);
                    }
#endif
                }
                tap("wave." + to_string(i), x);
            }
            return conv(snake(x, p + "5"), p + "6.conv");
        }
    };
    AudioTensor::F TTS::speaker(std::span<const float> ref) {
        start();
        S p = "speaker_encoder.";
        auto tdnn = [&](X a, S s, unsigned d = 1) { return point(conv(a, s + ".conv", 1, d, false, true), Relu); };
        auto mel = logMel(ref, 128);
        tap("mel", mel);
        auto x = tdnn(mel, p + "blocks.0");
        tap("speaker.0", x);
        auto all = allocate(x.n, 1536);
        for (unsigned i = 1; i <= 3; i++) {
            S s = p + "blocks." + to_string(i) + ".";
            auto h = tdnn(x, s + "tdnn1"), y = allocate(x.n, 512);
            X last;
            for (unsigned j = 0; j < 8; j++) {
                auto u = allocate(x.n, 64);
                slice(h, u, j * 64, 0, 64);
                if (j > 1) {
                    u = point(u, Add, last);
                }
                last = j ? tdnn(u, s + "res2net_block.blocks." + to_string(j - 1), i + 1) : u;
                slice(last, y, 0, j * 64, 64);
            }
            y = tdnn(y, s + "tdnn2");
            auto gate = conv(point(conv(stats(y, false), s + "se_block.conv1"), Relu), s + "se_block.conv2");
            x = point(x, Add, point(y, SigmoidGate, gate));
            tap("speaker." + to_string(i), x);
            slice(x, all, 0, (i - 1) * 512, 512);
        }
        x = tdnn(all, p + "mfa");
        auto a = conv(point(conv(stats(x, true), p + "asp.tdnn.conv"), Tanh), p + "asp.conv");
        auto y = conv(stats(x, false, a), p + "fc");
        sync();
        ensure(y.c == speech_talker.hidden, "Speaker embedding extent");
        return F(y.data(), y.data() + y.c);
    }

    Codes TTS::encode(std::span<const float> ref) {
        start();
        S p = "encoder.encoder.layers.";
        auto x = conv(upload(ref, 1), p + "0.conv");
#ifdef KS_TTS_AUDIT
        if (detail) {
            tap("inputConv", x);
        }
#endif
        unsigned layer = 1;
        for (auto stride : std::views::reverse(speech_encoder_ratios)) {
            S s = p + to_string(layer) + ".block.";
            auto y = conv(point(x, Elu), s + "1.conv");
            x = point(x, Add, conv(point(y, Elu), s + "3.conv"));
            x = conv(point(x, Elu), p + to_string(layer + 2) + ".conv", stride);
#ifdef KS_TTS_AUDIT
            if (detail) {
                tap("stride." + to_string(stride), x);
            }
#endif
            layer += 3;
        }
        x = conv(point(x, Elu), p + "14.conv");
        tap("seanet", x);
        Cache cache(speech_encoder.layers);
        x = transformer(x, "encoder.encoder_transformer", cache, 0, x.n);
        x = conv(x, "encoder.downsample.conv", 2, 1, false, false, false, false, true);
        tap("downsample", x);
        auto ids = allocate(x.n, speech_code_groups);
        for (unsigned g = 0; g < speech_code_groups;) {
            S a = S("encoder.quantizer.") + (g ? "acoustic" : "semantic") + "_residual_vector_quantizer.";
            auto residual = fc(x, a + "input_proj");
            unsigned end = g ? speech_code_groups : 1;
            for (; g < end; g++) {
                S b = a + "layers." + to_string(g ? g - 1 : 0) + ".codebook.";
                quantize(residual, weight(b + "embed_sum"), vector(b + "cluster_usage", speech_codebook_size), ids, g);
            }
        }
        sync();
        Codes result(x.n);
        memcpy(result.data(), ids.data(), result.size() * sizeof(Frame));
        return result;
    }
    std::string_view unwrapSpeechQuotes(std::string_view text) {
        constexpr std::pair<std::string_view, std::string_view> quotes[] = {
            {"“", "”"}, {"‘", "’"}, {"「", "」"}, {"『", "』"}, {"\"", "\""}, {"'", "'"}
        };
        text = trimSpeechSpace(text);
        for (auto [open, close] : quotes) {
            if (text.size() >= open.size() + close.size() && text.starts_with(open) && text.ends_with(close)) {
                return text.substr(open.size(), text.size() - open.size() - close.size());
            }
        }
        return text;
    }

    bool isSingleSpeechToken(const QwenTokenizer& tokenizer, std::string_view text) {
        text = unwrapSpeechQuotes(text);
        constexpr std::string_view endings[] = {"!", "?", ".", "！", "？", "。"};
        while (!text.empty()) {
            const auto last = text.find_last_not_of(" \t\r\n");
            if (last == text.npos) return false;
            text = text.substr(0, last + 1);
            const auto ending = std::ranges::find_if(endings, [&](auto suffix) { return text.ends_with(suffix); });
            if (ending == std::end(endings)) break;
            text.remove_suffix(ending->size());
        }
        if (text.empty()) return false;
        const auto tokens = tokenizer.encode(trimSpeechSpace(text));
        return tokens && tokens->size() == 1;
    }

    void generate(TTS& m, const QwenTokenizer& tokenizer, std::string_view conditioning, unsigned language, unsigned id,
                  std::span<const float> ref, const S& transcript,
                  const std::function<void(std::span<const float>)>& emit,
                  const std::atomic_bool* cancelled = nullptr, SpeechContinuation* continuation = nullptr) {
        using F = AudioTensor::F;
        auto target = tokenizer.encode(conditioning);
        ensure(target && !target->empty(), "Invalid speech text");
        const bool shortCustomVoice = ref.empty() && transcript.empty() &&
            target->size() <= 6 && isSingleSpeechToken(tokenizer, conditioning);
        if (shortCustomVoice) {
            const auto trimmed = trimSpeechSpace(conditioning);
            const auto unquoted = unwrapSpeechQuotes(trimmed);
            if (unquoted.size() < trimmed.size()) {
                // Keep the original punctuation and whitespace. They are part
                // of the conditioning that determines the short word's EOS.
                const auto offset = size_t(trimmed.data() - conditioning.data());
                S unquotedText(conditioning.substr(0, offset));
                unquotedText.append(unquoted);
                unquotedText.append(conditioning.substr(offset + trimmed.size()));
                target = tokenizer.encode(unquotedText);
                ensure(target && !target->empty(), "Invalid speech text");
            }
        }
        std::vector<unsigned> ids{speech_im_start, speech_assistant, speech_newline, speech_tts_pad, speech_tts_bos};
        Codes codes;
        F spk;
        std::span<const AudioTensor::KV::Compact> immutablePrefix;
#ifdef KS_EMBEDDED_TTS
        ClonePrefix* clone = nullptr;
        unsigned transcriptRows = 0;
#endif
        if (!transcript.empty()) {
            auto t = tokenizer.encode(transcript);
            ensure(t && !t->empty() && !ref.empty(), "Invalid voice reference");
            ids.insert(ids.end(), t->begin(), t->end());
#ifdef KS_EMBEDDED_TTS
            transcriptRows = unsigned(t->size());
            if (!continuation) {
                clone = &m.clonePrefix(ref, transcript, language);
                codes = clone->codes;
                spk = clone->speaker;
                immutablePrefix = clone->layers;
            } else
#endif
            {
                codes = m.encode(ref);
            }
        }
        ids.insert(ids.end(), target->begin(), target->end());
        ids.push_back(speech_tts_eos);
        if (spk.empty()) spk = ref.empty() ? m.embedding(id) : m.speaker(ref);
        F in;
        for (auto i : ids) {
            auto e = m.embedding(i, -1);
            in.insert(in.end(), e.begin(), e.end());
        }
        m.start();
        auto t = m.fc(m.point(m.fc(m.upload(in, 2048), "talker.text_projection.linear_fc1", true), AudioTensor::Silu),
                      "talker.text_projection.linear_fc2",
                      true);
        m.sync();
        ensure(t.c == 2048, "Text projection extent");
        auto textRow = [&](unsigned i) {
            auto a = t.data() + (i < t.n ? i : 3) * 2048;
            return F(a, a + 2048);
        };
        in.assign(t.data(), t.data() + 3 * 2048);
        auto append = [&](F e, unsigned i) {
            TTS::add(e, textRow(i));
            in.insert(in.end(), e.begin(), e.end());
        };
        for (unsigned token : {speech_codec_think, speech_codec_think_bos, language, speech_codec_think_eos}) {
            append(m.embedding(token), 3);
        }
        append(spk, 3);
        append(m.embedding(speech_codec_pad), 4);
        unsigned textIndex = 5;
        append(m.embedding(speech_codec_bos), textIndex++);
        for (auto& frame : codes) {
            auto e = m.embedding(frame[0]);
            for (unsigned g = 1; g < speech_code_groups; g++) {
                TTS::add(e, m.embedding(frame[g], g));
            }
            append(e, textIndex++);
        }
        constexpr unsigned minShortFrames = 6, endHintFrames = 4, quietFramesRequired = 2;
        unsigned endHint = 0, quietFrames = 0, inspectedFrames = 0;
        std::array<EndHint, 8> endHints{};
        unsigned rankedEnd = 0, briefPauseEnd = 0;
        double speechPeak = 0;
        bool heardSpeech = false;
        const unsigned paragraphStart = continuation ? continuation->position : 0;
        unsigned pos = paragraphStart, pending = 0;
#ifdef KS_EMBEDDED_TTS
        // After nine fixed rows, reference codec rows are overlaid with
        // transcript embeddings. The following rows already depend on target text.
        const unsigned reusableRows = clone
            ? std::min(unsigned(in.size() / speech_talker.hidden) - 1, 9 + transcriptRows)
            : 0;
        if (!immutablePrefix.empty()) {
            ensure(immutablePrefix.front().capacity == reusableRows, "Changed clone Talker prefix extent");
            pos += reusableRows;
            in.erase(in.begin(), in.begin() + size_t(reusableRows) * speech_talker.hidden);
        }
#endif
        TTS::Stream stream;
        std::set<unsigned> history;
        auto flush = [&](bool allowEarlyStop) {
            if (!pending) {
                return false;
            }
            unsigned n = std::min<size_t>(codes.size(), pending + 16);
            m.start();
            auto y = m.decode(codes, stream, pending);
            m.sync();
            ensure(y.c == 1 && y.n == speech_samples_per_frame * n, "Invalid waveform shape");
            const std::span<const float> pcm(y.data() + (n - pending) * speech_samples_per_frame,
                                             pending * speech_samples_per_frame);
            if (shortCustomVoice && allowEarlyStop) {
                // Inspect the already decoded PCM in order, keeping the two
                // quiet frames at the end of the emitted prefix.
                constexpr double speechPower = 0.000316227766; // -35 dBFS RMS
                constexpr double quietPower = 0.00001; // -50 dBFS RMS
                size_t quietCut = 0;
                unsigned loudRestartFrames = 0;
                double restartPower = 0;
                for (size_t offset = 0; offset < pcm.size(); offset += speech_samples_per_frame) {
                    const auto hint = endHints[offset / speech_samples_per_frame];
                    if (hint == EndHint::Near) endHint = inspectedFrames;
                    if (hint != EndHint::None) rankedEnd = inspectedFrames;
                    if (hint == EndHint::BriefPause) briefPauseEnd = inspectedFrames;
                    double sum = 0;
                    for (float value : pcm.subspan(offset, speech_samples_per_frame)) {
                        sum += double(value) * value;
                    }
                    const double power = sum / speech_samples_per_frame;
                    heardSpeech |= power >= speechPower;
                    quietFrames = power <= quietPower ? quietFrames + 1 : 0;
                    if (endHint && inspectedFrames - endHint < endHintFrames && heardSpeech &&
                        quietFrames >= quietFramesRequired) {
                        emit(pcm.first(offset + speech_samples_per_frame));
                        return true;
                    }
                    if (m.int8) {
                        // A weaker EOS hint needs an established utterance, a
                        // longer quiet gap and a distinct, louder restart.
                        // Only use lookahead already present in this PCM block.
                        constexpr unsigned restartQuietFrames = 3, restartLookaheadFrames = 3;
                        constexpr double minRestartPower = 0.001; // -30 dBFS RMS
                        // For a two-frame gap, require a stronger ranked
                        // EOS hint immediately before the first quiet frame.
                        const bool briefPause = quietFrames == quietFramesRequired && briefPauseEnd &&
                            inspectedFrames - briefPauseEnd == quietFrames;
                        if ((quietFrames >= restartQuietFrames || briefPause) && rankedEnd &&
                            inspectedFrames - rankedEnd <= 5 && heardSpeech) {
                            quietCut = offset + speech_samples_per_frame;
                            restartPower = std::max(minRestartPower, 2 * speechPeak);
                            loudRestartFrames = 0;
                        }
                        if (quietCut && offset >= quietCut) {
                            const size_t lookahead = (offset - quietCut) / speech_samples_per_frame;
                            if (lookahead >= restartLookaheadFrames) {
                                quietCut = 0;
                            } else {
                                loudRestartFrames = power >= restartPower ? loudRestartFrames + 1 : 0;
                                if (loudRestartFrames == 2) {
                                    emit(pcm.first(quietCut));
                                    return true;
                                }
                            }
                        }
                        speechPeak = std::max(speechPeak, power);
                    }
                    ++inspectedFrames;
                }
            }
            emit(pcm);
            pending = 0;
            return false;
        };
        for (unsigned step = 0; step < speech_step_limit; step++) {
            if (cancelled && cancelled->load()) return;
            m.start();
            auto x = m.transformer(m.upload(in, 2048), "talker.model", m.talker, pos, speech_context, paragraphStart,
                                   immutablePrefix);
            pos += x.n;
            const bool allowEnd = step >= speech_min_frames && (!paragraphStart || textIndex >= t.n);
            auto logits = m.talkerLogits(x, allowEnd);
            m.sync();
#ifdef KS_EMBEDDED_TTS
            if (step == 0 && clone && immutablePrefix.empty()) m.saveClonePrefix(*clone, reusableRows);
#endif
            Frame f{};
            EndHint hint = EndHint::None;
            f[0] = m.sample(logits, &history, allowEnd, {},
                            shortCustomVoice && step >= minShortFrames ? &hint : nullptr);
            if (shortCustomVoice) endHints[pending] = hint;
            if (f[0] == speech_codec_eos) {
                flush(false);
                if (continuation) continuation->position = pos;
                return;
            }
            history.insert(f[0]);
            in = m.predict(f, x);
            TTS::add(in, textRow(textIndex++));
            codes.push_back(f);
            // Send a short first block, then grow only once playback has a lead.
            // The CLI keeps its established chunk boundaries.
            unsigned block = step < 4 ? 4 : 8;
            if (m.int8) {
                block = step < 4 ? 2 : step < 8 ? 4 : 8;
            }
#ifdef KS_EMBEDDED_TTS
            else {
                block = step < 20 ? 4 : 6;
            }
#endif
            if (++pending == block && flush(true)) {
                if (continuation) continuation->position = pos;
                return;
            }
        }
        throw std::runtime_error("Qwen3-TTS generation limit exceeded");
    }

    void synthesize(TTS& m, const QwenTokenizer& tokenizer, const S& text, unsigned language, bool chinese,
                    unsigned id, std::span<const float> ref, const S& transcript,
                    const std::function<void(std::span<const float>)>& emit,
                    const std::atomic_bool* cancelled = nullptr, SpeechContinuation* continuation = nullptr,
                    unsigned samplingSeed = speech_default_seed, unsigned contextBudget = speech_context) {
        const auto prepared = prepareSpeechConditioning(text, chinese);
        if (continuation) continuation->resets = 0;
        const auto prepareContext = [&](size_t bytes) {
            if (!continuation) return;
            const auto reserve = speechContextReserve(bytes, contextBudget);
            if (continuation->position && continuation->language == language && continuation->speaker == id &&
                continuation->position <= contextBudget - reserve) return;
            m.talker = Cache(speech_talker.layers);
            // The retired cache cannot remain in the scratch pool while the
            // first paragraph of the next context allocates its own buffers.
            m.freeBuffers.clear();
            m.cached = 0;
            continuation->position = 0;
            continuation->language = language;
            continuation->speaker = id;
            ++continuation->resets;
        };
        prepareContext(prepared.size());
        const auto speak = [&](std::string_view segment) {
            m.random.seed(samplingSeed);
            generate(m, tokenizer, segment, language, id, ref, transcript, emit, cancelled, continuation);
            if (!continuation) m.talker = Cache(speech_talker.layers);
            m.predictor = Cache(speech_predictor.layers);
            m.freeBuffers.clear();
            m.cached = 0;
        };
        const bool splitForContext = continuation && speechContextReserve(prepared.size(), speech_context) == speech_context;
        if ((!m.prepacked && !splitForContext) || prepared.size() <= speech_segment_bytes) {
            speak(prepared);
            return;
        }
        ensure(json::valid_utf8(prepared), "Invalid Qwen UTF-8 input");
        const auto segments = speechSegments(prepared);
        ensure(!segments.empty(), "Invalid speech text");
        for (auto segment : segments) {
            if (cancelled && cancelled->load()) return;
            if (continuation && continuation->position > contextBudget - speechContextReserve(segment.size(), contextBudget)) {
                prepareContext(segment.size());
            }
            speak(segment);
        }
    }
} // namespace
void speech(const std::filesystem::path& root, const S& text, unsigned language, bool chinese, unsigned id,
            std::span<const float> ref, const S& transcript, const std::function<void(std::span<const float>)>& emit, bool packed,
            unsigned samplingSeed, SpeechContinuation* continuation) {
    auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
    // The dedicated worker is bound to one verified snapshot. Any exception
    // terminates it, so a partially encoded stream is never reused.
    static const auto snapshot = root;
    static const bool snapshotPacked = packed;
    ensure(root == snapshot && packed == snapshotPacked, "Speech checkpoint changed");
    ensure(!packed || (ref.empty() && transcript.empty()), "INT8 speech requires CustomVoice");
    static auto tokenizer = QwenTokenizer::load_qwen3_vl(root);
    ensure(bool(tokenizer), "Invalid Qwen tokenizer");
    static TTS model = [&] {
        TTS next(root, packed ? speech_int8_file : "model.safetensors");
        if (packed) next.validatePacked();
        return next;
    }();
    try {
        synthesize(model, *tokenizer, text, language, chinese, id, ref, transcript, emit, nullptr, continuation, samplingSeed);
    } catch (...) {
        // A failed batch skips sync(). The static model must not retain its
        // inner pool past the request pool or submit a partially encoded buffer.
        model.commands = nullptr;
        model.pool.reset();
        throw;
    }
}
} // namespace engine::gpu

#if defined(KS_EMBEDDED_TTS) || defined(KS_TTS_SESSION)
#include "speech_session.inc"
#endif
