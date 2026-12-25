#pragma once
#include <bit>
#include <cmath>
#include <memory>
#include <span>
#include <vector>
#include "tensor_vision.hpp"
namespace engine::gpu {
// Recycle time-major tensors after their last encoded consumer. Command
// encoders use tracked resources on a single serial queue.
struct AudioTensor : VisionTensor {
    using F = std::vector<float>;
    using B = std::shared_ptr<Buffer>;
    struct X {
        B storage;
        unsigned n = 0, c = 0;
        Buffer buf() const {
            return *storage;
        }
        float* data() const {
            return static_cast<float*>(buf()->contents());
        }
    };
    std::multimap<size_t, Buffer> freeBuffers;
    size_t cached = 0;
    NS::SharedPtr<NS::AutoreleasePool> pool;
    void start() {
        pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        begin();
    }
    void sync() {
        runtime::DeviceTurn turn;
        finish();
        pool.reset();
    }
    X allocate(unsigned n, unsigned c) {
        size_t bytes = size_t(n) * c * 4;
        ensure(n && n < 1048576 && c && c <= 16384 && bytes <= 256 * 1024 * 1024, "Audio tensor extent");
        Buffer b;
        auto it = freeBuffers.lower_bound(bytes);
        if (it != freeBuffers.end() && it->first <= bytes * 2) {
            cached -= it->first;
            b = std::move(it->second);
            freeBuffers.erase(it);
        } else {
            b = buffer(bytes);
        }
        return {B(new Buffer(std::move(b)),
                  [this](Buffer* p) {
                      auto bytes = (*p)->length();
                      if (cached + bytes <= 512 * 1024 * 1024) {
                          freeBuffers.emplace(bytes, std::move(*p));
                          cached += bytes;
                      }
                      delete p;
                  }),
                n,
                c};
    }
    X upload(std::span<const float> a, unsigned c) {
        ensure(c && a.size() % c == 0, "Audio input extent");
        // CPU writes must never recycle storage still referenced by pending work.
        auto b = buffer(a.size_bytes());
        std::memcpy(b->contents(), a.data(), a.size_bytes());
        return {std::make_shared<Buffer>(b), unsigned(a.size() / c), c};
    }
    enum Operation : unsigned {
        Add,
        ScaledAdd,
        Silu,
        SwiGLU,
        Gelu,
        Relu,
        Elu,
        Snake,
        Bias,
        SigmoidGate,
        Tanh
    };
    X point(X x, Operation op, X other = {nullptr, 0, 0}, Buffer scale = {}) {
        auto y = allocate(x.n, x.c);
        if (other.storage) {
            ensure(other.c == x.c && other.n == ((op == Snake || op == Bias || op == SigmoidGate) ? 1 : x.n),
                   "Audio broadcast");
        }
        run("audio_point",
            {x.buf(), other.storage ? other.buf() : x.buf(), scale.get() ? scale : x.buf(), y.buf()},
            {x.c, op},
            x.n * x.c);
        return y;
    }
    X denseBF16(X x, const Buffer& w, unsigned out, size_t offset, bool lastRow = false) {
        const size_t inputOffset = lastRow ? size_t(x.n - 1) * x.c * sizeof(float) : 0;
        auto y = allocate(lastRow ? 1 : x.n, out);
        run("audio_dense", {x.buf(), w, y.buf()}, {x.c, y.c}, size_t(y.n) * y.c * 32,
            128, 0, 0, {}, offset, inputOffset);
        return y;
    }
    X normRows(X x, Buffer w, Buffer b, unsigned width, float eps) {
        ensure(width && x.c % width == 0, "Audio normalization");
        auto y = allocate(x.n, x.c);
        run("audio_norm",
            {x.buf(), w, b.get() ? b : w, y.buf()},
            {width, unsigned(bool(b.get())), std::bit_cast<unsigned>(eps)},
            x.n * x.c / width * 32);
        return y;
    }
    // Store only one immutable GPU layout per filter. Short rows read the
    // same panels with the original SIMD reduction instead of duplicating weights.
    struct ConvFilter {
        Buffer data;
        unsigned channels, outputs, taps;
        bool transposed, depthwise, packed;
    };
    ConvFilter prepareConv(const Buffer& w, unsigned c, unsigned out, unsigned k, bool tr, bool dw) {
        ensure(c && out && k && k <= 32 && w->length() == size_t(out) * (dw ? 1 : c) * k * 4 &&
                   (!dw || (!tr && c == out)) && w->length() / 4 <= UINT32_MAX,
               "Audio filter shape");
        ConvFilter filter{w, c, out, k, tr, dw, !dw && c % 8 == 0 && out % 16 == 0};
        if (filter.packed) {
            filter.data = buffer(w->length());
            run("audio_pack_conv", {w, filter.data}, {c, out, k, tr}, w->length() / 4);
        }
        return filter;
    }
    X convolution(X x, const ConvFilter& filter, Buffer b, unsigned stride = 1, unsigned dilation = 1,
                  bool centered = false, bool edge = false) {
        const auto& [w, c, out, k, tr, dw, packed] = filter;
        ensure(k >= stride && stride && dilation && dilation <= 255 && x.c == c && (!centered || x.n > k * dilation) &&
                   (!b.get() || b->length() == out * sizeof(float)),
               "Audio convolution");
        auto y = allocate(tr ? x.n * stride : (x.n + stride - 1) / stride, out);
        if (c == 1 && out % 8 == 0 && b.get() && stride == 1 && dilation == 1 && !tr && !centered && !edge) {
            run("audio_conv_mono", {x.buf(), w, b, y.buf()}, {1, out, k}, size_t(y.n) * out * 4);
            return y;
        }
        unsigned flags = stride | (dilation << 8) | (tr << 16) | (centered << 17) | (dw << 18) |
                         (unsigned(bool(b.get())) << 19) | ((x.n & 4095) << 20);
        bool tile = packed && y.n >= 8;
        unsigned rows = tr ? x.n : y.n;
        size_t groups = tile ? size_t((rows + 15) / 16) * (out / 16) * (tr ? stride : 1) : size_t(y.n) * out;
        run(tile ? "audio_conv_panel" : "audio_conv",
            {x.buf(), w, b.get() ? b : w, y.buf()},
            {x.c, out, k | (edge ? 256u : 0u) | (packed ? 512u : 0u) | ((x.n >> 12) << 16), flags},
            groups * 32);
        return y;
    }
    struct KV {
        X key, value;
        struct Compact {
            Buffer key, value;
            unsigned capacity = 0;
        } compact{};
    };
    void tiledAttention(X query, X output, const Buffer& keys, const Buffer& values, unsigned keyChannels,
                        unsigned pos, unsigned window, unsigned history, const char* kernel) {
        constexpr unsigned dim = 128, tileSize = 128;
        const unsigned attended = std::min(window, pos + query.n);
        const unsigned tiles = (attended + tileSize - 1) / tileSize;
        const unsigned queryHeads = query.n * query.c / dim;
        auto partial = allocate(queryHeads * tiles, dim + 2);
        run(kernel, {query.buf(), keys, values, partial.buf()},
            {tiles | (history << 8), window, keyChannels / dim, pos}, size_t(queryHeads / 2) * tiles * 32, 128);
        run("audio_causal_merge", {partial.buf(), output.buf()}, {tiles}, size_t(queryHeads) * 32, 128);
    }

    X attentionHalfKV(X q, X k, X v, KV::Compact& cache, unsigned pos, unsigned limit, unsigned theta,
                      unsigned window, unsigned history, unsigned budget, const KV::Compact* prefix = nullptr) {
        constexpr unsigned dim = 128;
        const unsigned prefixRows = prefix ? prefix->capacity : 0;
        ensure(q.c == 2 * k.c && k.c % dim == 0 && k.c == v.c && q.n == k.n && k.n == v.n &&
                   pos + k.n <= limit && prefixRows <= pos && pos - prefixRows <= cache.capacity &&
                   budget <= limit && (!prefix || (!history && pos < 65536)),
               "Compact Talker attention extent");
        const unsigned suffixPos = pos - prefixRows, needed = suffixPos + k.n;
        if (needed > cache.capacity) {
            unsigned capacity = std::min(limit - prefixRows, std::bit_ceil(std::max(16u, needed)));
            // Skip the last intermediate allocation below the retained budget
            // so less storage is live while copying the old prefix.
            if (pos + k.n <= budget && capacity + prefixRows > budget / 2) capacity = budget - prefixRows;
            const size_t bytes = size_t(capacity) * k.c * sizeof(uint16_t);
            KV::Compact next{buffer(bytes), buffer(bytes), capacity};
            if (suffixPos) {
                run("audio_copy_half", {cache.key, next.key}, {}, size_t(suffixPos) * k.c);
                run("audio_copy_half", {cache.value, next.value}, {}, size_t(suffixPos) * k.c);
            }
            // Persistent KV buffers bypass the scratch pool, including their
            // retired allocations after a copy or a paragraph reset.
            cache = std::move(next);
        }
        auto qr = allocate(q.n, q.c);
        run("audio_rope", {q.buf(), qr.buf()}, {dim, q.c / dim, pos, theta | 0x80000000u}, q.n * q.c / 2);
        run(prefix ? "audio_rope_store_half_suffix" : "audio_rope_store_half", {k.buf(), cache.key},
            {dim, k.c / dim, pos | (prefix ? suffixPos << 16 : 0), theta}, k.n * k.c / 2);
        run("audio_store_half", {v.buf(), cache.value}, {suffixPos * v.c}, v.n * v.c);
        auto output = allocate(q.n, q.c);
        if (prefix) {
            constexpr unsigned tileSize = 128;
            const unsigned tiles = (std::min(window, pos + q.n) + tileSize - 1) / tileSize;
            const unsigned heads = q.n * q.c / dim;
            auto partial = allocate(heads * tiles, dim + 2);
            run("audio_causal_tiles_half_prefix",
                {qr.buf(), cache.key, cache.value, partial.buf(), prefix->key, prefix->value},
                {tiles | (prefixRows << 8), window, k.c / dim, pos}, size_t(heads / 2) * tiles * 32, 128);
            run("audio_causal_merge", {partial.buf(), output.buf()}, {tiles}, size_t(heads) * 32, 128);
        } else {
            tiledAttention(qr, output, cache.key, cache.value, k.c, pos, window, history, "audio_causal_tiles_half");
        }
        return output;
    }

    X attention(X q, X k, X v, KV& cache, unsigned pos, unsigned limit, unsigned d, unsigned theta, unsigned window,
                Buffer qNorm = {}, Buffer kNorm = {}, unsigned history = 0) {
        ensure((d == 64 || d == 128) && q.c % k.c == 0 && k.c % d == 0 && k.c == v.c && q.n == k.n && k.n == v.n &&
                   pos + k.n <= limit,
               "Audio attention");
        ensure(!pos || (cache.key.n >= pos && cache.key.c == k.c && cache.value.n >= pos && cache.value.c == k.c),
               "Missing audio KV prefix");
        if (cache.key.n < pos + k.n) {
            // Keep the streaming codec's allocation proportional to live frames.
            unsigned capacity = std::min(limit, std::bit_ceil(std::max(16u, pos + k.n)));
            KV next{allocate(capacity, k.c), allocate(capacity, k.c)};
            if (pos) {
                run("audio_store", {cache.key.buf(), next.key.buf()}, {0}, pos * k.c);
                run("audio_store", {cache.value.buf(), next.value.buf()}, {0}, pos * k.c);
            }
            cache = std::move(next);
        }
        ensure(cache.key.n >= pos + k.n && cache.key.c == k.c, "Audio KV extent");
        auto qr = allocate(q.n, q.c), y = allocate(q.n, q.c);
        if (qNorm) {
            ensure(kNorm && q.n == 1 && d == 128, "Predictor Q/K normalization extent");
            run("audio_predictor_norm_rope_store",
                {q.buf(), k.buf(), v.buf(), qNorm, kNorm, qr.buf(), cache.key.buf(), cache.value.buf()},
                {q.c / d, k.c / d, pos, theta}, (q.c + 2 * k.c) / d * 32);
        } else {
            run("audio_rope", {q.buf(), qr.buf()}, {d, q.c / d, pos, theta | 0x80000000u}, q.n * q.c / 2);
            run("audio_rope", {k.buf(), cache.key.buf()}, {d, k.c / d, pos, theta}, k.n * k.c / 2);
            run("audio_store", {v.buf(), cache.value.buf()}, {pos * v.c}, v.n * v.c);
        }
        constexpr unsigned tileSize = 128;
        const unsigned attended = std::min(window, pos + q.n);
        if (d == 128 && q.c == 2 * k.c && (history || attended >= 4 * tileSize)) {
            tiledAttention(qr, y, cache.key.buf(), cache.value.buf(), k.c, pos, window, history, "audio_causal_tiles");
            return y;
        }
        const bool shortPredictor = qNorm && pos < window;
        const bool paired = shortPredictor && q.c == 2 * k.c;
        run(paired ? "audio_predictor_causal_pair" : shortPredictor ? "audio_predictor_causal" : "audio_causal",
            {qr.buf(), cache.key.buf(), cache.value.buf(), y.buf()},
            {d | (window << 8), q.c / d, k.c / d, pos},
            q.n * ((paired ? k.c : q.c) / d) * 32);
        return y;
    }
    Buffer spectrumBasis;
    X logMel(std::span<const float> pcm, unsigned bands) {
        ensure(pcm.size() > 1024 && pcm.size() <= 720000 && bands && bands <= 256, "Audio spectrum extent");
        if (!spectrumBasis.get()) {
            auto basis = buffer(513 * 1024 * 2 * sizeof(float));
            auto values = static_cast<float*>(basis->contents());
            std::array<double, 1024> cosine, sine, hann;
            for (unsigned j = 0; j < 1024; j++) {
                double a = 2 * M_PI * j / 1024;
                cosine[j] = std::cos(a);
                sine[j] = std::sin(a);
                hann[j] = 0.5 * (1 - cosine[j]);
            }
            for (unsigned f = 0; f < 513; f++) {
                for (unsigned j = 0; j < 1024; j++) {
                    unsigned k = (f * 1024 + j) * 2, phase = (f * j) & 1023;
                    double re = hann[j] * cosine[phase], im = hann[j] * sine[phase];
                    // Use the unreduced angle if argument reduction could move
                    // either coefficient across an FP32 rounding boundary.
                    auto sensitive = [](double v) { return float(v - 1e-12) != float(v + 1e-12); };
                    if (sensitive(re) || sensitive(im)) {
                        double angle = 2 * M_PI * j / 1024 * f;
                        re = hann[j] * std::cos(angle);
                        im = hann[j] * std::sin(angle);
                    }
                    values[k] = re;
                    values[k + 1] = im;
                }
            }
            spectrumBasis = std::move(basis);
        }
        F bank(bands * 513);
        auto hz = [&](unsigned i) { return 700 * (std::pow(1 + 12000. / 700, double(i) / (bands + 1)) - 1); };
        for (unsigned c = 0; c < bands; c++) {
            auto a = hz(c), b = hz(c + 1), d = hz(c + 2);
            for (unsigned f = 0; f < 513; f++) {
                double v = f * 24000. / 1024;
                bank[c * 513 + f] = std::max(0., std::min((v - a) / (b - a), (d - v) / (d - b)));
            }
        }
        auto x = upload(pcm, 1), s = allocate(x.n / 256 + 1, 513), y = allocate(s.n, bands);
        run("audio_spectrum", {x.buf(), spectrumBasis, s.buf()}, {x.n, s.n}, ((s.n + 3) / 4) * 513 * 32);
        run("audio_logmel", {s.buf(), upload(bank, 513).buf(), y.buf()}, {bands}, y.n * bands * 32);
        return y;
    }
    void slice(X x, X y, unsigned from, unsigned to, unsigned width) {
        ensure(x.n == y.n && width && from + width <= x.c && to + width <= y.c, "Audio slice extent");
        run("audio_slice", {x.buf(), y.buf()}, {width, x.c, y.c, from | (to << 16)}, x.n * width);
    }
    X stats(X x, bool context, X scores = {nullptr, 0, 0}) {
        bool weighted = bool(scores.storage);
        ensure(!weighted || (x.n == scores.n && x.c == scores.c), "Audio pooling extent");
        auto y = allocate(context ? x.n : 1, x.c * (context ? 3 : weighted ? 2 : 1));
        run("audio_stats",
            {x.buf(), weighted ? scores.buf() : x.buf(), y.buf()},
            {x.n, x.c, weighted, context},
            x.c * 32);
        return y;
    }
    void quantize(X x, Buffer book, Buffer counts, X ids, unsigned group) {
        unsigned n = counts->length() / 4;
        ensure(n && book->length() == size_t(n) * x.c * 4 && ids.n == x.n && group < ids.c, "Audio VQ extent");
        auto score = allocate(x.n, n);
        run("audio_distance", {x.buf(), book, counts, score.buf()}, {x.c, n, x.n}, ((x.n + 3) / 4) * n * 32);
        run("audio_quantize", {x.buf(), book, counts, score.buf(), ids.buf()}, {x.c, n, ids.c, group}, x.n * 32);
    }
};
} // namespace engine::gpu
