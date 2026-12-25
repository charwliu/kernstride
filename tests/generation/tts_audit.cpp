// Test-only translation unit. KS_TTS_SAVE and KS_TTS_COMPARE take separate
// private directories for bitwise A/B. Report stage wall medians and
// per-layer wall and GPU times in ms. KS_TTS_DETAIL adds isolated convolution taps.
#include "model_lock.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <span>
#include <vector>
static std::vector<float> readFloats(const std::string& name) {
    std::ifstream file(name, std::ios::binary | std::ios::ate);
    auto n = file.tellg();
    if (n <= 0 || n % 4 || n > 256 * 1024 * 1024) {
        throw std::runtime_error(name);
    }
    std::vector<float> data(n / 4);
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(data.data()), n)) {
        throw std::runtime_error(name);
    }
    if (!std::ranges::all_of(data, [](float x) { return std::isfinite(x); }))
        throw std::runtime_error("Nonfinite " + name);
    return data;
}
namespace fs = std::filesystem;
static void checkDirectories() {
    auto save = std::getenv("KS_TTS_SAVE"), compare = std::getenv("KS_TTS_COMPARE");
    for (auto dir : {save, compare}) {
        if (dir && (!fs::is_directory(dir) || fs::equivalent(dir, ".")))
            throw std::runtime_error("Use dedicated TTS baseline directories outside the reference files");
    }
    if (save && compare && fs::equivalent(save, compare))
        throw std::runtime_error("TTS save and comparison directories coincide");
}

static void checkInputs(std::span<const float> window, std::span<const float> encoded,
                        std::span<const float> input, std::span<const float> cp) {
    if (encoded.empty() || encoded.size() % 16 || window.size() != std::min<size_t>(384, encoded.size()) ||
        !std::ranges::equal(window, encoded.first(window.size())) ||
        !std::ranges::all_of(encoded, [](float x) { return x >= 0 && x < 2048 && x == std::trunc(x); }))
        throw std::runtime_error("Invalid codec window or codebook");
    if (input.size() != 10 * 2048 || cp.size() != 2 * 2048 ||
        !std::ranges::equal(cp.first(2048), input.last(2048)))
        throw std::runtime_error("Invalid fixed Talker or Code Predictor input");
}

static double cosine(std::span<const float> a, std::span<const float> b) {
    auto dot = [](auto x, auto y) { return std::inner_product(x.begin(), x.end(), y.begin(), 0.0); };
    if (a.size() != b.size()) throw std::runtime_error("Speaker width mismatch");
    auto value = dot(a, b) / std::sqrt(dot(a, a) * dot(b, b));
    if (!std::isfinite(value)) throw std::runtime_error("Invalid speaker embedding");
    return value;
}

static bool valid = true;
static bool rawReference = false;
static void compareBits(const std::string& name, std::span<const float> v) {
    if (auto dir = std::getenv("KS_TTS_COMPARE")) {
        auto baseline = readFloats(std::string(dir) + "/" + name);
        if (baseline.size() != v.size() || std::memcmp(v.data(), baseline.data(), v.size_bytes()) != 0) {
            throw std::runtime_error("Bitwise mismatch " + name);
        }
    }
    if (auto dir = std::getenv("KS_TTS_SAVE")) {
        // Exclusive creation also protects individual aliased files in distinct directories.
        std::ofstream file(fs::path(dir) / name, std::ios::binary | std::ios::noreplace);
        file.write(reinterpret_cast<const char*>(v.data()), v.size_bytes());
        file.close();
        if (!file) throw std::runtime_error("Cannot create baseline " + name);
    }
}
static void compareAudio(const std::string& name, std::span<const float> v) {
    compareBits(name, v);
    auto r = readFloats(name);
    if (rawReference && v.size() > r.size() &&
        (name == "pcm" || name.starts_with("wave.") || name.starts_with("up."))) {
        std::cout << "length-mismatch " << name << " " << v.size() << " " << r.size() << std::endl;
        valid = false;
        v = v.first(r.size());
    }
    if (v.size() != r.size()) {
        throw std::runtime_error("Size mismatch " + name);
    }
    double a = 0, b = 0, c = 0, e = 0, m = 0;
    unsigned same = 0;
    for (unsigned i = 0; i < v.size(); i++) {
        double x = v[i], y = r[i], d = x - y;
        if (!std::isfinite(d)) {
            throw std::runtime_error("Nonfinite " + name);
        }
        a += x * x;
        b += y * y;
        c += x * y;
        e += d * d;
        m = std::max(m, std::abs(d));
        same += x == y;
    }
    double cosine = c / std::sqrt(a * b), relative = std::sqrt(e / b);
    std::cout << "diff " << name << " " << cosine << " " << relative << " " << m << " " << same << "/" << r.size()
              << std::endl;
    double limit = name == "projection" ? 0.004 : name.starts_with("speaker") || name == "mel" ? 0.001 : 0.0002;
    valid &= name == "encode" ? same == r.size() : cosine > 0.99999 && relative < limit;
}
#define KS_TTS_AUDIT
#include "qwen/speech.cpp"

static void checkHalfKV() {
    using namespace engine::gpu;
    AudioTensor gpu;
    std::mt19937 random(42);
    std::uniform_real_distribution<float> value(-2, 2);
    auto input = [&](unsigned rows, unsigned width) {
        AudioTensor::F data(size_t(rows) * width);
        for (auto& x : data) x = value(random);
        return gpu.upload(data, width);
    };
    constexpr unsigned dim = 128, heads = 16, kvHeads = 8, width = kvHeads * dim;
    for (auto [position, rows, history, capacity, budget, expectedCapacity] :
         {std::array{0u, 10u, 0u, 0u, 3072u, 16u},
          {1023u, 2u, 784u, 1024u, 3072u, 3072u},
          {3069u, 3u, 2580u, 3072u, 3072u, 3072u},
          {1023u, 2u, 784u, 1024u, 4096u, 2048u},
          {2047u, 2u, 1650u, 2048u, 4096u, 4096u},
          {4093u, 3u, 3380u, 4096u, 4096u, 4096u}}) {
        const auto q = input(rows, heads * dim), k = input(rows, width), v = input(rows, width);
        AudioTensor::KV full{input(position + rows, width), input(position + rows, width)};
        AudioTensor::KV::Compact half;
        gpu.start();
        if (position) {
            const auto bytes = size_t(capacity) * width * sizeof(uint16_t);
            half = {gpu.buffer(bytes), gpu.buffer(bytes), capacity};
            gpu.run("audio_store_half", {full.key.buf(), half.key}, {0}, size_t(position) * width);
            gpu.run("audio_store_half", {full.value.buf(), half.value}, {0}, size_t(position) * width);
        }
        auto compact = gpu.attentionHalfKV(q, k, v, half, position, speech_context, speech_talker.rope_theta,
                                           speech_context, history, budget);
        auto reference = gpu.attention(q, k, v, full, position, speech_context, dim, speech_talker.rope_theta,
                                       speech_context, {}, {}, history);
        gpu.sync();

        const auto expectedBytes = size_t(expectedCapacity) * width * sizeof(uint16_t);
        ensure(half.capacity == expectedCapacity && half.key->length() == expectedBytes &&
                   half.value->length() == expectedBytes,
               "Compact Talker KV allocation exceeded its expected capacity");
        double maximum = 0, squareError = 0, squareReference = 0;
        for (size_t i = 0; i < size_t(rows) * heads * dim; ++i) {
            const double expected = reference.data()[i], error = compact.data()[i] - expected;
            ensure(std::isfinite(error), "Nonfinite compact attention");
            maximum = std::max(maximum, std::abs(error));
            squareError += error * error;
            squareReference += expected * expected;
        }
        const auto relative = std::sqrt(squareError / squareReference);
        std::cout << "FP16 Talker KV at " << position << " budget " << budget << " capacity " << half.capacity << " max " << maximum
                  << " relative RMS " << relative << std::endl;
        ensure(maximum < 0.001 && relative < 0.001, "FP16 Talker KV differs from the FP32 reference");
    }
}

static void checkTiledAttention() {
    using namespace engine::gpu;
    AudioTensor gpu;
    std::mt19937 random(42);
    std::uniform_real_distribution<float> value(-2, 2);
    auto input = [&](unsigned rows, unsigned width) {
        AudioTensor::F data(size_t(rows) * width);
        for (auto& x : data) x = value(random);
        return gpu.upload(data, width);
    };
    constexpr unsigned dim = 128, heads = 16, kvHeads = 8;
    for (auto [position, rows, window] : {std::array{511u, 2u, speech_context}, {4096u, 1u, speech_context},
                                          {8701u, 3u, speech_context}, {8193u, 3u, 519u}}) {
        const auto q = input(rows, heads * dim);
        AudioTensor::KV cache{input(position + rows, kvHeads * dim), input(position + rows, kvHeads * dim)};
        const auto k = input(rows, kvHeads * dim), v = input(rows, kvHeads * dim);

        gpu.start();
        auto tiled = gpu.attention(q, k, v, cache, position, speech_context, dim, speech_talker.rope_theta, window);
        gpu.sync();
        auto query = gpu.allocate(q.n, q.c), serial = gpu.allocate(q.n, q.c);
        gpu.start();
        gpu.run("audio_rope", {q.buf(), query.buf()},
                {dim, heads, position, speech_talker.rope_theta | 0x80000000u}, q.n * q.c / 2);
        gpu.run("audio_causal", {query.buf(), cache.key.buf(), cache.value.buf(), serial.buf()},
                {dim | (window << 8), heads, kvHeads, position}, rows * heads * 32);
        gpu.sync();

        double maximum = 0, squareError = 0, squareReference = 0;
        for (size_t i = 0; i < size_t(rows) * heads * dim; ++i) {
            const double reference = serial.data()[i], error = tiled.data()[i] - reference;
            ensure(std::isfinite(error), "Nonfinite tiled attention");
            maximum = std::max(maximum, std::abs(error));
            squareError += error * error;
            squareReference += reference * reference;
        }
        const auto relative = std::sqrt(squareError / squareReference);
        std::cout << "tiled causal attention " << position << " rows " << rows << " window " << window << " max " << maximum
                  << " relative RMS " << relative << std::endl;
        ensure(maximum < 2e-5 && relative < 3e-5, "Tiled attention differs from causal reference");
    }
}

int main(int argc, char** argv) try {
    using namespace engine::gpu;
    rawReference = argc == 3 && std::string_view(argv[2]) == "--raw";
    const bool pairs = argc == 7 && std::string_view(argv[2]) == "--speaker-pairs";
    if (argc != 2 && !rawReference && !pairs) {
        return 2;
    }
    checkDirectories();
    if (argc == 2 && std::string_view(argv[1]) == "--check-fixture") {
        checkInputs(readFloats("window"), readFloats("encode"), readFloats("input"), readFloats("cp"));
        return 0;
    }
    auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
    if (argc == 2 && std::string_view(argv[1]) == "--check-tiled-attention") {
        checkTiledAttention();
        return 0;
    }
    if (argc == 2 && std::string_view(argv[1]) == "--check-half-kv") {
        checkHalfKV();
        return 0;
    }
    ks_test::ModelLock model_lock;
    TTS t(argv[1]);
    if (pairs) {
        auto speaker = [&](const char* file) {
            auto pcm = readFloats(file);
            ensure(pcm.size() >= 24000 && pcm.size() <= 30 * 24000, "Expected 1-30s of 24kHz PCM");
            return t.speaker(pcm);
        };
        auto a = speaker(argv[3]), b = speaker(argv[4]), x = speaker(argv[5]), y = speaker(argv[6]);
        std::cout << "speaker matched " << cosine(a, x) << " " << cosine(b, y)
                  << " crossed " << cosine(a, y) << " " << cosine(b, x) << std::endl;
        return 0;
    }
    auto samples = readFloats("samples"), w = readFloats("window");
    auto input = readFloats("input"), predictor = readFloats("cp");
    checkInputs(w, readFloats("encode"), input, predictor);
    Codes codes(w.size() / 16);
    for (unsigned i = 0; i < w.size(); i++) {
        codes[i / 16][i % 16] = unsigned(w[i]);
    }
    AudioTensor::F text;
    for (auto id : {151644, 77091, 198, 151671, 151672, 151673, 151671, 151672, 198, 77091}) {
        auto row = t.embedding(id, -1);
        text.insert(text.end(), row.begin(), row.end());
    }
    auto x = t.upload(input, 2048), cp = t.upload(predictor, 2048);
    auto first = t.upload(t.embedding(2149), 2048);
    std::map<S, std::vector<double>> timings;
    for (unsigned i = 0; i <= 11; i++) {
        t.tracing = !i;
        t.profile = i > 6;
        using Clock = std::chrono::steady_clock;
        auto measure = [&](S key, auto f) {
            auto start = Clock::now();
            t.last = start;
            auto y = f();
            double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
            if (!i) {
                compareAudio(key, y);
            } else if (i > 1 && !t.profile) {
                timings[key].push_back(ms);
            }
        };
        auto gpu = [&](S key, auto f) {
            t.start();
            measure(key, [&] {
                auto y = f();
                t.sync();
                return AudioTensor::F(y.data(), y.data() + size_t(y.n) * y.c);
            });
        };
        gpu("projection", [&] {
            return t.fc(
                t.point(t.fc(t.upload(text, 2048), "talker.text_projection.linear_fc1", true), AudioTensor::Silu),
                "talker.text_projection.linear_fc2",
                true);
        });
        gpu("talk", [&] { return t.fc(t.transformer(x, "talker.model", t.talker, 0, 8704), "talker.codec_head"); });
        gpu("predict", [&] {
            return t.fc(t.transformer(t.fc(cp, "talker.code_predictor.small_to_mtp_projection", true),
                                      "talker.code_predictor.model",
                                      t.predictor,
                                      0,
                                      16),
                        "talker.code_predictor.lm_head.0");
        });
        if (t.model.tensors.contains("speaker_encoder.fc.weight")) {
            measure("speaker", [&] { return t.speaker(samples); });
        }
        measure("encode", [&] {
            auto frames = t.encode(samples);
            AudioTensor::F f;
            for (auto frame : frames) {
                f.insert(f.end(), frame.begin(), frame.end());
            }
            return f;
        });
        TTS::Stream stream;
        gpu("pcm", [&] { return t.decode(codes, stream, codes.size()); });
        if (!t.profile) {
            t.tracing = false;
            gpu("talkStep",
                [&] { return t.fc(t.transformer(first, "talker.model", t.talker, x.n, 8704), "talker.codec_head"); });
            gpu("predictStep", [&] {
                return t.fc(t.transformer(t.fc(first, "talker.code_predictor.small_to_mtp_projection", true),
                                          "talker.code_predictor.model",
                                          t.predictor,
                                          cp.n,
                                          16),
                            "talker.code_predictor.lm_head.1");
            });
        }
    }
    for (auto& [key, times] : timings) {
        ensure(times.size() == 5, "Expected five measurements after warmup");
        std::ranges::sort(times);
        std::cout << "median_ms " << key << " " << times[2] << std::endl;
    }
    if (std::getenv("KS_TTS_DETAIL")) {
        t.detail = t.profile = true;
        for (int i = 0; i < 5; i++) {
            t.last = std::chrono::steady_clock::now();
            t.encode(samples);
        }
        for (int i = 0; i < 5; i++) {
            TTS::Stream stream;
            t.start();
            t.last = std::chrono::steady_clock::now();
            t.decode(codes, stream, codes.size());
            t.sync();
        }
    }
    if (t.spectrumBasis.get()) {
        auto basis = static_cast<const float*>(t.spectrumBasis->contents());
        for (unsigned j = 0; j < 1024; ++j) {
            double angle = 2 * M_PI * j / 1024, hann = 0.5 * (1 - std::cos(angle));
            for (unsigned f = 0; f <= 512; ++f) {
                float expected[] = {float(hann * std::cos(angle * f)), float(hann * std::sin(angle * f))};
                ensure(std::memcmp(basis + 2 * (1024 * f + j), expected, sizeof(expected)) == 0,
                       "Hann STFT basis changed");
            }
        }
    }
    if (rawReference) {
        return valid ? 0 : 1;
    }
    TTS::Stream stream;
    auto full = readFloats("pcm");
    t.profile = false;
    ensure(full.size() == codes.size() * 1920, "PCM frame count");
    for (unsigned done = 0; done < codes.size();) {
        unsigned n = std::min<unsigned>(done ? 8 : 4, codes.size() - done);
        t.start();
        auto y = t.decode(std::span(codes).first(done + n), stream, n);
        t.sync();
        ensure(y.c == 1 && y.n >= n * 1920, "short stream output");
        auto p = y.data() + y.n - n * 1920;
        compareBits("stream." + std::to_string(done), {p, n * 1920});
        double maxError = 0;
        for (unsigned i = 0; i < 1920 * n; i++) {
            ensure(std::isfinite(p[i]), "Nonfinite PCM");
            maxError = std::max(maxError, double(std::abs(p[i] - full[done * 1920 + i])));
        }
        std::cout << "stream " << done << " " << maxError << std::endl;
        valid &= maxError < 0.0002;
        done += n;
    }
    return valid ? 0 : 1;
}
catch (const std::exception& e) {
    std::cerr << e.what() << std::endl;
    return 2;
}
