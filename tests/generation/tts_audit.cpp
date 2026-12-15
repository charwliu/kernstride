// Test-only translation unit. KS_TTS_SAVE and KS_TTS_COMPARE take separate
// private directories for bitwise A/B. Stage/layer output ends in wall ms
// and Metal command-buffer ms. KS_TTS_DETAIL adds isolated convolution taps.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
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
    return data;
}
static bool valid = true;
static bool rawReference = false;
static void compareBits(const std::string& name, std::span<const float> v) {
    if (auto dir = std::getenv("KS_TTS_SAVE")) {
        std::ofstream file(std::string(dir) + "/" + name, std::ios::binary);
        if (!file.write(reinterpret_cast<const char*>(v.data()), v.size_bytes())) {
            throw std::runtime_error(name);
        }
    }
    if (auto dir = std::getenv("KS_TTS_COMPARE")) {
        auto baseline = readFloats(std::string(dir) + "/" + name);
        if (baseline.size() != v.size() || std::memcmp(v.data(), baseline.data(), v.size_bytes()) != 0) {
            throw std::runtime_error("Bitwise mismatch " + name);
        }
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
int main(int argc, char** argv) try {
    using namespace engine::gpu;
    rawReference = argc == 3 && std::string_view(argv[2]) == "--raw";
    if (argc != 2 && !rawReference) {
        return 2;
    }
    auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
    TTS t(argv[1]);
    auto samples = readFloats("samples"), w = readFloats("window");
    ensure(w.size() % 16 == 0 && w.size() <= 384, "Invalid codes");
    Codes codes(w.size() / 16);
    for (unsigned i = 0; i < w.size(); i++) {
        ensure(w[i] >= 0 && w[i] < 2048, "Invalid ID");
        codes[i / 16][i % 16] = unsigned(w[i]);
    }
    AudioTensor::F text;
    for (auto id : {151644, 77091, 198, 151671, 151672, 151673, 151671, 151672, 198, 77091}) {
        auto row = t.embedding(id, -1);
        text.insert(text.end(), row.begin(), row.end());
    }
    auto x = t.upload(readFloats("input"), 2048), cp = t.upload(readFloats("cp"), 2048);
    auto first = t.upload(t.embedding(2149), 2048);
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
            } else if (!t.profile) {
                std::cout << key << " " << ms << " " << t.gpuMs << std::endl;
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
