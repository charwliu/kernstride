#include <fstream>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <barrier>
#include <unistd.h>
#include "kernstride/inference.hpp"

using namespace kernstride;
namespace fs = std::filesystem;
template <class T>
T take(Result<T> r) {
    if (!r) {
        throw std::runtime_error(r.error().message);
    }
    return std::move(*r);
}

int main(int argc, char** argv) try {
    if (argc != 2) {
        return 2;
    }
    auto model = take(Model::openSpeech(argv[1]));
    if (!model.descriptor().json.contains("speech.recognize") || model.prepare(ChatRequest::text("test")) ||
        model.prepare(SpeechSynthesisRequest{""}) || model.prepare(SpeechSynthesisRequest{"test", "en-US", "", 3}) ||
        model.prepare(SpeechRecognitionRequest{"/dev/null"})) {
        return 3;
    }
    auto malformed = model.prepare(SpeechSynthesisRequest{"hello \xff", "zh-CN"});
    if (malformed || malformed.error().code != 400) {
        throw std::runtime_error("Invalid UTF-8 reached speech synthesis");
    }
    std::string scratch = fs::temp_directory_path() / "ks-test-XXXXXX";
    if (!mkdtemp(scratch.data())) {
        return 4;
    }
    struct Cleanup {
        fs::path path;
        ~Cleanup() {
            std::error_code ec;
            fs::remove_all(path, ec);
        }
    } root{scratch};
    auto output = root.path / "test.wav";
    SpeechSynthesisRequest file{"你好，欢迎使用语音识别。", "zh-CN", "", 1., output};
    auto p = take(model.prepare(file));
    auto q = take(model.prepare(SpeechSynthesisRequest{"你好，欢迎使用语音识别。"}));
    if (p.audioFormat().audio_frames || !p.estimatedBytes() || Runtime::admit(p, "session")) {
        return 5;
    }
    {
        auto pending = take(model.prepare(SpeechSynthesisRequest{"即时撤销许可"}));
        auto revoked = take(Runtime::admit(pending));
        pending.cancel();
        if (Runtime::begin(pending, std::move(revoked))) {
            return 33;
        }
        // Keep the revoked handle alive. The slot must already be available.
        Permit held(ks_admit_for(q.handle.get(), nullptr, 40));
        if (!held.handle || Runtime::admit(p)) {
            return 30;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        auto next = take(Runtime::admit(p));
        if (Runtime::begin(q, std::move(held))) {
            return 31;
        }
        std::barrier start(3);
        KSGeneration* results[2]{};
        auto begin = [&](int n) {
            start.arrive_and_wait();
            results[n] = ks_begin(p.handle.get(), next.handle.get());
        };
        std::jthread a(begin, 0), b(begin, 1);
        start.arrive_and_wait();
        a.join();
        b.join();
        if (bool(results[0]) == bool(results[1])) {
            return 32;
        }
        ks_generation_close(results[0] ? results[0] : results[1]);
    }
    auto permit = take(Runtime::admit(p));
    if (Runtime::admit(q) || Runtime::begin(q, std::move(permit))) {
        return 6;
    }
    auto cancelled = take(Runtime::begin(p, std::move(permit)));
    if (Runtime::begin(p, std::move(permit))) {
        return 7;
    }
    cancelled.cancel();
    cancelled.cancel();
    if (!Runtime::admit(q)) return 33;
    auto event = cancelled.next();
    if (event || event.error().code != 499 || fs::exists(output)) {
        return 8;
    }
    auto stream = take(Runtime::begin(q, take(Runtime::admit(q))));
    if (!take(stream.next()).contains("speech.audio")) {
        return 9;
    }
    stream.cancel();
    if (!Runtime::admit(p)) return 34;
    event = stream.next();
    if (event || event.error().code != 499) {
        return 10;
    }
    // Cancel during file output, after the worker has delivered actual PCM.
    auto longFile = file;
    for (int i = 0; i < 100; ++i) {
        longFile.text += file.text;
    }
    auto pending = take(model.prepare(longFile));
    auto writing = take(Runtime::begin(pending, take(Runtime::admit(pending))));
    std::jthread interrupt([&](std::stop_token stop) {
        while (!stop.stop_requested()) {
            std::error_code ec;
            for (const auto& item : fs::directory_iterator(root.path, ec)) {
                if (item.path().filename().string().starts_with(".ks-audio-") && item.file_size(ec) > 44 && !ec) {
                    writing.cancel();
                    return;
                }
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
    });
    auto aborted = writing.next();
    interrupt.request_stop();
    interrupt.join();
    if (aborted || aborted.error().code != 499 || !fs::is_empty(root.path)) {
        return 16;
    }
    auto gen = take(Runtime::begin(p, take(Runtime::admit(p))));
    if (!take(gen.next()).contains("speech.completed") || gen.next()) {
        return 11;
    }
    auto locked = take(model.prepare(SpeechRecognitionRequest{output}));
    if (!locked.audioFormat().audio_frames || locked.estimatedBytes() <= p.estimatedBytes()) {
        return 12;
    }
    std::ofstream(output) << "corrupt";
    if (model.prepare(SpeechRecognitionRequest{output})) {
        return 13;
    }
    auto asr = take(Runtime::begin(locked, take(Runtime::admit(locked))));
    std::string line;
    do {
        line = take(asr.next());
    }
    while (line.contains("speech.segment"));
    if (!line.contains("speech.completed") || !line.contains("语音识别")) {
        return 14;
    }
    auto race = take(Runtime::begin(p, take(Runtime::admit(p))));
    auto conflict = race.next();
    if (conflict || conflict.error().code != 409 || fs::file_size(output) != 7 ||
        std::distance(fs::directory_iterator(root.path), fs::directory_iterator{}) != 1) {
        return 15;
    }
    std::cout << "Speech permits, cancellation, input lifetime and exclusive publication passed\n";
}
catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
