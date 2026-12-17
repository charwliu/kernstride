#include <boost/json.hpp>
#include <charconv>
#include <csignal>
#include <iostream>
#include <mach-o/dyld.h>
#include <set>
#include <thread>
#include "kernstride/inference.hpp"

namespace {
volatile std::sig_atomic_t interrupted = 0;
template <class T>
T take(kernstride::Result<T> result) {
    if (!result) {
        throw std::runtime_error(result.error().message);
    }
    return std::move(*result);
}
} // namespace

int speech_command(int argc, char** argv) {
    using namespace kernstride;
    using namespace std::string_view_literals;
    constexpr auto usage = "kernstride speech transcribe --input AUDIO [--locale zh-CN]\n"
                           "kernstride speech synthesize --text TEXT [--locale zh-CN] [--voice NAME_OR_ID] "
                           "[--speed 0.5..2] [--output NEW.wav]\n"
                           "kernstride speech synthesize --model QWEN3_TTS_DIR --text TEXT [--locale zh-CN] "
                           "[--voice NAME | --reference-audio FILE [--reference-text TEXT]] [--output NEW.wav]\n"
                           "Without --output, synthesis streams JSON lines with base64 mono PCM s16le.";
    try {
        if (argc < 3 || argv[argc - 1] == "--help"sv) {
            std::cout << usage << '\n';
            return 0;
        }
        bool recognize = argv[2] == "transcribe"sv;
        if (!recognize && argv[2] != "synthesize"sv) {
            throw std::invalid_argument(usage);
        }
        SpeechRecognitionRequest asr;
        SpeechSynthesisRequest tts;
        std::string checkpoint;
        std::set<std::string_view> seen;
        for (int i = 3; i < argc; i += 2) {
            std::string_view key = argv[i];
            if (!seen.insert(key).second || i + 1 >= argc || !*argv[i + 1]) {
                throw std::invalid_argument(usage);
            }
            std::string_view val = argv[i + 1];
            if (key == "--locale") {
                asr.locale = tts.locale = val;
            } else if (recognize && key == "--input") {
                asr.audio = val;
            } else if (!recognize && key == "--text") {
                tts.text = val;
            } else if (!recognize && key == "--output") {
                tts.output = val;
            } else if (!recognize && key == "--voice") {
                tts.voice = val;
            } else if (!recognize && key == "--model") {
                checkpoint = val;
            } else if (!recognize && key == "--reference-audio") {
                tts.referenceAudio = val;
            } else if (!recognize && key == "--reference-text") {
                tts.referenceText = val;
            } else if (!recognize && key == "--speed") {
                auto [end, ec] = std::from_chars(val.begin(), val.end(), tts.speed);
                if (ec != std::errc{} || end != val.end()) {
                    throw std::invalid_argument(usage);
                }
            } else {
                throw std::invalid_argument(usage);
            }
        }
        uint32_t size = 0;
        _NSGetExecutablePath(nullptr, &size);
        std::string path(size, '\0');
        if (_NSGetExecutablePath(path.data(), &size)) {
            throw std::runtime_error("Executable path");
        }
        auto model = take(checkpoint.empty() ? Model::openSpeech(path.c_str()) : Model::open(path.c_str(), checkpoint));
        auto request = take(model.prepare(recognize ? InferenceRequest(asr) : InferenceRequest(tts)));
        auto generation = take(Runtime::begin(request, take(Runtime::admit(request))));
        std::signal(SIGINT, [](int) { interrupted = 1; });
        std::signal(SIGTERM, [](int) { interrupted = 1; });
        std::signal(SIGPIPE, SIG_IGN);
        std::jthread monitor([&](std::stop_token stop) {
            while (!stop.stop_requested() && !interrupted) {
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            }
            if (interrupted) {
                generation.cancel();
            }
        });
        for (;;) {
            auto line = take(generation.next());
            if (!(std::cout << line << std::endl)) {
                throw std::runtime_error("Speech output closed");
            }
            if (boost::json::parse(line).at("type") == "speech.completed") {
                return 0;
            }
        }
    }
    catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return interrupted ? 130 : 1;
    }
}

#ifdef ENGINE_HAS_METAL_PROJECTION
#include <sys/resource.h>
#include "../src/runtime/worker_memory.hpp"
#include "server/native.hpp"
#include "speech.hpp"
int qwen_tts_worker() {
    using namespace ks;
    try {
        engine::runtime::memory.attach(true);
        uint64_t generation = 0;
        for (S line; std::getline(std::cin, line);) {
            auto q = j::parse(line).as_object();
            P root = field(q, "model");
            auto config = object(root / "config.json");
            const auto& cfg = config.at("talker_config").as_object();
            auto language = cfg.at("codec_language_id").as_object().at(field(q, "language")).to_number<unsigned>();
            S voice = field(q, "voice");
            unsigned id = 0;
            std::vector<float> ref;
            const bool clone = field(config, "tts_model_type") == "base";
            check(clone == (voice == "clone"), "voice");
            if (clone) {
                auto path = field(q, "reference") + ".pcm";
                auto size = fs::file_size(path);
                check(size >= 96000 && size <= 2880000 && size % 4 == 0, "reference PCM length");
                ref.resize(size / 4);
                check(bool(std::ifstream(path, std::ios::binary).read(reinterpret_cast<char*>(ref.data()), size)),
                      "reference PCM read");
            } else {
                id = cfg.at("spk_id").as_object().at(voice).to_number<unsigned>();
            }
            unsigned frames = 0;
            engine::gpu::speech(
                root, field(q, "text"), language, id, ref, field(q, "transcript"), [&](std::span<const float> signal) {
                    while (!signal.empty()) {
                        unsigned n = std::min<size_t>(4096, signal.size());
                        std::vector<int16_t> pcm(n);
                        for (unsigned i = 0; i < n; i++) {
                            check(std::isfinite(signal[i]), "nonfinite PCM");
                            pcm[i] = std::clamp(std::lround(std::clamp(signal[i], -1.f, 1.f) * 32768), -32768L, 32767L);
                        }
                        std::cout << serialize(O{
                                         {"type", "speech.audio"},
                                         {"sample_rate", 24000},
                                         {"channels", 1},
                                         {"format", "pcm_s16le"},
                                         {"start_frame", frames},
                                         {"frames", n},
                                         {"audio", base64(S(reinterpret_cast<const char*>(pcm.data()), n * 2), false)}})
                                  << std::endl;
                        frames += n;
                        signal = signal.subspan(n);
                    }
                });
            engine::runtime::memory.sample();
            rusage usage{};
            getrusage(RUSAGE_SELF, &usage);
            std::cout << serialize(O{{"type", "speech.completed"},
                                     {"sample_rate", 24000},
                                     {"channels", 1},
                                     {"voice", voice},
                                     {"model", "Qwen3-TTS"},
                                     {"mode", field(q, "mode")},
                                     {"frames", frames},
                                     {"worker_generation", ++generation},
                                     {"worker_peak_rss_bytes", usage.ru_maxrss}})
                      << std::endl;
        }
        return 0;
    }
    catch (const std::exception& e) {
        std::cout << boost::json::serialize(boost::json::object{{"type", "speech.error"}, {"message", e.what()}})
                  << std::endl;
        return 1;
    }
}
#endif
