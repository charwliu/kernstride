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
#include "server/speech_text.hpp"
#include "speech.hpp"
#include <cmath>
// The Swift worker has exited. Validate the exact samples handed to Metal.
static bool read_reference_pcm(const ks::O& request, std::vector<float>& samples) {
    using namespace ks;
    const auto frames = get(request, "reference_frames"), rate = get(request, "reference_sample_rate");
    if (!frames.is_int64() || !rate.is_int64()) return false;
    const auto hz = rate.as_int64(), count = frames.as_int64();
    if (hz < 8000 || hz > 96000 || count < hz || count > 30 * hz) return false;

    const auto path = field(request, "reference") + ".pcm";
    std::error_code ec;
    if (!fs::is_regular_file(fs::symlink_status(path, ec))) return false;
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    const auto bytes = std::streamoff(input.tellg());
    if (bytes <= 0 || bytes % sizeof(float)) return false;
    const auto n = size_t(bytes) / sizeof(float);
    // AVAudioConverter can round a fractional output frame in either direction.
    const auto scaled = uint64_t(count) * engine::gpu::speech_sample_rate;
    if (n < scaled / hz || n > (scaled + hz - 1) / hz) return false;
    samples.resize(n);
    input.seekg(0);
    if (!input.read(reinterpret_cast<char*>(samples.data()), bytes) || input.peek() != EOF || input.bad()) {
        return false;
    }
    bool audible = false;
    for (float sample : samples) {
        if (!std::isfinite(sample)) return false;
        if (std::abs(sample) > 0.0001f) audible = true;
    }
    return audible;
}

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
            // The two transcript sources are mutually exclusive. Derive the
            // completion mode from the same inputs that drive generation.
            const bool automatic = q.contains("auto_transcript");
            const auto& text = get(q, automatic ? "auto_transcript" : "transcript");
            const bool hasText = text.is_string() && !text.as_string().empty();
            const S mode = !clone ? "custom_voice" : !hasText ? "x-vector" : automatic ? "icl-auto" : "icl";
            if (!text.is_string() || (automatic && (!hasText || q.contains("transcript"))) ||
                (hasText && (!clone || text.as_string().size() > 8192 || !valid_speech_text(str(text)))) ||
                get(q, "mode") != V(mode)) {
                std::cout << serialize(O{{"type", "speech.error"}, {"code", "invalid_speech_event"}}) << std::endl;
                return 1;
            }
            if (clone) {
                if (!read_reference_pcm(q, ref)) {
                    std::cout << serialize(O{{"type", "speech.error"}, {"code", "invalid_speech_audio"}}) << std::endl;
                    return 1;
                }
            } else {
                id = cfg.at("spk_id").as_object().at(voice).to_number<unsigned>();
            }
            unsigned frames = 0;
            engine::gpu::speech(
                root, field(q, "text"), language, id, ref, str(text), [&](std::span<const float> signal) {
                    while (!signal.empty()) {
                        unsigned n = std::min<size_t>(4096, signal.size());
                        std::vector<int16_t> pcm(n);
                        for (unsigned i = 0; i < n; i++) {
                            check(std::isfinite(signal[i]), "nonfinite PCM");
                            pcm[i] = std::clamp(std::lround(std::clamp(signal[i], -1.f, 1.f) * 32768), -32768L, 32767L);
                        }
                        std::cout << serialize(O{
                                         {"type", "speech.audio"},
                                         {"sample_rate", engine::gpu::speech_sample_rate},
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
                                     {"sample_rate", engine::gpu::speech_sample_rate},
                                     {"channels", 1},
                                     {"voice", voice},
                                     {"model", "Qwen3-TTS"},
                                     {"mode", mode},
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
