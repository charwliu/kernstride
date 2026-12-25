#include <boost/json.hpp>
#include <charconv>
#include <cmath>
#include <csignal>
#include <cstring>
#include <iostream>
#include <mach-o/dyld.h>
#include <set>
#include <thread>
#include "kernstride/inference.hpp"
#include "decimal_order.hpp"

namespace {
volatile std::sig_atomic_t interrupted = 0;
template <class T>
T take(kernstride::Result<T> result) {
    if (!result) {
        throw std::runtime_error(result.error().message);
    }
    return std::move(*result);
}
void emit_prepared_speech(kernstride::PreparedRequest prepared) {
    using namespace kernstride;
    auto generation = take(Runtime::begin(prepared, take(Runtime::admit(prepared))));
    std::jthread monitor([&](std::stop_token stop) {
        while (!stop.stop_requested() && !interrupted) {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        if (interrupted) generation.cancel();
    });
    for (;;) {
        auto line = take(generation.next());
        if (!(std::cout << line << std::endl)) {
            throw std::runtime_error("Speech output closed");
        }
        if (boost::json::parse(line).at("type") == "speech.completed") return;
    }
}

void emit_speech(kernstride::Model& model, const kernstride::InferenceRequest& request) {
    emit_prepared_speech(take(model.prepare(request)));
}

std::string speech_executable() {
    uint32_t size = 0;
    _NSGetExecutablePath(nullptr, &size);
    std::string path(size, '\0');
    if (_NSGetExecutablePath(path.data(), &size)) {
        throw std::runtime_error("Executable path");
    }
    path.resize(std::strlen(path.c_str()));
    return path;
}

void speech_signals() {
    std::signal(SIGINT, [](int) { interrupted = 1; });
    std::signal(SIGTERM, [](int) { interrupted = 1; });
    std::signal(SIGPIPE, SIG_IGN);
}

int stream_speech(const std::string& checkpoint) {
    using namespace kernstride;
    speech_signals();
    auto model = take(Model::open(speech_executable(), checkpoint));
    // One model and its resident worker serve the whole ordered input stream.
    for (std::string line; !interrupted && std::getline(std::cin, line);) {
        if (line.size() > 64 * 1024) throw std::invalid_argument("Invalid speech stream request");
        auto value = boost::json::parse(line);
        if (!value.is_object()) {
            throw std::invalid_argument("Invalid speech stream request");
        }
        const auto& request = value.as_object();
        const auto* paragraph = request.if_contains("paragraph");
        const auto* expanded = request.if_contains("expanded_standalone_letters");
        const auto* reference = request.if_contains("reference_audio");
        const auto* transcript = request.if_contains("reference_text");
        if (request.size() != 3u + bool(paragraph) + bool(expanded) + bool(reference) + bool(transcript) ||
            (expanded && !expanded->is_bool()) ||
            (reference && (!reference->is_string() || reference->as_string().empty() || paragraph ||
                           (expanded && expanded->as_bool()))) ||
            (transcript && (!reference || !transcript->is_string())) ||
            (paragraph && (!paragraph->is_int64() || paragraph->as_int64() <= 0 || paragraph->as_int64() > UINT32_MAX))) {
            throw std::invalid_argument("Invalid speech stream request");
        }
        SpeechSynthesisRequest passage;
        passage.text = request.at("text").as_string();
        passage.locale = request.at("locale").as_string();
        passage.voice = request.at("voice").as_string();
        if (paragraph) passage.paragraph = uint32_t(paragraph->as_int64());
        if (reference) passage.referenceAudio = std::string(reference->as_string());
        if (transcript) passage.referenceText = transcript->as_string();
        if (expanded && expanded->as_bool()) {
            auto* prepared = passage.paragraph
                ? ks_prepare_speech_paragraph(model.handle.get(), passage.text.c_str(), passage.locale.c_str(),
                                               passage.voice.c_str(), passage.paragraph, 1)
                : ks_prepare_reader_letters(model.handle.get(), passage.text.c_str(), passage.locale.c_str(),
                                             passage.voice.c_str());
            if (!prepared) throw std::runtime_error(lastError().message);
            emit_prepared_speech(PreparedRequest(prepared));
        } else {
            emit_speech(model, passage);
        }
    }
    return interrupted ? 130 : 0;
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
                           "kernstride speech stream --model QWEN3_TTS_DIR (JSON lines: text, locale, voice, optional "
                           "paragraph and expanded_standalone_letters, or reference_audio and reference_text for Base)\n"
                           "Without --output, synthesis streams JSON lines with base64 mono PCM s16le.";
    try {
        if (argc < 3 || (argc == 3 && argv[2] == "--help"sv)) {
            std::cout << usage << '\n';
            return 0;
        }
        if (argv[2] == "stream"sv) {
            if (argc != 5 || argv[3] != "--model"sv || !*argv[4]) throw std::invalid_argument(usage);
            return stream_speech(argv[4]);
        }
        bool recognize = argv[2] == "transcribe"sv;
        if (!recognize && argv[2] != "synthesize"sv) {
            throw std::invalid_argument(usage);
        }
        if (argc == 4 && argv[3] == "--help"sv) {
            std::cout << usage << '\n';
            return 0;
        }
        SpeechRecognitionRequest asr;
        SpeechSynthesisRequest tts;
        std::string checkpoint;
        std::string_view speed = "1";
        std::set<std::string_view> seen;
        for (int i = 3; i < argc; i += 2) {
            std::string_view key = argv[i];
            if (!seen.insert(key).second || i + 1 >= argc ||
                (!*argv[i + 1] && key != "--voice" && key != "--reference-text")) {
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
                if (ec != std::errc{} || end != val.end() || !std::isfinite(tts.speed)) {
                    throw std::invalid_argument(usage);
                }
                speed = val;
            } else {
                throw std::invalid_argument(usage);
            }
        }
        // --model may follow --speed. Check the original decimal before passing
        // the rounded value to the typed API.
        const bool valid_speed = checkpoint.empty()
            ? ks::decimal_order(speed, 5, -1) >= 0 && ks::decimal_order(speed, 2) <= 0
            : ks::decimal_order(speed, 1) == 0;
        if (!valid_speed) {
            throw std::invalid_argument("Invalid speech speed");
        }
        const auto path = speech_executable();
        auto model = take(checkpoint.empty() ? Model::openSpeech(path) : Model::open(path, checkpoint));
        speech_signals();
        emit_speech(model, recognize ? InferenceRequest(asr) : InferenceRequest(tts));
        return 0;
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
#include "kernstride/json.hpp"
#include "speech.hpp"
#include "speech_text.hpp"
// The Swift worker has exited. Validate the exact samples handed to Metal.
static bool read_reference_pcm(const ks::O& request, std::vector<float>& samples) {
    using namespace ks;
    const auto frames = get(request, "reference_frames"), rate = get(request, "reference_sample_rate");
    if (!frames.is_int64() || !rate.is_int64()) return false;
    const auto hz = rate.as_int64(), count = frames.as_int64();
    if (hz < 8000 || hz > 96000 || count < hz || count > 30 * hz) return false;

    const auto reference = get(request, "reference");
    if (!reference.is_string() || !valid_speech_text(str(reference))) return false;
    const auto path = str(reference) + ".pcm";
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

// Validate the request before opening the snapshot or reading reference PCM.
// Boost.JSON and Swift decoders may otherwise collapse conflicting duplicate keys.
static bool speech_request(const ks::S& line, ks::O& q) {
    using namespace ks;
    auto raw = engine::json::parse(line);
    if (!raw || !std::holds_alternative<engine::json::Value::Object>(raw->data)) return false;
    if (auto speed = raw->find("speed")) {
        auto number = std::get_if<engine::json::Number>(&speed->data);
        if (!number || decimal_order(number->text, 1) != 0) return false;
    }
    boost::system::error_code ec;
    auto parsed = j::parse(line, ec);
    if (ec || !parsed.is_object()) return false;
    q = std::move(parsed.as_object());
    auto valid = [&](const char* key, size_t limit) {
        const auto* v = q.if_contains(key);
        return v && v->is_string() && v->as_string().size() <= limit && valid_speech_text(str(*v));
    };
    if (!valid("model", line.size()) || !valid("text", 8192) || !valid("voice", 256) ||
        (q.contains("task") && get(q, "task") != "synthesize") || q.contains("path")) return false;
    const auto language = get(q, "language");
    if (const auto* locale = q.if_contains("locale")) {
        if (!locale->is_string()) return false;
        const auto& tag = locale->as_string();
        if (!ks_speech_locale(tag.data(), tag.size())) return false;
        const auto* name = ks_speech_language(tag.c_str());
        return name && language == name;
    }
    for (const auto& entry : ks_speech_languages)
        if (language == entry.name) return true;
    return false;
}

static int invalid_speech_request() {
    std::cout << R"({"type":"speech.error","code":"invalid_speech_event"})" << std::endl;
    return 1;
}

int qwen_tts_worker() {
    using namespace ks;
    try {
        engine::runtime::memory.attach(true);
        uint64_t generation = 0;
        engine::gpu::SpeechContinuation continuation;
        uint32_t preceding = 0;
        for (S line; std::getline(std::cin, line);) {
            O q;
            if (!speech_request(line, q)) return invalid_speech_request();
            P root = field(q, "model");
            auto config = object(root / "config.json");
            const auto& cfg = config.at("talker_config").as_object();
            const auto languageName = field(q, "language");
            auto language = cfg.at("codec_language_id").as_object().at(languageName).to_number<unsigned>();
            S voice = field(q, "voice");
            unsigned id = 0;
            std::vector<float> ref;
            const bool clone = field(config, "tts_model_type") == "base";
            const bool packed = get(q, "precision") == "int8";
            const auto* paragraphField = q.if_contains("paragraph");
            if (paragraphField && (!paragraphField->is_int64() || paragraphField->as_int64() <= 0 ||
                                   paragraphField->as_int64() > UINT32_MAX || clone)) return invalid_speech_request();
            const auto paragraph = paragraphField ? uint32_t(paragraphField->as_int64()) : 0;
            if (paragraph <= 1 || preceding == UINT32_MAX || paragraph != preceding + 1) continuation = {};
            if ((q.contains("precision") && (!packed || clone || field(config, "tts_model_type") != "custom_voice")) ||
                clone != (voice == "clone") ||
                (!clone && (q.contains("reference") || q.contains("reference_frames") ||
                            q.contains("reference_sample_rate")))) return invalid_speech_request();
            // The two transcript sources are mutually exclusive. Derive the
            // completion mode from the same inputs that drive generation.
            const bool automatic = q.contains("auto_transcript");
            const auto& text = get(q, automatic ? "auto_transcript" : "transcript");
            const bool hasText = text.is_string() && !text.as_string().empty();
            const S mode = !clone ? "custom_voice" : !hasText ? "x-vector" : automatic ? "icl-auto" : "icl";
            if (!text.is_string() || (automatic && (!hasText || q.contains("transcript"))) ||
                (hasText && (!clone || text.as_string().size() > 8192 || !valid_speech_text(str(text)))) ||
                get(q, "mode") != V(mode)) {
                return invalid_speech_request();
            }
            if (clone) {
                if (!read_reference_pcm(q, ref)) {
                    std::cout << serialize(O{{"type", "speech.error"}, {"code", "invalid_speech_audio"}}) << std::endl;
                    return 1;
                }
            } else {
                id = cfg.at("spk_id").as_object().at(voice).to_number<unsigned>();
            }
            const S speechText = field(q, "text");
            const auto* expanded = q.if_contains("expanded_standalone_letters");
            if (expanded && !expanded->is_bool()) return invalid_speech_request();
            const auto samplingSeed = engine::gpu::speechSamplingSeed(
                speechText, languageName, voice, packed, expanded && expanded->as_bool());
            unsigned frames = 0;
            engine::gpu::speech(
                root, speechText, language, languageName == "chinese", id, ref, str(text), [&](std::span<const float> signal) {
                    while (!signal.empty()) {
                        unsigned n = std::min<size_t>(4096, signal.size());
                        std::vector<int16_t> pcm(n);
                        for (unsigned i = 0; i < n; i++) {
                            check(std::isfinite(signal[i]), "nonfinite PCM");
                            pcm[i] = std::clamp(std::lround(std::clamp(signal[i], -1.f, 1.f) * 32768), -32768L, 32767L);
                        }
                        O event{
                                         {"type", "speech.audio"},
                                         {"sample_rate", engine::gpu::speech_sample_rate},
                                         {"channels", 1},
                                         {"format", "pcm_s16le"},
                                         {"start_frame", frames},
                                         {"frames", n},
                                         {"audio", base64(S(reinterpret_cast<const char*>(pcm.data()), n * 2), false)}};
                        if (paragraph) event["paragraph"] = paragraph;
                        std::cout << serialize(event) << std::endl;
                        frames += n;
                        signal = signal.subspan(n);
                    }
                }, packed, samplingSeed, paragraph ? &continuation : nullptr);
            preceding = paragraph;
            engine::runtime::memory.sample();
            rusage usage{};
            getrusage(RUSAGE_SELF, &usage);
            O completed{{"type", "speech.completed"},
                                     {"sample_rate", engine::gpu::speech_sample_rate},
                                     {"channels", 1},
                                     {"voice", voice},
                                     {"model", "Qwen3-TTS"},
                                     {"mode", mode},
                                     {"frames", frames},
                                     {"worker_generation", ++generation},
                                     {"worker_peak_rss_bytes", usage.ru_maxrss}};
            if (paragraph) {
                completed["paragraph"] = paragraph;
                completed["context_resets"] = continuation.resets;
                completed["context_positions"] = continuation.position;
            }
            std::cout << serialize(completed) << std::endl;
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
