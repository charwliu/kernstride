#pragma once
#include "qwen_tts.hpp"
#include "speech_text.hpp"

namespace embedded {
using namespace ks;
// Keep transport failures (including cancellation and device denial) distinct
// from framing violations in the speech protocol.
template <class F>
auto speech_transport(F action) {
    try {
        return action();
    } catch (const Error& e) {
        if (e.code != "invalid_worker_reply") throw;
        throw Error("invalid speech event", 503, "invalid_speech_event");
    }
}

inline void finish_speech_worker(Child& child, bool resident) {
    speech_transport([&] {
        if (resident) {
            child.await_command();
        } else {
            child.finish_media(0);
        }
    });
}

inline O speech_event(Child& child, const std::atomic<bool>* cancelled = nullptr) {
    const auto line = speech_transport([&] { return child.line(120000, cancelled); });
    // Boost.JSON collapses duplicate keys. Validate the wire representation
    // before looking up any fields, including the error discriminator.
    boost::system::error_code ec;
    auto value = j::parse(line, ec);
    if (ec || !value.is_object() || !engine::json::parse(line)) {
        throw Error("invalid speech event", 503, "invalid_speech_event");
    }
    auto event = std::move(value.as_object());
    if (!get(event, "type").is_string() || field(event, "type").empty()) {
        throw Error("invalid speech event", 503, "invalid_speech_event");
    }
    if (get(event, "type") == "speech.error") {
        child.check_device_denial();
        if (get(event, "code") == "invalid_speech_audio") {
            throw Error("invalid speech audio", 503, "invalid_speech_audio");
        }
        if (get(event, "code") == "invalid_speech_event") {
            throw Error("invalid speech event", 503, "invalid_speech_event");
        }
        if (event.contains("param") && !event.at("param").is_string()) {
            throw Error("invalid speech event", 503, "invalid_speech_event");
        }
        const auto param = field(event, "param");
        if (param == "voice" || param == "language" || param == "file" || param == "reference_audio") {
            throw Error(param);
        }
        throw Error("speech processing failed", 422);
    }
    return event;
}

inline void require_speech_event(bool valid) {
    if (!valid) {
        throw Error("invalid speech event", 503, "invalid_speech_event");
    }
}

inline KSAudioFormat speech_ready(const O& event, bool recognize, bool clone) {
    require_speech_event(get(event, "type") == "ready");
    if (!recognize) {
        const auto voice = get(event, "voice");
        require_speech_event(voice.is_string() && valid_speech_text(str(voice)) && (!clone || voice == "clone"));
        if (!clone) {
            return {};
        }
    }
    auto positive = [&](const char* key) {
        const auto* v = event.if_contains(key);
        require_speech_event(v && ((v->is_uint64() && v->as_uint64()) || (v->is_int64() && v->as_int64() > 0)));
        return v->to_number<uint64_t>();
    };
    const auto rate = positive("sample_rate"), channels = positive("channels"), frames = positive("frames");
    require_speech_event(rate >= 8000 && rate <= 96000 && channels <= 2 &&
                         (clone ? frames >= rate && frames <= 30 * rate : frames <= 600 * rate));
    return {frames, uint32_t(rate), uint32_t(channels)};
}

inline S clone_mode(const O& params, const O& request) {
    const auto mode = get(params, "mode"), transcript = get(params, "transcript");
    require_speech_event(get(params, "type") == "speech.prepared" && transcript.is_string() &&
                         transcript.as_string().size() <= 8192 && transcript.as_string().find('\0') == j::string::npos);
    if (request.contains("transcript")) {
        require_speech_event(mode == "icl" && transcript == request.at("transcript"));
    } else {
        require_speech_event((mode == "x-vector" && transcript.as_string().empty()) ||
                             (mode == "icl-auto" && valid_speech_text(str(transcript))));
    }
    return str(mode);
}

// Probe only the copied, private input. The probe never starts analysis and
// exits before admission. Recheck its format or selected voice at execution.
struct SpeechPlan {
    Temp files{};
    S worker{};
    P output{};
    O request{};
    KSResources resources{};
    KSAudioFormat audio{};
    bool recognize{};
    std::shared_ptr<const QwenSpeech> qwen;
    SpeechPlan(S binary, KSTask task, const char* input, const char* locale, S voice, double speed, S destination,
               std::shared_ptr<const QwenSpeech> model, S reference = {}, S transcript = {},
               const std::function<void()>& connected = {}) :
        worker(std::move(binary)), recognize(task == KS_SPEECH_RECOGNIZE), qwen(std::move(model)) {
        if (connected) connected();
        check(input && *input, "speech input");
        check(locale && ks_speech_locale(locale, std::strlen(locale)), "language");
        if (!recognize) {
            check(std::strlen(input) <= 8192 && valid_speech_text(input), "input");
            check(voice.size() <= 256 && (voice.empty() || valid_speech_text(voice)), "voice");
        }
        request["locale"] = locale;
        if (qwen) {
            check(!recognize && speed == 1, "Qwen3-TTS only accepts synthesis at native speed");
            check(qwen->base == !reference.empty(), "reference_audio");
            if (qwen->base) {
                check(voice.empty(), "cannot mix a preset voice and reference audio");
                voice = "clone";
                if (!transcript.empty()) {
                    check(transcript.size() <= 8192 && valid_speech_text(transcript), "invalid reference transcript");
                    request["transcript"] = transcript;
                }
            } else {
                voice = qwen->options.voice(voice);
            }
            qwen->verify(connected);
            request["model"] = qwen->root.string();
            if (qwen->packed) request["precision"] = "int8";
            request["language"] = qwen->options.language(locale);
        } else {
            check(reference.empty() && transcript.empty(), "voice cloning requires Qwen3-TTS Base");
        }
        if (recognize || !reference.empty()) {
            P source(recognize ? S(input) : reference);
            check(fs::is_regular_file(source), "expected an audio file");
            auto size = fs::file_size(source);
            check(size && size <= (128ULL << 20), "audio input exceeds 128 MiB or empty", 413);
            auto copy = files.path / "audio";
            std::ifstream from(source, std::ios::binary);
            std::ofstream to(copy, std::ios::binary);
            std::array<char, 65536> block;
            for (auto left = size; left;) {
                if (connected) connected();
                auto n = std::min<uintmax_t>(block.size(), left);
                check(bool(from.read(block.data(), n)) && bool(to.write(block.data(), n)), "audio copy");
                left -= n;
            }
            to.close();
            check(to && from.peek() == EOF, "audio changed while preparing");
            request[recognize ? "path" : "reference"] = copy.string();
        }
        if (recognize) {
            check(destination.empty() && voice.empty() && speed == 1, "recognition options");
            request["task"] = "recognize";
        } else {
            check(task == KS_SPEECH_SYNTHESIZE && speed >= 0.5 && speed <= 2, "speech task or speed");
            if (!destination.empty()) {
                output = fs::absolute(destination);
                check(fs::is_directory(output.parent_path()) &&
                          fs::symlink_status(output).type() == fs::file_type::not_found,
                      "expected new WAV file");
            }
            request["task"] = "synthesize";
            request["text"] = input;
            request["voice"] = voice;
            request["speed"] = speed;
        }
        resources.estimated_bytes = (256ULL << 20) + (qwen ? qwen->deviceBytes : 0);
        if (qwen && !qwen->base) {
            // Preset voices are fully specified by the checked model configuration.
            request["mode"] = "custom_voice";
            request["transcript"] = "";
            return;
        }
        Child probe;
        // The HTTP connection owns this probe only during preparation, before admission.
        if (connected) {
            connected();
            probe.cancelled = [&] {
                connected();
                return false;
            };
        }
        O format;
        try {
            probe.start({}, {}, worker);
            probe.send(serialize(request));
            shutdown(probe.fd, SHUT_WR);
            format = speech_event(probe);
            audio = speech_ready(format, recognize, !reference.empty());
            finish_speech_worker(probe, false);
        }
        catch (...) {
            probe.abort_worker();
            throw;
        }
        // System speech assets live in an OS-managed service. Budget the
        // worker and a conservative full float decode of the source.
        if (recognize || !reference.empty()) {
            resources.estimated_bytes += audio.audio_frames * (audio.channels * sizeof(float) + 8);
        } else {
            request["voice"] = format.at("voice");
        }
    }
};

struct WaveFile {
    S temporary;
    FILE* file = nullptr;
    ~WaveFile() {
        if (file) {
            fclose(file);
        }
        if (!temporary.empty()) {
            unlink(temporary.c_str());
        }
    }
    void append(const P& output, const S& samples) {
        if (!file) {
            S path = (output.parent_path() / ".ks-audio-XXXXXX").string();
            int fd = mkstemp(path.data());
            check(fd >= 0, "create WAV file");
            temporary = std::move(path);
            file = fdopen(fd, "wb");
            if (!file) {
                ::close(fd);
                throw Error("open WAV file");
            }
            check(!fseek(file, 44, SEEK_SET), "reserve WAV header");
        }
        check(fwrite(samples.data(), 1, samples.size(), file) == samples.size(), "write WAV");
    }
    void publish(const P& output, uint32_t frames, uint32_t rate, const std::atomic<bool>& cancelled,
                 AdmissionClock::time_point service_end) {
        // RIFF PCM, mono s16le. Apple Silicon is little endian.
        uint32_t header[] = {0x46464952,
                             36 + frames * 2,
                             0x45564157,
                             0x20746d66,
                             16,
                             0x00010001,
                             rate,
                             rate * 2,
                             0x00100002,
                             0x61746164,
                             frames * 2};
        check(file && !fseek(file, 0, SEEK_SET) && fwrite(header, 1, 44, file) == 44 && !fflush(file), "finish WAV");
        check(!fclose(std::exchange(file, nullptr)), "close WAV");
        check(!cancelled, "cancelled", 499);
        check_media_deadline(service_end);
        check(!renamex_np(temporary.c_str(), output.c_str(), RENAME_EXCL), "publish WAV", 409);
        temporary.clear();
    }
};

// Treat invalid worker output as a protocol failure, not a bad client request.
inline void check_pcm(bool valid) {
    if (!valid) {
        throw Error("invalid speech audio", 503, "invalid_speech_audio");
    }
}

inline uint32_t pcm_integer(const O& obj, const char* key) {
    const auto* value = obj.if_contains(key);
    check_pcm(value && (value->is_uint64() || (value->is_int64() && value->as_int64() >= 0)) &&
              value->to_number<uint64_t>() <= UINT32_MAX);
    return value->to_number<uint32_t>();
}

struct Transcript {
    S text;
    uint64_t last_start = 0;
    uint64_t duration_us;
    explicit Transcript(KSAudioFormat audio) :
        duration_us(audio.sample_rate ? (audio.audio_frames * 1000000 + audio.sample_rate / 2) / audio.sample_rate
                                      : 0) {
    }

    static void require(bool valid) {
        if (!valid) {
            throw Error("invalid speech transcript", 503, "invalid_speech_transcript");
        }
    }
    void accept(const O& event) {
        const auto* part = event.if_contains("text");
        require(part && part->is_string());
        if (get(event, "type") == "speech.completed") {
            require(part->as_string() == text);
            return;
        }
        require(get(event, "type") == "speech.segment");
        auto timestamp = [&](const char* key) {
            auto* value = event.if_contains(key);
            require(value && (value->is_uint64() || (value->is_int64() && value->as_int64() >= 0)));
            return value->to_number<uint64_t>();
        };
        const auto start = timestamp("start_us"), end = timestamp("end_us");
        require(start >= last_start && start <= end && end <= duration_us);
        last_start = start;
        text += str(*part);
    }
};

struct SpeechTask {
    std::shared_ptr<const SpeechPlan> plan;
    AdmissionClock::time_point service_end = AdmissionClock::time_point::max();
    std::atomic<bool> cancelled{false};
    std::mutex advance;
    Child child;
    Child* output = nullptr;
    std::unique_ptr<WaveFile> wave;
    S event;
    Transcript transcript;
    S mode;
    uint32_t frames = 0, rate = 0;
    bool done = false;
    template <class Verify, class Evict>
    SpeechTask(std::shared_ptr<const SpeechPlan> p, const std::function<void()>& validate, const Verify& verify_model,
               const Evict& evict) : plan(std::move(p)), transcript(plan->audio), mode(field(plan->request, "mode")) {
        // Runtime::admit_media holds the admission mutex.
        check(!runtime.media_busy[1], "speech busy", 429);
        for (;;) {
            if (plan->qwen) {
                verify_model([&] { plan->qwen->verify(validate); });
            }
            const bool replace = QwenSpeech::resident && QwenSpeech::resident != plan->qwen.get();
            {
                SharedMemory::Lease lock(shared_memory, 0, std::try_to_lock);
                if (!lock) throw Runtime::LedgerBusy{};
                auto& h = *shared_memory.data;
                auto& slot = h.workers[9];
                auto bytes = plan->resources.estimated_bytes;
                uint64_t device = plan->qwen ? plan->qwen->deviceBytes : 0;
                auto host = bytes - device;
                if (!replace) {
                    device = std::max(device, slot.current);
                }
                check(host + device <= h.budget - sizeof(h) - h.capacity - h.workers[10].charge(),
                      "speech memory budget",
                      503);
                check_device_budget(device <= h.device_limit - h.expert_size);
                bool fits = h.reserved() - slot.charge() <= h.budget - host - device;
                if (fits && device) {
                    fits = h.device_reserved() - slot.device() <= h.device_limit - device;
                }
                if (fits && !replace) {
                    validate();
                    slot.planned = device;
                    slot.host = host;
                    return;
                }
            }
            validate();
            if (replace) {
                evict(Eviction::speech);
                continue;
            }
            if (!evict(Eviction::language)) {
                throw Error("speech memory budget", 503, "memory_busy");
            }
        }
    }
    ~SpeechTask() {
        finish();
    }
    void check_active() const {
        check(!cancelled, "cancelled", 499);
        check_media_deadline(service_end);
    }
    void finish(bool completed = false) {
        if (done) {
            return;
        }
        const bool published = completed && wave;
        if (completed) child.close();
        else child.abort_worker();
        wave.reset();
        // The prepared reference can be reused after cancellation or completion.
        if (plan->qwen && plan->qwen->base) {
            unlink((plan->files.path / "audio.pcm").c_str());
        }
        if (plan->qwen) {
            plan->qwen->worker.deadline = AdmissionClock::time_point::max();
        }
        if (!completed && plan->qwen) {
            plan->qwen->worker.abort_worker();
        }
        std::unique_lock admission(runtime.mutex);
        std::optional<SharedMemory::Lease> ledger;
        runtime.cleanup_ledger(admission, ledger);
        // Streaming commits here. A failed check unwinds both locks before
        // next() aborts the worker and cleans up the still-owned slot.
        // A successful WAV rename has already committed the result.
        if (completed && !published) check_active();
        done = true;
        if (completed && plan->qwen) ++plan->qwen->completed_generations;
        auto& slot = shared_memory.data->workers[9];
        const auto previous = slot.charge();
        QwenSpeech::resident = completed ? plan->qwen.get() : nullptr;
        if (QwenSpeech::resident) {
            slot.planned = 0;
            slot.host = 256ULL << 20;
        } else {
            slot = {};
        }
        runtime.media_busy[1] = false;
        if (slot.charge() < previous) {
            runtime.queue.released();
        }
        runtime.changed.notify_all();
    }
    void cancel() {
        // Interrupt a blocking speech_event before waiting for the reader.
        cancelled = true;
        std::lock_guard guard(advance);
        finish();
    }
    const char* next() {
        std::lock_guard guard(advance);
        check(!cancelled, "cancelled", 499);
        check(!done, "finished", 410);
        try {
            if (!output) {
                if (plan->qwen) {
                    plan->qwen->verify([this] { check_active(); });
                }
                if (!plan->qwen || plan->qwen->base) {
                    child.deadline = service_end;
                    child.cancelled = [this] { return cancelled.load(); };
                    check_active();
                    child.start({}, {}, plan->worker);
                    child.send(serialize(plan->request), &cancelled);
                    auto ready = speech_event(child, &cancelled);
                    const auto audio = speech_ready(ready, plan->recognize, bool(plan->qwen));
                    if (!plan->recognize) {
                        require_speech_event(ready.at("voice") == plan->request.at("voice"));
                    }
                    check(audio.audio_frames == plan->audio.audio_frames && audio.sample_rate == plan->audio.sample_rate &&
                              audio.channels == plan->audio.channels, "speech format changed", 409);
                    speech_transport([&] {
                        child.require_quiet();
                        child.send("begin", &cancelled);
                    });
                }
                if (plan->qwen) {
                    auto request = plan->request;
                    if (plan->qwen->base) {
                        auto params = speech_event(child, &cancelled);
                        mode = clone_mode(params, request);
                        finish_speech_worker(child, false);
                        child.close();
                        // Bind the resampled PCM to the format pinned at preparation.
                        request["reference_frames"] = plan->audio.audio_frames;
                        request["reference_sample_rate"] = plan->audio.sample_rate;
                        request["mode"] = mode;
                        request[mode == "icl-auto" ? "auto_transcript" : "transcript"] = params.at("transcript");
                    }
                    check(!cancelled, "cancelled", 499);
                    auto& worker = plan->qwen->worker;
                    check_media_deadline(service_end);
                    worker.reap_exited();
                    worker.deadline = service_end;
                    if (worker.pid < 0) {
                        check_active();
                        worker.start({"--qwen-tts-worker"},
                                     {{"SHARED", std::to_string(shared_memory.fd)},
                                      {"LOCK", std::to_string(shared_memory.lock)},
                                      {"SLOT", "9"}},
                                     plan->qwen->executable);
                        plan->qwen->completed_generations = 0;
                    }
                    speech_transport([&] { worker.send(serialize(request), &cancelled); });
                    output = &worker;
                } else {
                    output = &child;
                }
                if (!plan->output.empty()) {
                    wave = std::make_unique<WaveFile>();
                }
            }
            for (;;) {
                auto obj = speech_event(*output, &cancelled);
                check(!cancelled, "cancelled", 499);
                if (plan->recognize) {
                    transcript.accept(obj);
                }
                auto type = field(obj, "type");
                const auto* paragraph = plan->request.if_contains("paragraph");
                if (paragraph) require_speech_event(get(obj, "paragraph") == *paragraph);
                // Publish only fields belonging to this event. Paths and device counters
                // are supplied by the parent, never by the worker.
                auto select = [&](std::initializer_list<const char*> fields) {
                    O result{{"type", type}};
                    for (auto key : fields) {
                        result[key] = std::move(obj.at(key));
                    }
                    return result;
                };
                if (type == "speech.completed") {
                    if (!plan->recognize) {
                        require_speech_event(get(obj, "voice") == plan->request.at("voice"));
                        check_pcm(frames && pcm_integer(obj, "frames") == frames &&
                                  pcm_integer(obj, "sample_rate") == rate && pcm_integer(obj, "channels") == 1);
                    }
                    auto result =
                        plan->recognize ? select({"text"}) : select({"voice", "frames", "sample_rate", "channels"});
                    auto copy_counter = [&](const char* key) {
                        if (const auto* field = obj.if_contains(key)) {
                            require_speech_event(field->is_uint64() || (field->is_int64() && field->as_int64() >= 0));
                            result[key] = *field;
                        }
                    };
                    copy_counter("worker_peak_rss_bytes");
                    if (paragraph) {
                        result["paragraph"] = *paragraph;
                        copy_counter("context_resets");
                        copy_counter("context_positions");
                    }
                    if (plan->qwen) {
                        require_speech_event(get(obj, "model") == "Qwen3-TTS" && get(obj, "mode") == V(mode));
                        result["model"] = "Qwen3-TTS";
                        result["mode"] = mode;
                        // EOS consumes one step, so at most step_limit - 1 frames can complete.
                        const auto acoustic = frames / engine::gpu::speech_samples_per_frame;
                        check_pcm(frames % engine::gpu::speech_samples_per_frame == 0 &&
                                  acoustic >= engine::gpu::speech_min_frames && acoustic < engine::gpu::speech_step_limit);
                        copy_counter("worker_generation");
                        require_speech_event(result.contains("worker_generation") &&
                                             plan->qwen->completed_generations != UINT64_MAX &&
                                             result.at("worker_generation").to_number<uint64_t>() ==
                                                 plan->qwen->completed_generations + 1);
                        plan->qwen->verify([this] { check_active(); });
                        SharedMemory::Lease ledger(shared_memory, 0, [this] { check_active(); });
                        auto& slot = shared_memory.data->workers[9];
                        result["device_bytes"] = slot.current;
                        result["device_peak_bytes"] = slot.peak;
                    }
                    finish_speech_worker(*output, bool(plan->qwen));
                    check_media_deadline(service_end);
                    if (wave) {
                        result["wav"] = plan->output.string();
                    }
                    event = serialize(result);
                    if (wave) {
                        wave->publish(plan->output, frames, rate, cancelled, service_end);
                    }
                    finish(true);
                    return event.c_str();
                }
                if (!plan->recognize) {
                    const auto hz = pcm_integer(obj, "sample_rate");
                    const auto count = pcm_integer(obj, "frames");
                    const auto* audio = obj.if_contains("audio");
                    constexpr auto qwenLimit = (engine::gpu::speech_step_limit - 1) * engine::gpu::speech_samples_per_frame;
                    const auto limit = plan->qwen ? qwenLimit : 500000000u;
                    check_pcm(type == "speech.audio" && get(obj, "format") == "pcm_s16le" &&
                              pcm_integer(obj, "channels") == 1 && pcm_integer(obj, "start_frame") == frames &&
                              (plan->qwen ? hz == engine::gpu::speech_sample_rate : (hz >= 8000 && hz <= 96000)) && (!rate || rate == hz) &&
                              count && count <= 4096 && frames <= limit - count && audio && audio->is_string() &&
                              audio->as_string().size() == 4 * ((2 * count + 2) / 3));
                    S samples;
                    try {
                        samples = base64(str(*audio), true);
                    }
                    catch (const Error&) {
                        throw Error("invalid speech audio", 503, "invalid_speech_audio");
                    }
                    check_pcm(samples.size() == 2 * count);
                    rate = hz;
                    frames += count;
                    if (wave) {
                        wave->append(plan->output, samples);
                        continue;
                    }
                }
                auto result = plan->recognize ? select({"text", "start_us", "end_us"})
                                              : select({"format", "channels", "sample_rate", "start_frame", "frames", "audio"});
                if (paragraph) result["paragraph"] = *paragraph;
                event = serialize(result);
                // Cancellation can arrive during transcript assembly, PCM decoding or serialization.
                check_active();
                return event.c_str();
            }
        }
        catch (...) {
            finish();
            throw;
        }
    }
};
} // namespace embedded
