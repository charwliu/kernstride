#include "foundation_schema.hpp"
// Local CLI and application entry points. Reuse the server transport, renderer,
// scheduler and cache protocol without opening a network listener.
#pragma once

#include "kernstride/inference_bridge.h"
#include "speech_task.hpp"
#include "tool_probe.hpp"
#ifdef ENGINE_HAS_METAL_PROJECTION
#include "image_task.hpp"
#endif

namespace embedded {
using namespace ks;
thread_local int code = 0;
thread_local S error_name;
thread_local char message[512]{};
template <class T, class F>
T boundary(F fn) noexcept {
    code = 0;
    error_name.clear();
    message[0] = 0;
    try {
        return fn();
    }
    catch (Error& e) {
        error_name = std::move(e.code);
        code = e.status;
        std::snprintf(message, sizeof message, "%s", e.what());
    }
    catch (const engine::Failure& e) {
        code = e.error.code == engine::ErrorCode::resource_limit ? 503 : 400;
        std::snprintf(message, sizeof message, "%s", e.what());
    }
    catch (const std::exception& e) {
        code = 500;
        std::snprintf(message, sizeof message, "%s", e.what());
    }
    catch (...) {
        code = 500;
        std::snprintf(message, sizeof message, "Unknown runtime error");
    }
    return {};
}

inline engine::json::Value parse_foundation_json(std::string_view wire, const S& invalid) {
    // The SDK envelope and nested JSON strings may include escaping or
    // projection metadata that will not be part of the native request.
    auto parsed = engine::json::parse(wire, {.max_bytes = wire.size()});
    check(bool(parsed), invalid);
    return std::move(*parsed);
}

struct Input {
    std::shared_ptr<const Model> model{};
    Request request;
    PreparedRequest prepared{};
    std::atomic<bool> leased{false};
    Input(std::shared_ptr<const Model> m, const O& o) :
        model(std::move(m)),
        request(o, false, true, {}, {},
                [this](const S&, const S& first_media) { return request_profile(model->entry, first_media); }),
        prepared(model->prepare(request)) {
    }
};

struct Lease {
    std::shared_ptr<Input> input;
    std::unique_ptr<Runtime::Permit> permit;
    std::mutex mutex;
    std::atomic<bool> cancelled{false};
    bool started = false;
    std::deque<S> events;
    std::unique_ptr<Output> output;
    S current;
    void start_output(int cached) {
        auto probe = [this] { check(!cancelled, "cancelled", 499); };
        auto emit = [this, probe](O event) { events.push_back(serialize_checked(event, probe)); };
        output.reset(new Output{input->request, emit, input->prepared.tokens, cached, &input->model->tokenizer});
        output->probe = probe;
        output->start();
    }
    void release() {
        output.reset();
        if (cancelled && permit && permit->activated != ks::AdmissionClock::time_point{} &&
            std::string_view(permit->slot.child.failure_code) == "execution_aborted") {
            permit->slot.child.failure_code = "cancelled";
        }
        permit.reset();
        // A stale ticket can outlive reset and a newer lease of the same input.
        if (input) {
            input->leased = false;
            input.reset();
        }
    }
    ~Lease() {
        release();
    }
};
struct Slot {
    std::timed_mutex mutex;
    std::atomic<uint64_t> epoch{0};
    std::weak_ptr<Lease> active;
};

std::mutex registry, setup;

void initialize_memory() {
    static std::once_flag once;
    std::call_once(once, [] {
        if (shared_memory.data) {
            return; // HTTP host already owns the ledger.
        }
        Temp tmp;
        shared_memory.create(tmp.path, budget(), budget(), uint64_t(opt.ram) << 20);
        shared_memory.slot = 8;
        for (size_t i = 0; i < runtime.slots.size(); ++i) {
            runtime.slots[i].index = i;
        }
    });
}

std::map<S, std::weak_ptr<Slot>> sessions;
auto slot(const S& id) {
    std::lock_guard lock(registry);
    std::erase_if(sessions, [](auto& p) { return p.second.expired(); });
    auto& weak = sessions[id];
    auto ptr = weak.lock();
    if (!ptr) {
        weak = ptr = std::make_shared<Slot>();
    }
    return ptr;
}
S key(const Model& m, const char* session) {
    check(session && *session && std::strlen(session) <= 128, "session");
    return sha(serialize(A{m.digest, m.entry.at("context"), session}));
}
} // namespace embedded
struct KSModel {
    std::shared_ptr<const ks::Model> model;
    std::string description;
    uint32_t context;
#ifdef ENGINE_HAS_METAL_PROJECTION
    std::optional<engine::image::Model> image{};
#endif
    std::string speech{};
    std::shared_ptr<const embedded::QwenSpeech> qwenSpeech{};
};
struct KSPrepared {
    std::shared_ptr<embedded::Input> input;
#ifdef ENGINE_HAS_METAL_PROJECTION
    std::shared_ptr<const engine::image::Plan> image{};
#endif
    std::shared_ptr<const embedded::SpeechPlan> speech{};
    std::shared_ptr<std::atomic<bool>> cancelled = std::make_shared<std::atomic<bool>>(false);
    std::stop_source revoke{};
};
struct KSPermit {
    std::function<void()> activation_probe;
    std::shared_ptr<embedded::Slot> slot;
    std::shared_ptr<embedded::Lease> lease;
#ifdef ENGINE_HAS_METAL_PROJECTION
    std::unique_ptr<embedded::ImageTask> image{};
#endif
    std::unique_ptr<embedded::SpeechTask> speech{};
    std::mutex mutex;
    std::condition_variable wake;
    bool closed = false;
    std::jthread timer;
    void disarm() {
        closed = true;
        wake.notify_all();
    }
    void revoke() {
        std::lock_guard guard(mutex);
        if (closed) {
            return;
        }
        disarm();
        lease.reset();
        speech.reset();
#ifdef ENGINE_HAS_METAL_PROJECTION
        image.reset();
#endif
    }
    void arm(uint32_t ms, KSPrepared& request, ks::AdmissionClock::time_point start) {
        auto expiry = start + std::chrono::milliseconds(ms);
        if (lease) {
            expiry = std::min(expiry, lease->permit->expiry);
        }
        limit = expiry;
        timer = std::jthread([this, expiry] {
            std::unique_lock lock(mutex);
            if (wake.wait_until(lock, expiry, [&] { return closed; })) {
                return;
            }
            lock.unlock();
            revoke();
        });
        cancellation.emplace(request.revoke.get_token(), [this] { revoke(); });
        ks::check(!request.revoke.stop_requested(), "cancelled", 499);
    }
    std::chrono::steady_clock::time_point limit;
    std::optional<std::stop_callback<std::function<void()>>> cancellation;
    ~KSPermit() {
        std::lock_guard lock(mutex);
        disarm();
    }
};
struct KSGeneration {
    std::shared_ptr<embedded::Slot> slot;
    std::shared_ptr<embedded::Lease> lease;
#ifdef ENGINE_HAS_METAL_PROJECTION
    std::unique_ptr<embedded::ImageTask> image{};
#endif
    std::unique_ptr<embedded::SpeechTask> speech{};
};
static std::pair<KSPermit*, ks::AdmissionClock::time_point>
media_permit(KSPrepared* p, uint32_t ms, std::chrono::milliseconds wait, const std::function<void()>& probe,
             std::chrono::milliseconds service = {}) {
    auto ticket = std::make_unique<KSPermit>();
    ks::runtime.admit_media(
        bool(p->speech), wait, probe, [&](const auto& validate, const auto& verify_model, const auto& evict) {
            if (p->speech) {
                ticket->speech = std::make_unique<embedded::SpeechTask>(p->speech, validate, verify_model, evict);
            }
#ifdef ENGINE_HAS_METAL_PROJECTION
            else if (p->image)
                ticket->image = std::make_unique<embedded::ImageTask>(p->image, validate, verify_model, evict);
#endif
            else
                throw ks::Error("media plan");
        });
    const auto start = ks::AdmissionClock::now();
    const auto end = service.count() ? start + service : ks::AdmissionClock::time_point::max();
    if (ticket->speech) {
        ticket->speech->service_end = end;
    }
#ifdef ENGINE_HAS_METAL_PROJECTION
    if (ticket->image) {
        ticket->image->service_end = end;
    }
#endif
    ticket->activation_probe = probe;
    ticket->arm(ms, *p, start);
    return {ticket.release(), end};
}

ks::Error ks::MediaEndpoints::last_error() {
    return Error(ks_error_message(),
                 ks_error_code() ? ks_error_code() : 500,
                 embedded::error_name.empty() ? "invalid_request" : embedded::error_name);
}

std::pair<KSPermit*, ks::AdmissionClock::time_point>
ks::MediaEndpoints::admit(KSPrepared* p, const Transfer& transfer) {
    return media_permit(p, 60000, transfer.wait, transfer.connected, transfer.service);
}

KSPrepared* ks::MediaEndpoints::prepare_image(const KSModel* m, KSTask task, const KSImageRequest& image,
                                               const std::function<void()>& connected) {
#ifdef ENGINE_HAS_METAL_PROJECTION
    return embedded::boundary<KSPrepared*>([&] {
        check(m && m->image, "expected image model");
        if (connected) connected();
        auto plan = std::make_shared<engine::image::Plan>(embedded::prepare_image(*m->image, task, image, connected));
        if (connected) connected();
        return new KSPrepared{nullptr, std::move(plan)};
    });
#else
    return ks_prepare(m, task, nullptr, &image);
#endif
}

KSPrepared* ks::MediaEndpoints::prepare_speech(const KSModel* m, KSTask task, const char* input, const char* locale,
                                                const char* voice, double speed, const char* output,
                                                const std::function<void()>& connected, const char* reference,
                                                const char* transcript) {
    return embedded::boundary<KSPrepared*>([&] {
        if (reference) {
            check(m && m->qwenSpeech && m->qwenSpeech->base && *reference, "reference_audio");
        } else {
            check(m && !m->speech.empty(), "expected speech model");
        }
        auto p = std::make_unique<KSPrepared>();
        p->speech = std::make_shared<embedded::SpeechPlan>(
            m->speech, task, input, locale, voice ? voice : "", speed, output ? output : "", m->qwenSpeech,
            reference ? reference : "", transcript ? transcript : "", connected);
        return p.release();
    });
}

extern "C" {
const char* ks_error_message() {
    return embedded::message;
}
int ks_error_code() {
    return embedded::code;
}
size_t ks_request_body_limit() {
    return ks::requestBodyLimit;
}
int ks_validate_json(const void* bytes, size_t length) {
    return embedded::boundary<int>([&] {
        ks::check(bytes && length && engine::json::parse({static_cast<const char*>(bytes), length}), "Invalid JSON");
        return 1;
    });
}
const char* ks_tool_history_json(const char* input, const char* host_key) {
    return embedded::boundary<const char*>([&] {
        ks::check(input, "Invalid tool history arguments");
        auto parsed = engine::json::parse(input);
        ks::check(bool(parsed), "Invalid JSON");
        auto& value = *parsed;
        auto* fields = std::get_if<engine::json::Value::Object>(&value.data);
        ks::check(bool(fields), "Invalid tool history arguments");
        if (host_key) fields->erase(host_key);
        thread_local ks::S result;
        result = engine::json::dump(value);
        return result.c_str();
    });
}

const char* ks_tool_payload_json(const char* input, const char* host_key, const char* credential) {
    return embedded::boundary<const char*>([&] {
        using Json = engine::json::Value;
        ks::check(input && host_key && credential, "Invalid tool payload");
        auto value = engine::json::parse(input);
        ks::check(bool(value), "Invalid tool payload");
        auto* fields = std::get_if<Json::Object>(&value->data);
        ks::check(fields && fields->emplace(host_key, Json(ks::S(credential))).second, "Invalid tool payload");
        thread_local ks::S result;
        result = engine::json::dump(*value);
        return result.c_str();
    });
}

const char* ks_tool_payload_credential(const char* input, const char* host_key) {
    return embedded::boundary<const char*>([&] {
        ks::check(input && host_key, "Invalid tool payload");
        const auto value = engine::json::parse(input);
        ks::check(bool(value), "Invalid tool payload");
        const auto* field = value->find(host_key);
        const auto* credential = field ? std::get_if<ks::S>(&field->data) : nullptr;
        ks::check(credential && !credential->contains('\0'), "Missing tool credential");
        thread_local ks::S result;
        result = *credential;
        return result.c_str();
    });
}

int ks_tool_payload_equal(const char* left, const char* right) {
    return embedded::boundary<int>([&] {
        ks::check(left && right, "Invalid tool payload");
        const auto a = engine::json::parse(left);
        const auto b = engine::json::parse(right);
        ks::check(a && b, "Invalid tool payload");
        return int(ks::same_json_value(*a, *b));
    });
}

const char* ks_foundation_request_json(const char* input, const char* host_key) {
    return embedded::boundary<const char*>([&] {
        ks::check(input, "Invalid Foundation request");
        using Json = engine::json::Value;
        auto value = embedded::parse_foundation_json(input, "Invalid JSON");
        auto* object = std::get_if<Json::Object>(&value.data);
        ks::check(object, "JSON");
        auto kind = [](const Json::Object& fields) -> std::string_view {
            const auto type = fields.find("type");
            const auto* name = type == fields.end() ? nullptr : std::get_if<ks::S>(&type->second.data);
            return name ? std::string_view(*name) : std::string_view{};
        };
        auto read_schema = [](const Json& input, const ks::S& error, std::optional<Json>& decoded) -> const Json& {
            if (const auto* text = std::get_if<ks::S>(&input.data)) {
                auto& schema = decoded.emplace(embedded::parse_foundation_json(*text, error));
                ks::check(std::holds_alternative<Json::Object>(schema.data), error);
                return schema;
            }
            ks::check(std::holds_alternative<Json::Object>(input.data), error);
            return input;
        };
        auto check_description = [](const Json::Object& fields, const ks::S& path) {
            const auto description = fields.find("description");
            if (description != fields.end()) {
                if (const auto* text = std::get_if<ks::S>(&description->second.data)) {
                    ks::validate_foundation_media_text(*text, path + ".description");
                }
            }
        };
        auto convert = [&](Json::Object& fields, const ks::S& path) {
            ks::check(kind(fields) == "function", path + ".type");
            check_description(fields, path);
            const auto parameters = fields.find("parameters");
            const auto original = fields.find("inline_parameters");
            std::optional<Json> decoded;
            if (original == fields.end()) {
                if (parameters != fields.end()) {
                    const auto& schema = read_schema(parameters->second, path + ".parameters", decoded);
                    auto inlined = ks::FoundationSchema(schema, true).inline_schema(schema, host_key);
                    ks::validate_foundation_media_text(engine::json::dump(inlined), path + ".parameters");
                    parameters->second = std::move(inlined);
                }
                return; // The language request supplies the default for omitted parameters.
            }

            const auto* encoded = std::get_if<ks::S>(&original->second.data);
            ks::check(encoded, path + ".inline_parameters");
            auto source = embedded::parse_foundation_json(*encoded, path + ".inline_parameters");
            ks::check(std::holds_alternative<Json::Object>(source.data), path + ".inline_parameters");
            ks::validate_foundation_inline_schema(*encoded, source);
            if (host_key) ks::FoundationSchema(source, false).check_tool_field(source, host_key);
            if (parameters != fields.end()) {
                const auto& projection = read_schema(parameters->second, "Invalid Foundation schema projection", decoded);
                // A direct empty object is the inline-only placeholder.
                if (decoded || !projection.object().empty()) {
                    ks::FoundationSchema(projection, true).check_original_source(projection, source, *encoded);
                }
            }
            fields.erase(original);
            fields.insert_or_assign("parameters", std::move(source));
        };
        auto as_tool = [](Json& value, const ks::S& path) -> Json::Object& {
            auto* fields = std::get_if<Json::Object>(&value.data);
            ks::check(fields, path);
            return *fields;
        };
        if (const auto tools = object->find("tools");
            tools != object->end() && !std::holds_alternative<std::nullptr_t>(tools->second.data)) {
            auto* definitions = std::get_if<Json::Array>(&tools->second.data);
            ks::check(definitions, "tools");
            for (size_t i = 0; i < definitions->size(); ++i) {
                const auto path = "tools[" + std::to_string(i) + "]";
                auto& fields = as_tool((*definitions)[i], path);
                if (kind(fields) != "namespace") {
                    convert(fields, path);
                    continue;
                }
                check_description(fields, path);
                const auto nested = fields.find("tools");
                auto* functions = nested == fields.end() ? nullptr : std::get_if<Json::Array>(&nested->second.data);
                ks::check(functions, path + ".tools");
                for (size_t j = 0; j < functions->size(); ++j) {
                    const auto child = path + ".tools[" + std::to_string(j) + "]";
                    convert(as_tool((*functions)[j], child), child);
                }
            }
        }
        auto native = engine::json::dump(value);
        ks::check(native.size() <= ks::requestBodyLimit, "body", 413);
        thread_local ks::S result;
        result = std::move(native);
        return result.c_str();
    });
}

int ks_foundation_check_tool_field(const char* input, const char* host_key) {
    return embedded::boundary<int>([&] {
        ks::check(input && host_key, "Invalid Foundation tool schema");
        const auto schema = embedded::parse_foundation_json(input, "Invalid Foundation tool schema");
        ks::FoundationSchema(schema, true).check_tool_field(schema, host_key);
        return 1;
    });
}

const char* ks_foundation_unique_titles_json(const char* input) {
    return embedded::boundary<const char*>([&] {
        ks::check(input, "Invalid Foundation tool schema");
        auto value = embedded::parse_foundation_json(input, "Invalid Foundation tool schema");
        ks::validate_foundation_inline_schema(input, value);
        const auto prefix = ks::S(ks::foundation_projection_prefix) + ks::foundation_schema_digest(input);
        const auto canonical = engine::json::dump(value);
        size_t serial = 0;
        bool needs_inline = false;
        ks::project_foundation_schema(value, prefix, serial, needs_inline);
        if (needs_inline) {
            using Json = engine::json::Value;
            // A single-branch union retains its identifying metadata even when
            // the projected shape is nested or is a typed map.
            Json::Array branches;
            branches.emplace_back(std::move(value));
            value = Json(Json::Object{{"anyOf", Json(std::move(branches))},
                                      {"title", Json(prefix + "_source")},
                                      {"description", Json(ks::S(ks::foundation_source_description) + "\n" +
                                                           ks::foundation_schema_digest(canonical))}});
        }
        thread_local ks::S result;
        result = engine::json::dump(value);
        return result.c_str();
    });
}

KSModel* ks_speech_open(const char* executable) {
    using namespace ks;
    return embedded::boundary<KSModel*>([&] {
        check(executable && fs::is_regular_file(executable), "speech executable");
        auto worker = fs::canonical(executable).parent_path() / "ks_speech_worker";
        check(fs::is_regular_file(worker) && access(worker.c_str(), X_OK) == 0, "speech worker unavailable", 503);
        embedded::initialize_memory();
        auto m = std::make_unique<KSModel>();
        m->speech = worker.string();
        m->description = serialize(O{{"architecture", "AppleSpeech"},
                                     {"backend", "on-device"},
                                     {"tasks", A{"speech.recognize", "speech.synthesize"}},
                                     {"inputs", A{"audio", "text"}},
                                     {"outputs", A{"text", "pcm_s16le", "wav"}},
                                     {"timestamps", "segment_us"},
                                     {"max_audio_seconds", 600},
                                     {"max_input_bytes", 128 << 20},
                                     {"max_text_bytes", 8192},
                                     {"min_speed", 0.5},
                                     {"max_speed", 2.0}});
        return m.release();
    });
}
KSPrepared* ks_prepare_speech(const KSModel* m, KSTask task, const char* input, const char* locale, const char* voice,
                              double speed, const char* output) {
    return ks::MediaEndpoints::prepare_speech(m, task, input, locale, voice, speed, output, {});
}
KSPrepared* ks_prepare_speech_paragraph(const KSModel* m, const char* text, const char* locale,
                                        const char* voice, uint32_t paragraph, int expanded_standalone_letters) {
    return embedded::boundary<KSPrepared*>([&] {
        ks::check(m && m->qwenSpeech && !m->qwenSpeech->base && paragraph, "paragraph requires Qwen3-TTS CustomVoice");
        auto p = std::make_unique<KSPrepared>();
        auto plan = std::make_shared<embedded::SpeechPlan>(m->speech, KS_SPEECH_SYNTHESIZE, text, locale,
                                                           voice ? voice : "", 1., "", m->qwenSpeech);
        plan->request["paragraph"] = paragraph;
        if (expanded_standalone_letters) plan->request["expanded_standalone_letters"] = true;
        p->speech = std::move(plan);
        return p.release();
    });
}
KSPrepared* ks_prepare_reader_letters(const KSModel* m, const char* text, const char* locale, const char* voice) {
    return embedded::boundary<KSPrepared*>([&] {
        ks::check(m && m->qwenSpeech && !m->qwenSpeech->base, "reader letter expansion requires Qwen3-TTS CustomVoice");
        auto p = std::make_unique<KSPrepared>();
        auto plan = std::make_shared<embedded::SpeechPlan>(m->speech, KS_SPEECH_SYNTHESIZE, text, locale,
                                                           voice ? voice : "", 1., "", m->qwenSpeech);
        plan->request["expanded_standalone_letters"] = true;
        p->speech = std::move(plan);
        return p.release();
    });
}
KSPrepared* ks_prepare_voice_clone(const KSModel* m, const char* text, const char* locale, const char* reference,
                                   const char* transcript, const char* output) {
    return ks::MediaEndpoints::prepare_speech(m, KS_SPEECH_SYNTHESIZE, text, locale, "", 1., output, {},
                                               reference ? reference : "", transcript);
}
} // extern "C"

KSModel* ks::MediaEndpoints::open_model(const char* executable, const char* checkpoint, uint32_t context,
                                         const char* mode, const char* kv, const std::function<void()>& probe) {
    using namespace ks;
    return embedded::boundary<KSModel*>([&] {
        check(checkpoint && *checkpoint, "checkpoint");
        check(kv && (S(kv) == "bf16" || (context && S(kv) == "int8")), "KV format");
        const auto root = checkpoint_path(checkpoint);
        if (!context && fs::is_regular_file(root / "config.json")) {
            const auto raw = read(root / "config.json");
            boost::system::error_code ec;
            auto parsed = j::parse(raw, ec, {}, {.numbers = j::number_precision::precise});
            check(!ec && parsed.is_object(), "invalid config.json");
            const auto& cfg = parsed.as_object();
            if (get(cfg, "model_type") == "qwen3_tts" || cfg.contains("tts_model_type")) {
                check(get(cfg, "model_type") == "qwen3_tts", "invalid Qwen3-TTS model_type");
                check(bool(engine::json::parse(raw)), "invalid Qwen3-TTS config.json");
                check(executable && fs::is_regular_file(executable) && mode && S(mode) == "native",
                      "Qwen3-TTS configuration");
                auto worker = fs::canonical(executable).parent_path() / "ks_speech_worker";
#ifndef ENGINE_HAS_METAL_PROJECTION
                check(false, "Qwen3-TTS requires Metal", 503);
#endif
                if (get(cfg, "tts_model_type") == "base") {
                    check(
                        fs::is_regular_file(worker) && access(worker.c_str(), X_OK) == 0, "Missing speech worker", 503);
                }
                embedded::initialize_memory();
                auto m = std::make_unique<KSModel>();
                m->speech = worker.string();
                m->qwenSpeech = std::make_shared<embedded::QwenSpeech>(root, cfg, fs::canonical(executable).string(), probe);
                m->description = m->qwenSpeech->descriptor();
                return m.release();
            }
        }
#ifdef ENGINE_HAS_METAL_PROJECTION
        if (!context && fs::is_regular_file(root / "model_index.json")) {
            check(mode && S(mode) == "native", "image model requires native mode and context 0");
            embedded::initialize_memory();
            const auto start = std::chrono::steady_clock::now();
            auto files = inventory(root, probe);
            auto identity = sha(serialize(seal(root, files, nullptr, probe)));
            auto verify = [root, files = std::move(files)](const std::function<void()>& check_connection = {}) {
                const bool same = inventory(root, check_connection) == files;
                if (check_connection) check_connection();
                check(same, "image artifact changed", 409);
            };
            auto model =
                engine::image::open(root,
                                    identity,
                                    verify,
                                    std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
            verify(probe);
            auto desc = serialize(O{{"architecture", "Qwen-Image-2.1"},
                                    {"identity", model.identity},
                                    {"backend", "metal"},
                                    {"tasks", A{"image.generate", "image.edit"}},
                                    {"inputs", A{"text", "image"}},
                                    {"outputs", A{"png"}},
                                    {"bits", model.quantized ? 4 : 16},
                                    {"max_references", 8},
                                    {"max_latent_tokens", engine::image::max_latent_tokens}});
            return new KSModel{nullptr, desc, 0, std::move(model)};
        }
#endif
        check(executable && checkpoint && mode && context && context <= 131072, "configuration");
        auto binary = fs::canonical(executable);
        check(access(binary.c_str(), X_OK) == 0 && (S(mode) == "native" || S(mode) == "dflash2" || S(mode) == "mtp"),
              "backend");
        std::lock_guard lock(embedded::setup);
        // Only a successful language open pins process-wide execution settings.
        static bool bound = false;
        if (bound) {
            check(opt.exe == binary && opt.mode == mode && opt.kv == kv,
                  "process runtime configuration already bound",
                  409);
        } else {
            opt.exe = binary;
            opt.mode = mode;
            opt.kv = kv;
            embedded::initialize_memory();
        }
        auto descriptor = describe(root);
        auto manifest = seal(root, inventory(root));
        auto m = Model::resolve(O{{"descriptor", descriptor},
                                  {"manifest", manifest},
                                  {"context", context},
                                  {"path", root.string()},
                                  {"id", "embedded"},
                                  {"bits", registration_bits(descriptor)}});
        descriptor["identity"] = m->digest;
        descriptor["context"] = context;
        descriptor["mode"] = mode;
        descriptor["kv_format"] = opt.kv;
        const bool vision = vision_artifacts_supported(m->entry);
        descriptor["visual"] = vision;
        descriptor["tasks"] = A{"chat"};
        descriptor["inputs"] = vision ? A{"text", "image", "video"} : A{"text"};
        A combinations{A{"text"}};
        descriptor["default_max_output_tokens"] = 4096;
        descriptor["max_output_tokens"] = context - 1;
        if (vision) {
            combinations.emplace_back(A{"text", "image"});
            combinations.emplace_back(A{"text", "video"});
            combinations.emplace_back(A{"text", "image", "video"});
            descriptor["max_visual_tokens"] = MediaLimits::visualTokens;
            descriptor["max_media_items"] = MediaLimits::items;
            descriptor["max_media_bytes"] = MediaLimits::decodedBytes;
            descriptor["max_image_tokens"] = MediaLimits::imageTokens;
            descriptor["max_original_pixels"] = MediaLimits::originalPixels;
            descriptor["max_video_group_tokens"] = MediaLimits::videoGroupTokens;
            descriptor["max_video_frames"] = MediaLimits::sampledFrames;
            descriptor["max_video_duration_us"] = MediaLimits::videoDurationUs;
            descriptor["max_video_source_frames"] = 72000;
            descriptor["max_video_raster_pixels"] = 67108864;
            descriptor["max_source_pixels"] = 16777216;
            descriptor["max_source_dimension"] = 8192;
            descriptor["max_aspect_ratio"] = 64;
        }
        descriptor["input_combinations"] = std::move(combinations);
        descriptor["outputs"] = A{"text"};
        descriptor["tool_probe"] = true;
        auto* opened = new KSModel{m, serialize(descriptor), context};
        bound = true;
        return opened;
    });
}

extern "C" {
KSModel*
ks_model_open(const char* executable, const char* checkpoint, uint32_t context, const char* mode, const char* kv) {
    return ks::MediaEndpoints::open_model(executable, checkpoint, context, mode, kv, {});
}
const char* ks_model_descriptor(const KSModel* model) {
    return model ? model->description.c_str() : "";
}
uint32_t ks_context_limit(const KSModel* model) {
    return model ? model->context : 0;
}
uint32_t ks_session_context_limit(const KSModel* m, const char* session) {
    using namespace ks;
    return embedded::boundary<uint32_t>([&]() -> uint32_t {
        check(m && m->model, "expected chat model");
        const auto id = embedded::key(*m->model, session);
        std::lock_guard lock(runtime.mutex);
        for (const auto& resident : runtime.slots) {
            if (resident.model && !resident.discard_on_release && resident.target == id &&
                resident.model->digest == m->model->digest) {
                return resident.model->entry.at("context").to_number<uint32_t>();
            }
        }
        throw Error("Session not resident", 404);
    });
}
KSPrepared* ks_prepare(const KSModel* m, KSTask task, const char* body, const KSImageRequest* image) {
    using namespace ks;
    return embedded::boundary<KSPrepared*>([&] {
#ifdef ENGINE_HAS_METAL_PROJECTION
        if (m && m->image) {
            check(image && !body, "expected image request");
            return MediaEndpoints::prepare_image(m, task, *image, {});
        }
#endif
        check(m && m->model && body && !image && task == KS_CHAT, "expected chat request");
        const std::string_view wire{body};
        check(wire.size() <= requestBodyLimit, "body", 413);
        auto obj = Request::parse_body(wire, "JSON");
        obj["model"] = "embedded";
        obj["stream"] = true;
        return new KSPrepared{std::make_shared<embedded::Input>(m->model, obj)};
    });
}
KSAudioFormat ks_audio_format(const KSPrepared* p) {
    return p && p->speech ? p->speech->audio : KSAudioFormat{};
}
KSResources ks_resources(const KSPrepared* p) {
    if (!p) {
        return {};
    }
    if (p->speech) {
        return p->speech->resources;
    }
#ifdef ENGINE_HAS_METAL_PROJECTION
    if (p->image) {
        auto& i = *p->image;
        return {i.bytes, i.tokens, i.steps, i.latent_tokens, i.references};
    }
#endif
    return {
        p->input->model->bytes + p->input->request.media.reservation(), uint32_t(p->input->prepared.tokens), 0, 0, 0};
}
KSMediaResources ks_media_resources(const KSPrepared* p, uint32_t index) {
    if (!p || !p->input || index >= p->input->request.media.jobs.size()) {
        return {};
    }
    const auto& job = p->input->request.media.jobs[index];
    const bool video = job.args[3] == "video";
    const auto slots = uint32_t(job.plan[2].as_array().size());
    const auto groups = (slots + 1) / 2;
    // Sliding windows [A,B,B,C,C] use three source frames, not five.
    const auto frames = video && job.plan[3].as_bool() ? groups : slots;
    return {uint32_t(job.plan[0].as_int64()),
            uint32_t(job.plan[1].as_int64()),
            uint32_t(job.w),
            uint32_t(job.h),
            uint32_t(video),
            frames,
            groups,
            groups * job.w * job.h};
}
KSMediaFormat ks_media_format(const KSPrepared* p, uint32_t index) {
    if (!p || !p->input || index >= p->input->request.media.jobs.size()) {
        return {};
    }
    const auto& job = p->input->request.media.jobs[index];
    KSMediaFormat format{4, "BGRA8-sRGB", 0, 0};
    if (job.args[3] == "video") {
        if (job.plan.size() < 9 || !job.plan[7].is_int64() || !job.plan[8].is_int64()) {
            return {};
        }
        format.start_us = job.plan[7].as_int64();
        format.end_us = job.plan[8].as_int64();
    }
    return format;
}
int64_t ks_media_timestamp_us(const KSPrepared* p, uint32_t index, uint32_t frame) {
    const auto item = ks_media_resources(p, index);
    if (!item.video || frame >= item.sampled_frames) {
        return -1;
    }
    const auto& plan = p->input->request.media.jobs[index].plan;
    // Overlapping slots are [A,B,B,C,C,...]. Select each source sample once.
    const auto slot = plan[3].as_bool() && frame ? 2 * frame - 1 : frame;
    return plan[2].as_array()[slot].as_int64();
}
KSChatResources ks_chat_resources(const KSPrepared* p) {
    if (!p || !p->input) {
        return {};
    }
    const auto& input = *p->input;
    const auto& media = input.request.media;
    KSChatResources result{};
    result.input_tokens = input.prepared.tokens;
    result.context = input.model->entry.at("context").to_number<uint32_t>();
    result.output_tokens = input.prepared.budget;
    result.state_bytes = input.model->restore_budget;
    result.media_workspace_bytes = media.reservation();
    result.decoded_bytes = media.bytes;
    result.visual_tokens = uint32_t(media.rows);
    result.media_count = uint32_t(media.jobs.size());
    for (uint32_t i = 0; i < result.media_count; ++i) {
        const auto item = ks_media_resources(p, i);
        result.input_pixels += uint64_t(item.width) * item.height * item.sampled_frames;
        if (item.video) {
            result.video_frames += item.sampled_frames;
        }
    }
    return result;
}
void ks_cancel_prepared(KSPrepared* p) {
    if (p) {
        *p->cancelled = true;
        p->revoke.request_stop();
        ks::runtime.changed.notify_all();
    }
}
KSPermit* ks_admit(KSPrepared* p, const char* session) {
    return ks_admit_for(p, session, 60000);
}
KSPermit* ks_admit_for(KSPrepared* p, const char* session, uint32_t ms) {
    using namespace ks;
    return embedded::boundary<KSPermit*>([&] {
        check(p, "request");
        check(ms && ms <= 60000, "permit lifetime");
        auto probe = [flag = p->cancelled] { check(!*flag, "cancelled", 499); };
        probe();
        if (!p->input) {
            check(!session, "media requires a one-shot target");
            return media_permit(p, ms, std::chrono::milliseconds(0), probe).first;
        }
        auto ticket = std::make_unique<KSPermit>();
        auto& input = *p->input;
        // A one-shot chat still needs an independent writable session.
        auto id = session ? embedded::key(*input.model, session) : uid("anonymous_");
        auto slot = embedded::slot(id);
        auto lease = std::make_shared<embedded::Lease>();
        check(!input.leased.exchange(true), "prepared request already leased", 409);
        lease->input = p->input;
        auto guard = lock_interruptibly(slot->mutex, probe);
        const auto epoch = slot->epoch.load();
        guard.unlock();
        // Admission invokes this while holding the runtime mutex. Never take
        // the session mutex here: reset acquires the two in the opposite order.
        auto current = [slot, epoch] { check(slot->epoch.load() == epoch, "session reset", 409); };
        auto& media = input.request.media;
        lease->permit.reset(new Runtime::Permit(runtime.admit(
            input.model,
            id,
            [current, probe] {
                current();
                probe();
            },
            media.workspace())));
        current();
        lease->permit->media = media.pin(input.model->digest);
        lease->permit->slot.child.cancelled = [current, flag = p->cancelled] {
            current();
            return flag->load();
        };
        pin_prefix(*lease->permit, input.request, input.prepared, *input.model);
        guard = lock_interruptibly(slot->mutex, [&] {
            current();
            probe();
        });
        slot->active = lease;
        ticket->slot = slot;
        ticket->lease = lease;
        ticket->arm(ms, *p, AdmissionClock::now());
        return ticket.release();
    });
}
KSGeneration* ks_begin(KSPrepared* input, KSPermit* ticket) {
    using namespace ks;
    return embedded::boundary<KSGeneration*>([&] {
        check(input && ticket, "permit", 409);
        std::unique_lock consume(ticket->mutex);
        check(!ticket->closed && std::chrono::steady_clock::now() < ticket->limit, "expired or consumed permit", 409);
        check(!*input->cancelled, "cancelled", 499);
        // Consume a matching permit before rechecking the snapshot. Cancellation
        // can then complete without waiting for filesystem I/O under the ticket lock.
        auto activate = [&](auto end, const auto& verify) {
            auto connected = std::move(ticket->activation_probe);
            consume.unlock();
            auto probe = [&] {
                check(!*input->cancelled, "cancelled", 499);
                check_media_deadline(end);
                if (connected) connected();
            };
            try {
                verify(probe);
            }
            catch (...) {
                check(!*input->cancelled, "cancelled", 499);
                check_media_deadline(end);
                throw;
            }
            probe();
        };
        if (ticket->speech) {
            check(input->speech == ticket->speech->plan, "speech permit mismatch", 409);
            auto g = std::make_unique<KSGeneration>();
            ticket->disarm();
            g->speech = std::move(ticket->speech);
            activate(g->speech->service_end, [&](const auto& probe) {
                if (input->speech->qwen) {
                    input->speech->qwen->verify(probe);
                }
            });
            return g.release();
        }
#ifdef ENGINE_HAS_METAL_PROJECTION
        if (ticket->image) {
            check(input->image == ticket->image->plan, "image permit mismatch", 409);
            auto g = std::make_unique<KSGeneration>();
            ticket->disarm();
            g->image = std::move(ticket->image);
            activate(g->image->service_end, input->image->verify);
            return g.release();
        }
#endif
        check(input && ticket && ticket->lease, "permit", 409);
        auto lease = ticket->lease;
        std::lock_guard guard(lease->mutex);
        check(lease->input == input->input && lease->permit && !lease->started && !lease->cancelled,
              "permit mismatch",
              409);
        ticket->disarm();
        lease->started = true;
        auto generation = std::make_unique<KSGeneration>(KSGeneration{ticket->slot, std::move(ticket->lease)});
        auto& p = *lease->input;
        lease->permit->slot.child.cancelled = [l = lease.get(), flag = input->cancelled] {
            return l->cancelled.load() || flag->load();
        };
        auto prefix = prepare_prefix(*lease->permit, p.request, *p.model);
        check(!*input->cancelled && !lease->cancelled, "cancelled", 499);
        lease->permit->slot.child.cancelled = [l = lease.get()] { return l->cancelled.load(); };
        lease->start_output(Output::cached_count(prefix, p.prepared.tokens));
        return generation.release();
    });
}
const char* ks_next(KSGeneration* g) {
    using namespace ks;
    return embedded::boundary<const char*>([&]() -> const char* {
        check(g, "generation");
        if (g->speech) {
            return g->speech->next();
        }
#ifdef ENGINE_HAS_METAL_PROJECTION
        if (g->image)
            return g->image->next();
#endif
        auto& l = *g->lease;
        std::lock_guard guard(l.mutex);
        try {
            while (true) {
                check(!l.cancelled, "cancelled", 499);
                if (!l.events.empty()) {
                    l.current = std::move(l.events.front());
                    l.events.pop_front();
                    return l.current.c_str();
                }
                check(bool(l.permit), "finished", 410);
                auto& child = l.permit->slot.child;
                auto part = l.permit->generation_part();
                if (part.is_null()) {
                    child.send("go");
                    continue;
                }
                if (part.is_array()) {
                    l.output->finish_worker(part.as_array(), l.input->prepared.budget, l.permit->next);
                    check(!l.cancelled, "cancelled", 499);
                    l.permit->healthy = true;
                    // Remaining events own their serialized bytes. Neither the
                    // output adapter nor the prepared input is needed to drain them.
                    l.release();
                } else {
                    l.output->push(str(part));
                }
            }
        }
        catch (...) {
            l.events.clear();
            l.release();
            throw;
        }
    });
}
int ks_model_probe_tools(const KSModel* model, int probe) {
    using namespace ks;
    return embedded::boundary<int>([&] {
        check(model && model->model && model->model->unchanged(), "tool probe requires a current chat model");
        const auto session = uid("tool-probe-");
        auto send = [&](const O& body) -> V {
            std::unique_ptr<KSPrepared, decltype(&ks_prepared_close)> input(
                ks_prepare(model, KS_CHAT, serialize(body).c_str(), nullptr), ks_prepared_close);
            check(bool(input), "probe prepare");
            std::unique_ptr<KSPermit, decltype(&ks_permit_close)> permit(ks_admit(input.get(), session.c_str()),
                                                                         ks_permit_close);
            check(bool(permit), "probe admission");
            std::unique_ptr<KSGeneration, decltype(&ks_generation_close)> generation(
                ks_begin(input.get(), permit.get()), ks_generation_close);
            check(bool(generation), "probe activation");
            while (auto raw = ks_next(generation.get())) {
                auto event = j::parse(raw, {}, precise_json_options);
                if (event.at("type") == "response.completed") {
                    auto source = engine::json::parse(raw);
                    check(bool(source), "invalid probe JSON");
                    validate_probe_scores(source->at("response"));
                    return event.at("response");
                }
                if (event.at("type") == "response.incomplete") {
                    break;
                }
            }
            throw Error("incomplete tool probe");
        };
        return int(probe_tools("embedded", probe, send) && model->model->unchanged());
    });
}
void ks_cancel(KSGeneration* g) {
    if (g) {
        if (g->speech) {
            g->speech->cancel();
            return;
        }
#ifdef ENGINE_HAS_METAL_PROJECTION
        if (g->image) {
            g->image->cancel();
            return;
        }
#endif
        auto& lease = *g->lease;
        // Signal first so an in-flight receive can leave the critical section.
        // An idle reader may never call next() again.
        lease.cancelled = true;
        std::lock_guard guard(lease.mutex);
        lease.release();
    }
}
int ks_reset(const KSModel* m, const char* session) {
    using namespace ks;
    return embedded::boundary<int>([&] {
        check(m && m->model, "expected chat model");
        auto id = embedded::key(*m->model, session);
        auto slot = embedded::slot(id);
        std::lock_guard guard(slot->mutex);
        ++slot->epoch;
        if (auto l = slot->active.lock()) {
            l->cancelled = true;
            std::lock_guard state(l->mutex);
            l->release();
        }
        std::unique_lock lock(runtime.mutex);
        for (auto& resident : runtime.slots) {
            if (resident.target != id) {
                continue;
            }
            if (resident.busy) {
                resident.discard_on_release = true;
            } else {
                runtime.close_idle(resident, lock);
            }
        }
        runtime.changed.notify_all();
        return 1;
    });
}
void ks_model_close(KSModel* p) {
    delete p;
}
void ks_prepared_close(KSPrepared* p) {
    delete p;
}
void ks_permit_close(KSPermit* p) {
    delete p;
}
void ks_generation_close(KSGeneration* p) {
    delete p;
}
}
