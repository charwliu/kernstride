#pragma once
#include <algorithm>
#include <atomic>
#include <boost/beast/core/string.hpp>
#include <mutex>
#include <semaphore>
#include <stop_token>
#include <string_view>
#include <thread>
#include "admission.hpp"
#include "kernstride/inference_bridge.h"
#include "kernstride/json.hpp"
#include "registry.hpp"
#include "speech_text.hpp"

namespace ks {
struct MediaEndpoints {
    using ModelPtr = std::shared_ptr<KSModel>;
    struct Entry {
        S architecture;
        P path;
        std::timed_mutex mutex;
        ModelPtr model;
        std::atomic<bool> loaded{false};
    };
    std::map<S, std::unique_ptr<RegistrationLock>> registrations;
    std::map<S, Entry> registry;
    // Keep the structured error inside the server without extending the public C ABI.
    static Error last_error();
    template <class T>
    static T checked(T result) {
        if (!result) {
            throw last_error();
        }
        return result;
    }
    MediaEndpoints() {
        if (opt.speech) {
            registry["apple-speech"].architecture = "system";
        }
        for (const auto& [name, spec] : opt.media_models) {
            auto& item = registry[name];
            item.architecture = spec.first;
            item.path = spec.second;
        }
        for (const auto& [name, item] : registry) {
            registrations.emplace(name, std::make_unique<RegistrationLock>(name, RegistrationLock::Mode::shared));
        }
        for (auto& [name, item] : registry) {
            check(!has_registration(name), "duplicate model id", 409);
            load(name);
        }
    }
    static KSModel* open_model(const char*, const char*, uint32_t, const char*, const char*, const std::function<void()>&);
    ModelPtr load(const S& name, const std::function<void()>& probe = {}) try {
        auto& e = registry.at(name);
        auto guard = lock_interruptibly(e.mutex, probe);
        if (!e.model) {
            ModelPtr m(checked(e.architecture == "system"
                                   ? ks_speech_open(opt.exe.c_str())
                                   : open_model(opt.exe.c_str(), e.path.c_str(), 0, "native", "bf16", probe)),
                       ks_model_close);
            if (e.architecture != "system") {
                check(str(j::parse(ks_model_descriptor(m.get())).at("architecture")) == e.architecture,
                      "media architecture");
            }
            if (probe) probe();
            e.model = std::move(m);
            e.loaded = true;
        }
        return e.model;
    }
    catch (...) {
        if (probe) probe();
        throw;
    }
    static O locked_status(const Entry& e) {
        return O{{"architecture", e.architecture}, {"loaded", bool(e.model)}, {"busy", e.model.use_count() > 1}};
    }
    O stop(const S& name) {
        auto& e = registry.at(name);
        std::lock_guard guard(e.mutex);
        check(e.model.use_count() <= 1, "model busy", 409);
        e.model.reset();
        e.loaded = false;
        return locked_status(e);
    }
    O status() {
        O result;
        for (auto& [name, e] : registry) {
            std::unique_lock guard(e.mutex, std::try_to_lock);
            if (!guard) {
                result[name] = O{{"architecture", e.architecture}, {"loaded", e.loaded.load()}, {"busy", true}};
                continue;
            }
            result[name] = locked_status(e);
        }
        return result;
    }
    static constexpr std::array paths{
        "/v1/audio/speech", "/v1/audio/transcriptions", "/v1/images/generations", "/v1/images/edits"};
    static bool matches(const S& path) {
        return std::ranges::find(paths, path) != paths.end();
    }
    A endpoints(const S& name) const {
        A result;
        for (const auto path : paths) {
            if (enabled(path, name)) {
                result.emplace_back(path);
            }
        }
        return result;
    }
    bool enabled(const S& path, const S& id = {}) const {
        for (const auto& [name, e] : registry) {
            if (!id.empty() && name != id) {
                continue;
            }
            if (path == "/v1/audio/transcriptions" && e.architecture == "system") {
                return true;
            }
            if (path == "/v1/audio/speech" && e.architecture != "Qwen-Image-2.1") {
                return true;
            }
            if (path.starts_with("/v1/images/") && e.architecture == "Qwen-Image-2.1") {
                return true;
            }
        }
        return false;
    }
    std::vector<S> names() const {
        std::vector<S> ids;
        for (const auto& [name, e] : registry) {
            ids.push_back(name);
        }
        return ids;
    }
    // Client data never supplies a path. Only the server chooses local filenames.
    static bool tokenChar(char c) {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
               std::string_view("!#$%&'*+-.^_`|~").find(c) != S::npos;
    }
    static bool headerChar(unsigned char c) {
        return c == '\t' || (c >= 32 && c != 127);
    }
    // Consume the entire suffix. A valid prefix must not hide a malformed second parameter.
    static S parameter(const S& header, const S& name) {
        const S error = name.empty() ? "Content-Type" : "multipart " + name;
        auto pos = header.find(';');
        if (pos == S::npos && name.empty()) {
            return {};
        }
        check(pos != S::npos, error);
        auto space = [&] {
            while (pos < header.size() && (header[pos] == ' ' || header[pos] == '\t')) {
                ++pos;
            }
        };
        auto token = [&] {
            auto first = pos;
            while (pos < header.size() && tokenChar(header[pos])) {
                ++pos;
            }
            check(pos > first, error);
            return header.substr(first, pos - first);
        };
        S value;
        bool seenName = false, seenBoundary = false;
        while (pos < header.size()) {
            check(header[pos++] == ';', error);
            space();
            auto key = token();
            space();
            check(pos < header.size() && header[pos++] == '=', error);
            space();
            S text;
            if (pos < header.size() && header[pos] == '"') {
                ++pos;
                while (pos < header.size() && header[pos] != '"') {
                    if (header[pos] == '\\') {
                        ++pos;
                    }
                    check(pos < header.size() && headerChar(header[pos]), error);
                    text += header[pos++];
                }
                check(pos < header.size(), error);
                ++pos;
            } else {
                text = token();
            }
            // Duplicates are invalid even when this header uses the other parameter.
            if (boost::beast::iequals(key, "name")) {
                check(!seenName, error);
                seenName = true;
            } else if (boost::beast::iequals(key, "boundary")) {
                check(!seenBoundary, error);
                seenBoundary = true;
            }
            if (boost::beast::iequals(key, name)) {
                check(!text.empty(), error);
                value = std::move(text);
            }
            space();
        }
        check(name.empty() || !value.empty(), error);
        return value;
    }
    // An empty boundary selects JSON. Validate the whole header before 100 Continue.
    static S upload_boundary(const S& content) {
        auto type = trim(content.substr(0, content.find(';')));
        if (boost::beast::iequals(type, "application/json")) {
            return parameter(content, {});
        }
        check(boost::beast::iequals(type, "multipart/form-data"), "Content-Type");
        S boundary = parameter(content, "boundary");
        check(boundary.size() <= 70 && boundary.back() != ' ' &&
                  boundary.find_first_not_of("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
                                             "'()+_,-./:=? ") == S::npos,
              "multipart boundary");
        return boundary;
    }
    O parse(const S& content, const S& body) const {
        return parse_body(upload_boundary(content), body);
    }
    O parse_body(const S& boundary, const S& body, const std::function<void()>& probe = {}) const {
        bool unit_speed = true;
        auto validate = [&](std::string_view key, const engine::json::Value& value) {
            const auto* number = std::get_if<engine::json::Number>(&value.data);
            check(number != nullptr, S(key));
            const auto& text = number->text;
            if (key == "guidance") {
                check(decimal_order(text, 1) >= 0 && decimal_order(text, 1, 2) <= 0, "guidance");
            } else {
                check(decimal_order(text, 5, -1) >= 0 && decimal_order(text, 2) <= 0, "speed");
                unit_speed = decimal_order(text, 1) == 0;
            }
        };
        // Multipart fields can arrive before the model name.
        auto check_speed = [&](const O& fields) {
            const auto* model = fields.if_contains("model");
            if (unit_speed || !model || !model->is_string()) return;
            auto it = registry.find(str(*model));
            check(it == registry.end() || it->second.architecture != "Qwen3-TTS", "speed");
        };
        if (boundary.empty()) {
            {
                if (probe) probe();
                auto parsed = engine::json::parse_interruptibly(body, probe);
                check(parsed && std::holds_alternative<engine::json::Value::Object>(parsed->data), "JSON");
                for (auto key : {"guidance", "speed"}) {
                    if (auto value = parsed->find(key)) validate(key, *value);
                }
            }
            auto value = parse_precise(body, probe, "JSON");
            check(value.is_object(), "JSON");
            if (probe) probe();
            check_speed(value.as_object());
            return std::move(value.as_object());
        }
        auto marker = "--" + boundary;
        O result;
        A images;
        S imageField;
        size_t pos = 0;
        while (true) {
            if (probe) probe();
            check(body.compare(pos, marker.size(), marker) == 0, "multipart delimiter");
            pos += marker.size();
            if (body.compare(pos, 2, "--") == 0) {
                check(body.size() == pos + 2 || body.substr(pos + 2) == "\r\n", "multipart end");
                break;
            }
            check(body.compare(pos, 2, "\r\n") == 0, "multipart header");
            auto end = std::string_view(body).substr(0, pos + 4100).find("\r\n\r\n", pos);
            check(end != S::npos && end - pos <= 4096, "multipart header");
            S key;
            for (size_t line = pos + 2; line < end;) {
                auto next = body.find("\r\n", line);
                auto header = body.substr(line, next - line);
                auto colon = header.find(':');
                check(colon != S::npos && colon > 0 && std::all_of(header.begin(), header.begin() + colon, tokenChar) &&
                          std::all_of(header.begin() + colon + 1, header.end(), headerChar),
                      "multipart header");
                auto fieldName = header.substr(0, colon);
                if (boost::beast::iequals(fieldName, "Content-Type")) {
                    auto content = header.substr(colon + 1);
                    auto type = trim(content.substr(0, content.find(';')));
                    auto slash = type.find('/');
                    check(slash != S::npos && slash > 0 && slash + 1 < type.size() &&
                              std::all_of(type.begin(), type.begin() + slash, tokenChar) &&
                              std::all_of(type.begin() + slash + 1, type.end(), tokenChar),
                          "Content-Type");
                    parameter(content, {});
                } else if (boost::beast::iequals(fieldName, "Content-Disposition")) {
                    auto disposition = header.substr(colon + 1);
                    check(key.empty() &&
                              boost::beast::iequals(trim(disposition.substr(0, disposition.find(';'))), "form-data"),
                          "multipart disposition");
                    key = parameter(disposition, "name");
                }
                line = next + 2;
            }
            check(!key.empty() && key.find('\0') == S::npos && engine::json::valid_utf8(key), "multipart name");
            // A boundary prefix inside binary media is ordinary payload.
            const auto delimiter = "\r\n" + marker;
            pos = end + 4;
            // Include the delimiter tail so a boundary may straddle two scans.
            constexpr size_t block = 256 << 10;
            size_t next_probe = pos;
            for (;;) {
                if (pos >= next_probe) {
                    if (probe) probe();
                    next_probe = pos + block;
                }
                auto window = std::string_view(body).substr(0, next_probe + delimiter.size() - 1);
                pos = window.find(delimiter, pos);
                if (pos == S::npos) {
                    check(window.size() < body.size(), "multipart field");
                    pos = next_probe;
                    continue;
                }
                const auto suffix = pos + delimiter.size();
                if (body.compare(suffix, 2, "\r\n") == 0) {
                    break;
                }
                if (body.compare(suffix, 2, "--") == 0 &&
                    (suffix + 2 == body.size() ||
                     (suffix + 4 == body.size() && body.compare(suffix + 2, 2, "\r\n") == 0))) {
                    break;
                }
                pos = suffix;
            }
            check(pos != S::npos && !result.contains(key), "multipart field");
            auto value = std::string_view(body).substr(end + 4, pos - end - 4);
            if (key == "image" || key == "image[]") {
                // Retain the wire order and defer scalar/array selection until the final boundary.
                check((images.empty() || key == imageField) && images.size() < 8, "image");
                imageField = key;
                images.emplace_back(base64(value, false, probe));
            } else if (key == "file" || key == "reference_audio") {
                result[key] = base64(value, false, probe);
            } else if (key == "steps" || key == "seed" || key == "n" || key == "guidance" || key == "speed" ||
                       key == "stream") {
                if (key == "guidance" || key == "speed") {
                    auto parsed = engine::json::parse_interruptibly(value, probe);
                    check(bool(parsed), key);
                    validate(key, *parsed);
                }
                result[key] = parse_precise(value, probe, key);
            } else {
                // Validate and copy complete scalars even before the endpoint checks field sizes.
                j::string text;
                text.reserve(value.size());
                while (!value.empty()) {
                    if (probe) probe();
                    size_t n = std::min<size_t>(value.size(), 65536);
                    if (n < value.size()) {
                        const auto limit = n - 3;
                        while (n > limit && (uint8_t(value[n]) & 0xc0) == 0x80) --n;
                    }
                    check(engine::json::valid_utf8(value.substr(0, n)), key);
                    text.append(value.substr(0, n));
                    value.remove_prefix(n);
                }
                result[key] = std::move(text);
            }
            pos += 2;
        }
        check_speed(result);
        if (images.size() == 1 && imageField == "image") {
            result["image"] = std::move(images.front());
        } else if (!images.empty()) {
            result["image"] = std::move(images);
        }
        return result;
    }
    static S sse(const O& event, const std::function<void()>& probe = {}) {
        return serialize_checked(event, probe, "event: " + field(event, "type") + "\ndata: ") + "\n\n";
    }
    struct Transfer {
        std::function<void()> connected;
        std::function<void(const S&)> emit;
        std::chrono::milliseconds wait, service;
        bool stream;
    };
    static KSPrepared* prepare_image(const KSModel*, KSTask, const KSImageRequest&, const std::function<void()>&);
    static KSPrepared* prepare_speech(const KSModel*, KSTask, const char* input, const char* locale,
                                      const char* voice, double speed, const char* output,
                                      const std::function<void()>& connected, const char* reference = nullptr,
                                      const char* transcript = nullptr);
    static std::pair<KSPermit*, AdmissionClock::time_point> admit(KSPrepared*, const Transfer&);
    static O run(KSPrepared* raw, const Transfer& transfer) {
        std::unique_ptr<KSPrepared, decltype(&ks_prepared_close)> p(checked(raw), ks_prepared_close);
        auto [permit, end] = admit(p.get(), transfer);
        std::unique_ptr<KSPermit, decltype(&ks_permit_close)> ticket(permit, ks_permit_close);
        auto connected = [&] {
            check_media_deadline(end);
            transfer.connected();
        };
        connected();
        std::unique_ptr<KSGeneration, decltype(&ks_generation_close)> g(ks_begin(p.get(), ticket.get()),
                                                                        ks_generation_close);
        // Activation can block on identity checks. Apply the service deadline on both outcomes.
        connected();
        checked(g.get());
        std::jthread monitor([&](std::stop_token stop) {
            std::binary_semaphore wake{0};
            std::stop_callback notify(stop, [&] { wake.release(); });
            while (!stop.stop_requested()) {
                try {
                    connected();
                }
                catch (...) {
                    ks_cancel(g.get());
                    return;
                }
                if (wake.try_acquire_for(std::chrono::milliseconds(20))) return;
            }
        });
        for (;;) {
            connected();
            auto line = ks_next(g.get());
            if (!line) connected();
            auto event = j::parse(checked(line)).as_object();
            auto type = field(event, "type");
            if (type == "image.completed" || type == "speech.completed") {
                // Publication or streaming completion already committed in ks_next.
                // Only the connection can still stop response construction.
                transfer.connected();
                return event;
            }
            connected();
            check(type == "image.progress" || type == "speech.segment" || type == "speech.audio", "media event", 500);
            if (transfer.stream) {
                auto frame = sse(event, connected);
                // The post-pull connection probe and SSE encoding can outlast the service budget.
                check_media_deadline(end);
                transfer.emit(frame);
            }
        }
    }
    // Output files belong to the completed request. Do not apply its service
    // deadline again while reading, encoding or forwarding the result.
    static S read_output(const P& path, const Transfer& transfer) {
        transfer.connected();
        std::ifstream input(path, std::ios::binary);
        check(bool(input), "file");
        S data;
        std::vector<char> block(256 << 10);
        while (input) {
            input.read(block.data(), block.size());
            transfer.connected();
            data.append(block.data(), input.gcount());
        }
        check(input.eof() && !input.bad(), "file");
        return data;
    }
    static std::pair<S, S> terminal(O event, const char* type, const Transfer& transfer) {
        S data;
        if (transfer.stream) {
            event["type"] = type;
            data = "event: "s + type + "\ndata: ";
        }
        data = serialize_checked(event, transfer.connected, std::move(data));
        if (transfer.stream) data += "\n\n";
        transfer.connected();
        return {transfer.stream ? "text/event-stream" : "application/json", std::move(data)};
    }
    std::pair<S, S> handle(const S& path, const O& body, const Transfer& transfer) {
        Temp temp;
        auto save = [&](std::string_view encoded, S name, const S& key) {
            S data;
            try {
                data = base64(encoded, true, transfer.connected);
            }
            catch (const Error& e) {
                if (e.status != 400) throw;
                throw Error(key, e.status, e.code);
            }
            check(!data.empty(), key);
            if (transfer.connected) transfer.connected();
            P file = temp.path / name;
            atomic(file, data, true, transfer.connected);
            return file;
        };
        for (auto key :
             {"model", "language", "response_format", "input", "voice", "file", "reference_audio", "reference_text"}) {
            if (auto value = body.if_contains(key)) {
                check(value->is_string() && value->as_string().find('\0') == S::npos, key);
            }
        }
        auto id = field(body, "model");
        check(!id.empty(), "model");
        auto resolve = [&] {
            if (transfer.connected) transfer.connected();
            if (!enabled(path, id)) {
                throw Error("model", 404, "model_not_found");
            }
        };
        auto locale = field(body, "language", "zh-CN");
        check(ks_speech_locale(locale.data(), locale.size()), "language");
        if (path == "/v1/audio/transcriptions") {
            keys(body, "model stream file language response_format");

            check(field(body, "response_format", "json") == "json", "response_format");
            check(body.contains("file"), "file");
            auto input = save(body.at("file").as_string(), "audio", "file");
            resolve();
            auto selected = load(id, transfer.connected);
            auto result = run(prepare_speech(selected.get(), KS_SPEECH_RECOGNIZE, input.c_str(), locale.c_str(),
                                             nullptr, 1, nullptr, transfer.connected), transfer);
            return terminal(O{{"text", result.at("text")}}, "speech.completed", transfer);
        }
        if (path == "/v1/audio/speech") {
            keys(body, "model stream input voice speed language response_format reference_audio reference_text");
            const auto* format = transfer.stream ? "pcm" : "wav";
            check(field(body, "response_format", format) == format, "response_format");
            auto text = field(body, "input"), voice = field(body, "voice");
            auto output = temp.path / "speech.wav";
            auto rate = body.contains("speed") ? body.at("speed") : V(1);
            check(rate.is_number(), "speed");
            auto speed = rate.to_number<double>();
            check(speed >= 0.5 && speed <= 2, "speed");
            check(text.size() <= 8192 && valid_speech_text(text), "input");
            check(voice.size() <= 256 && (voice.empty() || valid_speech_text(voice)), "voice");
            auto transcript = field(body, "reference_text");
            check(transcript.empty() || body.contains("reference_audio"), "reference_audio");
            check(transcript.size() <= 8192 && (transcript.empty() || valid_speech_text(transcript)), "reference_text");
            P reference;
            if (body.contains("reference_audio")) {
                check(voice.empty(), "voice");
                reference = save(body.at("reference_audio").as_string(), "reference", "reference_audio");
            }
            resolve();
            const bool system = registry.at(id).architecture == "system";
            check(system || speed == 1, "speed");
            const auto* destination = transfer.stream ? nullptr : output.c_str();
            check(reference.empty() || !system, "reference_audio");
            auto selected = load(id, transfer.connected);
            auto completed = run(prepare_speech(selected.get(), KS_SPEECH_SYNTHESIZE, text.c_str(), locale.c_str(),
                                               voice.c_str(), speed, destination, transfer.connected,
                                               reference.empty() ? nullptr : reference.c_str(), transcript.c_str()),
                                transfer);
            if (transfer.stream) {
                return terminal(std::move(completed), "speech.completed", transfer);
            }
            return {"audio/wav", read_output(output, transfer)};
        }
        keys(body, "model stream prompt size n response_format image steps seed guidance");

        bool edit = path == "/v1/images/edits";
        check(edit == body.contains("image"), "image");
        auto integer = [&](const S& key, uint64_t fallback) {
            auto v = body.if_contains(key);
            if (!v) {
                return fallback;
            }
            check(v->is_uint64() || (v->is_int64() && v->as_int64() >= 0), key);
            return v->to_number<uint64_t>();
        };
        check(integer("n", 1) == 1, "n");
        check(field(body, "response_format", "b64_json") == "b64_json", "response_format");
        check(get(body, "prompt").is_string(), "prompt");
        auto prompt = field(body, "prompt");
        check(!prompt.empty() && prompt.size() <= 32768 && prompt.find('\0') == S::npos, "prompt");
        if (auto v = body.if_contains("size")) {
            check(v->is_string(), "size");
        }
        auto size = field(body, "size", "1024x1024");
        check(std::regex_match(size, std::regex("[1-9][0-9]{1,4}x[1-9][0-9]{1,4}")), "size");
        KSImageRequest r{};
        auto output = temp.path / "out";
        r.output = output.c_str();
        r.prompt = prompt.c_str();
        r.width = std::stoul(size);
        r.height = std::stoul(size.substr(size.find('x') + 1));
        auto steps = integer("steps", 40);
        check(steps && steps <= 1000, "steps");
        r.steps = static_cast<unsigned>(steps);
        if (auto v = body.if_contains("guidance")) {
            check(v->is_number(), "guidance");
        }
        auto guidance = get(body, "guidance", 1).to_number<double>();
        check(guidance >= 1 && guidance <= 100, "guidance");
        r.guidance = static_cast<float>(guidance);
        r.seed = integer("seed", 0);
        check(r.width <= 4096 && r.height <= 4096 && !(r.width % 32 || r.height % 32) &&
                  r.width * r.height <= 16384 * 256,
              "size");
        r.reference_resolution = 1024;
        std::vector<P> inputs;
        std::vector<const char*> filenames;
        if (edit) {
            auto& files = body.at("image");
            if (files.is_array()) {
                check(!files.as_array().empty() && files.as_array().size() <= 8, "image");
                for (auto& file : files.as_array()) {
                    auto index = std::to_string(inputs.size());
                    auto key = "image[" + index + "]";
                    check(file.is_string(), key);
                    inputs.push_back(save(file.as_string(), index, key));
                }
            } else {
                check(files.is_string(), "image");
                inputs.push_back(save(files.as_string(), "ref", "image"));
            }
            for (auto& file : inputs) {
                filenames.push_back(file.c_str());
            }
            r.images = filenames.data();
            r.image_count = filenames.size();
        }
        resolve();
        auto selected = load(id, transfer.connected);
        auto* prepared = prepare_image(selected.get(), edit ? KS_IMAGE_EDIT : KS_IMAGE_GENERATE, r, transfer.connected);
        if (!prepared && edit && !body.at("image").is_array() && ks_error_code() == 400 &&
            std::string_view(ks_error_message()) == "image[0]") {
            throw Error("image");
        }
        auto result = run(prepared, transfer);
        auto png = base64(read_output(field(result, "png"), transfer), false, transfer.connected);
        return terminal(O{{"created", time(nullptr)}, {"data", A{O{{"b64_json", std::move(png)}}}}},
                        "image.completed", transfer);
    }
};
} // namespace ks
