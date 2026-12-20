#pragma once
#include <algorithm>
#include <array>
#include <boost/json.hpp>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <mutex>
#include <optional>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include "kernstride/json.hpp"
#include "kernstride/qwen_tokenizer.hpp"
#include "../decimal_order.hpp"
#include "../output_parser.hpp"
#include "image_grid.hpp"
#include "server_limits.hpp"
namespace engine::cli {
int media_command(int, char**);
int serve_worker(const char*, const char*);
int server_command(int, char**);
struct GenerationRequest;
} // namespace engine::cli
namespace ks {
namespace j = boost::json;
namespace fs = std::filesystem;
using V = j::value;
using O = j::object;
using A = j::array;
using S = std::string;
using P = fs::path;
bool same_json_value(const engine::json::Value& a, const engine::json::Value& b);
inline constexpr char response_call_fields[] = "id type status call_id name namespace arguments";
void validate_message_fields(const O& message, const S& path);
void validate_probe_scores(const engine::json::Value& response);
void validate_output_part(const O& part);
void validate_output_part(const O& part, const engine::json::Value& raw);
inline bool valid_alias(const S& name) {
    static const std::regex pattern("[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}");
    return std::regex_match(name, pattern);
}

inline bool valid_media_id(std::string_view id) {
    static const std::regex pattern("[A-Za-z0-9_.:-]{1,96}");
    return std::regex_match(id.begin(), id.end(), pattern);
}
inline constexpr int max_language_sessions = 8;
inline constexpr std::chrono::seconds language_idle_timeout = std::chrono::minutes(5);
inline image_grid::VisionProfile vision_profile(const O& entry) {
    const auto& descriptor = entry.at("descriptor").as_object();
    return image_grid::for_bits(descriptor.at("bits").to_number<unsigned>());
}
using namespace std::string_literals;
struct Error : std::runtime_error {
    int status;
    S code, param;
    Error(S field, int n = 400, S c = "invalid_request") :
        std::runtime_error(field), status(n), code(std::move(c)), param(std::move(field)) {
    }
};
inline void check(bool yes, S field, int status = 400) {
    if (!yes) {
        throw Error(field, status);
    }
}
// Engine JSON starts at depth zero. Boost counts open containers, including
// the root and an empty container at the maximum engine depth.
inline constexpr j::parse_options precise_json_options{
    .max_depth = engine::json::Limits{}.max_depth + 1,
    .numbers = j::number_precision::precise,
};
inline V parse_precise(std::string_view body, const std::function<void()>& probe, boost::system::error_code& ec) {
    j::stream_parser parser(j::storage_ptr{}, precise_json_options);
    while (!body.empty()) {
        if (probe) probe();
        auto block = body.substr(0, 16 << 10);
        parser.write(block.data(), block.size(), ec);
        if (ec) return {};
        body.remove_prefix(block.size());
    }
    parser.finish(ec);
    if (ec) return {};
    if (probe) probe();
    return parser.release();
}
inline V parse_precise(std::string_view body, const std::function<void()>& probe, const S& error) {
    boost::system::error_code ec;
    auto result = parse_precise(body, probe, ec);
    check(!ec, error);
    return result;
}
template <class T>
S serialize_checked(const T& value, const std::function<void()>& probe, S result = {}) {
    j::serializer writer;
    writer.reset(&value);
    std::array<char, 16384> block;
    while (!writer.done()) {
        if (probe) probe();
        result.append(writer.read(block.data(), block.size()));
    }
    if (probe) probe();
    return result;
}
inline void check_device_budget(bool fits) {
    if (!fits) {
        throw Error("device memory budget", 503, "device_memory_limit");
    }
}
inline S str(const V& v) {
    return S(v.as_string());
}
inline V get(const O& o, std::string_view k, V d = nullptr) {
    auto p = o.if_contains(k);
    return p && !p->is_null() ? *p : d;
}
inline S field(const O& o, std::string_view k, S d = "") {
    return str(get(o, k, V(d)));
}
inline S trim(S s) {
    auto i = s.find_first_not_of(" \n\t\r");
    return i == S::npos ? "" : s.substr(i, s.find_last_not_of(" \n\t\r") - i + 1);
}
inline S uid(S prefix) {
    unsigned char b[16];
    arc4random_buf(b, sizeof b);
    for (auto x : b) {
        prefix += "0123456789abcdef"[x / 16];
        prefix += "0123456789abcdef"[x % 16];
    }
    return prefix;
}
inline S env(const char* k, S d = "") {
    auto a = getenv(k);
    return a ? a : d;
}
inline S read(const P& p) {
    std::ifstream f(p, std::ios::binary);
    check(bool(f), "file");
    return S(std::istreambuf_iterator<char>(f), {});
}
inline O object(const P& p) {
    return j::parse(read(p)).as_object();
}
inline S join(const std::vector<S>& a, S sep, const std::function<void()>& probe = {}) {
    S r;
    size_t pending = 0;
    for (auto& x : a) {
        if (!r.empty()) {
            r += sep;
        }
        constexpr size_t block = 64 << 10;
        for (size_t offset = 0; offset < x.size(); offset += block) {
            if (pending >= block && probe) {
                probe();
                pending = 0;
            }
            r.append(x, offset, block);
            pending += std::min(block, x.size() - offset);
        }
    }
    return r;
}
inline void keys(const O& o, S list, const S& prefix = {}) {
    const S allowed = " " + list + " ";
    for (auto& [k, v] : o) {
        check(!k.empty() && k.find(' ') == S::npos && allowed.contains(" " + S(k) + " "), prefix + S(k));
    }
}
inline bool tool_schema_keyword(std::string_view key) {
    constexpr std::string_view allowed =
        " type properties description required enum items additionalProperties title default minimum maximum "
        "minItems maxItems anyOf const examples ";
    return !key.empty() && !key.contains(' ') && allowed.contains(" " + S(key) + " ");
}
inline constexpr std::string_view foundation_projection_prefix = "KernstrideProjection_";
inline constexpr std::string_view foundation_source_description = "Kernstride requires the original inline tool schema";

// The empty digest identifies the legacy marker. Shape validation is separate
// so rewriting a union cannot hide its source identity.
inline std::optional<std::string_view> foundation_source_marker(std::string_view name, std::string_view text) {
    constexpr std::string_view suffix = "_source";
    auto hex_digest = [](std::string_view value) {
        return value.size() == 64 &&
               std::ranges::all_of(value, [](char c) { return std::string_view("0123456789abcdef").contains(c); });
    };
    if (!name.starts_with(foundation_projection_prefix) || !name.ends_with(suffix) ||
        name.size() != foundation_projection_prefix.size() + 64 + suffix.size() ||
        !hex_digest(name.substr(foundation_projection_prefix.size(), 64))) return std::nullopt;
    if (text == foundation_source_description) return std::string_view{};
    const auto separator = foundation_source_description.size();
    if (text.starts_with(foundation_source_description) && text.size() > separator && text[separator] == '\n') {
        const auto digest = text.substr(separator + 1);
        if (hex_digest(digest)) return digest;
    }
    return std::nullopt;
}

void validate_foundation_inline_schema(std::string_view input, const engine::json::Value& source);
void validate_foundation_media_text(std::string_view text, const S& path);
inline constexpr unsigned default_verify_rows = 8;
struct Options {
    int device_memory = 0, sessions = 2, memory = 0, port = 11435, rows = default_verify_rows, ram = 512, disk = 0,
        global = 32768, features = 128, visual_disk = 1024, write_mib = 8192;
    bool video = false;
    S mode = "native", kv = "bf16", scope = fs::current_path().string(), key = env("KERNSTRIDE_API_KEY"), exe, host;
    P capture, plans, expert_pack;
    bool expert_pipeline = false;
    std::map<S, std::pair<S, P>> media_models;
    bool speech = false;
    bool warmup = false, overlap = false;
    int compile_mib = 0, expert_mib = 0, prefill_rows = 0;
    int capture_round = 1;
    P home = env("KERNSTRIDE_HOME", env("HOME") + "/.kernstride"), admin;
};
inline Options opt;
struct Temp {
    P path;
    Temp() {
        S t = fs::temp_directory_path() / "ks-XXXXXX";
        check(mkdtemp(t.data()), "temporary directory", 503);
        path = t;
    }
    ~Temp() {
        std::error_code e;
        fs::remove_all(path, e);
    }
};
inline constexpr size_t requestBodyLimit = 32 * 1024 * 1024;
struct MediaLimits {
    static constexpr unsigned items = 16, visualTokens = 4096, imageTokens = 1024, videoGroupTokens = 512;
    static constexpr unsigned decodedBytes = 536870912, originalPixels = 1048576;
    static constexpr unsigned videoDurationUs = 600000000, sampledFrames = 16;
    static constexpr unsigned groupsPerVideo = (sampledFrames + 1) / 2;
    static constexpr unsigned minVideoGroupTokens = 4;
};
struct MediaControl {
    std::chrono::steady_clock::time_point deadline = std::chrono::steady_clock::time_point::max();
    std::function<bool()> cancelled;
    std::chrono::milliseconds worker_timeout = std::chrono::seconds(45);
    void check_service() const {
        if (cancelled && cancelled()) {
            throw Error("cancelled", 499, "cancelled");
        }
        if (std::chrono::steady_clock::now() >= deadline) {
            throw Error("media service timeout", 504, "service_timeout");
        }
    }
};
void preview_released();
struct Media {
    Temp root;
    struct Job {
        std::vector<S> args;
        A plan;
        size_t offset, length;
        int w, h;
        S digest;
        std::vector<S> patches;
        bool decoded = false;
        S path;
        void render(A& segments) const;
    };
    std::vector<Job> jobs;
    size_t rows = 0, bytes = 0;
    // A permit owns copies of verified digests. Missing files still reserve
    // their full decode cost, including the NoCopy pages and a verifier copy.
    struct Lease {
        const Media* owner = nullptr;
        std::vector<S> keys;
        std::vector<std::vector<S>> digests;
        void verify(const S& scope, const std::function<void()>& probe = {}) const;
    };
    struct Workspace {
        uint64_t total = 0, device = 0;
    };
    Workspace workspace() const;
    uint64_t reservation() const { return workspace().total; }
    Lease pin(const S& scope);
    struct Source {
        S path, source, raw, mime, detail, temporal;
        bool video;
        int64_t start, end;
    };
    static bool matches_signature(std::string_view raw, const S& mime, bool video,
                                  const MediaControl& control = {});
    static Source parse(const O&, bool chat, bool native, const S& path, size_t index,
                        const MediaControl& control = {});
    void append(A&, const Source&, image_grid::VisionProfile, const MediaControl&);
    void append(A& segments, const O& o, bool chat, bool native, image_grid::VisionProfile profile = {},
                const S& path = "content", const MediaControl& control = {}) {
        append(segments, parse(o, chat, native, path, jobs.size(), control), profile, control);
    }
    bool compact(A&);
    A resolve(const S& scope, const A* missing = nullptr, const MediaControl& = {});
    static void clear();
};
bool visual(const O&);
// Server requests validate the tokenizer separately in Model::resolve.
bool vision_artifacts_supported(const O&);
inline image_grid::VisionProfile request_profile(const O& entry, const S& first_media) {
    if (!first_media.empty()) {
        check(vision_artifacts_supported(entry), first_media + ".type");
    }
    return vision_profile(entry);
}
bool vision_config_supported(const O&, const O&, const O&);
S frame_identity(const A&, size_t, int64_t, int64_t);
S base64(std::string_view, bool, const std::function<void()>& probe = {});
bool control_free_utf8(std::string_view);
struct Request {
    bool chat, stream, parallel, usage, required = false, reasoning = false;
    S model, forced;
    O tools;
    std::set<S> namespaces;
    A segments;
    Media media;
    S limit_field;
    int limit;
    double temperature, top;
    static O parse_body(std::string_view body, const char* error, const std::function<void()>& probe = {});
    // The second argument identifies the first media part, or is empty for text.
    using ResolveProfile = std::function<image_grid::VisionProfile(const S&, const S&)>;
    Request(const O&, bool, bool, image_grid::VisionProfile = {}, const MediaControl& = {}, const ResolveProfile& = {});
    A calls(std::string_view, const std::function<void()>& probe = {}) const;
};
struct Output {
    const Request& r;
    std::function<void(O)> emit;
    int tokens, cached;
    const engine::QwenTokenizer* tokenizer = nullptr;
    S media_prefix;
    S text, id = uid(r.chat ? "chatcmpl-" : "resp_"), mid = uid("msg_");
    long created = time(nullptr);
    int seq = 0;
    A items;
    engine::cli::OutputParser parser{r.reasoning, {}, {}};
    engine::QwenTokenizer::MinimumTokens segment;
    size_t text_minimum = 0, reasoning_minimum = 0;
    bool started = false, terminal = false;
    std::function<void()> probe;
    static int cached_count(const V& prefix, int tokens);
    O finish_worker(const A& record, int budget, uint64_t& next);
    void failed(O error);
    void start();
    void push(S);
    S confirm_text(S);
    void publish_text(S);
    O finish(int, bool, int reasoningTokens = 0, O diagnostics = {}, size_t max_calls = SIZE_MAX);
    O response(S, V = nullptr, V = nullptr);
    O chat(A, V = nullptr, bool = true);
    void chunk(O, V = nullptr);
    void event(S, O);
};
void atomic(const P&, const S&, bool replace = true, const std::function<void()>& probe = {});
S sha(const S&);
S sha(const S&, const std::function<void()>& probe);
S hash_patch(const P&, uint64_t logical, const std::function<void()>& probe);
S hash_file(const P&, const std::function<void()>& probe = {});

// Interrupt only the waiter. The owner must finish publication or reset.
inline std::unique_lock<std::timed_mutex> lock_interruptibly(std::timed_mutex& mutex,
                                                             const std::function<void()>& probe) {
    std::unique_lock lock(mutex, std::defer_lock);
    if (!probe) {
        lock.lock();
    } else {
        do {
            probe();
        } while (!lock.try_lock_for(std::chrono::milliseconds(20)));
        probe();
    }
    return lock;
}
bool has_registration(const S& name);
O registered_model(const S& name);
O models();
V control(S, S = "");
int main_cli(int, char**);
bool run_on_server(engine::cli::GenerationRequest&);
int serve();
A media_plan(const std::vector<S>&, const MediaControl& = {}, uint64_t device = 0);

} // namespace ks
