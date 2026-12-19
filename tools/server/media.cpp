#include <algorithm>
#include <cerrno>
#include <boost/beast/core/detail/base64.hpp>
#include <cstring>
#include <format>
#include <mutex>
#include <sys/utsname.h>

#include "../../src/runtime/worker_memory.hpp"
#include "image_grid.hpp"
#include "native.hpp"
#include "model.hpp"
#include "video_plan.hpp"
#include "kernstride/container.hpp"

namespace ks {
S base64(std::string_view s, bool decode, const std::function<void()>& probe) {
    namespace b = boost::beast::detail::base64;
    // Keep complete Base64 quanta together. Only the last block may be padded.
    if (decode) check(s.size() >= 4 && s.size() % 4 == 0, "base64");
    constexpr size_t block = 3 * 65536;
    const size_t padding = !decode ? 0 : s.ends_with("==") ? 2 : s.ends_with("=") ? 1 : 0;
    S out;
    out.reserve(decode ? b::decoded_size(s.size()) : b::encoded_size(s.size()));
    for (size_t offset = 0; offset < s.size(); offset += block) {
        if (probe && s.size() > block) probe();
        const auto part = s.substr(offset, block);
        const auto start = out.size();
        if (!decode) {
            out.resize(start + b::encoded_size(part.size()));
            b::encode(out.data() + start, part.data(), part.size());
        } else {
            out.resize(start + b::decoded_size(part.size()));
            auto [n, used] = b::decode(out.data() + start, part.data(), part.size());
            check(used == part.size() - (offset + part.size() == s.size() ? padding : 0), "base64");
            out.resize(start + n);
        }
    }
    if (probe && s.size() > block) probe();
    const size_t used = s.size() - padding;
    // The decoder ignores unused bits in the last sextet. Reject alternate
    // spellings of a padded byte sequence before accepting it as media.
    if (used < s.size()) {
        constexpr std::string_view alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        const auto mask = s.size() - used == 2 ? 15u : 3u;
        check((alphabet.find(s[used - 1]) & mask) == 0, "base64");
    }
    return out;
}
static bool qwen4_processor(const O& proc) {
    const auto mapping = proc.if_contains("auto_map");
    return proc.at("processor_class") == "Qwen4VLProcessor" &&
           (!mapping || mapping->at("AutoProcessor") == "processing_qwen4.Qwen4VLProcessor");
}

bool vision_config_supported(const O& cfg, const O& image, const O& video) {
    try {
        const auto text_only = cfg.if_contains("language_model_only");
        if ((text_only && *text_only != false) || cfg.at("vision_config").at("model_type") != "qwen4_moe_vision" ||
            !qwen4_processor(image) || !qwen4_processor(video) ||
            image.at("image_processor_type") != "Qwen2VLImageProcessorFast" ||
            video.at("video_processor_type") != "Qwen3VLVideoProcessor") {
            return false;
        }
        const auto& text = cfg.at("text_config");
        const auto& rope = text.at("rope_parameters");
        if (rope.at("mrope_interleaved") != true || rope.at("mrope_section") != A{11, 11, 10} ||
            rope.at("partial_rotary_factor") != .25 || rope.at("rope_theta") != 10000000) {
            return false;
        }
        const auto& v = cfg.at("vision_config");
        if (text.at("hidden_size") != v.at("out_hidden_size")) {
            return false;
        }
        if (v.at("in_channels") != 3 || v.at("intermediate_size") != 4304 || v.at("num_position_embeddings") != 2304 ||
            v.at("hidden_act") != "gelu_pytorch_tanh" || v.at("deepstack_visual_indexes") != A{}) {
            return false;
        }
        if (v.at("depth") != 27 || v.at("num_heads") != 16 || v.at("hidden_size") != 1152 ||
            v.at("out_hidden_size") != 2048 || v.at("patch_size") != 16 || v.at("temporal_patch_size") != 2 ||
            v.at("spatial_merge_size") != 2) {
            return false;
        }
        if (cfg.at("vision_start_token_id") != 248053 || cfg.at("vision_end_token_id") != 248054 ||
            cfg.at("image_token_id") != 248056 || cfg.at("video_token_id") != 248057) {
            return false;
        }
        // The shipped processors omit defaults. Explicit overrides must match the Metal and video paths.
        auto matches = [](const O& proc, const char* key, const V& expected) {
            auto value = proc.if_contains(key);
            return !value || *value == expected;
        };
        auto valid_processor = [&](const O& proc, int lo, int hi) {
            for (auto key : {"do_convert_rgb", "do_resize", "do_rescale", "do_normalize"}) {
                if (!matches(proc, key, true)) {
                    return false;
                }
            }
            if (!matches(proc, "rescale_factor", 1.0 / 255) || !matches(proc, "resample", 3)) {
                return false;
            }
            A norm{.5, .5, .5};
            if (proc.at("patch_size") != 16 || proc.at("temporal_patch_size") != 2 || proc.at("merge_size") != 2 ||
                proc.at("image_mean") != norm || proc.at("image_std") != norm) {
                return false;
            }
            const auto& size = proc.at("size");
            return size.at("shortest_edge") == lo && size.at("longest_edge") == hi;
        };
        const auto fps = video.if_contains("fps");
        return valid_processor(image, 65536, 16777216) && valid_processor(video, 4096, 25165824) &&
               matches(video, "do_sample_frames", true) && matches(video, "min_frames", video_min_frames) &&
               matches(video, "max_frames", video_max_frames) &&
               (!fps || (fps->is_number() && fps->to_number<double>() == video_sample_fps));
    }
    catch (const std::exception&) {
        return false;
    }
}
// Include the entire sampling plan. Two distinct frame pairs can render the
// same timestamp at the template's 0.1 s precision.
S frame_identity(const A& times, size_t group, int64_t start, int64_t end) {
    check(!times.empty() && times.size() <= MediaLimits::sampledFrames && group < (times.size() + 1) / 2,
          "frame group");
    return sha(serialize(A{"video-us-v1", start, end, times, group}));
}
// Standalone CLI queries have no resolved Model to guarantee a usable tokenizer.
bool visual(const O& model) {
    try {
        const P root = field(model, "path");
        const auto& manifest = model.at("manifest").as_object();
        const auto files = inventory(root);
        return vision_artifacts_supported(model) && engine::QwenTokenizer::load(root) &&
               seal(root, files, &manifest) == manifest;
    }
    catch (const std::exception&) {
        return false;
    }
}

bool vision_artifacts_supported(const O& model) {
#ifndef ENGINE_HAS_METAL_PROJECTION
    return false;
#else
    try {
        P root = field(model, "path");
        auto config = [&](const char* file) {
            check(fs::is_regular_file(root / file), "missing vision configuration");
            const auto raw = read(root / file);
            check(bool(engine::json::parse(raw)), "invalid vision configuration");
            return j::parse(raw, {}, {.numbers = j::number_precision::precise}).as_object();
        };
        auto cfg = config("config.json");
        if (!cfg.contains("quantization") && !cfg.contains("quantization_config")) {
            return false;
        }
        // Some exports keep the shared processor declaration only in the two modality files.
        if (fs::exists(fs::symlink_status(root / "processor_config.json")) &&
            !qwen4_processor(config("processor_config.json"))) {
            return false;
        }
        if (!vision_config_supported(cfg, config("preprocessor_config.json"), config("video_preprocessor_config.json"))) {
            return false;
        }
        auto index = engine::read_safetensors_index(root);
        if (!index) {
            return false;
        }
        const auto& weights = index->tensors;
        const bool official = weights.contains("model.visual.pos_embed.weight");
        const S prefix = official ? "model.visual." : "vision_tower.";
        const S other = official ? "vision_tower." : "model.visual.";
        size_t actual = 0, expected = 0;
        for (const auto& [name, tensor] : weights) {
            if (name.starts_with(other)) {
                return false;
            }
            actual += name.starts_with(prefix);
        }
        using Shape = std::vector<uint64_t>;
        auto add = [&](S k, const Shape& shape) {
            const auto& t = weights.at(prefix + k);
            // Metal checks BF16 alignment relative to the shard payload.
            uint64_t header;
            std::memcpy(&header, t.owner->slice(0, sizeof(header)).data(), sizeof(header));
            check(t.dtype == engine::DType::bf16 && t.shape == shape && (t.offset - sizeof(header) - header) % 2 == 0,
                  "vision tensor");
            ++expected;
        };
        auto layer = [&](S k, const Shape& shape) {
            add(k + ".weight", shape);
            add(k + ".bias", {shape.front()});
        };
        add("pos_embed.weight", {2304, 1152});
        layer("patch_embed.proj", official ? Shape{1152, 3, 2, 16, 16} : Shape{1152, 2, 16, 16, 3});
        layer("merger.norm", {1152});
        layer("merger.linear_fc1", {4608, 4608});
        layer("merger.linear_fc2", {2048, 4608});
        for (int i = 0; i < 27; i++) {
            auto p = "blocks." + std::to_string(i) + ".";
            layer(p + "norm1", {1152});
            layer(p + "norm2", {1152});
            layer(p + "attn.qkv", {3456, 1152});
            layer(p + "attn.proj", {1152, 1152});
            layer(p + "mlp.linear_fc1", {4304, 1152});
            layer(p + "mlp.linear_fc2", {1152, 4304});
        }
        return actual == expected;
    }
    catch (...) {
        return false;
    }
#endif
}
namespace {
    std::mutex mappingMutex;
    std::map<S, std::vector<S>> mappings;
    std::map<S, A> previews;
    std::timed_mutex previewGate;
    uint64_t previewGeneration = 0; // Protected by mappingMutex.
    // Reserve the worst-case decoded source, preview raster and upload fallback.
    // This lease ends before requesting a resident slot (no nested admission).
    struct PreviewLease {
        using Memory = engine::runtime::WorkerMemory;
        Memory& memory = engine::runtime::memory;
        std::unique_lock<std::timed_mutex>& gate;
        static constexpr uint64_t device = 16ull << 20;
        PreviewLease(uint64_t pixels, std::unique_lock<std::timed_mutex>& gate, const MediaControl& control) :
            gate(gate) {
            check(memory.data && pixels && pixels <= 16777216, "preview admission", 503);
            Memory::Lease lock(memory, 0, [&] { control.check_service(); });
            control.check_service();
            auto& h = *memory.data;
            const uint64_t host = pixels * 8 + (8ull << 20);
            if (h.preview_device || !h.can_reserve(host + device, device)) {
                ++h.preview_denials;
                throw Error("preview memory budget", 503, "preview_memory_limit");
            }
            h.preview_host = host;
            h.preview_device = device;
        }
        ~PreviewLease() {
            {
                Memory::Lease lock(memory, 0);
                memory.data->preview_host = memory.data->preview_device = 0;
            }
            gate.unlock();
            preview_released();
        }
        PreviewLease(const PreviewLease&) = delete;
    };
    constexpr auto video_version = "patch-v8";
    const S& decoder_identity() {
        static const S value = [] {
            struct utsname info{};
            check(uname(&info) == 0, "decoder environment", 503);
            return sha(serialize(A{"imageio-avf-srgb-bgra-v1", info.release, info.version, image_grid::version}));
        }();
        return value;
    }

    A preview(std::vector<S> args, const S& digest, const MediaControl& control) {
        const auto key = decoder_identity() + digest;
        std::unique_lock gate(previewGate, std::defer_lock);
        using Clock = std::chrono::steady_clock;
        const auto limit = std::min(control.deadline, Clock::now() + std::chrono::seconds(10));
        for (;;) {
            control.check_service();
            const auto now = Clock::now();
            check(now < limit, "preview busy", 429);
            if (gate.try_lock_until(std::min(limit, now + std::chrono::milliseconds(100)))) {
                break;
            }
        }
        control.check_service();
        uint64_t generation;
        {
            std::lock_guard lock(mappingMutex);
            generation = previewGeneration;
            if (auto it = previews.find(key); it != previews.end()) {
                return it->second;
            }
        }
        auto metadata = media_plan(args, control);
        PreviewLease reservation(metadata.at(0).to_number<uint64_t>() * metadata.at(1).to_number<uint64_t>(), gate, control);
        args.emplace_back("statistics");
        auto plan = media_plan(args, control, PreviewLease::device);
        if (plan.size() != 5 || metadata.size() != 4 || !std::equal(metadata.begin(), metadata.end(), plan.begin())) {
            throw Error("preview plan changed", 503, "media_worker_failed");
        }
        std::lock_guard lock(mappingMutex);
        // A concurrent clear must not wait for this worker or be undone by it.
        if (generation != previewGeneration) return plan;
        if (previews.size() >= 4096) {
            previews.erase(previews.begin());
        }
        previews.emplace(key, plan);
        return plan;
    }
} // namespace
static bool video_signature(std::string_view raw, const S& mime, const MediaControl& control) {
    if (raw.size() < 16 || raw.substr(4, 4) != "ftyp") {
        return false;
    }
    uint32_t size = 0;
    for (unsigned char byte : raw.substr(0, 4)) {
        size = (size << 8) | byte;
    }
    if (size < 16 || size > raw.size() || size % 4) {
        return false;
    }
    // A recognized major brand takes precedence over compatibility declarations.
    auto major = raw.substr(8, 4);
    if (major == "qt  ") {
        return mime == "video/quicktime";
    }
    if (mime != "video/mp4") {
        return false;
    }
    auto mp4 = [](std::string_view brand) {
        return brand == "isom" || brand == "mp41" || brand == "mp42" || brand == "avc1" || brand == "M4V " ||
               (brand.starts_with("iso") && brand[3] >= '2' && brand[3] <= '9');
    };
    if (mp4(major)) {
        return true;
    }
    for (size_t i = 16; i < size; i += 4) {
        if (i % 65536 == 0) control.check_service();
        if (mp4(raw.substr(i, 4))) {
            return true;
        }
    }
    return false;
}
bool Media::matches_signature(std::string_view raw, const S& mime, bool video, const MediaControl& control) {
    if (video) {
        return video_signature(raw, mime, control);
    }
    return (mime == "image/png" && raw.starts_with("\x89PNG\r\n\x1a\n")) ||
           (mime == "image/jpeg" && raw.starts_with("\xff\xd8\xff")) ||
           (mime == "image/webp" && raw.starts_with("RIFF") && raw.size() >= 12 && raw.substr(8, 4) == "WEBP");
}
Media::Source Media::parse(const O& o, bool chat, bool native, const S& path, size_t index,
                           const MediaControl& control) {
    check(index < MediaLimits::items, path, 413);
    bool video = native && get(o, "type") == "input_video";
    std::string_view url;
    S detail = "auto", temporal = "auto";
    const auto source = path + (video ? ".video_data" : chat ? ".image_url.url" : ".image_url");
    int64_t start = 0, end = -1;
    if (video) {
        keys(o, "type video_data start_us end_us temporal_mode", path + ".");
        check(!o.contains("temporal_mode") || o.at("temporal_mode").is_string(), path + ".temporal_mode");
        temporal = field(o, "temporal_mode", "auto");
        check(temporal == "auto" || temporal == "paired", path + ".temporal_mode");
        if (o.contains("start_us") || o.contains("end_us")) {
            auto timestamp = [&](const S& key) {
                auto value = get(o, key);
                check((value.is_int64() && value.as_int64() >= 0) || value.is_uint64(), path + "." + key);
                check(value.to_number<uint64_t>() <= MediaLimits::videoDurationUs, path + "." + key);
                return value.to_number<int64_t>();
            };
            start = timestamp("start_us");
            end = timestamp("end_us");
            check(start < end, path + ".end_us");
        }
        check(o.contains("video_data") && o.at("video_data").is_string(), source);
        url = o.at("video_data").as_string();
    } else {
        check(get(o, "type") == (chat ? "image_url" : "input_image"), path + ".type");
        if (chat) {
            keys(o, "type image_url", path + ".");
            check(o.contains("image_url") && o.at("image_url").is_object(), path + ".image_url");
        }
        const auto prefix = path + (chat ? ".image_url." : ".");
        auto& data = chat ? o.at("image_url").as_object() : o;
        keys(data, chat ? "url detail" : "type image_url detail", prefix);
        check(!data.contains("detail") || data.at("detail").is_string(), prefix + "detail");
        detail = field(data, "detail", "auto");
        check(detail == "auto" || detail == "low" || detail == "high" || detail == "original", prefix + "detail");
        const auto value = data.if_contains(chat ? "url" : "image_url");
        check(value && value->is_string(), source);
        url = value->as_string();
    }
    auto pos = url.find(";base64,");
    check(pos != S::npos && url.starts_with("data:"), source);
    S mime(url.substr(5, pos - 5));
    S raw;
    try {
        raw = base64(url.substr(pos + 8), true, [&] { control.check_service(); });
    }
    catch (const Error& e) {
        if (e.status != 400) throw;
        throw Error(source, e.status, e.code);
    }
    check(matches_signature(raw, mime, video, control), source);
    return {path, source, std::move(raw), std::move(mime), std::move(detail), std::move(temporal), video, start, end};
}

void Media::append(A& segments, const Source& input, image_grid::VisionProfile profile, const MediaControl& control) {
    const auto& [path, source, raw, mime, detail, temporal, video, start, end] = input;
    S file =
        root.path / (std::to_string(jobs.size()) + (video ? (mime == "video/quicktime" ? ".mov" : ".mp4") : ".img"));
    auto probe = [&] { control.check_service(); };
    atomic(file, raw, true, probe);
    std::vector<S> args{
        "--media-worker", "probe", file, video ? "video" : "image", std::to_string(start), std::to_string(end)};
    if (video) {
        args.push_back(temporal);
    }
    const auto digest = sha(raw, probe);
    const bool adaptive = !video && detail == "auto";
    A plan;
    try {
        plan = adaptive ? preview(args, digest, control) : media_plan(args, control);
    }
    catch (const Error& e) {
        if (e.status == 400 || e.status == 413) {
            throw Error(source, e.status, e.code);
        }
        throw;
    }
    args[1] = "decode";
    auto sw = plan.at(0).to_number<int>(), sh = plan.at(1).to_number<int>();
    auto& times = plan.at(2).as_array();
    check(!times.empty() && times.size() <= MediaLimits::sampledFrames, source);
    auto groups = (times.size() + 1) / 2;
    bytes += size_t(sw) * sh * 8 * groups;
    auto budget = profile.high();
    if (video) {
        budget = {MediaLimits::minVideoGroupTokens, MediaLimits::videoGroupTokens};
    } else if (adaptive) {
        const auto& n = plan.back().as_array();
        const image_grid::Statistics stats{n[0].to_number<unsigned>(),
                                           n[1].to_number<unsigned>(),
                                           n[2].to_number<unsigned>(),
                                           n[3].to_number<unsigned>(),
                                           n[4].to_number<unsigned>()};
        budget = image_grid::automatic(stats, profile);
        plan.pop_back(); // Decode must still match the original raster plan.
    } else if (detail == "low") {
        budget = {64, 256};
    } else if (detail == "original") {
        check(sw * sh <= MediaLimits::originalPixels, source, 413);
        budget = {1, MediaLimits::imageTokens};
    }
    const auto [w, h] = image_grid::fit(sw, sh, budget);
    rows += w * h * groups;
    jobs.push_back({std::move(args), std::move(plan), segments.size(), 0, w, h, digest, {}, false, path});
    jobs.back().render(segments);
    jobs.back().length = segments.size() - jobs.back().offset;
    if (rows > MediaLimits::visualTokens || bytes > MediaLimits::decodedBytes) {
        compact(segments);
    }
    check(w * h <= int(MediaLimits::imageTokens) && rows <= MediaLimits::visualTokens &&
              bytes <= MediaLimits::decodedBytes,
          path,
          413);
}

void Media::Job::render(A& segments) const {
    const auto& times = plan.at(2).as_array();
    const auto groups = (times.size() + 1) / 2;
    const auto sw = plan.at(0).as_int64(), sh = plan.at(1).as_int64();
    const auto& file = args[2];
    const bool video = args[3] == "video";
    const auto start = std::stoll(args[4]), end = std::stoll(args[5]);
    const auto decoder = video ? sha(serialize(A{video_version, decoder_identity(), plan.at(9)})) : decoder_identity();
    // The Qwen4 template wraps a single video pad. The processor replaces
    // only that pad with timestamped, individually wrapped temporal groups.
    if (video) {
        segments.emplace_back(A{true, "<|vision_start|>"});
    }
    for (size_t i = 0; i < groups; i++) {
        if (video) {
            auto t = (times[i * 2].as_int64() + times[std::min(i * 2 + 1, times.size() - 1)].as_int64()) / 2000000.;
            segments.emplace_back(A{false, std::format("<{:.1f} seconds>", t)});
        }
        segments.emplace_back(A{true, "<|vision_start|>"});
        segments.emplace_back(
            A{false,
              A{file + ".patches" + (video ? "." + std::to_string(i) : ""),
                h,
                w,
                sh,
                sw,
                video ? 248057 : 248056,
                video && i * 2 + 1 == times.size(),
                sha(serialize(A{digest, plan, i, video ? frame_identity(times, i, start, end) : S{}})),
                decoder}});
        segments.emplace_back(A{true, "<|vision_end|>"});
    }
    if (video) {
        segments.emplace_back(A{true, "<|vision_end|>"});
    }
}

// Only the optional overlapping windows may be removed. Rewrite from the
// last segment back so preceding offsets and interleaved text remain valid.
bool Media::compact(A& segments) {
    bool changed = false;
    for (auto it = jobs.rbegin(); it != jobs.rend(); ++it) {
        auto& job = *it;
        if (job.args[3] != "video" || job.args.back() == "paired") {
            continue;
        }
        auto& plan = job.plan;
        if (!plan.at(3).as_bool()) {
            continue;
        }
        const auto& slots = plan.at(2).as_array();
        // [A,B,B,C,C,...] contains the original source PTS at 0,1,3,5,...
        A times{slots.front()};
        for (size_t i = 1; i < slots.size(); i += 2) {
            times.emplace_back(slots[i]);
        }
        const size_t groups = (slots.size() + 1) / 2;
        const size_t saved = groups - (times.size() + 1) / 2;
        rows -= saved * job.w * job.h;
        bytes -= saved * 8 * plan.at(0).as_int64() * plan.at(1).as_int64();
        plan.at(2) = std::move(times);
        const auto& indexes = plan.at(4).as_array();
        A paired{indexes.front()};
        for (size_t i = 1; i < indexes.size(); i += 2) {
            paired.emplace_back(indexes[i]);
        }
        plan.at(4) = std::move(paired);
        plan.at(3) = false;
        job.args.back() = "paired";
        job.decoded = false;
        job.patches.clear();
        A replacement;
        job.render(replacement);
        auto first = segments.begin() + job.offset;
        segments.erase(first, first + job.length);
        segments.insert(segments.begin() + job.offset, replacement.begin(), replacement.end());
        changed = true;
    }
    return changed;
}
void Media::clear() {
    std::lock_guard lock(mappingMutex);
    ++previewGeneration;
    mappings.clear();
    previews.clear();
}
namespace {
    S mapping_key(const Media::Job& job, const S& scope) {
        const bool video = job.args[3] == "video";
        const S version = video ? video_version : image_grid::version;
        auto raster = job.plan;
        // Keep actual sample times, frame indices, track and transform. Only the
        // requested interval and its total frame count are redundant after selection.
        if (video) {
            raster.erase(raster.begin() + 10);
            raster.erase(raster.begin() + 7, raster.begin() + 9);
        }
        return sha(serialize(A{version,
                               decoder_identity(),
                               scope,
                               opt.scope,
                               sha(opt.key),
                               job.digest,
                               job.args[3],
                               std::move(raster),
                               job.w,
                               job.h}));
    }
    // A permit binds one exact request, even when another interval shares its pixels.
    S lease_key(const Media::Job& job, const S& mapping) {
        A args;
        for (const auto& arg : job.args) {
            args.emplace_back(arg);
        }
        return sha(serialize(A{mapping, job.plan, std::move(args)}));
    }
} // namespace
Media::Workspace Media::workspace() const {
    if (jobs.empty()) {
        return {};
    }
    const uint64_t page = getpagesize();
    auto aligned = [](uint64_t n, uint64_t unit) { return (n + unit - 1) / unit * unit; };
    // Jobs run serially. The two display slots are already in bytes. Allow
    // for row padding, a source CGImage and a separate upload on mapping failure.
    uint64_t scratch = 0, device = 0, peak = 0;
    for (const auto& job : jobs) {
        const auto& plan = job.plan;
        const uint64_t w = plan.at(0).as_int64(), h = plan.at(1).as_int64();
        const uint64_t source = plan.size() == 12 ? plan.at(11).as_int64() : w * h;
        const uint64_t slots = plan.at(2).as_array().size() > 1 ? 2 : 1;
        const auto raster = aligned(aligned(w * 4, 256) * h, page);
        // Upload textures are tiled, unlike the linear IOSurface. Estimate
        // 64x64 tiles with metadata and page padding. The child checks the
        // actual Metal layout before dispatch, including on other devices.
        const auto tiled = aligned(w, 64) * aligned(h, 64) * 4;
        const auto texture = aligned(tiled + tiled / 64, page);
        const auto overhead = 2 * page;
        const auto patch = aligned(uint64_t(job.w) * job.h * 4 * 1536 * 2, page);
        peak = std::max(peak, patch);
        scratch = std::max(scratch, overhead + 8 * std::max(source, w * h) + slots * (raster + texture - w * h * 4));
        // The mapped patch is already charged in the total. Shared Metal
        // textures and the NoCopy buffer also consume the device allowance.
        device = std::max(device, overhead + slots * texture + patch);
    }
    return {bytes + rows * (4 * 1536 * 2 + 2048 * 4 * 2) + peak + 16 * 8 * page + scratch, device};
}
Media::Lease Media::pin(const S& scope) {
    Lease result{this, {}, {}};
    for (auto& job : jobs) {
        auto id = mapping_key(job, scope);
        if (job.patches.empty()) {
            std::lock_guard lock(mappingMutex);
            if (auto it = mappings.find(id); it != mappings.end()) {
                job.patches = it->second;
            }
        }
        result.keys.push_back(lease_key(job, id));
        result.digests.push_back(job.patches);
    }
    return result;
}
void Media::Lease::verify(const S& scope, const std::function<void()>& probe) const {
    if (!owner) {
        return;
    }
    check(owner->jobs.size() == keys.size(), "expired media plan", 409);
    for (size_t i = 0; i < keys.size(); ++i) {
        if (probe) probe();
        const auto& job = owner->jobs[i];
        check(keys[i] == lease_key(job, mapping_key(job, scope)) && job.patches == digests[i] &&
                  hash_file(job.args[2], probe) == job.digest,
              "expired media lease",
              409);
    }
}
A Media::resolve(const S& scope, const A* missing, const MediaControl& control) {
    A result;
    const auto device = workspace().device;
    size_t cursor = 0;
    for (auto& job : jobs) {
        control.check_service();
        const auto groups = (job.plan.at(2).as_array().size() + 1) / 2;
        auto id = mapping_key(job, scope);
        check(hash_file(job.args[2], [&] { control.check_service(); }) == job.digest, "media changed", 503);
        if (job.patches.empty()) {
            std::lock_guard lock(mappingMutex);
            if (auto it = mappings.find(id); it != mappings.end()) {
                job.patches = it->second;
            }
        }
        const bool needed = missing && std::ranges::any_of(*missing, [&](const V& value) {
                                auto i = value.to_number<size_t>();
                                return i >= cursor && i < cursor + groups;
                            });
        if (!job.decoded && (needed || job.patches.empty())) {
            auto args = job.args;
            args.push_back(std::to_string(job.w * 2));
            args.push_back(std::to_string(job.h * 2));
            std::vector<S> verified;
            auto patch_file = [&](size_t i) {
                return args[2] + ".patches" + (args[3] == "video" ? "." + std::to_string(i) : "");
            };
            try {
                // A prepared request can be admitted again after a failed decode.
                // Every group must come from this invocation, even after cancellation.
                for (size_t i = 0; i < groups; ++i) {
                    if (unlink(patch_file(i).c_str()) != 0 && errno != ENOENT) {
                        throw Error("media patch cleanup", 503, "media_worker_failed");
                    }
                }
                if (media_plan(args, control, device) != job.plan) {
                    throw Error("media plan changed", 503, "media_worker_failed");
                }
                for (size_t i = 0; i < groups; ++i) {
                    control.check_service();
                    const uint64_t logical = uint64_t(job.w) * job.h * 4 * 1536 * 2;
                    verified.push_back(hash_patch(patch_file(i), logical, [&] { control.check_service(); }));
                }
                control.check_service();
                if (!job.patches.empty() && job.patches != verified) {
                    throw Error("media verification changed", 503, "media_worker_failed");
                }
            }
            catch (const Error& e) {
                // Cancellation and timeouts say nothing about the cached pixels.
                // A concurrent recovery may already have published a different mapping.
                if (e.code == "media_worker_failed" || e.status == 400 || e.status == 413) {
                    std::lock_guard lock(mappingMutex);
                    if (auto it = mappings.find(id); it != mappings.end() && it->second == job.patches) {
                        mappings.erase(it);
                    }
                    job.patches.clear();
                }
                if (e.status == 400 || e.status == 413) {
                    throw Error(job.path, e.status, e.code);
                }
                throw;
            }
            std::lock_guard lock(mappingMutex);
            job.patches = verified;
            job.decoded = true;
            if (mappings.size() >= 4096) {
                mappings.erase(mappings.begin());
            }
            mappings[id] = std::move(verified);
        }
        control.check_service();
        for (auto& digest : job.patches) {
            result.emplace_back(digest);
        }
        cursor += groups;
    }
    return result;
}
} // namespace ks
