/**
 * @file
 * Resident Qwen4 worker. One private pipe and one writable session per lease slot.
 */
#include <thread>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <list>
#include <map>
#include <numeric>
#include <random>

#include "generation_entrypoints.hpp"
#include "image_grid.hpp"
#include "kernstride/mapped_file.hpp"
#include "prefix_cache.hpp"
#include "sampling.hpp"
#include "verification_capture.hpp"
#ifdef ENGINE_HAS_METAL_PROJECTION
#include "qwen/vision.hpp"
#endif
#include "generation_request.hpp"
#include "kernstride/json.hpp"
#include "kernstride/text_decoder.hpp"

namespace engine::cli {
namespace {
    template <class T>
    T unwrap(Result<T> result) {
        if (!result) {
            fail_owned(std::move(result).error());
        }
        if constexpr (!std::is_void_v<T>) {
            return std::move(*result);
        }
    }

    void send(const json::Value& value) {
        std::cout << json::dump(value) << std::endl;
    }
} // namespace

// Request = [segments, max_output, temperature, top_p, reasoning]. Only template segments allow controls.
// The next line commits the prepared request, allowing the frontend to reject it untouched.
static int run_worker(const char* path, const char* capacity, bool& ready) {
    using V = json::Value;
    runtime::memory.attach();
    using Command = runtime::WorkerMemory::Command;
    GenerationRequest request;
    request.model = path;
    request.capacity = std::stoull(capacity);
    require(request.capacity && request.capacity <= 131072, ErrorCode::invalid_argument, "Invalid context");
    const auto* draft = std::getenv("KS_WORKER_DRAFT");
    const std::string mode = draft ? draft : "native";
    require(mode == "native" || mode == "mtp" || mode == "dflash2", ErrorCode::invalid_argument, "Draft mode");
    const std::string kv = std::getenv("KS_WORKER_KV") ? std::getenv("KS_WORKER_KV") : "bf16";
    require(kv == "bf16" || kv == "int8", ErrorCode::invalid_argument, "KV format");
    if (kv == "int8") {
        request.kv_format = Qwen4KvFormat::int8;
    }
    request.mtp = mode == "mtp";
    if (mode == "dflash2") {
        request.draft_model = request.model / "dflash2";
    }
    const auto decoder = unwrap(QwenPieceDecoder::load(path));
    if (std::getenv("KS_WORKER_COMPILE_MIB")) {
        send(V(std::string("compiling")));
    }
    auto session = open_qwen4_session(request);
    require(mode == "native" || session.supports_verification(), ErrorCode::unsupported, "Draft unavailable");
    const auto* cap = std::getenv("KS_WORKER_PREFILL_ROWS");
    const auto prefix_width =
        cap ? std::min(session.prefix_span_limit(), uint32_t(std::stoul(cap))) : session.prefix_span_limit();
    PrefixCache cache;
    std::string active_media;
    struct Visual {
        std::string file, key;
        uint32_t start, h, w, sh, sw;
        bool video, padded;
        std::string sampling, decoder;
    };
#ifdef ENGINE_HAS_METAL_PROJECTION
    std::unique_ptr<gpu::VisionEncoder> encoder;
    std::list<std::pair<std::string, std::vector<float>>> features;
#endif
    const auto* rows = std::getenv("KS_WORKER_ROWS");
    const auto tree_rows = rows ? uint32_t(std::stoul(rows)) : 8u;
    const bool audit = std::getenv("KS_VISION_AUDIT") != nullptr;
    const char* audit_root = audit ? std::getenv("KS_VISION_AUDIT_DIR") : nullptr;
    const auto* export_flag = std::getenv("KS_VISION_EXPORT");
    const bool export_visual = audit_root && export_flag && std::string_view(export_flag) == "1";
    const auto dump_visual = [&](const std::string& name, std::span<const std::byte> bytes) {
        std::ofstream stream(std::filesystem::path(audit_root) / name, std::ios::binary | std::ios::noreplace);
        stream.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
        stream.close();
        require(bool(stream), ErrorCode::io, "Export visual reference");
    };
    std::unique_ptr<std::FILE, decltype(&std::fclose)> audit_rows(nullptr, &std::fclose);
    const auto capture_round = std::getenv("KS_WORKER_CAPTURE") ? std::stoul(std::getenv("KS_WORKER_ROUND")) : 0ul;
    auto record = [&](std::span<const float> logits) {
        if (!audit) {
            return;
        }
        require(logits.size() == 248320 && std::ranges::all_of(logits, [](float v) { return std::isfinite(v); }),
                ErrorCode::numerical,
                "Invalid vision logits");
        if (audit_root) {
            require(std::fwrite(logits.data(), sizeof(float), logits.size(), audit_rows.get()) == logits.size(),
                    ErrorCode::io,
                    "Write visual audit");
        }
        std::fprintf(stderr,
                     "fp32 %s top1=%td\n",
                     unwrap(validation::content_sha256(std::as_bytes(logits))).c_str(),
                     std::ranges::max_element(logits) - logits.begin());
    };
    std::vector<uint32_t> committed;
    std::optional<uint32_t> greedy;
    std::string line;
    if (std::getenv("KS_WORKER_WARMUP") && session.uses_metal_graph()) {
        const auto begin = std::chrono::steady_clock::now();
        const auto reserve = ks::warmup_reserve(mode, tree_rows);
        if (session.prefix_span_limit() && request.capacity > reserve) {
            send(V(std::string("prefill")));
            const size_t width = std::min<uint64_t>(prefix_width, request.capacity - reserve);
            for (size_t n : ks::warmup_widths(width)) {
                if (n > width || !n) {
                    continue;
                }
                std::vector<uint32_t> prompt(n, 42);
                {
                    runtime::DeviceTurn turn;
                    runtime::memory.executing(Command::prefix, uint32_t(n));
                    unwrap(session.consume_prefix(prompt));
                    unwrap(session.reset());
                }
                // Record locks need not favor blocked processes over an immediate
                // reacquisition. Give foreground work a chance between warmup batches.
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
        send(V(std::string("decode")));
        const bool verify = session.supports_verification() && request.capacity >= ks::minimum_verify_context;
        uint32_t token;
        {
            runtime::DeviceTurn turn;
            runtime::memory.executing(Command::decode, 1);
            token = unwrap(session.consume_selected(42, true)).token;
            if (!verify) unwrap(session.reset());
        }
        if (verify) {
            send(V(std::string("verify")));
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            const auto steps = std::min<uint64_t>(tree_rows, request.capacity - 1);
            runtime::DeviceTurn turn;
            runtime::memory.executing(Command::adaptive, uint32_t(steps));
            unwrap(session.verify_adaptive(token, decoder.model_end_tokens(), steps, false, tree_rows));
            unwrap(session.reset());
        }
        std::fprintf(stderr,
                     "warmup_ms %.2f\n",
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count());
    }
    runtime::memory.sample();
    ready = true;
    runtime::memory.executing(Command::none);
    send(V(std::string("ready")));
    while (std::getline(std::cin, line)) {
        runtime::memory.executing(Command::pin);
        const auto parsed = unwrap(json::parse(line));
        const auto& args = parsed.array();
        std::vector<Visual> media;
        std::vector<uint32_t> ids;
        for (const auto& segment : args.at(0).array()) {
            const auto& pair = segment.array();
            if (std::holds_alternative<std::nullptr_t>(pair.at(0).data)) {
                for (const auto& value : pair.at(1).array()) {
                    const auto id = value.u64();
                    require(id < 248320, ErrorCode::invalid_argument, "Prepared token");
                    ids.push_back(uint32_t(id));
                }
                continue;
            }
            if (std::holds_alternative<V::Array>(pair.at(1).data)) {
                const auto& a = pair.at(1).array();
                auto h = uint32_t(a.at(1).u64()), w = uint32_t(a.at(2).u64()), token = uint32_t(a.at(5).u64());
                require(h && w && uint64_t(h) * w <= 1024 && (token == 248056 || token == 248057),
                        ErrorCode::invalid_argument,
                        "Invalid visual plan");
                media.push_back({a.at(0).string(),
                                 {},
                                 uint32_t(ids.size()),
                                 h,
                                 w,
                                 uint32_t(a.at(3).u64()),
                                 uint32_t(a.at(4).u64()),
                                 token == 248057,
                                 a.at(6).boolean(),
                                 a.at(7).string(),
                                 a.at(8).string()});
                ids.insert(ids.end(), h * w, token);
                continue;
            }
        }
        const auto temperature = args.at(2).real(), top_p = args.at(3).real();
        const auto limit = args.at(1).u64();
        bool hit = std::ranges::starts_with(ids, committed) &&
                   (ids.size() > committed.size() || (!audit && greedy && temperature == 0));
        std::cout << "[" << ids.size() << "," << (media.empty() && active_media.empty() && hit ? committed.size() : 0)
                  << "]" << std::endl;
        if (!std::getline(std::cin, line)) {
            break;
        }
        if (media.empty() && line != "go") {
            continue;
        }
        auto digests = media.empty() ? V(V::Array{}) : unwrap(json::parse(line));
        require(digests.array().size() == media.size(), ErrorCode::invalid_argument, "Visual digest count");
        require(!ids.empty() && ids.size() < request.capacity && limit <= request.capacity - ids.size(),
                ErrorCode::invalid_argument,
                "Context exceeded");

        cache.begin_media();
        size_t media_index = 0;
        for (auto& v : media) {
            const auto bytes = uint64_t(v.h) * v.w * 4 * 1536 * 2;
            require(bytes && bytes <= 4096 * 1536 * 2, ErrorCode::resource_limit, "Patch extent");
            const auto& digest = digests.array()[media_index++].string();
            require(digest.size() == 64, ErrorCode::invalid_argument, "Visual digest");
            v.key = ks::image_grid::feature_prefix(v.decoder, v.video, v.padded, v.sh, v.sw, v.h, v.w) + digest;
            // Timestamp text affects language history only. The tower sees the
            // same ordered patch pair even if the requested time range changes.
            cache.add_media(v.start, v.h, v.w, v.key + "/" + v.sampling);
        }
        hit = hit && active_media == cache.media_identity(committed.size());
        const auto live = hit ? committed.size() : 0;
        auto snapshot = cache.pin(ids, live);
        std::cout << "[" << snapshot.position << "," << snapshot.bytes() << ",\"" << snapshot.source << "\"]"
                  << std::endl;
        if (!std::getline(std::cin, line)) {
            break;
        }
        if (line == "drop") {
            snapshot.image.reset();
            snapshot.charge.reset();
            std::cout << "dropped" << std::endl;
            continue;
        }
        require(line == "begin" || (line.starts_with("begin req_") && line.size() == 42 &&
                                    line.find_first_not_of("0123456789abcdef", 10) == std::string::npos),
                ErrorCode::invalid_argument,
                "Invalid prefix lease");
        const auto activation = line;
        const auto request_id = line == "begin" ? std::string("legacy") : line.substr(6);
        const auto writes = cache.track_writes(request_id);
        using Clock = std::chrono::steady_clock;
        auto elapsed_ms = [](Clock::time_point start) {
            return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        };
        auto begin = Clock::now();
        double retries_ms = 0;
        if (audit_root) {
            require(limit && limit <= 256, ErrorCode::resource_limit, "Audit output budget");
            const auto dir = std::filesystem::path(audit_root);
            struct stat st{};
            require(!lstat(dir.c_str(), &st) && S_ISDIR(st.st_mode) && st.st_uid == getuid() && !(st.st_mode & 077),
                    ErrorCode::io,
                    "Private audit directory required");
            const auto paths = dir / (std::getenv("KS_VISION_AUDIT_BY_SLOT")
                                          ? "output." + std::to_string(runtime::memory.slot) + ".f32"
                                          : "output.f32");
            const int fd = open(paths.c_str(), O_CREAT | O_EXCL | O_WRONLY | O_NOFOLLOW, 0600);
            require(fd >= 0, ErrorCode::io, "Exclusive audit output");
            audit_rows.reset(fdopen(fd, "wb"));
            if (!audit_rows) {
                close(fd);
            }
            require(bool(audit_rows), ErrorCode::io, "Open visual audit");
        }
        active_media = cache.media_identity();
        if (audit_root) {
            std::fprintf(stderr,
                         "audit config mode=%s kv=%s rows=%u prefill=%u overlap=%d %s\n",
                         mode.c_str(),
                         kv.c_str(),
                         tree_rows,
                         prefix_width,
                         int(std::getenv("KS_WORKER_OVERLAP") != nullptr),
                         cache.audit_limits().c_str());
            if (export_visual) {
                dump_visual("prompt.u32", std::as_bytes(std::span(ids)));
            }
            int64_t offset = 0;
            for (const auto& v : media) {
                std::fprintf(stderr,
                             "audit visual start=%u height=%u width=%u base=%lld\n",
                             v.start,
                             v.h,
                             v.w,
                             (long long)v.start + offset);
                offset += int64_t(std::max(v.h, v.w)) - int64_t(v.h) * v.w;
            }
            std::fprintf(stderr, "audit input=%zu delta=%lld\n", ids.size(), (long long)offset);
        }
        std::string source;
        for (;;) {
            {
                runtime::DeviceTurn turn;
                runtime::memory.executing(Command::resume);
                source = cache.resume(session, snapshot, committed);
            }
            if (source == "invalid") {
                cache.discard(snapshot);
            }
            snapshot.image.reset();
            snapshot.charge.reset();
            if (source != "invalid") {
                break;
            }
            // A digest-valid snapshot may still have an incompatible state schema.
            // Re-admit a strictly shorter candidate before restoring any of its blocks.
            retries_ms += elapsed_ms(begin);
            runtime::memory.executing(Command::pin);
            snapshot = cache.retry(ids, snapshot.position, live);
            std::cout << "[" << snapshot.position << "," << snapshot.bytes() << ",\"" << snapshot.source << "\"]"
                      << std::endl;
            require(bool(std::getline(std::cin, line)) && line == activation,
                    ErrorCode::invalid_argument,
                    "Invalid replacement lease");
            begin = Clock::now();
        }
        std::vector<uint32_t> chunks;
        auto record_boundary = [&] {
            if (audit_root) {
                int64_t delta = 0;
                for (auto& v : media) {
                    if (v.start + v.h * v.w <= committed.size()) {
                        delta += int64_t(std::max(v.h, v.w)) - int64_t(v.h) * v.w;
                    }
                }
                std::fprintf(stderr, "audit cursor=%zu delta=%lld\n", committed.size(), (long long)delta);
            }
            if (capture_round && !committed.empty() && (chunks.empty() || chunks.back() != committed.size())) {
                chunks.push_back(uint32_t(committed.size()));
            }
        };
        record_boundary();
        if (source != "live") {
            greedy.reset();
        }
        std::vector<Qwen4VisualSpan> spans;
#ifdef ENGINE_HAS_METAL_PROJECTION
        std::vector<gpu::VisionInput> missing;
        std::map<std::string, size_t> first;
        std::vector<size_t> destinations;
        for (const auto& v : media) {
            auto i = spans.size();
            spans.push_back({v.start, v.h, v.w, {}});
            if (size_t(v.start) + v.h * v.w <= committed.size() || !first.emplace(v.key, i).second) {
                continue;
            }
            auto it = std::ranges::find_if(features, [&](const auto& f) { return f.first == v.key; });
            if (it != features.end()) {
                spans.back().features = it->second;
                std::fprintf(stderr, "vision hit rows=%u\n", v.h * v.w);
                continue;
            }
            spans.back().features = cache.feature(v.key, size_t(v.h) * v.w * 2048);
            if (spans.back().features.empty()) {
                missing.push_back({v.file, 2 * v.h, 2 * v.w});
                destinations.push_back(i);
            } else {
                std::fprintf(stderr, "vision ssd rows=%u video=%d padded=%d\n", v.h * v.w, v.video, v.padded);
            }
        }
        if (!missing.empty()) {
            runtime::memory.executing(Command::encode, uint32_t(missing.size()));
            V::Array needed;
            for (auto i : destinations) {
                needed.push_back(json::number(uint64_t(i)));
            }
            send(V(V::Object{{"decode", V(std::move(needed))}}));
            require(bool(std::getline(std::cin, line)) && line == "go", ErrorCode::io, "Missing media handshake");
            for (auto i : destinations) {
                auto& v = media[i];
                auto file = unwrap(MappedFile::open(v.file));
                auto patches = file->slice(0, uint64_t(v.h) * v.w * 4 * 1536 * 2);
                require(unwrap(validation::content_sha256(patches)) == digests.array()[i].string(),
                        ErrorCode::invalid_format,
                        "Visual patch digest");
                if (export_visual) {
                    // A single decoded feature can serve multiple ordered spans.
                    for (size_t k = i; k < media.size(); ++k) {
                        if (media[k].key == v.key) {
                            dump_visual(std::to_string(k) + ".bf16", patches);
                        }
                    }
                }
            }
            if (!encoder) {
                encoder = std::make_unique<gpu::VisionEncoder>(path);
            }
            if (audit_root) {
                std::fprintf(stderr, "audit vit_begin\n");
            }
            const auto vit_start = Clock::now();
            // ImageTensor::batch holds the device through GPU completion.
            // An outer turn would prevent handoff between ViT batches.
            auto encoded = encoder->encode(missing);
            if (audit_root) {
                std::fprintf(stderr, "audit vit_ms=%.3f\n", elapsed_ms(vit_start));
            }
            for (size_t j = 0; j < encoded.size(); ++j) {
                auto i = destinations[j];
                const auto& v = media[i];
                require(PrefixCache::finite_features(encoded[j]), ErrorCode::numerical, "Non-finite visual features");
                spans[i].features = std::move(encoded[j]);
                cache.save_feature(v.key, spans[i].features, writes);
                std::fprintf(stderr, "vision encoded rows=%u video=%d padded=%d\n", v.h * v.w, v.video, v.padded);
            }
        }
        // Publish complete spans in request order, including duplicates.
        for (size_t i = 0; i < media.size(); ++i) {
            const auto& v = media[i];
            if (size_t(v.start) + v.h * v.w <= committed.size()) {
                continue;
            }
            auto sourceIndex = first.at(v.key);
            if (i != sourceIndex) {
                spans[i].features = spans[sourceIndex].features;
            }
            if (export_visual) {
                dump_visual(std::to_string(i) + ".f32", std::as_bytes(std::span(spans[i].features)));
            }
            auto cached = std::ranges::find_if(features, [&](const auto& f) { return f.first == v.key; });
            if (cached != features.end()) {
                features.splice(features.begin(), features, cached);
                continue;
            }
            features.emplace_front(v.key, spans[i].features);
            size_t bytes = 0;
            for (const auto& f : features) {
                bytes += f.second.size() * sizeof(float);
            }
            while (bytes > cache.feature_budget()) {
                bytes -= features.back().second.size() * sizeof(float);
                features.pop_back();
            }
        }
#else
        if (!media.empty()) {
            fail_owned({ErrorCode::unsupported, "Vision requires Metal"});
        }
#endif
        cache.bind_features(spans, committed.size());
        unwrap(session.set_visual_inputs(std::move(spans)));
        const auto& metrics = cache.metrics;
        const auto restore_ms = metrics.pin_ms + retries_ms + elapsed_ms(begin);
        std::fprintf(stderr,
                     "cache pin_ms=%.3f ssd_read_bytes=%llu ssd_read_ms=%.3f ssd_verify_ms=%.3f upload_ms=%.3f "
                     "feature_ssd_read_bytes=%llu feature_ssd_read_ms=%.3f feature_ssd_verify_ms=%.3f request_id=%s\n",
                     metrics.pin_ms,
                     static_cast<unsigned long long>(metrics.read_bytes),
                     metrics.read_ms,
                     metrics.verify_ms,
                     metrics.upload_ms,
                     static_cast<unsigned long long>(metrics.feature_read_bytes),
                     metrics.feature_read_ms,
                     metrics.feature_verify_ms,
                     request_id.c_str());
        send(V(V::Object{{"cached", json::number(uint64_t(committed.size()))},
                         {"source", V(source)},
                         {"restore_ms", json::number(restore_ms)}}));
        auto select = [&](uint32_t token) {
            uint32_t next;
            if (temperature == 0) {
                if (audit) {
                    auto logits = unwrap(session.consume(token, true)).logits;
                    record(logits);
                    next = uint32_t(std::ranges::max_element(logits) - logits.begin());
                } else {
                    next = unwrap(session.consume_selected(token, true)).token;
                }
                greedy = next;
            } else {
                auto logits = unwrap(session.consume(token, true)).logits;
                if (audit) {
                    record(logits);
                }
                next = sample(logits, temperature, top_p);
                greedy.reset();
            }
            committed.push_back(token);
            return next;
        };
        const auto suffix_start = Clock::now();
        double suffix_ms = 0, selection_ms = 0;
        uint32_t next = greedy.value_or(0);
        if (ids.size() > committed.size()) {
            const auto restored_position = committed.size();
            const auto final_safe = cache.safe_boundary(ids.size() - 1);
            auto prefix = std::span(ids).subspan(committed.size());
            prefix = prefix.first(prefix.size() - 1);
            if (!prefix.empty()) {
                // Medium saves P-1 before <think>, none before </think>.
                // A historical assistant header has both delimiters and no
                // record of the original effort. Reproduce both cuts, including
                // the opening delimiter of a final non-reasoning request.
                std::vector<size_t> turn_ends;
                if (!media.empty()) {
                    for (size_t i = std::max<size_t>(media.front().start, committed.size() + 1); i < ids.size();
                         ++i) {
                        if (unwrap(decoder.piece(ids[i])) == "</think>" &&
                            unwrap(decoder.piece(ids[i - 1])) == "<think>") {
                            turn_ends.push_back(i - 1);
                            turn_ends.push_back(i);
                        }
                    }
                }
                const auto width = prefix_width;
                while (!prefix.empty()) {
                    size_t target = (committed.size() / 16384 + 1) * 16384;
                    size_t safe = cache.safe_boundary(std::min(target, ids.size() - 1));
                    auto boundary = safe > committed.size() ? safe - committed.size()
                                                            : std::min(target, ids.size() - 1) - committed.size();
                    const auto cut = std::ranges::upper_bound(turn_ends, committed.size());
                    if (cut != turn_ends.end()) {
                        boundary = std::min(boundary, *cut - committed.size());
                    }
                    const bool overlap = width && width == session.prefix_span_limit() && !media.empty() &&
                                         std::getenv("KS_WORKER_OVERLAP");
                    const auto part = prefix.first(
                        std::min<size_t>({prefix.size(), width ? width * (overlap ? 2u : 1u) : 32, boundary}));
                    {
                        runtime::DeviceTurn turn;
                        runtime::memory.executing(Command::prefix, width ? uint32_t(part.size()) : 1u);
                        if (width) {
                            unwrap(session.consume_prefix(part));
                        } else {
                            for (auto id : part) {
                                unwrap(session.consume_selected(id, false));
                            }
                        }
                    }
                    if (capture_round && part.size() > width && width) {
                        chunks.push_back(uint32_t(committed.size() + width));
                    }
                    committed.insert(committed.end(), part.begin(), part.end());
                    prefix = prefix.subspan(part.size());
                    record_boundary();
                    if (committed.size() == safe && !prefix.empty()) {
                        const auto kind = cache.snapshot_at(safe, target, ids.size(), final_safe);
                        if (kind != PrefixCache::Snapshot::skip) {
                            runtime::memory.executing(Command::save);
                            cache.save(session, committed, writes, kind);
                        }
                    }
                    // At long-prefill boundaries give the transport a cancellation point.
                    if (!prefix.empty()) {
                        std::cout << "null" << std::endl;
                        if (!std::getline(std::cin, line) || line != "go") {
                            return 0;
                        }
                    }
                }
            }
            // Leave the last input outside the snapshot. It must feed the head on every hit.
            if (committed.size() == final_safe && final_safe >= ks::minimum_snapshot_tokens &&
                final_safe > restored_position) {
                runtime::memory.executing(Command::save);
                cache.save(session, committed, writes, PrefixCache::Snapshot::final);
            }
            suffix_ms = elapsed_ms(suffix_start);
            const auto selection_start = Clock::now();
            runtime::DeviceTurn turn;
            runtime::memory.executing(Command::select, 1);
            next = select(ids.back());
            selection_ms = elapsed_ms(selection_start);
        }
        const auto budget = limit ? limit : std::min<uint64_t>(4096, request.capacity - ids.size());
        IncrementalUtf8 utf8;
        bool stopped = false;
        uint64_t count = 0, reasoning_tokens = 0, empty_reasoning_tokens = 0;
        bool thinking = args.size() > 4 && args.at(4).boolean();
        bool tool_body = false;
        uint64_t proposed = 0, accepted = 0, rounds = 0, verified = 0;
        bool matched_pair_end = false;
        uint64_t verification_gpu_ns = 0;
        bool gpu_unavailable = false;
        uint32_t physical = 0, valid = 0, depth = 0;
        const auto emit_token = [&](uint32_t token) {
            if (audit_root) {
                auto rope = static_cast<int64_t>(committed.size());
                for (const auto& v : media) {
                    rope += static_cast<int64_t>(std::max(v.h, v.w)) - int64_t(v.h) * v.w;
                }
                std::fprintf(stderr, "audit token=%u cursor=%zu rope=%lld\n", token, committed.size(), (long long)rope);
            }
            ++count;
            stopped = std::ranges::contains(decoder.model_end_tokens(), token);
            if (!stopped) {
                const auto bytes = unwrap(decoder.piece(token));
                // Qwen4 encodes the delimiters as individual control tokens.
                if (!tool_body) {
                    if (bytes == "<think>") {
                        thinking = true;
                    } else if (bytes == "</think>") {
                        thinking = false;
                    } else if (thinking) {
                        ++reasoning_tokens;
                        empty_reasoning_tokens += bytes.empty();
                    } else if (bytes == "<tool_call>") {
                        tool_body = true;
                    }
                }
                const auto piece = unwrap(utf8.push(bytes));
                if (!piece.empty()) {
                    send(V(piece));
                }
            }
        };
        std::fprintf(stderr,
                     "worker_first_token_ms %.3f suffix_prefill_ms=%.3f selection_ms=%.3f request_id=%s\n",
                     metrics.pin_ms + retries_ms + elapsed_ms(begin),
                     suffix_ms,
                     selection_ms,
                     request_id.c_str());
        const auto decoding = std::chrono::steady_clock::now();
        emit_token(next);
        record_boundary();
        size_t round = 0;
        while (!stopped && count < budget) {
            if (!std::cout) {
                return 1;
            }
            const auto left = budget - count;
            if (temperature == 0 && session.supports_verification() && left >= 2) {
                // Visual MTP uses the two-position graph for both live generation and replay.
                Qwen4VerificationBatch batch;
                runtime::VerificationTrace trace;
                const bool capturing = ++round == capture_round;
                if (capturing || audit_root) {
                    trace.tokens.push_back(next);
                }
                runtime::VerificationTrace::Scope guard(capturing || audit_root ? &trace : nullptr);
                const auto before = session.mtp_stats();
                // Diagnostic reads are enabled on the graph. The capture argument
                // selects the CLI trace path and would disable production MTP trees.
                if (!media.empty() && mode == "mtp") {
                    runtime::DeviceTurn turn;
                    runtime::memory.executing(Command::pair, 2);
                    auto pair = unwrap(session.verify_next(next, decoder.model_end_tokens(), false));
                    batch.steps.push_back(std::move(pair.first));
                    if (pair.second) {
                        batch.steps.push_back(std::move(*pair.second));
                    }
                    batch.next_position = pair.next_position;
                    batch.physical_rows = batch.valid_rows = 2;
                    batch.draft_depth = 1;
                } else {
                    runtime::DeviceTurn turn;
                    // Bound linear fallbacks by the same width advertised for tree verification.
                    const auto width = ks::verification_rows(mode, tree_rows, !media.empty());
                    const auto steps = std::min<uint64_t>(width, left);
                    runtime::memory.executing(Command::adaptive, uint32_t(steps));
                    batch = unwrap(session.verify_adaptive(next, decoder.model_end_tokens(), steps, false, width));
                }
                require(!batch.steps.empty() && batch.steps.size() <= left &&
                            batch.next_position == committed.size() + batch.steps.size(),
                        ErrorCode::numerical,
                        "Invalid verification commit");
                const auto after = session.mtp_stats();
                proposed += after.proposed - before.proposed;
                accepted += after.accepted - before.accepted;
                verified += after.verified_tokens - before.verified_tokens;
                rounds += after.verification_batches - before.verification_batches;
                require(batch.physical_rows >= batch.valid_rows && batch.valid_rows >= batch.steps.size() &&
                            batch.draft_depth < batch.valid_rows,
                        ErrorCode::numerical,
                        "Invalid verification shape");
                // An adaptive fallback may consume just the anchor without running verification.
                if (after.verification_batches > before.verification_batches) {
                    physical = std::max(physical, batch.physical_rows);
                    valid = std::max(valid, batch.valid_rows);
                    depth = std::max(depth, batch.draft_depth);
                }
                if ((audit_root || capturing) && after.verification_batches > before.verification_batches) {
                    trace.validate(next, std::min<uint64_t>(left, ks::verification_rows(mode, tree_rows, !media.empty())),
                                   decoder.model_end_tokens());
                    verification_gpu_ns += trace.gpu_ns;
                    gpu_unavailable |= trace.unavailable || !trace.gpu_ns;
                    require(trace.tokens.size() == batch.valid_rows && trace.tokens.size() == trace.parents.size() &&
                                trace.accepted.size() == batch.steps.size(),
                            ErrorCode::numerical,
                            "Audit trace dimensions");
                    std::string paths;
                    for (size_t i = 0; i < trace.accepted.size(); ++i) {
                        const auto j = trace.accepted[i];
                        const auto expected = i ? batch.steps[i - 1].selected : next;
                        require(j < trace.parents.size() && trace.tokens[j] == expected &&
                                    (i ? j > trace.accepted[i - 1] && trace.parents[j] == trace.accepted[i - 1] : !j),
                                ErrorCode::numerical,
                                "Invalid accepted path");
                        paths += std::to_string(j) + ",";
                    }
                    std::string parents;
                    for (auto p : trace.parents) {
                        parents += std::to_string(p) + ",";
                    }
                    std::fprintf(stderr,
                                 "audit round=%zu valid=%zu parents=%s accepted=%s physical=%u depth=%u\n",
                                 round,
                                 trace.tokens.size(),
                                 parents.c_str(),
                                 paths.c_str(),
                                 batch.physical_rows,
                                 batch.draft_depth);
                }
                for (const auto& step : batch.steps) {
                    require(!stopped, ErrorCode::numerical, "Committed past end token");
                    record(step.logits);
                    require(!audit || std::ranges::max_element(step.logits) - step.logits.begin() == step.selected,
                            ErrorCode::numerical,
                            "Verification top-1 mismatch");
                    committed.push_back(next);
                    next = step.selected;
                    greedy = next;
                    emit_token(next);
                }
                // Only verify_next can accept a terminal proposal without a bonus step.
                // Peak shapes alone cannot identify this round after a wider window.
                matched_pair_end = stopped && mode == "mtp" && batch.physical_rows == 2 && batch.valid_rows == 2 &&
                                   batch.draft_depth == 1 && batch.steps.size() == 1 && after.accepted > before.accepted;
                record_boundary();
                if (capturing) {
                    auto profile = mode + "/" + kv + "/" + std::to_string(batch.physical_rows) + "/" +
                                   std::getenv("KS_WORKER_PROFILE") + "/" +
                                   capture::hash(std::as_bytes(std::span(active_media)));
                    capture::save(session, trace, committed, chunks, request.capacity, profile, next);
                    std::fprintf(stderr,
                                 "audit captured round=%zu position=%zu profile=%s request_id=%s\n",
                                 round,
                                 committed.size(),
                                 profile.c_str(),
                                 request_id.c_str());
                }
            } else {
                runtime::memory.executing(Command::decode, 1);
                next = [&] {
                    runtime::DeviceTurn turn;
                    return select(next);
                }();
                emit_token(next);
                if (audit_root) {
                    record_boundary();
                }
            }
        }
        std::fprintf(stderr,
                     "worker_decode_ms %.3f tokens=%llu request_id=%s\n",
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - decoding).count(),
                     static_cast<unsigned long long>(count - 1),
                     request_id.c_str());
        if (audit_root) {
            std::fprintf(
                stderr, "audit stopped=%d budget=%llu\n", int(stopped), static_cast<unsigned long long>(budget));
            auto& m = runtime::memory;
            uint64_t peak = 0;
            if (m.data) {
                runtime::WorkerMemory::Lease lock(m, 0);
                peak = m.data->workers[m.slot].peak;
            }
            std::fprintf(stderr, "audit verification_gpu_ns=%llu unavailable=%d peak_bytes=%llu matched_pair_end=%d\n",
                         static_cast<unsigned long long>(verification_gpu_ns), int(gpu_unavailable),
                         static_cast<unsigned long long>(peak), int(matched_pair_end));
            require(std::fclose(audit_rows.release()) == 0, ErrorCode::io, "Close visual audit");
        }
        std::fprintf(stderr,
                     "proposed=%llu accepted=%llu tree_rows=%u request_id=%s\n",
                     static_cast<unsigned long long>(proposed),
                     static_cast<unsigned long long>(accepted),
                     physical,
                     request_id.c_str());
        std::fprintf(stderr,
                     "verification max_physical_rows=%u max_valid_rows=%u max_depth=%u request_id=%s\n",
                     physical,
                     valid,
                     depth,
                     request_id.c_str());
        std::fprintf(stderr,
                     "decode=%s verified=%llu rounds=%llu request_id=%s\n",
                     temperature ? "sample" : mode.c_str(),
                     static_cast<unsigned long long>(verified),
                     static_cast<unsigned long long>(rounds),
                     request_id.c_str());
        if (const auto last = unwrap(utf8.finish()); !last.empty()) {
            send(V(last));
        }
        runtime::memory.sample();
        require(accepted <= proposed, ErrorCode::numerical, "Invalid draft accounting");
        send(V(V::Array{json::number(count),
                        V(stopped),
                        json::number(uint64_t(committed.size())),
                        json::number(reasoning_tokens),
                        V(V::Object{{"draft_tokens", json::number(proposed)},
                                    {"accepted_draft_tokens", json::number(accepted)},
                                    {"rejected_draft_tokens", json::number(proposed - accepted)},
                                    {"verification_batches", json::number(rounds)},
                                    {"matched_pair_end", V(matched_pair_end)},
                                    {"empty_reasoning_tokens", json::number(empty_reasoning_tokens)},
                                    {"max_physical_rows", json::number(uint64_t(physical))},
                                    {"max_valid_rows", json::number(uint64_t(valid))},
                                    {"max_draft_depth", json::number(uint64_t(depth))}})}));
    }
    return 0;
}
int serve_worker(const char* path, const char* capacity) {
    bool ready = false;
    try {
        return run_worker(path, capacity, ready);
    }
    catch (...) {
        // Distinguish explicit initialization failures from transport loss.
        if (!ready) {
            std::cout << "false" << std::endl;
        } else {
            std::cout << R"({"worker_failure":true})" << std::endl;
        }
        throw;
    }
}
} // namespace engine::cli
