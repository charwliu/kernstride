#pragma once
#include <mutex>
#include <sys/sysctl.h>

#include "../../src/runtime/worker_memory.hpp"
#include "../artifact_inventory.hpp"
#include "kernstride/container.hpp"
#include "kernstride/model_config.hpp"
#include "kernstride/qwen_tokenizer.hpp"
#include "native.hpp"

namespace ks {
using Files = engine::cli::ArtifactFiles;

inline P checkpoint_path(const P& source) {
    auto resolved = engine::resolve_model_directory(source);
    if (!resolved) {
        throw Error(resolved.error().message);
    }
    return fs::canonical(*resolved);
}

// Registration pins the canonical root, not the targets of individual HF blob links.
inline bool canonical_checkpoint(const P& root) {
    std::error_code ec;
    auto resolved = engine::resolve_model_directory(root);
    return resolved && fs::canonical(*resolved, ec) == root && !ec;
}

inline Files inventory(const P& root, const std::function<void()>& probe = {}) {
    try {
        return engine::cli::artifact_inventory(root, probe);
    }
    catch (const Error&) {
        throw;
    }
    catch (const std::runtime_error& e) {
        throw Error(e.what(), 503);
    }
}
inline O seal(const P& root, const Files& files, const O* expected = nullptr,
              const std::function<void()>& probe = {}) {
    A main, draft;
    for (auto& [name, stamp] : files) {
        auto file = fs::is_directory(root) ? root / name : root;
        const bool external = name.starts_with("dflash2/");
        auto& list = external ? draft : main;
        list.emplace_back(A{name, stamp.at(0), hash_file(file, probe)});
        if (expected) {
            auto& known = expected->at(external ? "draft" : "files").as_array();
            if (known.size() < list.size() || known[list.size() - 1] != list.back()) {
                throw Error("artifact identity", 503, "invalid_registration");
            }
        }
    }
    check(inventory(root, probe) == files, "artifact changed", 503);
    return {{"files", main},
            {"draft", draft},
            {"draft_root", draft.empty() ? S{} : fs::canonical(root / "dflash2").string()}};
}
inline O describe(const P& path) {
    auto model = engine::inspect_model(path);
    check(bool(model), "invalid model structure", 503);
    return j::parse(engine::json::dump(engine::describe_model(*model).describe())).as_object();
}
inline V registration_bits(const O& descriptor) {
    return descriptor.at("format") == "gguf-v3" ? V("GGUF") : descriptor.at("bits");
}
inline bool matches_descriptor(const O& entry, const O& actual) {
    const auto& context = entry.at("context");
    return entry.at("descriptor") == actual && entry.at("bits") == registration_bits(actual) &&
           ((context.is_int64() && context.as_int64() > 0) || (context.is_uint64() && context.as_uint64() > 0)) &&
           context.to_number<uint64_t>() <= actual.at("context").to_number<uint64_t>();
}
inline S engine_identity() {
    // The prompt renderer and Metal library are embedded in the executable.
    static const S digest = hash_file(opt.exe);
    return digest;
}
// Use one field order for the server's digest and the launcher's independent reconstruction.
inline O
capability_profile(const O& entry, const S& identity, const S& mode, const S& kv, int rows, bool image, bool video) {
    O profile{{"identity", identity},
              {"mode", mode},
              {"kv_format", kv},
              {"verify_rows", verification_rows(mode, rows, false)},
              {"visual_verify_rows", image ? verification_rows(mode, rows, true) : 0},
              {"image", image},
              {"video", image && video},
              {"max_visual_tokens", MediaLimits::visualTokens},
              {"max_media_bytes", MediaLimits::decodedBytes},
              {"context", entry.at("context")},
              {"revision", entry.at("revision")}};
    profile["profile"] = sha(serialize(profile));
    return profile;
}

inline uint64_t budget() {
    if (opt.memory) {
        return uint64_t(opt.memory) << 20;
    }
    uint64_t bytes = 0;
    size_t length = sizeof(bytes);
    check(sysctlbyname("hw.memsize", &bytes, &length, nullptr, 0) == 0, "memory budget", 503);
    return bytes / 4 * 3;
}
inline uint64_t effective_ram_bytes() {
    const auto* header = engine::runtime::memory.data;
    return header ? header->capacity : uint64_t(opt.ram) << 20;
}
inline constexpr uint64_t expert_slot_bytes(unsigned bits) {
    return ((bits == 4 ? 432ULL : 816ULL) << 20) / 256;
}
inline uint32_t expert_slot_count(uint64_t bytes, unsigned bits) {
    return static_cast<uint32_t>(std::min<uint64_t>(40 * 256, bytes / expert_slot_bytes(bits)));
}
inline uint32_t expert_slots(const O& entry) {
    if (!opt.expert_mib) {
        return 0;
    }
    return expert_slot_count(uint64_t(opt.expert_mib) << 20, entry.at("descriptor").at("bits").to_number<unsigned>());
}
inline uint32_t effective_prefill_rows(uint32_t n, uint32_t requested) {
    if (n && n < 256) {
        return requested ? std::min(requested, n / 8) : n / 8;
    }
    return requested;
}
inline uint32_t expert_rows(const O& entry) {
    return effective_prefill_rows(expert_slots(entry), opt.prefill_rows);
}
inline constexpr unsigned minimum_expert_slots(std::string_view mode, unsigned rows) {
    return 8 * (mode == "native" ? 1u : mode == "mtp" ? 9u : rows);
}
// Check actual shard ranges before subtracting anything from the cold budget.
inline uint64_t streamed_savings(const P& root, const O& entry) {
    if (!opt.expert_mib) {
        return 0;
    }
#ifndef ENGINE_HAS_METAL_PROJECTION
    throw Error("streamed experts require Metal", 503);
#endif
    auto bits = entry.at("descriptor").at("bits").to_number<unsigned>();
    check((bits == 4 || bits == 8) && fs::is_directory(root), "expected Q4 or Q8 checkpoint");
    check(expert_slots(entry) >= minimum_expert_slots(opt.mode, opt.rows),
          "expert pool smaller than verification working set");
    auto source = engine::read_safetensors_index(root);
    check(bool(source), "expert shard index");
    uint64_t total = 0;
    for (unsigned layer = 0; layer < 40; ++layer) {
        for (S projection : {"down", "up", "gate"}) {
            auto key =
                "language_model.model.layers." + std::to_string(layer) + ".mlp.switch_mlp." + projection + "_proj.";
            const auto rows = projection == "down" ? 2048u : 512u, cols = 1048576u / rows;
            check(source->tensors.contains(key + "weight"), "missing expert weights");
            const auto& codes = source->tensors.at(key + "weight");
            for (S part : {"weight", "scales", "biases"}) {
                check(source->tensors.contains(key + part), "missing expert plane");
                const auto& t = source->tensors.at(key + part);
                bool weight = part == "weight";
                check(t.owner == codes.owner &&
                          t.shape == std::vector<uint64_t>{256, rows, cols / (weight ? 32u / bits : 64u)} &&
                          t.bytes == ((weight ? 32ULL * bits : 8ULL) << 20) &&
                          t.dtype == (weight ? engine::DType::u32 : engine::DType::bf16),
                      "expected contiguous Q4/Q8 G64 expert planes");
                total += t.bytes;
            }
        }
    }
    return total; // Shared pool is charged separately, once per server.
}
struct PreparedRequest {
    struct VisualSpan {
        uint64_t start, end;
        S feature;
    };
    S payload;
    int tokens, budget;
    std::vector<VisualSpan> visual;
};
struct Model {
    O entry;
    Files files;
    engine::QwenTokenizer tokenizer;
    uint64_t bytes, host, restore_budget;
    S digest;
    PreparedRequest prepare(Request& r, const MediaControl& control = {}) const {
        const int capacity = entry.at("context").to_number<int>();
        const auto input_field = r.chat ? "messages" : "input";
        for (const auto& segment : r.segments) {
            control.check_service();
            const auto& value = segment.at(1);
            if (value.is_string() && value.as_string().size() > engine::QwenTokenizer::max_text_bytes) {
                throw Error(input_field, 413, "input_segment_too_large");
            }
        }
        for (;;) {
            int count = 0;
            std::vector<PreparedRequest::VisualSpan> visual;
            A parts;
            for (auto& segment : r.segments) {
                control.check_service();
                auto& v = segment.at(1);
                if (v.is_array()) {
                    const auto start = count;
                    const int h = v.at(1).to_number<int>(), w = v.at(2).to_number<int>();
                    count += h * w;
                    visual.push_back({uint64_t(start), uint64_t(count),
                                      image_grid::feature_prefix(str(v.at(8)), v.at(5) == 248057, v.at(6).as_bool(),
                                                                 v.at(3).to_number<unsigned>(),
                                                                 v.at(4).to_number<unsigned>(), h, w)});
                    parts.emplace_back(segment);
                } else {
                    auto ids = tokenizer.encode_interruptibly(v.as_string(), segment.at(0).as_bool(),
                                                             [&] { control.check_service(); });
                    control.check_service();
                    if (!ids && ids.error().code == engine::ErrorCode::resource_limit) {
                        throw Error(input_field, 413, "input_tokenization_limit");
                    }
                    check(bool(ids), "tokenization");
                    count += int(ids->size());
                    A encoded;
                    if (count <= capacity) {
                        encoded.reserve(ids->size());
                        for (auto id : *ids) {
                            if (encoded.size() % 4096 == 0) control.check_service();
                            encoded.emplace_back(id);
                        }
                    }
                    A part;
                    part.emplace_back(nullptr);
                    part.emplace_back(std::move(encoded));
                    parts.emplace_back(std::move(part));
                }
                if (count > capacity) {
                    break;
                }
            }
            check(count > 0, "empty input");
            if (count <= capacity - std::max(1, r.limit)) {
                const int budget = r.limit ? r.limit : std::min(4096, capacity - count);
                A payload;
                payload.emplace_back(std::move(parts));
                payload.emplace_back(r.limit);
                payload.emplace_back(r.temperature);
                payload.emplace_back(r.top);
                payload.emplace_back(r.reasoning);
                return {serialize_checked(payload, [&] { control.check_service(); }), count, budget, std::move(visual)};
            }
            if (!r.media.compact(r.segments)) {
                throw Error(r.limit ? r.limit_field : input_field, 400, "context_length_exceeded");
            }
        }
    }
    bool unchanged(const std::function<void()>& probe = {}) const {
        P root = field(entry, "path");
        auto& manifest = entry.at("manifest");
        if (probe) probe();
        const bool same = canonical_checkpoint(root) && inventory(root, probe) == files &&
                          (manifest.at("draft").as_array().empty() ||
                           fs::canonical(root / "dflash2").string() == str(manifest.at("draft_root")));
        if (probe) probe();
        return same;
    }
    static std::shared_ptr<const Model> resolve(const O& m, const std::function<void()>& probe = {}) {
        static std::timed_mutex mutex;
        // Slots and in-flight requests own descriptors. Do not keep stopped models alive.
        static std::vector<std::weak_ptr<const Model>> descriptors;
        auto guard = lock_interruptibly(mutex, probe);
        P root = field(m, "path");
        std::erase_if(descriptors, [](const auto& ref) { return ref.expired(); });
        for (const auto& ref : descriptors) {
            if (auto current = ref.lock(); current && current->entry == m && current->unchanged(probe)) {
                return current;
            }
        }
        auto files = inventory(root, probe);
        check(m.contains("manifest"), "missing artifact identity, re-register model", 503);
        auto& manifest = m.at("manifest").as_object();
        // Verify the snapshot before parsing expert planes or estimating admission costs.
        if (seal(root, files, &manifest, probe) != manifest) {
            throw Error("artifact identity", 503, "invalid_registration");
        }
        check(opt.mode != "dflash2" || !manifest.at("draft").as_array().empty(), "missing DFlash2");
        // Charge each isolated process for its own resident weights. KV covers 10
        // layers x K/V x 2 heads x (256 elements + one FP32 scale for INT8).
        const bool int8 = opt.kv == "int8";
        check(!int8 || m.at("descriptor").at("metal_graph").as_bool(), "INT8 KV requires affine weights");
        const uint64_t kvBytes = 10 * 2 * 2 * (int8 ? 256 + sizeof(float) : 512);
        const auto maximum = budget();
        const auto capacity = m.at("context").to_number<uint64_t>();
        check(capacity > 0 && capacity <= 131072, "capacity");
        // One restore image and one immutable snapshot being published.
        // Shared RAM capacity is charged only once in the service ledger.
        uint64_t state = capacity * (kvBytes + 10 * (256 + 64)) + uint64_t(30) * 2 * 32 * 128 * 128 * 4;
        if (opt.mode == "dflash2") {
            state += capacity * 8192;
        }
        auto savings = streamed_savings(root, m);
        const uint64_t host = ((uint64_t(opt.features) + opt.compile_mib +
                                (opt.expert_pipeline ? 26
                                 : opt.expert_mib    ? 4
                                                     : 0))
                               << 20) +
                              state * (opt.disk ? 2 : 1);
        uint64_t bytes = host;
        // Include logical index keys and summaries as well as the K/V payload.
        bytes += state;
        const auto page = uint64_t(getpagesize());
        auto aligned = [&](uint64_t n) { return ((n + page - 1) / page) * page; };
        bytes = aligned(bytes);
        for (auto& [name, s] : files) {
            if (name.starts_with("dflash2/") && opt.mode != "dflash2") {
                continue;
            }
            auto size = aligned(static_cast<uint64_t>(s.at(0)));
            auto discount = std::min(size, savings);
            savings -= discount;
            size -= discount;
            check(bytes <= maximum && size <= maximum - bytes, "memory budget", 503);
            bytes += size;
        }
        check(!savings && bytes <= maximum &&
                  effective_ram_bytes() + sizeof(engine::runtime::WorkerMemory::Header) <= maximum - bytes,
              "memory budget",
              503);
        if (probe) probe();
        auto description = describe(root);
        if (!matches_descriptor(m, description)) {
            throw Error("model descriptor", 503, "invalid_registration");
        }
        check(opt.mode != "mtp" || description.at("mtp").as_bool(), "MTP unavailable");
        check(opt.mode != "dflash2" || description.at("dflash2_backend").as_bool(), "DFlash2 unavailable");
        if (probe) probe();
        auto tokenizer = engine::QwenTokenizer::load(root);
        check(bool(tokenizer) && files == inventory(root, probe), "tokenizer identity", 503);
        auto current = std::make_shared<Model>(
            Model{m, files, std::move(*tokenizer), bytes, host, state, sha(serialize(A{manifest, engine_identity()}))});
        if (probe) probe();
        descriptors.push_back(current);
        return current;
    }
};
} // namespace ks
