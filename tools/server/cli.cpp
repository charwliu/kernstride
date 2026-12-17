#include <CommonCrypto/CommonDigest.h>
#include <algorithm>
#include <array>
#include <boost/beast/core/string.hpp>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <curl/curl.h>
#include <iomanip>
#include <mach-o/dyld.h>
#include <ranges>

#include "../chat_interrupt.hpp"
#include "../generation_request.hpp"
#include "control_socket.hpp"
#include "kernstride/json.hpp"
#include "kernstride/qwen4_model.hpp"
#include "model.hpp"
#include "registry.hpp"
#include "tool_probe.hpp"
#ifdef ENGINE_HAS_METAL_PROJECTION
#include "../../src/metal/streamed_experts.hpp"
#endif

namespace ks {
namespace {
    S hex(const unsigned char* b) {
        S s;
        for (int i = 0; i < 32; i++) {
            s += "0123456789abcdef"[b[i] / 16];
            s += "0123456789abcdef"[b[i] % 16];
        }
        return s;
    }

    P tag(const S& name) {
        if (engine::is_hub_model_id(name)) {
            return opt.home / ("model-hf@" + sha(name) + ".json");
        }
        check(valid_alias(name), "model");
        return opt.home / ("model-" + name + ".json");
    }

    // Read one pinned file. Never block on a pipe or follow a replaced link.
    std::optional<S> regular_contents(const P& file) {
        const int fd = open(file.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
        if (fd < 0) {
            return std::nullopt;
        }
        std::unique_ptr<FILE, decltype(&fclose)> input(fdopen(fd, "rb"), fclose);
        if (!input) {
            close(fd);
            return std::nullopt;
        }
        struct stat st{};
        if (fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size <= 0 ||
            uint64_t(st.st_size) > engine::json::Limits{}.max_bytes) {
            return std::nullopt;
        }
        S bytes(size_t(st.st_size), '\0');
        if (fread(bytes.data(), 1, bytes.size(), input.get()) != bytes.size() || fgetc(input.get()) != EOF ||
            ferror(input.get())) {
            return std::nullopt;
        }
        return bytes;
    }

    O registration(const P& file) {
        auto require = [](bool valid) {
            if (!valid) {
                throw Error("invalid model registration", 503, "invalid_registration");
            }
        };
        auto contents = regular_contents(file);
        require(contents.has_value());
        const auto& bytes = *contents;
        require(bool(engine::json::parse(bytes)));
        boost::system::error_code ec;
        auto value = j::parse(bytes, ec);
        require(!ec && value.is_object());
        auto& entry = value.as_object();
        require(get(entry, "id").is_string());
        auto id = field(entry, "id");
        require((valid_alias(id) || engine::is_hub_model_id(id)) && tag(id) == file);
        return std::move(entry);
    }

    enum class RegistrationPolicy {
        replace,
        if_missing
    };
    void reg(S name, const P& source, int cap, const O* checksums = nullptr,
             RegistrationPolicy policy = RegistrationPolicy::replace) {
        check(cap > 0 && cap <= 131072 && !source.empty(), "model context");
        auto record = tag(name);
        RegistrationLock lock(name, RegistrationLock::Mode::exclusive);
        // Another CLI may have registered this Hub name after the initial lookup.
        if (policy == RegistrationPolicy::if_missing && has_registration(name)) {
            return;
        }
        auto path = checkpoint_path(source);
        auto files = inventory(path);
        if (checksums) {
            check(path == fs::canonical(source), "unexpected snapshot redirect");
            for (const auto& file : files | std::views::keys) {
                check(checksums->contains(file), "unlisted artifact: " + file);
            }
        }
        check(static_cast<bool>(engine::QwenTokenizer::load(path)), "invalid tokenizer");
        auto descriptor = describe(path);
        check(uint64_t(cap) <= descriptor.at("context").to_number<uint64_t>(), "capacity");
        V bits = registration_bits(descriptor);
        auto manifest = seal(path, files);
        if (checksums) {
            for (auto group : {"files", "draft"}) {
                for (const auto& file : manifest.at(group).as_array()) {
                    check(checksums->at(str(file.at(0))) == file.at(2), "checksum");
                }
            }
        }
        atomic(record,
               serialize(O{{"descriptor", descriptor},
                           {"manifest", manifest},
                           {"id", name},
                           {"path", path.string()},
                           {"context", cap},
                           {"bits", bits},
                           {"created", time(nullptr)},
                           {"revision", uid("rev_")}}));
    }

    // Only local CLI actions can register cached repos. HTTP clients see the registry alone.
    void ensure_cached(const S& name) {
        if (engine::is_hub_model_id(name) && !has_registration(name)) {
            reg(name, name, 65536, nullptr, RegistrationPolicy::if_missing);
        }
    }
#ifdef ENGINE_HAS_METAL_PROJECTION
    void pack_experts(const P& source, const P& output) {
        using Bank = engine::gpu::detail::ExpertBank;
        const auto root = checkpoint_path(source);
        const auto files = inventory(root);
        const auto manifest = seal(root, files);
        auto model = engine::inspect_model(root);
        check(model && model->config.layers == 40, "expected a Qwen4 checkpoint");
        fs::create_directories(output);
        struct stat st{};
        check(!lstat(output.c_str(), &st) && S_ISDIR(st.st_mode) && st.st_uid == getuid() && !(st.st_mode & 077),
              "private expert pack directory");
        const auto key = sha(serialize(manifest));
        check(!setenv("KS_WORKER_PACK_DIR", output.c_str(), 1) && !setenv("KS_WORKER_PACK_ID", key.c_str(), 1) &&
                  !setenv("KS_WORKER_EXPERT_PIPELINE", "1", 1),
              "expert cache configuration");
        size_t reused = 0;
        const std::array<S, 3> names{"gate", "up", "down"};
        std::array<Bank::Miss, 8> batch{};
        for (unsigned layer = 0; layer < 40; ++layer) {
            for (unsigned plane = 0; plane < names.size(); ++plane) {
                const auto name = "blk." + std::to_string(layer) + ".ffn_" + names[plane] + "_exps.weight";
                const auto& t = model->qwen_text_views.at(name);
                check(t.affine && (t.affine->bits == 4 || t.affine->bits == 8) && t.affine->group_size == 64 &&
                          t.shape.size() == 3 && t.shape[2] == 256,
                      "expected Q4/Q8 G64 routed experts");
                Bank::Source src;
                src.bind(&t);
                std::vector<std::byte> scratch((t.bytes + 2 * t.affine->scales.bytes) / 256 * batch.size());
                for (unsigned i = 0; i < 256; i += batch.size()) {
                    for (unsigned j = 0; j < batch.size(); ++j) {
                        batch[j] = {i + j, j};
                    }
                    reused += Bank::pack(src, scratch, batch, layer, plane);
                }
            }
            check(inventory(root) == files, "checkpoint changed during prepacking");
        }
        std::cout << "expert_planes=30720 reused=" << reused << " identity=" << key << '\n';
    }
#endif

    struct Curl {
        CURL* p = curl_easy_init();
        curl_slist* headers = nullptr;
        bool transfer_complete = false;
        Curl() {
            check(p, "curl");
            curl_easy_setopt(p, CURLOPT_NOSIGNAL, 1L);
            curl_easy_setopt(p, CURLOPT_TIMEOUT, 600L);
        }
        ~Curl() {
            curl_slist_free_all(headers);
            curl_easy_cleanup(p);
        }
        void header(const S& s) {
            headers = curl_slist_append(headers, s.c_str());
            curl_easy_setopt(p, CURLOPT_HTTPHEADER, headers);
        }

        static size_t collect(char* p, size_t a, size_t b, void* ctx) {
            try {
                auto& bytes = *static_cast<S*>(ctx);
                if (a * b > engine::json::Limits{}.max_bytes - bytes.size()) {
                    return 0;
                }
                bytes.append(p, a * b);
                return a * b;
            }
            catch (...) {
                return 0;
            }
        }
        void collect_json(S& response) {
            curl_easy_setopt(p, CURLOPT_WRITEFUNCTION, collect);
            curl_easy_setopt(p, CURLOPT_WRITEDATA, &response);
        }
        void go(const S& url) {
            curl_easy_setopt(p, CURLOPT_URL, url.c_str());
            auto rc = curl_easy_perform(p);
            transfer_complete = rc == CURLE_OK;
            long status = 0;
            curl_easy_getinfo(p, CURLINFO_RESPONSE_CODE, &status);
            if (status && status != 200) {
                throw Error("HTTP " + std::to_string(status));
            }
            check(rc == CURLE_OK, curl_easy_strerror(rc));
            check(status == 200, "missing HTTP response");
        }
    };

    bool positive_integer(const V& value) {
        return (value.is_int64() && value.as_int64() > 0) || (value.is_uint64() && value.as_uint64() > 0);
    }

    int checked_context(const V& value, const S& error) {
        check(positive_integer(value) && value.to_number<uint64_t>() <= 131072, error);
        return value.to_number<int>();
    }

    bool valid_count(const V* value) {
        return value && (value->is_uint64() || (value->is_int64() && value->as_int64() >= 0));
    }

    void validate_display_fields(const O& entry, bool require_descriptor, const S& error) {
        const auto bits = entry.if_contains("bits");
        const auto path = entry.if_contains("path");
        const auto descriptor = entry.if_contains("descriptor");
        check(bits && (positive_integer(*bits) || (bits->is_string() && bits->as_string() == "GGUF")) && path &&
                  path->is_string() && !path->as_string().empty() && path->as_string().find('\0') == j::string::npos &&
                  (!require_descriptor || (descriptor && descriptor->is_object())),
              error);
    }

    void validate_local_metadata(const O& entry) {
        // Legacy offline records predate both the manifest and the revision.
        if (entry.contains("manifest") || entry.contains("revision")) {
            check(valid_registration(entry), "invalid model registration");
        } else if (const auto created = entry.if_contains("created")) {
            check(valid_count(created), "invalid model registration");
        }
    }

    void validate_display(const O& entry, const S& cmd) {
        const S error = cmd == "ps" ? "invalid model status" : "invalid model registration";
        validate_display_fields(entry, cmd == "show", error);
        checked_context(get(entry, "context"), error);
        // ps describes running slots. Legacy records without a local snapshot
        // can still be listed, but cannot advertise a verified capability.
        if (cmd != "ps") {
            validate_local_metadata(entry);
            try {
                const P root = field(entry, "path");
                if (!entry.contains("manifest") && !fs::exists(root)) {
                    return;
                }
                check(checkpoint_path(root) == root && matches_descriptor(entry, describe(root)), error);
            }
            catch (const std::exception&) {
                throw Error(error);
            }
        }
    }

    void validate_allocation(const O& entry) {
        const auto reserved = entry.if_contains("reserved_bytes");
        const auto device = entry.if_contains("device_bytes");
        check(valid_count(reserved) && valid_count(device) &&
                  device->to_number<uint64_t>() <= reserved->to_number<uint64_t>(),
              "invalid model status");
    }

    void validate_session(const O& entry, const char* id_key) {
        const S error = "invalid model status";
        const auto id = entry.if_contains(id_key);
        check(id && id->is_string() && (valid_alias(str(*id)) || engine::is_hub_model_id(str(*id))), error);
        validate_allocation(entry);
        const auto idle = entry.if_contains("idle_unload_seconds");
        constexpr auto max_idle = uint64_t(language_idle_timeout.count());
        check(idle && (idle->is_null() || (valid_count(idle) && idle->to_number<uint64_t>() <= max_idle)), error);
    }

    void validate_slot(std::string_view key, const O& entry) {
        const S error = "invalid model status";
        unsigned index = 0;
        const auto end = key.data() + key.size();
        auto [ptr, ec] = std::from_chars(key.data(), end, index);
        check(ec == std::errc{} && ptr == end && index < max_language_sessions && key == std::to_string(index), error);
        validate_session(entry, "id");
        // Plain ps only includes residents. Failed slots appear only in the runtime report.
        check(positive_integer(entry.at("reserved_bytes")), error);
    }

    bool valid_duration(const V* value) {
        return value && value->is_number() && std::isfinite(value->to_number<double>()) &&
               value->to_number<double>() >= 0;
    }

    bool valid_runtime_config(const V& mode, const V& kv) {
        return (mode == "native" || mode == "mtp" || mode == "dflash2") && (kv == "bf16" || kv == "int8");
    }

    constexpr int max_ram_mib = 65536;

    bool valid_expert_mib(uint64_t mib) {
        return mib >= 14 && mib <= 32640;
    }

    struct ExpertLayouts {
        bool q4 = true;
        bool q8 = true;
    };

    void validate_worker(const O& entry, const O& report, std::vector<unsigned>& candidates,
                         std::map<S, ExpertLayouts>& layouts) {
        const S error = "invalid model status";
        auto bounded = [&](const char* key, uint64_t limit = UINT64_MAX) {
            const auto value = entry.if_contains(key);
            check(valid_count(value) && value->to_number<uint64_t>() <= limit, error);
            return value->to_number<uint64_t>();
        };
        auto text = [&](const char* key) -> const j::string& {
            const auto value = entry.if_contains(key);
            check(value && value->is_string(), error);
            return value->as_string();
        };
        const auto& identity = text("identity");
        check(identity.size() == 64 && identity.find_first_not_of("0123456789abcdef") == j::string::npos &&
                  bounded("generation") > 0,
              error);
        check(entry.if_contains("busy") && entry.at("busy").is_bool() &&
                  valid_duration(entry.if_contains("execution_ms")),
              error);
        const bool busy = entry.at("busy").as_bool();
        const auto& phase = text("phase");
        const auto& failure = text("failure");
        const auto& code = text("failure_code");
        const auto& command = text("command");
        const auto attempts = bounded("recovery_attempts", 2);
        const auto& stage = text("recovery_stage");
        const auto& reason = text("recovery_reason");
        auto spawning = [](const j::string& name) { return name == "loading" || name == "recovering"; };
        auto initializing = [](const j::string& name) {
            return name == "compiling" || name == "warming" || name == "warming_prefill" ||
                   name == "warming_decode" || name == "warming_verify";
        };
        auto startup = [&](const j::string& name) { return spawning(name) || initializing(name); };
        auto active = [&](const j::string& name) {
            return startup(name) || name == "ready" || name == "pin" || name == "restore" || name == "vision" ||
                   name == "prefill" || name == "decode" || name == "verify";
        };
        check(entry.at("idle_unload_seconds").is_null() == (busy || !failure.empty()), error);
        if (failure.empty()) {
            check(bounded("reserved_bytes") > 0, error);
            check(code.empty() && (busy ? active(phase) || phase == "unloading" : phase == "idle"), error);
        } else {
            // The parent writes the payload, pin decisions and continuation
            // acknowledgements. Startup and token generation only read replies.
            const bool writes = failure == "ready" || failure == "pin" || failure == "vision" ||
                                (failure == "prefill" && (command == "consume_prefix" || command == "cache.save"));
            // Final failures are captured after open() exits. In-flight reports
            // can sample the phase and retry counter on opposite sides of a retry.
            const bool denied = bounded("denied_bytes") != 0;
            if (spawning(failure)) {
                check(!denied, error);
            }
            if (failure == "recovering") {
                // Only a read failure can leave warmup progress during backoff.
                // Starting the next process clears both progress and the error.
                check(command.empty() || (attempts && reason != "spawn"), error);
                if (code == "worker_exit" || code == "worker_timeout") {
                    check(code == reason, error);
                }
            }
            check(!busy && phase == "failed" && active(failure) &&
                      (failure != "loading" || (!attempts && command.empty())) &&
                      (code == "execution_aborted" || code == "cancelled" || code == "service_timeout" ||
                       (code == "device_memory_limit" && denied) ||
                       (code == "invalid_worker_reply" && !spawning(failure)) ||
                       (code == "worker_write" && writes) ||
                       (failure != "loading" && (code == "worker_timeout" || (code == "worker_exit" && !denied))) ||
                       (code == "worker_execution_failed" && !startup(failure) && !denied) ||
                       (code == "worker_initialization_failed" && initializing(failure) && !denied) ||
                       (code == "worker_recovery_exhausted" && attempts == 2 &&
                        ((failure == "recovering" && command.empty()) || initializing(failure)))),
                  error);
        }
        // Admission resets the timer. Unloading an idle child can retain its last
        // duration, and a replacement pin can fail after activation.
        if ((busy && phase != "unloading") || startup(failure) || failure == "ready") {
            check(entry.at("execution_ms").to_number<double>() == 0, error);
        }
        // The event can precede the retry count only while open() is running.
        if (stage.empty() && reason.empty()) {
            check(!attempts, error);
        } else {
            // The second event is published before the count reaches two.
            // Only the first spawn can have been attempted in loading.
            check((attempts || (busy && startup(phase))) && (stage != "loading" || attempts < 2) &&
                      ((reason == "spawn" && spawning(stage)) ||
                       ((reason == "worker_exit" || reason == "worker_timeout") && initializing(stage))),
                  error);
        }

        const auto capacity = checked_context(get(entry, "capacity"), error);
        // The last output is selected but not consumed into the resident state.
        const auto position = bounded("position", capacity - 1);
        const auto at = bounded("pinned_position", capacity);
        const auto bytes = bounded("pinned_bytes", snapshot_limit);
        const auto& source = text("pinned_source");
        const auto ram = report.at("shared_ram_bytes").to_number<uint64_t>();
        // Pinning and teardown can expose either side of the lease transition.
        if (busy && phase != "pin" && phase != "unloading") {
            check(source.empty() == (startup(phase) || phase == "ready"), error);
        }
        // Only a full live hit can reuse the selection at the pinned cursor.
        const auto min_prompt = at + (source == "live" ? 0 : 1);
        check(source.empty() || min_prompt < uint64_t(capacity), error);
        check((source.empty() && !at && !bytes) ||
                  (busy && ((source == "cold" && !at && !bytes) || (source == "live" && at && at == position && !bytes) ||
                            ((source == "ssd" || (source == "ram" && bytes <= ram)) && at &&
                             bytes > at * sizeof(uint32_t)))),
              error);

        const auto slots = bounded("expert_slots", 40 * 256);
        const auto rows = bounded("prefill_row_limit", slots && slots < 256 ? slots / 8 : 2048);
        const auto pool = report.at("shared_expert_bytes").to_number<uint64_t>();
        const auto& mode = report.at("mode");
        if (!failure.empty()) {
            // Resident::close clears the allocation but retains the denied sample and failure diagnostics.
            check(!bounded("reserved_bytes") && !bounded("device_bytes") && !bounded("device_peak_bytes") &&
                      !position && !slots && !rows,
                  error);
        } else if (pool) {
            check(slots >= 256 || rows, error);
        } else {
            check(!slots, error);
        }
        // A failed slot may keep statistics after releasing its model. The pool is service-wide.
        const uint64_t maximum = pool ? UINT64_MAX : 0;
        bounded("expert_cross_session_hits", bounded("expert_hits", maximum));
        const auto misses = bounded("expert_misses", maximum);
        bounded("expert_evictions", misses);
        const auto reads = bounded("expert_read_bytes", maximum);
        const auto staging = bounded("expert_staging_bound", maximum);
        const auto packed = bounded("expert_packed_planes", maximum);
        const auto disk_unavailable = bounded("expert_disk_unavailable", maximum);
        const auto disk = bounded("expert_worker_disk_bytes", maximum);
        // The worker publishes reads before joining the load and sampling GPU windows.
        const auto load = bounded("expert_load_ns", reads ? maximum : 0);
        bounded("expert_wait_ns", reads ? maximum : 0);
        const auto gpu = bounded("expert_independent_gpu_ns", reads ? maximum : 0);
        bounded("expert_overlap_ns", std::min(load, gpu));
        const auto gpu_unavailable = bounded("expert_gpu_unavailable", maximum);

        // Misses are published before I/O. Only completed batches publish all three
        // projections, their staging peak and one disk sample under the ledger lock.
        auto matches_layout = [&](unsigned bits) {
            const auto stride = expert_slot_bytes(bits);
            const auto completed = reads / stride;
            // A failed slot loses its slot count, but its original model had to fit.
            const auto available = expert_slot_count(pool, bits);
            if ((failure.empty() && slots != available) || reads % stride || completed > misses ||
                packed > 3 * completed) {
                return false;
            }
            if (!completed) {
                return !staging && !disk_unavailable && !disk && !gpu_unavailable;
            }
            // Double buffering requires at least one batch with five or more misses.
            const bool pipeline = staging == 8 * stride;
            if (pipeline ? completed < 5 : staging != stride) {
                return false;
            }
            const auto max_batches = completed - (pipeline ? 4 : 0);
            // Each batch has one disk sample and at most one GPU window. A nonzero
            // measurement needs a successful sample in addition to any failures.
            auto fits = [max_batches](uint64_t unavailable, uint64_t measured) {
                return unavailable <= max_batches && (!measured || unavailable < max_batches);
            };
            return fits(disk_unavailable, disk) && fits(gpu_unavailable, gpu);
        };
        // Keep every layout still possible for this artifact, including failed slots
        // and pools where both quantizations reach the slot cap.
        auto& possible = layouts[S(identity)];
        possible.q4 = possible.q4 && matches_layout(4);
        possible.q8 = possible.q8 && matches_layout(8);
        check(possible.q4 || possible.q8, error);
        const auto width = bounded("batch_width", UINT32_MAX);
        const auto& current = failure.empty() ? phase : failure;
        // Stage notifications and commands are sampled separately. Even without
        // a command, the current and previous attempts share the same capacity.
        if (current == "warming_verify" || stage == "warming_verify") {
            check(mode != "native" && capacity >= minimum_verify_context, error);
        }
        if (current == "warming_prefill" || stage == "warming_prefill") {
            std::erase_if(candidates, [&](unsigned tree_rows) {
                return uint64_t(capacity) <= warmup_reserve(mode.as_string(), tree_rows);
            });
            check(!candidates.empty(), error);
        }

        using Memory = engine::runtime::WorkerMemory;
        using Command = Memory::Command;
        auto matches = [&](Command op) {
            const Memory::Progress progress{op, 0};
            if (command != progress.name()) {
                return false;
            }
            // Warmup notifications and progress travel separately. During retries the
            // previous warmup command may remain visible until the next child starts.
            if (startup(current)) {
                return op == Command::none || op == Command::prefix || op == Command::decode || op == Command::adaptive;
            }
            if (current == "unloading") {
                return true;
            }
            return op == Command::none ? current == "ready" || current == "idle" : current == progress.stage();
        };
        // During teardown a pinned lease distinguishes generation from warmup.
        const bool warming = startup(current) || (current == "unloading" && source.empty());
        // A visual handoff can contain two full graph chunks before dispatch
        // publishes the individual widths. A smaller explicit limit disables this.
        constexpr auto chunk = engine::Qwen4GraphBackend::prefill_chunk_width;
        const bool overlap = !warming && (!rows || rows >= chunk);
        const auto prefix_limit = overlap ? 2 * chunk : (rows ? rows : chunk);
        // A clipped warmup maximum can identify the service-wide DFlash2
        // configuration even when no worker is currently verifying.
        if (matches(Command::prefix)) {
            check(width && width <= prefix_limit, error);
            if (!warming) {
                check(at + width + 2 <= uint64_t(capacity), error);
                return;
            }
            std::erase_if(candidates, [&](unsigned tree_rows) {
                const auto reserve = warmup_reserve(mode.as_string(), tree_rows);
                if (width + reserve > uint64_t(capacity)) {
                    return true;
                }
                // Failed slots have lost their original prefill row limit.
                const auto maximum = std::min<uint64_t>(prefix_limit, capacity - reserve);
                return failure.empty() && !std::ranges::contains(warmup_widths(maximum), width);
            });
            check(!candidates.empty(), error);
            return;
        }
        // Each group has a start marker, at least one visual token and an end marker.
        constexpr uint64_t min_group_tokens = 3;
        if (matches(Command::adaptive) || matches(Command::pair)) {
            const bool pair = matches(Command::pair);
            check(width && (!pair || (mode == "mtp" && width == 2)), error);
            std::erase_if(candidates, [&](unsigned tree_rows) {
                // The worker first publishes the clipped request. The graph may
                // replace it with a narrower dispatch after resetting draft history.
                // A pair always belongs to generation, including during teardown.
                if (warming && !pair) {
                    const auto requested = std::min<uint64_t>(tree_rows, capacity - 1);
                    if (mode == "native" || width < 2 || width > requested) {
                        return true;
                    }
                    if (width == requested) {
                        return false;
                    }
                    if (mode == "mtp") {
                        return width > verification_rows("mtp", tree_rows, false);
                    }
                    // DFlash2 starts with three linear proposals. The device tree
                    // may instead be limited to a single block plus the anchor.
                    constexpr auto block = engine::Qwen4GraphBackend::dflash2_proposal_count + 1;
                    return width > 4 && width != block;
                }
                const auto limit = verification_rows(mode.as_string(), tree_rows, pair);
                // Generation emits the first output before verification. Only
                // DFlash2 with eight rows can pad a shorter tail to KV capacity.
                const bool padded = mode == "dflash2" && tree_rows == 8 && width == 8;
                // Only visual MTP uses verify_next, even on a full prefix hit.
                const auto prompt = pair ? std::max(min_prompt, min_group_tokens) : min_prompt;
                const auto end = prompt + std::max<uint64_t>(2, width) + !padded;
                return width > limit || end > uint64_t(capacity);
            });
            check(!candidates.empty(), error);
            return;
        }
        // Saving advances the prefix and leaves the final input and one output.
        const auto save_end = std::max(minimum_snapshot_tokens, at + 1) + 2;
        // The first output precedes the decode loop. Warmup only consumes a seed.
        const bool selection_fits = current == "decode" ? min_prompt + 2 <= uint64_t(capacity) :
                                    current != "prefill" || at + 2 <= uint64_t(capacity);
        if (matches(Command::encode)) {
            constexpr auto per_video = MediaLimits::groupsPerVideo;
            check(width && width <= MediaLimits::items * per_video, error);
            // Replacing an image with a video buys at most per_video - 1 extra groups.
            const auto extra = width > MediaLimits::items ? width - MediaLimits::items : 0;
            const auto videos = (extra + per_video - 2) / (per_video - 1);
            const auto video_groups = extra + videos;
            // Each video has two outer markers. Each group has its own markers,
            // a nonempty timestamp and at least the minimum video grid.
            const auto tokens = (width - video_groups) * min_group_tokens + 2 * videos +
                                video_groups * (MediaLimits::minVideoGroupTokens + 3);
            // The prefix can cover the first start marker, plus the outer
            // start and timestamp for a video, but not the first missing grid.
            const auto covered = std::min<uint64_t>(at, videos ? 3 : 1);
            check(at + tokens - covered < uint64_t(capacity), error);
            return;
        }
        check((width == 0 && (matches(Command::none) ||
                              (capacity >= 2 && (matches(Command::pin) || matches(Command::resume))) ||
                              (save_end <= uint64_t(capacity) && matches(Command::save)))) ||
                  (width == 1 && selection_fits && (matches(Command::select) || matches(Command::decode))),
              error);
    }

    void validate_runtime(const O& report) {
        const S error = "invalid model status";
        check(get(report, "admission_policy") == "session_round_robin" &&
                  valid_runtime_config(get(report, "mode"), get(report, "kv_format")),
              error);
        auto count = [&](const char* key) {
            const auto value = report.if_contains(key);
            check(valid_count(value), error);
            return value->to_number<uint64_t>();
        };
        count("queued");
        const auto hits = count("ram_hits");
        count("preview_denials");
        const auto budget = count("budget_bytes");
        const auto limit = count("device_limit_bytes");
        const auto device = count("device_bytes");
        const auto reserved = count("reserved_bytes");
        check(limit && limit <= budget, error);

        // Subtract from reported totals so even malicious uint64_t sums cannot wrap.
        auto deduct = [&](uint64_t& remaining, uint64_t bytes) {
            check(bytes <= remaining, error);
            remaining -= bytes;
        };
        auto remaining_device = device;
        auto remaining_reserved = reserved;
        auto available = limit;
        using Memory = engine::runtime::WorkerMemory;
        constexpr uint64_t mib = 1ULL << 20;
        const auto ram = count("shared_ram_bytes");
        check(ram % mib == 0 && ram / mib <= max_ram_mib && (ram || !hits), error);
        deduct(remaining_reserved, sizeof(Memory::Header));
        deduct(remaining_reserved, ram);
        const auto pool = count("shared_expert_bytes");
        if (pool) {
            check(pool % mib == 0 && valid_expert_mib(pool / mib), error);
            deduct(remaining_reserved, Memory::expert_padding(ram));
            deduct(remaining_reserved, Memory::expert_directory_bytes());
        }
        deduct(remaining_reserved, count("preview_host_bytes"));
        for (auto key : {"shared_expert_bytes", "preview_device_bytes"}) {
            const auto bytes = count(key);
            deduct(remaining_reserved, bytes);
            deduct(available, bytes);
        }
        uint64_t rejected = 0;
        auto validate_resources = [&](const O& entry) {
            check(valid_count(entry.if_contains("device_peak_bytes")) &&
                      entry.at("device_bytes").to_number<uint64_t>() <=
                          entry.at("device_peak_bytes").to_number<uint64_t>() &&
                      valid_count(entry.if_contains("denied_bytes")) && valid_duration(entry.if_contains("queue_ms")) &&
                      valid_duration(entry.if_contains("memory_wait_ms")),
                  error);
            const auto current = entry.at("device_bytes").to_number<uint64_t>();
            deduct(remaining_device, current);
            deduct(remaining_reserved, entry.at("reserved_bytes").to_number<uint64_t>());
            // WorkerMemory::sample publishes a rejected sample until the worker closes.
            if (current == entry.at("denied_bytes").to_number<uint64_t>()) {
                rejected += current;
            }
        };
        const auto& media_models = report.at("media_models").as_object();
        std::array<bool, max_language_sessions> seen{};
        const auto& sessions = report.at("sessions").as_array();
        std::map<S, ExpertLayouts> layouts;
        const auto& mode = report.at("mode").as_string();
        std::vector<unsigned> candidates{default_verify_rows};
        if (mode == "dflash2") {
            candidates = {4, 8, 16};
        }
        uint32_t max_rows = 0;
        for (const auto& value : sessions) {
            check(value.is_object(), error);
            const auto& entry = value.as_object();
            const auto slot = entry.if_contains("slot");
            check(valid_count(slot) && slot->to_number<uint64_t>() < seen.size(), error);
            const auto index = slot->to_number<uint64_t>();
            check(!seen[index], error);
            seen[index] = true;
            validate_session(entry, "model");
            check(!media_models.contains(entry.at("model").as_string()), error);
            validate_resources(entry);
            validate_worker(entry, report, candidates, layouts);
            max_rows = std::max(max_rows, entry.at("prefill_row_limit").to_number<uint32_t>());
        }
        if (pool) {
            // The smallest remaining configuration requires the fewest slots.
            const auto minimum = minimum_expert_slots(mode, candidates.front());
            for (const auto& [identity, possible] : layouts) {
                check((possible.q4 && expert_slot_count(pool, 4) >= minimum) ||
                          (possible.q8 && expert_slot_count(pool, 8) >= minimum),
                      error);
            }
        }
        // A nonzero service limit may be clipped by each model's expert pool.
        // If any explicit limit fits, the largest observed limit also fits.
        auto consistent_rows = [&](uint32_t requested) {
            return std::ranges::all_of(sessions, [&](const V& entry) {
                const auto slots = entry.at("expert_slots").to_number<uint32_t>();
                return !entry.at("failure").as_string().empty() ||
                       entry.at("prefill_row_limit").to_number<uint32_t>() == effective_prefill_rows(slots, requested);
            });
        };
        check(consistent_rows(0) || consistent_rows(max_rows), error);
        const auto& media = report.at("media").as_object();
        for (auto key : {"image", "speech"}) {
            const auto worker = media.if_contains(key);
            check(worker && worker->is_object(), error);
            const auto& entry = worker->as_object();
            validate_allocation(entry);
            validate_resources(entry);
        }
        check(remaining_device == 0 && remaining_reserved == 0 && device - rejected <= available &&
                  reserved - rejected <= budget, error);
    }

    S display_path(const V& path) {
        const auto& text = path.as_string();
        return std::ranges::any_of(text, [](unsigned char c) { return c < 0x20; }) ? serialize(path) : S(text);
    }

    void pull(const S& name) {
        tag(name);
        std::error_code ec;
        const auto manifest = fs::canonical(opt.home / "sources.json", ec);
        check(!ec, "invalid source manifest");
        auto sources = regular_contents(manifest);
        check(sources && engine::json::parse(*sources), "invalid source manifest");
        auto catalog = j::parse(*sources);
        check(catalog.is_object(), "invalid source manifest");
        auto selected = catalog.as_object().if_contains(name);
        check(selected, "unknown source");
        check(selected->is_object(), "invalid source entry");
        const auto& entry = selected->as_object();
        auto repo = get(entry, "repo"), revision = get(entry, "revision");
        check(repo.is_string() && engine::is_hub_model_id(repo.as_string()), "source repository");
        check(revision.is_string() && std::regex_match(str(revision), std::regex("[a-f0-9]{40}")), "source revision");
        const S repoID = str(repo), rev = str(revision);
        const int context = entry.contains("context") ? checked_context(entry.at("context"), "source context") : 65536;
        check(entry.contains("files") && entry.at("files").is_object() && !entry.at("files").as_object().empty(),
              "empty source manifest");
        const auto& checksums = entry.at("files").as_object();
        const auto dest = opt.home / "snapshots" / sha(repoID + rev);
        // Only the two language-model subdirectories scanned by artifact_inventory are valid here.
        std::set<P> directories{dest};
        static const std::regex filename("[A-Za-z0-9_.-]{1,255}"), digest("[a-f0-9]{64}");
        for (const auto& [k, v] : checksums) {
            S file(k);
            if (auto slash = file.find('/'); slash != S::npos) {
                auto dir = file.substr(0, slash);
                check(dir == "dflash2" || dir == "tokenizer-compat", "source file");
                directories.insert(dest / dir);
                file.erase(0, slash + 1);
            } else {
                check(file != "dflash2" && file != "tokenizer-compat", "source file");
            }
            check(file != "." && file != ".." && std::regex_match(file, filename), "source file");
            check(v.is_string() && std::regex_match(str(v), digest), "checksum");
        }
        // Validate all destinations before starting the first transfer.
        // Inventory visits both subdirectories even when the manifest omits them.
        auto validate_dir = [](const P& dir) {
            check(!fs::is_symlink(dir) && (!fs::exists(dir) || fs::is_directory(dir)), "snapshot directory");
        };
        validate_dir(dest.parent_path());
        std::vector<P> artifact_dirs;
        for (const auto& subdir : engine::cli::artifact_directories(checksums.contains("model_index.json"))) {
            artifact_dirs.push_back(subdir.empty() ? dest : dest / subdir);
        }
        for (const auto& dir : artifact_dirs) {
            validate_dir(dir);
        }
        for (const auto& [k, v] : checksums) {
            auto path = dest / S(k);
            check(!fs::is_symlink(path) && (!fs::exists(path) || fs::is_regular_file(path)), "snapshot file");
        }
        // A managed pull destination is a pinned snapshot, never a Hub cache root.
        check(!fs::is_symlink(dest / "refs") && !fs::exists(fs::symlink_status(dest / "refs/main")),
              "unexpected snapshot redirect");
        for (const auto& dir : artifact_dirs) {
            if (!fs::exists(dir)) {
                continue;
            }
            for (const auto& file : fs::directory_iterator(dir)) {
                if (!engine::cli::is_model_artifact(file.path())) {
                    continue;
                }
                check(fs::is_regular_file(file.symlink_status()), "snapshot file");
                const auto relative = file.path().lexically_relative(dest).string();
                check(checksums.contains(relative), "unlisted artifact: " + relative);
            }
        }
        for (const auto& dir : directories) {
            fs::create_directories(dir);
        }
        for (const auto& [k, v] : checksums) {
            S file(k);
            auto path = dest / file;
            if (fs::is_regular_file(path) && hash_file(path) == str(v)) {
                continue;
            }
            auto tmp = dest / uid(".download-");
            try {
                std::unique_ptr<FILE, decltype(&fclose)> f(fopen(tmp.c_str(), "wbx"), fclose);
                check(static_cast<bool>(f), "download");
                Curl curl;
                curl_easy_setopt(curl.p, CURLOPT_WRITEDATA, f.get());
                curl_easy_setopt(curl.p, CURLOPT_FOLLOWLOCATION, 1L);
                curl_easy_setopt(curl.p, CURLOPT_REDIR_PROTOCOLS_STR, "https");
                curl.go(snapshot_url(repoID, rev, file));
                check(fclose(f.release()) == 0, "download write");
                check(hash_file(tmp) == str(v), "checksum");
                fs::rename(tmp, path);
            }
            catch (...) {
                fs::remove(tmp);
                throw;
            }
        }
        reg(name, dest, context, &checksums);
    }

    V probe_response(const O& request, const ControlSocket& socket);
    // A local Responses probe ties the catalog to a live image path. No user media
    // or remote service is involved. Offline catalogs intentionally advertise text.
    bool image_probe(const S& name, const ControlSocket& socket) {
        static constexpr char image[] =
            "data:image/"
            "png;base64,iVBORw0KGgoAAAANSUhEUgAAAQAAAAEACAIAAADTED8xAAAB+"
            "0lEQVR42u3TQQkAAAjAwPUvrX8reHAJBmsK3pIAA4ABwABgADAAGAAMAAYAA4ABwABgADAAGAAMAAYAA4ABwABgADAAGAAMAAYAA4ABwAB"
            "gADAAGAAMAAYAA4ABwABgADAAGAAMAAYAA4ABwABgADAAGAAMAAYAA4ABwAAYAAwABgADgAHAAGAAMAAYAAwABgADgAHAAGAAMAAYAAwAB"
            "gADgAHAAGAAMAAYAAwABgADgAHAAGAAMAAYAAwABgADgAHAAGAAMAAYAAwABgADgAHAAGAAMAAYAAwABgAJMAAYAAwABgADgAHAAGAAMAA"
            "YAAwABgADgAHAAGAAMAAYAAwABgADgAHAAGAAMAAYAAwABgADgAHAAGAAMAAYAAwABgADgAHAAGAAMAAYAAwABgADgAHAAGAAMAAYAAyAA"
            "STAAGAAMAAYAAwABgADgAHAAGAAMAAYAAwABgADgAHAAGAAMAAYAAwABgADgAHAAGAAMAAYAAwABgADgAHAAGAAMAAYAAwABgADgAHAAGA"
            "AMAAYAAwABgADgAHAAGAAMAAGAAOAAcAAYAAwABgADAAGAAOAAcAAYAAwABgADAAGAAOAAcAAYAAwABgADAAGAAOAAcAAYAAwABgADAAGA"
            "AOAAcAAYAAwABgADAAGAAOAAcAAYAAwABgADADHAllMDvLkz2XNAAAAAElFTkSuQmCC";
        A content{O{{"type", "input_image"}, {"image_url", image}},
                  O{{"type", "input_text"}, {"text", "What color fills this image? Answer in one English word."}}};
        auto result = probe_response(O{{"model", name},
                                       {"input", A{O{{"role", "user"}, {"content", content}}}},
                                       {"max_output_tokens", 16},
                                       {"temperature", 0}},
                                     socket);
        return accepts_red_probe(result, name);
    }

    V probe_response(const O& request, const ControlSocket& socket) {
        const auto body = serialize(request);
        Curl curl;
        S response;
        curl.header("Content-Type: application/json");
        curl.header("Expect:");
        if (!opt.key.empty()) {
            curl.header("Authorization: Bearer " + opt.key);
        }
        curl_easy_setopt(curl.p, CURLOPT_PROXY, "");
        curl_easy_setopt(curl.p, CURLOPT_POSTFIELDS, body.c_str());
        curl.collect_json(response);
        socket.verify();
        curl.go("http://" + opt.host + "/v1/responses");
        socket.verify();
        auto raw = engine::json::parse(response);
        check(bool(raw), "invalid probe JSON");
        validate_probe_scores(*raw);
        return j::parse(response, {}, {.numbers = j::number_precision::precise});
    }

    void verify_capabilities(const V& report, const O& entry) {
        const S error = "invalid server capabilities";
        check(report.is_object(), error);
        const auto& profile = report.as_object();
        const auto mode = get(profile, "mode"), kv = get(profile, "kv_format");
        const auto image = get(profile, "image"), video = get(profile, "video");
        const auto rows = get(profile, "verify_rows");
        check(valid_runtime_config(mode, kv) &&
                  image.is_bool() && video.is_bool() && (mode != "dflash2" || rows == 4 || rows == 8 || rows == 16),
              error);
        check(get(entry, "revision").is_string() && !field(entry, "revision").empty() &&
                  get(profile, "revision") == entry.at("revision") && get(profile, "context") == entry.at("context") &&
                  entry.contains("manifest") && entry.at("manifest").is_object(),
              "model changed");
        const auto identity = sha(serialize(A{entry.at("manifest"), engine_identity()}));
        check(get(profile, "identity") == V(identity), "model changed");
        const int width = mode == "dflash2" ? rows.to_number<int>() : 0;
        check(profile ==
                  capability_profile(entry, identity, str(mode), str(kv), width, image.as_bool(), video.as_bool()),
              error);
    }

    void launch(S name, bool config, std::vector<S> args) {
        check(!config || args.empty(), "argument");
        auto home = env("CODEX_HOME");
        if (home.empty()) {
            home = env("HOME");
            check(!home.empty(), "CODEX_HOME");
            home += "/.codex";
        }
        const auto root = fs::absolute(home);
        const auto profilePath = root / "kernstride.config.toml";
        const S mark = "# Managed by KernStride\n";
        std::optional<S> previous;
        if (fs::exists(fs::symlink_status(profilePath))) {
            previous = regular_contents(profilePath);
            check(previous && previous->starts_with(mark), "unmanaged profile");
        }
        ensure_cached(name);
        O m;
        if (name.empty()) {
            auto all = models();
            check(!all.empty(), "model");
            name = all.begin()->key();
            m = std::move(all.begin()->value().as_object());
        } else {
            m = registered_model(name);
        }
        const int cap = checked_context(get(m, "context"), "model context");
        bool images = false, parallel = false;
        S profileID = "offline";
        const auto socket = ControlSocket::current();
        const bool online = socket.has_value();
        check(online || (config && !fs::exists(fs::symlink_status(opt.admin))),
              "No matching KernStride control socket");
        if (!online) {
            validate_local_metadata(m);
            if (!m.contains("manifest") && (m.contains("path") || m.contains("bits") || m.contains("descriptor"))) {
                validate_display_fields(m, m.contains("descriptor"), "invalid model registration");
            }
        } else {
            check(valid_registration(m), "invalid model registration");
            auto send = [&](const O& request) { return probe_response(request, *socket); };
            auto profile = control("capabilities", name);
            socket->verify();
            verify_capabilities(profile, m);
            profileID = str(profile.at("profile"));
            if (profile.at("image").as_bool() && visual(m)) {
                try {
                    images = image_probe(name, *socket);
                }
                catch (...) {
                    images = false;
                }
                if (!images) {
                    std::cerr << "Responses image probe failed, advertising text only\n";
                }
            }
            check(probe_tools(name, false, send), "model failed tool call and continuation probe", 503);
            auto probe = [&](int mode) {
                try {
                    return probe_tools(name, mode, send);
                }
                catch (const std::exception&) {
                    return false;
                }
            };
            parallel = probe(1);
            std::cerr << "tool_probe auto=1 parallel=" << parallel << " required=" << probe(2) << " named=" << probe(3)
                      << "\n";
            socket->verify();
            check(control("capabilities", name) == profile, "server capabilities changed");
            socket->verify();
        }
        O info{{"slug", name},
               {"display_name", name},
               {"context_window", cap},
               {"priority", 0},
               {"visibility", "list"},
               {"supported_in_api", true},
               {"supported_reasoning_levels", A{}},
               {"supports_reasoning_summaries", false},
               {"support_verbosity", false},
               {"supports_parallel_tool_calls", parallel},
               {"input_modalities", images ? A{"text", "image"} : A{"text"}},
               {"shell_type", "shell_command"},
               {"experimental_supported_tools", A{}},
               {"truncation_policy", O{{"mode", "tokens"}, {"limit", std::clamp(cap / 4, 1, 10000)}}},
               {"base_instructions",
                "You are a coding assistant. Use available functions to inspect the workspace, make requested changes "
                "and verify them. Report results accurately."}};
        if (!online) {
            info.erase("context_window");
        }
        auto payload = serialize(O{{"models", A{info}}});
        auto catalog = root / ("kernstride-models-" + sha(profileID + payload) + ".json");
        auto toml = mark + "model_provider = \"kernstride\"\nmodel = " + serialize(V(name)) +
                    "\nmodel_catalog_json = " + serialize(V(catalog.string())) + "\n";
        if (online) {
            toml += "model_context_window = " + std::to_string(cap) +
                    "\nmodel_auto_compact_token_limit = " + std::to_string(std::max(1, cap * 8 / 10));
        }
        toml += R"(
web_search = "disabled"

[model_providers.kernstride]
name = "KernStride"
base_url = "http://)" +
                opt.host + R"(/v1"
wire_api = "responses"
requires_openai_auth = false
supports_websockets = false
request_max_retries = 0
stream_max_retries = 0
stream_idle_timeout_ms = 600000
)";
        if (!opt.key.empty()) {
            toml += "env_key = \"KERNSTRIDE_API_KEY\"\n";
        }
        // Serialize the last checks and publication across launchers, never the probes.
        fs::create_directories(root);
        struct DirectoryLock {
            int fd;
            ~DirectoryLock() {
                if (fd >= 0) {
                    close(fd);
                }
            }
        } lock{open(root.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC)};
        check(lock.fd >= 0 && flock(lock.fd, LOCK_EX | LOCK_NB) == 0, "Codex profile busy");
        if (previous) {
            check(regular_contents(profilePath) == previous, "profile changed");
        } else {
            check(!fs::exists(fs::symlink_status(profilePath)), "profile changed");
        }
        RegistrationLock registration(name, RegistrationLock::Mode::shared);
        check(registered_model(name) == m, "model changed");
        if (socket) {
            socket->verify();
        }
        if (fs::exists(fs::symlink_status(catalog))) {
            check(regular_contents(catalog) == payload, "unmanaged catalog");
        } else {
            atomic(catalog, payload, false);
        }
        atomic(profilePath, toml, previous.has_value());
        if (config) {
            std::cout << profilePath.string() << '\n';
            return;
        }
        args.insert(args.begin(), {"codex", "--profile", "kernstride"});
        std::vector<char*> a;
        a.reserve(args.size());
        for (auto& x : args) {
            a.push_back(x.data());
        }
        a.push_back(nullptr);
        check(!setenv("CODEX_HOME", root.c_str(), 1), "CODEX_HOME");
        socket->verify();
        execvp("codex", a.data());
        throw Error("codex launch");
    }

    void write_chat_output(std::string_view bytes) {
        check(std::fwrite(bytes.data(), 1, bytes.size(), stdout) == bytes.size() && std::fflush(stdout) == 0,
              "Chat output failed");
    }

    struct Stream {
        CURL* curl;
        bool responses;
        S model, data_line;
        S pending, text, error, response_id, event, item_id;
        enum class Phase {
            empty,
            message,
            content,
            text_done,
            part_done,
            item_done
        };
        Phase phase = Phase::empty;
        engine::json::Value completed;
        bool done = false, role = false, finished = false;
        uint64_t sequence = 0;
        long status = 0;

        void failed(const V& value, S prefix) {
            error = std::move(prefix);
            if (!value.is_object()) {
                return;
            }
            for (auto key : {"code", "param", "message"}) {
                auto v = value.as_object().if_contains(key);
                if (!v || !v->is_string()) {
                    continue;
                }
                auto detail = str(*v);
                for (char& c : detail) {
                    if (static_cast<unsigned char>(c) < 32 || c == 127) {
                        c = ' ';
                    }
                }
                error += " " + S(key) + "=" + detail;
            }
        }

        void http_error() {
            if (!engine::json::parse(pending)) {
                return; // Keep the HTTP status when the error body is malformed or ambiguous.
            }
            boost::system::error_code ec;
            auto body = j::parse(pending, ec);
            if (!ec && body.is_object() && body.as_object().contains("error")) {
                failed(body.at("error"), "HTTP " + std::to_string(status));
            }
        }

        S chat(const O& frame) {
            check(!frame.contains("type") && !frame.contains("response") && !frame.contains("sequence_number") &&
                      get(frame, "object") == "chat.completion.chunk" && field(frame, "model") == model,
                  "unexpected chat response");
            // run_remote never requests stream_options.include_usage.
            check(get(frame, "usage").is_null(), "unexpected chat usage");
            if (!role) {
                check(valid_response_id(frame, "id"), "invalid chat response ID");
                response_id = field(frame, "id");
            }
            check(field(frame, "id") == response_id, "invalid chat response ID");
            const auto& choices = frame.at("choices").as_array();
            check(!finished && choices.size() == 1, "unexpected chat choice");
            const auto& choice = choices[0].as_object();
            check(get(choice, "index") == 0, "invalid chat choice index");
            const auto& delta = choice.at("delta").as_object();
            check(get(delta, "tool_calls").is_null() && get(delta, "function_call").is_null(),
                  "unexpected tool call in text stream");
            if (!role) {
                check(get(delta, "role") == "assistant", "missing assistant role");
                role = true;
            } else {
                check(!delta.contains("role"), "duplicate assistant role");
            }
            auto reason = get(choice, "finish_reason");
            if (!reason.is_null()) {
                check(reason == "stop" || reason == "length", "unexpected finish reason");
                finished = true;
            }
            return field(delta, "content");
        }
        bool matches_failed_output(const V& output, const engine::json::Value& raw) const {
            auto items = output.if_array();
            if (text.empty()) {
                return items && items->empty() && phase == Phase::empty;
            }
            if (phase != Phase::content || !items || items->size() != 1 || !items->front().is_object()) {
                return false;
            }
            const auto& item = items->front().as_object();
            auto content = item.if_contains("content");
            if (!no_response_errors(item) || get(item, "id") != V(item_id) || get(item, "type") != "message" ||
                get(item, "role") != "assistant" || get(item, "status") != "incomplete" || !content ||
                !content->is_array() || content->as_array().size() != 1) {
                return false;
            }
            auto part = content->as_array().front().if_object();
            auto value = part ? part->if_contains("text") : nullptr;
            if (!value || get(*part, "type") != "output_text" || *value != V(text)) return false;
            try {
                validate_message_fields(item, "item");
                validate_output_part(*part, raw.array().front().at("content").array().front());
                return true;
            }
            catch (const Error&) {
                return false; // Preserve the original service error.
            }
        }

        S response(const O& frame, const engine::json::Value& raw) {
            const auto type = field(frame, "type");
            check(type.starts_with("response.") && event == type, "unexpected response event");
            const bool envelope = type == "response.created" || type == "response.in_progress" ||
                                  type == "response.failed" || type == "response.completed" ||
                                  type == "response.incomplete";
            check(!frame.contains("choices") && !frame.contains("error") && !frame.contains("incomplete_details") &&
                      frame.contains("response") == envelope,
                  "unexpected response fields");
            event.clear();
            check(get(frame, "sequence_number") == sequence, "invalid response sequence");
            if (sequence == 0) {
                check(type == "response.created", "missing response.created");
            } else if (sequence == 1) {
                check(type == "response.in_progress", "missing response.in_progress");
            } else {
                check(type != "response.created" && type != "response.in_progress", "duplicate response start");
            }
            ++sequence;
            if (auto value = frame.if_contains("response")) {
                const auto& result = value->as_object();
                check(response_envelope(result, model), "invalid response envelope");
                if (type == "response.created") {
                    response_id = field(result, "id");
                }
                check(field(result, "id") == response_id, "changed response identity");
            }
            if (type == "response.failed") {
                const auto& result = frame.at("response").as_object();
                check(get(result, "status") == "failed" && get(result, "incomplete_details").is_null() &&
                          get(result, "error").is_object(),
                      "invalid failed response");
                auto output = result.if_contains("output");
                failed(result.at("error"), "stream failed");
                if (!output || !matches_failed_output(*output, raw.at("response").at("output"))) {
                    error += " (inconsistent failed output)";
                }
                return {};
            }
            if (type == "response.completed" || type == "response.incomplete") {
                const auto& result = frame.at("response").as_object();
                check("response." + field(result, "status") == type && get(result, "error").is_null(),
                      "invalid response terminal");
                const auto& output = result.at("output").as_array();
                check((phase == Phase::empty && output.empty()) ||
                          (phase == Phase::item_done && output.size() == 1 &&
                           same_json_value(raw.at("response").at("output").array().front(), completed) &&
                           output.front().at("status") == result.at("status")),
                      "inconsistent response output");
                if (!output.empty()) {
                    validate_output_part(output.front().at("content").at(0).as_object(),
                                         raw.at("response").at("output").array().front().at("content").array().front());
                }
                if (type == "response.incomplete") {
                    check(result.at("incomplete_details").at("reason") == "max_output_tokens", "incomplete reason");
                } else {
                    check(get(result, "incomplete_details").is_null(), "unexpected incomplete details");
                }
                done = true;
                return {};
            }
            if (sequence <= 2) {
                const auto& result = frame.at("response").as_object();
                check(get(result, "status") == "in_progress" && no_response_errors(result) &&
                          result.at("output").as_array().empty(),
                      "invalid response start");
                return {};
            }
            // The CLI requests one assistant message with a single text part and no tools.
            check(get(frame, "output_index") == 0, "invalid output index");
            if (type == "response.output_item.added" || type == "response.output_item.done") {
                const auto& item = frame.at("item").as_object();
                check(get(item, "type") == "message" && get(item, "role") == "assistant" &&
                          valid_response_id(item, "id") && no_response_errors(item) &&
                          (!frame.contains("item_id") || frame.at("item_id") == item.at("id")),
                      "unexpected output item");
                validate_message_fields(item, "item");
                const auto& parts = item.at("content").as_array();
                if (type == "response.output_item.added") {
                    item_id = field(item, "id");
                    check(get(item, "status") == "in_progress" && phase == Phase::empty && parts.empty(),
                          "invalid output start");
                    phase = Phase::message;
                } else {
                    check((get(item, "status") == "completed" || get(item, "status") == "incomplete") &&
                              phase == Phase::part_done && field(item, "id") == item_id && parts.size() == 1 &&
                              same_json_value(raw.at("item").at("content").array().front(), completed),
                          "inconsistent output item");
                    // Equivalent decimals can still differ in integer-only fields such as bytes.
                    validate_output_part(parts.front().as_object(), raw.at("item").at("content").array().front());
                    completed = raw.at("item");
                    phase = Phase::item_done;
                }
                return {};
            }
            check(!item_id.empty() && field(frame, "item_id") == item_id && get(frame, "content_index") == 0,
                  "invalid content identity");
            if (type == "response.content_part.added") {
                const auto& part = frame.at("part").as_object();
                check(phase == Phase::message && no_response_errors(part) && part.at("type") == "output_text" &&
                          part.at("text") == "",
                      "invalid content start");
                validate_output_part(part, raw.at("part"));
                phase = Phase::content;
            } else if (type == "response.output_text.delta") {
                check(phase == Phase::content, "unexpected text delta");
                return str(frame.at("delta"));
            } else if (type == "response.output_text.done") {
                check(phase == Phase::content && !text.empty() && str(get(frame, "text")) == text,
                      "inconsistent output text");
                phase = Phase::text_done;
            } else if (type == "response.content_part.done") {
                const auto& part = frame.at("part").as_object();
                check(phase == Phase::text_done && no_response_errors(part) && part.at("type") == "output_text" &&
                          str(part.at("text")) == text,
                      "inconsistent content part");
                validate_output_part(part, raw.at("part"));
                completed = raw.at("part");
                phase = Phase::part_done;
            } else {
                throw Error("unexpected response event");
            }
            return {};
        }
        void line(const S& data) {
            if (data.starts_with(':')) {
                return;
            }
            if (!data.empty()) {
                check(!done && data_line.empty(), "missing stream boundary or data after terminal");
                if (data.starts_with("event:")) {
                    check(responses && event.empty(), "unexpected stream event");
                    // SSE removes at most one ASCII space after the colon.
                    event = data.substr(data.starts_with("event: ") ? 7 : 6);
                    check(!event.empty(), "empty stream event");
                } else {
                    check(data.starts_with("data:"), "invalid stream field");
                    data_line = data.substr(data.starts_with("data: ") ? 6 : 5);
                    check(!data_line.empty(), "empty stream data");
                }
                return;
            }
            if (data_line.empty()) {
                check(event.empty(), "missing event data");
                return;
            }
            // Commit a single JSON event only after the SSE blank line.
            S payload;
            payload.swap(data_line);
            if (payload == "[DONE]") {
                check(!responses && finished, "premature stream terminal");
                done = true;
                return;
            }
            auto raw = engine::json::parse(payload);
            check(bool(raw), "invalid stream JSON");
            auto value = j::parse(payload, {}, {.numbers = j::number_precision::precise});
            const auto& frame = value.as_object();
            if (auto e = frame.if_contains("error"); e && !e->is_null()) {
                check(!responses && !frame.contains("choices") && !frame.contains("type") &&
                          !frame.contains("response") && !frame.contains("sequence_number"),
                      "unexpected stream error envelope");
                failed(*e, "stream failed");
                return;
            }
            auto delta = responses ? response(frame, *raw) : chat(frame);
            if (!delta.empty()) {
                write_chat_output(delta);
                text += delta;
            }
        }
        static size_t write(char* ptr, size_t a, size_t b, void* ctx) {
            auto& self = *static_cast<Stream*>(ctx);
            try {
                if (!self.status) {
                    curl_easy_getinfo(self.curl, CURLINFO_RESPONSE_CODE, &self.status);
                    if (self.status == 200) {
                        char* content = nullptr;
                        curl_easy_getinfo(self.curl, CURLINFO_CONTENT_TYPE, &content);
                        S mime = content ? content : "";
                        check(boost::beast::iequals(trim(mime.substr(0, mime.find(';'))), "text/event-stream"),
                              "expected text/event-stream");
                    }
                }
                if (self.status != 200) {
                    // Never interpret an HTTP error body as generated text.
                    if (self.pending.size() + a * b > 65536) {
                        return 0;
                    }
                    self.pending.append(ptr, a * b);
                    return a * b;
                }
                constexpr auto limit = engine::json::Limits{}.max_bytes;
                auto offset = self.pending.size();
                self.pending.append(ptr, a * b);
                size_t i;
                while ((i = self.pending.find('\n', offset)) != S::npos) {
                    offset = 0;
                    auto length = i && self.pending[i - 1] == '\r' ? i - 1 : i;
                    check(length <= limit, "stream line too long");
                    auto line = self.pending.substr(0, length);
                    check(!line.contains('\r'), "invalid stream line ending");
                    self.line(line);
                    self.pending.erase(0, i + 1);
                    if (!self.error.empty()) {
                        return 0;
                    }
                }
                // CR may be the first half of a split CRLF at the exact line limit.
                check(self.pending.size() <= limit || (self.pending.size() == limit + 1 && self.pending.back() == '\r'),
                      "stream line too long");
                return a * b;
            }
            catch (const Error& e) {
                self.error = e.what();
            }
            catch (...) {
                self.error = "invalid event stream";
            }
            return 0;
        }
    };
    void configure_endpoint() {
        opt.host = env("KERNSTRIDE_HOST", "127.0.0.1:11435");
        if (opt.host.starts_with("http://")) {
            opt.host.erase(0, 7);
        }
        check(std::regex_match(opt.host, std::regex(R"((localhost|127\.0\.0\.1):[0-9]{1,5})")), "host");
        opt.port = std::stoi(opt.host.substr(opt.host.find(':') + 1));
        check(opt.port > 0 && opt.port < 65536, "port");
        opt.admin = opt.home / ("control-" + std::to_string(opt.port) + ".sock");
    }
    std::optional<ControlSocket> lookup_server(const S& name) {
        const bool hub = engine::is_hub_model_id(name);
        check(valid_alias(name) || hub, "model");
        const auto managed = ControlSocket::current();
        const S url = "http://" + opt.host + "/v1/models" + (managed ? "/" + name : "");
        for (bool initial = true;; initial = false) {
            if (managed && !initial) {
                managed->verify();
            }
            Curl curl;
            if (managed && !opt.key.empty()) {
                curl.header("Authorization: Bearer " + opt.key);
            }
            S response;
            curl.collect_json(response);
            curl_easy_setopt(curl.p, CURLOPT_URL, url.c_str());
            curl_easy_setopt(curl.p, CURLOPT_PROXY, "");
            curl_easy_setopt(curl.p, CURLOPT_IPRESOLVE, CURL_IPRESOLVE_V4);
            curl_easy_setopt(curl.p, CURLOPT_TIMEOUT, 10L);
            const auto rc = curl_easy_perform(curl.p);
            long status = 0, os_error = 0;
            curl_easy_getinfo(curl.p, CURLINFO_OS_ERRNO, &os_error);
            curl_easy_getinfo(curl.p, CURLINFO_RESPONSE_CODE, &status);
            // A failed recheck after registration must never switch execution modes.
            if (initial && rc == CURLE_COULDNT_CONNECT && os_error == ECONNREFUSED) {
                return std::nullopt;
            }
            check(rc == CURLE_OK, curl_easy_strerror(rc));
            check(managed.has_value(), "No matching KernStride control socket");
            managed->verify();
            const auto http = "HTTP " + std::to_string(status);
            check(status == 200 || (status == 404 && initial && hub), http);
            check(bool(engine::json::parse(response)), "invalid model lookup");
            boost::system::error_code ec;
            auto value = j::parse(response, ec);
            check(!ec && value.is_object(), "invalid model lookup");
            const auto& model = value.as_object();
            if (status == 404) {
                auto error = model.if_contains("error");
                check(error && error->is_object() && get(error->as_object(), "code") == "model_not_found", http);
                ensure_cached(name);
                continue;
            }
            check(get(model, "object") == "model" && get(model, "id") == V(name) && get(model, "error").is_null(),
                  "invalid model lookup");
            check(!model.contains("endpoints"), "expected a language model");
            return managed;
        }
    }
    // Prepare the exact upload before lookup, which may register a cached Hub model.
    struct MediaUpload {
        S body;
        bool video = false;
    };
    MediaUpload prepare_upload(const S& name, const engine::cli::GenerationRequest& request) {
        if (request.parts.empty()) return {};
        bool video = false;
        A parts;
        size_t media_count = 0, encoded_bytes = 0;
        for (const auto& [arg, x] : request.parts) {
            if (arg == "--text") {
                parts.emplace_back(O{{"type", "input_text"}, {"text", x}});
                continue;
            }
            bool vid = arg == "--video";
            video |= vid;
            check(vid || arg == "--image", "argument");
            auto ext = P(x).extension().string();
            for (auto& c : ext) {
                c = static_cast<char>(tolower(static_cast<unsigned char>(c)));
            }
            static const std::map<S, S> types{{".jpg", "image/jpeg"},
                                              {".jpeg", "image/jpeg"},
                                              {".png", "image/png"},
                                              {".webp", "image/webp"},
                                              {".mov", "video/quicktime"},
                                              {".mp4", "video/mp4"}};
            check(++media_count <= MediaLimits::items, "too many media items", 413);
            auto type = types.find(ext);
            check(type != types.end() && type->second.starts_with(vid ? "video/" : "image/"), arg + " format");
            const auto& mime = type->second;
            check(fs::is_regular_file(x), arg + " file");
            std::ifstream input(x, std::ios::binary | std::ios::ate);
            const std::streamoff length = input.tellg();
            check(length > 0, arg + " file");
            // Base64 alone must leave space for the JSON envelope and data URL prefixes.
            check(length <= httpBodyLimit, "request body too large", 413);
            encoded_bytes += 4 * ((size_t(length) + 2) / 3);
            check(encoded_bytes < httpBodyLimit, "request body too large", 413);
            S raw(size_t(length), '\0');
            input.seekg(0);
            check(input.read(raw.data(), length) && input.peek() == std::char_traits<char>::eof() && !input.bad(),
                  arg + " file");
            check(Media::matches_signature(raw, mime, vid), arg + " signature");
            parts.emplace_back(
                O{{"type", vid ? "input_video" : "input_image"},
                  {vid ? "video_data" : "image_url", "data:" + mime + ";base64," + base64(std::move(raw), false)}});
        }
        A input{O{{"role", "user"}, {"content", std::move(parts)}}};
        auto body = serialize(O{{"model", name}, {"input", std::move(input)}, {"stream", true}});
        check(body.size() <= httpBodyLimit, "request body too large", 413);
        return {std::move(body), video};
    }

    void run_remote(const S& name, const engine::cli::GenerationRequest& request, const ControlSocket& socket,
                    MediaUpload upload) {
        const bool media = !request.parts.empty(), interactive = !request.single_turn;
        A messages;
        using engine::cli::ChatInterrupt;
        ChatInterrupt interrupt(interactive);
        do {
            S line = request.prompt;
            if (interactive) {
                if (!ChatInterrupt::read(line)) {
                    check(std::cin.eof() && !std::cin.bad(), "Chat input failed");
                    return;
                }
                if (line == "/exit" || line == "/quit" || line == "/bye") {
                    return;
                }
                if (line == "/reset") {
                    messages.clear();
                    continue;
                }
                if (line.empty()) {
                    continue;
                }
            }
            S body;
            if (media) {
                body = std::move(upload.body);
            } else {
                messages.emplace_back(O{{"role", "user"}, {"content", std::move(line)}});
                body = serialize(O{{"model", name}, {"messages", messages}, {"stream", true}});
                if (body.size() > httpBodyLimit) {
                    if (!interactive) throw Error("request body too large", 413);
                    messages.pop_back();
                    std::cerr << "request body too large\n";
                    continue;
                }
            }
            Curl curl;
            Stream stream{curl.p, media, name};
            curl_easy_setopt(curl.p, CURLOPT_IPRESOLVE, CURL_IPRESOLVE_V4);
            curl.header("Content-Type: application/json");
            curl.header("Expect:");
            if (!opt.key.empty()) {
                curl.header("Authorization: Bearer " + opt.key);
            }
            curl_easy_setopt(curl.p, CURLOPT_PROXY, "");
            curl_easy_setopt(curl.p, CURLOPT_POSTFIELDS, body.c_str());
            curl_easy_setopt(curl.p, CURLOPT_WRITEFUNCTION, Stream::write);
            curl_easy_setopt(curl.p, CURLOPT_WRITEDATA, &stream);
            if (interactive) {
                curl_easy_setopt(curl.p, CURLOPT_NOPROGRESS, 0L);
                curl_easy_setopt(
                    curl.p, CURLOPT_XFERINFOFUNCTION, +[](void*, curl_off_t, curl_off_t, curl_off_t, curl_off_t) {
                        return int(ChatInterrupt::requested());
                    });
            }
            socket.verify();
            try {
                curl.go("http://" + opt.host +
                        (media ? upload.video ? "/kernstride/v1/responses" : "/v1/responses" : "/v1/chat/completions"));
            }
            catch (const Error&) {
                if (stream.status >= 400 && curl.transfer_complete) {
                    stream.http_error();
                }
                if (!stream.error.empty()) {
                    throw Error(stream.error);
                }
                if (!interactive || !ChatInterrupt::requested()) {
                    throw;
                }
                messages.pop_back();
                std::cerr << "\nCancelled\n";
                continue;
            }
            check(stream.done && stream.pending.empty(), "incomplete stream");
            write_chat_output("\n");
            if (interactive) messages.emplace_back(O{{"role", "assistant"}, {"content", std::move(stream.text)}});
        }
        while (interactive);
    }
} // namespace

S sha(const S& s) {
    unsigned char b[32];
    CC_SHA256(s.data(), static_cast<CC_LONG>(s.size()), b);
    return hex(b);
}

S hash_file(const P& p) {
    std::ifstream f(p, std::ios::binary);
    std::vector<char> b(1024 * 1024);
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    while (f) {
        f.read(b.data(), static_cast<uint32_t>(b.size()));
        CC_SHA256_Update(&ctx, b.data(), static_cast<CC_LONG>(f.gcount()));
    }
    check(f.eof(), "file hash");
    unsigned char d[32];
    CC_SHA256_Final(d, &ctx);
    return hex(d);
}

void atomic(const P& p, const S& s, bool replace) {
    fs::create_directories(p.parent_path());
    const auto tmp = p.parent_path() / uid(".tmp-");
    const int fd = open(tmp.c_str(), O_WRONLY | O_EXCL | O_CREAT, 0600);
    check(fd >= 0, "file create");
    size_t i = 0;
    while (i < s.size()) {
        auto n = write(fd, s.data() + i, s.size() - i);
        if (n <= 0) {
            break;
        }
        i += n;
    }
    if (close(fd) || i < s.size() || renamex_np(tmp.c_str(), p.c_str(), replace ? 0 : RENAME_EXCL)) {
        unlink(tmp.c_str());
        throw Error("file write");
    }
}

bool has_registration(const S& name) {
    return (valid_alias(name) || engine::is_hub_model_id(name)) && fs::exists(fs::symlink_status(tag(name)));
}

O registered_model(const S& name) {
    if (!has_registration(name)) {
        throw Error("model", 404, "model_not_found");
    }
    return registration(tag(name));
}

O models() {
    O out;
    if (!fs::is_directory(opt.home)) {
        return out;
    }
    std::set<P> files;
    for (auto& f : fs::directory_iterator(opt.home)) {
        if (f.path().filename().string().starts_with("model-") && f.path().extension() == ".json") {
            files.insert(f.path());
        }
    }
    for (auto& p : files) {
        auto m = registration(p);
        const auto id = field(m, "id");
        out.emplace(id, std::move(m));
    }
    return out;
}
bool run_on_server(engine::cli::GenerationRequest& request) {
    const auto name = request.model.string();
    const bool hub = engine::is_hub_model_id(name);
    const bool path =
        fs::exists(request.model) || fs::is_symlink(request.model) || (!hub && request.model.has_parent_path());
    if (!path && !request.local_options) {
        configure_endpoint();
        auto upload = prepare_upload(name, request);
        if (auto socket = lookup_server(name)) {
            umask(077);
            run_remote(name, request, *socket, std::move(upload));
            return true;
        }
    }
    check(request.parts.empty(), "Image and video inputs require a running server and a model name");
    if (!path) {
        const auto record = tag(name);
        if (fs::exists(fs::symlink_status(record))) {
            auto entry = registration(record);
            check(entry.contains("manifest") && entry.at("manifest").is_object(),
                  "missing artifact identity, re-register model");
            const auto& manifest = entry.at("manifest").as_object();
            check(manifest.contains("files") && manifest.at("files").is_array() &&
                      !manifest.at("files").as_array().empty() && manifest.contains("draft") &&
                      manifest.at("draft").is_array(),
                  "invalid artifact identity");
            check(valid_registration(entry), "invalid model registration");
            request.model = field(entry, "path");
            check(request.model.is_absolute() && fs::exists(request.model), "registered checkpoint unavailable");
            check(checkpoint_path(request.model) == request.model, "registered checkpoint changed");
            auto files = inventory(request.model);
            check(seal(request.model, files, &manifest) == manifest, "artifact identity");
            check(matches_descriptor(entry, describe(request.model)) &&
                      files == inventory(request.model),
                  "model descriptor");
        } else {
            check(hub, "unknown model");
        }
    }
    return false;
}
int main_cli(int argc, char** argv) {
    S cmd = argv[1];
    std::vector<S> args(argv + 2, argv + argc);
    signal(SIGPIPE, SIG_IGN);
    umask(077);
    uint32_t size = 0;
    _NSGetExecutablePath(nullptr, &size);
    std::vector<char> exe(size);
    check(!_NSGetExecutablePath(exe.data(), &size), "executable");
    opt.exe = fs::canonical(exe.data());
    configure_endpoint();
    auto next = [&]() {
        check(!args.empty(), "argument");
        auto x = args.front();
        args.erase(args.begin());
        return x;
    };
#ifdef ENGINE_HAS_METAL_PROJECTION
    if (cmd == "pack-experts") {
        auto model = next();
        check(next() == "--output" && args.size() == 1 && !args.front().empty(), "pack-experts MODEL --output DIR");
        pack_experts(model, fs::absolute(next()));
        return 0;
    }
#endif
    if (cmd == "serve") {
        std::map<S, int*> limits{{"--compile-memory-mib", &opt.compile_mib},
                                 {"--expert-cache-mib", &opt.expert_mib},
                                 {"--prefill-rows", &opt.prefill_rows},
                                 {"--device-memory-mib", &opt.device_memory},
                                 {"--capture-round", &opt.capture_round},
                                 {"--sessions", &opt.sessions},
                                 {"--memory-mib", &opt.memory},
                                 {"--cache-ram-mib", &opt.ram},
                                 {"--cache-ssd-mib", &opt.disk},
                                 {"--feature-ram-mib", &opt.features},
                                 {"--feature-ssd-mib", &opt.visual_disk},
                                 {"--cache-global-mib", &opt.global},
                                 {"--cache-write-mib", &opt.write_mib},
                                 {"--verify-rows", &opt.rows}};
        bool rows = false;
        while (!args.empty()) {
            auto x = next();
            if (x == "--video") {
                opt.video = true;
            } else if (x == "--speech") {
                opt.speech = true;
            } else if (x == "--tts-model" || x == "--image-model") {
                const bool speech = x == "--tts-model";
                auto value = next();
                S id = speech ? "qwen3-tts" : "qwen-image-2.1";
                auto eq = value.find('=');
                if (eq != S::npos && eq < value.find('/')) {
                    id = value.substr(0, eq);
                    value.erase(0, eq + 1);
                }
                check(valid_media_id(id) && id != "apple-speech" && !value.empty(), "media id");
                check(opt.media_models
                          .emplace(id, std::make_pair(speech ? "Qwen3-TTS" : "Qwen-Image-2.1", checkpoint_path(value)))
                          .second,
                      "duplicate media id");
            } else if (x == "--kv-format") {
                opt.kv = next();
                check(opt.kv == "bf16" || opt.kv == "int8", "kv format");
            } else if (x == "--mtp" || x == "--dflash2") {
                check(opt.mode == "native", "draft mode");
                opt.mode = x.substr(2);
            } else if (x == "--warmup") {
                opt.warmup = true;
            } else if (x == "--warmup-all") {
                opt.warmup = true;
                if (!opt.compile_mib) {
                    opt.compile_mib = 256;
                }
            } else if (x == "--overlap") {
                opt.overlap = true;
            } else if (x == "--expert-pipeline") {
                opt.expert_pipeline = true;
            } else if (x == "--expert-pack-dir") {
                opt.expert_pack = fs::absolute(next());
            } else if (x == "--dispatch-log") {
                opt.plans = fs::absolute(next());
            } else if (x == "--capture-verification") {
                opt.capture = fs::absolute(next());
            } else if (x == "--cache-scope") {
                opt.scope = next();
            } else {
                check(limits.contains(x), "option");
                auto v = next();
                check(std::regex_match(v, std::regex("[0-9]+")), "budget");
                *limits.at(x) = std::stoi(v);
                rows |= x == "--verify-rows";
                if (x == "--prefill-rows") {
                    check(opt.prefill_rows >= 1 && opt.prefill_rows <= 2048, "prefill rows");
                }
                if (x == "--compile-memory-mib" || x == "--expert-cache-mib") {
                    check(*limits.at(x) > 0, "positive budget");
                }
            }
        }
        if (opt.compile_mib) {
            check(opt.compile_mib >= 64 && opt.compile_mib <= 4096, "compile memory");
            opt.warmup = true;
        }
        if (opt.expert_mib) {
            check(valid_expert_mib(opt.expert_mib), "expert cache");
        }
        check(opt.sessions >= 1 && opt.sessions <= max_language_sessions && opt.ram <= max_ram_mib &&
                  opt.disk <= opt.global && opt.global <= 1048576 && opt.write_mib <= 1048576 && opt.features <= 4096 &&
                  opt.visual_disk <= 1048576,
              "budget");
        check(!rows || (opt.mode == "dflash2" && (opt.rows == 4 || opt.rows == 8 || opt.rows == 16)), "verify rows");
        check(opt.capture.empty() || opt.kv == "bf16", "verification capture requires BF16 KV");
        check(opt.capture_round > 0 && (opt.capture.empty() || opt.mode != "native"), "verification capture");
        check(opt.expert_mib || (!opt.expert_pipeline && opt.expert_pack.empty()), "expert cache required");
        for (const auto& dir : {opt.capture, opt.plans, opt.expert_pack}) {
            if (!dir.empty()) {
                fs::create_directories(dir);
                struct stat st{};
                check(!lstat(dir.c_str(), &st) && S_ISDIR(st.st_mode) && st.st_uid == getuid() && !(st.st_mode & 077),
                      dir == opt.expert_pack ? "private expert pack directory"
                      : dir == opt.plans     ? "private plan directory"
                                             : "private capture directory");
            }
        }
        return serve();
    }
    // Validate the full command before touching the registry or sending a control request.
    if (cmd == "rm" || cmd == "show" || cmd == "load" || cmd == "stop" || cmd == "pull") {
        check(args.size() == 1 && !args.front().empty(), "argument");
    }
    if (cmd == "clear-cache" || cmd == "ls" || cmd == "list") {
        check(args.empty(), "argument");
    }
    if (cmd == "create") {
        check(args.size() == 1 || (args.size() == 3 && args[1] == "-f"), "argument");
    }
    if (cmd == "ps" && !args.empty()) {
        check(args.size() == 1 && args.front() == "--json", "argument");
    }
    if (cmd == "ps" && args == std::vector<S>{"--json"}) {
        const auto report = control("runtime");
        validate_runtime(report.as_object());
        std::cout << serialize(report) << "\n";
        return 0;
    }
    if (cmd == "launch") {
        check(next() == "codex", "client");
        S model;
        bool config = false;
        while (!args.empty()) {
            auto x = next();
            if (x == "--") {
                break;
            }
            if (x == "--model") {
                check(model.empty(), "argument");
                model = next();
                check(!model.empty() && !model.starts_with('-'), "argument");
            } else if (x == "--config") {
                check(!config, "argument");
                config = true;
            } else {
                throw Error("argument");
            }
        }
        launch(model, config, args);
    } else if (cmd == "clear-cache") {
        control("clear");
    } else if (cmd == "create") {
        auto name = next();
        P file = "Modelfile";
        if (!args.empty()) {
            check(next() == "-f", "argument");
            file = next();
        }
        std::ifstream input(file);
        check(input.is_open(), "Modelfile");
        S line, source;
        int context = 65536;
        bool has_context = false;
        while (std::getline(input, line)) {
            check(!line.contains('\0'), "Modelfile");
            std::istringstream row(line);
            S key, extra;
            if (!(row >> key) || key.starts_with('#')) {
                continue;
            }
            for (auto& c : key) {
                c = static_cast<char>(toupper(static_cast<unsigned char>(c)));
            }
            if (key == "FROM") {
                check(source.empty(), "duplicate FROM");
                row >> std::ws;
                check(row.peek() != '#', "FROM");
                auto quote = row.peek() == '\'' ? '\'' : '"';
                check((row >> std::quoted(source, quote)) && !source.empty(), "FROM");
            } else if (key == "PARAMETER") {
                S arg, value;
                check((row >> arg >> value) && arg == "num_ctx", "num_ctx");
                check(!has_context, "duplicate num_ctx");
                const auto end = value.data() + value.size();
                auto [ptr, ec] = std::from_chars(value.data(), end, context);
                check(ec == std::errc{} && ptr == end && context >= 1 && context <= 131072, "num_ctx");
                has_context = true;
            } else {
                throw Error("Modelfile");
            }
            check(static_cast<bool>(row) && (!(row >> extra) || extra.starts_with('#')), "Modelfile");
        }
        check(input.eof() && !input.bad(), "Modelfile");
        check(!source.empty(), "FROM");
        if (source.starts_with("~/")) {
            const auto home = env("HOME");
            check(!home.empty(), "HOME");
            source = home + source.substr(1);
        }
        auto candidate = fs::absolute(file).parent_path() / source;
        if (engine::is_hub_model_id(source) && !fs::exists(candidate) && !fs::is_symlink(candidate)) {
            auto snapshot = engine::resolve_cached_repository(source);
            if (!snapshot) {
                throw Error(snapshot.error().message);
            }
            candidate = *snapshot;
        }
        reg(name, candidate, context);
    } else if (cmd == "pull") {
        pull(next());
    } else if (cmd == "rm") {
        const auto name = next();
        const auto record = tag(name);
        check(has_registration(name), "model");
        RegistrationLock lock(name, RegistrationLock::Mode::exclusive);
        check(fs::is_regular_file(fs::symlink_status(record)), "registration file");
        check(unlink(record.c_str()) == 0, "model");
    } else if (cmd == "stop") {
        control("stop", next());
    } else if (cmd == "load") {
        auto name = next();
        ensure_cached(name);
        control("load", name);
    } else {
        O all;
        if (cmd == "show") {
            auto name = next();
            all.emplace(name, registered_model(name));
        } else if (cmd == "ps") {
            auto status = control("ps");
            check(status.is_object(), "invalid model status");
            all = std::move(status.as_object());
        } else {
            all = models();
        }
        // Validate the entire selection before publishing even the first column.
        for (const auto& [key, entry] : all) {
            if (cmd == "ps") {
                check(entry.is_object(), "invalid model status");
                validate_slot(key, entry.as_object());
            }
            validate_display(entry.as_object(), cmd);
        }
        for (auto& [k, v] : all) {
            auto& entry = v.as_object();
            std::cout << field(entry, "id") << '\t'
                      << (v.at("bits").is_string() ? str(v.at("bits")) : serialize(v.at("bits"))) << '\t'
                      << v.at("context") << '\t' << display_path(v.at("path"));
            if (cmd == "show") {
                std::cout << "\tvisual=" << std::boolalpha << visual(entry) << "\tdescriptor=" << v.at("descriptor");
            } else if (cmd == "ps") {
                auto& idle = v.at("idle_unload_seconds");
                std::cout << "\tslot=" << k << "\treserved_bytes=" << v.at("reserved_bytes")
                          << "\tdevice_bytes=" << v.at("device_bytes")
                          << "\tidle_unload_seconds=" << (idle.is_null() ? "busy" : serialize(idle));
            }
            std::cout << '\n';
        }
    }
    return 0;
}
} // namespace ks
