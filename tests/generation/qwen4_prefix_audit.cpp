/** @file @brief Audit fixed prefixes and speculative verification on the native Qwen4 Metal graph. */
#include "model_lock.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <array>
#include <charconv>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include "qwen4_audit_checks.hpp"
#include <optional>
#include <print>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include "kernstride/qwen4_model.hpp"
#include "kernstride/qwen_tokenizer.hpp"
#include "kernstride/text_decoder.hpp"
#include "qwen/qwen4_graph.hpp"
#include "../../src/runtime/verification_trace.hpp"

namespace {
using namespace engine;
constexpr uint32_t capacity = 131072;
constexpr uint32_t vocabulary = 248320;

template <class T>
T take(Result<T> result) {
    if (!result) {
        fail_owned(std::move(result).error());
    }
    if constexpr (!std::is_void_v<T>) {
        return std::move(*result);
    }
}

struct Sequence {
    std::string id;
    std::vector<uint32_t> tokens;
    size_t prompt_size = 0;
    bool fixed_mtp = false;
    std::vector<uint32_t> serial;
};

Sequence read_sequence(const std::filesystem::path& file, size_t free_limit) {
    Sequence sequence;
    sequence.id = file.stem().string();
    std::ifstream input(file);
    std::string size, flag;
    require(bool(input >> size >> flag) && (flag == "0" || flag == "1"),
            ErrorCode::invalid_argument, "Invalid Qwen4 audit header");
    sequence.prompt_size = audit::decimal(size);
    sequence.fixed_mtp = flag == "1";
    sequence.tokens = audit::token_ids(input, capacity);
    require(sequence.prompt_size && sequence.prompt_size < sequence.tokens.size() &&
                sequence.prompt_size + free_limit <= capacity,
            ErrorCode::invalid_argument, "Qwen4 audit token IDs or sequence lengths");
    return sequence;
}

Qwen4Session open_session(const std::filesystem::path& model, bool mtp, uint32_t window) {
    auto session = take(Qwen4Session::create(
        model, window, {}, mtp, gpu::detail::create_qwen4_graph()));
    require(session.uses_metal_graph() && session.uses_affine_weights() && session.supports_verification() == mtp,
            ErrorCode::unsupported, "Qwen4 audit requires the Qwen4 affine Metal graph");
    return session;
}

void print_ids(std::string_view id, std::string_view kind, std::span<const uint32_t> tokens) {
    std::print("{} {}", id, kind);
    for (const auto token : tokens) {
        std::print(" {}", token);
    }
    std::println();
    std::fflush(stdout);
}

uint32_t start(Qwen4Session& session, const Sequence& sequence) {
    take(session.reset());
    if (session.supports_prefill_tail(sequence.prompt_size)) {
        return take(session.consume_prefill_tail(std::span(sequence.tokens).first(sequence.prompt_size), false)).selected;
    }
    const auto prefix = std::span(sequence.tokens).first(sequence.prompt_size - 1);
    if (!prefix.empty()) {
        require(take(session.consume_prefix(prefix)) == prefix.size(), ErrorCode::numerical,
                "Qwen4 audit prefill position mismatch");
    }
    return take(session.consume_selected(sequence.tokens[sequence.prompt_size - 1], true)).token;
}

std::vector<uint32_t> fixed_serial(Qwen4Session& session, const Sequence& sequence) {
    const auto continuation = std::span(sequence.tokens).subspan(sequence.prompt_size);
    std::vector choices{start(session, sequence)};
    choices.reserve(continuation.size());
    for (const auto token : continuation.first(continuation.size() - 1)) {
        choices.push_back(take(session.consume_selected(token, true)).token);
    }
    return choices;
}

std::vector<uint32_t> fixed_mtp(Qwen4Session& session, const Sequence& sequence, std::span<const uint32_t> eog) {
    const auto continuation = std::span(sequence.tokens).subspan(sequence.prompt_size);
    std::vector choices{start(session, sequence)};
    while (choices.size() < continuation.size()) {
        const auto offset = choices.size();
        const auto token = continuation[offset - 1];
        // Verify ahead only while the known serial trajectory follows the fixed input.
        auto end = offset;
        while (end + 1 < continuation.size() && sequence.serial[end] == continuation[end] &&
               !std::ranges::contains(eog, sequence.serial[end])) {
            ++end;
        }
        if (end == offset) {
            // Treat the serial prediction as EOG so verification commits just this position.
            const std::array stop{sequence.serial[offset]};
            const auto pair = take(session.verify_next(token, stop, false));
            require(!pair.second, ErrorCode::numerical, "Qwen4 fixed audit committed a different input");
            choices.push_back(pair.first.selected);
            continue;
        }
        const auto batch = take(session.verify_adaptive(token, eog, end - offset + 1));
        require(!batch.steps.empty(), ErrorCode::numerical, "Empty Qwen4 audit verification batch");
        for (const auto& step : batch.steps) {
            choices.push_back(step.selected);
        }
        if (!std::ranges::equal(std::span(choices).subspan(offset),
                                std::span(sequence.serial).subspan(offset, choices.size() - offset))) {
            break;
        }
    }
    return choices;
}

std::vector<uint32_t> free_generation(Qwen4Session& session, const Sequence& sequence, size_t limit,
                                      std::span<const uint32_t> eog, bool mtp) {
    std::vector<uint32_t> output;
    const auto first = start(session, sequence);
    if (std::ranges::contains(eog, first)) {
        return output;
    }
    output.push_back(first);
    while (output.size() < limit) {
        const auto remaining = limit - output.size();
        if (mtp && remaining >= 2) {
            const auto batch = take(session.verify_adaptive(output.back(), eog, remaining));
            require(!batch.steps.empty(), ErrorCode::numerical, "Empty Qwen4 audit verification batch");
            for (const auto& step : batch.steps) {
                if (std::ranges::contains(eog, step.selected)) {
                    return output;
                }
                output.push_back(step.selected);
            }
        } else {
            const auto choice = take(session.consume_selected(output.back(), true)).token;
            if (std::ranges::contains(eog, choice)) {
                return output;
            }
            output.push_back(choice);
        }
    }
    return output;
}
// Compare logical committed rows only. Inactive recurrent banks and speculative
// tape slots may contain rejected rows. The capture graph folds delayed updates
// into private shadows before the next dispatch consumes them.
using Fingerprints = std::map<std::string, std::string>;
Fingerprints
committed_state(Qwen4Session& session, const runtime::VerificationTrace& trace, audit::DraftRings* rings = nullptr) {
    Fingerprints result;
    const auto cursor = session.prefill_position();
    std::map<std::string, std::vector<std::byte>> banks;
    take(session.trace_state(cursor, [&](std::string_view key, std::span<const std::byte> bytes) {
        std::string name(key);
        if (name.ends_with("GDN active bank")) {
            banks[name] = std::vector<std::byte>(bytes.begin(), bytes.end());
            return;
        }
        if (auto i = trace.shadow.find(name); i != trace.shadow.end()) {
            if (name.ends_with("GDN recurrent state")) {
                return;
            }
            bytes = i->second;
        }
        if (rings && name.starts_with("DFlash2 BF16 ")) {
            rings->observe(name, bytes, cursor - trace.accepted.size(), cursor);
        }
        if (name.ends_with("QSA index cache") || name.ends_with("QSA index keys") || name.ends_with("QSA key cache") ||
            name.ends_with("QSA value cache") || name.ends_with("GDN recurrent state") ||
            name.ends_with("GDN convolution history") || name.ends_with("PLE ring") ||
            name.starts_with("DFlash2 BF16 ") || name == "MTP previous residual") {
            result.emplace(name, take(validation::content_sha256(bytes)));
        }
    }));
    for (const auto& [name, bytes] : trace.shadow) {
        if (!name.ends_with("GDN recurrent state")) {
            continue;
        }
        auto flags = name.substr(0, name.size() - std::string_view("GDN recurrent state").size()) + "GDN active bank";
        const auto& active = banks.at(flags);
        constexpr size_t head = 128 * 128 * 4;
        require(active.size() == 32 * 4 && bytes.size() == 64 * head, ErrorCode::numerical, "GDN bank extent");
        std::vector<std::byte> logical(32 * head);
        for (size_t i = 0; i < 32; ++i) {
            uint32_t bank;
            std::memcpy(&bank, active.data() + i * 4, 4);
            require(bank < 2, ErrorCode::numerical, "Invalid GDN bank");
            std::memcpy(logical.data() + i * head, bytes.data() + (32 * bank + i) * head, head);
        }
        result.emplace(name, take(validation::content_sha256(logical)));
    }
    return result;
}

runtime::VerificationTrace verified_round(Qwen4Session& session, uint32_t token, uint32_t budget, uint32_t width) {
    runtime::VerificationTrace trace;
    trace.tokens.push_back(token);
    runtime::VerificationTrace::Scope capture(&trace);
    auto batch = take(session.verify_adaptive(token, {}, budget, false, width));
    trace.validate(token, budget, {});
    require(batch.valid_rows == trace.tokens.size() && batch.steps.size() == trace.accepted.size() &&
                batch.next_position == session.prefill_position(),
            ErrorCode::numerical,
            "Verification trace mismatch");
    for (size_t i = 0; i < batch.steps.size(); ++i) {
        auto* first = trace.logits.data() + trace.accepted[i] * vocabulary;
        const auto& step = batch.steps[i];
        require(step.logits.size() == vocabulary && !std::memcmp(step.logits.data(), first, vocabulary * 4) &&
                    step.selected == std::max_element(first, first + vocabulary) - first,
                ErrorCode::numerical,
                "Committed row mismatch");
    }
    return trace;
}

void compare_round(const runtime::VerificationTrace& a, const runtime::VerificationTrace& b) {
    require(a.tokens == b.tokens && a.parents == b.parents && a.accepted == b.accepted &&
                a.logits.size() == b.logits.size() &&
                !std::memcmp(a.logits.data(), b.logits.data(), a.logits.size() * 4),
            ErrorCode::numerical,
            "Restored draft tree or verification logits changed");
}

// Replay the native export even past a greedy fork. Each anchor starts from
// the teacher's prefix, so a different accepted path cannot change later rows.
void visual_fixed(const std::filesystem::path& model, const std::filesystem::path& dir, uint32_t width) {
    require(::setenv("KS_VISION_AUDIT", "1", 1) == 0 && ::setenv("KS_WORKER_CAPTURE", "1", 1) == 0,
            ErrorCode::io,
            "Enable verification trace");
    auto meta = take(read_json_file(dir / "manifest.json"));
    auto length = meta.at("input").u64();
    const auto& ids = meta.at("tokens").array();
    require(length > 1 && length <= 8160 && !ids.empty() && ids.size() <= 32 && meta.at("run").string() == "export",
            ErrorCode::invalid_argument,
            "Invalid visual capture");
    auto read = [&](std::string file, auto& values) {
        std::ifstream in(dir / file, std::ios::binary);
        require(bool(in.read(reinterpret_cast<char*>(values.data()), values.size() * sizeof(values.front()))) &&
                    in.peek() == EOF,
                ErrorCode::io,
                "Visual capture extent");
    };
    std::vector<uint32_t> history(length);
    read("prompt.u32", history);
    std::vector<Qwen4VisualSpan> spans;
    for (const auto& row : meta.at("grid").array()) {
        const auto& grid = row.array();
        require(grid.size() == 3, ErrorCode::invalid_argument, "Visual grid");
        auto start = grid[0].u64(), h = grid[1].u64(), w = grid[2].u64();
        require(start < length && h && w && h <= 1024 && w <= 1024 && h * w <= 1024 && start + h * w < length,
                ErrorCode::invalid_argument,
                "Visual extent");
        std::vector<float> features(h * w * 2048);
        read(std::to_string(spans.size()) + ".f32", features);
        spans.push_back({uint32_t(start), uint32_t(h), uint32_t(w), std::move(features)});
    }
    require(!spans.empty(), ErrorCode::invalid_argument, "No visual inputs");
    const auto& config = meta.at("config").string();
    const bool int8 = config.starts_with("mode=native kv=int8 ");
    require(int8 || config.starts_with("mode=native kv=bf16 "), ErrorCode::invalid_argument, "Wrong KV format");
    auto open = [&](bool verify) {
        return take(Qwen4Session::create(
            model,
            8192,
            {},
            verify && width == 2,
            gpu::detail::create_qwen4_graph(verify && width != 2 ? model / "dflash2" : std::filesystem::path{},
                                            int8 ? Qwen4KvFormat::int8 : Qwen4KvFormat::bf16)));
    };
    std::vector<float> rows(ids.size() * vocabulary);
    read("output.f32", rows);
    for (size_t i = 0; i + 1 < ids.size(); ++i) {
        require(ids[i].u64() < vocabulary, ErrorCode::invalid_argument, "Teacher ID");
        history.push_back(uint32_t(ids[i].u64()));
    }
    // Older single-turn exports used one contiguous P-1 prefix.
    std::vector<size_t> ends;
    if (meta.object().contains("prefill_ends")) {
        for (const auto& value : meta.at("prefill_ends").array()) {
            auto end = value.u64();
            require(end > (ends.empty() ? 0 : ends.back()) && end < length,
                    ErrorCode::invalid_argument, "Invalid prefill boundary");
            ends.push_back(end);
        }
        require(!ends.empty() && ends.back() == length - 1, ErrorCode::invalid_argument, "Incomplete prefill");
    } else {
        ends.push_back(length - 1);
    }
    auto prepare = [&](Qwen4Session& session) {
        take(session.set_visual_inputs(spans));
        size_t start = 0;
        for (auto end : ends) {
            require(take(session.consume_prefix(std::span(history).subspan(start, end - start))) == end,
                    ErrorCode::numerical, "Visual prefill cursor");
            start = end;
        }
    };
    // Reject stale features, weights or execution settings before comparing widths.
    {
        auto native = open(false);
        prepare(native);
        for (size_t i = 0; i < ids.size(); ++i) {
            auto row = take(native.consume(history[length - 1 + i], true)).logits;
            require(row.size() == vocabulary && std::ranges::all_of(row, [](float x) { return std::isfinite(x); }) &&
                        size_t(std::ranges::max_element(row) - row.begin()) == ids[i].u64() &&
                        !std::memcmp(row.data(), rows.data() + i * vocabulary, vocabulary * sizeof(float)),
                    ErrorCode::numerical,
                    "Native teacher mismatch");
        }
    }
    auto session = open(true);
    prepare(session);
    auto initial = take(session.checkpoint());
    double peak = 0, squared = 0;
    size_t matches = 0, bits = 0;
    for (size_t i = 0; i < ids.size(); ++i) {
        if (i) {
            take(session.reset());
            take(session.restore(std::span(history).first(length - 1), initial));
            for (size_t j = 0; j < i; ++j) {
                take(session.consume(history[length - 1 + j], false));
            }
        }
        auto anchor = history[length - 1 + i];
        auto row =
            i ? verified_round(session, anchor, width, width).logits : take(session.consume(anchor, true)).logits;
        require(row.size() >= vocabulary, ErrorCode::numerical, "Missing anchor");
        matches += size_t(std::max_element(row.begin(), row.begin() + vocabulary) - row.begin()) == ids[i].u64();
        for (size_t j = 0; j < vocabulary; ++j) {
            float ref = rows[i * vocabulary + j];
            require(std::isfinite(row[j]), ErrorCode::numerical, "Nonfinite fixed logits");
            bits += !std::memcmp(&row[j], &ref, sizeof(float));
            const double diff = double(row[j]) - ref;
            peak = std::max(peak, std::abs(diff));
            squared += diff * diff;
        }
    }
    std::println("width={} fixed rows={} bits={}/{} top1={} max_abs={} rmse={}",
                 width,
                 ids.size(),
                 bits,
                 rows.size(),
                 matches,
                 peak,
                 std::sqrt(squared / rows.size()));
    require(matches == ids.size(), ErrorCode::numerical, "Fixed visual top1 fork");
}

void visual_state(const std::filesystem::path& model, uint32_t width) {
    require(::setenv("KS_VISION_AUDIT", "1", 1) == 0 && ::setenv("KS_WORKER_CAPTURE", "1", 1) == 0,
            ErrorCode::io,
            "Enable visual state audit");
    const bool mtp = width == 2;
    auto session = take(Qwen4Session::create(
        model,
        4096,
        {},
        mtp,
        gpu::detail::create_qwen4_graph(mtp ? std::filesystem::path{} : model / "dflash2", Qwen4KvFormat::bf16)));
    Qwen4VisualSpan span{5, 2, 3, std::vector<float>(6 * 2048)};
    for (size_t i = 0; i < span.features.size(); ++i) {
        span.features[i] = float(int(i % 257) - 128) / 1024;
    }
    // A chat template normally appends text. Exercise held-back visual
    // rows directly so that the head can also fall inside a grid.
    for (uint32_t cursor : {5u, 8u, 11u}) {
        const auto safe = cursor == 8 ? span.start : cursor;
        std::vector<uint32_t> prompt(cursor + 1, 123);
        auto replay = [&](bool restore) {
            take(session.reset());
            take(session.set_visual_inputs({span}));
            const auto prefix = std::span(prompt).first(safe);
            take(session.consume_prefix(prefix));
            if (restore) {
                auto saved = take(session.checkpoint());
                take(session.reset());
                take(session.restore(prefix, saved));
                take(session.set_visual_inputs({span}));
            }
            if (safe < cursor) {
                take(session.consume_prefix(std::span(prompt).subspan(safe, cursor - safe)));
                require(!session.checkpoint(), ErrorCode::numerical, "published interior visual state");
            }
            const auto result = take(session.consume(prompt.back(), true));
            require(result.next_position == prompt.size() && result.logits.size() == vocabulary,
                    ErrorCode::numerical,
                    "held-back visual head");
            return result.logits;
        };
        const auto cold = replay(false), warm = replay(true);
        require(!std::memcmp(cold.data(), warm.data(), cold.size() * sizeof(float)),
                ErrorCode::numerical,
                "visual head replay");
    }
    take(session.reset());
    take(session.set_visual_inputs({span}));
    const bool wrap = !mtp && std::getenv("KS_VISUAL_WRAP");
    std::vector<uint32_t> history(wrap ? 2046 : 32);
    for (uint32_t i = 0; i < history.size(); ++i) {
        history[i] = 100 + i % 7;
    }
    take(session.consume_prefix(history));
    uint32_t token = 123;
    auto state = take(session.checkpoint());
    auto reject_restore = [&] {
        auto bad = session.restore(history, state);
        require(!bad && !session.prefill_position(), ErrorCode::numerical, "invalid visual checkpoint accepted");
    };
    take(session.reset());
    auto& data = state.back().data;
    std::string_view plan(reinterpret_cast<const char*>(data.data()), data.size());
    const auto original = data;
    auto mutate = [&](size_t at, size_t length, std::string replacement) {
        auto text = std::string(plan).replace(at, length, replacement);
        data.resize(text.size());
        std::memcpy(data.data(), text.data(), text.size());
        reject_restore();
        data = original;
        plan = {reinterpret_cast<const char*>(data.data()), data.size()};
    };
    auto digest = plan.find('"');
    require(digest != plan.npos && plan.contains("-3"), ErrorCode::numerical, "visual plan");
    mutate(digest + 1, 1, "z");
    mutate(plan.find("-3"), 2, "-3.00000000000000001");
    for (auto marker : {"-3", "2,3,"}) {
        auto at = plan.find(marker);
        require(at != plan.npos, ErrorCode::numerical, "missing visual manifest field");
        if (plan[at] == '-') {
            ++at;
        }
        data[at] ^= std::byte{1};
        reject_restore();
        data[at] ^= std::byte{1};
    }
    if (!mtp) {
        auto draft = std::ranges::find_if(state, [](auto& b) { return b.name.starts_with("DFlash2 BF16 "); });
        require(draft != state.end(), ErrorCode::numerical, "missing draft block");
        draft->name += "!";
        reject_restore();
        draft->name.pop_back();
    }
    take(session.restore(history, state));
    struct Round {
        runtime::VerificationTrace tree;
        Fingerprints expected;
    };
    std::vector<Round> rounds;
    audit::DraftRings rings;
    committed_state(session, {}, &rings);
    size_t rejected = 0;
    for (unsigned round = 0; round < 8; ++round) {
        auto tree = verified_round(session, token, width, width);
        auto expected = committed_state(session, tree, &rings);
        for (unsigned layer = 0; layer < 40; ++layer) {
            const auto prefix = "blk." + std::to_string(layer) + ".";
            require(expected.contains(prefix + (layer % 4 == 3 ? "QSA key cache" : "GDN recurrent state")) &&
                        expected.contains(prefix + (layer % 4 == 3 ? "QSA value cache" : "GDN convolution history")),
                    ErrorCode::numerical,
                    "Missing visual layer state");
        }
        require(expected.contains("blk.1.PLE ring") &&
                    (mtp ? expected.contains("MTP previous residual") : rings.data.size() == 10),
                ErrorCode::numerical,
                "Missing logical state");
        if (wrap && round == 3) {
            // Raw recurrent banks still have a pending tree tape. Compare
            // physical state here and the materialized result on the next round.
            auto physical = committed_state(session, {});
            auto checkpoint = take(session.checkpoint());
            auto prefix = history;
            auto append = [&](const auto& step) {
                for (auto index : step.accepted) {
                    prefix.push_back(step.tokens[index]);
                }
            };
            for (auto& prior : rounds) {
                append(prior.tree);
            }
            append(tree);
            require(prefix.size() > 2048, ErrorCode::numerical, "Draft ring did not wrap");
            take(session.reset());
            take(session.restore(prefix, checkpoint));
            require(committed_state(session, {}) == physical, ErrorCode::numerical, "Wrapped draft restore");
        }
        rejected += tree.accepted.size() < tree.tokens.size();
        auto last = tree.logits.data() + tree.accepted.back() * vocabulary;
        token = uint32_t(std::max_element(last, last + vocabulary) - last);
        tree.shadow.clear();
        rounds.push_back({std::move(tree), std::move(expected)});
    }
    std::vector<std::vector<float>> tail;
    for (unsigned i = 0; i < 2; ++i) {
        tail.push_back(take(session.consume(token, true)).logits);
        require(tail.back().size() == vocabulary &&
                    std::ranges::all_of(tail.back(), [](float x) { return std::isfinite(x); }),
                ErrorCode::numerical,
                "Invalid rejection suffix logits");
        token = uint32_t(std::ranges::max_element(tail.back()) - tail.back().begin());
    }
    take(session.reset());
    take(session.restore(history, state));
    // Check the selected tree before comparing against forced scalar history.
    for (auto& [tree, expected] : rounds) {
        auto replay = verified_round(session, tree.tokens.front(), width, width);
        compare_round(tree, replay);
        require(committed_state(session, replay) == expected, ErrorCode::numerical, "Restored visual state changed");
    }
    take(session.reset());
    take(session.restore(history, state));
    for (auto& [tree, expected] : rounds) {
        for (auto row : tree.accepted) {
            auto actual = take(session.consume(tree.tokens[row], true));
            const auto* reference = tree.logits.data() + row * vocabulary;
            require(actual.logits.size() == vocabulary && !std::memcmp(reference, actual.logits.data(), vocabulary * 4),
                    ErrorCode::numerical,
                    "Fixed visual history logits mismatch at " + std::to_string(history.size()));
            history.push_back(tree.tokens[row]);
            token = uint32_t(std::max_element(reference, reference + vocabulary) - reference);
        }
        const auto scalar = committed_state(session, {});
        require(scalar.size() == expected.size(), ErrorCode::numerical, "Visual state inventory mismatch");
        for (auto& [name, digest] : expected) {
            require(scalar.contains(name), ErrorCode::numerical, "Missing visual state: " + name);
            require(scalar.at(name) == digest,
                    ErrorCode::numerical,
                    "Visual state differs: " + name + " at " + std::to_string(history.size()));
        }
    }
    for (auto& logits : tail) {
        auto actual = take(session.consume(token, true)).logits;
        require(actual.size() == vocabulary && logits.size() == vocabulary &&
                    !std::memcmp(actual.data(), logits.data(), vocabulary * 4),
                ErrorCode::numerical,
                "Two-step rejection suffix differs");
        token = uint32_t(std::ranges::max_element(logits) - logits.begin());
    }
    require(rejected, ErrorCode::numerical, "Missing visual rejection");

    // Reproduce the last two physical KV slots independently of a 128K
    // prefill. Even a full-width DFlash request cannot pad past capacity.
    take(session.reset());
    take(session.set_visual_inputs({span}));
    std::vector<uint32_t> edge(4094, 123);
    take(session.consume_prefix(edge));
    auto checkpoint = take(session.checkpoint());
    auto batch = take(session.verify_adaptive(token, {}, 2, false, width));
    require(batch.physical_rows == 2 && batch.valid_rows == 2 && !batch.steps.empty() &&
                batch.next_position == edge.size() + batch.steps.size() && batch.next_position <= 4096,
            ErrorCode::numerical, "Visual tail verification extent");
    take(session.reset());
    take(session.restore(edge, checkpoint));
    for (const auto& step : batch.steps) {
        auto scalar = take(session.consume(token, true));
        require(step.logits.size() == vocabulary && scalar.logits.size() == vocabulary &&
                    !std::memcmp(step.logits.data(), scalar.logits.data(), vocabulary * sizeof(float)),
                ErrorCode::numerical, "Visual tail logits");
        token = step.selected;
    }
    require(!session.verify_adaptive(token, {}, 2, false, width) && session.prefill_position() == batch.next_position,
            ErrorCode::numerical, "Visual tail allowed an extra verification");
    std::println("visual width={} fixed history={} rejected rounds={} backbone, draft and restore bitwise OK",
                 width,
                 history.size(),
                 rejected);
}

// Compare complete, finite FP32 distributions across a destructive reset, not just top-1.
// Identical teacher-forced tokens also probe the state carried into the next step.
void checkpoint_audit(const std::filesystem::path& model, std::string_view mode, uint32_t end) {
    require(mode == "native" || mode == "mtp" || mode == "dflash2", ErrorCode::invalid_argument, "audit mode");
    require(::setenv("KS_VISION_AUDIT", "1", 1) == 0, ErrorCode::io, "Enable verification logits");
    auto session = take(Qwen4Session::create(model, capacity, {}, mode == "mtp",
        gpu::detail::create_qwen4_graph(mode == "dflash2" ? model / "dflash2" : std::filesystem::path{})));
    std::vector<uint32_t> history(end);
    for (uint32_t i = 0; i < end; ++i) history[i] = 100 + (i * 7919u + i / 7) % 20000;
    uint32_t cursor = 0;
    for (auto boundary : {1024u, 4096u, 16384u, 65536u, capacity}) {
        if (boundary > end) break;
        const uint32_t saved = boundary - 2;
        const auto prefix = std::span(history).first(saved);
        require(take(session.consume_prefix(prefix.subspan(cursor))) == saved, ErrorCode::numerical, "prefix cursor");
        auto state = take(session.checkpoint());
        const auto first = take(session.consume(history[saved], true));
        const auto last = take(session.consume(history[saved + 1], true));
        take(session.reset());
        if (boundary == 1024) {
            // A larger image with a valid position but an incompatible device layout
            // must not disturb the shorter live prefix or its next distribution.
            auto replay = [&](bool reject) {
                take(session.reset());
                take(session.consume_prefix(prefix.first(saved - 1)));
                if (reject) {
                    state.front().name += "!";
                    auto result = session.restore(prefix, state);
                    state.front().name.pop_back();
                    require(!result && result.error().code == ErrorCode::invalid_format &&
                            session.prefill_position() == saved - 1, ErrorCode::numerical, "lost live cursor");
                }
                return take(session.consume(prefix.back(), true)).logits;
            };
            const auto baseline = replay(false);
            const auto recovered = replay(true);
            require(baseline.size() == vocabulary && recovered.size() == vocabulary &&
                    std::ranges::all_of(baseline, [](float x) { return std::isfinite(x); }) &&
                    !std::memcmp(baseline.data(), recovered.data(), vocabulary * sizeof(float)),
                    ErrorCode::numerical, "live state changed on rejected restore");
            take(session.reset());
        }
        auto label = state.back().name;
        state.back().name += "invalid";
        require(!session.restore(prefix, state) && !session.prefill_position(), ErrorCode::numerical, "bad layout");
        state.back().name = label;
        take(session.restore(prefix, state));
        for (const auto* expected : {&first, &last}) {
            const auto actual = take(session.consume(history[session.prefill_position()], true));
            require(actual.next_position == expected->next_position && actual.logits.size() == vocabulary &&
                    expected->logits.size() == vocabulary &&
                    std::ranges::all_of(actual.logits, [](float v) { return std::isfinite(v); }) &&
                    !std::memcmp(actual.logits.data(), expected->logits.data(), vocabulary * sizeof(float)),
                    ErrorCode::numerical, "checkpoint FP32 mismatch at " + std::to_string(actual.next_position));
        }
        if (mode != "native" && boundary < capacity) {
            auto resume = take(session.checkpoint());
            const auto current = std::span(history).first(boundary);
            const auto anchor = history[boundary - 1];
            auto live = verified_round(session, anchor, 8, 8);
            take(session.reset());
            take(session.restore(current, resume));
            compare_round(live, verified_round(session, anchor, 8, 8));
            take(session.reset());
            take(session.restore(current, resume));
        }
        cursor = boundary;
        std::println("{} {} blocks={} logits={}x2 bitwise OK", mode, boundary, state.size(), vocabulary);
        std::fflush(stdout);
    }
}
// Teacher-force Splash's greedy choices for cross-engine comparison. Restart
// on the native trajectory to check accepted speculative rows against native FP32.
void reference_audit(const std::filesystem::path& model, const std::filesystem::path& prompt_file,
                     const std::filesystem::path& reference_file, bool mtp = false, std::string_view coverage = {}, uint32_t width = 8) {
    constexpr size_t positions = 128, row_bytes = vocabulary * sizeof(float);
    std::ifstream input(prompt_file);
    auto prompt = audit::token_ids(input, capacity - positions);
    // The device verification graph exports accepted logits only in audit mode.
    require(::setenv("KS_VISION_AUDIT", "1", 1) == 0, ErrorCode::io, "Cannot enable verification logits");
    const auto window = prompt.size() + positions <= 4096 ? 4096u : capacity;
    const auto open = [&](bool draft) {
        return take(Qwen4Session::create(model, window, {}, mtp && draft,
            gpu::detail::create_qwen4_graph(!draft || mtp ? std::filesystem::path{} : model / "dflash2", Qwen4KvFormat::bf16)));
    };
    std::optional session{open(false)};
    const auto top = [](std::span<const float> row) {
        require(row.size() == vocabulary && std::ranges::all_of(row, [](float x) { return std::isfinite(x); }),
                ErrorCode::numerical, "Invalid logits row");
        return uint32_t(std::ranges::max_element(row) - row.begin());
    };
    if (!reference_file.empty()) {
        std::ifstream reference(reference_file, std::ios::binary | std::ios::ate);
        require(reference && reference.tellg() == std::streamoff(positions * row_bytes),
                ErrorCode::io, "Expected 128 complete FP32 reference rows");
        reference.seekg(0);
        std::vector<float> expected(vocabulary);
        auto actual = take(session->consume_prefill_tail(prompt, true)).logits;
        size_t matches = 0, equal = 0, identical_rows = 0;
        double squared = 0, maximum = 0;
        for (size_t i = 0; i < positions; ++i) {
            require(bool(reference.read(reinterpret_cast<char*>(expected.data()), row_bytes)),
                    ErrorCode::io, "Cannot read reference logits");
            const auto target = top(expected), choice = top(actual);
            if (target == choice) ++matches;
            else std::println("position={} reference={} native={}", i + 1, target, choice);
            const auto before = equal;
            for (size_t j = 0; j < vocabulary; ++j) {
                const double delta = double(actual[j]) - expected[j];
                squared += delta * delta;
                maximum = std::max(maximum, std::abs(delta));
                if (!std::memcmp(&actual[j], &expected[j], sizeof(float))) ++equal;
                else if (equal == i * vocabulary + j)
                    std::println("first mismatch position={} vocab_id={} reference={} native={}",
                                 i + 1, j, expected[j], actual[j]);
            }
            if (equal - before == vocabulary) ++identical_rows;
            if (!i) std::println("prefill bitwise={}/{}", equal, vocabulary);
            if (i + 1 < positions) actual = take(session->consume(target, true)).logits;
        }
        std::println("fixed top1={}/{} bitwise={}/{} max_abs={} rmse={}", matches, positions, equal,
                     positions * vocabulary, maximum, std::sqrt(squared / (positions * vocabulary)));
        std::println("complete rows bitwise={}/{}", identical_rows, positions);
    }
    take(session->reset());
    std::vector<std::vector<float>> rows;
    rows.push_back(take(session->consume_prefill_tail(prompt, true)).logits);
    while (rows.size() < positions)
        rows.push_back(take(session->consume(top(rows.back()), true)).logits);
    session.reset();
    session.emplace(open(true));
    if (mtp) width = 3;
    bool exercised = false;
    size_t index = 0;
    const auto check = [&](const Qwen4GraphStep& step) {
        require(index < positions && step.selected == top(rows[index]) && step.logits.size() == vocabulary &&
                    !std::memcmp(step.logits.data(), rows[index].data(), row_bytes),
                ErrorCode::numerical, std::string(mtp ? "MTP" : "DFlash2") + " mismatch at " + std::to_string(index + 1));
        ++index;
    };
    check(take(session->consume_prefill_tail(prompt, true)));
    size_t siblings = 0, alternate = 0, continuations = 0, rejected = 0;
    while (index < positions) {
        const auto token = top(rows[index - 1]);
        if (index + 1 == positions) {
            const auto tail = take(session->consume(token, true));
            require(top(tail.logits) == top(rows[index]) && !std::memcmp(tail.logits.data(), rows[index].data(), row_bytes),
                    ErrorCode::numerical, "Single-token tail mismatch");
            ++index;
            break;
        }
        runtime::VerificationTrace trace;
        trace.tokens.push_back(token);
        runtime::VerificationTrace::Scope capture(&trace);
        const auto budget = std::min<size_t>(width, positions - index);
        const auto before = session->mtp_stats();
        const auto batch = take(session->verify_adaptive(token, {}, budget, false, width));
        require(!batch.steps.empty(), ErrorCode::numerical, "Empty verification batch");
        const auto counted = session->mtp_stats().verification_batches - before.verification_batches;
        require(counted == 1 || (!counted && !mtp && batch.valid_rows == 1 && batch.steps.size() == 1),
                ErrorCode::numerical, "Invalid verification batch count");
        if (counted) {
            trace.validate(token, budget, {});
            exercised |= mtp || batch.physical_rows == width;
            require(batch.valid_rows == trace.parents.size() && batch.physical_rows >= batch.valid_rows &&
                        batch.physical_rows <= width,
                    ErrorCode::numerical, "Reported verification width differs from captured tree");
            require(trace.accepted.size() == batch.steps.size() && trace.accepted.front() == 0,
                    ErrorCode::numerical, "Invalid accepted path");
            for (size_t i = 1; i < trace.accepted.size(); ++i) {
                const auto row = trace.accepted[i];
                require(row < trace.parents.size() && trace.parents[row] == trace.accepted[i - 1] &&
                            trace.tokens.at(row) == batch.steps[i - 1].selected,
                        ErrorCode::numerical, "Accepted token outside its branch");
            }
            if (mtp && trace.parents.size() == 3 && trace.parents[2] == 0) {
                require(batch.draft_depth == 1, ErrorCode::numerical, "Sibling depth mismatch");
                ++siblings;
                rejected += trace.accepted.size() == 1 && index + 2 < positions;
                alternate += trace.accepted.size() > 1 && trace.accepted[1] == 2;
            } else if (trace.parents.size() == 3 && trace.parents[2] == 1 && trace.accepted.size() == 3 &&
                       session->mtp_stats().lookup_accepted == before.lookup_accepted + 2) {
                require(batch.draft_depth == 2, ErrorCode::numerical, "Lookup depth mismatch");
                ++continuations;
            }
        }
        for (const auto& step : batch.steps) check(step);
    }
    require(exercised, ErrorCode::numerical, "Requested verification path not exercised");
    std::println("native vs {} tokens and FP32 logits {}/{} bitwise OK", mtp ? "MTP" : "DFlash2", index, positions);
    if (mtp) {
        std::println("MTP max depth={} sibling rounds={} second sibling accepted={}",
                     session->mtp_stats().max_draft_depth, siblings, alternate);
        std::println("MTP rejected sibling pairs={} accepted lookup continuations={}", rejected, continuations);
        if (coverage == "--require-sibling")
            require(alternate && rejected, ErrorCode::numerical, "Missing second sibling hit or rejected sibling pair with follow-up");
        if (coverage == "--require-lookup")
            require(continuations, ErrorCode::numerical, "Missing accepted two-token Lookup continuation");
        // Force every draft to terminate before its first candidate. The next window
        // must see only the committed anchor in its N-gram history and recurrent state.
        take(session->reset());
        index = 0;
        check(take(session->consume_prefill_tail(prompt, true)));
        std::vector<uint32_t> stop(vocabulary);
        for (uint32_t i = 0; i < vocabulary; ++i) stop[i] = i;
        auto verify = [&](uint32_t token, std::span<const uint32_t> ends, uint32_t budget) {
            runtime::VerificationTrace trace;
            trace.tokens.push_back(token);
            runtime::VerificationTrace::Scope capture(&trace);
            auto batch = take(session->verify_adaptive(token, ends, budget));
            trace.validate(token, budget, ends);
            require(trace.accepted.size() == batch.steps.size(), ErrorCode::numerical, "MTP trace length mismatch");
            return batch;
        };
        const auto stopped = verify(top(rows[0]), stop, 3);
        require(stopped.steps.size() == 1 && session->mtp_stats().accepted == 0,
                ErrorCode::numerical, "MTP accepted an end-of-generation candidate");
        check(stopped.steps.front());
        const auto resumed = verify(top(rows[1]), {}, 2);
        require(!resumed.steps.empty(), ErrorCode::numerical, "Empty MTP window after stop");
        for (const auto& step : resumed.steps) check(step);
        std::println("MTP stop and resume bitwise OK");
    }
}

void trace_lifetime(const std::filesystem::path& model, const std::string& prompt) {
    const auto ids = take(take(QwenTokenizer::load(model)).encode(prompt));
    auto session = take(Qwen4Session::create(model, 256, {}, true,
        gpu::detail::create_qwen4_graph({}, Qwen4KvFormat::bf16, true)));
    const Qwen4TraceSink sink = [](auto, auto) {};
    for (bool reset : {false, true}) {
        take(session.reset());
        auto history = ids;
        uint32_t token = 0;
        for (auto id : ids) token = take(session.consume_selected(id, true)).token;
        bool checked = false;
        for (int i = 0; i < 16; ++i) {
            auto pair = take(session.verify_next(token, {}, true));
            history.push_back(token);
            token = pair.first.selected;
            if (!pair.second) continue;
            history.push_back(token);
            const auto anchor = history.size() - 1;
            take(session.trace_state(anchor, sink));
            auto blocks = take(session.checkpoint());
            blocks.front().name += ".bad";
            require(!session.restore(history, blocks), ErrorCode::numerical, "Malformed snapshot accepted");
            take(session.trace_state(anchor, sink));
            if (reset) {
                take(session.reset());
                for (auto id : history) take(session.consume_selected(id, true));
            } else {
                blocks.front().name.resize(blocks.front().name.size() - 4);
                take(session.restore(history, blocks));
            }
            take(session.trace_state(history.size(), sink));
            require(!session.trace_state(anchor, sink), ErrorCode::numerical, "Stale trace anchor");
            checked = true;
            break;
        }
        require(checked, ErrorCode::numerical, "Trace needs an accepted pair");
    }
}
} // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::println(stderr,
                     "usage: ks_qwen4_prefix_audit MODEL FREE_LIMIT TOKEN_FILE ... | MODEL --trace-lifetime PROMPT | "
                     "MODEL --visual-fixed WIDTH CASE | MODEL --visual-state 2|4|8|16 | MODEL --checkpoint "
                     "native|mtp|dflash2 [--short] | MODEL "
                     "--reference PROMPT_IDS LOGITS_F32 [4|8|16] | MODEL --dflash-parity PROMPT_IDS 4|8|16 | MODEL "
                     "--mtp-parity PROMPT_IDS [--require-sibling|--require-lookup]");
        return 2;
    }
    try {
        if (std::string_view(argv[2]) == "--trace-lifetime") {
            ks_test::ModelLock model_lock;
            trace_lifetime(argv[1], argv[3]);
            std::println("Trace lifetime after rejected restore, restore and reset OK");
            return 0;
        }
        if (std::string_view(argv[2]) == "--mtp-parity") {
            const std::string_view coverage = argc == 5 ? argv[4] : "";
            require(argc == 4 || coverage == "--require-sibling" || coverage == "--require-lookup",
                    ErrorCode::invalid_argument, "Invalid MTP parity option");
            ks_test::ModelLock model_lock;
            reference_audit(argv[1], argv[3], {}, true, coverage);
            return 0;
        }
        if (std::string_view(argv[2]) == "--reference" || std::string_view(argv[2]) == "--dflash-parity") {
            const bool external = std::string_view(argv[2]) == "--reference";
            require((argc == 5 || (external && argc == 6)) && (!external || *argv[4]), ErrorCode::invalid_argument,
                    "Expected --reference PROMPT_IDS LOGITS_F32 [4|8|16] or --dflash-parity PROMPT_IDS 4|8|16");
            std::string_view w = external && argc == 5 ? "8" : argv[argc - 1];
            require(w == "4" || w == "8" || w == "16", ErrorCode::invalid_argument, "Invalid verification width");
            ks_test::ModelLock model_lock;
            reference_audit(argv[1], argv[3], external ? argv[4] : "", false, {}, w == "4" ? 4 : w == "8" ? 8 : 16);
            return 0;
        }
        if (std::string_view(argv[2]) == "--visual-state" || std::string_view(argv[2]) == "--visual-fixed") {
            const bool fixed = std::string_view(argv[2]) == "--visual-fixed";
            auto width = audit::decimal(argv[3]);
            require(argc == (fixed ? 5 : 4) && (width == 2 || width == 4 || width == 8 || width == 16),
                    ErrorCode::invalid_argument,
                    "Visual width");
            ks_test::ModelLock model_lock;
            if (fixed) {
                visual_fixed(argv[1], argv[4], width);
            } else {
                visual_state(argv[1], width);
            }
            return 0;
        }
        if (std::string_view(argv[2]) == "--checkpoint") {
            require(argc == 4 || (argc == 5 && std::string_view(argv[4]) == "--short"),
                    ErrorCode::invalid_argument, "Invalid checkpoint audit option");
            ks_test::ModelLock model_lock;
            checkpoint_audit(argv[1], argv[3], argc == 5 ? 4096 : capacity);
            return 0;
        }
        size_t free_limit = 0;
        const std::string_view limit = argv[2];
        const auto parsed = std::from_chars(limit.data(), limit.data() + limit.size(), free_limit);
        require(parsed.ec == std::errc{} && parsed.ptr == limit.data() + limit.size() && free_limit && free_limit < capacity,
                ErrorCode::invalid_argument, "Invalid Qwen4 audit generation limit");
        uint32_t window = 4096;
        std::vector<Sequence> sequences;
        for (int i = 3; i < argc; ++i) {
            sequences.push_back(read_sequence(argv[i], free_limit));
            const auto& seq = sequences.back();
            if (std::max(seq.tokens.size(), seq.prompt_size + free_limit) > window) window = capacity;
        }
        ks_test::ModelLock model_lock;
        const auto decoder = take(QwenPieceDecoder::load(argv[1]));
        const auto eog = decoder.model_end_tokens();
        {
            auto session = open_session(argv[1], false, window);
            for (auto& sequence : sequences) {
                sequence.serial = fixed_serial(session, sequence);
                print_ids(sequence.id, "fixed", sequence.serial);
                print_ids(sequence.id, "free", free_generation(session, sequence, free_limit, eog, false));
            }
        }
        {
            auto session = open_session(argv[1], true, window);
            for (const auto& sequence : sequences) {
                if (sequence.fixed_mtp) {
                    print_ids(sequence.id, "fixed_mtp", fixed_mtp(session, sequence, eog));
                }
                print_ids(sequence.id, "free_mtp", free_generation(session, sequence, free_limit, eog, true));
                const auto count = static_cast<uint32_t>(session.mtp_stats().verification_batches);
                print_ids(sequence.id, "free_mtp_batches", std::span(&count, 1));
            }
        }
    } catch (const std::exception& failure) {
        std::println(stderr, "{}", failure.what());
        return 1;
    }
}
