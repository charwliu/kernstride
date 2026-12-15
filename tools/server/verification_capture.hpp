#pragma once
#include <algorithm>
#include <cmath>
#include <fstream>
#include <map>
#include <unistd.h>
#include "../../src/runtime/verification_trace.hpp"
#include "kernstride/comparison_fixture.hpp"
#include "kernstride/qwen4_model.hpp"

namespace engine::cli {
namespace capture {
    using V = json::Value;
    using A = V::Array;
    using O = V::Object;
    namespace fs = std::filesystem;
    inline V text(std::string s) {
        return V(std::move(s));
    }
    inline V n(uint64_t value) {
        return json::number(value);
    }
    inline V numbers(std::span<const uint32_t> ids) {
        A a;
        for (auto id : ids) {
            a.push_back(n(id));
        }
        return V(std::move(a));
    }
    inline std::string hash(std::span<const std::byte> bytes) {
        auto result = validation::content_sha256(bytes);
        if (!result) {
            fail_owned(std::move(result).error());
        }
        return std::move(*result);
    }
    struct Bundle {
        fs::path temp;
        A points, required;
        uint64_t total = 0;
        explicit Bundle(const char* root) {
            auto path = (fs::path(root) / ".writing-XXXXXX").string();
            require(mkdtemp(path.data()) != nullptr, ErrorCode::io, "Capture directory");
            temp = path;
        }
        ~Bundle() {
            if (!temp.empty()) {
                std::error_code ec;
                fs::remove_all(temp, ec);
            }
        }
        void write(const std::string& name, std::span<const std::byte> bytes) {
            require(bytes.size() <= uint64_t{1} << 30 && total + bytes.size() <= uint64_t{8} << 30,
                    ErrorCode::resource_limit,
                    "Capture size");
            total += bytes.size();
            std::ofstream out(temp / name, std::ios::binary);
            out.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
            out.close();
            require(bool(out), ErrorCode::io, "Capture write");
        }
        void add(std::string kind, uint64_t position, int layer, std::span<const std::byte> bytes, A shape, A axes,
                 V meta = {}, bool bf16 = false) {
            auto id = kind + (layer < 0 ? "" : "-" + std::to_string(layer));
            auto file = id + ".bin";
            const size_t stride = bf16 ? 2 : 4;
            const uint32_t exponent = bf16 ? 0x7f80u : 0x7f800000u;
            require(bytes.size() % stride == 0, ErrorCode::invalid_format, "Capture tensor alignment");
            for (size_t i = 0; i < bytes.size(); i += stride) {
                uint32_t bits = 0;
                std::memcpy(&bits, bytes.data() + i, stride);
                if ((bits & exponent) == exponent) {
                    require(false, ErrorCode::numerical, "Nonfinite capture: " + id);
                }
            }
            write(file, bytes);
            required.emplace_back(id);
            points.emplace_back(
                O{{"id", text(id)},
                  {"kind", text(kind)},
                  {"position", n(position)},
                  {"layer", layer < 0 ? V{} : n(uint64_t(layer))},
                  {"stage", V{}},
                  {"dtype", text(bf16 ? "BF16LE" : "F32LE")},
                  {"shape", V(std::move(shape))},
                  {"axes", V(std::move(axes))},
                  {"metadata", std::move(meta)},
                  {"threshold", V(O{{"mode", text("bitwise")}})},
                  {"infinity", text("reject")},
                  {"source", V(O{{"file", text(file)}, {"bytes", n(bytes.size())}, {"sha256", text(hash(bytes))}})}});
        }
        void publish(const V& doc) {
            auto valid = validation::parse_fixture(doc, temp / "fixture.json");
            if (!valid) {
                fail_owned(std::move(valid).error());
            }
            auto str = json::dump(doc);
            write("fixture.json", std::as_bytes(std::span(str)));
            auto dest = temp.parent_path() / ("verification-" + temp.filename().string().substr(9));
            fs::rename(temp, dest);
            temp.clear();
            std::fprintf(stderr, "verification capture %s\n", dest.c_str());
        }
    };

    inline void save(Qwen4Session& session, runtime::VerificationTrace& trace, std::span<const uint32_t> history,
                     std::span<const uint32_t> chunks, uint64_t capacity, std::string profile, uint32_t selected) {
        constexpr size_t vocab = 248320;
        const auto pos = history.size();
        const auto length = trace.tokens.size();
        require(length && trace.parents.size() == length && !trace.accepted.empty() && trace.accepted.size() <= pos &&
                    trace.logits.size() == length * vocab &&
                    std::ranges::all_of(trace.logits, [](float x) { return std::isfinite(x); }),
                ErrorCode::numerical,
                "Verification capture extent");
        const auto start = pos - trace.accepted.size() + 1;
        A parents{V{}};
        for (size_t i = 1; i < length; ++i) {
            parents.push_back(n(trace.parents[i]));
        }
        V meta(O{{"anchor", n(trace.tokens[0])},
                 {"tokens", numbers(trace.tokens)},
                 {"parents", V(std::move(parents))},
                 {"valid_rows", n(length)},
                 {"accepted", numbers(trace.accepted)}});
        Bundle bundle(std::getenv("KS_WORKER_CAPTURE"));
        bundle.add("verification",
                   start,
                   -1,
                   std::as_bytes(std::span(trace.logits)),
                   {n(length), n(vocab)},
                   {text("candidate"), text("vocabulary")},
                   std::move(meta));
        auto last = trace.accepted.back();
        require(last < length, ErrorCode::numerical, "Invalid verification path");
        auto logits = std::span(trace.logits).subspan(size_t(last) * vocab, vocab);
        require(size_t(std::ranges::max_element(logits) - logits.begin()) == selected,
                ErrorCode::numerical,
                "Captured selection");
        bundle.add("logits", pos, -1, std::as_bytes(logits), {n(vocab)}, {text("vocabulary")});
        auto checkpoint = session.checkpoint(uint64_t{6} << 30);
        if (!checkpoint) {
            fail_owned(std::move(checkpoint).error());
        }
        std::map<std::string, std::span<const std::byte>> data;
        for (auto& b : *checkpoint) {
            data[b.name] = b.data;
        }
        for (auto& [name, bytes] : trace.shadow) {
            data[name] = bytes;
        }
        auto read = [&](const std::string& key) {
            require(data.contains(key), ErrorCode::invalid_format, "Capture state missing: " + key);
            return data.at(key);
        };
        bool ple = false;
        for (int i = 0; i < 40; ++i) {
            auto p = "blk." + std::to_string(i) + ".";
            if (data.contains(p + "PLE ring")) {
                ple = true;
                bundle.add(
                    "ple",
                    pos,
                    i,
                    read(p + "PLE ring"),
                    {n(9), n(8192)},
                    {text("ring_slot"), text("residual")},
                    V(O{{"cursor", n(pos % 9)}, {"previous_ids", numbers(history.last(std::min<size_t>(pos, 3)))}}));
            }
            if (i % 4 == 3) {
                for (bool key : {true, false}) {
                    bundle.add(key ? "key" : "value",
                               pos,
                               i,
                               read(p + (key ? "QSA key cache" : "QSA value cache")),
                               {n(pos), n(2), n(256)},
                               {text("position"), text("kv_head"), text("head_dimension")},
                               V(O{{"next_position", n(pos)},
                                   {"logical_start", n(0)},
                                   {"physical_start", n(0)},
                                   {"valid_tokens", n(pos)},
                                   {"slots", n(capacity)}}),
                               true);
                }
            } else {
                bundle.add("convolution",
                           pos,
                           i,
                           read(p + "GDN convolution history"),
                           {n(8192), n(3)},
                           {text("channel"), text("history")});
                auto state = read(p + "GDN recurrent state");
                constexpr size_t head = 128 * 128 * 4;
                std::vector<std::byte> logical(32 * head);
                if (state.size() == 2 * logical.size()) {
                    auto banks = read(p + "GDN active bank");
                    require(banks.size() == 128, ErrorCode::invalid_format, "GDN bank extent");
                    for (size_t h = 0; h < 32; ++h) {
                        uint32_t bank;
                        std::memcpy(&bank, banks.data() + h * 4, 4);
                        require(bank <= 1, ErrorCode::numerical, "Invalid GDN bank");
                        std::memcpy(logical.data() + h * head, state.data() + (32 * bank + h) * head, head);
                    }
                    state = logical;
                }
                bundle.add("recurrent",
                           pos,
                           i,
                           state,
                           {n(32), n(128), n(128)},
                           {text("value_head"), text("value_coordinate"), text("key_coordinate")});
            }
        }
        require(ple, ErrorCode::invalid_format, "Missing PLE history");
        auto artifact = json::parse(std::getenv("KS_WORKER_WEIGHTS"));
        if (!artifact) {
            fail_owned(std::move(artifact).error());
        }
        V reference(
            O{{"kind", text("backend_consistency")},
              {"implementation", text("KernStride Metal")},
              {"revision", V(O{{"kind", text("manifest_sha256")}, {"value", text(std::getenv("KS_WORKER_ENGINE"))}})},
              {"execution", text("chunked_prefill")},
              {"numerics", text("FP32 logits and BF16 KV")}});
        bundle.publish(V(O{{"schema", text("engine-comparison-fixture-v1")},
                           {"architecture", text("qwen4exp")},
                           {"execution_profile", text(profile)},
                           {"coverage", text("declared_checkpoints")},
                           {"model_artifact", std::move(*artifact)},
                           {"reference", std::move(reference)},
                           {"input_mode", text("token_ids")},
                           {"capacity", n(capacity)},
                           {"input_ids", numbers(history)},
                           {"chunk_ends", numbers(chunks)},
                           {"required_checks", V(std::move(bundle.required))},
                           {"checkpoints", V(std::move(bundle.points))}}));
    }
} // namespace capture
} // namespace engine::cli
