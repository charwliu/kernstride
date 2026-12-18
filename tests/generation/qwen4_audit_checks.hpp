#pragma once
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <istream>
#include <optional>
#include <set>
#include <stdexcept>
#include "kernstride/comparison_fixture.hpp"

namespace audit {
inline constexpr uint32_t vocabulary = 248320;

inline uint32_t decimal(const std::string& word) {
    uint32_t value{};
    auto end = word.data() + word.size();
    const auto result = std::from_chars(word.data(), end, value);
    if (result.ec != std::errc{} || result.ptr != end) {
        throw std::runtime_error("Invalid Qwen4 audit unsigned integer");
    }
    return value;
}

inline std::vector<uint32_t> token_ids(std::istream& input, size_t limit) {
    std::vector<uint32_t> ids;
    for (std::string word; input >> word;) {
        auto token = decimal(word);
        if (token >= vocabulary || ids.size() >= limit) {
            throw std::runtime_error("Invalid Qwen4 audit token or length");
        }
        ids.push_back(token);
    }
    if (!input.eof() || input.bad() || ids.empty()) {
        throw std::runtime_error("Cannot read Qwen4 audit tokens");
    }
    return ids;
}

inline void configure_visual_audit(bool verification) {
    // The worker tests presence, even for empty values and "0".
    if (unsetenv("KS_VISION_AUDIT_BY_SLOT") || unsetenv("KS_VISION_AUDIT_DIR") ||
        (verification ? unsetenv("KS_VISION_AUDIT") : setenv("KS_VISION_AUDIT", "1", 1))) {
        throw std::runtime_error("Cannot isolate visual audit output");
    }
}

inline void check_row(std::span<const float> row, int token, const std::string& digest) {
    if (row.size() != vocabulary || !std::ranges::all_of(row, [](float x) { return std::isfinite(x); }) ||
        std::ranges::max_element(row) - row.begin() != token) {
        throw std::runtime_error("Invalid visual logits or top-1");
    }
    auto hash = engine::validation::content_sha256(std::as_bytes(row));
    if (!hash || *hash != digest) {
        throw std::runtime_error("Visual logits digest mismatch");
    }
}

// parse_fixture checks native shapes, unique boundaries and the declared check set.
// The server round also promises a specific set of post-commit states.
inline void check_coverage(const engine::validation::Fixture& fixture, const std::string& mode) {
    using namespace engine::validation;
    using enum CheckKind;
    if (fixture.capacity != 8192 || !fixture.execution_profile.starts_with(mode + "/bf16/")) {
        throw std::runtime_error("Wrong verification capture profile");
    }
    std::set<std::pair<CheckKind, std::optional<uint32_t>>> expected{{verification, {}}, {logits, {}}, {ple, 1}};
    for (uint32_t i = 0; i < 40; ++i) {
        expected.emplace(i % 4 == 3 ? key : convolution, i);
        expected.emplace(i % 4 == 3 ? value : recurrent, i);
    }
    for (auto& point : fixture.checkpoints) {
        const auto committed =
            point.position + (point.kind == verification ? point.metadata.at("accepted").array().size() - 1 : 0);
        if (!expected.erase({point.kind, point.layer}) || committed != fixture.input_ids.size() ||
            ((point.kind == key || point.kind == value) && point.dtype != engine::DType::bf16) ||
            point.source.external || !point.policy.threshold || point.policy.threshold->mode != Mode::bitwise ||
            point.policy.infinity != Infinity::reject) {
            throw std::runtime_error("Invalid server checkpoint " + point.id);
        }
    }
    if (!expected.empty()) {
        throw std::runtime_error("Incomplete server verification capture");
    }
}

inline void check_tensor(const engine::validation::Checkpoint& point) {
    auto values = engine::validation::load_reference(point);
    if (!values) {
        engine::fail_owned(std::move(values).error());
    }
    if (!*values || !std::ranges::all_of(**values, [](float x) { return std::isfinite(x); })) {
        throw std::runtime_error("Missing or non-finite server checkpoint " + point.id);
    }
}

inline std::string check_capture(const std::filesystem::path& path, const std::string& mode) {
    auto doc = engine::read_json_file(path);
    if (!doc) {
        engine::fail_owned(std::move(doc).error());
    }
    auto fixture = engine::validation::parse_fixture(*doc, path);
    if (!fixture) {
        engine::fail_owned(std::move(fixture).error());
    }
    check_coverage(*fixture, mode);
    for (auto& point : fixture->checkpoints) {
        check_tensor(point);
    }
    return engine::json::dump(*doc);
}
} // namespace audit
