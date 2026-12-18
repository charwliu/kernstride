#pragma once
#include <algorithm>
#include <array>
#include <cstring>
#include "kernstride/qwen4_model.hpp"

namespace engine::runtime {
inline void check_visual_positions(std::span<const Qwen4VisualSpan> spans, std::span<const float> coordinates,
                                   std::span<const float> phases, std::span<const float> scalar) {
    const auto capacity = coordinates.size() / 3;
    require(coordinates.size() == capacity * 3 && phases.size() == capacity * 64 && scalar.size() == phases.size(),
            ErrorCode::numerical,
            "Visual M-RoPE extent");
    size_t last = 0;
    for (const auto& span : spans) {
        require(span.h && span.w && span.start >= last && span.start < capacity &&
                    span.h <= (capacity - span.start) / span.w,
                ErrorCode::numerical,
                "Visual position span");
        last = span.start + size_t(span.h) * span.w;
    }
    // Check the actual device inputs independently of the producer's running base.
    size_t segment = 0;
    uint32_t removed = 0;
    for (uint32_t i = 0; i < capacity; ++i) {
        if (segment < spans.size()) {
            const auto& v = spans[segment];
            if (i == v.start + v.h * v.w) {
                removed += v.h * v.w - std::max(v.h, v.w);
                ++segment;
            }
        }
        std::array<uint32_t, 3> expected;
        expected.fill(i - removed);
        if (segment < spans.size() && i >= spans[segment].start) {
            const auto& v = spans[segment];
            const auto start = v.start - removed;
            expected = {start, start + (i - v.start) / v.w, start + (i - v.start) % v.w};
        }
        for (unsigned k = 0; k < 3; ++k) {
            require(coordinates[3 * i + k] == float(expected[k]), ErrorCode::numerical, "Visual M-RoPE axis");
        }
        for (unsigned k = 0; k < 32; ++k) {
            require(!std::memcmp(phases.data() + i * 64 + 2 * k,
                                 scalar.data() + expected[k % 3] * 64 + 2 * k,
                                 2 * sizeof(float)),
                    ErrorCode::numerical,
                    "Visual M-RoPE phase");
        }
    }
}
} // namespace engine::runtime
