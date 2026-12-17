#pragma once
#include <algorithm>
#include <cstdint>
#include <span>
#include <vector>

namespace ks {
inline constexpr int64_t video_sample_fps = 2, video_min_frames = 4, video_max_frames = 16;
inline constexpr int64_t video_sample_interval_us = 1000000 / video_sample_fps;

inline size_t video_sample_limit(int64_t duration_us) {
    return size_t(std::clamp(duration_us / video_sample_interval_us, video_min_frames, video_max_frames));
}

// Indices into the source PTS table. The last slot is padded by the decoder.
// In a sparse clip every sampled frame can carry a distinct scene. Give each
// frame a leading temporal slot without losing the cross-frame projections.
inline std::vector<size_t>
video_slots(std::span<const int64_t> pts, int64_t duration_us, bool paired, size_t max_groups) {
    const size_t n = pts.size();
    if (!n || duration_us <= 0) {
        return {};
    }
    const size_t count = std::min(n, video_sample_limit(duration_us));
    std::vector<size_t> slots;
    if (!paired && n == count && n >= 2 && n <= std::min<size_t>(8, max_groups) &&
        std::adjacent_find(pts.begin(), pts.end(), [](auto a, auto b) {
            return b - a <= video_sample_interval_us;
        }) == pts.end()) {
        for (size_t i = 0; i < n; ++i) {
            slots.push_back(i);
            if (i + 1 < n) {
                slots.push_back(i + 1);
            }
        }
        return slots;
    }
    // Match linspace(...).round() including exact ties, independent of the FPU mode.
    for (size_t i = 0; i < count; ++i) {
        const size_t d = std::max<size_t>(1, count - 1), num = i * (n - 1), q = num / d, r = num % d;
        slots.push_back(q + (2 * r > d || (2 * r == d && q % 2)));
    }
    return slots;
}
} // namespace ks
