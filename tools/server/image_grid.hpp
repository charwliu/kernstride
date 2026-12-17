#pragma once
#include <algorithm>
#include <cmath>
#include <string>
#include <string_view>
#include <utility>

namespace ks::image_grid {
inline constexpr char version[] = "image-grid-v2";

// Shared by the worker cache and the receiver's decode-index validation.
// Append the verified patch digest after the media handshake.
inline std::string feature_prefix(const std::string& decoder, bool video, bool padded,
                                  unsigned sh, unsigned sw, unsigned h, unsigned w) {
    return decoder + "/" + (video ? "patch1" : version) + "/" + std::to_string(video) + std::to_string(padded) +
           "/" + std::to_string(sh) + "/" + std::to_string(sw) + "/" + std::to_string(h) + "/" + std::to_string(w) + "/";
}

struct Statistics {
    unsigned pixels, contrast, edges, fine, flat;
};

struct Budget {
    int minimum, maximum;
};

struct VisionProfile {
    Budget text{336, 512};
    Budget high() const {
        return {text.minimum, 1024};
    }
};

// The bit width describes the language backbone. The BF16 tower and the
// Metal preview statistics are shared across the two Qwen4 profiles.
inline VisionProfile for_bits(unsigned bits) {
    if (bits == 8) {
        return {{460, 512}};
    }
    return {};
}

// Measurements are fractions of preview pixels, in per mille. Strong edges
// on a mostly flat background distinguish strokes from natural textures.
inline Budget automatic(Statistics s, VisionProfile profile = {}) {
    const auto rate = [&](unsigned n) { return 1000ULL * n / s.pixels; };
    const auto flat = rate(s.flat), contrast = rate(s.contrast), edges = rate(s.edges), fine = rate(s.fine);
    if (flat >= 985 && contrast < 5) {
        return {64, 128};
    }
    const bool strokes = edges * 100 >= contrast * 55;
    if (strokes && contrast >= 250 && edges >= 140 && fine >= 130) {
        return {960, 1024};
    }
    if (strokes && flat >= 450 && edges >= 60 && fine >= 35) {
        return {std::max(512, profile.text.minimum), 1024};
    }
    if (strokes && flat >= 550 && contrast >= 8 && edges >= 5 && fine >= 3) {
        return profile.text;
    }
    return {128, 512};
}

// Keep the nearest native grid whenever it fits. If independent axis
// rounding crosses a bound, constrain the long axis after rounding the short one.
inline std::pair<int, int> fit(int width, int height, Budget budget) {
    if (width < height) {
        const auto [w, h] = fit(height, width, budget);
        return {h, w};
    }
    int w = std::max(1, int(std::nearbyint(width / 32.)));
    int h = std::max(1, int(std::nearbyint(height / 32.)));
    const int target = std::clamp(w * h, budget.minimum, budget.maximum);
    if (target != w * h) {
        const bool down = target < w * h;
        const double scale = std::sqrt(double(target) / (width * height));
        auto axis = [&](int n) { return std::max(1, int(down ? std::floor(n * scale) : std::ceil(n * scale))); };
        h = axis(height);
        w = std::clamp(axis(width), (budget.minimum + h - 1) / h, budget.maximum / h);
    }
    return {w, h};
}
} // namespace ks::image_grid
