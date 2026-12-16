#pragma once
#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <vector>
#include "kernstride/error.hpp"

namespace engine::cli {
inline uint32_t sample(const std::vector<float>& logits, double temperature, double top_p) {
    require(!logits.empty() && std::ranges::all_of(logits, [](float v) { return std::isfinite(v); }),
            ErrorCode::numerical,
            "Invalid logits for sampling");
    static thread_local std::mt19937 rng(std::random_device{}());
    std::vector<uint32_t> order(logits.size());
    std::iota(order.begin(), order.end(), 0);
    std::ranges::sort(order, std::greater{}, [&](uint32_t i) { return logits[i]; });
    std::vector<double> weights;
    weights.reserve(order.size());
    for (const auto i : order) {
        weights.push_back(std::exp((static_cast<double>(logits[i]) - logits[order.front()]) / temperature));
    }
    const auto limit = top_p * std::accumulate(weights.begin(), weights.end(), 0.);
    double mass = 0;
    for (size_t i = 0; i < weights.size(); ++i) {
        mass += weights[i];
        if (mass >= limit) {
            weights.resize(i + 1);
            break;
        }
    }
    return order[std::discrete_distribution<size_t>(weights.begin(), weights.end())(rng)];
}
} // namespace engine::cli
