#pragma once
#include <array>
#include <cstdint>
#include <string_view>

namespace ks {
inline constexpr bool worker_spawning(std::string_view phase) {
    return phase == "loading" || phase == "recovering";
}

inline constexpr bool worker_initializing(std::string_view phase) {
    return phase == "compiling" || phase == "warming" || phase == "warming_prefill" ||
           phase == "warming_decode" || phase == "warming_verify";
}

inline constexpr bool worker_startup(std::string_view phase) {
    return worker_spawning(phase) || worker_initializing(phase);
}

inline constexpr uint64_t minimum_snapshot_tokens = 16;
inline constexpr uint64_t snapshot_limit = 4ULL << 30;

// One seed token and at least two verification positions.
inline constexpr int minimum_verify_context = 3;

inline constexpr unsigned warmup_reserve(std::string_view mode, unsigned tree_rows) {
    return mode == "native" ? 1u : tree_rows + 1;
}

inline constexpr std::array<uint64_t, 3> warmup_widths(uint64_t maximum) {
    return {8, 128, maximum};
}

inline constexpr unsigned verification_rows(std::string_view mode, unsigned configured, bool visual) {
    return mode == "mtp" ? (visual ? 2u : 3u) : mode == "dflash2" ? configured : 0u;
}
} // namespace ks
