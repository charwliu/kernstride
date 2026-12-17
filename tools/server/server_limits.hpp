#pragma once
#include <cstdint>
#include <string_view>

namespace ks {
inline constexpr uint64_t minimum_snapshot_tokens = 16;
inline constexpr uint64_t snapshot_limit = 4ULL << 30;

inline constexpr unsigned warmup_reserve(std::string_view mode, unsigned tree_rows) {
    return mode == "native" ? 1u : tree_rows + 1;
}

inline constexpr unsigned verification_rows(std::string_view mode, unsigned configured, bool visual) {
    return mode == "mtp" ? (visual ? 2u : 3u) : mode == "dflash2" ? configured : 0u;
}
} // namespace ks
