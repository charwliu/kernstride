#pragma once
#include <string_view>

namespace engine::cli {
inline bool cache_filename(std::string_view name) {
    constexpr std::string_view hex = "0123456789abcdef";
    return name.size() == 133 && (name.ends_with(".ksp") || name.ends_with(".ksv")) && name[64] == '-' &&
           name.substr(0, 64).find_first_not_of(hex) == name.npos &&
           name.substr(65, 64).find_first_not_of(hex) == name.npos;
}
} // namespace engine::cli
