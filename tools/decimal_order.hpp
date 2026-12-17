#pragma once
#include <algorithm>
#include <charconv>
#include <cstdint>
#include <string_view>

namespace ks {
// Compare a validated finite decimal with digit * 10^power (digit in 0..9).
inline int decimal_order(std::string_view text, unsigned digit, int power = 0) {
    const auto e = text.find_first_of("eE");
    const auto mantissa = text.substr(0, e);
    const auto first = mantissa.find_first_of("123456789");
    if (first == text.npos) return digit ? -1 : 0; // Includes signed zero.
    if (text.front() == '-') return -1;
    if (!digit) return 1;

    // Only the position of the first significant digit and a possible
    // nonzero tail matter. Never scale by an untrusted exponent.
    int exponent = 0;
    if (e != text.npos) {
        auto exp = text.substr(e + 1);
        if (exp.front() == '+') exp.remove_prefix(1);
        if (std::from_chars(exp.data(), exp.data() + exp.size(), exponent).ec != std::errc{}) {
            return exp.front() == '-' ? -1 : 1;
        }
    }
    const auto dot = std::min(mantissa.find('.'), mantissa.size());
    const int64_t place = int64_t(dot) - int64_t(first) - (first < dot) + exponent;
    if (place != power) return place < power ? -1 : 1;
    const auto leading = unsigned(mantissa[first] - '0');
    if (leading != digit) return leading < digit ? -1 : 1;
    return mantissa.find_first_of("123456789", first + 1) == text.npos ? 0 : 1;
}
} // namespace ks
