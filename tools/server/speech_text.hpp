#pragma once
#include <CoreFoundation/CFCharacterSet.h>
#include <boost/locale/utf.hpp>
#include <string_view>
#include "speech_locale.h"

namespace ks {
// Validate the entire field, including bytes after the first non-space character.
// Keep the original spelling for voice identity and transcript comparisons.
inline bool valid_speech_text(std::string_view text) {
    const auto whitespace = CFCharacterSetGetPredefined(kCFCharacterSetWhitespaceAndNewline);
    bool content = false;
    for (auto it = text.begin(); it != text.end();) {
        const auto point = boost::locale::utf::utf_traits<char>::decode(it, text.end());
        if (!point || point > 0x10ffff) return false;
        // CoreFoundation includes U+200B, which is outside Unicode White_Space.
        if (point == 0x200b || !CFCharacterSetIsLongCharacterMember(whitespace, point)) content = true;
    }
    return content;
}
} // namespace ks
