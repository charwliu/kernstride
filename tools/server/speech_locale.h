#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <string.h>

// Language names are the exact keys in the Qwen codec embedding table.
static const struct {
    const char* code;
    const char* name;
} ks_speech_languages[] = {
    {"zh", "chinese"}, {"en", "english"}, {"ja", "japanese"}, {"ko", "korean"}, {"fr", "french"},
    {"de", "german"}, {"es", "spanish"}, {"pt", "portuguese"}, {"it", "italian"}, {"ru", "russian"}};

// Called only after syntax validation. Qwen uses the primary subtag.
static inline const char* ks_speech_language(const char* tag) {
    if (strcspn(tag, "-_") != 2) return NULL;
    for (size_t i = 0; i < sizeof(ks_speech_languages) / sizeof(*ks_speech_languages); ++i)
        if ((tag[0] | 32) == ks_speech_languages[i].code[0] && (tag[1] | 32) == ks_speech_languages[i].code[1])
            return ks_speech_languages[i].name;
    return NULL;
}

// RFC 5646 syntax only. Installed resources and the snapshot determine support.
// Normalize ASCII case and the locale-style underscore before comparing subtags.
static inline bool ks_speech_locale(const char* bytes, size_t size) {
    if (!size || size > 64) return false;
    char tag[65];
    for (size_t i = 0; i < size; ++i) {
        char c = bytes[i];
        if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
        if (c == '_') c = '-';
        if (c != '-' && !(c >= 'a' && c <= 'z') && !(c >= '0' && c <= '9')) return false;
        tag[i] = c;
    }
    tag[size] = 0;
    // Grandfathered forms outside the regular language-tag grammar.
    const char* const legacy[] = {"en-gb-oed", "i-ami", "i-bnn", "i-default", "i-enochian", "i-hak", "i-klingon",
                                  "i-lux", "i-mingo", "i-navajo", "i-pwn", "i-tao", "i-tay", "i-tsu",
                                  "sgn-be-fr", "sgn-be-nl", "sgn-ch-de"};
    for (size_t i = 0; i < sizeof(legacy) / sizeof(*legacy); ++i)
        if (!strcmp(tag, legacy[i])) return true;

    // At most 32 non-empty subtags fit in 64 bytes.
    const char* part[32];
    size_t n = 0;
    for (char* start = tag;;) {
        char* end = strchr(start, '-');
        if (end) *end = 0;
        if (!*start || strlen(start) > 8) return false;
        part[n++] = start;
        if (!end) break;
        start = end + 1;
    }
    if (!strcmp(part[0], "x")) return n > 1;
    const char* letters = "abcdefghijklmnopqrstuvwxyz";
    size_t primary = strlen(part[0]);
    if (primary < 2 || strspn(part[0], letters) != primary) return false;
    size_t i = 1;
    if (primary <= 3) {
        while (i < n && i <= 3 && strlen(part[i]) == 3 && strspn(part[i], letters) == 3) ++i;
    }
    if (i < n && strlen(part[i]) == 4 && strspn(part[i], letters) == 4) ++i;
    if (i < n && ((strlen(part[i]) == 2 && strspn(part[i], letters) == 2) ||
                  (strlen(part[i]) == 3 && strspn(part[i], "0123456789") == 3))) ++i;
    const size_t variants = i;
    while (i < n && (strlen(part[i]) >= 5 || (strlen(part[i]) == 4 && part[i][0] <= '9'))) {
        for (size_t j = variants; j < i; ++j)
            if (!strcmp(part[i], part[j])) return false;
        ++i;
    }
    bool seen[128] = {false};
    while (i < n) {
        if (strlen(part[i]) != 1) return false;
        unsigned key = (unsigned char)part[i++][0];
        if (key == 'x') return i < n;
        if (seen[key] || i == n || strlen(part[i]) == 1) return false;
        seen[key] = true;
        while (i < n && strlen(part[i]) > 1) ++i;
    }
    return true;
}
