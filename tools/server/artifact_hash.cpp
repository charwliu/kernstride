#include <CommonCrypto/CommonDigest.h>
#include "native.hpp"

namespace ks {
namespace {
    S hex(const unsigned char* b) {
        S s;
        for (int i = 0; i < 32; i++) {
            s += "0123456789abcdef"[b[i] / 16];
            s += "0123456789abcdef"[b[i] % 16];
        }
        return s;
    }
} // namespace

S sha(const S& s) {
    unsigned char b[32];
    CC_SHA256(s.data(), static_cast<CC_LONG>(s.size()), b);
    return hex(b);
}

S hash_file(const P& p, const std::function<void()>& probe) {
    if (probe) probe();
    std::ifstream f(p, std::ios::binary);
    std::vector<char> b(1024 * 1024);
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    while (f) {
        f.read(b.data(), static_cast<uint32_t>(b.size()));
        if (probe) probe();
        CC_SHA256_Update(&ctx, b.data(), static_cast<CC_LONG>(f.gcount()));
    }
    check(f.eof(), "file hash");
    unsigned char d[32];
    CC_SHA256_Final(d, &ctx);
    if (probe) probe();
    return hex(d);
}
} // namespace ks
