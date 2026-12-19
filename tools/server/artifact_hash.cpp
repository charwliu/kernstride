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

S sha(const S& s, const std::function<void()>& probe) {
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    for (size_t i = 0; i < s.size(); i += 1 << 20) {
        probe();
        CC_SHA256_Update(&ctx, s.data() + i, static_cast<CC_LONG>(std::min<size_t>(s.size() - i, 1 << 20)));
    }
    unsigned char digest[32];
    CC_SHA256_Final(digest, &ctx);
    probe();
    return hex(digest);
}

S hash_patch(const P& path, uint64_t logical, const std::function<void()>& probe) {
    // Metal NoCopy requires page padding. Read the entire file, but only
    // include the worker's logical BF16 span in the digest.
    const uint64_t page = getpagesize();
    const auto padded = (logical + page - 1) / page * page;
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    probe();
    if (!input || input.tellg() != std::streamoff(padded)) {
        throw Error("media patch size", 503, "media_worker_failed");
    }
    input.seekg(0);
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    std::vector<char> buffer(std::min<uint64_t>(padded, 1 << 20));
    for (uint64_t i = 0; i < padded; i += buffer.size()) {
        auto size = std::min<uint64_t>(buffer.size(), padded - i);
        input.read(buffer.data(), size);
        probe();
        if (!input) throw Error("media patch read", 503, "media_worker_failed");
        CC_SHA256_Update(&ctx, buffer.data(), static_cast<CC_LONG>(std::min(size, logical - i)));
    }
    if (input.peek() != EOF || input.bad()) throw Error("media patch read", 503, "media_worker_failed");
    unsigned char digest[32];
    CC_SHA256_Final(digest, &ctx);
    probe();
    return hex(digest);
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
