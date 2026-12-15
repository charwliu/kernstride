/** @file
 * @brief F16 完整注意力的半精度归约、状态失败原子性与独立图比较。 */
#include <CommonCrypto/CommonDigest.h>
#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <print>
#include <stdexcept>
#include "../../src/cpu/f16_dot_internal.hpp"
#include "kernstride/attention.hpp"
namespace {
using namespace engine;
using namespace engine::cpu;
/** @brief 检查测试条件。 @param ok 条件。 @param text 失败信息。 */
void check(bool ok, const char* text) {
    if (!ok) {
        throw std::runtime_error(text);
    }
}
/** @brief 提取成功结果。 @tparam T 数据类型。 @param r 结果。 @return 数据。 */
template <class T>
T take(Result<T> r) {
    if (!r) {
        throw std::runtime_error(r.error().message);
    }
    return std::move(*r);
}
/** @brief 按类型读取明确数量元素。 @tparam T 类型。 @param in 流。 @param n 数量。 @return 独立数组。 */
template <class T>
std::vector<T> read(std::ifstream& in, size_t n) {
    std::vector<T> out(n);
    in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(n * sizeof(T)));
    check(bool(in), "Truncated fixture");
    return out;
}
/** @brief 检查 F16 配置限制、转换/累加溢出及失败原子性。 */
void unit() {
    KVCacheConfig config{1, 1, 32, 3, 0, 1.f, KVStorage::f16};
    config.math = AttentionMath::arm_f16;
    auto invalid = config;
    invalid.storage = KVStorage::bf16;
    check(!AttentionCache::create(invalid), "Reject non-F16 storage");
    invalid = config;
    invalid.window = 2;
    check(!AttentionCache::create(invalid), "Reject sliding ARM F16");
    invalid = config;
    invalid.math = static_cast<AttentionMath>(99);
    check(!AttentionCache::create(invalid), "Reject unknown math");
    auto cache = take(AttentionCache::create(config));
    std::array<float, 32> x{}, v{};
    x.fill(1.f);
    v.fill(2.f);
    check(take(cache.append(x, x, v)).values[0] == 2.f, "Single-token F16 attention");
    const auto before = take(cache.snapshot(KVOrder::physical));
    auto bad = x;
    bad[0] = 70000.f;
    check(!cache.append(bad, x, v), "Reject query conversion overflow");
    bad.fill(10000.f);
    check(!cache.append(bad, bad, v), "Reject F16 accumulation overflow");
    check(before == take(cache.snapshot(KVOrder::physical)), "Failed F16 math preserves cache");
    const int rounding = std::fegetround();
    check(std::fesetround(FE_DOWNWARD) == 0, "Set rounding");
    const auto refused = cache.append(x, x, v);
    check(std::fesetround(rounding) == 0, "Restore rounding");
    check(!refused, "Reject changed rounding mode");
    check(before == take(cache.snapshot(KVOrder::physical)), "Rounding failure preserves cache");
    AttentionInput input{x, x, v, 1, 1, 1, 1, 32, 0, 0, 0, 1.f, true, AttentionMath::arm_f16};
    const auto first = take(causal_gqa(input));
    check(first.probabilities == std::vector<float>{1.f}, "One probability");
    input.key_position = 1;
    input.query_position = 1;
    check(!causal_gqa(input), "Reject nonzero history start");
    check(bool(cache.reset()) && cache.metadata().next_position == 0, "Reset F16 cache");
    check(take(cache.append(x, x, v)).values == first.values, "Reset reproduces output");
}
/** @brief 核验固定夹具身份再逐位比较 QK、softmax、输出和缓存执行。 @param path 原始参考文件。 */
void reference(const char* path) {
    static_assert(std::endian::native == std::endian::little);
    std::ifstream in(path, std::ios::binary);
    check(bool(in), "Missing reference");
    std::vector<char> raw((std::istreambuf_iterator<char>(in)), {});
    std::array<unsigned char, CC_SHA256_DIGEST_LENGTH> digest{};
    check(raw.size() < UINT32_MAX, "Fixture size");
    CC_SHA256(raw.data(), static_cast<CC_LONG>(raw.size()), digest.data());
    const std::string_view hex = "0123456789abcdef";
    std::string sha;
    for (auto v : digest) {
        sha += hex[v >> 4];
        sha += hex[v & 15];
    }
    check(sha == "5a1b1b9df55aab527fb509752b2475460e7a2a8e7be5efade978349fbeeeaa96", "Fixture SHA-256");
    in.clear();
    in.seekg(0);
    const auto magic = read<char>(in, 8);
    check(std::string(magic.begin(), magic.end()) == "F16ATT01", "Fixture magic");
    check(read<uint32_t>(in, 1)[0] == 285, "Case count");
    size_t outputs = 0, probabilities = 0, dots = 0, cache_cases = 0;
    for (size_t i = 0; i < 285; ++i) {
        const auto h = read<uint32_t>(in, 6);
        const auto scale = read<float>(in, 1)[0];
        const auto dim = h[0], count = h[1], qh = h[2], kh = h[3], pad = h[4];
        check(dim > 0 && dim <= 256 && count > 0 && count <= 4096 && qh == 4 && kh == 2 &&
                  pad == (count + 255) / 256 * 256 && h[5] < 3,
              "Fixture shape");
        const auto q = read<float>(in, qh * dim), k = read<float>(in, count * kh * dim),
                   v = read<float>(in, count * kh * dim);
        const auto scores = read<float>(in, qh * pad), prob = read<float>(in, qh * pad),
                   expected = read<float>(in, qh * dim);
        AttentionInput input{q, k, v, 1, count, qh, kh, dim, count - 1, 0, 0, scale, true, AttentionMath::arm_f16};
        const auto actual = take(causal_gqa(input));
        for (size_t head = 0; head < qh; ++head) {
            for (size_t t = 0; t < count; ++t) {
                const float dot = detail::dot_f16_unchecked(
                    dim,
                    [&](size_t d) { return detail::half_round(q[head * dim + d]); },
                    [&](size_t d) { return detail::half_round(k[(t * kh + head / (qh / kh)) * dim + d]); });
                if (std::bit_cast<uint32_t>(dot) != std::bit_cast<uint32_t>(scores[head * pad + t])) {
                    std::println(stderr, "QK case={} head={} token={}", i, head, t);
                    check(false, "QK differs");
                }
                ++dots;
            }
            if (std::memcmp(actual.probabilities.data() + head * count, prob.data() + head * pad, count * 4) != 0) {
                std::println(stderr, "Softmax case={} head={}", i, head);
                check(false, "Probability differs");
            }
            for (size_t t = count; t < pad; ++t) {
                check(prob[head * pad + t] == 0.f, "Masked reference probability");
            }
            probabilities += count;
        }
        if (std::memcmp(actual.values.data(), expected.data(), expected.size() * 4) != 0) {
            std::println(stderr, "PV case={} dim={} count={}", i, dim, count);
            for (size_t j = 0; j < expected.size(); ++j) {
                if (std::bit_cast<uint32_t>(actual.values[j]) != std::bit_cast<uint32_t>(expected[j])) {
                    std::println(stderr, "index={} actual={:a} expected={:a}", j, actual.values[j], expected[j]);
                    break;
                }
            }
            check(false, "Attention output differs");
        }
        outputs += expected.size();
        if (count <= 33 && dim == 32) {
            KVCacheConfig config{qh, kh, dim, count, 0, scale, KVStorage::f16};
            config.math = AttentionMath::arm_f16;
            auto cache = take(AttentionCache::create(config));
            CachedAttentionOutput result;
            for (size_t t = 0; t < count; ++t) {
                result = take(cache.append(
                    q, std::span(k).subspan(t * kh * dim, kh * dim), std::span(v).subspan(t * kh * dim, kh * dim)));
            }
            check(std::memcmp(result.values.data(), expected.data(), expected.size() * 4) == 0,
                  "Cached attention differs");
            ++cache_cases;
        }
    }
    check(in.peek() == std::char_traits<char>::eof(), "Trailing data");
    std::println("F16 attention QK={} probabilities={} outputs={} cached_cases={} bitwise exact",
                 dots,
                 probabilities,
                 outputs,
                 cache_cases);
}
} // namespace
/** @brief 运行边界测试和可选固定外部参考检查。 @param argc 参数数。 @param argv 可选夹具。 @return 成功为零。 */
int main(int argc, char** argv) {
    try {
        check(argc <= 2, "Usage: f16-attention-tests [fixture]");
        unit();
        if (argc == 2) {
            reference(argv[1]);
        }
        std::println("PASS F16 attention arithmetic");
    }
    catch (const std::exception& e) {
        std::println(stderr, "{}", e.what());
        return 1;
    }
}
