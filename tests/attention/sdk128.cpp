/** @file
 * @brief 固定128维注意力的独立组件、完整输出、GQA 与缓存提交边界验证。 */
#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstring>
#include <format>
#include <fstream>
#include <limits>
#include <print>
#include "../../src/cpu/attention_sdk128_internal.hpp"
#include "kernstride/attention.hpp"
#include "kernstride/mapped_file.hpp"
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#include <CommonCrypto/CommonDigest.h>

namespace {
using namespace engine;
using namespace engine::cpu;
/** @brief 检查条件。 @param ok 条件。 @param message 错误说明。 */
void check(bool ok, std::string_view message) {
    if (!ok) {
        throw std::runtime_error(std::string(message));
    }
}
/** @brief 提取结果。 @tparam T 结果类型。 @param r 结果。 @return 成功值。 */
template <class T>
T take(Result<T> r) {
    if (!r) {
        throw std::runtime_error(r.error().message);
    }
    return std::move(*r);
}
/** @brief 读取完整数组。 @tparam T 元素类型。 @param file 输入。 @param n 数量。 @return 数组。 */
template <class T>
std::vector<T> read(std::ifstream& file, size_t n) {
    std::vector<T> out(n);
    file.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(n * sizeof(T)));
    return out;
}
/** @brief 构造默认单查询输入。 @param q 查询。 @param k K。 @param v V。 @param h 头数。
 * @param d 维度。 @param n 历史数。 @return 完整历史末位置的注意力。 */
AttentionInput
input(std::span<const float> q, std::span<const float> k, std::span<const float> v, size_t h, size_t d, size_t n) {
    AttentionInput in;
    in.queries = q;
    in.keys = k;
    in.values = v;
    in.query_tokens = 1;
    in.key_tokens = n;
    in.query_heads = h;
    in.kv_heads = h;
    in.head_dim = d;
    in.query_position = n - 1;
    in.scale = 1.f / std::sqrt(128.f);
    in.capture_probabilities = true;
    in.math = AttentionMath::sdk_f32_128;
    return in;
}
/** @brief 验证 unsupported、GQA、批次/续接和失败不提交状态。 */
void unit() {
    static_assert(static_cast<int>(AttentionMath::sequential_f32) == 0 &&
                  static_cast<int>(AttentionMath::arm_f16) == 1);
    KVCacheConfig c;
    c.query_heads = 4;
    c.kv_heads = 2;
    c.head_dim = 128;
    c.context_capacity = 33;
    c.scale = 1.f / std::sqrt(128.f);
    c.storage = KVStorage::f32;
    c.math = AttentionMath::sdk_f32_128;
    for (auto d : {64, 256}) {
        auto x = c;
        x.head_dim = d;
        check(!AttentionCache::create(x), "unsupported dim");
    }
    for (auto storage : {KVStorage::bf16, KVStorage::f16}) {
        auto x = c;
        x.storage = storage;
        check(!AttentionCache::create(x), "unsupported storage");
    }
    {
        auto x = c;
        x.scale = 1;
        check(!AttentionCache::create(x), "unsupported scale");
    }
    {
        auto x = c;
        x.window = 16;
        check(!AttentionCache::create(x), "unsupported window");
    }
    {
        auto x = c;
        x.context_capacity = 4097;
        check(!AttentionCache::create(x), "unsupported capacity");
    }
    auto cache = take(AttentionCache::create(c));
    constexpr size_t count = 33, qrow = 512, krow = 256;
    std::vector<float> q(count * qrow), k(count * krow), v(count * krow);
    for (size_t i = 0; i < q.size(); ++i) {
        q[i] = float(int(i * 7 % 23) - 11) * .01f;
    }
    for (size_t i = 0; i < k.size(); ++i) {
        k[i] = float(int(i * 11 % 19) - 9) * .01f;
        v[i] = (i % krow < 128) ? 2.f : -3.f;
    }
    auto in = input(q, k, v, 4, 128, count);
    in.query_tokens = count;
    in.query_position = 0;
    in.kv_heads = 2;
    const auto batch = take(causal_gqa(in));
    for (size_t t = 0; t < count; ++t) {
        auto out = take(cache.append(std::span(q).subspan(t * qrow, qrow),
                                     std::span(k).subspan(t * krow, krow),
                                     std::span(v).subspan(t * krow, krow)));
        for (size_t i = 0; i < qrow; ++i) {
            check(std::bit_cast<uint32_t>(out.values[i]) == std::bit_cast<uint32_t>(batch.values[t * qrow + i]),
                  "batch/cache arithmetic differs");
            const float expected = i < 256 ? 2.f : -3.f;
            check(std::abs(out.values[i] - expected) < 32 * std::numeric_limits<float>::epsilon() * std::abs(expected),
                  "GQA head/value mapping");
        }
        for (size_t h = 0; h < 4; ++h) {
            for (size_t future = t + 1; future < count; ++future) {
                check(batch.probabilities[(t * 4 + h) * count + future] == 0, "future probability is masked");
            }
        }
    }
    const auto full = take(cache.snapshot());
    check(std::get<std::vector<float>>(full.keys) == k && std::get<std::vector<float>>(full.values) == v,
          "full F32 cache row order");
    check(!cache.append(std::span(q).first(qrow), std::span(k).first(krow), std::span(v).first(krow)),
          "capacity reject");
    check(take(cache.snapshot()) == full, "capacity failure changed state");
    check(bool(cache.reset()), "reset");
    const auto empty = take(cache.snapshot(KVOrder::physical));
    std::vector<float> huge(qrow, std::numeric_limits<float>::max()), huge_k(krow, std::numeric_limits<float>::max());
    check(!cache.append(huge, huge_k, std::span(v).first(krow)), "finite QK overflow rejected");
    check(take(cache.snapshot(KVOrder::physical)) == empty, "numerical failure changed physical state");
    check(std::fesetround(FE_DOWNWARD) == 0, "set rounding");
    const auto rejected = cache.append(std::span(q).first(qrow), std::span(k).first(krow), std::span(v).first(krow));
    check(std::fesetround(FE_TONEAREST) == 0, "restore rounding");
    check(!rejected, "rounding reject");
    check(take(cache.snapshot(KVOrder::physical)) == empty, "rounding failure changed physical state");
    in.key_position = 1;
    check(!causal_gqa(in), "nonzero history origin rejected");
}
/** @brief 检查完整冻结夹具，分别验证QK/PV和实际SDK概率下完整输出。 @param path 夹具。 */
void reference(const char* path) {
    static_assert(std::endian::native == std::endian::little);
    auto file_map = take(MappedFile::open(path));
    check(file_map->size() < UINT32_MAX, "fixture size");
    const auto bytes = file_map->slice(0, file_map->size());
    std::array<unsigned char, CC_SHA256_DIGEST_LENGTH> digest{};
    check(CC_SHA256(bytes.data(), static_cast<CC_LONG>(bytes.size()), digest.data()), "fixture hash");
    std::string hash;
    for (auto b : digest) {
        hash += std::format("{:02x}", b);
    }
    check(hash == "c1e8b9bfb35fbe94345ce8105378490a138999863608cb68d34fdc2e8839daa5", "attention fixture SHA");
    std::ifstream file(path, std::ios::binary);
    file.exceptions(std::ios::badbit | std::ios::failbit);
    const auto magic = read<char>(file, 8);
    check(std::string_view(magic.data(), 8) == "ATTF3201", "fixture magic");
    check(read<uint32_t>(file, 1)[0] == 120, "fixture count");
    constexpr double eps = std::numeric_limits<float>::epsilon(), tiny = std::numeric_limits<float>::denorm_min();
    size_t cases = 0, qk_count = 0, pv_count = 0;
    double largest_error = 0, largest_probability_error = 0;
    for (size_t c = 0; c < 120; ++c) {
        const auto header = read<uint32_t>(file, 3);
        const size_t h = header[0], d = header[1], n = header[2];
        check(h > 0 && h <= 10 && d > 0 && d <= 128 && n > 0 && n <= 4096, "fixture shape");
        const auto q = read<float>(file, h * d), k = read<float>(file, n * h * d), v = read<float>(file, n * h * d);
        const auto scores = read<float>(file, h * n), p = read<float>(file, h * n), expected = read<float>(file, h * d);
        for (const auto& x :
             {std::span(q), std::span(k), std::span(v), std::span(scores), std::span(p), std::span(expected)}) {
            check(std::ranges::all_of(x, [](float value) { return std::isfinite(value); }), "finite fixture");
        }
        auto in = input(q, k, v, h, d, n);
        if (d != 128) {
            check(!causal_gqa(in), "unsupported dim must not fall back");
            continue;
        }
        const auto out = take(causal_gqa(in));
        for (size_t head = 0; head < h; ++head) {
            const auto query = std::span(q).subspan(head * 128, 128), prob = std::span(p).subspan(head * n, n);
            for (size_t t = 0; t < n; ++t) {
                const float score =
                    detail::qk_sdk128_unchecked(query, std::span(k).subspan((t * h + head) * 128, 128), n, t);
                check(std::bit_cast<uint32_t>(score) == std::bit_cast<uint32_t>(scores[head * n + t]),
                      "QK exact same-input reference");
                const double error = std::abs(double(out.probabilities[head * n + t]) - prob[t]);
                check(error <= 8 * eps * prob[t] + 4 * tiny, "SDK probability component bound");
                largest_probability_error = std::max(largest_probability_error, error);
                ++qk_count;
            }
            const double operations = (n < 32 ? double(n) : std::ceil(double(n) / 4)) + 3;
            const double gamma = operations * eps / (1 - operations * eps);
            for (size_t dim = 0; dim < 128; ++dim) {
                auto load = [&](size_t t) { return v[(t * h + head) * 128 + dim]; };
                const float same_p = detail::pv_sdk128_unchecked(prob, load);
                check(std::bit_cast<uint32_t>(same_p) == std::bit_cast<uint32_t>(expected[head * 128 + dim]),
                      "PV exact with reference probabilities");
                double ideal = 0, mass = 0, reference_mass = 0, perturbation = 0;
                for (size_t t = 0; t < n; ++t) {
                    const double value = load(t), own = out.probabilities[head * n + t];
                    ideal += own * value;
                    mass += std::abs(own * value);
                    reference_mass += std::abs(double(prob[t]) * value);
                    perturbation += std::abs(own - prob[t]) * std::abs(value);
                }
                const float result = out.values[head * 128 + dim];
                check(std::abs(double(result) - ideal) <= gamma * mass + 4 * n * tiny,
                      "full attention independent F64 own-probability PV");
                const double error = std::abs(double(result) - expected[head * 128 + dim]);
                check(error <= perturbation + gamma * (mass + reference_mass) + 4 * n * tiny,
                      "full attention probability perturbation/rounding bound");
                largest_error = std::max(largest_error, error);
                ++pv_count;
            }
        }
        ++cases;
    }
    check(file.peek() == std::char_traits<char>::eof() && cases == 105 && qk_count == 404602 && pv_count == 72960,
          "complete reference scope");
    std::println("PASS SDK128 105 cases: QK {} / reference-P PV {} bit exact; full SDK attention max_abs={} "
                 "probability_max_abs={}",
                 qk_count,
                 pv_count,
                 largest_error,
                 largest_probability_error);
}
} // namespace
/** @brief 运行单元及可选参考。 @param argc 参数数。 @param argv 可选夹具。 @return 成功为零。 */
int main(int argc, char** argv) {
    try {
        check(argc == 1 || argc == 2, "optional reference fixture");
        unit();
        if (argc == 2) {
            reference(argv[1]);
        }
        std::println("PASS SDK128 GQA/cache/unsupported checks");
        return 0;
    }
    catch (const std::exception& error) {
        std::println(stderr, "{}", error.what());
        return 1;
    }
}
