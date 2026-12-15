/** @file
 * @brief 实际GPU完整注意力的固定外部参考、GQA、物理KV、提交边界及严格算术验证。
 */
#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstdio>
#include <format>
#include <fstream>
#include <limits>
#include <print>
#include "../../src/cpu/attention_sdk128_internal.hpp"
#include "kernstride/mapped_file.hpp"
#include "kernstride/metal_matvec.hpp"
#include "kernstride/metal_tensor.hpp"
#include "runtime.hpp"
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#include <CommonCrypto/CommonDigest.h>

namespace {
using namespace engine;
/** @brief 提取成功值。 @tparam T 类型。 @param r 结果。 @return 成功值。 */
template <class T>
T take(Result<T> r) {
    if (!r) {
        fail(r.error().code, r.error().message);
    }
    return std::move(*r);
}
/** @brief 比较完整原始位。 @param a 实际数组。 @param b 参考数组。 */
void exact(std::span<const float> a, std::span<const float> b) {
    require(a.size() == b.size(), ErrorCode::numerical, "attention complete size");
    for (size_t i = 0; i < a.size(); ++i) {
        require(std::bit_cast<uint32_t>(a[i]) == std::bit_cast<uint32_t>(b[i]),
                ErrorCode::numerical,
                std::format("attention bits {} actual {:08x} gold {:08x}",
                            i,
                            std::bit_cast<uint32_t>(a[i]),
                            std::bit_cast<uint32_t>(b[i])));
    }
}
/** @brief 读取固定二进制数组。 @tparam T 元素类型。 @param f 文件。 @param n 元素数。 @return 数组。 */
template <class T>
std::vector<T> read(std::ifstream& f, size_t n) {
    std::vector<T> values(n);
    f.read(reinterpret_cast<char*>(values.data()), values.size() * sizeof(T));
    return values;
}
/** @brief 在已装入历史后仅计算当前查询，保持全部QK/softmax/PV在GPU。
 * @param device 执行器。 @param cache 空缓存。 @param q 查询。 @param k 完整历史K。
 * @param v 完整历史V。 @param n 历史长度。 @return 常驻结果。
 */
gpu::MetalAttentionOutput evaluate(gpu::MetalMatvec& device, gpu::MetalAttentionCache& cache, std::span<const float> q,
                                   std::span<const float> k, std::span<const float> v, size_t n) {
    const auto width = k.size() / n;
    if (n > 1) {
        auto pk = take(device.upload_vector(k.first((n - 1) * width)));
        auto pv = take(device.upload_vector(v.first((n - 1) * width)));
        auto loaded = device.load_attention_prefix(cache, pk, pv, n - 1);
        if (!loaded) {
            fail(loaded.error().code, loaded.error().message);
        }
    }
    auto dq = take(device.upload_vector(q));
    auto dk = take(device.upload_vector(k.last(width))), dv = take(device.upload_vector(v.last(width)));
    return take(device.append_causal_attention(cache, dq, dk, dv));
}
/** @brief 核对全部概率、GPU自身概率下的PV严格位及独立F64加权误差。
 * @param p 概率。 @param scores QK。 @param output GPU PV。 @param v 完整历史V。
 * @param heads 查询头。 @param kv KV头。 @param n 历史长度。
 */
void own_probabilities(std::span<const float> p, std::span<const float> scores, std::span<const float> output,
                       std::span<const float> v, size_t heads, size_t kv, size_t n) {
    constexpr double eps = std::numeric_limits<float>::epsilon(), tiny = std::numeric_limits<float>::denorm_min();
    for (size_t h = 0; h < heads; ++h) {
        const auto row = p.subspan(h * n, n), s = scores.subspan(h * n, n);
        const double maximum = *std::ranges::max_element(s);
        double sum = 0, total = 0;
        for (float x : s) {
            sum += std::exp(double(x) - maximum);
        }
        for (size_t t = 0; t < n; ++t) {
            require(std::isfinite(row[t]) && row[t] >= 0 && row[t] <= 1,
                    ErrorCode::numerical,
                    "GPU probability finite/range");
            const double ideal = std::exp(double(s[t]) - maximum) / sum;
            // 四路F32顺序和的保守前向界；逐项外部参考另用更紧的固定门限。
            const double bound = (std::ceil(double(n) / 4) + 12) * eps;
            require(std::abs(double(row[t]) - ideal) <= bound * ideal + 4 * tiny,
                    ErrorCode::numerical,
                    "GPU probability independent F64 bound");
            total += row[t];
        }
        require(std::abs(total - 1) <= (std::ceil(double(n) / 4) + 12) * eps,
                ErrorCode::numerical,
                "GPU probability complete sum");
        for (size_t d = 0; d < 128; ++d) {
            const auto load = [&](size_t t) { return v[(t * kv + h / (heads / kv)) * 128 + d]; };
            const float expected = cpu::detail::pv_sdk128_unchecked(row, load);
            exact(output.subspan(h * 128 + d, 1), std::span(&expected, 1));
            double ideal = 0, mass = 0;
            for (size_t t = 0; t < n; ++t) {
                const double product = double(row[t]) * load(t);
                ideal += product;
                mass += std::abs(product);
            }
            const double operations = (n < 32 ? double(n) : std::ceil(double(n) / 4)) + 3;
            const double gamma = operations * eps / (1 - operations * eps);
            require(std::abs(double(output[h * 128 + d]) - ideal) <= gamma * mass + 4 * n * tiny,
                    ErrorCode::numerical,
                    "GPU PV independent F64 weighted bound");
        }
    }
}
/** @brief 检查外部120样本中所有105个适用128维样本，不重算或替换固定参考。
 * @param library 新库。 @param fixture 原始固定参考。 @param capture 可选新输出目录。
 */
void reference(const std::filesystem::path& library, const std::filesystem::path& fixture,
               const std::filesystem::path& capture) {
    if (!capture.empty()) {
        require(std::filesystem::create_directory(capture), ErrorCode::io, "attention new capture directory");
    }
    auto mapping = take(MappedFile::open(fixture));
    require(mapping->size() < UINT32_MAX, ErrorCode::bounds, "attention fixture size");
    auto bytes = mapping->slice(0, mapping->size());
    std::array<unsigned char, CC_SHA256_DIGEST_LENGTH> digest{};
    CC_SHA256(bytes.data(), CC_LONG(bytes.size()), digest.data());
    std::string hash;
    for (auto byte : digest) {
        hash += std::format("{:02x}", byte);
    }
    require(hash == "c1e8b9bfb35fbe94345ce8105378490a138999863608cb68d34fdc2e8839daa5",
            ErrorCode::invalid_format,
            "attention fixed original SHA");
    std::ifstream f(fixture, std::ios::binary);
    f.exceptions(std::ios::badbit | std::ios::failbit);
    const auto magic = read<char>(f, 8);
    require(std::string_view(magic.data(), 8) == "ATTF3201" && read<uint32_t>(f, 1)[0] == 120,
            ErrorCode::invalid_format,
            "attention fixture header");
    auto device = take(gpu::MetalMatvec::create(library));
    size_t cases = 0, qk_values = 0, pv_values = 0;
    double max_probability_error = 0, max_output_error = 0;
    constexpr double eps = std::numeric_limits<float>::epsilon(), tiny = std::numeric_limits<float>::denorm_min();
    for (size_t c = 0; c < 120; ++c) {
        const auto shape = read<uint32_t>(f, 3);
        const size_t h = shape[0], d = shape[1], n = shape[2];
        require(h && h <= 10 && d && d <= 128 && n && n <= 4096, ErrorCode::invalid_format, "attention fixture shape");
        const auto q = read<float>(f, h * d), k = read<float>(f, n * h * d), v = read<float>(f, n * h * d);
        const auto scores = read<float>(f, h * n), probabilities = read<float>(f, h * n), gold = read<float>(f, h * d);
        if (d != 128) {
            continue;
        }
        auto cache = take(device.create_attention_cache(h, h, n));
        auto result = evaluate(device, cache, q, k, v, n);
        const auto own_scores = take(device.download(result.scores));
        const auto own_p = take(device.download(result.probabilities)), own_v = take(device.download(result.values));
        if (!capture.empty()) {
            for (auto entry : {std::pair{"scores", std::span(own_scores)},
                               {"probabilities", std::span(own_p)},
                               {"values", std::span(own_v)}}) {
                const auto path = capture / std::format("case-{}-{}.f32", c, entry.first);
                std::ofstream out(path, std::ios::binary);
                out.exceptions(std::ios::badbit | std::ios::failbit);
                out.write(reinterpret_cast<const char*>(entry.second.data()), entry.second.size_bytes());
                out.close();
            }
        }
        exact(own_scores, scores);
        for (size_t i = 0; i < own_p.size(); ++i) {
            const double error = std::abs(double(own_p[i]) - probabilities[i]);
            require(error <= 8 * eps * probabilities[i] + 4 * tiny,
                    ErrorCode::numerical,
                    std::format("attention external probability case {} index {} error {} bound {}",
                                c,
                                i,
                                error,
                                8 * eps * probabilities[i] + 4 * tiny));
            max_probability_error = std::max(max_probability_error, error);
        }
        own_probabilities(own_p, own_scores, own_v, v, h, h, n);
        for (size_t head = 0; head < h; ++head) {
            const double operations = (n < 32 ? double(n) : std::ceil(double(n) / 4)) + 3;
            const double gamma = operations * eps / (1 - operations * eps);
            for (size_t dim = 0; dim < 128; ++dim) {
                double perturbation = 0, mass = 0;
                for (size_t t = 0; t < n; ++t) {
                    const double value = v[(t * h + head) * 128 + dim];
                    perturbation +=
                        std::abs(double(own_p[head * n + t]) - probabilities[head * n + t]) * std::abs(value);
                    mass += (double(own_p[head * n + t]) + probabilities[head * n + t]) * std::abs(value);
                }
                const double error = std::abs(double(own_v[head * 128 + dim]) - gold[head * 128 + dim]);
                require(error <= perturbation + gamma * mass + 4 * n * tiny,
                        ErrorCode::numerical,
                        "attention complete external PV perturbation bound");
                max_output_error = std::max(max_output_error, error);
            }
        }
        const auto snapshot = take(device.snapshot_attention(cache, true));
        exact(snapshot.keys, k);
        exact(snapshot.values, v);
        require(snapshot.size == n, ErrorCode::numerical, "attention final KV position");
        qk_values += scores.size();
        pv_values += gold.size();
        ++cases;
    }
    require(f.peek() == std::char_traits<char>::eof() && cases == 105 && qk_values == 404602 && pv_values == 72960,
            ErrorCode::invalid_format,
            "attention complete external coverage");
    require(device.resident_bytes() == 0, ErrorCode::numerical, "attention reference charge leak");
    std::println("PASS GPU attention external105 QK404602 exact /own-P PV72960 exact /complete probabilities and "
                 "external PV bounds; probability_max_abs={} output_max_abs={}",
                 max_probability_error,
                 max_output_error);
}
/** @brief GQA流式33步、物理尾槽、容量拒绝、reset=fresh、极端概率及次正规PV。
 * @param library 新库。
 */
void streaming(const std::filesystem::path& library) {
    auto device = take(gpu::MetalMatvec::create(library));
    auto cache = take(device.create_attention_cache(4, 2, 33));
    tensor::Graph graph;
    const auto input = [&](DType dtype, std::initializer_list<uint64_t> axes) {
        return take(graph.input(take(tensor::Layout::contiguous(dtype, axes))));
    };
    const auto query = input(DType::f32, {1, 4, 128});
    const auto keys = input(DType::f32, {33, 2, 128}), vals = input(DType::f32, {33, 2, 128});
    const auto pk = input(DType::f32, {1, 2, 128}), pv = input(DType::f32, {1, 2, 128});
    const auto pos = input(DType::u32, {1});
    const auto out = take(graph.causal_attention(query,
                                                 {keys, vals, pk, pv, pos},
                                                 tensor::sdk128_attention_scale,
                                                 DType::f32,
                                                 tensor::AttentionMath::sdk_f32_128));
    require(graph.output(out).has_value(), ErrorCode::invalid_argument, "Tiny Tensor attention output");
    auto tensor_device = take(gpu::MetalTensorDevice::create(library, 4u << 20));
    auto direct = take(tensor_device.compile(graph, {65536}));
    uint32_t at = 0;
    std::vector<float> graph_keys(33 * 256, std::numeric_limits<float>::quiet_NaN());
    auto graph_values = graph_keys;
    std::vector<float> history_k, history_v;
    std::vector<float> q(512), k(256), v(256), saved;
    const std::array bindings{std::as_bytes(std::span(q)),
                              std::as_bytes(std::span(graph_keys)),
                              std::as_bytes(std::span(graph_values)),
                              std::as_bytes(std::span(k)),
                              std::as_bytes(std::span(v)),
                              std::as_bytes(std::span(&at, 1))};
    for (size_t t = 0; t < 33; ++t) {
        for (size_t i = 0; i < q.size(); ++i) {
            q[i] = float(int((i * 11 + t) % 29) - 14) / 8;
        }
        for (size_t i = 0; i < k.size(); ++i) {
            k[i] = float(int((i * 7 + t) % 31) - 15) / 16;
            v[i] = float(int((i * 13 + t) % 37) - 18) / 8;
        }
        history_k.insert(history_k.end(), k.begin(), k.end());
        history_v.insert(history_v.end(), v.begin(), v.end());
        auto dq = take(device.upload_vector(q)), dk = take(device.upload_vector(k)), dv = take(device.upload_vector(v));
        auto result = take(device.append_causal_attention(cache, dq, dk, dv));
        const auto p = take(device.download(result.probabilities)), scores = take(device.download(result.scores));
        const auto values = take(device.download(result.values));
        at = static_cast<uint32_t>(t);
        const auto tensor_output = take(direct.execute(bindings));
        require(tensor_output.size() == 1 &&
                    std::ranges::equal(tensor_output.front(), std::as_bytes(std::span(values))),
                ErrorCode::numerical,
                "Tiny Tensor attention direct exact");
        std::ranges::copy(k, graph_keys.begin() + t * k.size());
        std::ranges::copy(v, graph_values.begin() + t * v.size());
        own_probabilities(p, scores, values, history_v, 4, 2, t + 1);
        for (size_t h = 0; h < 4; ++h) {
            for (size_t row = 0; row <= t; ++row) {
                const float expected =
                    cpu::detail::qk_sdk128_unchecked(std::span(q).subspan(h * 128, 128),
                                                     std::span(history_k).subspan((row * 2 + h / 2) * 128, 128),
                                                     t + 1,
                                                     row);
                exact(std::span(scores).subspan(h * (t + 1) + row, 1), std::span(&expected, 1));
            }
        }
        const auto physical = take(device.snapshot_attention(cache, true));
        exact(std::span(physical.keys).first(history_k.size()), history_k);
        exact(std::span(physical.values).first(history_v.size()), history_v);
        for (size_t i = history_k.size(); i < physical.keys.size(); ++i) {
            require(std::bit_cast<uint32_t>(physical.keys[i]) == 0 && std::bit_cast<uint32_t>(physical.values[i]) == 0,
                    ErrorCode::numerical,
                    "attention physical tail zero");
        }
        if (t == 32) {
            saved = values;
            const auto charge = device.resident_bytes();
            require(!device.append_causal_attention(cache, dq, dk, dv) && !device.failed() && cache.size() == 33 &&
                        device.resident_bytes() == charge,
                    ErrorCode::numerical,
                    "attention capacity refusal state");
            const auto after = take(device.snapshot_attention(cache, true));
            exact(after.keys, physical.keys);
            exact(after.values, physical.values);
        }
    }
    at = 33;
    const auto invalid = direct.execute(bindings);
    require(
        !invalid && invalid.error().code == ErrorCode::numerical, ErrorCode::numerical, "Tiny Tensor attention bounds");
    require(bool(device.reset_attention_cache(cache)) && cache.size() == 0, ErrorCode::numerical, "attention reset");
    const auto empty = take(device.snapshot_attention(cache, true));
    for (const auto& row : {std::span(empty.keys), std::span(empty.values)}) {
        for (float x : row) {
            require(std::bit_cast<uint32_t>(x) == 0, ErrorCode::numerical, "attention reset all physical slots");
        }
    }
    auto replay = evaluate(device, cache, q, history_k, history_v, 33);
    exact(take(device.download(replay.values)), saved);
    auto fresh = take(device.create_attention_cache(4, 2, 33));
    auto again = evaluate(device, fresh, q, history_k, history_v, 33);
    exact(take(device.download(again.values)), saved);
    const auto reset_kv = take(device.snapshot_attention(cache, true));
    const auto fresh_kv = take(device.snapshot_attention(fresh, true));
    exact(reset_kv.keys, fresh_kv.keys);
    exact(reset_kv.values, fresh_kv.values);
    for (size_t n : {2, 3, 4, 7, 31, 32, 33, 129, 1025, 4096}) {
        std::vector<float> eq(128), ek(n * 128), ev(n * 128);
        eq[0] = std::sqrt(128.f);
        constexpr std::array<float, 12> tails{0, -1e-30f, -1, -69, -80, -87, -88, -90, -100, -103, -104, -1000};
        for (size_t t = 0; t < n; ++t) {
            ek[t * 128] = tails[t % tails.size()];
            for (size_t d = 0; d < 128; ++d) {
                ev[t * 128 + d] = (d % 2 ? -1.f : 1.f) * std::ldexp(1.f, 100);
            }
            ev[t * 128] = std::bit_cast<float>(uint32_t((t % 2 ? 0x80000000u : 0) | (t % 19 + 1)));
        }
        auto edge = take(device.create_attention_cache(1, 1, n));
        auto output = evaluate(device, edge, eq, ek, ev, n);
        own_probabilities(take(device.download(output.probabilities)),
                          take(device.download(output.scores)),
                          take(device.download(output.values)),
                          ev,
                          1,
                          1,
                          n);
    }
    for (size_t n : {1, 3, 4, 31, 32, 33}) {
        std::vector<float> eq(128, -std::numeric_limits<float>::denorm_min()), ek(n * 128, .25f), ev(n * 128);
        auto edge = take(device.create_attention_cache(1, 1, n));
        auto output = evaluate(device, edge, eq, ek, ev, n);
        const auto scores = take(device.download(output.scores));
        for (size_t t = 0; t < n; ++t) {
            const float expected = cpu::detail::qk_sdk128_unchecked(eq, std::span(ek).subspan(t * 128, 128), n, t);
            exact(std::span(scores).subspan(t, 1), std::span(&expected, 1));
        }
    }
    {
        std::vector<float> eq(128), ek(256), ev(256);
        eq[0] = std::sqrt(128.f);
        ek[128] = -100;
        ev[128] = std::ldexp(1.f, 120);
        auto edge = take(device.create_attention_cache(1, 1, 2));
        auto output = evaluate(device, edge, eq, ek, ev, 2);
        const auto p = take(device.download(output.probabilities)), values = take(device.download(output.values));
        require(p[1] > 0 && p[1] < std::numeric_limits<float>::min() && values[0] > 0,
                ErrorCode::numerical,
                "attention rare subnormal probability must survive into normal PV");
        own_probabilities(p, take(device.download(output.scores)), values, ev, 1, 1, 2);
    }
    std::println("PASS GPU attention GQA33 /all physical KV /capacity no mutation /reset=fresh /10 extreme histories "
                 "through4096 /subnormal PV");
    std::println("PASS GPU attention QK six signed-zero/underflow dispatch boundaries /subnormal probability times "
                 "large V survives");
}
/** @brief 所有权、形状、移动、预算、舍入、真实数值失败和旧库能力。
 * @param library 新库。 @param old 可选旧库。
 */
void contracts(const std::filesystem::path& library, const std::filesystem::path& old) {
    auto device = take(gpu::MetalMatvec::create(library));
    require(device.has_attention_kernel(), ErrorCode::unsupported, "attention complete kernel required");
    for (auto heads : {std::array<uint32_t, 3>{0, 1, 1}, {1, 0, 1}, {3, 2, 1}, {1, 1, 0}, {1, 1, 4097}}) {
        require(!device.create_attention_cache(heads[0], heads[1], heads[2]) && !device.failed(),
                ErrorCode::numerical,
                "attention invalid geometry healthy");
    }
    auto cache = take(device.create_attention_cache(1, 1, 2));
    auto x = take(device.upload_vector(std::array<float, 128>{}));
    auto short_x = take(device.upload_vector(std::array{0.f}));
    auto other = take(gpu::MetalMatvec::create(library));
    auto foreign = take(other.upload_vector(std::array<float, 128>{}));
    auto foreign_cache = take(other.create_attention_cache(1, 1, 2));
    const auto bytes = device.resident_bytes();
    require(!device.append_causal_attention(cache, foreign, x, x) &&
                !device.append_causal_attention(cache, x, foreign, x) &&
                !device.append_causal_attention(cache, x, x, foreign) &&
                !device.append_causal_attention(foreign_cache, x, x, x) &&
                !device.append_causal_attention(cache, short_x, x, x) &&
                !device.append_causal_attention(cache, x, short_x, x) &&
                !device.append_causal_attention(cache, x, x, short_x) && !device.reset_attention_cache(foreign_cache) &&
                !device.snapshot_attention(foreign_cache) && !device.load_attention_prefix(cache, foreign, x, 1) &&
                !device.load_attention_prefix(cache, x, x, 3) && !device.load_attention_prefix(cache, x, short_x, 1) &&
                cache.size() == 0 && !device.failed() && device.resident_bytes() == bytes,
            ErrorCode::numerical,
            "attention ownership/shape refusal state");
    const int previous = std::fegetround();
    require(std::fesetround(FE_DOWNWARD) == 0, ErrorCode::unsupported, "attention change rounding");
    const bool rejected = !device.append_causal_attention(cache, x, x, x);
    require(std::fesetround(previous) == 0 && rejected && !device.failed() && cache.size() == 0,
            ErrorCode::numerical,
            "attention rounding preflight");
    auto moved = std::move(device);
    auto output = take(moved.append_causal_attention(cache, x, x, x));
    require(!device.append_causal_attention(cache, x, x, x) && !moved.load_attention_prefix(cache, x, x, 1),
            ErrorCode::numerical,
            "attention moved executor/nonempty prefix");
    auto moved_cache = std::move(cache);
    require(!cache.valid() && !moved.append_causal_attention(cache, x, x, x) && moved_cache.size() == 1,
            ErrorCode::numerical,
            "attention moved cache");
    for (uint64_t budget : {3083, 3084}) {
        auto tight = take(gpu::MetalMatvec::create(library, budget));
        auto c = take(tight.create_attention_cache(1, 1, 1));
        auto q = take(tight.upload_vector(std::array<float, 128>{}));
        auto k = take(tight.upload_vector(std::array<float, 128>{}));
        auto v = take(tight.upload_vector(std::array<float, 128>{}));
        auto result = tight.append_causal_attention(c, q, k, v);
        require(bool(result) == (budget == 3084) && !tight.failed() && c.size() == (budget == 3084 ? 1 : 0),
                ErrorCode::numerical,
                "attention exact output/status budget");
        result = std::unexpected(Error{ErrorCode::bounds, "release outputs"});
        require(tight.resident_bytes() == 2560, ErrorCode::numerical, "attention temporary/output budget returned");
    }
    auto tiny = take(gpu::MetalMatvec::create(library, 1023));
    require(!tiny.create_attention_cache(1, 1, 1) && !tiny.failed() && tiny.resident_bytes() == 0,
            ErrorCode::numerical,
            "attention whole KV preflight budget");
    auto failed = take(gpu::MetalMatvec::create(library));
    auto c = take(failed.create_attention_cache(1, 1, 1));
    std::array<float, 128> maximum{};
    maximum.fill(std::numeric_limits<float>::max());
    auto large = take(failed.upload_vector(maximum));
    auto zero = take(failed.upload_vector(std::array<float, 128>{}));
    const auto charged = failed.resident_bytes();
    auto bad = failed.append_causal_attention(c, large, large, zero);
    require(!bad && bad.error().code == ErrorCode::numerical && failed.failed() && c.size() == 0 &&
                failed.resident_bytes() == charged && !failed.snapshot_attention(c, true) &&
                !failed.reset_attention_cache(c) && !failed.load_attention_prefix(c, zero, zero, 1) &&
                !failed.download(large) && !failed.append_causal_attention(c, zero, zero, zero),
            ErrorCode::numerical,
            "attention actual GPU overflow/context isolation/no hidden failed state");
    if (!old.empty()) {
        auto legacy = take(gpu::MetalMatvec::create(old));
        require(!legacy.has_attention_kernel() && !legacy.create_attention_cache(1, 1, 1) && !legacy.failed() &&
                    legacy.resident_bytes() == 0,
                ErrorCode::numerical,
                "attention old library capability refusal");
    }
    std::println("PASS GPU attention ownership/shape/move/rounding /3083 reject3084 success /whole-KV budget /actual "
                 "overflow isolation /old library");
}
} // namespace
/** @brief 运行实际GPU测试与可选固定参考。 @param argc 参数数。 @param argv 库、可选参考及旧库。
 * @return 成功为零。
 */
int main(int argc, char** argv) {
    try {
        require(argc >= 2 && argc <= 5, ErrorCode::invalid_argument, "LIBRARY [FIXTURE [OLD_LIBRARY [NEW_CAPTURE]]]");
        contracts(argv[1], argc >= 4 ? argv[3] : "");
        streaming(argv[1]);
        if (argc >= 3) {
            reference(argv[1], argv[2], argc == 5 ? argv[4] : "");
        }
        require(std::fflush(stdout) == 0, ErrorCode::io, "attention flush GPU results before image inventory");
        engine::test::gpu_runtime_identity(KS_EXPECTED_LLVM_ROOT);
        return 0;
    }
    catch (const Failure& error) {
        std::println(stderr, "{}", error.what());
        return 1;
    }
    catch (const std::exception& error) {
        std::println(stderr, "{}", error.what());
        return 1;
    }
}
#pragma clang diagnostic pop
