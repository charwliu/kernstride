/** @file
 * @brief 实际GPU的256维F16完整注意力、原始KV、延迟提交及严格CPU参考检查。 */
#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <format>
#include <fstream>
#include <print>
#include "../../src/cpu/f16_dot_internal.hpp"
#include "kernstride/attention.hpp"
#include "kernstride/metal_matvec.hpp"
#include "kernstride/metal_tensor.hpp"
#include "kernstride/quant.hpp"
#include "runtime.hpp"
namespace {
using namespace engine;
/** @brief 提取成功结果。 @tparam T 值类型。 @param r 结果。 @return 成功值。 */
template <class T>
T take(Result<T> r) {
    if (!r) {
        fail(r.error().code, r.error().message);
    }
    return std::move(*r);
}
/** @brief 检查无值结果。 @param r 结果。 */
void take(Result<void> r) {
    if (!r) {
        fail(r.error().code, r.error().message);
    }
}
/** @brief 全数组逐位比较。 @param a 实际。 @param b 参考。 @param label 阶段。 */
void exact(std::span<const float> a, std::span<const float> b, std::string_view label) {
    require(a.size() == b.size(), ErrorCode::numerical, "F16 attention shape");
    for (size_t i = 0; i < a.size(); ++i) {
        require(std::bit_cast<uint32_t>(a[i]) == std::bit_cast<uint32_t>(b[i]),
                ErrorCode::numerical,
                std::format("F16 attention {} index{} actual={:08x} cpu={:08x}",
                            label,
                            i,
                            std::bit_cast<uint32_t>(a[i]),
                            std::bit_cast<uint32_t>(b[i])));
    }
}
/** @brief 保存完整原始数组。 @tparam T 元素。 @param p 文件。 @param x 数组。 */
template <class T>
void save(const std::filesystem::path& p, const std::vector<T>& x) {
    std::ofstream f(p, std::ios::binary);
    f.write(reinterpret_cast<const char*>(x.data()), std::streamsize(x.size() * sizeof(T)));
    f.close();
    require(bool(f), ErrorCode::io, "F16 capture close");
}
/** @brief 固定LCG、不同指数及符号的可重建输入。 @param n 元素数。 @param seed 递推种子。 @return F32输入。 */
std::vector<float> inputs(size_t n, uint32_t& seed) {
    std::vector<float> x(n);
    for (auto& v : x) {
        seed = seed * 1664525u + 1013904223u;
        v = std::bit_cast<float>((seed & 0x807fffffu) | ((120u + ((seed >> 24) % 7)) << 23));
    }
    return x;
}
/** @brief 验证原始F16快照，包括有效前缀和未提交的物理零槽。
 * @param snapshot 实际。 @param k 全部输入键。 @param v 全部输入值。 @param tokens 已提交数。 */
void kv_exact(const gpu::MetalF16AttentionSnapshot& snapshot, std::span<const float> k, std::span<const float> v,
              uint32_t tokens) {
    require(snapshot.size == tokens && snapshot.keys.size() == snapshot.values.size() &&
                snapshot.keys.size() >= k.size() && k.size() == v.size(),
            ErrorCode::numerical,
            "F16 KV snapshot shape");
    for (size_t i = 0; i < snapshot.keys.size(); ++i) {
        const uint16_t ek = i < k.size() ? cpu::f32_to_f16(k[i]) : 0, ev = i < v.size() ? cpu::f32_to_f16(v[i]) : 0;
        require(
            snapshot.keys[i] == ek && snapshot.values[i] == ev, ErrorCode::numerical, "F16 complete physical KV bits");
    }
}
/** @brief 24种历史长度、GQA完整分数/概率/PV和物理F16缓存的原始位。
 * @param lib 库。 @param out 可选新采集目录。 */
void arithmetic(const std::filesystem::path& lib, const std::filesystem::path& out) {
    auto g = take(gpu::MetalMatvec::create(lib));
    require(g.has_f16_attention_kernel() && g.f16_attention_math_profile() == gpu::metal_f16_attention_math_profile,
            ErrorCode::unsupported,
            "F16 attention capability/profile");
    if (!out.empty()) {
        require(std::filesystem::create_directory(out), ErrorCode::io, "F16 new capture");
    }
    constexpr std::array<uint32_t, 24> lengths{1,   2,   3,   4,   13,  31,  32,   33,   127,  128,  129,  255,
                                               256, 257, 383, 511, 512, 513, 1023, 1024, 2047, 2048, 4095, 4096};
    constexpr uint32_t qh = 4, kh = 2, width = kh * 256;
    constexpr uint32_t capacity = lengths.back();
    tensor::Graph graph;
    const auto input = [&](DType dtype, std::initializer_list<uint64_t> axes) {
        return take(graph.input(take(tensor::Layout::contiguous(dtype, axes))));
    };
    const auto query = input(DType::f16, {1, qh, 256});
    const auto keys = input(DType::f16, {capacity, kh, 256}), values = input(DType::f16, {capacity, kh, 256});
    const auto pending_keys = input(DType::f16, {1, kh, 256}), pending_values = input(DType::f16, {1, kh, 256});
    const auto at = input(DType::u32, {1});
    const auto output = take(graph.causal_attention(query,
                                                    {keys, values, pending_keys, pending_values, at},
                                                    tensor::qwen_arm_attention_scale,
                                                    DType::f32,
                                                    tensor::AttentionMath::qwen_arm_f16));
    take(graph.output(output));
    auto tensors = take(gpu::MetalTensorDevice::create(lib, 64u << 20));
    auto direct = take(tensors.compile(graph, {4u << 20}));
    std::vector<uint16_t> host_q(qh * 256), host_k(capacity * width), host_v(capacity * width), next_k(width),
        next_v(width);
    uint32_t position = 0;
    const std::array bindings{std::as_bytes(std::span(host_q)),
                              std::as_bytes(std::span(host_k)),
                              std::as_bytes(std::span(host_v)),
                              std::as_bytes(std::span(next_k)),
                              std::as_bytes(std::span(next_v)),
                              std::as_bytes(std::span(&position, 1))};
    size_t index = 0;
    for (const auto count : lengths) {
        uint32_t seed = 7919 + count * 17;
        auto q = inputs(qh * 256, seed), k = inputs(count * width, seed), v = inputs(count * width, seed);
        q[0] = -0.f;
        k[0] = -0x1p-24f;
        v[0] = 0x1p-24f;
        auto cpu = take(cpu::causal_gqa({.queries = q,
                                         .keys = k,
                                         .values = v,
                                         .query_tokens = 1,
                                         .key_tokens = count,
                                         .query_heads = qh,
                                         .kv_heads = kh,
                                         .head_dim = 256,
                                         .query_position = count - 1,
                                         .scale = .0625f,
                                         .capture_probabilities = true,
                                         .math = cpu::AttentionMath::arm_f16}));
        position = count - 1;
        const auto prefix = size_t(position) * width;
        std::ranges::transform(q, host_q.begin(), cpu::f32_to_f16);
        std::ranges::transform(std::span(k).first(prefix), host_k.begin(), cpu::f32_to_f16);
        std::ranges::transform(std::span(v).first(prefix), host_v.begin(), cpu::f32_to_f16);
        std::ranges::transform(std::span(k).last(width), next_k.begin(), cpu::f32_to_f16);
        std::ranges::transform(std::span(v).last(width), next_v.begin(), cpu::f32_to_f16);
        // 当前槽与未来历史均须通过因果裁剪排除。
        std::fill(host_k.begin() + prefix, host_k.end(), 0x7e00u);
        std::fill(host_v.begin() + prefix, host_v.end(), 0x7e00u);
        const auto graph_output = take(direct.execute(bindings));
        require(graph_output.size() == 1 &&
                    std::ranges::equal(graph_output.front(), std::as_bytes(std::span(cpu.values))),
                ErrorCode::numerical,
                std::format("Qwen ARM F16 Tensor output at length {}", count));
        std::vector<float> scores(qh * count);
        for (size_t h = 0; h < qh; ++h) {
            for (size_t t = 0; t < count; ++t) {
                scores[h * count + t] =
                    cpu::detail::dot_f16_unchecked(
                        256,
                        [&](size_t d) { return cpu::detail::half_round(q[h * 256 + d]); },
                        [&](size_t d) { return cpu::detail::half_round(k[(t * kh + h / (qh / kh)) * 256 + d]); }) *
                    .0625f;
            }
        }
        {
            auto cache = take(g.create_f16_attention_cache(qh, kh, count));
            require(g.resident_bytes() == uint64_t(count) * width * 4,
                    ErrorCode::numerical,
                    "F16 cache real two-byte accounting");
            if (count > 1) {
                auto pk = take(g.upload_vector(std::span(k).first((count - 1) * width))),
                     pv = take(g.upload_vector(std::span(v).first((count - 1) * width)));
                take(g.load_f16_attention_prefix(cache, pk, pv, count - 1));
                exact(take(g.download(pk)), std::span(k).first((count - 1) * width), "prefix readonly");
            }
            const auto before = take(g.snapshot_f16_attention(cache, true));
            auto dq = take(g.upload_vector(q)), dk = take(g.upload_vector(std::span(k).last(width))),
                 dv = take(g.upload_vector(std::span(v).last(width)));
            const auto charge = g.resident_bytes();
            auto pending = take(g.prepare_attention(cache, dq, dk, dv, tensor::AttentionMath::qwen_arm_f16));
            const auto after = take(g.snapshot_f16_attention(cache, true));
            require(before.keys == after.keys && before.values == after.values && before.size == after.size &&
                        pending.ready(),
                    ErrorCode::numerical,
                    "F16 prepare physically readonly");
            const auto values = take(g.download(pending.output().values)),
                       probabilities = take(g.download(pending.output().probabilities)),
                       actual_scores = take(g.download(pending.output().scores));
            exact(values, cpu.values, "PV");
            exact(probabilities, cpu.probabilities, "probability");
            exact(actual_scores, scores, "QK");
            require(g.resident_bytes() == charge + width * 4 + qh * 256 * 4 + qh * count * 8,
                    ErrorCode::numerical,
                    "F16 pending persistent charge");
            exact(take(g.download(dq)), q, "query readonly");
            exact(take(g.download(dk)), std::span(k).last(width), "key readonly");
            exact(take(g.download(dv)), std::span(v).last(width), "value readonly");
            take(g.commit_attention(cache, pending));
            require(!pending.ready() && cache.size() == count, ErrorCode::numerical, "F16 commit position");
            const auto snapshot = take(g.snapshot_f16_attention(cache, true));
            kv_exact(snapshot, k, v, count);
            exact(take(g.download(pending.output().values)), values, "output after commit");
            auto refused = g.prepare_attention(cache, dq, dk, dv, tensor::AttentionMath::qwen_arm_f16);
            require(!refused && refused.error().code == ErrorCode::bounds && !g.failed(),
                    ErrorCode::numerical,
                    "F16 full capacity refusal");
            if (!out.empty()) {
                const auto folder = out / std::to_string(index);
                require(std::filesystem::create_directory(folder), ErrorCode::io, "F16 case directory");
                save(folder / "query.f32", q);
                save(folder / "keys.f32", k);
                save(folder / "values.f32", v);
                save(folder / "cpu-output.f32", cpu.values);
                save(folder / "cpu-probabilities.f32", cpu.probabilities);
                save(folder / "cpu-scores.f32", scores);
                save(folder / "gpu-output.f32", values);
                save(folder / "gpu-probabilities.f32", probabilities);
                save(folder / "gpu-scores.f32", actual_scores);
                save(folder / "keys.f16", snapshot.keys);
                save(folder / "values.f16", snapshot.values);
            }
        }
        require(g.resident_bytes() == 0 && !g.failed(), ErrorCode::numerical, "F16 arithmetic lifetime");
        std::println("PASS F16 attention count={} complete scores/probabilities/PV/F16 KV readonly prepare/capacity",
                     count);
        ++index;
    }
    position = capacity;
    const auto refused = direct.execute(bindings);
    require(!refused && refused.error().code == ErrorCode::numerical,
            ErrorCode::numerical,
            "Qwen ARM F16 Tensor position bounds");
    if (!out.empty()) {
        std::ofstream f(out / "manifest.json");
        const auto raw = json::dump(json::Value(
                             json::Value::Object{{"profile", json::Value(std::string(g.f16_attention_math_profile()))},
                                                 {"cases", json::number(uint64_t(lengths.size()))},
                                                 {"query_heads", json::number(uint64_t(qh))},
                                                 {"kv_heads", json::number(uint64_t(kh))},
                                                 {"whole_model_acceptance", json::Value(false)}})) +
                         "\n";
        f.write(raw.data(), std::streamsize(raw.size()));
        f.close();
        require(bool(f), ErrorCode::io, "F16 manifest close");
    }
}
/** @brief 延迟提交、过期/reset/移动、预检拒绝及精确预算边界。 @param lib 库。 @param old 可选旧库。 */
void contracts(const std::filesystem::path& lib, const std::filesystem::path& old) {
    auto g = take(gpu::MetalMatvec::create(lib)), other = take(gpu::MetalMatvec::create(lib));
    std::vector<float> x(256, .25f);
    auto dq = take(g.upload_vector(x)), dk = take(g.upload_vector(x)), dv = take(g.upload_vector(x));
    auto foreign = take(other.upload_vector(x));
    auto short_x = take(g.upload_vector(std::array{1.f}));
    auto c = take(g.create_f16_attention_cache(1, 1, 2));
    require(!g.create_f16_attention_cache(0, 1, 1) && !g.create_f16_attention_cache(3, 2, 1) &&
                !g.create_f16_attention_cache(1, 1, 0) && !g.create_f16_attention_cache(1, 1, 4097),
            ErrorCode::numerical,
            "F16 cache shape refusal");
    require(!g.prepare_attention(gpu::MetalF16AttentionCache{}, dq, dk, dv, tensor::AttentionMath::qwen_arm_f16) &&
                !g.prepare_attention(c, foreign, dk, dv, tensor::AttentionMath::qwen_arm_f16) &&
                !g.prepare_attention(c, dq, short_x, dv, tensor::AttentionMath::qwen_arm_f16) &&
                !g.prepare_attention(c, dq, dk, short_x, tensor::AttentionMath::qwen_arm_f16) && !g.failed(),
            ErrorCode::numerical,
            "F16 healthy input refusal");
    const auto physical = take(g.snapshot_f16_attention(c, true));
    const auto charge = g.resident_bytes();
    {
        auto discard = take(g.prepare_attention(c, dq, dk, dv, tensor::AttentionMath::qwen_arm_f16));
        require(discard.ready(), ErrorCode::numerical, "F16 discard ready");
    }
    require(g.resident_bytes() == charge && take(g.snapshot_f16_attention(c, true)).keys == physical.keys &&
                c.size() == 0,
            ErrorCode::numerical,
            "F16 discard rollback");
    auto p = take(g.prepare_attention(c, dq, dk, dv, tensor::AttentionMath::qwen_arm_f16)),
         stale = take(g.prepare_attention(c, dq, dk, dv, tensor::AttentionMath::qwen_arm_f16));
    take(g.commit_attention(c, p));
    require(!g.commit_attention(c, stale) && !g.commit_attention(c, p) && !g.failed(),
            ErrorCode::numerical,
            "F16 stale/double commit");
    take(g.reset_f16_attention_cache(c));
    kv_exact(take(g.snapshot_f16_attention(c, true)), {}, {}, 0);
    auto reset_stale = take(g.prepare_attention(c, dq, dk, dv, tensor::AttentionMath::qwen_arm_f16));
    take(g.reset_f16_attention_cache(c));
    require(!g.commit_attention(c, reset_stale) && !g.failed(), ErrorCode::numerical, "F16 reset generation refusal");
    auto moved_pending = take(g.prepare_attention(c, dq, dk, dv, tensor::AttentionMath::qwen_arm_f16));
    auto moved = std::move(c);
    take(g.commit_attention(moved, moved_pending));
    require(!c.valid() && c.size() == 0 && c.capacity() == 0 && moved.size() == 1,
            ErrorCode::numerical,
            "F16 cache move identity");
    auto c1 = take(g.create_f16_attention_cache(1, 1, 2)), c2 = take(g.create_f16_attention_cache(1, 1, 2));
    auto p1 = take(g.prepare_attention(c1, dq, dk, dv, tensor::AttentionMath::qwen_arm_f16)),
         p2 = take(g.prepare_attention(c2, dq, dk, dv, tensor::AttentionMath::qwen_arm_f16));
    std::array caches{&c1, &c2};
    std::array pending{&p1, &p2};
    take(g.reset_f16_attention_cache(c2));
    require(!g.commit_attention_batch(caches, pending) && c1.size() == 0 && c2.size() == 0 && p1.ready() && !g.failed(),
            ErrorCode::numerical,
            "F16 whole batch preflight");
    p2 = take(g.prepare_attention(c2, dq, dk, dv, tensor::AttentionMath::qwen_arm_f16));
    std::array duplicate{&c1, &c1};
    require(!g.commit_attention_batch(duplicate, pending) && c1.size() == 0 && !g.failed(),
            ErrorCode::numerical,
            "F16 duplicate batch");
    take(g.commit_attention_batch(caches, pending));
    require(
        c1.size() == 1 && c2.size() == 1 && !p1.ready() && !p2.ready(), ErrorCode::numerical, "F16 multi-cache commit");
    const int rounding = std::fegetround();
    require(std::fesetround(FE_DOWNWARD) == 0, ErrorCode::unsupported, "F16 set rounding");
    auto refusal = g.prepare_attention(c1, dq, dk, dv, tensor::AttentionMath::qwen_arm_f16);
    require(std::fesetround(rounding) == 0, ErrorCode::unsupported, "F16 restore rounding");
    require(!refusal && !g.failed(), ErrorCode::numerical, "F16 rounding refusal");
    for (uint64_t budget : {7179, 7180}) {
        auto d = take(gpu::MetalMatvec::create(lib, budget));
        auto cache = take(d.create_f16_attention_cache(1, 1, 1));
        auto q = take(d.upload_vector(x)), k = take(d.upload_vector(x)), v = take(d.upload_vector(x));
        auto result = d.prepare_attention(cache, q, k, v, tensor::AttentionMath::qwen_arm_f16);
        require(bool(result) == (budget == 7180) && !d.failed(), ErrorCode::numerical, "F16 exact workspace budget");
        if (result) {
            take(d.commit_attention(cache, *result));
        }
    }
    if (!old.empty()) {
        auto d = take(gpu::MetalMatvec::create(old));
        auto no = d.create_f16_attention_cache(1, 1, 1);
        require(!no && no.error().code == ErrorCode::unsupported && !d.has_f16_attention_kernel() &&
                    d.f16_attention_math_profile().empty() && !d.failed(),
                ErrorCode::numerical,
                "F16 old library refusal");
    }
    std::println("PASS F16 attention discarded/stale/reset/moved/batch/rounding/budget/old-library contracts");
}
/** @brief 不观察中间GPU数组的逐词元首遍/reset重放，随后比较全部输出和完整KV。
 * @param lib 着色器库。 */
void replay(const std::filesystem::path& lib) {
    for (const auto [qh, kh] : std::array{std::pair{1u, 1u}, std::pair{6u, 3u}, std::pair{16u, 2u}}) {
        auto g = take(gpu::MetalMatvec::create(lib));
        auto cache = take(g.create_f16_attention_cache(qh, kh, 13));
        std::array<std::vector<gpu::MetalF16AttentionPending>, 2> captures;
        for (size_t pass = 0; pass < 2; ++pass) {
            if (pass) {
                take(g.reset_f16_attention_cache(cache));
            }
            uint32_t seed = 65537;
            for (size_t t = 0; t < 13; ++t) {
                auto q = inputs(qh * 256, seed), k = inputs(kh * 256, seed), v = inputs(kh * 256, seed);
                auto a = take(g.upload_vector(q)), b = take(g.upload_vector(k)), c = take(g.upload_vector(v));
                auto p = take(g.prepare_attention(cache, a, b, c, tensor::AttentionMath::qwen_arm_f16));
                take(g.commit_attention(cache, p));
                captures[pass].push_back(std::move(p));
            }
            require(cache.size() == 13, ErrorCode::numerical, "F16 unobserved complete position");
        }
        auto cpu = take(cpu::AttentionCache::create({.query_heads = qh,
                                                     .kv_heads = kh,
                                                     .head_dim = 256,
                                                     .context_capacity = 13,
                                                     .scale = .0625f,
                                                     .storage = cpu::KVStorage::f16,
                                                     .math = cpu::AttentionMath::arm_f16}));
        uint32_t seed = 65537;
        std::vector<float> keys, values;
        for (size_t t = 0; t < 13; ++t) {
            auto q = inputs(qh * 256, seed), k = inputs(kh * 256, seed), v = inputs(kh * 256, seed);
            keys.insert(keys.end(), k.begin(), k.end());
            values.insert(values.end(), v.begin(), v.end());
            auto reference = take(cpu.append(q, k, v));
            for (size_t pass = 0; pass < 2; ++pass) {
                exact(take(g.download(captures[pass][t].output().values)), reference.values, "unobserved CPU PV");
            }
            exact(take(g.download(captures[0][t].output().probabilities)),
                  take(g.download(captures[1][t].output().probabilities)),
                  "unobserved probabilities replay");
        }
        kv_exact(take(g.snapshot_f16_attention(cache, true)), keys, values, 13);
    }
    std::println("PASS F16 attention two unobserved13 passes /GQA1:1 6:3 16:2 /all outputs and physical KV");
}
/** @brief 两层GDN和两层F16缓存的同词元混合提交，任何过期/重复/异位先整体拒绝。
 * @param lib 着色器库。 */
void mixed_commit(const std::filesystem::path& lib) {
    auto g = take(gpu::MetalMatvec::create(lib));
    auto d1 = take(g.create_gdn_cache(1, 1, 2)), d2 = take(g.create_gdn_cache(1, 1, 2));
    auto a1 = take(g.create_f16_attention_cache(1, 1, 2)), a2 = take(g.create_f16_attention_cache(1, 1, 2));
    std::vector<float> kernel(384 * 4);
    for (size_t i = 0; i < 384; ++i) {
        kernel[i * 4 + 3] = 1;
    }
    auto mixed = take(g.upload_vector(std::vector<float>(384, .125f))),
         z = take(g.upload_vector(std::vector<float>(128, .25f))), gate = take(g.upload_vector(std::array{0.f})),
         negative = take(g.upload_vector(std::array{-1.f})), norm = take(g.upload_vector(std::vector<float>(128, 1.f))),
         conv = take(g.upload_vector(kernel)), qkv = take(g.upload_vector(std::vector<float>(256, .25f)));
    const auto prepare = [&](const gpu::MetalGdnCache& c) {
        const auto plan = take(gpu::MetalGdnPlan::compile({1, 1, 1e-6f, tensor::GdnNormMath::f64_sum},
                                                          tensor::GdnGateMath::arm_reference));
        return take(g.prepare_gdn(c, mixed, z, gate, gate, conv, gate, negative, norm, plan));
    };
    auto dp1 = prepare(d1), dp2 = prepare(d2);
    auto ap1 = take(g.prepare_attention(a1, qkv, qkv, qkv, tensor::AttentionMath::qwen_arm_f16)),
         ap2 = take(g.prepare_attention(a2, qkv, qkv, qkv, tensor::AttentionMath::qwen_arm_f16));
    std::array gc{&d1, &d2};
    std::array gp{&dp1, &dp2};
    std::array ac{&a1, &a2};
    std::array ap{&ap1, &ap2};
    const auto before = take(g.snapshot_gdn(d1));
    take(g.reset_gdn_cache(d2));
    require(!g.commit_qwen_state_batch(gc, gp, ac, ap) && d1.size() == 0 && a1.size() == 0 && a2.size() == 0 &&
                ap1.ready() && !g.failed(),
            ErrorCode::numerical,
            "Qwen mixed stale GDN whole rejection");
    require(take(g.snapshot_gdn(d1)).recurrent == before.recurrent,
            ErrorCode::numerical,
            "Qwen mixed rejected GDN physical state");
    dp2 = prepare(d2);
    take(g.reset_f16_attention_cache(a2));
    require(!g.commit_qwen_state_batch(gc, gp, ac, ap) && d1.size() == 0 && d2.size() == 0 && a1.size() == 0 &&
                dp1.ready() && !g.failed(),
            ErrorCode::numerical,
            "Qwen mixed stale F16 whole rejection");
    ap2 = take(g.prepare_attention(a2, qkv, qkv, qkv, tensor::AttentionMath::qwen_arm_f16));
    std::array duplicate{&d1, &d1};
    require(!g.commit_qwen_state_batch(duplicate, gp, ac, ap) && d1.size() == 0 && a1.size() == 0 && !g.failed(),
            ErrorCode::numerical,
            "Qwen mixed duplicate rejection");
    take(g.commit_qwen_state_batch(gc, gp, ac, ap));
    require(d1.size() == 1 && d2.size() == 1 && a1.size() == 1 && a2.size() == 1 && !dp1.ready() && !dp2.ready() &&
                !ap1.ready() && !ap2.ready(),
            ErrorCode::numerical,
            "Qwen mixed all layers commit");
    require(take(g.snapshot_gdn(d1)).recurrent != before.recurrent,
            ErrorCode::numerical,
            "Qwen mixed actual GDN state update");
    dp1 = prepare(d1);
    dp2 = prepare(d2);
    ap1 = take(g.prepare_attention(a1, qkv, qkv, qkv, tensor::AttentionMath::qwen_arm_f16));
    ap2 = take(g.prepare_attention(a2, qkv, qkv, qkv, tensor::AttentionMath::qwen_arm_f16));
    take(g.commit_attention(a2, ap2));
    require(!g.commit_qwen_state_batch(gc, gp, ac, ap) && d1.size() == 1 && d2.size() == 1 && a1.size() == 1 &&
                a2.size() == 2 && !g.failed(),
            ErrorCode::numerical,
            "Qwen mixed different layer positions rejection");
    std::println("PASS Qwen mixed GDN/F16 2+2 same-token commit /stale both /duplicate /position mismatch");
}
/** @brief 提交后转换、QK累加/归约及前缀转换故障隔离。 @param lib 库。 */
void faults(const std::filesystem::path& lib) {
    for (size_t fault = 0; fault < 6; ++fault) {
        auto d = take(gpu::MetalMatvec::create(lib));
        auto c = take(d.create_f16_attention_cache(1, 1, 1));
        std::vector<float> q(256, .25f), k = q, v = q;
        if (fault == 0) {
            q[0] = 70000;
        }
        if (fault == 1 || fault == 5) {
            k[0] = 70000;
        }
        if (fault == 2) {
            v[0] = 70000;
        }
        if (fault == 3) {
            std::fill(q.begin(), q.end(), 65504.f);
            std::fill(k.begin(), k.end(), 2.f);
        }
        if (fault == 4) {
            std::fill(q.begin(), q.end(), 1.f);
            std::fill(k.begin(), k.end(), 4096.f);
        }
        auto a = take(d.upload_vector(q)), b = take(d.upload_vector(k)), e = take(d.upload_vector(v));
        const auto charge = d.resident_bytes();
        ErrorCode code = ErrorCode::invalid_argument;
        if (fault == 5) {
            auto r = d.load_f16_attention_prefix(c, b, e, 1);
            require(!r, ErrorCode::numerical, "F16 prefix fault expected");
            code = r.error().code;
        } else {
            auto r = d.prepare_attention(c, a, b, e, tensor::AttentionMath::qwen_arm_f16);
            require(!r, ErrorCode::numerical, "F16 compute fault expected");
            code = r.error().code;
        }
        require(code == ErrorCode::numerical && d.failed() && c.size() == 0 && d.resident_bytes() == charge &&
                    !d.snapshot_f16_attention(c) && !d.reset_f16_attention_cache(c),
                ErrorCode::numerical,
                "F16 submitted failure isolation");
    }
    std::println("PASS F16 attention six submitted numerical faults isolate executor and cache");
}
} // namespace
/** @brief 验证F16完整注意力。 @param argc 参数数。 @param argv LIB [OLD [CAPTURE]]。 @return 成功零。 */
int main(int argc, char** argv) {
    try {
        require(argc >= 2 && argc <= 4, engine::ErrorCode::invalid_argument, "Expected LIB [OLD [CAPTURE]]");
        arithmetic(argv[1], argc == 4 ? argv[3] : "");
        contracts(argv[1], argc >= 3 ? argv[2] : "");
        replay(argv[1]);
        mixed_commit(argv[1]);
        faults(argv[1]);
        engine::test::gpu_runtime_identity(KS_EXPECTED_LLVM_ROOT);
        return 0;
    }
    catch (const std::exception& e) {
        std::println(stderr, "{}", e.what());
        return 1;
    }
}
