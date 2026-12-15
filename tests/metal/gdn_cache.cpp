/** @file
 * @brief 单层常驻GDN的精确CPU对照、延迟提交、过期/跨缓存拒绝及失败隔离。 */
#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <cstdio>
#include <format>
#include <fstream>
#include <limits>
#include <print>
#include "kernstride/gated_delta.hpp"
#include "kernstride/metal_matvec.hpp"
#include "runtime.hpp"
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
/** @brief 检查无值结果。 @param r 结果。 */
void done(Result<void> r) {
    if (!r) {
        fail(r.error().code, r.error().message);
    }
}
/** @brief 完整原始位比较。 @param a 实际。 @param b 期望。 */
void exact(std::span<const float> a, std::span<const float> b) {
    require(a.size() == b.size(), ErrorCode::numerical, "GDN cache compare shape");
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::bit_cast<uint32_t>(a[i]) != std::bit_cast<uint32_t>(b[i])) {
            fail(ErrorCode::numerical,
                 std::format("GDN cache bits index{} actual{:08x} expected{:08x}",
                             i,
                             std::bit_cast<uint32_t>(a[i]),
                             std::bit_cast<uint32_t>(b[i])));
        }
    }
}
/** @brief 写入小端F32。 @param p 路径。 @param x 完整数组。 */
void save(const std::filesystem::path& p, std::span<const float> x) {
    static_assert(std::endian::native == std::endian::little);
    std::ofstream f(p, std::ios::binary);
    f.write(reinterpret_cast<const char*>(x.data()), std::streamsize(x.size_bytes()));
    f.close();
    require(bool(f), ErrorCode::io, "GDN cache capture write");
}
/** @brief 精确区域的已投影输入及学习参数。 */
struct Host {
    std::vector<float> mixed;  ///< QKV。
    std::vector<float> z;      ///< Z投影。
    std::vector<float> alpha;  ///< 门控alpha。
    std::vector<float> beta;   ///< 更新率分数。
    std::vector<float> kernel; ///< 因果卷积。
    std::vector<float> bias;   ///< dt偏置。
    std::vector<float> a;      ///< 已变换负A。
    std::vector<float> gain;   ///< 共享128增益。
};
/** @brief 所有SiLU输入>=32、门控alpha=-104、beta_logits=0，选取精确CPU/GPU区域。
 * @param step 合成词元号。 @return 固定输入。 */
Host host(unsigned step) {
    Host h{std::vector<float>(512),
           std::vector<float>(256),
           std::vector<float>(2, -104),
           std::vector<float>(2, 0),
           std::vector<float>(512 * 4),
           std::vector<float>(2, 0),
           std::vector<float>(2, -1),
           std::vector<float>(128)};
    for (size_t i = 0; i < 512; ++i) {
        h.mixed[i] = 32.f + 16.f * float((i + step) % 3);
        h.kernel[i * 4 + 2] = 1;
        h.kernel[i * 4 + 3] = 1;
    }
    for (size_t i = 0; i < 256; ++i) {
        h.z[i] = 32.f + 16.f * float(i % 3);
    }
    for (size_t i = 0; i < 128; ++i) {
        h.gain[i] = float(i % 7 + 1) * .125f;
    }
    return h;
}
/** @brief 上传八个只读参数。 @param g 执行器。 @param h 主机参数。 @return 同上下文向量。 */
std::array<gpu::MetalVector, 8> upload(gpu::MetalMatvec& g, const Host& h) {
    return {take(g.upload_vector(h.mixed)),
            take(g.upload_vector(h.z)),
            take(g.upload_vector(h.alpha)),
            take(g.upload_vector(h.beta)),
            take(g.upload_vector(h.kernel)),
            take(g.upload_vector(h.bias)),
            take(g.upload_vector(h.a)),
            take(g.upload_vector(h.gain))};
}
/** @brief 调用prepare，不提交。 @param g 执行器。 @param c 缓存。 @param d 设备参数。 @param eps epsilon。
 * @return 待提交结果。 */
Result<gpu::MetalGdnPending>
run(gpu::MetalMatvec& g, const gpu::MetalGdnCache& c, const std::array<gpu::MetalVector, 8>& d, float eps = 1e-6f) {
    const auto plan =
        gpu::MetalGdnPlan::compile({1, 2, eps, tensor::GdnNormMath::f64_sum}, tensor::GdnGateMath::stable);
    if (!plan) {
        return std::unexpected(plan.error());
    }
    return g.prepare_gdn(c, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7], *plan);
}
/** @brief 独立调用既有CPU整条非投影链，精确区域无需借用任何GPU中间值。
 * @param h 词元输入。 @param state 上一CPU状态，成功后更新。 @return 完整门控输出。 */
std::vector<float> reference(const Host& h, gpu::MetalGdnSnapshot& state) {
    auto gates = take(cpu::delta_gates(h.alpha, h.beta, h.bias, h.a));
    auto conv = take(cpu::causal_conv1d(h.mixed, h.kernel, state.convolution, 1, 512, 4));
    auto q = take(cpu::gdn_l2_norm(std::span(conv.activated).first(128), 128, 1e-6f, cpu::RmsReduction::f64_sum));
    auto k =
        take(cpu::gdn_l2_norm(std::span(conv.activated).subspan(128, 128), 128, 1e-6f, cpu::RmsReduction::f64_sum));
    auto delta = take(cpu::gated_delta({1, 1, 2, 128},
                                       q,
                                       k,
                                       std::span(conv.activated).subspan(256),
                                       gates.log_decay,
                                       gates.beta,
                                       state.recurrent,
                                       cpu::DotReduction::arm_fma16));
    auto z = take(cpu::activate(h.z, cpu::Activation::silu));
    std::vector<float> out;
    for (size_t start = 0; start < 256; start += 128) {
        auto row = take(cpu::rms_norm(std::span(delta.values).subspan(start, 128),
                                      h.gain,
                                      1e-6f,
                                      cpu::Gain::ordinary,
                                      cpu::RmsReduction::f64_sum));
        for (size_t j = 0; j < 128; ++j) {
            out.push_back(row[j] * z[start + j]);
        }
    }
    state.convolution = std::move(conv.history);
    state.recurrent = std::move(delta.state);
    ++state.position;
    return out;
}
/** @brief 比较完整诊断状态。 @param a 实际。 @param b 期望。 */
void state_equal(const gpu::MetalGdnSnapshot& a, const gpu::MetalGdnSnapshot& b) {
    require(a.position == b.position, ErrorCode::numerical, "GDN cache position");
    exact(a.convolution, b.convolution);
    exact(a.recurrent, b.recurrent);
}
/** @brief 显式观察并可选保存；计算路径不调用。 @param g 执行器。 @param c 缓存。 @param wanted CPU状态。
 * @param capture 可选目录。 @param name 状态名。 */
void snapshot(gpu::MetalMatvec& g, const gpu::MetalGdnCache& c, const gpu::MetalGdnSnapshot& wanted,
              const std::filesystem::path& capture, std::string_view name) {
    auto actual = take(g.snapshot_gdn(c));
    state_equal(actual, wanted);
    if (!capture.empty()) {
        save(capture / std::format("{}-conv.f32", name), actual.convolution);
        save(capture / std::format("{}-state.f32", name), actual.recurrent);
    }
}
/** @brief 精确CPU链、prepare不提交、下游投影、重复/过期提交、容量、reset身份及移动。
 * @param lib 新库。 @param capture 可选新目录。 */
void protocol(const std::filesystem::path& lib, const std::filesystem::path& capture) {
    auto g = take(gpu::MetalMatvec::create(lib));
    {
        auto c = take(g.create_gdn_cache(1, 2, 2));
        require(c.valid() && c.size() == 0 && c.capacity() == 2, ErrorCode::numerical, "GDN cache descriptor");
        gpu::MetalGdnSnapshot zero{std::vector<float>(512 * 3), std::vector<float>(2 * 128 * 128), 0}, expected = zero;
        auto h0 = host(0), h1 = host(1);
        auto d0 = upload(g, h0), d1 = upload(g, h1);
        snapshot(g, c, zero, capture, "initial0");
        const auto charged = g.resident_bytes();
        {
            auto abandoned = take(run(g, c, d0));
            require(abandoned.ready(), ErrorCode::numerical, "GDN pending ready");
            state_equal(take(g.snapshot_gdn(c)), zero);
        }
        require(g.resident_bytes() == charged, ErrorCode::numerical, "GDN discard returns budget");
        auto first = take(run(g, c, d0)), stale = take(run(g, c, d0));
        const auto out0 = reference(h0, expected);
        exact(take(g.download(first.output())), out0);
        snapshot(g, c, zero, capture, "prepared0");
        std::vector<float> weights(2 * 256);
        weights[0] = 1;
        weights.back() = 1;
        auto matrix = take(g.upload(DType::f32, std::as_bytes(std::span(weights)), 2, 256));
        auto projected = take(g.project(matrix, first.output()));
        auto projection = take(g.download(projected));
        exact(projection, std::array{out0.front(), out0.back()});
        require(c.size() == 0, ErrorCode::numerical, "GDN projection before commit");
        if (!capture.empty()) {
            save(capture / "output0.f32", take(g.download(first.output())));
            save(capture / "projection0.f32", projection);
        }
        auto moved_pending = std::move(first);
        require(!first.ready() && !g.commit_gdn(c, first), ErrorCode::numerical, "GDN moved pending rejection");
        done(g.commit_gdn(c, moved_pending));
        require(!moved_pending.ready(), ErrorCode::numerical, "GDN commit consumes pending");
        exact(take(g.download(moved_pending.output())), out0);
        snapshot(g, c, expected, capture, "committed1");
        require(!g.commit_gdn(c, stale) && stale.ready() && !g.failed(),
                ErrorCode::numerical,
                "GDN stale commit rejection");
        state_equal(take(g.snapshot_gdn(c)), expected);
        stale = gpu::MetalGdnPending{};
        auto second = take(run(g, c, d1));
        const auto out1 = reference(h1, expected);
        exact(take(g.download(second.output())), out1);
        if (!capture.empty()) {
            save(capture / "output1.f32", take(g.download(second.output())));
        }
        done(g.commit_gdn(c, second));
        snapshot(g, c, expected, capture, "committed2");
        require(!g.commit_gdn(c, second) && !g.failed(), ErrorCode::numerical, "GDN repeated commit");
        auto full = run(g, c, d0);
        require(!full && full.error().code == ErrorCode::bounds && c.size() == 2 && !g.failed(),
                ErrorCode::numerical,
                "GDN capacity refusal");
        done(g.reset_gdn_cache(c));
        snapshot(g, c, zero, capture, "reset0");
        auto before_reset = take(run(g, c, d0));
        done(g.reset_gdn_cache(c));
        require(!g.commit_gdn(c, before_reset) && before_reset.ready() && !g.failed(),
                ErrorCode::numerical,
                "GDN reset identity ABA rejection");
        state_equal(take(g.snapshot_gdn(c)), zero);
        auto replay = take(run(g, c, d0));
        auto moved_cache = std::move(c);
        require(!c.valid() && c.size() == 0 && c.capacity() == 0 && !g.commit_gdn(c, replay),
                ErrorCode::numerical,
                "GDN moved cache rejection");
        done(g.commit_gdn(moved_cache, replay));
        gpu::MetalGdnSnapshot first_state = zero;
        reference(h0, first_state);
        snapshot(g, moved_cache, first_state, capture, "replayed1");
        exact(take(g.download(replay.output())), out0);
        if (!capture.empty()) {
            save(capture / "output-replay.f32", take(g.download(replay.output())));
        }
        auto a = take(g.create_gdn_cache(1, 2, 2)), b = take(g.create_gdn_cache(1, 2, 2));
        auto p = take(run(g, a, d0));
        require(!g.commit_gdn(b, p) && p.ready() && b.size() == 0 && !g.failed(),
                ErrorCode::numerical,
                "GDN foreign cache identity");
        done(g.commit_gdn(a, p));
    }
    require(g.resident_bytes() == 0, ErrorCode::numerical, "GDN protocol all budget returned");
    std::println("PASS GDN cache complete CPU block bits /prepare discard /projection before commit /stale reset "
                 "identity /capacity /move");
}
/** @brief 多层批量提交在最后一项错误时也不得发布前面状态。 @param lib 库。 */
void batch(const std::filesystem::path& lib) {
    auto g = take(gpu::MetalMatvec::create(lib));
    {
        auto h = host(0);
        auto d = upload(g, h);
        auto a = take(g.create_gdn_cache(1, 2, 2)), b = take(g.create_gdn_cache(1, 2, 2));
        auto pa = take(run(g, a, d)), pb = take(run(g, b, d));
        std::array caches{&a, &b};
        std::array results{&pa, &pb};
        require(!g.commit_gdn_batch({}, {}), ErrorCode::numerical, "Batch empty accepted");
        require(!g.commit_gdn_batch(caches, std::span(results).first(1)), ErrorCode::numerical, "Batch shape accepted");
        std::array duplicate{&a, &a};
        require(!g.commit_gdn_batch(duplicate, results) && a.size() == 0 && b.size() == 0 && pa.ready() && pb.ready(),
                ErrorCode::numerical,
                "Batch duplicate partial commit");
        std::array<gpu::MetalGdnCache*, 2> nulls{&a, nullptr};
        require(
            !g.commit_gdn_batch(nulls, results) && a.size() == 0, ErrorCode::numerical, "Batch null partial commit");
        done(g.reset_gdn_cache(b));
        require(!g.commit_gdn_batch(caches, results) && a.size() == 0 && b.size() == 0 && pa.ready() && pb.ready() &&
                    !g.failed(),
                ErrorCode::numerical,
                "Batch stale last item partial commit");
        pb = take(run(g, b, d));
        done(g.commit_gdn_batch(caches, results));
        require(a.size() == 1 && b.size() == 1 && !pa.ready() && !pb.ready(), ErrorCode::numerical, "Batch commit");
        require(!g.commit_gdn_batch(caches, results) && a.size() == 1 && b.size() == 1 && !g.failed(),
                ErrorCode::numerical,
                "Batch repeat");
    }
    require(g.resident_bytes() == 0, ErrorCode::numerical, "Batch allocation release");
    std::println("PASS GDN batch all-preflight /null duplicate stale-last /no partial commit /repeat /release");
}
/** @brief 形状/epsilon/所有权、预算、健康拒绝与上下文失败后的提交禁止。
 * @param lib 新库。 @param old 可选旧库。 */
void controls(const std::filesystem::path& lib, const std::filesystem::path& old) {
    auto g = take(gpu::MetalMatvec::create(lib));
    for (auto s : {std::array<uint32_t, 3>{0, 2, 2},
                   {1, 0, 2},
                   {2, 3, 2},
                   {1, 2, 0},
                   {1, 2, 4097},
                   {UINT32_MAX, UINT32_MAX, 2}}) {
        require(!g.create_gdn_cache(s[0], s[1], s[2]) && !g.failed() && g.resident_bytes() == 0,
                ErrorCode::numerical,
                "GDN cache create preflight");
    }
    {
        auto c = take(g.create_gdn_cache(1, 2, 2));
        auto h = host(0);
        auto d = upload(g, h);
        auto original = take(g.snapshot_gdn(c));
        for (float eps : {0.f, -1.f, std::bit_cast<float>(64u)}) {
            auto result = run(g, c, d, eps);
            require(!result && result.error().code == ErrorCode::invalid_argument && !g.failed(),
                    ErrorCode::numerical,
                    "GDN prepare scalar preflight");
            state_equal(take(g.snapshot_gdn(c)), original);
        }
        gpu::MetalGdnCache empty;
        gpu::MetalGdnPending none;
        require(!run(g, empty, d) && !g.commit_gdn(c, none) && !g.reset_gdn_cache(empty) && !g.snapshot_gdn(empty) &&
                    !g.failed(),
                ErrorCode::numerical,
                "GDN empty handles");
        for (size_t index = 0; index < d.size(); ++index) {
            auto saved = std::move(d[index]);
            d[index] = take(g.upload_vector(std::array{1.f}));
            auto result = run(g, c, d);
            require(!result && result.error().code == ErrorCode::invalid_argument && !g.failed(),
                    ErrorCode::numerical,
                    "GDN each tensor shape preflight");
            state_equal(take(g.snapshot_gdn(c)), original);
            d[index] = std::move(saved);
        }
        auto invalid_mode =
            gpu::MetalGdnPlan::compile({1, 2, 1e-6f, tensor::GdnNormMath::qwen_reference}, tensor::GdnGateMath::stable);
        require(!invalid_mode && !g.failed(), ErrorCode::numerical, "GDN invalid reduction");
        auto other = take(gpu::MetalMatvec::create(lib));
        auto foreign = upload(other, h);
        auto foreign_cache = take(other.create_gdn_cache(1, 2, 2));
        require(!run(g, foreign_cache, d) && !g.reset_gdn_cache(foreign_cache) && !g.snapshot_gdn(foreign_cache) &&
                    !g.failed(),
                ErrorCode::numerical,
                "GDN foreign cache preflight");
        auto foreign_pending = take(run(other, foreign_cache, foreign));
        require(!g.commit_gdn(c, foreign_pending) && foreign_pending.ready() && !g.failed(),
                ErrorCode::numerical,
                "GDN cross executor commit");

        require(!run(g, c, foreign) && !g.failed(), ErrorCode::numerical, "GDN foreign parameters");
        require(std::fesetround(FE_DOWNWARD) == 0, ErrorCode::unsupported, "GDN prepare rounding setup");
        auto rounding = run(g, c, d);
        require(std::fesetround(FE_TONEAREST) == 0, ErrorCode::unsupported, "GDN prepare rounding restore");
        require(!rounding && rounding.error().code == ErrorCode::unsupported && !g.failed(),
                ErrorCode::numerical,
                "GDN prepare rounding rejection");
        auto illegal = h;
        illegal.a[0] = 0;
        auto bad = upload(g, illegal);
        auto result = run(g, c, bad);
        require(!result && result.error().code == ErrorCode::invalid_argument && !g.failed() && c.size() == 0,
                ErrorCode::numerical,
                "GDN A domain rejection healthy");
        state_equal(take(g.snapshot_gdn(c)), original);
        {
            auto good = take(run(g, c, d));
            done(g.commit_gdn(c, good));
        }
    }
    require(g.resident_bytes() == 0, ErrorCode::numerical, "GDN healthy controls release");
    const auto h = host(0);
    size_t input_count = 0;
    for (const auto* x : {&h.mixed, &h.z, &h.alpha, &h.beta, &h.kernel, &h.bias, &h.a, &h.gain}) {
        input_count += x->size();
    }
    const uint64_t state_bytes = (512 * 3 + 2 * 128 * 128) * 4;
    {
        auto small = take(gpu::MetalMatvec::create(lib, state_bytes + input_count * 4));
        auto c = take(small.create_gdn_cache(1, 2, 2));
        auto d = upload(small, h);
        const auto before = take(small.snapshot_gdn(c));
        const auto charged = small.resident_bytes();
        auto r = run(small, c, d);
        require(!r && r.error().code == ErrorCode::resource_limit && !small.failed() &&
                    small.resident_bytes() == charged,
                ErrorCode::numerical,
                "GDN prepare budget refusal");
        state_equal(take(small.snapshot_gdn(c)), before);
        auto reset = small.reset_gdn_cache(c);
        require(!reset && reset.error().code == ErrorCode::resource_limit && !small.failed(),
                ErrorCode::numerical,
                "GDN reset budget refusal");
        state_equal(take(small.snapshot_gdn(c)), before);
    }
    for (unsigned fault = 0; fault < 2; ++fault) {
        auto bad = take(gpu::MetalMatvec::create(lib));
        auto c = take(bad.create_gdn_cache(1, 2, 2));
        auto d = upload(bad, h);
        auto already_prepared = take(run(bad, c, d));
        auto bx = h;
        if (fault == 0) {
            bx.alpha[0] = std::numeric_limits<float>::max();
            bx.bias[0] = std::numeric_limits<float>::max();
        } else {
            std::fill(bx.gain.begin(), bx.gain.end(), std::numeric_limits<float>::max());
        }
        auto bd = upload(bad, bx);
        const auto charged = bad.resident_bytes();
        auto r = run(bad, c, bd);
        require(!r && r.error().code == ErrorCode::numerical && bad.failed() && c.size() == 0 &&
                    bad.resident_bytes() == charged && !bad.commit_gdn(c, already_prepared) &&
                    already_prepared.ready() && !bad.snapshot_gdn(c) && !bad.reset_gdn_cache(c),
                ErrorCode::numerical,
                "GDN numerical failure forbids commit/reset");
    }
    if (!old.empty()) {
        auto legacy = take(gpu::MetalMatvec::create(old));
        auto c = legacy.create_gdn_cache(1, 2, 2);
        require(!c && c.error().code == ErrorCode::unsupported && !legacy.failed() && legacy.resident_bytes() == 0,
                ErrorCode::numerical,
                "GDN cache old capability");
    }
    std::println("PASS GDN cache parameters /healthy A rejection /budget reset atomicity /early late numerical failure "
                 "/failed commit forbidden /old capability");
}
} // namespace
/** @brief 状态协议验证入口。 @param argc 参数数。 @param argv LIBRARY [OLD_LIBRARY [CAPTURE]]。 @return 成功0。 */
int main(int argc, char** argv) {
    try {
        require(argc >= 2 && argc <= 4, ErrorCode::invalid_argument, "Expected LIBRARY [OLD_LIBRARY [CAPTURE]]");
        const std::filesystem::path lib = argv[1], old = argc >= 3 ? argv[2] : "", capture = argc == 4 ? argv[3] : "";
        if (!capture.empty()) {
            require(std::filesystem::create_directory(capture), ErrorCode::io, "GDN cache capture exists");
        }
        protocol(lib, capture);
        batch(lib);
        controls(lib, old);
        test::gpu_runtime_identity(KS_EXPECTED_LLVM_ROOT);
        if (!capture.empty()) {
            constexpr std::string_view text =
                R"({"schema":"metal-gdn-cache-capture-v1","key_heads":1,"value_heads":2,"capacity":2,"positions":[0,0,1,2,0,1],"dtype":"F32LE","output_source":"gpu-download","protocol":"prepare-commit-new-identity-reset-v1","qwen_model_integration":false})";
            std::ofstream f(capture / "manifest.json", std::ios::binary);
            f.write(text.data(), std::streamsize(text.size()));
            f.close();
            require(bool(f), ErrorCode::io, "GDN cache manifest write");
        }
        return 0;
    }
    catch (const std::exception& e) {
        std::println(stderr, "{}", e.what());
        return 1;
    }
}
