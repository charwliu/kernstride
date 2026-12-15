/** @file
 * @brief 实际GPU路由的全宽度、舍入平局、设备权重串接及契约验证。
 */
#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <numeric>
#include <print>
#include "kernstride/metal_matvec.hpp"
#include "runtime.hpp"

namespace {
using namespace engine;
/** @brief 提取结果。 @tparam T 类型。 @param value 结果。 @return 成功值。 */
template <class T>
T take(Result<T> value) {
    if (!value) {
        fail(value.error().code, value.error().message);
    }
    return std::move(*value);
}
/** @brief 取得F32原始位。 @param value 数值。 @return 原始位。 */
uint32_t bits(float value) {
    return std::bit_cast<uint32_t>(value);
}
/** @brief 写入连续原始值。 @tparam T 元素类型。 @tparam N 视图长度。 @param stream 输出。 @param values 数组。 */
template <class T, size_t N>
void write(std::ofstream& stream, std::span<T, N> values) {
    if (stream.is_open()) {
        stream.write(reinterpret_cast<const char*>(values.data()), values.size_bytes());
    }
}
/** @brief 对同输入F64 softmax使用预先固定的组件界。 @param logits 原始分数。 @param probabilities GPU概率。
 * @return 最大绝对差。
 */
double bound(std::span<const float> logits, std::span<const float> probabilities) {
    constexpr double eps = std::numeric_limits<float>::epsilon(), u = eps / 2;
    constexpr double tiny = std::numeric_limits<float>::denorm_min();
    const double maximum = *std::max_element(logits.begin(), logits.end());
    std::vector<double> exponent(logits.size()), error(logits.size());
    double sum = 0, error_sum = 0;
    for (size_t i = 0; i < logits.size(); ++i) {
        const double d = double(logits[i]) - maximum;
        exponent[i] = std::exp(d);
        error[i] = 32 * eps * (1 + std::abs(d)) * exponent[i] + 16 * tiny;
        sum += exponent[i];
        error_sum += error[i];
    }
    const double steps = double(logits.size() - 1), gamma = steps * u / (1 - steps * u);
    const double sum_bound = error_sum + gamma * (sum + error_sum) + steps * tiny;
    require(sum > sum_bound, ErrorCode::numerical, "Routing bound denominator");
    double largest = 0, actual_sum = 0, probability_sum_bound = 0;
    for (size_t i = 0; i < logits.size(); ++i) {
        const double ideal = exponent[i] / sum;
        const double b = (error[i] + ideal * sum_bound) / (sum - sum_bound);
        const double limit = (1 + u) * b + u * ideal + tiny;
        const double difference = std::abs(double(probabilities[i]) - ideal);
        require(std::isfinite(probabilities[i]) && probabilities[i] >= 0 && probabilities[i] <= 1 &&
                    difference <= limit,
                ErrorCode::numerical,
                "Routing original probability bound");
        largest = std::max(largest, difference);
        actual_sum += probabilities[i];
        probability_sum_bound += limit;
    }
    require(std::abs(actual_sum - 1) <= probability_sum_bound + 16 * std::numeric_limits<double>::epsilon(),
            ErrorCode::numerical,
            "Routing probability total bound");
    return largest;
}
/** @brief 测试一个完整路由及实际设备权重缩放，不在主机生成执行权重。
 * @param device 执行器。 @param logits 输入。 @param k 选中数。 @param policy 权重策略。
 * @param source 输入来源零合成一真实。 @param capture 可选完整二进制记录。 @return 最大绝对差。
 */
double row(gpu::MetalMatvec& device, std::span<const float> logits, uint32_t k, moe::WeightPolicy policy,
           uint32_t source, std::ofstream& capture) {
    auto x = take(device.upload_vector(logits));
    auto selected = take(device.route(x, {k, policy}));
    require(device.resident_bytes() == 8 * logits.size() + 4 * k, ErrorCode::numerical, "Routing persistent budget");
    const auto probabilities = take(device.download(selected.probabilities));
    const auto weights = take(device.download(selected.weights));
    std::vector<uint32_t> expected(logits.size());
    std::iota(expected.begin(), expected.end(), 0u);
    std::ranges::sort(expected, [&](uint32_t a, uint32_t b) {
        return probabilities[a] > probabilities[b] || (probabilities[a] == probabilities[b] && a < b);
    });
    expected.resize(k);
    require(expected == selected.experts, ErrorCode::numerical, "Routing actual-probability top-k/tie order");
    float denominator = 0;
    for (auto id : expected) {
        denominator += probabilities[id];
    }
    for (size_t i = 0; i < k; ++i) {
        const float reference = policy == moe::WeightPolicy::original_probability
                                    ? probabilities[expected[i]]
                                    : probabilities[expected[i]] / denominator;
        require(bits(weights[i]) == bits(reference), ErrorCode::numerical, "Routing weight policy IEEE bits");
    }
    // 实际缩放仅由常驻权重驱动；显式下载供审计，不向缩放路径回传权重。
    std::array<float, 17> values{0.f,
                                 -0.f,
                                 0x1p-149f,
                                 -0x1p-149f,
                                 0x1p-126f,
                                 -0x1p-126f,
                                 1.f,
                                 -1.f,
                                 2.f,
                                 -2.f,
                                 .25f,
                                 -.25f,
                                 128.f,
                                 -128.f,
                                 .125f,
                                 .5f,
                                 4.f};
    const uint32_t index = k / 2;
    auto input = take(device.upload_vector(values));
    auto scaled = take(device.scale_by_weight(input, selected.weights, index));
    const auto output = take(device.download(scaled));
    for (size_t i = 0; i < values.size(); ++i) {
        require(bits(output[i]) == bits(values[i] * weights[index]),
                ErrorCode::numerical,
                "Routing device weight scale IEEE bits");
    }
    const auto unchanged = take(device.download(x));
    for (size_t i = 0; i < logits.size(); ++i) {
        require(bits(unchanged[i]) == bits(logits[i]), ErrorCode::numerical, "Routing input mutation");
    }
    const std::array<uint32_t, 7> header{static_cast<uint32_t>(logits.size()),
                                         k,
                                         policy == moe::WeightPolicy::normalized_selected ? 1u : 0u,
                                         source,
                                         index,
                                         static_cast<uint32_t>(values.size()),
                                         0};
    write(capture, std::span(header));
    write(capture, logits);
    write(capture, std::span(probabilities));
    write(capture, std::span(weights));
    write(capture, std::span(selected.experts));
    write(capture, std::span(values));
    write(capture, std::span(output));
    return bound(logits, probabilities);
}
/** @brief 完整宽度、极端值、概率舍入平局与可选真实Tiny行。 @param library 新库。
 * @param output 可选新采集目录。 @param fixture 可选真实行二进制。
 */
void arithmetic(const std::filesystem::path& library, const std::filesystem::path& output,
                const std::filesystem::path& fixture) {
    auto device = take(gpu::MetalMatvec::create(library));
    require(device.has_routing_kernel() && device.routing_math_profile() == gpu::metal_routing_math_profile,
            ErrorCode::unsupported,
            "Routing capability/profile");
    std::ofstream capture;
    if (!output.empty()) {
        require(std::filesystem::create_directory(output), ErrorCode::io, "Routing capture must be new");
        capture.exceptions(std::ios::badbit | std::ios::failbit);
        capture.open(output / "cases.bin", std::ios::binary);
        capture.write("DSROUTE1", 8);
    }
    uint32_t cases = 0, real_rows = 0;
    double maximum = 0;
    const auto run = [&](std::span<const float> values, uint32_t k, uint32_t source = 0) {
        for (auto policy : {moe::WeightPolicy::original_probability, moe::WeightPolicy::normalized_selected}) {
            maximum = std::max(maximum, row(device, values, k, policy, source, capture));
            ++cases;
            require(!device.failed() && device.resident_bytes() == 0, ErrorCode::numerical, "Routing charge leak");
        }
    };
    for (uint32_t n = 1; n <= 256; ++n) {
        std::vector<float> values(n);
        for (uint32_t i = 0; i < n; ++i) {
            values[i] = float(int((i * 137 + n * 29) % 521) - 260) / 16;
        }
        std::vector<uint32_t> ks{1, std::max(1u, n / 2), n};
        std::ranges::sort(ks);
        ks.erase(std::unique(ks.begin(), ks.end()), ks.end());
        for (auto k : ks) {
            run(values, k);
        }
        for (uint32_t i = 0; i < n; ++i) {
            values[i] = i % 2 ? -0.f : 0.f;
        }
        run(values, n);
    }
    const auto largest = std::numeric_limits<float>::max();
    const auto tiny = std::numeric_limits<float>::denorm_min();
    const std::vector<std::vector<float>> edges{{-largest, largest, 0, -largest, largest},
                                                {largest, largest, largest},
                                                {-largest, -largest},
                                                {0, tiny, -tiny, -0.f},
                                                {0, -104.f, -103.972076416015625f, -80.f, -16.f},
                                                {0, 0x1p-25f, -0x1p-25f},
                                                {1.f, std::nextafter(1.f, 2.f), std::nextafter(1.f, 0.f)}};
    for (const auto& values : edges) {
        run(values, 1);
        run(values, static_cast<uint32_t>(values.size()));
    }
    uint64_t random = 0xd62a91c75f310b83;
    for (uint32_t iteration = 0; iteration < 128; ++iteration) {
        std::vector<float> values(1 + iteration * 73 % 256);
        for (auto& value : values) {
            do {
                random ^= random << 13;
                random ^= random >> 7;
                random ^= random << 17;
                value = std::bit_cast<float>(uint32_t(random));
            }
            while (!std::isfinite(value));
        }
        run(values, std::min(6u, static_cast<uint32_t>(values.size())));
    }
    if (!fixture.empty()) {
        std::ifstream input(fixture, std::ios::binary);
        input.exceptions(std::ios::badbit | std::ios::failbit);
        std::array<char, 8> magic{};
        input.read(magic.data(), magic.size());
        require(std::string_view(magic.data(), magic.size()) == "DSRIN001",
                ErrorCode::invalid_format,
                "Routing fixture magic");
        input.read(reinterpret_cast<char*>(&real_rows), 4);
        require(real_rows == 374, ErrorCode::invalid_format, "Routing fixture complete 34x11 rows");
        for (uint32_t i = 0; i < real_rows; ++i) {
            std::array<float, 64> values{};
            input.read(reinterpret_cast<char*>(values.data()), sizeof(values));
            run(values, 6, 1);
        }
        require(input.rdbuf()->sgetc() == std::char_traits<char>::eof(),
                ErrorCode::invalid_format,
                "Routing fixture trailing bytes");
    }
    if (capture.is_open()) {
        capture.close();
        std::ofstream manifest(output / "manifest.json");
        manifest.exceptions(std::ios::badbit | std::ios::failbit);
        const auto text = std::format("{{\"profile\":\"{}\",\"cases\":{},\"real_input_rows\":{},\"all_widths\":256,"
                                      "\"whole_model_acceptance\":false,\"performance_acceptance\":false}}\n",
                                      gpu::metal_routing_math_profile,
                                      cases,
                                      real_rows);
        manifest.write(text.data(), text.size());
        manifest.close();
    }
    std::println("PASS GPU routing cases={} real_rows={} widths1..256 both policies /probability ties /extremes "
                 "/device scale /original bounds; max_abs={:.17g}",
                 cases,
                 real_rows,
                 maximum);
}
/** @brief 设备权重缩放后直接投影，只下载末端。 @param library 新库。 */
void chain(const std::filesystem::path& library) {
    auto device = take(gpu::MetalMatvec::create(library));
    const std::array<float, 2> logits{0, 0};
    auto x = take(device.upload_vector(logits));
    auto selection = take(device.route(x, {2, moe::WeightPolicy::original_probability}));
    std::array<float, 64> values{};
    std::array<float, 4096> identity{};
    for (size_t i = 0; i < 64; ++i) {
        values[i] = float(int(i) - 32);
        identity[i * 64 + i] = 1;
    }
    auto input = take(device.upload_vector(values));
    auto scaled = take(device.scale_by_weight(input, selection.weights, 1));
    auto matrix = take(device.upload(DType::f32, std::as_bytes(std::span(identity)), 64, 64));
    const auto output = take(device.download(take(device.project(matrix, scaled))));
    for (size_t i = 0; i < values.size(); ++i) {
        require(output[i] == values[i] * .5f, ErrorCode::numerical, "Routing projection chain");
    }
    std::println("PASS route -> resident weight scale -> projection /only final download");
}
/** @brief 前置拒绝、精确预算、旧库兼容和提交后故障隔离。 @param library 新库。 @param old 可选旧库。 */
void controls(const std::filesystem::path& library, const std::filesystem::path& old) {
    auto device = take(gpu::MetalMatvec::create(library));
    auto other = take(gpu::MetalMatvec::create(library));
    const std::array<float, 2> values{0, 1};
    auto x = take(device.upload_vector(values));
    auto foreign = take(other.upload_vector(values));
    gpu::MetalVector empty;
    for (const auto& result : {device.route(x, {0, moe::WeightPolicy::original_probability}),
                               device.route(x, {3, moe::WeightPolicy::original_probability}),
                               device.route(foreign, {1, moe::WeightPolicy::original_probability}),
                               device.route(empty, {1, moe::WeightPolicy::original_probability}),
                               device.route(x, {1, static_cast<moe::WeightPolicy>(77)})}) {
        require(!result, ErrorCode::numerical, "Routing invalid preflight accepted");
    }
    auto wide = take(device.upload_vector(std::vector<float>(257)));
    require(!device.route(wide, {1, moe::WeightPolicy::original_probability}),
            ErrorCode::numerical,
            "Routing expert limit");
    require(!device.scale_by_weight(x, x, 2) && !device.scale_by_weight(x, foreign, 0) &&
                !device.scale_by_weight(foreign, x, 0) && !device.scale_by_weight(x, wide, 0) && !device.failed(),
            ErrorCode::numerical,
            "Routing scale preflight");
    const auto charge = device.resident_bytes();
    require(std::fesetround(FE_DOWNWARD) == 0, ErrorCode::unsupported, "Routing rounding switch");
    const auto refused = device.route(x, {1, moe::WeightPolicy::original_probability});
    const auto scale_refused = device.scale_by_weight(x, x, 0);
    require(std::fesetround(FE_TONEAREST) == 0, ErrorCode::unsupported, "Routing rounding restore");
    require(!refused && !scale_refused && !device.failed() && device.resident_bytes() == charge,
            ErrorCode::numerical,
            "Routing rounding refusal changed state");
    auto moved = std::move(device);
    require(!device.has_routing_kernel() && device.routing_math_profile().empty() &&
                !device.route(x, {1, moe::WeightPolicy::original_probability}),
            ErrorCode::numerical,
            "Routing moved metadata");
    (void)take(moved.route(x, {1, moe::WeightPolicy::original_probability}));
    for (uint64_t budget : {27u, 28u}) {
        auto tight = take(gpu::MetalMatvec::create(library, budget));
        auto input = take(tight.upload_vector(values));
        auto result = tight.route(input, {1, moe::WeightPolicy::original_probability});
        require(bool(result) == (budget == 28) && !tight.failed() && tight.resident_bytes() == (result ? 20u : 8u),
                ErrorCode::numerical,
                "Routing exact workspace budget");
    }
    for (uint64_t budget : {23u, 24u}) {
        auto tight = take(gpu::MetalMatvec::create(library, budget));
        auto input = take(tight.upload_vector(values));
        const std::array<float, 1> weight{.5};
        auto w = take(tight.upload_vector(weight));
        auto result = tight.scale_by_weight(input, w, 0);
        require(bool(result) == (budget == 24) && !tight.failed() && tight.resident_bytes() == (result ? 20u : 12u),
                ErrorCode::numerical,
                "Routing scale exact workspace budget");
    }
    for (const auto& bad : {std::array<float, 2>{-1, .5}, std::array<float, 2>{2, .5}}) {
        auto isolated = take(gpu::MetalMatvec::create(library));
        auto a = take(isolated.upload_vector(values));
        auto w = take(isolated.upload_vector(bad));
        const auto result = isolated.scale_by_weight(a, w, 1);
        require(!result && result.error().code == ErrorCode::numerical && isolated.failed() &&
                    !isolated.route(a, {1, moe::WeightPolicy::original_probability}) && !isolated.download(a),
                ErrorCode::numerical,
                "Routing invalid unselected GPU weight isolation");
    }
    if (!old.empty()) {
        auto legacy = take(gpu::MetalMatvec::create(old));
        auto a = take(legacy.upload_vector(values));
        const auto result = legacy.route(a, {1, moe::WeightPolicy::original_probability});
        const auto scale = legacy.scale_by_weight(a, a, 0);
        require(!legacy.has_routing_kernel() && legacy.routing_math_profile().empty() && !result &&
                    result.error().code == ErrorCode::unsupported && !scale &&
                    scale.error().code == ErrorCode::unsupported && !legacy.failed() && legacy.resident_bytes() == 8,
                ErrorCode::numerical,
                "Routing legacy library preflight");
    }
    std::println(
        "PASS routing ownership /shape /policy /FE /move /exact budgets /invalid GPU weight isolation /old capability");
}
} // namespace
/** @brief 运行实际GPU组件验证。 @param argc 参数数。 @param argv LIB [NEW_CAPTURE [OLD_LIB [REAL_ROWS]]]。
 * @return 成功零，错误一。
 */
int main(int argc, char** argv) {
    try {
        require(
            argc >= 2 && argc <= 5, ErrorCode::invalid_argument, "Expected LIB [NEW_CAPTURE [OLD_LIB [REAL_ROWS]]]");
        arithmetic(argv[1],
                   argc >= 3 ? std::filesystem::path(argv[2]) : std::filesystem::path{},
                   argc == 5 ? std::filesystem::path(argv[4]) : std::filesystem::path{});
        chain(argv[1]);
        controls(argv[1], argc >= 4 ? std::filesystem::path(argv[3]) : std::filesystem::path{});
        require(std::fflush(stdout) == 0, ErrorCode::io, "Routing progress flush");
        test::gpu_runtime_identity(KS_EXPECTED_LLVM_ROOT);
        return 0;
    }
    catch (const std::exception& error) {
        std::println(stderr, "{}", error.what());
        return 1;
    }
}
