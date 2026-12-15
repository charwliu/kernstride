/** @file
 * @brief 手动浮点专家GPU组件：同输入原project逐位对照、上传保真、预算及隔离。
 * @note 本文件不自动注册设备测试；--help及无参均在运行库记录和设备创建之前退出。
 * 大夹具仅比较所选专家完整出口；小夹具逐基向量覆盖每个专家的全部权重，无矩阵下载声明。
 */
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
#include "kernstride/json.hpp"
#include "kernstride/metal_matvec.hpp"
#include "../../src/metal/tensor_dispatch_internal.hpp"
#include "runtime.hpp"

namespace {
using namespace engine;
using Device = gpu::MetalMatvec;
using Reduction = cpu::DotReduction;
using Bytes = std::span<const std::byte>;
constexpr std::array modes{
    Reduction::arm_fma16, Reduction::arm_fma64, Reduction::arm_fma64_unblocked, Reduction::arm_matrix_fma64};
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
static_assert(std::endian::native == std::endian::little);
/** @brief 断言条件。 @param ok 条件。 @param label 定位信息。 */
void check(bool ok, std::string_view label) {
    require(ok, ErrorCode::numerical, label);
}
/** @brief 提取结果，保留原始错误。 @tparam T 成功类型。 @param result 结果。 @return 成功值。 */
template <class T>
T take(Result<T> result) {
    if (!result) {
        fail_owned(std::move(result).error());
    }
    return std::move(*result);
}
/** @brief 检查拒绝类别。 @tparam T 成功类型。 @param result 结果。 @param code 类别。 @param label 定位。 */
template <class T>
void rejected(Result<T> result, ErrorCode code, std::string_view label) {
    check(!result, std::format("{} unexpectedly succeeded", label));
    check(result.error().code == code,
          std::format("{} actual={} expected={}: {}",
                      label,
                      error_name(result.error().code),
                      error_name(code),
                      result.error().message));
}
/** @brief 比较所有F32位，包括符号零。 @param a 实际。 @param b 原GPU参考。 @param label 定位。 */
void exact(std::span<const float> a, std::span<const float> b, std::string_view label) {
    check(a.size() == b.size(), std::format("{} size", label));
    for (size_t i = 0; i < a.size(); ++i) {
        const auto x = std::bit_cast<uint32_t>(a[i]), y = std::bit_cast<uint32_t>(b[i]);
        check(x == y, std::format("{} index={} actual={:08x} expected={:08x}", label, i, x, y));
    }
}
/** @brief 自动恢复FE，保证拒绝测试不影响后续路由。 */
struct Rounding {
    int saved = std::fegetround(); ///< 进入时的舍入模式。
    /** @brief 恢复环境。 */
    ~Rounding() {
        std::fesetround(saved);
    }
    /** @brief 切换舍入模式。 @param mode 标准FE模式。 */
    void set(int mode) {
        check(std::fesetround(mode) == 0, "set host rounding");
    }
};
/** @brief 有限合成夹具，专家存储始终分立且视图首字节刻意偏移1。 */
struct Fixture {
    DType type;                                  ///< 存储格式。
    uint32_t n, rows, cols;                      ///< 专家数、单专家行数、列数。
    std::vector<std::vector<std::byte>> storage; ///< 每份仅存自己的权重与首字节填充。
    std::vector<float> input;                    ///< 有限输入，含抵消及尾列。
    /** @brief 生成有符号、跨数量级且确定的有限权重；不拼接专家。
     * @param dtype 格式。 @param experts 专家数。 @param r 行数。 @param c 列数。 */
    Fixture(DType dtype, uint32_t experts, uint32_t r, uint32_t c) :
        type(dtype), n(experts), rows(r), cols(c), storage(n), input(cols) {
        for (uint32_t col = 0; col < cols; ++col) {
            input[col] = std::ldexp(float(int((col * 17 + 13) % 41) - 20), int(col % 9) - 8);
        }
        const size_t width = type == DType::f32 ? 4 : 2;
        for (uint32_t e = 0; e < n; ++e) {
            storage[e].resize(1 + size_t(rows) * cols * width);
            for (uint32_t row = 0; row < rows; ++row) {
                for (uint32_t col = 0; col < cols; ++col) {
                    const auto k = col * 1664525u + row * 1013904223u + e * 69069u + 1u;
                    float value = std::ldexp(float(int((k >> 9) % 511) - 255), int(k % 17) - 16);
                    if (value == 0) {
                        value = .125f; // 小夹具基向量可观测每个非零有限权重。
                    }
                    put(e, size_t(row) * cols + col, value);
                }
            }
        }
    }
    /** @brief 按格式写一个真实元素。 @param e 专家号。 @param index 元素。 @param value F32值。 */
    void put(uint32_t e, size_t index, float value) {
        auto bits = std::bit_cast<uint32_t>(value);
        if (type == DType::f32) {
            std::memcpy(storage[e].data() + 1 + 4 * index, &bits, 4);
        } else {
            const auto bf16 = static_cast<uint16_t>(bits >> 16);
            std::memcpy(storage[e].data() + 1 + 2 * index, &bf16, 2);
        }
    }
    /** @brief 返回真实边界内的小端未对齐视图。 @return 分立专家元数据。 */
    std::vector<Bytes> parts() const {
        std::vector<Bytes> out;
        for (const auto& bytes : storage) {
            out.push_back(Bytes(bytes).subspan(1));
        }
        return out;
    }
    /** @brief 全部权重字节数。 @return 不含主机首字节填充。 */
    uint64_t bytes() const {
        return uint64_t(n) * rows * cols * (type == DType::f32 ? 4 : 2);
    }
};
/** @brief 原始采集：完整输入、分立源权重、ID及所有比较出口；失败保留complete=false。 */
class Capture {
    std::filesystem::path folder_; ///< 空路径表示不采集。
    json::Value::Array pairs_;     ///< 实际已采集的比较索引。
    /** @brief 重写清单。 @param complete 全部断言完成。 @param old_checked 可选旧库完成。 */
    void manifest(bool complete, bool old_checked) const {
        if (folder_.empty()) {
            return;
        }
        std::ofstream file(folder_ / "manifest.json");
        file.exceptions(std::ios::badbit | std::ios::failbit);
        file << json::dump(json::Value(json::Value::Object{
                    {"schema", json::Value("tiny-device-expert-projection-independent-v1")},
                    {"complete", json::Value(complete)},
                    {"old_library_checked", json::Value(old_checked)},
                    {"reference", json::Value("same-input-original-GPU-project-explicit-host-ID-row-range")},
                    {"matrix_download_performed", json::Value(false)},
                    {"full_weight_coverage", json::Value("small-3x2x7-fixture-every-expert-every-basis-column")},
                    {"large_weight_coverage", json::Value("selected-experts-full-output-and-independent-part-upload")},
                    {"whole_model_acceptance", json::Value(false)},
                    {"performance_acceptance", json::Value(false)},
                    {"pairs", json::Value(pairs_)}}))
             << '\n';
        file.close();
    }

public:
    /** @brief 独占新目录；在设备创建前写未完成清单。 @param folder 新路径或空。 */
    explicit Capture(std::filesystem::path folder) : folder_(std::move(folder)) {
        if (!folder_.empty()) {
            check(std::filesystem::create_directory(folder_), "NEW_CAPTURE must not exist");
            manifest(false, false);
        }
    }
    /** @brief 保存完整对象数组。 @tparam T 元素。 @param name 名称。 @param values 真实视图。 */
    template <class T>
    void save(std::string_view name, std::span<const T> values) const {
        if (folder_.empty()) {
            return;
        }
        std::ofstream file(folder_ / name, std::ios::binary);
        file.exceptions(std::ios::badbit | std::ios::failbit);
        file.write(reinterpret_cast<const char*>(values.data()), static_cast<std::streamsize>(values.size_bytes()));
        file.close();
    }
    /** @brief 保存未拼接的输入夹具。 @param label 唯一标签。 @param f 有限权重与输入。 */
    void fixture(std::string_view label, const Fixture& f) const {
        save(std::format("{}-input.f32", label), std::span<const float>(f.input));
        const auto parts = f.parts();
        for (size_t i = 0; i < parts.size(); ++i) {
            save(std::format("{}-expert-{}.{}", label, i, f.type == DType::f32 ? "f32" : "bf16"), parts[i]);
        }
    }
    /** @brief 比较前保存两个完整出口；断言失败也保留差异。
     * @param label 唯一阶段。 @param actual 新GPU值。 @param expected 原GPU参考。 */
    void pair(std::string_view label, std::span<const float> actual, std::span<const float> expected) {
        const auto prefix = std::format("pair-{:04}", pairs_.size());
        save(prefix + "-new.f32", actual);
        save(prefix + "-old.f32", expected);
        pairs_.emplace_back(json::Value::Object{{"prefix", json::Value(prefix)},
                                                {"label", json::Value(std::string(label))},
                                                {"elements", json::number(uint64_t(actual.size()))}});
        manifest(false, false);
        exact(actual, expected, label);
    }
    /** @brief 仅全部所选检查通过才完成。 @param old_checked 旧库检查完成。 */
    void finish(bool old_checked) const {
        manifest(true, old_checked);
    }
};
/** @brief 通过真实route_device生成不透明索引；最大ID排首，完整选择覆盖零ID。
 * @param device 上下文。 @param n 专家数。 @param k 选中数。 @return 设备路由。 */
gpu::MetalDeviceRouting route(Device& device, uint32_t n, uint32_t k) {
    std::vector<float> logits(n);
    for (uint32_t i = 0; i < n; ++i) {
        logits[i] = float(i) / 32;
    }
    auto input = take(device.upload_vector(logits));
    return take(device.route_device(input, {k, moe::WeightPolicy::original_probability}));
}
/** @brief 对每个模式和选中位置比较所有输出位；原入口显式选择主机诊断ID区间。
 * @param device 上下文。 @param f 夹具。 @param k 选择数。 @param label 标签。 @param capture 采集。 */
void compare_case(Device& device, Fixture& f, uint32_t k, std::string_view label, Capture& capture) {
    check(device.resident_bytes() == 0, "case starts with zero charges");
    capture.fixture(label, f);
    {
        const auto parts = f.parts();
        auto matrix = take(device.upload_experts(f.type, parts, f.rows, f.cols));
        check(matrix.valid() && matrix.rows() == uint64_t(f.n) * f.rows && matrix.columns() == f.cols &&
                  matrix.storage_type() == f.type && device.resident_bytes() == f.bytes(),
              "aggregate metadata/accounting");
        auto input = take(device.upload_vector(f.input));
        auto routed = route(device, f.n, k);
        const auto ids = take(device.download(routed.experts)); // 仅给原project诊断参考，绝不传回新入口。
        check(ids.size() == k && ids.front() == f.n - 1, "nonzero/tail expert actually selected");
        capture.save(std::format("{}-ids.u32", label), std::span<const uint32_t>(ids));
        const auto base = device.resident_bytes();
        for (auto mode : modes) {
            check(device.has_floating_expert_kernel(gpu::detail::dense_order(mode)),
                  "full library per-mode floating capability");
            for (uint32_t selected = 0; selected < k; ++selected) {
                const auto tag = std::format("{}-mode{}-selected{}-id{}-rows{}-cols{}",
                                             label,
                                             int(mode),
                                             selected,
                                             ids[selected],
                                             f.rows,
                                             f.cols);
                {
                    auto actual = take(device.project_expert_gpu(
                        matrix, input, routed.experts, selected, f.rows, gpu::detail::dense_order(mode)));
                    check(actual.size() == f.rows && device.resident_bytes() == base + uint64_t(f.rows) * 4,
                          "only complete output retained; temporary status refunded");
                    auto reference = take(device.project(
                        matrix, input, {uint64_t(ids[selected]) * f.rows, f.rows, gpu::detail::dense_order(mode)}));
                    const auto expected = take(device.download(reference));
                    if ((f.n == 256 && f.cols == 4097) || (f.rows == 512 && f.cols == 4096)) {
                        if (mode != Reduction::arm_fma16) {
                            const bool blocked =
                                mode == Reduction::arm_fma64 || (mode == Reduction::arm_matrix_fma64 &&
                                                                 uint64_t(f.rows) * f.cols >= (uint64_t{1} << 21));
                            check(expected.front() == (blocked ? 0.f : 1.f),
                                  "threshold fixture distinguishes blocked zero from unblocked one");
                        }
                    }
                    capture.pair(tag, take(device.download(actual)), expected);
                    // 分立原上传同时约束聚合复制偏移；没有CPU大拼接副本。
                    auto single = take(device.upload(f.type, parts[ids[selected]], f.rows, f.cols));
                    auto independent = take(device.project(single, input, {0, f.rows, gpu::detail::dense_order(mode)}));
                    capture.pair(
                        tag + "-separate-part", take(device.download(actual)), take(device.download(independent)));
                }
                check(!device.failed() && device.resident_bytes() == base,
                      "all pair outputs and reference part refunded");
            }
        }
        exact(take(device.download(input)), f.input, "all input bits preserved");
        check(take(device.download(routed.experts)) == ids, "all device ID metadata/bits preserved");
    }
    check(!device.failed() && device.resident_bytes() == 0, "full case refund");
    std::println("PASS {} experts={} rows={} cols={} top_k={}", label, f.n, f.rows, f.cols, k);
}
/** @brief 固定小计划，包含阈值判别夹具；不做数千次重复矩阵扫描。
 * @param library 完整库。 @param capture 原始采集。 */
void arithmetic(const std::filesystem::path& library, Capture& capture) {
    auto device = take(Device::create(library));
    struct Shape {
        uint32_t n, rows, cols, k;
    }; // 仅元数据，无大数组。
    constexpr std::array shapes{
        Shape{1, 1, 1, 1},
        Shape{3, 3, 7, 3},
        Shape{4, 2, 15, 3},
        Shape{4, 2, 16, 3},
        Shape{4, 2, 17, 3},
        Shape{4, 2, 63, 3},
        Shape{4, 2, 64, 3},
        Shape{4, 2, 65, 3},
        Shape{3, 2, 2048, 3},
        Shape{3, 2, 2049, 3},
        Shape{3, 2, 4097, 1},
        Shape{256, 2, 4097, 3}, // 聚合超过2^21，单专家8194项；须选未分块模式。
        Shape{2, 512, 4096, 2}  // 单专家恰2^21，须选分块模式。
    };
    for (auto type : {DType::f32, DType::bf16}) {
        for (size_t i = 0; i < shapes.size(); ++i) {
            const auto s = shapes[i];
            Fixture f(type, s.n, s.rows, s.cols);
            if (i + 2 >= shapes.size()) {
                // 分块首面板(2^24+1)丢1，次面板-2^24后为0；未分块lane0抵消后lane1留下1。
                // 两种存储均精确表达这些数，使阈值错误不能被恰好相同的结果掩盖。
                std::ranges::fill(f.input, 1.f);
                for (uint32_t e = 0; e < f.n; ++e) {
                    for (uint32_t col = 0; col < f.cols; ++col) {
                        f.put(e, col, 0.f);
                    }
                    f.put(e, 0, 0x1p24f);
                    f.put(e, 1, 1.f);
                    f.put(e, 2048, -0x1p24f);
                }
            }
            compare_case(device, f, s.k, std::format("{}-shape{}", type == DType::f32 ? "f32" : "bf16", i), capture);
        }
        Fixture edges(type, 3, 2, 17);
        for (uint32_t e = 0; e < edges.n; ++e) {
            for (uint32_t row = 0; row < edges.rows; ++row) {
                for (uint32_t col = 0; col < edges.cols; ++col) {
                    const float tiny = type == DType::f32 ? 0x1p-149f : 0x1p-133f;
                    const std::array values{tiny, -tiny, 0.f, -0.f, 0x1p-126f, -0x1p-126f, 1.f, -1.f};
                    edges.put(e, size_t(row) * edges.cols + col, values[(e + row + col) % values.size()]);
                }
            }
        }
        for (uint32_t col = 0; col < edges.cols; ++col) {
            edges.input[col] = col % 3 == 0 ? .5f : (col % 3 == 1 ? 1.f : -1.f);
        }
        compare_case(device, edges, 3, std::format("ieee-edges-{}", int(type)), capture);
    }
}
/** @brief 小夹具逐专家逐列基向量投影，覆盖全部权重，并覆写主机源检验上传独立所有权。
 * @param library 完整库。 @param capture 原始采集。 */
void full_small_weights(const std::filesystem::path& library, Capture& capture) {
    auto device = take(Device::create(library));
    for (auto type : {DType::f32, DType::bf16}) {
        Fixture f(type, 3, 2, 7);
        const auto label = std::format("full-basis-{}", int(type));
        capture.fixture(label, f);
        {
            const auto parts = f.parts();
            auto matrix = take(device.upload_experts(type, parts, f.rows, f.cols));
            std::vector<gpu::MetalMatrix> originals;
            for (const auto part : parts) {
                originals.push_back(take(device.upload(type, part, f.rows, f.cols)));
            }
            auto routed = route(device, f.n, f.n);
            const auto ids = take(device.download(routed.experts));
            capture.save(label + "-ids.u32", std::span<const uint32_t>(ids));
            for (auto& storage : f.storage) {
                std::ranges::fill(storage, std::byte{0});
            }
            for (uint32_t col = 0; col < f.cols; ++col) {
                std::vector<float> basis(f.cols, 0.f);
                basis[col] = 1;
                auto input = take(device.upload_vector(basis));
                capture.save(std::format("{}-basis{}.f32", label, col), std::span<const float>(basis));
                for (uint32_t selected = 0; selected < f.n; ++selected) {
                    auto actual = take(device.project_expert_gpu(
                        matrix, input, routed.experts, selected, f.rows, tensor::ProjectionOrder::arm_fma16));
                    auto old = take(device.project(
                        originals[ids[selected]], input, {0, f.rows, tensor::ProjectionOrder::arm_fma16}));
                    capture.pair(std::format("{}-column{}-selected{}-id{}", label, col, selected, ids[selected]),
                                 take(device.download(actual)),
                                 take(device.download(old)));
                }
                exact(take(device.download(input)), basis, "basis input preserved");
            }
        }
        check(device.resident_bytes() == 0 && !device.failed(), "basis/source-lifetime charges refunded");
    }
    std::println("PASS all small fixture weights by every expert/every basis column; source overwritten after upload");
}
/** @brief 上传拒绝必须检查未选中的所有part，且不留下部分缓存。
 * @param library 完整库。 */
void upload_rejections(const std::filesystem::path& library) {
    auto device = take(Device::create(library));
    auto anchor = take(device.upload_vector(std::array{1.f}));
    for (auto type : {DType::f32, DType::bf16}) {
        Fixture f(type, 3, 2, 3);
        const auto parts = f.parts();
        rejected(device.upload_experts(type, {}, 2, 3), ErrorCode::invalid_argument, "empty parts");
        std::vector<Bytes> too_many(257, parts.front());
        rejected(device.upload_experts(type, too_many, 2, 3), ErrorCode::invalid_argument, "257 parts");
        rejected(device.upload_experts(DType::f16, parts, 2, 3), ErrorCode::unsupported, "upload bad dtype");
        rejected(device.upload_experts(type, parts, 0, 3), ErrorCode::invalid_argument, "upload zero rows");
        rejected(device.upload_experts(type, parts, 2, 0), ErrorCode::invalid_argument, "upload zero columns");
        for (size_t index = 0; index < parts.size(); ++index) {
            auto bad = parts;
            bad[index] = bad[index].first(bad[index].size() - 1);
            rejected(device.upload_experts(type, bad, 2, 3), ErrorCode::bounds, "different part length");
        }
        for (uint32_t e = 0; e < f.n; ++e) {
            for (auto bad : {std::numeric_limits<float>::infinity(),
                             -std::numeric_limits<float>::infinity(),
                             std::numeric_limits<float>::quiet_NaN()}) {
                Fixture invalid(type, 3, 2, 3);
                invalid.put(e, 5, bad);
                rejected(device.upload_experts(type, invalid.parts(), 2, 3),
                         ErrorCode::numerical,
                         "nonfinite first/middle/last part final element");
                check(device.resident_bytes() == 4 && !device.failed(), "nonfinite upload no partial cache/poison");
            }
        }
        {
            auto retry = take(device.upload_experts(type, parts, 2, 3));
            check(device.resident_bytes() == 4 + f.bytes(), "healthy upload retry exact aggregate charge");
        }
        check(device.resident_bytes() == 4 && !device.failed(), "upload rejects/refund preserve anchor");
    }
    exact(take(device.download(anchor)), std::array{1.f}, "anchor remains usable after all upload refusals");
    anchor = gpu::MetalVector{};
    check(device.resident_bytes() == 0, "upload anchor refund");
    std::println("PASS upload shapes/all-part finiteness/no partial cache");
}
/** @brief 完整聚合缓存预算、已有常驻占用、投影出口和状态临时峰值的精确边界。
 * @param library 完整库。 */
void budgets(const std::filesystem::path& library) {
    for (auto type : {DType::f32, DType::bf16}) {
        Fixture f(type, 3, 2, 7);
        for (uint64_t available : {f.bytes() - 1, f.bytes()}) {
            auto device = take(Device::create(library, available + 4));
            auto anchor = take(device.upload_vector(std::array{1.f}));
            if (available < f.bytes()) {
                for (int repeat = 0; repeat < 2; ++repeat) {
                    rejected(device.upload_experts(type, f.parts(), 2, 7),
                             ErrorCode::resource_limit,
                             "each part fits but whole aggregate exceeds remaining budget by one");
                    check(device.resident_bytes() == 4 && !device.failed(), "budget refusal refunds/no poison");
                }
                anchor = gpu::MetalVector{};
                auto retry = take(device.upload_experts(type, f.parts(), 2, 7));
                check(device.resident_bytes() == f.bytes(), "retry uses refunded preexisting charge");
            } else {
                {
                    auto matrix = take(device.upload_experts(type, f.parts(), 2, 7));
                    check(device.resident_bytes() == f.bytes() + 4, "aggregate exact remaining budget accepted");
                }
                check(device.resident_bytes() == 4, "complete matrix charge refunded");
            }
        }
        Fixture small(type, 2, 2, 3);
        const uint64_t base = small.bytes() + 12 + 8 + 4 + 4; // 矩阵、输入、概率、权重、编号；logits已释放。
        for (uint64_t workspace : {11u, 12u}) {
            auto device = take(Device::create(library, base + workspace));
            {
                // 路由先完成并释放logits，避免路由自身的临时峰值掩盖待测投影边界。
                auto routed = route(device, 2, 1);
                auto matrix = take(device.upload_experts(type, small.parts(), 2, 3));
                auto input = take(device.upload_vector(small.input));
                check(device.resident_bytes() == base, "exact pre-projection persistent bytes");
                if (workspace == 11) {
                    for (int retry = 0; retry < 2; ++retry) {
                        rejected(device.project_expert_gpu(matrix, input, routed.experts, 0, 2),
                                 ErrorCode::resource_limit,
                                 "output 8 plus status 4 exceeds available by one");
                        check(device.resident_bytes() == base && !device.failed(), "output budget no leak/poison");
                    }
                    routed.probabilities = gpu::MetalVector{};
                    {
                        auto retry = take(device.project_expert_gpu(matrix, input, routed.experts, 0, 2));
                    }
                    check(device.resident_bytes() == base - 8, "output retry after independent probability refund");
                } else {
                    {
                        auto output = take(device.project_expert_gpu(matrix, input, routed.experts, 0, 2));
                        check(device.resident_bytes() == base + 8, "exact peak succeeds and status refunded");
                    }
                    check(device.resident_bytes() == base, "output independently refunded");
                }
            }
            check(device.resident_bytes() == 0 && !device.failed(), "all budget-test owners refunded");
        }
    }
    std::println("PASS complete aggregate/remaining budget and output+status peak/refund/retry");
}
/** @brief 形状、来源、选择、模式、FE及空/移动状态前置拒绝。
 * @param library 完整库。 @param capture FE下的64路原入口对照。 */
void preflight(const std::filesystem::path& library, Capture& capture) {
    auto device = take(Device::create(library));
    auto other = take(Device::create(library));
    Fixture f(DType::f32, 3, 2, 7);
    auto matrix = take(device.upload_experts(f.type, f.parts(), 2, 7));
    auto input = take(device.upload_vector(f.input));
    auto ids = route(device, 3, 3);
    auto other_matrix = take(other.upload_experts(f.type, f.parts(), 2, 7));
    auto other_input = take(other.upload_vector(f.input));
    auto other_ids = route(other, 3, 3);
    auto wrong_ids = route(device, 2, 1);
    auto wrong_input = take(device.upload_vector(std::array{1.f}));
    auto wrong_matrix = take(device.upload(DType::f32, f.parts().front(), 2, 7));
    const auto base = device.resident_bytes(), other_base = other.resident_bytes();
    rejected(device.project_expert_gpu(other_matrix, input, ids.experts, 0, 2),
             ErrorCode::invalid_argument,
             "foreign matrix");
    rejected(device.project_expert_gpu(matrix, other_input, ids.experts, 0, 2),
             ErrorCode::invalid_argument,
             "foreign input");
    rejected(
        device.project_expert_gpu(matrix, input, other_ids.experts, 0, 2), ErrorCode::invalid_argument, "foreign IDs");
    rejected(device.project_expert_gpu(matrix, input, wrong_ids.experts, 0, 2),
             ErrorCode::invalid_argument,
             "wrong expert count");
    rejected(device.project_expert_gpu(wrong_matrix, input, ids.experts, 0, 2),
             ErrorCode::invalid_argument,
             "incomplete total rows");
    rejected(device.project_expert_gpu(matrix, wrong_input, ids.experts, 0, 2),
             ErrorCode::invalid_argument,
             "input columns");
    for (uint32_t rows : {0u, 1u, 3u, UINT32_MAX}) {
        rejected(device.project_expert_gpu(matrix, input, ids.experts, 0, rows),
                 ErrorCode::invalid_argument,
                 "wrong rows_per");
    }
    for (uint32_t selected : {3u, UINT32_MAX}) {
        rejected(device.project_expert_gpu(matrix, input, ids.experts, selected, 2),
                 ErrorCode::invalid_argument,
                 "illegal selected");
    }
    for (auto mode : {Reduction::sequential_f32, static_cast<Reduction>(999)}) {
        check(!device.has_floating_expert_kernel(gpu::detail::dense_order(mode)), "unsupported mode has no capability");
        rejected(device.project_expert_gpu(matrix, input, ids.experts, 0, 2, gpu::detail::dense_order(mode)),
                 ErrorCode::unsupported,
                 "bad mode");
    }
    gpu::MetalMatrix empty_matrix;
    gpu::MetalVector empty_input;
    gpu::MetalExpertIndices empty_ids;
    rejected(
        device.project_expert_gpu(empty_matrix, input, ids.experts, 0, 2), ErrorCode::invalid_argument, "empty matrix");
    rejected(
        device.project_expert_gpu(matrix, empty_input, ids.experts, 0, 2), ErrorCode::invalid_argument, "empty input");
    rejected(device.project_expert_gpu(matrix, input, empty_ids, 0, 2), ErrorCode::invalid_argument, "empty IDs");
    auto moved_ids = std::move(ids.experts);
    rejected(device.project_expert_gpu(matrix, input, ids.experts, 0, 2), ErrorCode::invalid_argument, "moved IDs");
    ids.experts = std::move(moved_ids);
    {
        Rounding rounding;
        for (int fe : {FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO}) {
            rounding.set(fe);
            rejected(device.project_expert_gpu(matrix, input, ids.experts, 0, 2, tensor::ProjectionOrder::arm_fma16),
                     ErrorCode::unsupported,
                     "ARM16 requires nearest even");
            for (auto mode : {Reduction::arm_fma64, Reduction::arm_fma64_unblocked, Reduction::arm_matrix_fma64}) {
                auto actual =
                    take(device.project_expert_gpu(matrix, input, ids.experts, 0, 2, gpu::detail::dense_order(mode)));
                auto reference = take(device.project(matrix, input, {4, 2, gpu::detail::dense_order(mode)}));
                capture.pair(std::format("FE{}-mode{}", fe, int(mode)),
                             take(device.download(actual)),
                             take(device.download(reference)));
            }
        }
    }
    check(!device.failed() && device.resident_bytes() == base && !other.failed() &&
              other.resident_bytes() == other_base,
          "all preflight rejects preserve both contexts");
    {
        auto actual = take(device.project_expert_gpu(matrix, input, ids.experts, 1, 2));
        auto explicit_mode = take(
            device.project_expert_gpu(matrix, input, ids.experts, 1, 2, tensor::ProjectionOrder::arm_matrix_fma64));
        capture.pair("default-mode-selected1", take(device.download(actual)), take(device.download(explicit_mode)));
    }
    auto executor = std::move(device);
    check(!device.has_floating_expert_kernel() &&
              !device.has_floating_expert_kernel(tensor::ProjectionOrder::arm_fma16),
          "moved capability");
    rejected(
        device.project_expert_gpu(matrix, input, ids.experts, 0, 2), ErrorCode::invalid_argument, "moved executor");
    rejected(device.upload_experts(f.type, f.parts(), 2, 7), ErrorCode::invalid_argument, "moved upload executor");
    {
        auto retry = take(executor.project_expert_gpu(matrix, input, ids.experts, 0, 2));
    }
    check(executor.resident_bytes() == base && !executor.failed(), "executor move preserves original owners");
    std::println("PASS shape/context/selected/mode/FE/empty/moved preflight; 64 modes retain original FE policy");
}
/** @brief 有限大值乘2在GPU上产生非有限结果，隔离后拒绝旧句柄，新上下文显式重放。
 * @param library 完整库。 @param capture 恢复后的逐位参考。 @note 只能在获准设备运行后执行。 */
void failed_state(const std::filesystem::path& library, Capture& capture) {
    for (auto mode : modes) {
        auto device = take(Device::create(library));
        Fixture f(DType::f32, 2, 1, 1);
        f.put(0, 0, 1);
        f.put(1, 0, std::numeric_limits<float>::max());
        auto matrix = take(device.upload_experts(f.type, f.parts(), 1, 1));
        auto input = take(device.upload_vector(std::array{2.f}));
        auto routed = route(device, 2, 1);
        const auto base = device.resident_bytes();
        rejected(device.project_expert_gpu(matrix, input, routed.experts, 0, 1, gpu::detail::dense_order(mode)),
                 ErrorCode::numerical,
                 "finite max times two produces nonfinite GPU result");
        check(device.failed() && device.resident_bytes() == base, "submitted failure no output/status leak");
        rejected(device.project_expert_gpu(matrix, input, routed.experts, 0, 1, gpu::detail::dense_order(mode)),
                 ErrorCode::invalid_argument,
                 "failed retry");
        rejected(device.project(matrix, input, {0, 1, gpu::detail::dense_order(mode)}),
                 ErrorCode::invalid_argument,
                 "failed original project");
        rejected(device.download(input), ErrorCode::invalid_argument, "failed old vector download");
        rejected(device.download(routed.experts), ErrorCode::invalid_argument, "failed old IDs download");
        rejected(device.route_device(input, {1, moe::WeightPolicy::original_probability}), ErrorCode::invalid_argument, "failed old vector routing");
        rejected(device.upload_experts(f.type, f.parts(), 1, 1), ErrorCode::invalid_argument, "failed upload");
        auto fresh = take(Device::create(library));
        auto replay_matrix = take(fresh.upload_experts(f.type, f.parts(), 1, 1));
        auto replay_input = take(fresh.upload_vector(std::array{.5f}));
        auto replay_ids = route(fresh, 2, 1);
        rejected(
            fresh.project_expert_gpu(replay_matrix, input, replay_ids.experts, 0, 1, gpu::detail::dense_order(mode)),
            ErrorCode::invalid_argument,
            "fresh context rejects old vector");
        rejected(
            fresh.project_expert_gpu(replay_matrix, replay_input, routed.experts, 0, 1, gpu::detail::dense_order(mode)),
            ErrorCode::invalid_argument,
            "fresh context rejects old indices");
        {
            auto actual = take(fresh.project_expert_gpu(
                replay_matrix, replay_input, replay_ids.experts, 0, 1, gpu::detail::dense_order(mode)));
            auto old = take(fresh.project(replay_matrix, replay_input, {1, 1, gpu::detail::dense_order(mode)}));
            const auto result = take(fresh.download(actual));
            check(std::isfinite(result.front()) && result.front() > 0, "fresh replay finite positive");
            capture.pair(std::format("fresh-replay-mode{}", int(mode)), result, take(fresh.download(old)));
        }
        check(!fresh.failed(), "fresh context remains healthy");
        matrix = gpu::MetalMatrix{};
        input = gpu::MetalVector{};
        routed = gpu::MetalDeviceRouting{};
        check(device.failed() && device.resident_bytes() == 0, "failed context refunds all old owners");
    }
    std::println("PASS actual GPU nonfinite/failed isolation and fresh context replay for all four modes");
}
/** @brief 可选旧库须仍能原project和路由；新入口缺失必须unsupported，不分配或污染，不回退。
 * @param library 旧库。 @param capture 原GPU重试对照。 */
void old_library(const std::filesystem::path& library, Capture& capture) {
    auto device = take(Device::create(library));
    Fixture f(DType::f32, 2, 2, 7);
    auto matrix = take(device.upload_experts(f.type, f.parts(), 2, 7));
    auto input = take(device.upload_vector(f.input));
    auto routed = route(device, 2, 1);
    const auto ids = take(device.download(routed.experts));
    const auto base = device.resident_bytes();
    for (auto mode : modes) {
        check(!device.has_floating_expert_kernel(gpu::detail::dense_order(mode)),
              "OLD_LIB must lack each new floating entry");
        std::vector<float> before;
        {
            auto old =
                take(device.project(matrix, input, {uint64_t(ids.front()) * 2, 2, gpu::detail::dense_order(mode)}));
            before = take(device.download(old));
        }
        rejected(device.project_expert_gpu(matrix, input, routed.experts, 0, 2, gpu::detail::dense_order(mode)),
                 ErrorCode::unsupported,
                 "missing new floating kernel has no fallback");
        check(!device.failed() && device.resident_bytes() == base, "missing entry no allocation/poison");
        {
            auto retry =
                take(device.project(matrix, input, {uint64_t(ids.front()) * 2, 2, gpu::detail::dense_order(mode)}));
            capture.pair(std::format("OLD_LIB-original-retry-mode{}", int(mode)), take(device.download(retry)), before);
        }
        check(!device.failed() && device.resident_bytes() == base, "old original remains usable after rejection");
    }
    std::println("PASS OLD_LIB new API unsupported/no fallback/no poison; original project remains usable");
}
} // namespace
/** @brief 参数先于运行库检查与设备创建；不提供隐式库路径。
 * @param argc 参数数。 @param argv LIB [NEW_CAPTURE [OLD_LIB]]或--help。
 * @return 帮助或所有实际断言成功为0；无参、参数错误和断言失败为1。 */
int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--help") {
            std::println("Usage: {} LIB [NEW_CAPTURE [OLD_LIB]]", argv[0]);
            std::println("Manual GPU component checks; NEW_CAPTURE must not exist. No implicit CPU fallback.");
            require(std::fflush(stdout) == 0, ErrorCode::io, "help flush");
            return 0;
        }
        require(argc >= 2 && argc <= 4, ErrorCode::invalid_argument, "Expected LIB [NEW_CAPTURE [OLD_LIB]] or --help");
        for (int i = 1; i < argc; ++i) {
            require(argv[i][0] && !std::string_view(argv[i]).starts_with("--"),
                    ErrorCode::invalid_argument,
                    "Expected nonempty positional paths");
        }
        test::gpu_runtime_identity(KS_EXPECTED_LLVM_ROOT);
        Rounding rounding;
        rounding.set(FE_TONEAREST);
        Capture capture(argc >= 3 ? std::filesystem::path(argv[2]) : std::filesystem::path{});
        arithmetic(argv[1], capture);
        full_small_weights(argv[1], capture);
        upload_rejections(argv[1]);
        budgets(argv[1]);
        preflight(argv[1], capture);
        failed_state(argv[1], capture);
        if (argc == 4) {
            old_library(argv[3], capture);
        }
        std::println("PASS floating expert GPU component; old_library_checked={}", argc == 4);
        require(std::fflush(stdout) == 0, ErrorCode::io, "completion flush");
        capture.finish(argc == 4);
        return 0;
    }
    catch (const std::exception& error) {
        std::println(stderr, "FAIL floating expert GPU component: {}", error.what());
        return 1;
    }
}
