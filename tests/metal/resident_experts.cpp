/** @file
 * @brief 手动常驻专家后端组件：真实映射、旧接口独立GPU对照、缓存与代际拒绝的完整小数据采集。
 * @note --help在运行库记录及设备创建前退出；本组件不注册自动GPU执行，不是整模型oracle。
 */
#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <memory>
#include <print>
#include <string>
#include <type_traits>
#include <vector>
#include "kernstride/json.hpp"
#include "kernstride/metal_projection.hpp"
#include "runtime.hpp"

namespace {
using namespace engine;
using Backend = gpu::MetalProjectionBackend;
using Reduction = cpu::DotReduction;
using Sources = std::span<const Tensor* const>;
constexpr std::array modes{Reduction::arm_matrix_fma64, Reduction::arm_fma64, Reduction::arm_fma64_unblocked};
size_t checks = 0; ///< 未来实际执行时的断言计数，不替代采集数组。
static_assert(std::endian::native == std::endian::little && sizeof(float) == 4);

/** @brief 检查条件并计数。 @param good 条件。 @param label 定位。 */
void check(bool good, std::string_view label) {
    require(good, ErrorCode::numerical, label);
    ++checks;
}
/** @brief 提取真实结果，失败保留原始错误。 @tparam T 成功类型。 @param result 真实结果。 */
template <class T>
T take(Result<T> result) {
    if (!result) {
        fail_owned(std::move(result).error());
    }
    return std::move(*result);
}
/** @brief 提取真实void结果。 @param result 真实结果。 */
void take(Result<void> result) {
    if (!result) {
        fail_owned(std::move(result).error());
    }
}
/** @brief 从仍存活的真实Tensor容器建立请求。 @param tensors 不移动的源。 */
std::vector<const Tensor*> pointers(const std::vector<Tensor>& tensors) {
    std::vector<const Tensor*> result;
    for (const auto& tensor : tensors) {
        result.push_back(&tensor);
    }
    return result;
}
/** @brief 缓存、预算及全部计数的独立快照；用于证明拒绝没有副作用。 */
struct State {
    uint64_t bytes;
    size_t groups, matrices, norms;
    uint64_t rms_calls;
    Backend::ResidentCounters counters;
    bool failed;
    bool operator==(const State&) const = default;
};
/** @brief 读取真实后端快照。 @param backend 待查后端。 */
State state(const Backend& backend) {
    return {backend.resident_bytes(),
            backend.cached_expert_groups(),
            backend.cached_matrices(),
            backend.cached_norms(),
            backend.rms_calls(),
            backend.resident_counters(),
            backend.failed()};
}
/** @brief 输出实际资源及本组件关注的完整路由/投影边界计数。 */
json::Value describe(const State& value) {
    const auto& c = value.counters;
    return json::Value(json::Value::Object{{"resident_bytes", json::number(value.bytes)},
                                           {"groups", json::number(uint64_t(value.groups))},
                                           {"matrices", json::number(uint64_t(value.matrices))},
                                           {"norms", json::number(uint64_t(value.norms))},
                                           {"rms_calls", json::number(value.rms_calls)},
                                           {"failed", json::Value(value.failed)},
                                           {"uploads", json::number(c.uploads)},
                                           {"downloads", json::number(c.downloads)},
                                           {"projects", json::number(c.projects)},
                                           {"expert_projects", json::number(c.expert_projects)},
                                           {"routings", json::number(c.routings)},
                                           {"device_routings", json::number(c.device_routings)},
                                           {"routing_id_downloads", json::number(c.routing_id_downloads)},
                                           {"norm_calls", json::number(c.norms)},
                                           {"binaries", json::number(c.binaries)},
                                           {"scales", json::number(c.scales)},
                                           {"zeros", json::number(c.zeros)},
                                           {"ropes", json::number(c.ropes)},
                                           {"embeddings", json::number(c.embeddings)},
                                           {"attention_caches", json::number(c.attention_caches)},
                                           {"attentions", json::number(c.attentions)},
                                           {"attention_snapshots", json::number(c.attention_snapshots)},
                                           {"stable_silus", json::number(c.stable_silus)},
                                           {"weight_scales", json::number(c.weight_scales)},
                                           {"selections", json::number(c.selections)}});
}
/** @brief 独占新目录；先写未完成清单，逐次落盘完整小数组和元数据。 */
class Capture {
    std::filesystem::path folder_;
    std::string library_;
    json::Value::Array events_;

public:
    /** @brief 在设备创建前拒绝已存在目录。 @param path 新目录。 @param library 实际离线库。 */
    Capture(const std::filesystem::path& path, const std::filesystem::path& library) :
        folder_(std::filesystem::absolute(path)), library_(std::filesystem::absolute(library).string()) {
        check(std::filesystem::create_directory(folder_), "CAPTURE must be a new directory");
        manifest(false);
    }
    /** @brief 返回新目录。 */
    const std::filesystem::path& folder() const {
        return folder_;
    }
    /** @brief 清单仅在全部断言通过后置为完成；失败仍保留此前原始数组。 */
    void manifest(bool complete) const {
        std::ofstream file(folder_ / "manifest.json");
        file.exceptions(std::ios::failbit | std::ios::badbit);
        file << json::dump(json::Value(json::Value::Object{
                    {"schema", json::Value("resident-experts-component-v1")},
                    {"library", json::Value(library_)},
                    {"complete", json::Value(complete)},
                    {"assertions", json::number(uint64_t(checks))},
                    {"reference", json::Value("independent-backend-old-route-and-single-Tensor-project")},
                    {"whole_model_oracle", json::Value(false)},
                    {"Tiny_session_integrated", json::Value(false)},
                    {"driver_fault_injection", json::Value(false)},
                    {"numeric_overflow_fault_case", json::Value(true)},
                    {"events", json::Value(events_)}}))
             << '\n';
        file.close();
    }
    /** @brief 保存完整真实字节。 @param name 本次运行唯一文件名。 @param bytes 完整视图。 */
    void binary(std::string_view name, std::span<const std::byte> bytes) const {
        const auto path = folder_ / name;
        check(!std::filesystem::exists(path), "capture array never overwrites an earlier array");
        std::ofstream file(path, std::ios::binary);
        file.exceptions(std::ios::failbit | std::ios::badbit);
        file.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        file.close();
    }
    /** @brief 添加可独立复查的事件，不以PASS文本替代数组。 */
    void event(std::string_view label, json::Value::Object details) {
        events_.emplace_back(json::Value::Object{{"label", json::Value(std::string(label))},
                                                 {"details", json::Value(std::move(details))}});
        manifest(false);
    }
    /** @brief 比较前保存两份完整数组；F32比较包含符号零在内的全部位。 */
    template <class T>
    void pair(std::string_view label, std::span<const T> actual, std::span<const T> expected) {
        const auto prefix = std::format("pair-{:04}", events_.size());
        binary(prefix + "-new.bin", std::as_bytes(actual));
        binary(prefix + "-control.bin", std::as_bytes(expected));
        event(label,
              {{"prefix", json::Value(prefix)},
               {"element_type", json::Value(std::is_same_v<T, float> ? "f32" : "u32")},
               {"element_bytes", json::number(uint64_t(sizeof(T)))},
               {"elements", json::number(uint64_t(actual.size()))}});
        check(actual.size() == expected.size(), "full pair length");
        for (size_t i = 0; i < actual.size(); ++i) {
            check(std::bit_cast<uint32_t>(actual[i]) == std::bit_cast<uint32_t>(expected[i]),
                  std::format("{} element {} differs", label, i));
        }
    }
    /** @brief 保存每个张量的完整身份和映射路径；原权重已经作为分片文件保存。 */
    void sources(std::string_view label, const std::vector<Tensor>& weights) {
        json::Value::Array list;
        for (const auto& weight : weights) {
            json::Value::Array shape;
            for (const auto axis : weight.shape) {
                shape.push_back(json::number(axis));
            }
            list.emplace_back(json::Value::Object{
                {"name", json::Value(weight.name)},
                {"dtype", json::number(int64_t(weight.dtype))},
                {"shape", json::Value(std::move(shape))},
                {"offset", json::number(weight.offset)},
                {"bytes", json::number(weight.bytes)},
                {"owner_path", json::Value(weight.owner ? weight.owner->path().string() : "")},
                {"owner_address", json::number(uint64_t(reinterpret_cast<uintptr_t>(weight.owner.get())))}});
        }
        event(label, {{"ordered_sources", json::Value(std::move(list))}});
    }
};
/** @brief 全部源均来自两个不可变的小分片，偏移1；编码有限权重或显式NaN拒绝夹具。 */
struct Fixture {
    uint32_t n, rows, columns;
    std::vector<Tensor> weights;
    std::vector<float> input;
    std::vector<float> logits;
    /** @brief 构造未来运行的完整小映射，原始分片直接保存在新CAPTURE中。 */
    Fixture(Capture& capture, std::string_view tag, DType type, uint32_t experts = 3, uint32_t r = 3, uint32_t c = 7,
            bool nan = false, bool maximum = false) : n(experts), rows(r), columns(c), input(c), logits(n) {
        const size_t width = type == DType::f32 ? 4 : 2;
        const size_t part = size_t(rows) * columns * width;
        std::array<std::vector<std::byte>, 2> shards;
        for (auto& shard : shards) {
            shard.resize(1 + ((n + 1) / 2) * (part + 1));
        }
        for (uint32_t e = 0; e < n; ++e) {
            logits[e] = e % 2 ? -1.f : .25f; // 平局及非单调专家号。
            for (uint32_t row = 0; row < rows; ++row) {
                for (uint32_t col = 0; col < columns; ++col) {
                    const float value = float(e + 1) * .125f + float(int(row) - int(col)) * .03125f;
                    const uint32_t bits = nan && !e && !row && !col ? 0x7fc00000u
                                          : maximum                 ? 0x7f7fffffu
                                                                    : std::bit_cast<uint32_t>(value);
                    const auto offset = 1 + (e / 2) * (part + 1) + (row * columns + col) * width;
                    if (type == DType::f32) {
                        std::memcpy(shards[e % 2].data() + offset, &bits, 4);
                    } else {
                        const auto bf16 = static_cast<uint16_t>(bits >> 16);
                        std::memcpy(shards[e % 2].data() + offset, &bf16, 2);
                    }
                }
            }
        }
        std::array<std::shared_ptr<const MappedFile>, 2> owners;
        for (size_t i = 0; i < shards.size(); ++i) {
            const auto name = std::format("{}-shard{}.bin", tag, i);
            capture.binary(name, shards[i]);
            owners[i] = take(MappedFile::open(capture.folder() / name));
        }
        for (uint32_t e = 0; e < n; ++e) {
            weights.push_back({std::format("{}.expert{}", tag, e),
                               type,
                               {rows, columns},
                               1 + (e / 2) * (part + 1),
                               part,
                               owners[e % 2]});
        }
        for (uint32_t col = 0; col < columns; ++col) {
            input[col] = maximum ? std::numeric_limits<float>::max() : float(int(col % 5) - 2) * .25f;
        }
        capture.binary(std::format("{}-input.f32", tag), std::as_bytes(std::span(input)));
        capture.binary(std::format("{}-logits.f32", tag), std::as_bytes(std::span(logits)));
        capture.sources(tag, weights);
    }
    /** @brief 完整专家权重预算，不含源文件填充。 */
    uint64_t bytes() const {
        return uint64_t(n) * weights.front().bytes;
    }
};
/** @brief 保存真实拒绝和前后状态，再检查错误、健康、缓存、预算及所有计数均不变。 */
template <class F>
void rejected(Backend& backend, Capture& capture, std::string_view label, ErrorCode code, F&& call,
              bool expected_failed = false) {
    const auto before = state(backend);
    auto result = call();
    const auto after = state(backend);
    capture.event(label,
                  {{"before", describe(before)},
                   {"after", describe(after)},
                   {"success", json::Value(bool(result))},
                   {"error_code", json::Value(result ? "none" : std::string(error_name(result.error().code)))},
                   {"message", json::Value(result ? "" : result.error().message)}});
    check(!result && result.error().code == code, label);
    check(before == after && after.failed == expected_failed,
          "rejection preserves all counters, budget, caches and health");
}
/** @brief 创建真实独立后端；只从未来显式LIB调用路径进入。 */
std::unique_ptr<Backend> create(const std::filesystem::path& library, uint64_t budget = uint64_t{1} << 24) {
    auto backend = take(Backend::create(library, budget));
    check(backend->supports_device_routing(), "library requires device routing");
    for (const auto mode : modes) {
        check(backend->supports_expert_projection(mode), "library requires every backend64 expert reduction");
    }
    return backend;
}

/** @brief 对照独立后端的旧路由及单Tensor投影；主测试后端在显式下载前从不回读ID。 */
void compare_cases(Backend& backend, Backend& control, Fixture& fixture, Capture& capture) {
    const auto request = pointers(fixture.weights);
    for (const auto mode : modes) {
        for (const auto policy : {moe::WeightPolicy::original_probability, moe::WeightPolicy::normalized_selected}) {
            for (uint32_t k = 1; k <= fixture.n; ++k) {
                take(backend.reset()); // 保留完整group；每次从零边界计数开始。
                auto input = take(backend.upload_resident(fixture.input));
                auto logits = take(backend.upload_resident(fixture.logits));
                auto control_logits = take(control.upload_resident(fixture.logits));
                auto old = take(control.route_resident(*control_logits, k, policy));
                auto routed = take(backend.route_device_resident(*logits, k, policy));
                check(routed.indices && routed.indices->size() == k && routed.indices->expert_count() == fixture.n,
                      "typed device indices report exact routing dimensions");
                check(backend.resident_counters().routing_id_downloads == 0, "device route does not download IDs");
                const auto tag =
                    std::format("{}-mode{}-policy{}-k{}", fixture.weights.front().name, int(mode), int(policy), k);
                capture.pair<float>(tag + "-probabilities",
                                    take(backend.download_resident(*routed.probabilities)),
                                    take(control.download_resident(*old.probabilities)));
                capture.pair<float>(tag + "-weights",
                                    take(backend.download_resident(*routed.weights)),
                                    take(control.download_resident(*old.weights)));
                for (uint32_t selected = 0; selected < k; ++selected) {
                    check(old.experts[selected] < fixture.weights.size(), "old route ID within independent fixture");
                    const bool cold = backend.cached_expert_groups() == 0;
                    const auto before = backend.resident_bytes();
                    {
                        auto projected =
                            take(backend.project_expert_resident(request, *input, *routed.indices, selected, mode));
                        check(backend.resident_bytes() == before + (cold ? fixture.bytes() : 0) + fixture.rows * 4,
                              "only cold group and live output increase resident budget");
                        auto actual = take(backend.download_resident(*projected));
                        auto expected =
                            take(control.project(fixture.weights[old.experts[selected]], fixture.input, mode));
                        capture.pair<float>(
                            std::format("{}-selected{}-id{}", tag, selected, old.experts[selected]), actual, expected);
                    }
                    check(backend.resident_bytes() == before + (cold ? fixture.bytes() : 0),
                          "output release refunds budget; cached group remains");
                    check(backend.cached_expert_groups() == 1 && backend.cached_matrices() == 0 &&
                              backend.resident_counters().routing_id_downloads == 0,
                          "all projections remain on device indices with one complete group");
                }
                const auto hit_bytes = backend.resident_bytes();
                {
                    auto hit = take(backend.project_expert_resident(request, *input, *routed.indices, 0, mode));
                    capture.pair<float>(tag + "-cache-hit",
                                        take(backend.download_resident(*hit)),
                                        take(control.project(fixture.weights[old.experts[0]], fixture.input, mode)));
                }
                check(backend.resident_bytes() == hit_bytes, "cache hit never recharges weights");
                check(backend.resident_counters().routing_id_downloads == 0, "no ID readback before explicit observer");
                auto ids = take(backend.download_expert_indices_resident(*routed.indices));
                capture.pair<uint32_t>(tag + "-IDs", ids, old.experts);
                const auto counters = backend.resident_counters();
                check(counters.routing_id_downloads == 1 && counters.routings == 1 && counters.device_routings == 1 &&
                          counters.expert_projects == k + 1 && counters.projects == k + 1,
                      "only explicit observer increments ID readback; every projection counted once");
                capture.event(tag + "-boundaries",
                              {{"new_backend", describe(state(backend))},
                               {"independent_control", describe(state(control))},
                               {"mode", json::number(int64_t(mode))},
                               {"policy", json::number(int64_t(policy))}});
            }
        }
    }
}

/** @brief 外来类型只用于拒绝检查；没有CPU数值模拟或伪造设备存储。 */
struct ForeignVector final : ResidentVector {
    uint64_t size() const noexcept override {
        return 7;
    }
};
/** @brief 外来索引类型，生产dynamic_cast必须拒绝。 */
struct ForeignIndices final : ResidentExpertIndices {
    uint32_t size() const noexcept override {
        return 3;
    }
    uint32_t expert_count() const noexcept override {
        return 3;
    }
};

/** @brief 完整缓存命中时拒绝来源/顺序/元数据变更，且保持全部资源与计数。 */
void invalid_identity(Backend& backend, const std::filesystem::path& library, Fixture& fixture, Capture& capture) {
    take(backend.reset());
    auto input = take(backend.upload_resident(fixture.input));
    auto logits = take(backend.upload_resident(fixture.logits));
    auto routed = take(backend.route_device_resident(*logits, fixture.n, moe::WeightPolicy::original_probability));
    const auto request = pointers(fixture.weights);
    {
        auto output = take(backend.project_expert_resident(request, *input, *routed.indices, 0, modes[0]));
    }
    const auto bad = [&](auto mutate, ErrorCode code, std::string_view label) {
        auto changed = fixture.weights;
        mutate(changed);
        capture.sources(label, changed);
        rejected(backend, capture, label, code, [&] {
            return backend.project_expert_resident(pointers(changed), *input, *routed.indices, 0, modes[0]);
        });
    };
    bad([](auto& w) { ++w[1].offset; }, ErrorCode::invalid_argument, "changed offset");
    bad([](auto& w) { w[1].name += ".renamed"; }, ErrorCode::invalid_argument, "changed same-group name");
    bad([](auto& w) { w[1].shape = {1, 21}; }, ErrorCode::invalid_argument, "changed shape");
    bad([](auto& w) { --w[1].bytes; }, ErrorCode::bounds, "changed physical size");
    bad([](auto& w) { w[1].dtype = w[1].dtype == DType::f32 ? DType::bf16 : DType::f32; },
        ErrorCode::invalid_argument,
        "changed dtype");
    bad([](auto& w) { w[1].owner = take(MappedFile::open(w[1].owner->path())); },
        ErrorCode::invalid_argument,
        "same file path and metadata but distinct mapped owner");
    bad([](auto& w) { std::reverse(w.begin(), w.end()); }, ErrorCode::invalid_argument, "changed expert order");
    bad([](auto& w) { w[1].name = w[0].name; }, ErrorCode::invalid_argument, "duplicate expert name");
    rejected(backend, capture, "selected out of range", ErrorCode::invalid_argument, [&] {
        return backend.project_expert_resident(request, *input, *routed.indices, fixture.n, modes[0]);
    });
    rejected(backend, capture, "expert count mismatch", ErrorCode::invalid_argument, [&] {
        return backend.project_expert_resident(Sources(request).first(2), *input, *routed.indices, 0, modes[0]);
    });
    rejected(backend, capture, "group name reused as a single matrix", ErrorCode::invalid_argument, [&] {
        return backend.project(fixture.weights.front(), fixture.input, modes[0]);
    });
    auto norm = fixture.weights.front();
    norm.shape = {fixture.columns};
    norm.bytes = fixture.columns * (norm.dtype == DType::f32 ? 4u : 2u);
    rejected(backend, capture, "group name reused as RMS", ErrorCode::invalid_argument, [&] {
        return backend.rms_norm(norm, fixture.input, 1e-5f, cpu::Gain::ordinary, cpu::RmsReduction::f32);
    });
    const ForeignVector foreign_vector;
    const ForeignIndices foreign_indices;
    rejected(backend, capture, "foreign vector implementation", ErrorCode::invalid_argument, [&] {
        return backend.project_expert_resident(request, foreign_vector, *routed.indices, 0, modes[0]);
    });
    rejected(backend, capture, "foreign indices implementation", ErrorCode::invalid_argument, [&] {
        return backend.project_expert_resident(request, *input, foreign_indices, 0, modes[0]);
    });
    auto other = create(library);
    auto other_input = take(other->upload_resident(fixture.input));
    auto other_logits = take(other->upload_resident(fixture.logits));
    auto other_route =
        take(other->route_device_resident(*other_logits, fixture.n, moe::WeightPolicy::original_probability));
    rejected(backend, capture, "vector from another actual backend", ErrorCode::invalid_argument, [&] {
        return backend.project_expert_resident(request, *other_input, *routed.indices, 0, modes[0]);
    });
    rejected(backend, capture, "indices from another actual backend", ErrorCode::invalid_argument, [&] {
        return backend.project_expert_resident(request, *input, *other_route.indices, 0, modes[0]);
    });
    rejected(backend, capture, "foreign backend ID observer", ErrorCode::invalid_argument, [&] {
        return backend.download_expert_indices_resident(*other_route.indices);
    });
    for (const bool as_norm : {false, true}) {
        auto occupied = create(library);
        if (as_norm) {
            take(occupied->rms_norm(norm, fixture.input, 1e-5f, cpu::Gain::ordinary, cpu::RmsReduction::f32));
        } else {
            take(occupied->project(fixture.weights.front(), fixture.input, modes[0]));
        }
        auto x = take(occupied->upload_resident(fixture.input));
        auto l = take(occupied->upload_resident(fixture.logits));
        auto ids = take(occupied->route_device_resident(*l, fixture.n, moe::WeightPolicy::original_probability));
        rejected(*occupied,
                 capture,
                 as_norm ? "RMS name cannot become group" : "matrix name cannot become group",
                 ErrorCode::invalid_argument,
                 [&] { return occupied->project_expert_resident(request, *x, *ids.indices, 0, modes[0]); });
    }
}

/** @brief 预算在权重或输出工作区不足时均不能留下冷group；NaN在上传前拒绝。 */
void budget_and_nonfinite(const std::filesystem::path& library, Capture& capture) {
    for (const auto rows : {4u, 8u}) {
        Fixture fixture(capture, std::format("budget64-rows{}", rows), DType::f32, 2, rows, 1);
        auto backend = create(library, 64);
        auto x = take(backend->upload_resident(fixture.input));
        auto l = take(backend->upload_resident(fixture.logits));
        auto ids = take(backend->route_device_resident(*l, 1, moe::WeightPolicy::original_probability));
        rejected(
            *backend,
            capture,
            std::format("64B no cold-group side effect rows{}", rows),
            ErrorCode::resource_limit,
            [&] { return backend->project_expert_resident(pointers(fixture.weights), *x, *ids.indices, 0, modes[0]); });
        check(backend->cached_expert_groups() == 0, "budget rejection inserts no group");
    }
    for (const auto type : {DType::f32, DType::bf16}) {
        Fixture fixture(capture, std::format("nan-type{}", int(type)), type, 3, 3, 7, true);
        auto backend = create(library);
        auto x = take(backend->upload_resident(fixture.input));
        auto l = take(backend->upload_resident(fixture.logits));
        auto ids = take(backend->route_device_resident(*l, 1, moe::WeightPolicy::original_probability));
        rejected(*backend, capture, "nonfinite mapped source inserts no group", ErrorCode::numerical, [&] {
            return backend->project_expert_resident(pointers(fixture.weights), *x, *ids.indices, 0, modes[0]);
        });
    }
}

/** @brief 健康reset保留group和映射，但立即使所有旧向量/编号失效；不制造驱动故障。 */
void lifetime_and_reset(const std::filesystem::path& library, Capture& capture) {
    Fixture fixture(capture, "lifetime", DType::f32);
    auto backend = create(library);
    auto input = take(backend->upload_resident(fixture.input));
    auto logits = take(backend->upload_resident(fixture.logits));
    auto routed = take(backend->route_device_resident(*logits, fixture.n, moe::WeightPolicy::original_probability));
    {
        auto output =
            take(backend->project_expert_resident(pointers(fixture.weights), *input, *routed.indices, 0, modes[0]));
    }
    std::array<std::weak_ptr<const MappedFile>, 2> weak{fixture.weights[0].owner, fixture.weights[1].owner};
    const auto before = state(*backend);
    take(backend->reset());
    check(backend->resident_bytes() == before.bytes && backend->cached_expert_groups() == before.groups &&
              backend->resident_counters() == Backend::ResidentCounters{},
          "healthy reset retains weight budget/group and clears boundary counters");
    rejected(*backend, capture, "old vector download after reset", ErrorCode::invalid_argument, [&] {
        return backend->download_resident(*input);
    });
    rejected(*backend, capture, "old indices observer after reset", ErrorCode::invalid_argument, [&] {
        return backend->download_expert_indices_resident(*routed.indices);
    });
    auto new_input = take(backend->upload_resident(fixture.input));
    auto new_logits = take(backend->upload_resident(fixture.logits));
    auto new_route =
        take(backend->route_device_resident(*new_logits, fixture.n, moe::WeightPolicy::original_probability));
    const auto request = pointers(fixture.weights);
    rejected(*backend, capture, "old vector with new indices", ErrorCode::invalid_argument, [&] {
        return backend->project_expert_resident(request, *input, *new_route.indices, 0, modes[0]);
    });
    rejected(*backend, capture, "old indices with new vector", ErrorCode::invalid_argument, [&] {
        return backend->project_expert_resident(request, *new_input, *routed.indices, 0, modes[0]);
    });
    const auto hit_bytes = backend->resident_bytes();
    {
        auto output = take(backend->project_expert_resident(request, *new_input, *new_route.indices, 0, modes[0]));
    }
    check(backend->resident_bytes() == hit_bytes && backend->cached_expert_groups() == 1,
          "new-generation projection reuses healthy-reset group without reupload");
    fixture.weights.clear(); // 此后request只销毁，不再访问任何已销毁Tensor。
    check(!weak[0].expired() && !weak[1].expired(),
          "backend snapshot owns mappings after all original Tensor destruction");
    capture.event("source lifetime while cached",
                  {{"state", describe(state(*backend))}, {"both_source_owners_alive", json::Value(true)}});
    backend.reset(); // 存活向量保留上下文，不应替代group对原映射的所有权。
    check(weak[0].expired() && weak[1].expired(), "cache destruction releases both original source mappings");
    capture.event("source lifetime after backend destruction", {{"both_source_owners_released", json::Value(true)}});
}

/** @brief 有限max乘法产生非有限输出，验证真实提交隔离与重建；不伪称驱动Error/status5。 */
void numerical_recovery(const std::filesystem::path& library, Capture& capture) {
    Fixture maximum(capture, "finite-maximum", DType::f32, 2, 2, 1, false, true);
    auto backend = create(library);
    auto input = take(backend->upload_resident(maximum.input));
    auto logits = take(backend->upload_resident(maximum.logits));
    auto routed = take(backend->route_device_resident(*logits, 1, moe::WeightPolicy::original_probability));
    const auto request = pointers(maximum.weights);
    const auto before = state(*backend);
    auto result = backend->project_expert_resident(request, *input, *routed.indices, 0, modes[0]);
    capture.event("actual finite-max multiplication failure",
                  {{"before", describe(before)},
                   {"after", describe(state(*backend))},
                   {"success", json::Value(bool(result))},
                   {"error_code", json::Value(result ? "none" : std::string(error_name(result.error().code)))},
                   {"message", json::Value(result ? "" : result.error().message)},
                   {"returned_output_available", json::Value(bool(result))},
                   {"driver_Error_or_status5_claimed", json::Value(false)}});
    check(!result && result.error().code == ErrorCode::numerical && backend->failed(),
          "finite source/input overflow is a numerical failure and poisons the submitted context");
    check(backend->resident_counters().expert_projects == 0 && backend->resident_counters().routing_id_downloads == 0,
          "failed expert projection is not counted as a successful output or ID download");
    rejected(
        *backend,
        capture,
        "failed context refuses another projection",
        ErrorCode::invalid_argument,
        [&] { return backend->project_expert_resident(request, *input, *routed.indices, 0, modes[0]); },
        true);
    rejected(
        *backend,
        capture,
        "failed context refuses routing",
        ErrorCode::invalid_argument,
        [&] { return backend->route_device_resident(*logits, 1, moe::WeightPolicy::original_probability); },
        true);
    take(backend->reset());
    capture.event("actual recovery after numerical submission failure", {{"after", describe(state(*backend))}});
    check(!backend->failed() && backend->cached_expert_groups() == 0 && backend->resident_bytes() == 0 &&
              backend->resident_counters() == Backend::ResidentCounters{},
          "failed reset rebuilds context and clears expert groups and current-context charges");
    for (const auto mode : modes) {
        check(backend->supports_expert_projection(mode),
              "recovery retains every previously required expert capability");
    }
    check(backend->supports_device_routing(), "recovery retains actual device routing capability");
    rejected(*backend, capture, "pre-recovery vector is stale", ErrorCode::invalid_argument, [&] {
        return backend->download_resident(*input);
    });
    rejected(*backend, capture, "pre-recovery indices are stale", ErrorCode::invalid_argument, [&] {
        return backend->download_expert_indices_resident(*routed.indices);
    });

    Fixture small(capture, "post-recovery-small", DType::f32, 2, 2, 1);
    auto fresh = create(library);
    auto current_input = take(backend->upload_resident(small.input));
    auto current_logits = take(backend->upload_resident(small.logits));
    auto current = take(backend->route_device_resident(*current_logits, 2, moe::WeightPolicy::original_probability));
    auto control_logits = take(fresh->upload_resident(small.logits));
    auto control = take(fresh->route_resident(*control_logits, 2, moe::WeightPolicy::original_probability));
    capture.pair<float>("post-recovery probabilities",
                        take(backend->download_resident(*current.probabilities)),
                        take(fresh->download_resident(*control.probabilities)));
    capture.pair<float>("post-recovery weights",
                        take(backend->download_resident(*current.weights)),
                        take(fresh->download_resident(*control.weights)));
    for (uint32_t selected = 0; selected < 2; ++selected) {
        auto projected = take(backend->project_expert_resident(
            pointers(small.weights), *current_input, *current.indices, selected, modes[0]));
        capture.pair<float>(std::format("post-recovery selected{}", selected),
                            take(backend->download_resident(*projected)),
                            take(fresh->project(small.weights[control.experts[selected]], small.input, modes[0])));
    }
    check(backend->resident_counters().routing_id_downloads == 0, "recovered path still keeps IDs resident");
    capture.pair<uint32_t>(
        "post-recovery IDs", take(backend->download_expert_indices_resident(*current.indices)), control.experts);
}
} // namespace

/** @brief 显式手动组件；help及无参均在运行库记录/设备创建前返回。
 * @param argc 参数数。 @param argv LIB及全新CAPTURE目录。 @return 完整通过0，失败1，参数错误2。 */
int main(int argc, char** argv) {
    if (argc == 1 || (argc == 2 && std::string_view(argv[1]) == "--help")) {
        std::println("usage: ks_metal_resident_experts_tests LIB NEW_CAPTURE\n"
                     "Manual GPU component; --help creates no device and records no runtime.\n"
                     "LIB execution compares old GPU routing and independent single-Tensor projection.\n"
                     "Not a whole-model oracle or GPU acceptance record until explicitly executed.");
        return std::fflush(stdout) == 0 ? 0 : 1;
    }
    if (argc != 3) {
        std::println(stderr, "expected LIB NEW_CAPTURE; use --help");
        return 2;
    }
    try {
        Capture capture(argv[2], argv[1]);
        std::unique_ptr<FILE, decltype(&std::fclose)> runtime(
            std::fopen((capture.folder() / "runtime.txt").c_str(), "wb"), &std::fclose);
        check(bool(runtime), "runtime evidence stream");
        test::gpu_runtime_identity(KS_EXPECTED_LLVM_ROOT, runtime.get());
        check(std::fegetround() == FE_TONEAREST, "component requires nearest-even");
        for (const auto type : {DType::f32, DType::bf16}) {
            Fixture fixture(capture, std::format("compare-type{}", int(type)), type);
            auto backend = create(argv[1]);
            auto control = create(argv[1]);
            capture.event("actual backend",
                          {{"device", json::Value(std::string(backend->device_name()))},
                           {"reference_device", json::Value(std::string(control->device_name()))}});
            compare_cases(*backend, *control, fixture, capture);
            invalid_identity(*backend, argv[1], fixture, capture);
        }
        budget_and_nonfinite(argv[1], capture);
        lifetime_and_reset(argv[1], capture);
        numerical_recovery(argv[1], capture);
        capture.manifest(true);
        std::println("PASS resident expert manual component: {} assertions; full arrays in capture; model UNVERIFIED",
                     checks);
        return std::fflush(stdout) == 0 ? 0 : 1;
    }
    catch (const std::exception& error) {
        std::println(stderr, "FAIL resident experts after {} assertions: {}", checks, error.what());
        return 1;
    }
}
