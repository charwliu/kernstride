/** @file
 * @brief 无模型逐元素性能工具：固定64个原核、一次整图execute及完整原生CPU位对照。
 * @note 只计execute主机区间（含同步和完整输出返回），不等同纯kernel时间。
 */
#include <Metal/Metal.hpp>
#include <array>
#include <bit>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <print>
#include <span>
#include <string_view>
#include <vector>
#include "../../src/metal/library_identity_internal.hpp"
#include "../metal/runtime.hpp"
#include "kernstride/json.hpp"
#include "kernstride/metal_matvec.hpp"

namespace {
using namespace engine;
using V = json::Value; ///< 拥有型纳秒、摘要及运行库记录。
namespace g = graph;
namespace fs = std::filesystem;
constexpr uint32_t count = 100003, repeats = 64, threads = 256; ///< 固定工作量，尾部非整组。
/** @brief 原错误移交调用者。 @tparam T 成功类型。 @param result 原结果。 @return 拥有值。 */
template <class T>
T take(Result<T> result) {
    if (!result) {
        fail_owned(std::move(result).error());
    }
    return std::move(*result);
}
/** @brief 读取稳态时钟。 @return 原始纳秒。 */
uint64_t now() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
            .count());
}
/** @brief 独占保存原始字节。 @param path 新文件。 @param bytes 完整字节。 */
void save(const fs::path& path, std::span<const std::byte> bytes) {
    std::ofstream file(path, std::ios::binary | std::ios::out | std::ios::noreplace);
    file.exceptions(std::ios::failbit | std::ios::badbit);
    file.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    file.close();
}
/** @brief 固定32字节摘要转小写十六进制。 @param sha 摘要。 @return 字符串。 */
std::string hex(const gpu::detail::MetalLibraryDigest& sha) {
    std::string out;
    for (auto byte : sha) {
        out += std::format("{:02x}", byte);
    }
    return out;
}
/** @brief 计时外求小数组完整摘要。 @param bytes 数据。 @return SHA256。 */
std::string digest(std::span<const std::byte> bytes) {
    gpu::detail::MetalLibraryDigest sha{};
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    require(CC_SHA256(bytes.data(), static_cast<CC_LONG>(bytes.size()), sha.data()) != nullptr,
            ErrorCode::io,
            "Pointwise output SHA256");
#pragma clang diagnostic pop
    return hex(sha);
}
/** @brief 复用实际私有运行库核验，并将三个真实符号提供者存入清单。 @return 提供者映射。 */
V providers() {
    test::gpu_runtime_identity(KS_EXPECTED_LLVM_ROOT);
    const std::array<const void*, 3> addresses{reinterpret_cast<const void*>(&std::generic_category),
                                               dlsym(RTLD_DEFAULT, "__cxa_throw"),
                                               dlsym(RTLD_DEFAULT, "_Unwind_Resume")};
    const std::array<std::string_view, 3> names{"std::generic_category", "__cxa_throw", "_Unwind_Resume"};
    V::Object out;
    for (size_t i = 0; i < names.size(); ++i) {
        Dl_info info{};
        require(addresses[i] && dladdr(addresses[i], &info) && info.dli_fname,
                ErrorCode::unsupported,
                "Pointwise runtime provider");
        out.emplace(std::string(names[i]), V(fs::canonical(info.dli_fname).string()));
    }
    return V(std::move(out));
}
/** @brief 查询当前设备实际支持的counter采样边界；不加载模型、不提交GPU命令。
 * @return 实际能力、counter集合及私有运行库来源，不将频率用作legacy计时换算。
 */
V counter_capabilities() {
    auto runtime = providers();
    auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
    auto device = NS::TransferPtr(MTL::CreateSystemDefaultDevice());
    require(pool && device, ErrorCode::unsupported, "Counter capability device required");
    const auto* name = device->name();
    require(name && name->utf8String(), ErrorCode::io, "Counter capability device name");
    V::Array sets;
    if (auto* counters = device->counterSets()) {
        for (NS::UInteger i = 0; i < counters->count(); ++i) {
            const auto* set = counters->object<MTL::CounterSet>(i);
            const auto* label = set ? set->name() : nullptr;
            require(label && label->utf8String(), ErrorCode::io, "Counter set name");
            sets.emplace_back(std::string(label->utf8String()));
        }
    }
    return V(V::Object{
        {"schema", V(std::string("metal-counter-capabilities-v1"))},
        {"device", V(std::string(name->utf8String()))},
        {"stage", V(device->supportsCounterSampling(MTL::CounterSamplingPointAtStageBoundary))},
        {"draw", V(device->supportsCounterSampling(MTL::CounterSamplingPointAtDrawBoundary))},
        {"dispatch", V(device->supportsCounterSampling(MTL::CounterSamplingPointAtDispatchBoundary))},
        {"tile_dispatch", V(device->supportsCounterSampling(MTL::CounterSamplingPointAtTileDispatchBoundary))},
        {"blit", V(device->supportsCounterSampling(MTL::CounterSamplingPointAtBlitBoundary))},
        {"queryTimestampFrequency", json::number(static_cast<uint64_t>(device->queryTimestampFrequency()))},
        {"counter_sets", V(std::move(sets))},
        {"runtime_providers", std::move(runtime)}});
}
/** @brief 一次冷编译后复用七次；参考与校验不在execute时钟内。
 * @param library 离线库。 @param root 独占输出目录。 @param operation 原ABI操作0/1/2。
 * @param name 用户操作名。
 */
void run(const fs::path& library, const fs::path& root, uint32_t operation, std::string_view name) {
    require(std::fegetround() == FE_TONEAREST, ErrorCode::unsupported, "Pointwise CPU requires nearest-even");
    require(fs::create_directory(root), ErrorCode::io, "Fresh pointwise result directory");
    auto runtime = providers();
    const auto library_sha = hex(gpu::detail::metal_library_identity(library));
    std::vector<uint32_t> left(count), right(count), expected(count);
    for (uint32_t i = 0; i < count; ++i) {
        left[i] = ((124 + i % 6) << 23) | ((i * 1664525u + 1013904223u) & 0x7fffffu) | ((i & 1u) << 31);
        right[i] = ((124 + (i * 5 + 1) % 6) << 23) | ((i * 22695477u + 1u) & 0x7fffffu) | (((i >> 1) & 1u) << 31);
        if (i % 64 == 0) {
            left[i] = ((i / 64) & 1u) << 31;
            right[i] = (((i / 64) + 1) & 1u) << 31;
        }
        volatile float a = std::bit_cast<float>(left[i]);
        volatile float b = operation == 2 ? 1.5f : std::bit_cast<float>(right[i]);
        volatile float value = operation == 0 ? a + b : a * b;
        const float rounded = value;
        require(std::isfinite(rounded), ErrorCode::numerical, "Finite native CPU pointwise reference");
        expected[i] = std::bit_cast<uint32_t>(rounded);
    }
    const auto bytes = [](const auto& data) { return std::as_bytes(std::span(data)); };
    save(root / "left.f32", bytes(left));
    save(root / "right.f32", bytes(right));
    save(root / "expected.f32", bytes(expected));
    auto gpu = take(gpu::MetalMatvec::create(library, 32u << 20));
    const std::string kernel = "engine_pointwise_f32_ieee_msl400_v1";
    g::Description d;
    d.key = {"pointwise-fixed-input-v1",
             "native-cpu-f32-rne-bitwise",
             "pointwise64-waw-v1",
             gpu.graph_device_generation(),
             1,
             count,
             g::OutputMode::full_logits};
    constexpr uint64_t size = static_cast<uint64_t>(count) * 4;
    d.resources = {{"left", size, 256, g::ResourceKind::weight},
                   {"right", size, 256, g::ResourceKind::weight},
                   {"output", size, 256, g::ResourceKind::output},
                   {"status", 4, 256, g::ResourceKind::state}};
    std::vector<gpu::MetalGraphBinding> bindings;
    bindings.push_back({0, take(gpu.create_graph_buffer(g::ResourceKind::weight, size, bytes(left)))});
    bindings.push_back({1, take(gpu.create_graph_buffer(g::ResourceKind::weight, size, bytes(right)))});
    bindings.push_back({2, take(gpu.create_graph_buffer(g::ResourceKind::output, size))});
    bindings.push_back({3, take(gpu.create_graph_buffer(g::ResourceKind::state, 4))});
    d.nodes.push_back({"status.zero", g::Fill{3, 0, 4, 0}, {}});
    d.observables = {2};
    d.statuses = {{3, 0, "Pointwise nonfinite output"}};
    const std::array<uint32_t, 8> params{count, operation, 0x3fc00000u, 0, 0, 0, 0, 0};
    const auto spec = bytes(params);
    for (uint32_t i = 0; i < repeats; ++i) {
        g::Kernel k;
        k.function = kernel;
        k.bindings = {{0, 0, 0, size, g::Access::read},
                      {1, 1, 0, size, g::Access::read},
                      {2, 2, 0, size, g::Access::write},
                      {3, 3, 0, 4, g::Access::read_write}};
        k.constants = {{4, {spec.begin(), spec.end()}}};
        k.groups = {(count + threads - 1) / threads, 1, 1};
        k.threads = {threads, 1, 1};
        d.nodes.push_back({std::format("pointwise.{}", i), std::move(k), {}});
    }
    auto graph = take(gpu.compile_graph(take(g::compile(std::move(d), 1u << 20)), bindings));
    const auto key = graph.plan().key();
    const std::array<gpu::MetalGraphRead, 1> reads{{{2, 0, size}}};
    V::Array samples;
    for (uint32_t sample = 0; sample < 7; ++sample) {
        const auto begin = now();
        auto result = graph.execute(key, {}, reads);
        const auto end = now();
        auto output = take(std::move(result));
        require(output.size() == 1 && output[0].size() == size, ErrorCode::numerical, "Complete pointwise output");
        if (sample == 0) {
            save(root / "first-output.f32", output[0]);
        }
        require(std::memcmp(output[0].data(), expected.data(), size) == 0,
                ErrorCode::numerical,
                "Pointwise output differs from volatile native CPU F32");
        samples.emplace_back(V::Object{{"sample", json::number(static_cast<uint64_t>(sample))},
                                       {"warmup", V(sample < 2)},
                                       {"begin_ns", json::number(begin)},
                                       {"end_ns", json::number(end)},
                                       {"execute_ns", json::number(end - begin)},
                                       {"output_sha256", V(digest(output[0]))},
                                       {"bitwise_cpu_match", V(true)}});
    }
    const V document(V::Object{
        {"schema", V(std::string("pointwise-service-v1"))},
        {"operation", V(std::string(name))},
        {"kernel", V(kernel)},
        {"elements", json::number(static_cast<uint64_t>(count))},
        {"kernel_repetitions", json::number(static_cast<uint64_t>(repeats))},
        {"threads", json::number(static_cast<uint64_t>(threads))},
        {"warmups", json::number(static_cast<uint64_t>(2))},
        {"formal_samples", json::number(static_cast<uint64_t>(5))},
        {"scalar_f32_bits", json::number(static_cast<uint64_t>(params[2]))},
        {"metallib_sha256", V(library_sha)},
        {"expected_sha256", V(digest(bytes(expected)))},
        {"runtime_providers", std::move(runtime)},
        {"libcpp_version", json::number(static_cast<uint64_t>(_LIBCPP_VERSION))},
        {"numeric_passed", V(true)},
        {"samples", V(std::move(samples))},
        {"timing_scope",
         V(std::string("MetalGraph::execute including wait and full output return; validation/SHA/save excluded"))}});
    const auto text = json::dump(document) + "\n";
    save(root / "service.json", bytes(text));
}
} // namespace
/** @brief 默认帮助不创建设备。 @param argc 参数数。 @param argv 参数。 @return 真实成功/失败码。 */
int main(int argc, char** argv) {
    if (argc == 1 || (argc == 2 && std::string_view(argv[1]) == "--help")) {
        std::println("--run LIB NEW_ROOT add|multiply|scale\n--counter-capabilities");
        return 0;
    }
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--counter-capabilities") {
            std::println("{}", json::dump(counter_capabilities()));
            return 0;
        }
        require(argc == 5 && std::string_view(argv[1]) == "--run",
                ErrorCode::invalid_argument,
                "Pointwise service arguments");
        const std::string_view operation(argv[4]);
        require(operation == "add" || operation == "multiply" || operation == "scale",
                ErrorCode::invalid_argument,
                "Pointwise service operation");
        run(argv[2], argv[3], operation == "add" ? 0u : operation == "multiply" ? 1u : 2u, operation);
        return 0;
    }
    catch (const std::exception& error) {
        std::println(stderr, "{}", error.what());
        return 1;
    }
}
