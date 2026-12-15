/** @file
 * @brief 可选Qwen并行指数入口和旧库回退的独立逐位验收；CPU模式不调用SDK。
 * @details 显式构建engine-metal-qwen-routing-parallel-tests；不加入默认构建或CTest，不读取模型。
 */
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <print>
#include <set>
#include <span>
#include <string>
#include <vector>
#include "../../src/metal/sdk_command_completion.hpp"
#include "../../src/metal/tensor_dispatch_internal.hpp"
#include "kernstride/metal_matvec.hpp"
#include "runtime.hpp"
#include "sdk_fault_source.hpp"

namespace {
using namespace engine;
using V = json::Value;          ///< 独立验收边界，不伪造原生进程终态。
namespace fs = std::filesystem; ///< 仅小数组原件目录。
constexpr std::string_view parallel_name = "engine_qwen_routing_parallel128_arm_llvm23_msl400_v1"; ///< 新可选入口。
constexpr std::string_view legacy_name = "engine_qwen_routing_arm_llvm23_msl400_v1";               ///< 原单线程入口。
std::atomic<IMP> original_create{};   ///< 原公开管线创建方法。
std::atomic<IMP> original_bind{};     ///< 原公开管线绑定方法。
std::atomic<IMP> original_dispatch{}; ///< 原公开线程组dispatch方法。
static_assert(sizeof(float) == 4 && std::endian::native == std::endian::little);

/** @brief 一次完整明确输入计划，不依赖模型或运行时随机数。 */
struct Case {
    std::vector<float> input; ///< 完整有限F32分数。
    uint32_t selected = 0;    ///< 完整top-k。
};
/** @brief 全宽度、四项/标量尾项、排序阈值、平局、溢出差值和指数边界。
 * @return 每个输入配top-k为1/min8/n的完整计划。
 */
std::vector<Case> plan() {
    std::vector<Case> result;
    const auto add = [&](const std::vector<float>& input) {
        const auto n = uint32_t(input.size());
        for (const auto k : std::set<uint32_t>{1, std::min(8u, n), n}) {
            result.push_back({input, k});
        }
    };
    for (uint32_t n = 1; n <= 256; ++n) {
        std::vector<float> input(n);
        for (uint32_t i = 0; i < n; ++i) {
            input[i] = float(int((i * 137 + n * 29) % 521) - 260) / 16;
        }
        add(input);
    }
    for (uint32_t n : {1u,  2u,  3u,  4u,  5u,   7u,   8u,   9u,   22u,  23u,  24u,  25u,
                       26u, 63u, 64u, 65u, 126u, 127u, 128u, 129u, 130u, 254u, 255u, 256u}) {
        std::vector<float> input(n);
        for (uint32_t pattern = 0; pattern < 6; ++pattern) {
            for (uint32_t i = 0; i < n; ++i) {
                if (pattern == 0) {
                    input[i] = 0;
                } else if (pattern == 1) {
                    input[i] = i % 2 ? -0.f : 0.f;
                } else if (pattern == 2) {
                    input[i] = float(int(i % 3) - 1);
                } else if (pattern == 3) {
                    input[i] = float(i) / 16;
                } else if (pattern == 4) {
                    input[i] = -float(i) / 16;
                } else {
                    input[i] = float(std::min(i, n - 1 - i)) / 16;
                }
            }
            add(input);
        }
        const std::array<float, 12> edge{0,
                                         -0.f,
                                         -80,
                                         -87.33654475f,
                                         -103,
                                         -103.972076416015625f,
                                         -104,
                                         -std::numeric_limits<float>::max(),
                                         std::numeric_limits<float>::max(),
                                         0x1p-149f,
                                         -0x1p-149f,
                                         -16};
        for (size_t shift = 0; shift < edge.size(); ++shift) {
            for (uint32_t i = 0; i < n; ++i) {
                input[i] = edge[(i + shift) % edge.size()];
            }
            add(input);
        }
        const std::array<float, 8> tail{0, -80, -87.33654475f, -103, -103.972076416015625f, -104, -16, -0.f};
        for (size_t shift = 0; shift < 4; ++shift) {
            for (uint32_t i = 0; i < n; ++i) {
                input[i] = tail[(i + shift) % tail.size()];
            }
            add(input);
        }
    }
    uint32_t state = 0x971d2ba3u;
    for (uint32_t iteration = 0; iteration < 96; ++iteration) {
        std::vector<float> input(1 + (iteration * 73) % 256);
        for (auto& value : input) {
            do {
                state = state * 1664525u + 1013904223u;
                value = std::bit_cast<float>(state);
            }
            while (!std::isfinite(value));
        }
        add(input);
    }
    return result;
}
/** @brief 不复制已拥有错误。 @tparam T 类型。 @param result 原结果。 @return 成功拥有值。 */
template <class T>
T take(Result<T> result) {
    if (!result) {
        fail_owned(std::move(result).error());
    }
    return std::move(*result);
}
/** @brief 完整有限数组的F32位比较。 @param actual 实际。 @param expected 原数学参考。 */
void exact(std::span<const float> actual, std::span<const float> expected) {
    require(actual.size() == expected.size(), ErrorCode::numerical, "Routing output shape");
    for (size_t i = 0; i < actual.size(); ++i) {
        if (!std::isfinite(actual[i]) || !std::isfinite(expected[i]) ||
            std::bit_cast<uint32_t>(actual[i]) != std::bit_cast<uint32_t>(expected[i])) {
            fail(ErrorCode::numerical,
                 std::format("Routing index{} bits={:08x}/{:08x}",
                             i,
                             std::bit_cast<uint32_t>(actual[i]),
                             std::bit_cast<uint32_t>(expected[i])));
        }
    }
}
/** @brief 原ARM向量指数、四项相邻和及LLVM23排序的CPU参考。
 * @param c 明确输入。 @return 全概率、完整选中权重及顺序。
 */
moe::Selection reference(const Case& c) {
    return take(moe::route(c.input,
                           c.selected,
                           moe::RoutingMath::arm_vector,
                           moe::WeightPolicy::normalized_selected,
                           moe::ExpertOrder::llvm23_reference_argsort));
}
/** @brief 纯CPU验证索引调度的一写者覆盖、向量/标量选择及既有数学参考的完整有限性。
 * @param cases 全计划。 @return 不调用SDK，不宣称MSL已运行。
 */
int cpu_only(const std::vector<Case>& cases) {
    size_t ties = 0;
    for (const auto& c : cases) {
        const auto n = c.input.size();
        std::array<uint32_t, 256> written{};
        for (size_t lane = 0; lane < 128; ++lane) {
            for (size_t i = lane; i < n; i += 128) {
                ++written[i];
                require((i < n - n % 4) == (i / 4 < n / 4), ErrorCode::numerical, "CPU vector/tail assignment");
            }
        }
        for (size_t i = 0; i < n; ++i) {
            require(written[i] == 1, ErrorCode::numerical, "CPU parallel exponent writer coverage");
        }
        auto expected = reference(c);
        require(expected.probabilities.size() == n && expected.experts.size() == c.selected &&
                    expected.weights.size() == c.selected &&
                    std::set(expected.experts.begin(), expected.experts.end()).size() == c.selected,
                ErrorCode::numerical,
                "CPU complete reference shape/IDs");
        for (const auto value : expected.probabilities) {
            require(std::isfinite(value) && value >= 0 && value <= 1, ErrorCode::numerical, "CPU probability domain");
        }
        for (size_t i = 0; i < expected.weights.size(); ++i) {
            require(std::isfinite(expected.weights[i]) && expected.weights[i] >= 0 && expected.weights[i] <= 1 &&
                        expected.experts[i] < n,
                    ErrorCode::numerical,
                    "CPU selected weight/ID domain");
        }
        auto id_ties = take(moe::route(c.input,
                                       c.selected,
                                       moe::RoutingMath::arm_vector,
                                       moe::WeightPolicy::normalized_selected,
                                       moe::ExpertOrder::probability_then_id));
        ties += id_ties.experts != expected.experts;
    }
    require(ties > 0, ErrorCode::numerical, "Need discriminator against altered tie order");
    std::println("PASS CPU-only: {} cases, widths1..256, one-writer/vector-tail schedule, finite ARM oracle, {} LLVM "
                 "tie discriminators; GPU not executed",
                 cases.size(),
                 ties);
    return 0;
}
/** @brief 本测试线程公开SDK的实际路由选择，转发不替换任何SDK对象。 */
struct Observation {
    MTL::ComputePipelineState* pipeline = nullptr; ///< 原SDK创建返回。
    MTL::ComputePipelineState* bound = nullptr;    ///< 最近公开绑定的原管线。
    id encoder = nullptr;                          ///< 最近公开绑定的编码器。
    std::string name;                              ///< 原function.name完整副本。
    uint64_t creations = 0;                        ///< 实际Qwen管线创建次数。
    uint64_t dispatches = 0;                       ///< 实际匹配Qwen管线的dispatch次数。
    uint32_t expected_threads = 0;                 ///< 当前case要求的新128或旧1。
    bool invalid = false;                          ///< 几何、身份或记录异常必须拒绝。
};
thread_local Observation* active = nullptr; ///< 只影响本测试线程的观察，不改变后台SDK调用。
/** @brief 原样创建，记录Qwen函数名及真实返回值。 @param object 原设备。 @param selector 原方法。
 * @param function 原函数。 @param error 原NSError输出。 @return 原SDK管线，包括nil。
 */
MTL::ComputePipelineState* observe_create(id object, SEL selector, MTL::Function* function, NS::Error** error) {
    using Call = MTL::ComputePipelineState* (*)(id, SEL, MTL::Function*, NS::Error**);
    auto* result = reinterpret_cast<Call>(original_create.load())(object, selector, function, error);
    if (active) {
        try {
            const auto name = gpu::detail::sdk_string(function ? function->name() : nullptr, "");
            if (name.starts_with("engine_qwen_routing_")) {
                ++active->creations;
                active->pipeline = result;
                active->name = name;
            }
        }
        catch (...) {
            active->invalid = true;
        }
    }
    return result;
}
/** @brief 原样绑定。 @param object 原编码器。 @param selector 原方法。 @param pipeline 原管线。 */
void observe_bind(id object, SEL selector, MTL::ComputePipelineState* pipeline) {
    using Call = void (*)(id, SEL, MTL::ComputePipelineState*);
    reinterpret_cast<Call>(original_bind.load())(object, selector, pipeline);
    if (active) {
        active->encoder = object;
        active->bound = pipeline;
    }
}
/** @brief 原样dispatch并检查真实选中管线的实际线程尺寸。
 * @param object 原编码器。 @param selector 原方法。 @param grid 原网格。 @param threads 原线程组。
 */
void observe_dispatch(id object, SEL selector, MTL::Size grid, MTL::Size threads) {
    using Call = void (*)(id, SEL, MTL::Size, MTL::Size);
    reinterpret_cast<Call>(original_dispatch.load())(object, selector, grid, threads);
    if (active && active->pipeline && active->encoder == object && active->bound == active->pipeline) {
        ++active->dispatches;
        active->invalid |= grid.width != 1 || grid.height != 1 || grid.depth != 1 ||
                           threads.width != active->expected_threads || threads.height != 1 || threads.depth != 1;
    }
}
/** @brief 异常时也清除观察地址。 */
struct Window {
    /** @brief 当前case独占观察。 @param value 原始记录。 */
    explicit Window(Observation& value) {
        require(!active, ErrorCode::invalid_argument, "Nested routing observation");
        active = &value;
    }
    /** @brief 恢复无观察状态。 */
    ~Window() {
        active = nullptr;
    }
    Window(const Window&) = delete; ///< 禁止复制。
};
/** @brief 二进制小数组无头完整保存。 @tparam T 元素类型。 @tparam N 静态或动态长度。
 * @param file 原件流。 @param values 完整数值。 */
template <class T, size_t N>
void write(std::ofstream& file, std::span<const T, N> values) {
    file.write(reinterpret_cast<const char*>(values.data()), static_cast<std::streamsize>(values.size_bytes()));
}
/** @brief 新/旧库分别验证两个公共API，全部数组保留为可独立复读的顺序原件。
 * @param library 输入库。 @param output 原件文件。 @param cases 全计划。 @param modern 是否要求新入口。
 * @return 实际观察摘要；不产生性能结论。
 */
V run(const fs::path& library, const fs::path& output, const std::vector<Case>& cases, bool modern) {
    Observation observation;
    observation.expected_threads = modern ? 128 : 1;
    Window window(observation);
    auto device = take(gpu::MetalMatvec::create(library));
    std::ofstream file(output, std::ios::binary | std::ios::noreplace);
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file.write("QWRPAR01", 8);
    const std::array<uint32_t, 1> count{uint32_t(cases.size())};
    write(file, std::span(count));
    for (size_t i = 0; i < cases.size(); ++i) {
        const auto& c = cases[i];
        const auto expected = reference(c);
        const std::array<uint32_t, 3> header{uint32_t(i), uint32_t(c.input.size()), c.selected};
        write(file, std::span(header));
        write(file, std::span(c.input));
        write(file, std::span(expected.probabilities));
        write(file, std::span(expected.weights));
        write(file, std::span(expected.experts));
        {
            auto input = take(device.upload_vector(c.input));
            for (bool resident : {false, true}) {
                const auto before = observation.dispatches;
                std::vector<float> probabilities, weights;
                std::vector<uint32_t> ids;
                if (resident) {
                    auto result = take(device.route_device(input, gpu::detail::qwen_arm_routing(c.selected)));
                    probabilities = take(device.download(result.probabilities));
                    weights = take(device.download(result.weights));
                    ids = take(device.download(result.experts));
                } else {
                    auto result = take(device.route(input, gpu::detail::qwen_arm_routing(c.selected)));
                    probabilities = take(device.download(result.probabilities));
                    weights = take(device.download(result.weights));
                    ids = std::move(result.experts);
                }
                write(file, std::span<const float>(probabilities));
                write(file, std::span<const float>(weights));
                write(file, std::span<const uint32_t>(ids));
                exact(probabilities, expected.probabilities);
                exact(weights, expected.weights);
                require(ids == expected.experts && !device.failed() && !observation.invalid && observation.pipeline &&
                            observation.creations == 1 && observation.dispatches == before + 1 &&
                            observation.name == (modern ? parallel_name : legacy_name),
                        ErrorCode::numerical,
                        std::format("Routing case{} resident{} SDK identity/IDs mismatch", i, resident));
            }
        }
        require(device.resident_bytes() == 0, ErrorCode::numerical, "Routing test logical charge leak");
    }
    file.close();
    return V(
        V::Object{{"library", V(library.string())},
                  {"function_name", V(observation.name)},
                  {"selected_threads", json::number(uint64_t(observation.expected_threads))},
                  {"SDK_pipeline_address", json::number(uint64_t(reinterpret_cast<uintptr_t>(observation.pipeline)))},
                  {"pipeline_creations", json::number(observation.creations)},
                  {"routing_dispatches", json::number(observation.dispatches)},
                  {"raw_file", V(output.filename().string())},
                  {"cases", json::number(uint64_t(cases.size()))}});
}
/** @brief 直接用真实SDK检验新入口全组一致拒绝，覆盖NaN/Inf末lane及非法几何/参数。
 * @param device 原SDK设备。 @param path 新库。 @param output 完整小数组原件。
 * @return 已完成并明确拒绝的案例数，不伪造SDK输出或错误。
 */
uint64_t uniform_rejections(MTL::Device* device, const fs::path& path, const fs::path& output) {
    NS::Error* error = nullptr;
    auto library =
        NS::TransferPtr(device->newLibrary(NS::String::string(path.c_str(), NS::UTF8StringEncoding), &error));
    require(bool(library), ErrorCode::io, "Uniform rejection library load");
    auto function =
        NS::TransferPtr(library->newFunction(NS::String::string(parallel_name.data(), NS::UTF8StringEncoding)));
    require(bool(function), ErrorCode::unsupported, "Uniform rejection entry missing");
    auto pipeline = NS::TransferPtr(device->newComputePipelineState(function.get(), &error));
    require(bool(pipeline), ErrorCode::io, "Uniform rejection pipeline nil");
    auto queue = NS::TransferPtr(device->newCommandQueue());
    require(bool(queue), ErrorCode::resource_limit, "Uniform rejection queue nil");
    const auto options = MTL::ResourceStorageModeShared | MTL::ResourceHazardTrackingModeTracked;
    std::array<NS::SharedPtr<MTL::Buffer>, 5> buffers;
    for (auto& buffer : buffers) {
        buffer = NS::TransferPtr(device->newBuffer(256 * 4, options));
        require(buffer && buffer->contents(), ErrorCode::resource_limit, "Uniform rejection buffer nil");
    }
    std::ofstream file(output, std::ios::binary | std::ios::noreplace);
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file.write("QWRBAD01", 8);
    uint64_t cases = 0;
    for (uint32_t test = 0; test < 16; ++test) {
        const std::array<uint32_t, 4> counts{1, 3, 128, 256};
        const uint32_t count = counts[test % counts.size()];
        std::array<uint32_t, 8> params{count, 1, 0, 0, 0, 0, 0, 0};
        uint32_t threads = 128;
        for (auto& buffer : buffers) {
            std::memset(buffer->contents(), 0xa5, 256 * 4);
        }
        auto* logits = static_cast<uint32_t*>(buffers[0]->contents());
        std::fill(logits, logits + 256, 0u);
        *static_cast<uint32_t*>(buffers[4]->contents()) = 0;
        if (test < 12) {
            const std::array<uint32_t, 3> bad{0x7fc00000u, 0x7f800000u, 0xff800000u};
            logits[test < 4 ? 0 : count - 1] = bad[test / 4];
        } else if (test == 12) {
            threads = 64;
        } else if (test == 13) {
            params[0] = 0;
        } else if (test == 14) {
            params[0] = 257;
        } else {
            params[1] = count + 1;
        }
        auto command = NS::RetainPtr(queue->commandBuffer());
        require(bool(command), ErrorCode::resource_limit, "Uniform rejection command nil");
        auto* encoder = command->computeCommandEncoder();
        require(encoder, ErrorCode::resource_limit, "Uniform rejection encoder nil");
        encoder->setComputePipelineState(pipeline.get());
        for (size_t i = 0; i < buffers.size(); ++i) {
            encoder->setBuffer(buffers[i].get(), 0, i);
        }
        encoder->setBytes(params.data(), sizeof(params), 5);
        encoder->dispatchThreadgroups({1, 1, 1}, {threads, 1, 1});
        encoder->endEncoding();
        command->commit();
        command->waitUntilCompleted();
        gpu::detail::require_sdk_completed_command(
            command.get(), "Routing uniform refusal", gpu::detail::sdk_diagnostic);
        const std::array<uint32_t, 4> header{test, threads, uint32_t(command->status()), command->error() ? 1u : 0u};
        write(file, std::span(header));
        write(file, std::span<const uint32_t>(params));
        for (const auto& buffer : buffers) {
            write(file, std::span<const uint32_t>(static_cast<const uint32_t*>(buffer->contents()), 256));
        }
        require(command->status() == MTL::CommandBufferStatusCompleted && !command->error() &&
                    *static_cast<uint32_t*>(buffers[4]->contents()) == 1,
                ErrorCode::numerical,
                "Uniform rejection did not complete with original status1");
        for (size_t i = 1; i <= 3; ++i) {
            const auto* values = static_cast<const uint32_t*>(buffers[i]->contents());
            require(std::all_of(values, values + 256, [](uint32_t value) { return value == 0xa5a5a5a5u; }),
                    ErrorCode::numerical,
                    "Uniform refusal published partial outputs");
        }
        ++cases;
    }
    file.close();
    return cases;
}
} // namespace

/** @brief CPU模式在任何SDK之前返回；GPU模式必须由父调度，新旧库串行，无模型。
 * @param argc 参数数。 @param argv --cpu-only或NEW_LIB OLD_LIB NEW_OUT。 @return 完整验收才0。
 */
int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--help") {
            std::println("Usage: {} --cpu-only | NEW_LIB OLD_LIB NEW_OUT\nGPU mode requires parent scheduling; "
                         "untimed, no models. CPU mode calls no SDK.",
                         argv[0]);
            return 0;
        }
        require(std::fegetround() == FE_TONEAREST, ErrorCode::unsupported, "Routing test needs nearest-even");
        if (argc == 2 && std::string_view(argv[1]) == "--cpu-only") {
            return cpu_only(plan());
        }
        require(argc == 4, ErrorCode::invalid_argument, "Expected --cpu-only or NEW_LIB OLD_LIB NEW_OUT");
        for (int i = 1; i < argc; ++i) {
            require(argv[i][0] && !std::string_view(argv[i]).starts_with('-'),
                    ErrorCode::invalid_argument,
                    "Empty path or unknown option");
        }
        const auto modern = fs::canonical(argv[1]), legacy = fs::canonical(argv[2]);
        const auto output = fs::absolute(argv[3]);
        require(fs::is_regular_file(modern) && fs::is_regular_file(legacy) && !fs::equivalent(modern, legacy) &&
                    !fs::exists(fs::symlink_status(output)) && fs::is_directory(output.parent_path()),
                ErrorCode::invalid_argument,
                "Distinct immutable libraries and exclusive new output required");
        test::gpu_runtime_identity(KS_EXPECTED_LLVM_ROOT);
        require(fs::create_directory(output), ErrorCode::io, "Create routing output");
        auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        auto device = NS::TransferPtr(MTL::CreateSystemDefaultDevice());
        require(pool && device, ErrorCode::unsupported, "Routing test device/pool");
        auto queue = NS::TransferPtr(device->newCommandQueue());
        require(bool(queue), ErrorCode::resource_limit, "Routing test queue");
        auto command = NS::RetainPtr(queue->commandBuffer());
        require(bool(command), ErrorCode::resource_limit, "Routing prototype command");
        auto* encoder = command->computeCommandEncoder();
        require(encoder, ErrorCode::resource_limit, "Routing prototype encoder");
        encoder->endEncoding(); // 仅取得真实SDK类，该原型不commit。
        using Method = test::sdk_fault::Method;
        Method create(device.get(),
                      "newComputePipelineStateWithFunction:error:",
                      reinterpret_cast<IMP>(&observe_create),
                      original_create);
        Method bind(encoder, "setComputePipelineState:", reinterpret_cast<IMP>(&observe_bind), original_bind);
        Method dispatch(encoder,
                        "dispatchThreadgroups:threadsPerThreadgroup:",
                        reinterpret_cast<IMP>(&observe_dispatch),
                        original_dispatch);
        const auto cases = plan();
        auto first = run(modern, output / "parallel.bin", cases, true);
        auto second = run(legacy, output / "legacy.bin", cases, false);
        const auto refusals = uniform_rejections(device.get(), modern, output / "uniform-refusals.bin");
        const V report(V::Object{
            {"schema", V(std::string("qwen-routing-parallel-v1"))},
            {"status", V(std::string("success"))},
            {"complete", V(true)},
            {"parallel", std::move(first)},
            {"legacy", std::move(second)},
            {"real_SDK_uniform_refusals", json::number(refusals)},
            {"refusal_binary_layout",
             V(std::string("QWRBAD01;16 "
                           "records:u32[test,threads,SDKstatus,error_present],params[8],input/probability/weight/IDs/"
                           "status[256 each];all original u32-le"))},
            {"binary_layout",
             V(std::string("QWRPAR01;u32 case_count;each:u32[index,n,k],f32 input[n],CPU p[n],CPU w[k],CPU u32 "
                           "ids[k],host p[n]/w[k]/u32 ids[k],device p[n]/w[k]/u32 ids[k];little-endian"))},
            {"all_finite_and_bitwise_equal_CPU", V(true)},
            {"SDK_outputs_modified", V(false)},
            {"model_acceptance", V(false)},
            {"performance_acceptance", V(false)}});
        std::ofstream manifest(output / "manifest.json", std::ios::binary | std::ios::noreplace);
        manifest.exceptions(std::ios::badbit | std::ios::failbit);
        manifest << json::dump(report) << '\n';
        manifest.close();
        std::println("PASS new128/legacy1, both public routing APIs, {} complete cases each; untimed", cases.size());
        return 0;
    }
    catch (const std::exception& error) {
        std::println(stderr, "Qwen parallel routing: {}", error.what());
        return 1;
    }
}
