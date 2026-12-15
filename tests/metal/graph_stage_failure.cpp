/** @file
 * @brief 阶段观察器的原生Boost.UT故障组件；CPU合成对象与真实SDK故障分别记录。
 * @note 无模型、无性能结论；只有显式--run执行GPU，构建及执行均由父代理串行调度。
 */
#include <algorithm>
#include <array>
#include <bit>
#include <boost/ut.hpp>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <memory>
#include <optional>
#include <print>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include "kernstride/json.hpp"
#include "kernstride/metal_matvec.hpp"
#include "graph_stage_sampler.hpp"
#include "graph_sdk_counts.hpp"
#include "runtime.hpp"
#include "sdk_fault_source.hpp"

namespace {
using namespace engine;
using namespace boost::ut;
namespace fs = std::filesystem;
namespace g = engine::graph;
namespace stages = engine::test::graph_stages;
namespace sdk = engine::test::sdk_fault;
namespace counts = engine::test::graph_sdk;
using V = json::Value;                                                        ///< 独占JSON原件。
using Words = std::array<uint32_t, 8>;                                        ///< 完整8项输入／参数原字。
constexpr uint64_t budget = uint64_t{32} << 20;                               ///< 小图逻辑预算，不加载模型。
constexpr std::string_view resolve_error = "synthetic-stage-resolve-failure"; ///< 明确标注的合成resolve故障。
static_assert(sizeof(float) == 4 && std::endian::native == std::endian::little);

/** @brief 独占捕获配置，不隐式启动SDK。 */
struct Config {
    fs::path library;             ///< 实际离线库。
    fs::path root;                ///< 全新输出根。
    V::Array records;             ///< 成功或失败均保留原Result文件名。
    bool evidence_failed = false; ///< 次要落盘错误不替换原Result，但整项证据不能签成功。
};
Config config; ///< 当前唯一原生进程的配置与落盘结果。
/** @brief 纯逻辑小图声明；完整参数文档见后面的定义。 */
g::Description description(uint64_t generation);

/** @brief 提取实际成功值。 @tparam T 结果类型。 @param value 原结果。 @return 拥有型值。 */
template <class T>
T take(Result<T> value) {
    expect(value.has_value()) << (value ? "" : value.error().message) << fatal;
    return std::move(*value);
}
/** @brief 保存完整平凡对象。 @tparam T 对象类型。 @param value 原对象。 @return 独占字节。 */
template <class T>
std::vector<std::byte> bytes_of(const T& value) {
    const auto bytes = std::as_bytes(std::span(&value, 1));
    return {bytes.begin(), bytes.end()};
}
/** @brief 不覆盖既有捕获。 @param path 新路径。 @param bytes 完整原字节。 */
void save(const fs::path& path, std::span<const std::byte> bytes) {
    std::ofstream file(path, std::ios::binary | std::ios::out | std::ios::noreplace);
    require(file.is_open(), ErrorCode::io, "Exclusive stage failure capture required");
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
    file.close();
}
/** @brief 独占保存JSON。 @param path 新路径。 @param value 原件。 */
void save_json(const fs::path& path, const V& value) {
    const auto text = json::dump(value) + "\n";
    save(path, std::as_bytes(std::span(text.data(), text.size())));
}
/** @brief 明确保存原Result而不由测试期望生成错误。 @tparam T 结果。 @param result 原值。 @return JSON。 */
template <class T>
V result_json(const Result<T>& result) {
    return V(V::Object{{"returned_success", V(result.has_value())},
                       {"code", result ? V() : json::number(int64_t(result.error().code))},
                       {"message", result ? V() : V(result.error().message)}});
}
/** @brief 固定长度UTF8观察，不能用零终止字符串丢失嵌入零。 @param s 原观察。 @return JSON。 */
V snapshot_json(const stages::Snapshot& s) {
    return V(V::Object{{"sampler_call_sequence", json::number(s.call_sequence)},
                       {"terminal", V(s.terminal)},
                       {"terminal_observation_failed", V(s.terminal_observation_failed)},
                       {"status", json::number(s.status)},
                       {"error", V(s.error)},
                       {"error_code", json::number(s.error_code)},
                       {"domain", V(std::string(s.error_domain.data(), s.error_domain_bytes))},
                       {"domain_bytes", json::number(uint64_t(s.error_domain_bytes))},
                       {"domain_complete", V(s.error_domain_complete)},
                       {"description", V(std::string(s.error_description.data(), s.error_description_bytes))},
                       {"description_bytes", json::number(uint64_t(s.error_description_bytes))},
                       {"description_complete", V(s.error_description_complete)},
                       {"retained_references", V(s.retained_references)},
                       {"GPU_begin", json::number(s.GPU_begin)},
                       {"GPU_end", json::number(s.GPU_end)},
                       {"accepted", V(s.accepted)}});
}
/** @brief 实际五入口计数，不称为物理资源数。 @param c 原窗口。 @return JSON。 */
V counts_json(const counts::Counts& c) {
    return V(V::Object{{"factory", json::number(c.factories)},
                       {"commit", json::number(c.commits)},
                       {"wait", json::number(c.waits)},
                       {"newBuffer", json::number(c.buffers)},
                       {"newPSO", json::number(c.pipelines)},
                       {"encoded_dispatches", json::number(c.dispatches)}});
}

/** @brief CPU合成ObjC getter状态；从未绑定任何Metal设备或驱动命令。 */
struct SyntheticState {
    bool throw_once = false;    ///< 下一次status抛一次C++异常。
    unsigned throws = 0;        ///< 实际抛出次数。
    NS::Error* error = nullptr; ///< 借用真实Foundation NSError。
};
SyntheticState synthetic; ///< 仅CPU合成ObjC对象使用的状态，不安装到SDK类。
/** @brief CPU专用合成status；不安装到任何SDK类。 @return 合成错误状态。 */
NS::UInteger synthetic_status(id, SEL) {
    if (std::exchange(synthetic.throw_once, false)) {
        ++synthetic.throws;
        throw std::runtime_error("synthetic-getter-C++-exception");
    }
    return 5;
}
/** @brief 返回真实NSError对象，但不是驱动产生的错误。 @return CPU夹具借用对象。 */
NS::Error* synthetic_error(id, SEL) {
    return synthetic.error;
}
/** @brief 合成对象属性，不等于原生命令属性。 @return 固定true。 */
bool synthetic_retained(id, SEL) {
    return true;
}
/** @brief 仅创建普通ObjC对象；无Metal设备、提交或等待。 */
class SyntheticCommand {
    id object_ = nullptr; ///< class_createInstance的独占对象。
public:
    /** @brief 向独立NSObject子类添加三个CPU合成getter。 */
    SyntheticCommand() {
        Class type = objc_getClass("MuserStageFailureSyntheticCommand");
        if (!type) {
            type = objc_allocateClassPair(objc_getClass("NSObject"), "MuserStageFailureSyntheticCommand", 0);
            require(type, ErrorCode::resource_limit, "CPU synthetic ObjC class");
            const bool added =
                class_addMethod(type, sel_registerName("status"), reinterpret_cast<IMP>(&synthetic_status), "Q@:") &&
                class_addMethod(type, sel_registerName("error"), reinterpret_cast<IMP>(&synthetic_error), "@@:") &&
                class_addMethod(
                    type, sel_registerName("retainedReferences"), reinterpret_cast<IMP>(&synthetic_retained), "B@:");
            require(added, ErrorCode::unsupported, "CPU synthetic ObjC getters");
            objc_registerClassPair(type);
        }
        object_ = class_createInstance(type, 0);
        require(object_, ErrorCode::resource_limit, "CPU synthetic ObjC object");
    }
    /** @brief 仅销毁本CPU对象。 */
    ~SyntheticCommand() {
        object_dispose(object_);
        synthetic = {};
    }
    /** @brief 禁止复制拥有责任。 @param other 原对象。 */
    SyntheticCommand(const SyntheticCommand& other) = delete;
    /** @brief 仅供Sampler公开getter测试，不宣称实现MTLCommandBuffer协议。 @return ABI借用。 */
    MTL::CommandBuffer* get() const {
        return reinterpret_cast<MTL::CommandBuffer*>(object_);
    }
};
/** @brief 真实Foundation错误携带精确UTF8，允许嵌入零；非SDK故障。 @param domain 域。 @param text 说明。 @return
 * 强拥有对象。 */
NS::SharedPtr<NS::Error> foundation_error(std::string_view domain, std::string_view text) {
    const auto release = [](const void* value) {
        if (value) {
            CFRelease(value);
        }
    };
    std::unique_ptr<const void, decltype(release)> d(
        CFStringCreateWithBytes(kCFAllocatorDefault,
                                reinterpret_cast<const UInt8*>(domain.data()),
                                CFIndex(domain.size()),
                                kCFStringEncodingUTF8,
                                false),
        release);
    std::unique_ptr<const void, decltype(release)> t(
        CFStringCreateWithBytes(kCFAllocatorDefault,
                                reinterpret_cast<const UInt8*>(text.data()),
                                CFIndex(text.size()),
                                kCFStringEncodingUTF8,
                                false),
        release);
    require(d && t, ErrorCode::resource_limit, "CPU Foundation UTF8 strings");
    const void* keys[]{CFSTR("NSLocalizedDescription")};
    const void* values[]{t.get()};
    std::unique_ptr<const void, decltype(release)> dict(
        CFDictionaryCreate(
            kCFAllocatorDefault, keys, values, 1, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks),
        release);
    require(bool(dict), ErrorCode::resource_limit, "CPU Foundation error dictionary");
    auto error = NS::RetainPtr(NS::Error::error(reinterpret_cast<NS::String*>(const_cast<void*>(d.get())),
                                                2,
                                                reinterpret_cast<NS::Dictionary*>(const_cast<void*>(dict.get()))));
    require(bool(error), ErrorCode::resource_limit, "CPU Foundation NSError");
    return error;
}
/** @brief 模型无关CPU反例，所有错误均明确是合成而非SDK故障。 */
void cpu_cases() {
    "synthetic-getter-C++-exception-is-contained-by-real-sampler-terminal"_test = [] {
        SyntheticCommand command;
        stages::TensorSampler sampler({});
        synthetic.throw_once = true;
        sampler.terminal(command.get());
        const auto& first = sampler.failure_observation();
        expect(first.terminal && first.terminal_observation_failed && !first.accepted && synthetic.throws == 1)
            << fatal;
        const auto rejected = attempt([&] {
            sampler.accepted();
            return true;
        });
        expect(!rejected && rejected.error().code == ErrorCode::io &&
               rejected.error().message == "Stage original terminal observation failed")
            << fatal;
        expect(!attempt([&] {
            (void)sampler.snapshot();
            return true;
        })) << fatal;
        // 无begin；明确不把这次CPU直接回调当作实际execute或有效GPU窗口。
        expect(sampler.invocations() == 0 && first.call_sequence == 0) << fatal;
        sampler.terminal(command.get());
        expect(synthetic.throws == 1 && sampler.failure_observation().status == 5) << fatal;
    };
    "Foundation-NUL-bytes-survive-sampler-with-explicit-lengths"_test = [] {
        SyntheticCommand command;
        const std::string domain("domain\0tail", 11), description("detail\0tail", 11);
        auto error = foundation_error(domain, description);
        synthetic.error = error.get();
        stages::TensorSampler sampler({});
        sampler.terminal(command.get());
        const auto& s = sampler.failure_observation();
        expect(s.terminal && !s.terminal_observation_failed && s.error && s.error_code == 2 && s.status == 5) << fatal;
        expect(s.error_domain_complete && s.error_description_complete && s.error_domain_bytes == domain.size() &&
               s.error_description_bytes == description.size())
            << fatal;
        expect(std::string(s.error_domain.data(), s.error_domain_bytes) == domain &&
               std::string(s.error_description.data(), s.error_description_bytes) == description)
            << fatal;
        auto decoded = take(json::parse(json::dump(snapshot_json(s))));
        expect(decoded.at("domain").string() == domain && decoded.at("description").string() == description) << fatal;
    };
    "Foundation-truncation-is-explicit-and-does-not-publish-success"_test = [] {
        SyntheticCommand command;
        auto error = foundation_error(std::string(300, 'd'), std::string(1400, 'x'));
        synthetic.error = error.get();
        stages::TensorSampler sampler({});
        sampler.terminal(command.get());
        const auto& s = sampler.failure_observation();
        expect(!s.terminal_observation_failed && !s.error_domain_complete && !s.error_description_complete &&
               s.error_domain_bytes == s.error_domain.size() && s.error_description_bytes == s.error_description.size())
            << fatal;
        expect(std::ranges::all_of(s.error_domain, [](char x) { return x == 'd'; }) &&
               std::ranges::all_of(s.error_description, [](char x) { return x == 'x'; }))
            << fatal;
        expect(!attempt([&] {
            (void)sampler.snapshot();
            return true;
        })) << fatal;
    };
    "CPU-TLS-nesting-rejects-without-losing-original-observer"_test = [] {
        stages::TensorSampler first({}), second({});
        {
            stages::Active active(first);
            const auto rejected = attempt([&] {
                stages::Active nested(second);
                return true;
            });
            expect(!rejected && stages::active == &first) << fatal;
        }
        expect(stages::active == nullptr) << fatal;
    };
    "CPU-begin-generation-distinguishes-preflight-failure-from-old-terminal"_test = [] {
        SyntheticCommand command;
        auto plan = take(g::compile(description(1), 64));
        stages::TensorSampler sampler({});
        expect(!attempt([&] {
            sampler.begin(plan, nullptr);
            return true;
        })) << fatal;
        expect(sampler.invocations() == 1 && sampler.failure_observation().call_sequence == 1 &&
               !sampler.failure_observation().terminal)
            << fatal;
        sampler.terminal(command.get());
        expect(sampler.failure_observation().terminal) << fatal;
        expect(!attempt([&] {
            sampler.begin(plan, nullptr);
            return true;
        })) << fatal;
        const auto& s = sampler.failure_observation();
        expect(sampler.invocations() == 2 && s.call_sequence == 2 && !s.terminal && s.status == 0 && !s.accepted)
            << fatal;
    };
}

/** @brief 直接小图观察器；只有accepted中的异常是模拟resolve失败，绝不伪造SDK元数据。 */
class SmallObserver final : public stages::Observer {
    NS::SharedPtr<MTL::ComputePassDescriptor> descriptor_; ///< 窗口外创建的并发pass，无counter。
    stages::TensorSampler terminal_reader_{
        std::vector<gpu::detail::TensorGraphRegion>{}}; ///< 直接复用真实Sampler的有界terminal捕获。
public:
    bool reject_resolve = false;    ///< 明确标记的模拟失败，不调用真实counter API。
    uint64_t begins = 0;            ///< 实际begin调用。
    uint64_t device_registry = 0;   ///< begin收到的实际设备身份，不从预期设备名生成。
    size_t encoded_count = 0;       ///< 当前成功编码指令。
    size_t descriptor_requests = 0; ///< 不冒充实际encoder工厂返回数。
    unsigned terminals = 0;         ///< 本窗口terminal回调数。
    unsigned accepts = 0;           ///< SDK及数学检查后才到达。
    /** @brief 窗口外准备descriptor。 */
    SmallObserver() : descriptor_(NS::TransferPtr(MTL::ComputePassDescriptor::alloc()->init())) {
        require(bool(descriptor_), ErrorCode::resource_limit, "Small graph stage descriptor");
        descriptor_->setDispatchType(MTL::DispatchTypeConcurrent);
    }
    /** @brief 只接受当前完整小图。 @param plan 实际图。 @param device 原设备。 */
    void begin(const g::Plan& plan, MTL::Device* device) override {
        require(device && plan.steps().size() == 4, ErrorCode::invalid_argument, "Small observer actual plan/device");
        device_registry = device->registryID();
        ++begins;
        encoded_count = 0;
        descriptor_requests = 0;
    }
    /** @brief 两个pointwise各用一段；不代理任何绑定。 @param instruction 实际编号。 @return 原预建descriptor。 */
    MTL::ComputePassDescriptor* pass_descriptor(size_t instruction) override {
        require(instruction == encoded_count && (instruction == 2 || instruction == 3),
                ErrorCode::invalid_argument,
                "Small graph instruction mapping");
        ++descriptor_requests;
        return descriptor_.get();
    }
    /** @brief 核验原blit及compute全覆盖。 @param instruction 实际编号。 */
    void encoded(size_t instruction) override {
        require(instruction == encoded_count, ErrorCode::invalid_argument, "Small graph encoding order");
        ++encoded_count;
    }
    /** @brief 调用修订后的Sampler真实实现，不拥有或替换SDK命令。 @param command 原命令。 */
    void terminal(MTL::CommandBuffer* command) noexcept override {
        ++terminals;
        terminal_reader_.terminal(command);
    }
    /** @brief 模拟CPU resolve错误，测试原执行器的输出与隔离边界。 */
    void accepted() override {
        ++accepts;
        const auto& s = observation();
        require(s.terminal && !s.terminal_observation_failed && s.status == 4 && !s.error && encoded_count == 4 &&
                    descriptor_requests == 2,
                ErrorCode::invalid_format,
                "Small graph successful terminal and complete split");
        if (reject_resolve) {
            fail(ErrorCode::io, std::string(resolve_error));
        }
    }
    /** @brief 失败后仍可读取原观察；不解除执行器隔离。 @return 有界原件。 */
    const stages::Snapshot& observation() const {
        return terminal_reader_.failure_observation();
    }
};
/** @brief 小整数输入与独立CPU逐位参考。 @param second 第二轮不同输入。 @return 完整F32位。 */
Words input(bool second = false) {
    Words values{};
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = std::bit_cast<uint32_t>(float(int(i) * (second ? 4 : 2) - 8));
    }
    return values;
}
/** @brief 参考保持前后16B canary，中央8项为(x+2)/2。 @param second 输入轮次。 @return 全64B参考。 */
std::vector<std::byte> expected(bool second = false) {
    std::vector<std::byte> out(64, std::byte{0xa5});
    for (size_t i = 0; i < 8; ++i) {
        const auto bits = std::bit_cast<uint32_t>(float(int(i) * (second ? 4 : 2) - 6) / 2.0f);
        std::memcpy(out.data() + 16 + 4 * i, &bits, 4);
    }
    return out;
}
/** @brief 实际PSO与原ABI，小图不依赖任何模型。 @param generation 实际设备代际。 @return 完整图。 */
g::Description description(uint64_t generation) {
    g::Description d;
    d.key = {"stage-eight-f32",
             "integer-ieee-pointwise-v1",
             "stage-failure-v1",
             generation,
             1,
             8,
             g::OutputMode::full_logits};
    d.resources = {{"input", 32, 16, g::ResourceKind::input},
                   {"weight", 32, 16, g::ResourceKind::weight},
                   {"output", 64, 16, g::ResourceKind::output},
                   {"status", 4, 4, g::ResourceKind::state},
                   {"temporary", 32, 16, g::ResourceKind::temporary}};
    d.nodes.push_back({"output-canary", g::Fill{2, 0, 64, 0xa5}, {}});
    d.nodes.push_back({"status-clear", g::Fill{3, 0, 4, 0}, {}});
    for (uint32_t step = 0; step < 2; ++step) {
        g::Kernel k;
        k.function = "engine_pointwise_f32_ieee_msl400_v1";
        k.bindings = {{0, step ? 4u : 0u, 0, 32, g::Access::read},
                      {1, 1, 0, 32, g::Access::read},
                      {2, step ? 2u : 4u, step ? 16u : 0u, 32, g::Access::write},
                      {3, 3, 0, 4, g::Access::read_write}};
        k.constants = {{4, bytes_of(Words{8, step ? 2u : 0u, 0x3f000000, 0, 0, 0, 0, 0})}};
        k.threads = {32, 1, 1};
        d.nodes.push_back({step ? "scale" : "add", std::move(k), {}});
    }
    d.observables = {2};
    d.statuses = {{3, 0, "stage pointwise"}};
    return d;
}
/** @brief 原资源寿命覆盖Observer；不使用私有失败输出作为数学合同。 */
struct Fixture {
    gpu::MetalMatvec gpu;                         ///< 原上下文。
    g::Description d;                             ///< 原逻辑图。
    std::vector<gpu::MetalGraphBinding> bindings; ///< 完整强拥有资源。
    std::optional<gpu::MetalGraph> graph;         ///< 原compiled instructions。
    /** @brief 窗口前构建实际小图。 */
    Fixture() :
        gpu(take(gpu::MetalMatvec::create(config.library, budget))), d(description(gpu.graph_device_generation())) {
        const auto x = input();
        Words w{};
        w.fill(0x40000000);
        for (uint32_t id = 0; id < 4; ++id) {
            std::vector<std::byte> initial(d.resources[id].bytes);
            if (id == 0) {
                initial = bytes_of(x);
            }
            if (id == 1) {
                initial = bytes_of(w);
            }
            bindings.push_back({id, take(gpu.create_graph_buffer(d.resources[id].kind, initial.size(), initial))});
        }
        graph.emplace(take(gpu.compile_graph(take(g::compile(d, 64)), bindings)));
    }
};
/** @brief 原执行结果连同SDK观察，不把失败伪装为成功空输出。 */
struct Execution {
    Result<std::vector<std::vector<std::byte>>> result; ///< 原API结果。
    counts::Counts sdk;                                 ///< 原五入口计数。
};
/** @brief 测量原调用，原件先落盘后断言。 @param fixture 原夹具。 @param observer 直接观察器。
 * @param name 原件前缀。 @param x 全输入位。 @return 原件。 */
Execution execute(Fixture& fixture, SmallObserver& observer, std::string_view name, const Words& x) {
    const std::string prefix(name);
    save(config.root / (prefix + "-input.u32"), std::as_bytes(std::span(x)));
    Words w{};
    w.fill(0x40000000);
    save(config.root / (prefix + "-weight.u32"), std::as_bytes(std::span(w)));
    const std::array<gpu::MetalGraphInput, 1> updates{{{0, 0, std::as_bytes(std::span(x))}}};
    const std::array<gpu::MetalGraphRead, 1> reads{{{2, 0, 64}}};
    const auto begin_before = observer.begins;
    const auto terminal_before = observer.terminals;
    const auto accepted_before = observer.accepts;
    const auto resident_before = fixture.gpu.resident_bytes();
    counts::Counts observed;
    auto result = [&] {
        counts::Window window(observed);
        stages::Active active(observer);
        return fixture.graph->execute(fixture.d.key, updates, reads);
    }();
    // 原Result先独占保存。之后的证据写入异常也不替换已有API错误。
    const auto file = prefix + "-result.json";
    try {
        save_json(
            config.root / file,
            V(V::Object{
                {"result", result_json(result)},
                {"sdk", counts_json(observed)},
                {"observer_entered_this_call", V(observer.begins != begin_before)},
                {"terminal", observer.begins != begin_before ? snapshot_json(observer.observation()) : V()},
                {"observer_begin_calls", json::number(observer.begins - begin_before)},
                {"observer_terminal_calls", json::number(uint64_t(observer.terminals - terminal_before))},
                {"observer_accepted_calls", json::number(uint64_t(observer.accepts - accepted_before))},
                {"device_registry", observer.begins != begin_before ? json::number(observer.device_registry) : V()},
                {"encoded_instructions",
                 json::number(uint64_t(observer.begins != begin_before ? observer.encoded_count : 0))},
                {"descriptor_requests",
                 json::number(uint64_t(observer.begins != begin_before ? observer.descriptor_requests : 0))},
                {"simulated_resolve_failure", V(observer.reject_resolve)},
                {"context_failed", V(fixture.gpu.failed())},
                {"resident_before", json::number(resident_before)},
                {"resident_after", json::number(fixture.gpu.resident_bytes())},
                {"returned_output_count", json::number(uint64_t(result ? result->size() : 0))}}));
        config.records.emplace_back(file);
    }
    catch (...) {
        if (result) {
            throw;
        }
        config.evidence_failed = true;
        try {
            std::println(stderr,
                         "Secondary capture failure; primary code={} message={}",
                         int(result.error().code),
                         result.error().message);
        }
        catch (...) {
        }
    }
    if (result) {
        expect(result->size() == 1) << fatal;
        save(config.root / (prefix + "-output.bin"), result->front());
    }
    expect(fixture.gpu.resident_bytes() == resident_before)
        << "Synchronous execute changed static graph ledger" << fatal;
    return {std::move(result), std::move(observed)};
}
/** @brief 运行期没有分配或PSO重建。 @param c 原入口数。 @param submitted 是否允许提交。 */
void check_counts(const counts::Counts& c, bool submitted = true) {
    const uint64_t n = submitted ? 1 : 0;
    expect(c.factories == n && c.commits == n && c.waits == n && c.buffers == 0 && c.pipelines == 0) << fatal;
    expect(c.dispatches == (submitted ? 2u : 0u)) << fatal;
}
/** @brief 同一失败上下文拒绝重试且不重新进入Observer。 @param f 原夹具。 @param o 原观察器。 @param name 前缀。 */
void isolated_retry(Fixture& f, SmallObserver& o, std::string_view name) {
    const auto begins = o.begins;
    const auto terminals = o.terminals;
    const auto accepts = o.accepts;
    auto retry = execute(f, o, name, input());
    expect(!retry.result && retry.result.error().code == ErrorCode::invalid_argument && f.gpu.failed()) << fatal;
    check_counts(retry.sdk, false);
    expect(o.begins == begins && o.terminals == terminals && o.accepts == accepts) << fatal;
}
/** @brief 真正重新创建上下文后完整输出恢复；不是原失败Session reset验收。 @param name 独占身份。 */
void fresh_control(std::string_view name) {
    Fixture f;
    SmallObserver o;
    auto original = execute(f, o, name, input());
    save(config.root / (std::string(name) + "-expected.bin"), expected());
    expect(original.result.has_value() && !f.gpu.failed() && o.accepts == 1 && o.terminals == 1) << fatal;
    check_counts(original.sdk);
    expect(original.result->front() == expected()) << fatal;
}
/** @brief 真实SDK小图矩阵；仅驱动event一例是真实故障。 @param source 已安装的现有故障来源。 */
void gpu_cases(sdk::Source& source) {
    "split-positive-control-reuses-compiled-pointwise-and-complete-output"_test = [] {
        Fixture f;
        SmallObserver first, second;
        auto a = execute(f, first, "positive-first", input());
        auto b = execute(f, second, "positive-second", input(true));
        save(config.root / "positive-first-expected.bin", expected());
        save(config.root / "positive-second-expected.bin", expected(true));
        expect(a.result.has_value() && b.result.has_value() && !f.gpu.failed()) << fatal;
        check_counts(a.sdk);
        check_counts(b.sdk);
        expect(a.result->front() == expected() && b.result->front() == expected(true)) << fatal;
        expect(first.accepts == 1 && second.accepts == 1 && stages::active == nullptr) << fatal;
    };
    "simulated-resolve-rejection-after-SDK-success-prevents-return-and-isolates"_test = [] {
        Fixture f;
        SmallObserver o;
        o.reject_resolve = true;
        auto observed = execute(f, o, "simulated-resolve", input());
        check_counts(observed.sdk);
        expect(!observed.result && observed.result.error().code == ErrorCode::io &&
               observed.result.error().message == resolve_error && f.gpu.failed())
            << fatal;
        expect(o.observation().status == 4 && !o.observation().error && o.accepts == 1 && o.terminals == 1) << fatal;
        isolated_retry(f, o, "simulated-resolve-retry");
        fresh_control("fresh-after-simulated-resolve");
    };
    "real-pointwise-nonfinite-mathematical-status-precedes-simulated-resolve"_test = [] {
        Fixture f;
        SmallObserver o;
        o.reject_resolve = true;
        auto x = input();
        x[7] = 0x7fc00001;
        auto observed = execute(f, o, "mathematical-first", x);
        check_counts(observed.sdk);
        expect(!observed.result && observed.result.error().code == ErrorCode::numerical &&
               observed.result.error().message == "stage pointwise: status=1" && f.gpu.failed())
            << fatal;
        expect(o.observation().status == 4 && !o.observation().error && o.accepts == 0 && o.terminals == 1) << fatal;
        isolated_retry(f, o, "mathematical-retry");
        fresh_control("fresh-after-mathematical");
    };
    "actual-bounded-driver-status5-precedes-math-and-simulated-resolve"_test = [&source] {
        Fixture f;
        SmallObserver o;
        o.reject_resolve = true;
        auto x = input();
        x[7] = 0x7fc00001;
        sdk::DriverTimeout fault(source);
        auto observed = execute(f, o, "driver-first", x);
        fault.finish();
        const auto native = fault.report();
        try {
            save_json(config.root / "driver-SDK-source.json", native);
        }
        catch (...) {
            if (observed.result) {
                throw;
            }
            config.evidence_failed = true;
            try {
                std::println(stderr,
                             "Secondary SDK-source save failure; primary code={} message={}",
                             int(observed.result.error().code),
                             observed.result.error().message);
            }
            catch (...) {
            }
        }
        check_counts(observed.sdk);
        const auto& s = o.observation();
        expect(native.at("wait_encoded").boolean() && !native.at("host_fallback_released").boolean() &&
               native.at("status").u64() == 5 && native.at("domain").string() == "MTLCommandBufferErrorDomain" &&
               native.at("code").u64() == 2)
            << fatal;
        expect(s.terminal && !s.terminal_observation_failed && s.status == 5 && s.error && s.error_code == 2 &&
               s.error_domain_complete && s.error_description_complete)
            << fatal;
        const std::string domain(s.error_domain.data(), s.error_domain_bytes),
            text(s.error_description.data(), s.error_description_bytes);
        expect(domain == "MTLCommandBufferErrorDomain" && !text.empty()) << fatal;
        expect(!observed.result && observed.result.error().code == ErrorCode::io &&
               observed.result.error().message ==
                   std::format("Metal complete graph ticket: status=5; domain={} code=2; {}", domain, text) &&
               f.gpu.failed())
            << fatal;
        expect(o.accepts == 0 && o.terminals == 1) << fatal;
        isolated_retry(f, o, "driver-retry");
        fresh_control("fresh-after-driver");
    };
}
} // namespace

/** @brief 所有CPU入口均在创建设备前返回；实际GPU只接受显式--run。
 * @param argc 参数数。 @param argv 参数。 @return 原Boost.UT或捕获错误终态。 */
int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--help") {
            std::println("--help | --runtime-identity | --cpu-self-test | --run LIB NEW_OUTPUT");
            std::println("CPU synthetic ObjC/getter failures are not SDK faults; --run is model-free and not a "
                         "performance sample.");
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--runtime-identity") {
            test::gpu_runtime_identity(KS_EXPECTED_LLVM_ROOT);
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--cpu-self-test") {
            auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
            require(bool(pool), ErrorCode::resource_limit, "CPU Foundation autorelease pool");
            suite<"Stage observer CPU synthetic only"> tests = [] { cpu_cases(); };
            return cfg<>.run() ? 1 : 0;
        }
        require(argc == 4 && std::string_view(argv[1]) == "--run",
                ErrorCode::invalid_argument,
                "Explicit --run LIB NEW_OUTPUT required");
        config.library = fs::canonical(argv[2]);
        config.root = fs::absolute(argv[3]);
        require(fs::create_directory(config.root), ErrorCode::io, "Fresh exclusive stage failure root required");
        test::gpu_runtime_identity(KS_EXPECTED_LLVM_ROOT);
        auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        require(bool(pool), ErrorCode::resource_limit, "Stage failure autorelease pool");
        sdk::Source source;
        counts::Hooks hooks;
        gpu_cases(source);
        const bool ut_failed = cfg<>.run();
        const bool failed = ut_failed || config.evidence_failed;
        save_json(
            config.root / "manifest.json",
            V(V::Object{{"schema", V(std::string("metal-graph-stage-failure-v1"))},
                        {"library", V(config.library.string())},
                        {"boost_ut_failed", V(ut_failed)},
                        {"evidence_write_failed", V(config.evidence_failed)},
                        {"records", V(config.records)},
                        {"scope",
                         V(std::string("generic pointwise graph; direct Observer; synthetic accepted/resolve failure; "
                                       "one actual bounded event driver timeout; fresh context recovery"))},
                        {"actual_counter_resolve_failure_tested", V(false)},
                        {"failure_private_output_write_extent", V(false)},
                        {"terminal_sampler_scope",
                         V(std::string("reuse TensorSampler terminal/failure_observation only; small graph Observer owns "
                                       "begin/accepted counters"))},
                        {"Session_reset_tested", V(false)},
                        {"whole_model", V(false)},
                        {"performance_acceptance", V(false)}}));
        return failed ? 1 : 0;
    }
    catch (const std::exception& error) {
        std::println(stderr, "{}", error.what());
        return 1;
    }
}
