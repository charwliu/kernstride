/** @file
 * @brief 以A｜B→C小图验证新encoder恢复B未使用、C增量省略的继承slot4绑定。
 * @note 默认仅帮助；显式--run才执行GPU，不读取模型，不代表整模型切段问题已解决。
 */
#include <algorithm>
#include <array>
#include <bit>
#include <boost/ut.hpp>
#include <cstdint>
#include <print>
#include <span>
#include <string_view>
#include <utility>
#include <vector>
#include "kernstride/metal_matvec.hpp"
#include "graph_stage_observer.hpp"

namespace {
using namespace engine;
using namespace boost::ut;
namespace g = graph;
namespace stages = engine::test::graph_stages;
using Words = std::array<uint32_t, 8>; ///< 固定输入及32B参数。
using Bytes = std::vector<std::byte>;  ///< 完整小数组原位。
constexpr uint32_t count = 8, canary = 0xa5a5a5a5u;
constexpr uint64_t output_bytes = (count + 4) * 4;
constexpr g::ResourceId dummy_id = 8; ///< 仅由Observer用于安全零计数预绑定。
static_assert(sizeof(float) == 4 && std::endian::native == std::endian::little);

/** @brief 传播公开API的原错误。 @tparam T 返回类型。 @param r 原结果。 @return 拥有值。 */
template <class T>
T take(Result<T> r) {
    if (!r) {
        fail_owned(std::move(r).error());
    }
    return std::move(*r);
}
/** @brief 完整U32原位副本。 @param v 输入或参数。 @return 字节。 */
Bytes raw(std::span<const uint32_t> v) {
    const auto b = std::as_bytes(v);
    return {b.begin(), b.end()};
}

/** @brief 只在A之后切段，B/C共享第二encoder；每个新encoder先绑定安全dummy。
 * @details 旧实现下B不恢复slot4，C也不更新slot4，于是count=0且输出保持哨兵，不触发未绑定读取。
 */
class BindingObserver final : public stages::Observer {
    bool split_;                       ///< 是否执行A｜B→C。
    size_t a_ = 0, b_ = 0, steps_ = 0; ///< 原编译步骤中的两个encoder入口。
    MTL::Buffer* dummy_ = nullptr;     ///< 图强拥有的32B零参数，寿命覆盖execute。

public:
    size_t encoders = 0, closes = 0, encoded_steps = 0; ///< 本次真实回调数。
    unsigned terminals = 0;                             ///< 实际末端回调数。
    bool accepted_result = false;                       ///< 执行器已通过SDK及数学status。
    /** @brief 选择唯一切段边界。 @param split 是否切段。 */
    explicit BindingObserver(bool split) : split_(split) {
    }
    /** @brief 从实际计划定位A/B，不假定Fill步骤的调度编号。 @param plan 原计划。 @param device 原设备。 */
    void begin(const g::Plan& plan, MTL::Device* device) override {
        require(device, ErrorCode::resource_limit, "Binding observer device");
        steps_ = plan.steps().size();
        size_t c = steps_;
        a_ = b_ = steps_;
        for (size_t i = 0; i < steps_; ++i) {
            const auto& label = plan.description().nodes[plan.steps()[i].node].label;
            if (label == "A") {
                a_ = i;
            } else if (label == "B") {
                b_ = i;
            } else if (label == "C") {
                c = i;
            }
        }
        require(a_ < b_ && b_ + 1 == c && c + 1 == steps_,
                ErrorCode::invalid_argument,
                "Binding regression requires consecutive B/C after A");
        dummy_ = nullptr;
        encoders = closes = encoded_steps = 0;
        terminals = 0;
        accepted_result = false;
    }
    /** @brief 借用图内安全dummy参数。 @param id 资源号。 @param buffer 原资源。 */
    void resource(g::ResourceId id, MTL::Buffer* buffer) override {
        if (id == dummy_id) {
            dummy_ = buffer;
        }
    }
    /** @brief 在执行器恢复绑定之前预置slot4；不替换数学核。 @param instruction 原步骤。 @param encoder 原encoder。 */
    void compute_encoder(size_t instruction, MTL::ComputeCommandEncoder* encoder) override {
        require(dummy_ && (instruction == a_ || (split_ && instruction == b_)),
                ErrorCode::invalid_argument,
                "Binding regression actual encoder boundary and dummy");
        encoder->setBuffer(dummy_, 0, 4);
        ++encoders;
    }
    /** @brief 记录原执行器已关闭encoder。 @param encoder 原对象。 */
    void compute_encoder_closed(MTL::ComputeCommandEncoder* encoder) override {
        (void)encoder;
        ++closes;
    }
    /** @brief 不额外创建pass；仅由end_after设置A后的边界。 @param instruction 原步骤。 @return 空。 */
    MTL::ComputePassDescriptor* pass_descriptor(size_t instruction) override {
        (void)instruction;
        return nullptr;
    }
    /** @brief 观察所有Fill及数学步骤。 @param instruction 原步骤。 */
    void encoded(size_t instruction) override {
        require(instruction == encoded_steps, ErrorCode::invalid_argument, "Binding regression encoding order");
        ++encoded_steps;
    }
    /** @brief 只切A｜B，不切B｜C，以免C自身全量绑定掩盖缺口。 @param instruction 原步骤。 @return 是否关闭。 */
    bool end_after(size_t instruction) const override {
        return split_ && instruction == a_;
    }
    /** @brief 仅记录真实末端回调，原执行器负责SDK状态判定。 @param command 原命令。 */
    void terminal(MTL::CommandBuffer* command) noexcept override {
        (void)command;
        ++terminals;
    }
    /** @brief 仅在执行器接受后核验回调及切段完整性。 */
    void accepted() override {
        require(encoded_steps == steps_ && encoders == (split_ ? 2u : 1u) && closes == encoders && terminals == 1,
                ErrorCode::invalid_argument,
                "Binding regression complete observer callbacks");
        accepted_result = true;
    }
};

/** @brief A/C绑定同一slot4资源和偏移；B只使用slot0..3，不读取slot4。
 * @param gpu 原公开设备。 @return 同一已编译小图，供plain/split及不同输入重复execute。
 */
gpu::MetalGraph compile(gpu::MetalMatvec& gpu) {
    g::Description d;
    d.key = {"stage-inherited-slot4",
             "pointwise-and-reference-sigmoid",
             "A-BC",
             gpu.graph_device_generation(),
             1,
             count,
             g::OutputMode::full_logits};
    d.resources = {{"left", 32, 16, g::ResourceKind::input},
                   {"right", 32, 16, g::ResourceKind::input},
                   {"A-and-tail", output_bytes, 16, g::ResourceKind::output},
                   {"B-and-tail", output_bytes, 16, g::ResourceKind::output},
                   {"C-and-tail", output_bytes, 16, g::ResourceKind::output},
                   {"three-statuses", 12, 4, g::ResourceKind::output},
                   {"shared-pointwise-parameters", 32, 16, g::ResourceKind::weight},
                   {"activation-parameters", 32, 16, g::ResourceKind::weight},
                   {"safe-zero-count-dummy", 32, 16, g::ResourceKind::weight}};
    std::vector<gpu::MetalGraphBinding> bindings;
    for (g::ResourceId id = 0; id < d.resources.size(); ++id) {
        const Words initial = id == 6   ? Words{count, 0, 0, 0, 0, 0, 0, 0}
                              : id == 7 ? Words{count, 3, 0, 0, 0, 0, 0, 0}
                                        : Words{};
        const auto bytes = id >= 6 ? raw(initial) : Bytes{};
        bindings.push_back({id, take(gpu.create_graph_buffer(d.resources[id].kind, d.resources[id].bytes, bytes))});
    }
    for (g::ResourceId id : {2u, 3u, 4u}) {
        d.nodes.push_back({"output-canary", g::Fill{id, 0, output_bytes, 0xa5}, {}});
    }
    d.nodes.push_back({"clear-statuses", g::Fill{5, 0, 12, 0}, {}});
    for (uint32_t stage = 0; stage < 3; ++stage) {
        g::Kernel k;
        if (stage == 1) {
            k.function = "engine_qwen_reference_activation_msl400_v1";
            k.bindings = {{0, 2, 0, 32, g::Access::read},
                          {1, 3, 0, 32, g::Access::write},
                          {2, 5, 4, 4, g::Access::read_write},
                          {3, 7, 0, 32, g::Access::read}};
        } else {
            k.function = "engine_pointwise_f32_ieee_msl400_v1";
            k.bindings = {{0, stage == 0 ? 0u : 3u, 0, 32, g::Access::read},
                          {1, 1, 0, 32, g::Access::read},
                          {2, stage == 0 ? 2u : 4u, 0, 32, g::Access::write},
                          {3, 5, stage * 4, 4, g::Access::read_write},
                          {4, 6, 0, 32, g::Access::read}};
        }
        k.threads = {32, 1, 1};
        d.nodes.push_back({stage == 0 ? "A" : stage == 1 ? "B" : "C", std::move(k), {}});
    }
    d.observables = {2, 3, 4, 5};
    d.statuses = {{5, 0, "stage A pointwise"}, {5, 4, "stage B activation"}, {5, 8, "stage C pointwise"}};
    return take(gpu.compile_graph(take(g::compile(std::move(d), 0)), bindings));
}

/** @brief 同图两轮不同输入，各跑plain及A｜BC，检查完整输出、尾哨兵和状态。 @param library 离线库。 */
void exercise(std::string_view library) {
    auto gpu = take(gpu::MetalMatvec::create(library, 16ull << 20));
    auto graph = compile(gpu);
    for (uint32_t round = 0; round < 2; ++round) {
        Words left{}, right{};
        std::vector<uint32_t> a(count + 4, canary), b(a), c(a);
        for (uint32_t i = 0; i < count; ++i) {
            const float value = float(i + 1 + round * count);
            left[i] = std::bit_cast<uint32_t>(-value);
            right[i] = std::bit_cast<uint32_t>(value);
            a[i] = 0;
            b[i] = std::bit_cast<uint32_t>(0.5f); // sigmoid(0)严格为0.5。
            c[i] = std::bit_cast<uint32_t>(value + 0.5f);
        }
        const std::array inputs{gpu::MetalGraphInput{0, 0, std::as_bytes(std::span(left))},
                                gpu::MetalGraphInput{1, 0, std::as_bytes(std::span(right))}};
        const std::array reads{gpu::MetalGraphRead{2, 0, output_bytes},
                               gpu::MetalGraphRead{3, 0, output_bytes},
                               gpu::MetalGraphRead{4, 0, output_bytes},
                               gpu::MetalGraphRead{5, 0, 12}};
        const std::vector<Bytes> expected{raw(a), raw(b), raw(c), Bytes(12)};
        std::vector<Bytes> plain;
        for (bool split : {false, true}) {
            BindingObserver observer(split);
            stages::Active active(observer);
            const auto actual = take(graph.execute(graph.plan().key(), inputs, reads));
            expect(observer.accepted_result) << "Diagnostic executor must invoke Observer";
            expect(actual == expected) << "Complete A/B/C output, tail and status; round=" << round
                                       << " split=" << split;
            if (!split) {
                plain = actual;
            } else {
                expect(actual == plain) << "Same compiled graph plain/split bits; round=" << round;
            }
        }
    }
}
/** @brief 正常图中的compute→blit copy→compute依赖，不借助Observer或模型。
 * @param library 固定离线库。 */
void exercise_copy(std::string_view library) {
    auto gpu = take(gpu::MetalMatvec::create(library, 16ull << 20));
    g::Description d;
    d.key = {"copy-transition",
             "exact-pointwise",
             "compute-copy-compute",
             gpu.graph_device_generation(),
             1,
             count,
             g::OutputMode::full_logits};
    d.resources = {{"left", 32, 16, g::ResourceKind::input},
                   {"right", 32, 16, g::ResourceKind::input},
                   {"first", 32, 16, g::ResourceKind::output},
                   {"copied-arena", 32, 16, g::ResourceKind::temporary},
                   {"second", 32, 16, g::ResourceKind::output},
                   {"statuses", 8, 4, g::ResourceKind::output}};
    std::vector<gpu::MetalGraphBinding> bindings;
    for (g::ResourceId id : {0u, 1u, 2u, 4u, 5u}) {
        bindings.push_back({id, take(gpu.create_graph_buffer(d.resources[id].kind, d.resources[id].bytes))});
    }
    d.nodes.push_back({"clear", g::Fill{5, 0, 8, 0}, {}});
    for (uint32_t stage = 0; stage < 2; ++stage) {
        if (stage) {
            d.nodes.push_back({"copy", g::Copy{2, 3, 0, 0, 32}, {}});
        }
        g::Kernel k;
        k.function = "engine_pointwise_f32_ieee_msl400_v1";
        k.bindings = {{0, stage ? 3u : 0u, 0, 32, g::Access::read},
                      {1, 1, 0, 32, g::Access::read},
                      {2, stage ? 4u : 2u, 0, 32, g::Access::write},
                      {3, 5, stage * 4, 4, g::Access::read_write}};
        k.constants = {{4, raw(Words{count})}};
        k.threads = {32, 1, 1};
        d.nodes.push_back({stage ? "after-copy" : "before-copy", std::move(k), {}});
    }
    d.observables = {2, 4, 5};
    d.statuses = {{5, 0, "before-copy"}, {5, 4, "after-copy"}};
    auto graph = take(gpu.compile_graph(take(g::compile(std::move(d), 4096)), bindings));
    Words left{}, right{}, first{}, second{};
    for (uint32_t i = 0; i < count; ++i) {
        left[i] = std::bit_cast<uint32_t>(float(i + 1));
        right[i] = std::bit_cast<uint32_t>(float(i + 9));
        first[i] = std::bit_cast<uint32_t>(float(2 * i + 10));
        second[i] = std::bit_cast<uint32_t>(float(3 * i + 19));
    }
    const std::array inputs{gpu::MetalGraphInput{0, 0, std::as_bytes(std::span(left))},
                            gpu::MetalGraphInput{1, 0, std::as_bytes(std::span(right))}};
    const std::array reads{gpu::MetalGraphRead{2, 0, 32}, gpu::MetalGraphRead{4, 0, 32}, gpu::MetalGraphRead{5, 0, 8}};
    const auto actual = take(graph.execute(graph.plan().key(), inputs, reads));
    expect(actual == std::vector<Bytes>{raw(first), raw(second), Bytes(8)})
        << "Copy boundary preserves arena data and status";
}
} // namespace

/** @brief 手动小组件入口；无参数不创建设备。 @param argc 参数数。 @param argv 参数。 @return UT结果。 */
int main(int argc, char** argv) {
    if (argc == 1 || (argc == 2 && std::string_view(argv[1]) == "--help")) {
        std::println("--run LIBRARY");
        return 0;
    }
    try {
        require(argc == 3 && std::string_view(argv[1]) == "--run",
                ErrorCode::invalid_argument,
                "Stage bindings arguments: --run LIBRARY");
        "new-encoder-restores-inherited-slot4-before-delta-C"_test = [&] { exercise(argv[2]); };
        "compute-copy-compute-preserves-arena-data"_test = [&] { exercise_copy(argv[2]); };
        return boost::ut::cfg<>.run() ? 1 : 0;
    }
    catch (const std::exception& error) {
        std::println(stderr, "{}", error.what());
        return 1;
    }
}
