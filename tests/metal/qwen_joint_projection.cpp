/** @file
 * @brief 联合MoE投影真实GPU组件：完整数组、非零精确回退及有序首错；不读取模型。
 * @note 默认只显示用法；GPU工作仅由父串行--run入口启动，不代表整模型或性能验收。
 */
#include <boost/ut.hpp>
#include "qwen_moe_fixture.hpp"

namespace {
using namespace boost::ut;
namespace g = engine::graph;
constexpr uint32_t rows = 512;            ///< 固定专家行数。
constexpr uint32_t columns = 2048;        ///< 固定输入维度。
constexpr uint32_t slots = 8;             ///< GPU选择槽数。
constexpr uint64_t status_at = 8;         ///< 临时分支状态偏移。
constexpr uint64_t checks_at = 80;        ///< 原逻辑检查点偏移。
constexpr uint64_t down_at = 144;         ///< 更早down错误的独立状态区。
constexpr uint32_t sentinel = 0xdeadbeef; ///< 未发布输出哨兵。
std::filesystem::path capture_root;       ///< 父指定全新组件输出根。
uint32_t capture_index = 0;               ///< 固定suite顺序的独立实际调用编号。
/** @brief 保存新文件完整原件，失败保留为测试失败。 @param path 新路径。 @param value 原字节。 */
void save_joint(const std::filesystem::path& path, std::span<const std::byte> value) {
    std::ofstream file(path, std::ios::binary | std::ios::out | std::ios::noreplace);
    require(file.is_open(), ErrorCode::io, "Joint exclusive capture");
    file.exceptions(std::ios::failbit | std::ios::badbit);
    file.write(reinterpret_cast<const char*>(value.data()), static_cast<std::streamsize>(value.size()));
    file.close();
}
/** @brief 将平凡容器完整复制为拥有型原字节。 @tparam T 元素。 @param values 原值。 @return 字节。 */
template <class T, size_t Extent>
std::vector<std::byte> bytes(std::span<T, Extent> values) {
    const auto view = std::as_bytes(values);
    return {view.begin(), view.end()};
}
/** @brief 常量原字。 @param words U32原值。 @return 字节。 */
std::vector<std::byte> words(std::initializer_list<uint32_t> words) {
    return bytes(std::span(words.begin(), words.size()));
}
/** @brief 一个独立上下文中的固定权重及输入。 */
struct Data {
    std::vector<float> input;                                ///< 完整输入。
    Raw gate;                                                ///< gate原始Q4_K矩阵。
    Raw up;                                                  ///< 两个8专家Q4_K矩阵。
    std::array<uint32_t, slots> ids{7, 5, 3, 1, 0, 2, 4, 6}; ///< 非自然顺序GPU编号。
    /** @brief 生成各行、分支及块均可区分的确定值。 */
    Data() : input(columns) {
        uint32_t state = 0x684132;
        gate = raw(DType::q4_k, slots * rows, columns, state);
        up = raw(DType::q4_k, slots * rows, columns, state);
        for (size_t i = 0; i < input.size(); ++i) {
            input[i] = float(int((i * 31 + 11) % 61) - 30) / 64;
        }
    }
};
/** @brief 实际组件末端完整读取，不通过生产数学状态检查来隐藏诊断输出。 */
struct Output {
    std::vector<std::byte> gates;   ///< 完整gate原位。
    std::vector<std::byte> ups;     ///< 完整up原位。
    std::vector<std::byte> domains; ///< 全部行域原位。
    std::vector<std::byte> control; ///< 完整原位输出。
};
/** @brief 非对齐安全读取原U32。 @param value 字节。 @param offset 偏移。 @return 原字。 */
uint32_t word(const std::vector<std::byte>& value, size_t offset) {
    expect(offset + 4 <= value.size()) << fatal;
    uint32_t result;
    std::memcpy(&result, value.data() + offset, 4);
    return result;
}
/** @brief 编译真实新核及状态消费图，每次仅一次末端同步。
 * @param library 离线库。 @param data 完整输入。 @param down_failure 模拟已存在的down0错误字。
 * @param predecessor_failure 批次前序拒绝。 @return 完整原件。
 */
Output run(const std::filesystem::path& library, const Data& data, bool down_failure = false,
           bool predecessor_failure = false) {
    auto gpu = take(gpu::MetalMatvec::create(library, uint64_t{64} << 20));
    g::Description d;
    d.key = {"joint-component",
             "original-packed",
             "joint-component-v1",
             gpu.graph_device_generation(),
             1,
             1,
             g::OutputMode::full_logits};
    std::vector<gpu::MetalGraphBinding> bindings;
    const auto resource = [&](std::string label, g::ResourceKind kind, std::vector<std::byte> initial) {
        const auto id = static_cast<g::ResourceId>(d.resources.size());
        d.resources.push_back({std::move(label), initial.size(), 256, kind});
        bindings.push_back({id, take(gpu.create_graph_buffer(kind, initial.size(), initial))});
        return id;
    };
    const auto wg = resource("gate-weight", g::ResourceKind::weight, data.gate.bytes);
    const auto wu = resource("up-weight", g::ResourceKind::weight, data.up.bytes);
    const auto activation = take(cpu::quantize_activation_q8_k(data.input));
    const auto x = resource("activation", g::ResourceKind::input, bytes(std::span(activation)));
    const auto ids = resource("indices", g::ResourceKind::input, bytes(std::span(data.ids)));
    const auto initial = bytes(std::span<const uint32_t>(std::vector<uint32_t>(slots * rows, sentinel)));
    const auto gates = resource("gates-batch", g::ResourceKind::output, initial);
    const auto ups = resource("ups-batch", g::ResourceKind::output, initial);
    const auto gate_result = resource("gates-consumed", g::ResourceKind::output, initial);
    const auto up_result = resource("ups-consumed", g::ResourceKind::output, initial);
    const auto domain = resource("domains",
                                 g::ResourceKind::output,
                                 bytes(std::span<const uint32_t>(std::vector<uint32_t>(2 * slots * rows, sentinel))));
    std::vector<uint32_t> control_words(64);
    control_words[down_at / 4] = down_failure ? 1u : 0u;
    control_words[63] = predecessor_failure ? 1u : 0u;
    const auto control = resource("control", g::ResourceKind::output, bytes(std::span(control_words)));
    // output的外部初值不进入图编译器的初始化证明，必须显式从只读input播种。
    const auto seed = resource("output-sentinel-seed",
                               g::ResourceKind::input,
                               bytes(std::span<const uint32_t>(std::vector<uint32_t>(2 * slots * rows, sentinel))));
    const auto control_seed = resource("control-seed", g::ResourceKind::input, bytes(std::span(control_words)));
    for (const auto id : {gates, ups, gate_result, up_result, domain}) {
        d.nodes.push_back({"seed-output", g::Copy{seed, id, 0, 0, d.resources[id].bytes}, {}});
    }
    d.nodes.push_back({"seed-control", g::Copy{control_seed, control, 0, 0, 256}, {}});
    const auto bind = [&](uint32_t index, g::ResourceId id, g::Access access = g::Access::read) {
        return g::Binding{index, id, 0, d.resources[id].bytes, access};
    };
    const auto ctl = [&](uint32_t index, uint64_t offset, uint64_t size, g::Access access) {
        return g::Binding{index, control, offset, size, access};
    };
    const auto emit = [&](g::Kernel k) { d.nodes.push_back({k.function, std::move(k), {}}); };
    std::vector<uint32_t> specs;
    for (uint32_t slot = 0; slot < slots; ++slot) {
        const std::array<uint32_t, 12> p{rows, columns / 256, 0, 1, 0, 0, 0, 0, slot, slots, slots, 0};
        specs.insert(specs.end(), p.begin(), p.end());
    }
    for (const bool fallback : {false, true}) {
        g::Kernel k;
        k.function = std::format("engine_quantized_experts_gate_up_{}32_qwen_joint_msl400_v1",
                                 fallback ? "exact_fallback" : "native");
        k.groups = {rows, 2, slots};
        k.threads = {32, 1, 1};
        k.bindings = {bind(0, wg),
                      bind(1, x),
                      bind(2, gates, g::Access::read_write),
                      ctl(3, status_at, 64, g::Access::read_write),
                      bind(5, domain, fallback ? g::Access::read : g::Access::write),
                      bind(6, ids),
                      bind(7, wu),
                      bind(8, ups, g::Access::read_write),
                      ctl(20, 0, 4, g::Access::read_write),
                      ctl(21, 252, 4, g::Access::read)};
        k.constants = {{4, bytes(std::span(specs))}, {22, words({31, 0, 0, 0, 0, 0, 0, 0})}};
        emit(std::move(k));
    }
    for (uint32_t slot = 0; slot < slots; ++slot) {
        g::Kernel k;
        k.function = "engine_qwen_joint_pair_consume_msl400_v1";
        k.threads = {64, 1, 1};
        const auto slice = [&](uint32_t index, g::ResourceId id, g::Access access) {
            return g::Binding{index, id, uint64_t(slot) * rows * 4, rows * 4, access};
        };
        k.bindings = {ctl(0, status_at + slot * 8, 8, g::Access::read),
                      slice(1, gates, g::Access::read),
                      slice(2, ups, g::Access::read),
                      slice(3, gate_result, g::Access::write),
                      slice(4, up_result, g::Access::write),
                      ctl(5, checks_at + slot * 8, 4, g::Access::write),
                      ctl(6, checks_at + slot * 8 + 4, 4, g::Access::write),
                      ctl(20, 0, 4, g::Access::read_write),
                      ctl(21, slot ? down_at + (slot - 1) * 4 : 4, 4, g::Access::read)};
        k.constants = {{7, words({slot * 3 + 1, slot * 3 + 2, rows, 0, 0, 0, 0, 0})},
                       {22, words({slot * 3, 0, 0, 0, 0, 0, 0, 0})}};
        emit(std::move(k));
    }
    d.observables = {gate_result, up_result, domain, control};
    const auto key = d.key;
    auto graph = take(gpu.compile_graph(take(g::compile(std::move(d), uint64_t{4} << 20)), bindings));
    const std::array<gpu::MetalGraphRead, 4> reads{{{gate_result, 0, initial.size()},
                                                    {up_result, 0, initial.size()},
                                                    {domain, 0, slots * 2 * rows * 4},
                                                    {control, 0, 256}}};
    auto result = take(graph.execute(key, {}, reads));
    const auto home = capture_root / std::format("case-{}", capture_index++);
    require(std::filesystem::create_directory(home), ErrorCode::io, "Joint exclusive case directory");
    for (size_t i = 0; i < result.size(); ++i) {
        save_joint(home / std::format("output-{}.bin", i), result[i]);
    }
    return {std::move(result[0]), std::move(result[1]), std::move(result[2]), std::move(result[3])};
}
/** @brief 对全部槽／分支／行与独立CPU packed算法逐位核对，并检查域实际命中。
 * @param library 离线库。 @param data 完整输入。 @param fallback 是否要求所有行进入精确回退。
 */
void numerical(const std::filesystem::path& library, const Data& data, bool fallback) {
    const auto result = run(library, data);
    expect(word(result.control, 0) == 0_u) << fatal;
    for (uint32_t slot = 0; slot < slots; ++slot) {
        for (uint32_t branch = 0; branch < 2; ++branch) {
            const auto& weight = branch ? data.up : data.gate;
            const auto raw =
                std::span(weight.bytes)
                    .subspan(size_t(data.ids[slot]) * rows * columns / 256 * 144, size_t(rows) * columns / 256 * 144);
            const auto oracle =
                take(cpu::matvec_q8(DType::q4_k, raw, rows, columns, data.input, cpu::Q8Reduction::packed));
            save_joint(capture_root / std::format("case-{}", capture_index - 1) /
                           std::format("cpu-slot-{}-branch-{}.f32", slot, branch),
                       std::as_bytes(std::span(oracle)));
            const auto& actual = branch ? result.ups : result.gates;
            if (fallback) {
                expect(std::ranges::any_of(oracle, [](float value) { return (bits(value) & 0x7fffffffu) != 0; }))
                    << "Exact fallback must produce nonzero values" << fatal;
            }
            for (uint32_t row = 0; row < rows; ++row) {
                expect(word(actual, (slot * rows + row) * 4) == bits(oracle[row])) << fatal;
                expect(word(result.domains, ((slot * 2 + branch) * rows + row) * 4) == uint32_t(fallback)) << fatal;
            }
        }
    }
}
/** @brief 确认失败槽及其后所有输出仍是原哨兵。 @param o 实际原件。 @param first 首个拒绝槽。 */
void unpublished(const Output& o, uint32_t first) {
    for (uint32_t i = first * rows; i < slots * rows; ++i) {
        expect(word(o.gates, i * 4) == sentinel && word(o.ups, i * 4) == sentinel) << fatal;
    }
}
/** @brief 在选定分支／槽／末行制造真实raw非有限half尺度，不注入SDK或生产状态。
 * @param data 独占数据。 @param slot 槽。 @param branch 0为gate。 */
void nonfinite(Data& data, uint32_t slot, uint32_t branch) {
    auto& weight = branch ? data.up : data.gate;
    half(weight.bytes, (size_t(data.ids[slot]) * rows + rows - 1) * columns / 256 * 144, 0x7c00);
}
/** @brief 显式父调度GPU的组件suite。 @param library 离线库。 */
void suites(const std::filesystem::path& library) {
    "joint-full-native-all-slots-and-last-row"_test = [&] { numerical(library, Data{}, false); };
    "joint-nonzero-exact-fallback-all-slots-and-last-row"_test = [&] {
        Data data;
        for (auto& value : data.input) {
            value *= 0x1p-80f;
        }
        numerical(library, data, true);
    };
    "joint-zero-activation"_test = [&] {
        Data data;
        std::ranges::fill(data.input, -0.0f);
        numerical(library, data, false);
    };
    "joint-invalid-last-id-does-not-publish"_test = [&] {
        Data data;
        data.ids.back() = slots;
        auto result = run(library, data);
        expect(word(result.control, 0) == 22_u) << fatal;
        expect(word(result.control, status_at + 7 * 8) == 4_u) << fatal;
        unpublished(result, 7);
    };
    "joint-last-slot-nan-scale-does-not-publish"_test = [&] {
        Data data;
        half(data.up.bytes, (size_t(data.ids.back()) * rows + rows - 1) * columns / 256 * 144, 0x7e01);
        auto result = run(library, data);
        expect(word(result.control, 0) == 23_u) << fatal;
        expect(word(result.control, status_at + 7 * 8 + 4) == 1_u) << fatal;
        unpublished(result, 7);
    };
    "joint-gate-before-up-with-both-failed"_test = [&] {
        Data data;
        nonfinite(data, 0, 0);
        nonfinite(data, 0, 1);
        auto result = run(library, data);
        expect(word(result.control, 0) == 1_u) << fatal;
        expect(word(result.control, status_at) == 1_u && word(result.control, status_at + 4) == 1_u) << fatal;
        unpublished(result, 0);
    };
    "joint-up-error-retains-original-checkpoint"_test = [&] {
        Data data;
        nonfinite(data, 0, 1);
        auto result = run(library, data);
        expect(word(result.control, 0) == 2_u) << fatal;
        unpublished(result, 0);
    };
    "joint-down0-precedes-future-gate1"_test = [&] {
        Data data;
        nonfinite(data, 1, 0);
        auto result = run(library, data, true);
        expect(word(result.control, status_at + 8) == 1_u) << fatal;
        expect(word(result.control, 0) == 3_u) << fatal;
        expect(word(result.control, checks_at + 8) == 0_u) << fatal;
        unpublished(result, 1);
    };
    "joint-known-predecessor-does-not-read-indices"_test = [&] {
        Data data;
        data.ids.fill(UINT32_MAX);
        auto result = run(library, data, false, true);
        expect(word(result.control, 0) == 31_u) << fatal;
        for (size_t i = status_at; i < status_at + 64; i += 4) {
            expect(word(result.control, i) == 0_u) << fatal;
        }
        for (size_t i = 0; i < result.domains.size(); i += 4) {
            expect(word(result.domains, i) == sentinel) << fatal;
        }
        unpublished(result, 0);
    };
}
} // namespace
/** @brief 父串行入口，默认不执行GPU。 @param argc 参数数。 @param argv 参数。 @return 实际UT终态。 */
int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::println("--run <matvec.metallib> <新目录>：联合MoE真实GPU组件，非模型或性能验收");
        return 0;
    }
    if (argc != 4 || std::string_view(argv[1]) != "--run") {
        return 2;
    }
    try {
        engine::test::gpu_runtime_identity(KS_EXPECTED_LLVM_ROOT);
        capture_root = argv[3];
        require(std::filesystem::create_directory(capture_root), engine::ErrorCode::io, "Joint new capture root");
        suites(argv[2]);
        return cfg<>.run() ? 1 : 0;
    }
    catch (const std::exception& e) {
        std::println(stderr, "joint component: {}", e.what());
        return 1;
    }
}
