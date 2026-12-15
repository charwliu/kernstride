/** @file
 * @brief 条件回退的真实GPU组件：完整输出/逐行域对照、混合域、前序拒绝与同图复用。
 * @note 不读取模型，不作为整模型或驱动故障恢复验收。
 */
#include <algorithm>
#include <array>
#include <bit>
#include <boost/ut.hpp>
#include <cstdint>
#include <cstring>
#include <format>
#include <print>
#include <span>
#include <string>
#include <string_view>
#include <vector>
#include "kernstride/metal_matvec.hpp"

namespace {
using namespace engine;
using namespace boost::ut;
namespace g = graph;
using Bytes = std::vector<std::byte>;    ///< 拥有完整输入或输出。
using Words = std::vector<uint32_t>;     ///< F32位或参数原字。
constexpr uint32_t poison = 0xa5a5a5a5u; ///< 未写有效区及输出尾哨兵。
/** @brief 保留原错误。 @tparam T 结果类型。 @param r 原结果。 @return 拥有值。 */
template <class T>
T take(Result<T> r) {
    if (!r) {
        fail_owned(std::move(r).error());
    }
    return std::move(*r);
}
/** @brief 无数值转换的字节副本。 @param words 原字。 @return 完整字节。 */
Bytes raw(std::span<const uint32_t> words) {
    auto b = std::as_bytes(words);
    return {b.begin(), b.end()};
}
/** @brief 字节缓冲无对齐U32读。 @param b 原件。 @param index 字索引。 @return 原字。 */
uint32_t word(const Bytes& b, size_t index) {
    uint32_t value;
    std::memcpy(&value, b.data() + index * 4, 4);
    return value;
}
/** @brief 四种生产条件回退布局。 */
enum class Family {
    arm,
    packed,
    q8,
    joint,
    down
};
/** @brief 可同图重复执行的组件数据与几何。 */
struct Case {
    Family family;                    ///< 原生投影种类。
    bool fused;                       ///< 是否使用原不可变前序入口。
    uint32_t rows, blocks, slots;     ///< 每分支行/块数及槽数。
    std::array<uint32_t, 3> groups;   ///< 原完整回退网格。
    std::array<Bytes, 13> data;       ///< 与图编号相同的完整资源。
    std::string native, fallback;     ///< 原入口，派生新条件入口。
    std::vector<uint32_t> parameters; ///< 不可变原参数。

    /** @brief 创建有限原输入；权重只需覆盖实际编号0。
     * @param kind 原布局。 @param guard 是否绑定融合前序。
     */
    Case(Family kind, bool guard) : family(kind), fused(guard) {
        rows = kind == Family::joint ? 512u : kind == Family::down ? 2048u : 3u;
        blocks = kind == Family::joint ? 8u : kind == Family::down ? 2u : 1u;
        slots = kind == Family::joint || kind == Family::down ? 8u : 1u;
        groups = {rows, kind == Family::joint ? 2u : 1u, slots};
        const auto stride = kind == Family::down ? 176u : 144u;
        data[0].resize(kind == Family::arm ? rows * 32 * 4 : rows * blocks * stride);
        if (kind == Family::arm) {
            data[0] = raw(Words(rows * 32, 0x3f000000u));
        } else {
            for (uint32_t block = 0; block < rows * blocks; ++block) {
                auto* w = data[0].data() + block * stride;
                w[1] = std::byte{0x3c}; // d=1；dmin=0。
                std::fill(w + 4, w + 16, std::byte{1});
                std::fill(w + (kind == Family::down ? 48 : 16), w + stride, std::byte{0x21});
            }
        }
        data[1].resize(kind == Family::arm ? 32 * 4 : slots * blocks * 292);
        data[2] = raw(Words(slots * rows + 4));
        data[3] = raw(Words(kind == Family::joint ? 16 : kind == Family::down ? 40 : 1));
        data[4] = raw(Words(slots * rows * groups[1]));
        data[5] = raw(Words(8)); // 只使用实际已分配的专家0。
        data[6] = data[0];
        data[7] = raw(Words(slots * rows + 4));
        data[8] = raw(Words(8, 0x3e000000u));
        data[9] = raw(Words(16));
        data[10] = raw(Words(3));
        data[11] = raw(Words(1));
        data[12] = raw(Words(1));
        if (kind == Family::arm || kind == Family::packed) {
            const auto base = kind == Family::arm ? "engine_matvec16_" : "engine_quantized_packed_";
            const auto suffix = guard ? "32_qwen_fused_msl400_v1" : "32_msl400_v1";
            native = std::format("{}native{}", base, suffix);
            fallback = std::format("{}exact_fallback{}", base, suffix);
            parameters = {rows, kind == Family::arm ? 32u : blocks, 0, kind == Family::arm ? 0u : 1u, 0, 0, 0, 0};
        } else {
            native = kind == Family::joint ? "engine_quantized_experts_gate_up_native32_qwen_joint_msl400_v1"
                                           : "engine_qwen_moe_pipeline_down_native32_msl400_v1";
            fallback = kind == Family::joint ? "engine_quantized_experts_gate_up_exact_fallback32_qwen_joint_msl400_v1"
                                             : "engine_qwen_moe_pipeline_down_fallback32_msl400_v1";
            for (uint32_t slot = 0; slot < slots; ++slot) {
                const std::array<uint32_t, 12> p{
                    rows, blocks, 0, kind == Family::joint ? 1u : 2u, 0, 0, 0, 0, slot, 8, 256, 0};
                parameters.insert(parameters.end(), p.begin(), p.end());
            }
        }
    }
    /** @brief 切换完整有限输入；域外后恢复正常复用同一设备图。
     * @param mode 0/2正常，1域外（down仅槽3/7），3前序拒绝。
     */
    void input(unsigned mode) {
        const bool unsafe = mode == 1;
        if (family == Family::q8) {
            data[0].assign(rows * blocks * 34, std::byte{0});
            data[1].assign(blocks * 34, std::byte{0});
            for (uint32_t block = 0; block < blocks; ++block) {
                const uint16_t scale = block % 2 ? 1u : 0x3800u;
                std::memcpy(data[1].data() + block * 34, &scale, 2);
                std::fill_n(data[1].data() + block * 34 + 2, 32, std::byte{3});
                for (uint32_t row = 0; row < rows; ++row) {
                    auto* w = data[0].data() + (row * blocks + block) * 34;
                    const uint16_t d = unsafe && row == 1 ? 0x7c00u : row == 0 ? 0x3c00u : row == 1 ? 0x8000u : 1u;
                    std::memcpy(w, &d, 2);
                    for (uint32_t lane = 0; lane < 32; ++lane) {
                        w[lane + 2] = std::byte(uint8_t(int((lane + row + block) % 11) - 5));
                    }
                }
            }
        } else if (family == Family::arm) {
            data[0] = raw(Words(rows * 32, 0x3f000000u));
            if (unsafe) {
                const uint32_t tiny = 1;
                std::memcpy(data[0].data() + 32 * 4, &tiny, 4);
            }
            data[1] = raw(Words(32, 0x3f800000u));
        } else {
            std::fill(data[1].begin(), data[1].end(), std::byte{0});
            for (uint32_t slot = 0; slot < slots; ++slot) {
                for (uint32_t b = 0; b < blocks; ++b) {
                    auto* a = data[1].data() + (slot * blocks + b) * 292;
                    const uint32_t scale = unsafe && (family != Family::down || slot == 3 || slot == 7)
                                               ? std::bit_cast<uint32_t>(0x1p-100f)
                                               : 0x3f800000u;
                    std::memcpy(a, &scale, 4);
                    std::fill(a + 4, a + 260, std::byte{1});
                    for (size_t i = 0; i < 16; ++i) {
                        const int16_t sum = 16;
                        std::memcpy(a + 260 + i * 2, &sum, 2);
                    }
                }
            }
        }
        data[12] = raw(Words{uint32_t(mode == 3)});
    }
};
/** @brief 同一资源布局编译原direct或新indirect回退；只在末端读完整结果。
 * @param gpu 原设备。 @param c 完整输入。 @param scheduled 是否新条件几何。
 * @return 可重复执行图。
 */
gpu::MetalGraph compile(gpu::MetalMatvec& gpu, const Case& c, bool scheduled) {
    g::Description d;
    d.key = {"conditional-fallback-component",
             "unchanged-exact-fallback",
             scheduled ? "conditional" : "original",
             gpu.graph_device_generation(),
             1,
             1,
             g::OutputMode::full_logits};
    std::vector<gpu::MetalGraphBinding> resources;
    for (g::ResourceId id = 0; id < c.data.size(); ++id) {
        const auto kind = id == 0 || id == 1 || id == 5 || id == 6 || id == 8 || id == 9 || id == 12
                              ? g::ResourceKind::input
                              : g::ResourceKind::output;
        d.resources.push_back({std::format("resource-{}", id), c.data[id].size(), 4, kind});
        resources.push_back({id, take(gpu.create_graph_buffer(kind, c.data[id].size()))});
        if (kind == g::ResourceKind::output) {
            const uint8_t fill = id == 2 || id == 4 || id == 7 ? 0xa5 : 0;
            d.nodes.push_back({"clear", g::Fill{id, 0, c.data[id].size(), fill}, {}});
            d.observables.push_back(id);
        }
    }
    const auto binding = [&](uint32_t index, g::ResourceId id, g::Access access) {
        auto bytes = c.data[id].size();
        if (id == 2 || id == 7) {
            bytes -= 16;
        }
        return g::Binding{index, id, 0, bytes, access};
    };
    for (bool fallback : {false, true}) {
        g::Kernel k;
        k.function = fallback ? c.fallback : c.native;
        if (scheduled && !fallback) {
            k.function.insert(k.function.find("_native32_"), "_scheduled");
            if (c.family == Family::q8) {
                k.function = c.fused ? "engine_quantized_q8_scheduled_native128_qwen_fused_msl400_v1"
                                     : "engine_quantized_q8_scheduled_native128_msl400_v1";
            }
            k.bindings.push_back(
                binding(c.family == Family::joint || c.family == Family::down ? 9 : 6, 10, g::Access::read_write));
        }
        k.bindings.push_back(binding(0, 0, g::Access::read));
        k.bindings.push_back(binding(1, 1, g::Access::read));
        k.bindings.push_back(binding(2, 2, fallback ? g::Access::read_write : g::Access::write));
        k.bindings.push_back(binding(3, 3, g::Access::read_write));
        k.bindings.push_back(binding(5, 4, fallback ? g::Access::read : g::Access::write));
        if (c.family == Family::joint || c.family == Family::down) {
            k.bindings.push_back(binding(6, 5, g::Access::read));
            k.bindings.push_back(binding(7, c.family == Family::joint ? 6 : 8, g::Access::read));
            k.bindings.push_back(binding(
                8,
                c.family == Family::joint ? 7 : 9,
                c.family == Family::joint ? (fallback ? g::Access::read_write : g::Access::write) : g::Access::read));
        }
        k.constants = {{4, raw(c.parameters)}};
        if (c.fused) {
            k.bindings.push_back(binding(20, 11, g::Access::read_write));
            k.bindings.push_back(binding(21, 12, g::Access::read));
            k.constants.push_back({22, raw(Words{77, 0, 0, 0, 0, 0, 0, 0})});
        }
        k.groups = c.groups;
        k.threads = {scheduled && !fallback && c.family == Family::q8 ? 128u : 32u, 1, 1};
        if (scheduled && fallback) {
            k.indirect = g::Indirect{10, 0};
        }
        d.nodes.push_back({k.function, std::move(k), {}});
    }
    return take(gpu.compile_graph(take(g::compile(std::move(d), 0)), resources));
}
/** @brief 一次完整运行，包含几何和尾哨兵；不读取未请求的临时值。
 * @param graph 原编译图。 @param c 完整输入。 @return 拥有输出。
 */
std::vector<Bytes> execute(gpu::MetalGraph& graph, const Case& c) {
    std::vector<gpu::MetalGraphInput> updates;
    std::vector<gpu::MetalGraphRead> reads;
    for (g::ResourceId id = 0; id < c.data.size(); ++id) {
        if (graph.plan().description().resources[id].kind == g::ResourceKind::input) {
            updates.push_back({id, 0, c.data[id]});
        } else {
            reads.push_back({id, 0, c.data[id].size()});
        }
    }
    return take(graph.execute(graph.plan().key(), updates, reads));
}
} // namespace
/** @brief 显式设备验证，不自动执行模型。 @param argc 参数数。 @param argv 参数。 @return UT状态。 */
int main(int argc, char** argv) {
    if (argc == 1 || (argc == 2 && std::string_view(argv[1]) == "--help")) {
        std::println("--run LIBRARY");
        return 0;
    }
    try {
        require(argc == 3 && std::string_view(argv[1]) == "--run",
                ErrorCode::invalid_argument,
                "Conditional fallback arguments");
        "conditional-grid-mixed-domains-reuse-and-predecessor"_test = [&] {
            auto gpu = take(gpu::MetalMatvec::create(argv[2], 64ull << 20));
            for (auto family : {Family::arm, Family::packed, Family::joint, Family::down}) {
                for (bool fused : {false, true}) {
                    if (!fused && (family == Family::joint || family == Family::down)) {
                        continue;
                    }
                    Case c(family, fused);
                    auto original = compile(gpu, c, false), candidate = compile(gpu, c, true);
                    for (unsigned mode : {0u, 1u, 2u, 3u}) {
                        if (mode == 3 && !fused) {
                            continue;
                        }
                        c.input(mode);
                        auto old = execute(original, c), actual = execute(candidate, c);
                        expect(actual.size() == 6u && old.size() == 6u) << fatal;
                        // 输出顺序：output/status/domain/up-output/geometry/root，共六资源。
                        for (size_t i : {size_t(0), size_t(1), size_t(2), size_t(3), size_t(5)}) {
                            expect(std::ranges::equal(actual[i], old[i]))
                                << "complete output/domain/status/root" << fatal;
                        }
                        const auto& geometry = actual[4];
                        expect(word(geometry, 0) == (mode == 1 ? c.rows : 0u)) << fatal;
                        expect(word(geometry, 1) == (mode == 3 ? 0u : c.groups[1]) &&
                               word(geometry, 2) == (mode == 3 ? 0u : c.groups[2]))
                            << fatal;
                        for (size_t i = c.slots * c.rows; i < c.slots * c.rows + 4; ++i) {
                            expect(word(actual[0], i) == poison) << fatal;
                        }
                        if (mode != 3) {
                            for (size_t i = 0; i < c.slots * c.rows * c.groups[1]; ++i) {
                                const bool unsafe =
                                    mode == 1 && (family == Family::arm    ? i == 1
                                                  : family == Family::down ? i / c.rows == 3 || i / c.rows == 7
                                                                           : true);
                                expect(word(actual[2], i) == uint32_t(unsafe)) << fatal;
                            }
                        }
                    }
                }
            }
        };
        "Q8-block-parallel-original-FMA-order-and-exact-fallback"_test = [&] {
            auto gpu = take(gpu::MetalMatvec::create(argv[2], 64ull << 20));
            for (uint32_t blocks : {3u, 64u, 128u, 257u}) {
                for (bool fused : {false, true}) {
                    Case c(Family::packed, fused);
                    c.family = Family::q8;
                    c.blocks = blocks;
                    c.parameters = {c.rows, blocks, 0, 0, 0, 0, 0, 0};
                    c.input(0);
                    auto original = compile(gpu, c, false), candidate = compile(gpu, c, true);
                    for (unsigned mode : {0u, 1u, 2u, 3u}) {
                        if ((mode == 3 && !fused) || (mode == 1 && blocks == 257)) {
                            continue;
                        }
                        c.input(mode);
                        const auto old = execute(original, c), actual = execute(candidate, c);
                        for (size_t i : {size_t(0), size_t(1), size_t(2), size_t(3), size_t(5)}) {
                            expect(std::ranges::equal(actual[i], old[i])) << "Q8 complete arrays" << fatal;
                        }
                        expect(word(actual[4], 0) == (mode != 3 && (mode == 1 || blocks > 256) ? c.rows : 0u)) << fatal;
                        expect(word(actual[4], 1) == uint32_t(mode != 3) && word(actual[4], 2) == uint32_t(mode != 3))
                            << fatal;
                        expect(word(actual[1], 0) == uint32_t(mode == 1)) << fatal;
                        expect(word(actual[5], 0) == (mode == 3 ? 77u : 0u)) << fatal;
                        for (uint32_t row = 0; row < c.rows; ++row) {
                            expect(word(actual[2], row) ==
                                   (mode == 3 ? poison : uint32_t(blocks > 256 || (mode == 1 && row == 1))))
                                << fatal;
                        }
                        for (uint32_t row = c.rows; row < c.rows + 4; ++row) {
                            expect(word(actual[0], row) == poison) << fatal;
                        }
                    }
                }
            }
        };
        return boost::ut::cfg<>.run() ? 1 : 0;
    }
    catch (const std::exception& e) {
        std::println(stderr, "{}", e.what());
        return 1;
    }
}
