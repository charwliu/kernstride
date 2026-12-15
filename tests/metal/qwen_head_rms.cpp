/** @file
 * @brief 以旧逐头RMS入口为位级参考，验证64线程证书入口和原Qwen首错守卫。
 * @note 默认仅帮助；显式--run才通过公开MetalGraph运行小资源，不读取模型。
 */
#include <algorithm>
#include <array>
#include <bit>
#include <boost/ut.hpp>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <print>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include "kernstride/metal_matvec.hpp"

namespace {
using namespace engine;
using namespace boost::ut;
namespace g = graph;
namespace fs = std::filesystem;
constexpr uint32_t canary = 0xa5a5a5a5u, cases = 10; ///< 尾部哨兵及固定小案例数。
static_assert(std::endian::native == std::endian::little);
/** @brief 保留公开API的原失败。 @tparam T 原值类型。 @param r 原结果。 @return 拥有值。 */
template <class T>
T take(Result<T> r) {
    if (!r) {
        fail_owned(std::move(r).error());
    }
    return std::move(*r);
}
/** @brief 复制完整U32原位。 @param v 原字。 @return 拥有字节。 */
std::vector<std::byte> bytes(std::span<const uint32_t> v) {
    const auto b = std::as_bytes(v);
    return {b.begin(), b.end()};
}
/** @brief 原32字节参数。 @param v 八个参数字。 @return 完整字节。 */
std::vector<std::byte> words(std::array<uint32_t, 8> v) {
    return bytes(v);
}
/** @brief 保存完整原件，拒绝覆盖。 @param path 新路径。 @param data 完整字节。 */
void save(const fs::path& path, std::span<const std::byte> data) {
    std::ofstream f(path, std::ios::binary | std::ios::out | std::ios::noreplace);
    f.exceptions(std::ios::failbit | std::ios::badbit);
    f.write(reinterpret_cast<const char*>(data.data()), std::streamsize(data.size()));
    f.close();
}
/** @brief 构造原守卫；checkpoint2阻断前错，checkpoint3观察本算子错误。
 * @param root 当前角色的控制字节起点。 @param before 是否前序守卫。
 * @param groups 非空时的X组数。 @return 公开图kernel。
 */
g::Kernel guard(uint64_t root, bool before, uint32_t groups) {
    g::Kernel k;
    k.function = "engine_qwen_moe_dispatch_guard_msl400_v1";
    k.bindings = {{0, 5, root, 4, g::Access::read_write},
                  {1, before ? 2u : 5u, before ? 0 : root + 4, 4, g::Access::read},
                  {2, 5, root + (before ? 8 : 20), 12, g::Access::write}};
    k.constants = {{3, words({before ? 2u : 3u, groups, 1, 1, 0, 0, 0, 0})}};
    return k;
}
/** @brief 小图同时运行旧入口与候选，独立控制槽避免互相掩盖错误。
 * @param gpu 公开设备对象。 @param root 新采集目录。 @param width 128或256。
 * @param tokens 词元数。 @param heads 每词元头数。
 */
void exercise(gpu::MetalMatvec& gpu, const fs::path& root, uint32_t width, uint32_t tokens, uint32_t heads) {
    const uint32_t rows = tokens * heads, count = rows * width;
    g::Description d;
    d.key = {"synthetic-qwen-head-rms",
             "old-sequential-f64-oracle",
             "certified-head64",
             gpu.graph_device_generation(),
             1,
             rows,
             g::OutputMode::full_logits};
    d.resources = {{"input", count * 4, 4, g::ResourceKind::input},
                   {"gain", width * 4, 4, g::ResourceKind::input},
                   {"prior-error", 4, 4, g::ResourceKind::input},
                   {"old-with-tail", (count + 4) * 4, 4, g::ResourceKind::output},
                   {"new-with-tail", (count + 4) * 4, 4, g::ResourceKind::output},
                   {"two-root-status-and-args", 64, 4, g::ResourceKind::output}};
    std::vector<gpu::MetalGraphBinding> bindings;
    for (g::ResourceId id = 0; id < d.resources.size(); ++id) {
        bindings.push_back({id, take(gpu.create_graph_buffer(d.resources[id].kind, d.resources[id].bytes))});
    }
    for (g::ResourceId id : {3u, 4u, 5u}) {
        d.nodes.push_back({"initialize-" + std::to_string(id),
                           g::Fill{id, 0, d.resources[id].bytes, uint8_t(id == 5 ? 0 : 0xa5)},
                           {}});
    }
    for (uint32_t role = 0; role < 2; ++role) {
        const uint64_t control = role * 32;
        const uint32_t groups = role ? rows : (rows + 63) / 64;
        d.nodes.push_back({"before-" + std::to_string(role), guard(control, true, groups), {}});
        g::Kernel k;
        k.function = std::format("engine_head_rms{}_{}_msl400_v1", width, role ? "certified" : "gain");
        k.bindings = {{0, 0, 0, count * 4, g::Access::read},
                      {1, 1, 0, width * 4, g::Access::read},
                      {2, 3 + role, 0, count * 4, g::Access::write},
                      {3, 5, control + 4, 4, g::Access::read_write}};
        k.constants = {{4, words({tokens, heads, std::bit_cast<uint32_t>(1e-6f), 1, 0, 0, 0, 0})}};
        k.threads = {64, 1, 1};
        k.indirect = g::Indirect{5, control + 8};
        d.nodes.push_back({"head-rms-" + std::to_string(role), std::move(k), {}});
        d.nodes.push_back({"after-" + std::to_string(role), guard(control, false, 1), {}});
    }
    d.observables = {3, 4, 5}; // 不登记statuses，公开读回预期错误及guard结果。
    auto graph = take(gpu.compile_graph(take(g::compile(std::move(d), 0)), bindings));
    for (uint32_t scenario = 0; scenario < cases; ++scenario) {
        std::vector<uint32_t> input(count), gain(width, 0x3f800000u);
        uint32_t seed = 7919;
        for (auto& x : input) {
            seed = seed * 1664525u + 1013904223u;
            x = 0x3e800000u | (seed & 0x7fffffu) | (seed & 0x80000000u);
        }
        gain[0] = 0x80000000u;
        gain[1] = 0;
        for (uint32_t row = 0; row < rows; ++row) {
            auto first = input.begin() + row * width;
            if (scenario == 1) {
                for (uint32_t i = 0; i < width; ++i) {
                    first[i] = i % 2 ? 0x80000000u : 0;
                }
            } else if (scenario == 2) {
                constexpr std::array tiny{1u, 0x80000001u, 0x007fffffu, 0x807fffffu, 0x00800000u, 0x80800000u};
                for (uint32_t i = 0; i < width; ++i) {
                    first[i] = tiny[i % tiny.size()];
                }
            } else if (scenario == 3) {
                // 单项平方偏移/width恰为2^-24；多头另含中点两侧，未声称观测私有证书分支。
                std::fill(first, first + width, 0x3f800000u);
                const uint32_t midpoint = 0x3f800000u + width / 4;
                first[width - 1] = row == 0 ? midpoint : row % 3 == 1 ? midpoint + 1 : midpoint - 1;
            } else if (scenario == 4) {
                std::fill(first, first + width, 0x5f000000u); // 2^63，平方仍有限。
            } else if (scenario == 5) {
                constexpr std::array bad{0x7fc00000u, 0x7f800000u, 0x7f7fffffu};
                first[17] = bad[row % bad.size()];
            } else if (scenario == 7) {
                std::fill(first, first + width, 0);
                first[0] = 0x3f800000u;
            } else if (scenario == 8) {
                // 2^-75平方恰落最小次正规的一半，邻位覆盖平方下溢的RNE边界。
                for (uint32_t i = 0; i < width; ++i) {
                    first[i] = (0x1a000000u + i % 3) | (i % 2 ? 0x80000000u : 0);
                }
            }
        }
        if (scenario == 6) {
            gain[17] = 0x7fc00000u;
        } else if (scenario == 7) {
            gain[0] = 0x7f7fffffu; // 有限gain使原finish溢出。
        } else if (scenario == 9) {
            std::fill(input.begin(), input.end(), 0x7fc00000u);
            std::fill(gain.begin(), gain.end(), 0x7fc00000u);
        }
        const std::array<uint32_t, 1> prior{scenario == 9 ? 0x80000000u : 0};
        const std::array updates{gpu::MetalGraphInput{0, 0, std::as_bytes(std::span(input))},
                                 gpu::MetalGraphInput{1, 0, std::as_bytes(std::span(gain))},
                                 gpu::MetalGraphInput{2, 0, std::as_bytes(std::span(prior))}};
        const std::array reads{gpu::MetalGraphRead{3, 0, (count + 4) * 4},
                               gpu::MetalGraphRead{4, 0, (count + 4) * 4},
                               gpu::MetalGraphRead{5, 0, 64}};
        const auto actual = take(graph.execute(graph.plan().key(), updates, reads));
        expect(actual.size() == 3u) << fatal;
        const bool error = scenario >= 5 && scenario <= 7, blocked = scenario == 9;
        std::array<uint32_t, 16> expected{};
        for (uint32_t role = 0; role < 2; ++role) {
            const uint32_t base = role * 8, groups = role ? rows : (rows + 63) / 64;
            expected[base] = blocked ? 2 : error ? 3 : 0;
            expected[base + 1] = uint32_t(error);
            expected[base + 2] = blocked ? 0 : groups;
            expected[base + 3] = expected[base + 4] = uint32_t(!blocked);
            expected[base + 5] = expected[base + 6] = expected[base + 7] = uint32_t(!blocked && !error);
            const auto tail = std::span(actual[role]).last(16);
            expect(std::ranges::all_of(tail, [](std::byte x) { return x == std::byte{0xa5}; })) << "Tail canary";
            if (blocked) {
                expect(actual[role] == bytes(std::vector<uint32_t>(count + 4, canary)))
                    << "Prior error blocks all writes";
            }
        }
        expect(actual[2] == bytes(expected)) << "Independent flags, checkpoint2 before checkpoint3 and indirect args";
        if (!error && !blocked) {
            expect(actual[0] == actual[1]) << "Complete successful old/new F32 bits including signed zero";
            bool finite = true;
            for (uint32_t i = 0; i < count; ++i) {
                uint32_t word;
                std::memcpy(&word, actual[1].data() + i * 4, 4);
                finite = finite && std::isfinite(std::bit_cast<float>(word));
            }
            expect(finite) << "Every successful coordinate finite";
        }
        const auto directory = root / std::format("w{}-t{}-h{}-case{}", width, tokens, heads, scenario);
        require(fs::create_directory(directory), ErrorCode::io, "Fresh head RMS component case");
        save(directory / "input.u32", bytes(input));
        save(directory / "gain.u32", bytes(gain));
        save(directory / "prior.u32", bytes(prior));
        save(directory / "old.u32", actual[0]);
        save(directory / "new.u32", actual[1]);
        save(directory / "control.u32", actual[2]);
        save(directory / "expected-control.u32", bytes(expected));
    }
}
} // namespace

/** @brief 默认不创建设备，显式运行才新建采集目录。 @param argc 参数数。 @param argv 参数。 @return UT结果。 */
int main(int argc, char** argv) {
    if (argc == 1 || (argc == 2 && std::string_view(argv[1]) == "--help")) {
        std::println("--run LIBRARY NEW_ROOT");
        return 0;
    }
    try {
        require(argc == 4 && std::string_view(argv[1]) == "--run", ErrorCode::invalid_argument, "Head RMS arguments");
        "public-graph-old-and-certified-head-rms"_test = [&] {
            const fs::path root(argv[3]);
            require(!fs::exists(root) && fs::create_directory(root), ErrorCode::io, "Fresh head RMS root");
            auto gpu = take(gpu::MetalMatvec::create(argv[2], 16ull << 20));
            for (uint32_t width : {128u, 256u}) {
                exercise(gpu, root, width, 1, 1);
                exercise(gpu, root, width, 2, 3);
            }
            const auto contract = std::format("{{\"schema\":\"qwen-head-rms-component-v1\",\"widths\":[128,256],"
                                              "\"shapes\":[[1,1],[2,3]],\"cases\":{},\"graphs\":4,\"executions\":{},"
                                              "\"epsilon_bits\":{},\"reduction\":1,\"error_output_compared\":false,"
                                              "\"model_read\":false}}\n",
                                              cases,
                                              4 * cases,
                                              std::bit_cast<uint32_t>(1e-6f));
            save(root / "contract.json", std::as_bytes(std::span(contract.data(), contract.size())));
            std::println("Completed 4 graphs / {} executions; full old/new/control originals saved", 4 * cases);
        };
        return boost::ut::cfg<>.run() ? 1 : 0;
    }
    catch (const std::exception& error) {
        std::println(stderr, "{}", error.what());
        return 1;
    }
}
