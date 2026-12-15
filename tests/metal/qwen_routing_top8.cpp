/** @file
 * @brief 以原fused路由为oracle，验证唯一Top8及原路由间接回退；不读取模型。
 * @note 默认仅帮助，显式--run才通过公开MetalGraph执行固定256/8小图。
 */
#include <algorithm>
#include <array>
#include <bit>
#include <boost/ut.hpp>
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
constexpr uint32_t canary = 0xa5a5a5a5u; ///< 完整输出尾部及未写哨兵。
static_assert(std::endian::native == std::endian::little);
/** @brief 保留公开API原错误。 @tparam T 类型。 @param r 原结果。 @return 拥有值。 */
template <class T>
T take(Result<T> r) {
    if (!r) {
        fail_owned(std::move(r).error());
    }
    return std::move(*r);
}
/** @brief 完整U32原位字节。 @param v 原字。 @return 拥有副本。 */
std::vector<std::byte> bytes(std::span<const uint32_t> v) {
    const auto b = std::as_bytes(v);
    return {b.begin(), b.end()};
}
/** @brief 固定32字节参数。 @param v 八字。 @return 完整副本。 */
std::vector<std::byte> words(std::array<uint32_t, 8> v) {
    return bytes(v);
}
/** @brief 不依赖对齐地读取原U32。 @param data 完整读回。 @param i 字索引。 @return 原位。 */
uint32_t word(const std::vector<std::byte>& data, size_t i) {
    uint32_t out;
    std::memcpy(&out, data.data() + i * 4, 4);
    return out;
}
/** @brief 原件禁止覆盖。 @param path 新路径。 @param data 完整原字节。 */
void save(const fs::path& path, std::span<const std::byte> data) {
    std::ofstream f(path, std::ios::binary | std::ios::out | std::ios::noreplace);
    f.exceptions(std::ios::failbit | std::ios::badbit);
    f.write(reinterpret_cast<const char*>(data.data()), std::streamsize(data.size()));
    f.close();
}
/** @brief 非顺序专家编号，确保比较编号而非假定排序位置。 @param rank 分数名次。 @return 编号。 */
uint32_t expert(uint32_t rank) {
    return (rank * 73 + 19) % 256;
}
/** @brief 单图同时保存旧输出、新输出及两套首错，不使用私有SDK接口。
 * @param gpu 公开设备。 @param root 新原件目录。
 */
void exercise(gpu::MetalMatvec& gpu, const fs::path& root) {
    g::Description d;
    d.key = {"synthetic-routing256-top8",
             "original-arm-vector-f64-LLVM23",
             "unique-top8-and-exact-fallback",
             gpu.graph_device_generation(),
             1,
             256,
             g::OutputMode::full_logits};
    d.resources = {{"logits", 1024, 4, g::ResourceKind::input}, {"prior", 4, 4, g::ResourceKind::input}};
    for (std::string role : {"old", "new"}) {
        for (auto [name, count] :
             std::array{std::pair{"probabilities", 256u}, std::pair{"weights", 8u}, std::pair{"ids", 8u}}) {
            d.resources.push_back({role + "-" + name, (count + 4) * 4, 4, g::ResourceKind::output});
        }
    }
    d.resources.push_back({"roots-statuses-fallback-and-afterguards", 64, 4, g::ResourceKind::output});
    std::vector<gpu::MetalGraphBinding> bindings;
    for (g::ResourceId id = 0; id < d.resources.size(); ++id) {
        bindings.push_back({id, take(gpu.create_graph_buffer(d.resources[id].kind, d.resources[id].bytes))});
        if (id >= 2) {
            d.nodes.push_back({"initialize-" + std::to_string(id),
                               g::Fill{id, 0, d.resources[id].bytes, uint8_t(id == 8 ? 0 : 0xa5)},
                               {}});
        }
    }
    for (uint32_t pass = 0; pass < 3; ++pass) {
        const bool candidate = pass != 0, fast = pass == 1;
        const uint32_t base = candidate ? 5 : 2;
        const uint64_t control = candidate ? 32 : 0;
        g::Kernel k;
        k.function = fast ? "engine_qwen_routing_top8_unique_msl400_v1"
                          : "engine_qwen_routing_parallel128_arm_llvm23_qwen_fused_msl400_v1";
        k.bindings = {{0, 0, 0, 1024, g::Access::read},
                      {1, base, 0, 1024, pass == 2 ? g::Access::read_write : g::Access::write},
                      {2, base + 1, 0, 32, pass == 2 ? g::Access::read_write : g::Access::write},
                      {3, base + 2, 0, 32, pass == 2 ? g::Access::read_write : g::Access::write},
                      {4, 8, control + 4, 4, g::Access::read_write},
                      {20, 8, control, 4, g::Access::read_write},
                      {21, 1, 0, 4, g::Access::read}};
        k.constants = {{5, words({256, 8, 0, 0, 0, 0, 0, 0})}, {22, words({2, 0, 0, 0, 0, 0, 0, 0})}};
        k.threads = {128, 1, 1};
        if (fast) {
            k.bindings.push_back({6, 8, 40, 12, g::Access::write});
        } else if (pass == 2) {
            k.indirect = g::Indirect{8, 40};
        }
        d.nodes.push_back({"routing-" + std::to_string(pass), std::move(k), {}});
    }
    for (uint32_t role = 0; role < 2; ++role) {
        const uint64_t base = role * 32;
        g::Kernel k;
        k.function = "engine_qwen_moe_dispatch_guard_msl400_v1";
        k.bindings = {{0, 8, base, 4, g::Access::read_write},
                      {1, 8, base + 4, 4, g::Access::read},
                      {2, 8, role ? 52u : 8u, 12, g::Access::write}};
        k.constants = {{3, words({3, 1, 1, 1, 0, 0, 0, 0})}};
        d.nodes.push_back({"original-afterguard-" + std::to_string(role), std::move(k), {}});
    }
    d.observables = {2, 3, 4, 5, 6, 7, 8}; // statuses为空，公开读回预期错误及原首错编号。
    auto graph = take(gpu.compile_graph(take(g::compile(std::move(d), 0)), bindings));
    constexpr std::array names{"unique",
                               "top-tie",
                               "cutoff-tie",
                               "low-tie",
                               "rounded-probability-tie",
                               "extreme-finite",
                               "all-equal",
                               "nan",
                               "infinity",
                               "prior-error"};
    for (uint32_t scenario = 0; scenario < names.size(); ++scenario) {
        std::vector<uint32_t> logits(256);
        for (uint32_t rank = 0; rank < 256; ++rank) {
            logits[expert(rank)] = std::bit_cast<uint32_t>(4.f - float(rank) * .0625f);
        }
        if (scenario == 1) {
            logits[expert(2)] = logits[expert(1)];
        } else if (scenario == 2) {
            logits[expert(8)] = logits[expert(7)];
        } else if (scenario == 3) {
            logits[expert(101)] = logits[expert(100)];
        } else if (scenario == 4) {
            for (uint32_t rank = 0; rank < 256; ++rank) {
                logits[expert(rank)] = std::bit_cast<uint32_t>(-float(rank) * .125f);
            }
            logits[expert(0)] = 0;
            logits[expert(1)] = 0x80000001u;
        } else if (scenario == 5) {
            logits[expert(0)] = 0x7f7fffffu;
            logits[expert(1)] = 0xff7fffffu;
        } else if (scenario == 6) {
            std::fill(logits.begin(), logits.end(), 0x3f800000u);
        } else if (scenario == 7 || scenario == 8) {
            logits[expert(3)] = scenario == 7 ? 0x7fc00000u : 0x7f800000u;
        } else if (scenario == 9) {
            std::fill(logits.begin(), logits.end(), 0x7fc00000u);
        }
        const std::array<uint32_t, 1> prior{scenario == 9 ? 0x80000000u : 0};
        const std::array updates{gpu::MetalGraphInput{0, 0, std::as_bytes(std::span(logits))},
                                 gpu::MetalGraphInput{1, 0, std::as_bytes(std::span(prior))}};
        std::vector<gpu::MetalGraphRead> reads;
        for (uint32_t id = 2; id < 8; ++id) {
            reads.push_back({id, 0, uint64_t(id == 2 || id == 5 ? 260 : 12) * 4});
        }
        reads.push_back({8, 0, 64});
        const auto actual = take(graph.execute(graph.plan().key(), updates, reads));
        expect(actual.size() == 7u) << fatal;
        const bool rejected = scenario == 7 || scenario == 8, blocked = scenario == 9;
        bool unique = true;
        if (!rejected && !blocked) {
            for (uint32_t i = 0; i < 3; ++i) {
                expect(actual[i] == actual[i + 3])
                    << "Complete probabilities, selected IDs and weights including tails";
            }
            for (uint32_t k = 0; k < 8; ++k) {
                const uint32_t id = word(actual[2], k);
                expect(id < 256) << fatal;
                const uint32_t probability = word(actual[0], id);
                uint32_t occurrences = 0;
                for (uint32_t i = 0; i < 256; ++i) {
                    occurrences += uint32_t(word(actual[0], i) == probability);
                }
                unique = unique && occurrences == 1;
            }
            if (scenario == 0 || scenario == 3) {
                expect(unique) << fatal;
            } else if (scenario == 1 || scenario == 2 || scenario == 4 || scenario == 6) {
                expect(!unique) << fatal;
            }
            if (scenario == 4) {
                expect(logits[expert(0)] != logits[expert(1)] &&
                       word(actual[0], expert(0)) == word(actual[0], expert(1)))
                    << fatal;
            }
        }
        std::array<uint32_t, 16> control{};
        for (uint32_t role = 0; role < 2; ++role) {
            const uint32_t base = role * 8;
            control[base] = blocked ? 2 : rejected ? 3 : 0;
            control[base + 1] = uint32_t(rejected);
            const uint32_t args = role ? 13 : 2;
            control[args] = control[args + 1] = control[args + 2] = uint32_t(!rejected && !blocked);
        }
        control[10] = uint32_t(!blocked && (rejected || !unique));
        control[11] = control[12] = 1;
        expect(actual[6] == bytes(control)) << "Fallback geometry and checkpoint2-before3 first error";
        for (uint32_t i = 0; i < 6; ++i) {
            const uint32_t count = i == 0 || i == 3 ? 256 : 8;
            bool finite = true;
            for (uint32_t j = 0; j < count + 4; ++j) {
                const uint32_t value = word(actual[i], j);
                if (j >= count || blocked) {
                    expect(value == canary) << fatal;
                } else if (!rejected && i % 3 != 2) {
                    finite = finite && (value & 0x7f800000u) != 0x7f800000u;
                }
            }
            expect(finite) << "Successful complete finite probability/weight arrays";
        }
        const auto path = root / std::format("case{}-{}", scenario, names[scenario]);
        require(fs::create_directory(path), ErrorCode::io, "Fresh routing component case");
        save(path / "logits.u32", bytes(logits));
        save(path / "prior.u32", bytes(prior));
        constexpr std::array files{"old-probabilities.u32",
                                   "old-weights.u32",
                                   "old-ids.u32",
                                   "new-probabilities.u32",
                                   "new-weights.u32",
                                   "new-ids.u32",
                                   "control.u32"};
        for (size_t i = 0; i < files.size(); ++i) {
            save(path / files[i], actual[i]);
        }
        save(path / "expected-control.u32", bytes(control));
    }
}
} // namespace
/** @brief 默认无设备工作，显式运行保存新目录。 @param argc 参数数。 @param argv 参数。 @return UT结果。 */
int main(int argc, char** argv) {
    if (argc == 1 || (argc == 2 && std::string_view(argv[1]) == "--help")) {
        std::println("--run LIBRARY NEW_ROOT");
        return 0;
    }
    try {
        require(argc == 4 && std::string_view(argv[1]) == "--run",
                ErrorCode::invalid_argument,
                "Routing component arguments");
        "public-graph-top8-unique-and-original-fallback"_test = [&] {
            const fs::path root(argv[3]);
            require(!fs::exists(root) && fs::create_directory(root), ErrorCode::io, "Fresh routing root");
            auto gpu = take(gpu::MetalMatvec::create(argv[2], 16ull << 20));
            exercise(gpu, root);
            constexpr std::string_view contract =
                "{\"schema\":\"qwen-route-top8-component-v1\",\"count\":256,\"selected\":8,"
                "\"graphs\":1,\"executions\":10,\"oracle\":\"same-library-original-fused-routing\","
                "\"error_output_compared\":false,\"model_read\":false}\n";
            save(root / "contract.json", std::as_bytes(std::span(contract.data(), contract.size())));
            std::println("Completed 1 graph / 10 cases; full old/new/geometry/control originals saved");
        };
        return boost::ut::cfg<>.run() ? 1 : 0;
    }
    catch (const std::exception& error) {
        std::println(stderr, "{}", error.what());
        return 1;
    }
}
