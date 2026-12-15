/** @file
 * @brief 无模型图字节转移组件：奇数偏移、尾部、arena复用及同图三轮输入更新。
 * @note 默认仅帮助；仅--run LIB NEW_ROOT执行GPU，不声明性能或模型数值资格。
 */
#include <algorithm>
#include <array>
#include <boost/ut.hpp>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <format>
#include <fstream>
#include <print>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include "kernstride/json.hpp"
#include "kernstride/metal_matvec.hpp"

namespace {
using namespace engine;
using namespace boost::ut;
namespace fs = std::filesystem;
namespace g = graph;
using V = json::Value;                          ///< 完整小载荷的拥有型清单。
constexpr uint64_t input_bytes = 211;           ///< 三轮均更新全部输入。
constexpr uint64_t temporary_bytes = 197;       ///< 两个逻辑暂存区必须复用同一arena片段。
constexpr uint64_t output_bytes = 457;          ///< 完整输出含前、中、后哨兵。
constexpr uint64_t tail_at = 420;               ///< 最后37字节不得被copy写入。
constexpr auto sentinel = std::byte{0xa5};      ///< 每轮图内重新填充的输出哨兵。
constexpr uint64_t budget = uint64_t{32} << 20; ///< 小资源逻辑预算，不是物理内存证明。

/** @brief 传播公开API原错误。 @tparam T 成功类型。 @param value 原结果。 @return 成功值。 */
template <class T>
T take(Result<T> value) {
    if (!value) {
        fail_owned(std::move(value).error());
    }
    return std::move(*value);
}
/** @brief 独占保存完整原字节。 @param path 新文件。 @param bytes 全部字节。 */
void save(const fs::path& path, std::span<const std::byte> bytes) {
    std::ofstream file(path, std::ios::binary | std::ios::out | std::ios::noreplace);
    require(file.is_open(), ErrorCode::io, "Exclusive graph transfer capture");
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    file.close();
}
/** @brief 每轮不同的小字节序列；独立读者可按公式重建。 @param round 零基轮次。 @return 完整输入。 */
std::vector<std::byte> input(uint32_t round) {
    std::vector<std::byte> bytes(input_bytes);
    for (size_t i = 0; i < bytes.size(); ++i) {
        bytes[i] = std::byte((29 * i + 71 * round + 13 * round * (i % 7)) & 255);
    }
    return bytes;
}
/** @brief 宿主按转移合同计算完整预期，不调用shader或设备结果。
 * @param source 当前完整输入。 @return 含全部哨兵的完整输出。 */
std::vector<std::byte> expected(std::span<const std::byte> source) {
    std::vector<std::byte> result(output_bytes, sentinel), a(temporary_bytes, std::byte{0x6b}),
        b(temporary_bytes, std::byte{0x91});
    std::copy_n(source.begin() + 7, 137, a.begin() + 5);
    std::fill_n(b.begin() + 9, 147, std::byte{0x3c});
    std::copy_n(source.begin() + 101, 83, b.begin() + 17);
    std::copy(a.begin(), a.end(), result.begin() + 3);
    std::copy(b.begin(), b.end(), result.begin() + 223);
    return result;
}
/** @brief 冷编译一次，仅Fill/Copy的直接编码图三次复用；保留每轮完整输入/输出/预期。
 * @param device 公开设备执行器。 @param root 新捕获目录。 @param rounds 三轮原件清单。
 * @param layout 实际arena及依赖元数据。 */
void transfers(gpu::MetalMatvec& device, const fs::path& root, V::Array& rounds, V& layout) {
    constexpr g::ResourceId in = 0, a = 1, b = 2, out = 3;
    g::Description description;
    description.key = {"no-model-byte-transfers",
                       "opaque-bytes-v1",
                       "byte-transfers-direct-v1",
                       device.graph_device_generation(),
                       1,
                       1,
                       g::OutputMode::full_logits};
    description.resources = {{"input", input_bytes, 256, g::ResourceKind::input},
                             {"temporary-a", temporary_bytes, 256, g::ResourceKind::temporary},
                             {"temporary-b", temporary_bytes, 256, g::ResourceKind::temporary},
                             {"output", output_bytes, 256, g::ResourceKind::output}};
    description.nodes = {{"output-sentinel", g::Fill{out, 0, output_bytes, 0xa5}, {}},
                         {"fill-a", g::Fill{a, 0, temporary_bytes, 0x6b}, {}},
                         {"input-to-a", g::Copy{in, a, 7, 5, 137}, {}},
                         {"a-to-output", g::Copy{a, out, 0, 3, temporary_bytes}, {}},
                         // 此依赖使a的最后读取先于b的首次写入，允许真实arena区间复用。
                         {"fill-b-after-a", g::Fill{b, 0, temporary_bytes, 0x91}, {3}},
                         {"fill-b-odd-range", g::Fill{b, 9, 147, 0x3c}, {}},
                         {"input-to-b", g::Copy{in, b, 101, 17, 83}, {}},
                         {"b-to-output", g::Copy{b, out, 0, 223, temporary_bytes}, {}}};
    description.observables = {out};
    V::Array operations;
    for (const auto& node : description.nodes) {
        if (const auto* fill = std::get_if<g::Fill>(&node.operation)) {
            operations.push_back(V(V::Object{{"op", V(std::string("fill"))},
                                             {"resource", json::number(uint64_t(fill->resource))},
                                             {"offset", json::number(fill->offset)},
                                             {"bytes", json::number(fill->bytes)},
                                             {"value", json::number(uint64_t(fill->value))}}));
        } else {
            const auto& copy = std::get<g::Copy>(node.operation);
            operations.push_back(V(V::Object{{"op", V(std::string("copy"))},
                                             {"source", json::number(uint64_t(copy.source))},
                                             {"destination", json::number(uint64_t(copy.destination))},
                                             {"source_offset", json::number(copy.source_offset)},
                                             {"destination_offset", json::number(copy.destination_offset)},
                                             {"bytes", json::number(copy.bytes)}}));
        }
    }
    auto plan = take(g::compile(std::move(description), budget));
    const auto pa = plan.placements()[a].arena_offset, pb = plan.placements()[b].arena_offset;
    expect(pa.has_value() && pb.has_value()) << "Both temporaries occupy the real arena" << fatal;
    expect(*pa == *pb) << "Disjoint logical lifetimes reuse the same physical arena range" << fatal;
    const auto reuse =
        std::find_if(plan.steps().begin(), plan.steps().end(), [](const auto& step) { return step.node == 4; });
    expect(reuse != plan.steps().end() && reuse->barrier_before)
        << "Reused physical range retains a consumer dependency barrier" << fatal;
    layout = V(V::Object{{"execution_profile", V(plan.key().execution_profile)},
                         {"arena_bytes", json::number(plan.arena_bytes())},
                         {"temporary_a_offset", json::number(*pa)},
                         {"temporary_b_offset", json::number(*pb)},
                         {"temporary_bytes", json::number(temporary_bytes)},
                         {"reuse_consumer_node", json::number(uint64_t(4))},
                         {"reuse_barrier_before", V(reuse->barrier_before)},
                         {"operations", V(std::move(operations))},
                         {"nodes", json::number(uint64_t(plan.steps().size()))}});
    const std::array bindings{
        gpu::MetalGraphBinding{in, take(device.create_graph_buffer(g::ResourceKind::input, input_bytes))},
        gpu::MetalGraphBinding{out, take(device.create_graph_buffer(g::ResourceKind::output, output_bytes))}};
    auto compiled = take(device.compile_graph(std::move(plan), bindings));
    const std::array reads{gpu::MetalGraphRead{out, 0, output_bytes}};
    std::vector<std::byte> previous;
    for (uint32_t round = 0; round < 3; ++round) {
        const auto source = input(round), oracle = expected(source);
        const std::array updates{gpu::MetalGraphInput{in, 0, source}};
        const auto outputs = take(compiled.execute(compiled.plan().key(), updates, reads));
        require(outputs.size() == 1 && outputs[0].size() == output_bytes,
                ErrorCode::invalid_format,
                "Complete graph transfer output bytes");
        const auto& actual = outputs[0];
        const bool exact = actual == oracle;
        const bool tail =
            std::all_of(actual.begin() + tail_at, actual.end(), [](std::byte value) { return value == sentinel; });
        expect(exact) << "All copied bytes, odd Fill range, gaps and output guards match";
        expect(tail) << "The complete37-byte output tail remains sentinel";
        if (round) {
            expect(actual != previous) << "The same compiled graph consumes each new input";
        }
        previous = actual;
        const auto prefix = std::format("round-{}", round);
        save(root / (prefix + "-input.u8"), source);
        save(root / (prefix + "-output.u8"), actual);
        save(root / (prefix + "-expected.u8"), oracle);
        rounds.push_back(V(V::Object{{"round", json::number(uint64_t(round))},
                                     {"input", V(prefix + "-input.u8")},
                                     {"output", V(prefix + "-output.u8")},
                                     {"expected", V(prefix + "-expected.u8")},
                                     {"input_bytes", json::number(input_bytes)},
                                     {"output_bytes", json::number(output_bytes)},
                                     {"byteexact", V(exact)},
                                     {"tail_sentinel", V(tail)}}));
        std::println("round {}: complete{}bytes exact={} tail={}", round, actual.size(), exact, tail);
        std::fflush(stdout);
    }
}
} // namespace

/** @brief 默认帮助无GPU；原错误和Boost.UT结果由父串行构建、执行并保留。
 * @param argc 参数数。 @param argv --run LIB NEW_ROOT。 @return 原组件终态。 */
int main(int argc, char** argv) {
    if (argc == 1 || (argc == 2 && std::string_view(argv[1]) == "--help")) {
        std::println("--run LIB NEW_ROOT: no-model graph Fill/Copy, odd ranges, shared arena, three rounds");
        return 0;
    }
    try {
        require(
            argc == 4 && std::string_view(argv[1]) == "--run", ErrorCode::invalid_argument, "graph transfer arguments");
        const auto library = fs::canonical(argv[2]), root = fs::absolute(argv[3]);
        require(fs::create_directory(root), ErrorCode::io, "New graph transfer capture root");
        auto device = take(gpu::MetalMatvec::create(library, budget));
        V::Array rounds;
        V layout;
        "graph byte transfers preserve odd ranges, arena dependencies and input reuse"_test = [&] {
            transfers(device, root, rounds, layout);
        };
        const bool failed = boost::ut::cfg<>.run();
        const auto manifest =
            json::dump(V(V::Object{{"schema", V(std::string("metal-graph-transfers-v1"))},
                                   {"boost_ut_failed", V(failed)},
                                   {"model_loaded", V(false)},
                                   {"compiled_graphs", json::number(uint64_t(1))},
                                   {"rounds", V(std::move(rounds))},
                                   {"layout", layout},
                                   {"input_pattern", V(std::string("(29*i+71*round+13*round*(i%7))&255"))},
                                   {"output_tail_offset", json::number(tail_at)},
                                   {"output_tail_bytes", json::number(output_bytes - tail_at)},
                                   {"sentinel_byte", json::number(uint64_t(0xa5))},
                                   {"performance_acceptance", V(false)}})) +
            "\n";
        save(root / "manifest.json", std::as_bytes(std::span(manifest.data(), manifest.size())));
        return failed ? 1 : 0;
    }
    catch (const std::exception& error) {
        std::println(stderr, "{}", error.what());
        return 1;
    }
}
