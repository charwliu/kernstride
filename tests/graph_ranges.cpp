/** @file
 * @brief 区间依赖与可见性屏障的独立CPU合同；不创建设备或读取模型。
 * @note 用逐字节并发访问模拟验证计划，不复制生产分段map或visibility frontier算法。
 */
#include <boost/ut.hpp>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>
#include "kernstride/graph.hpp"

namespace {
using namespace engine;
using namespace engine::graph;
using namespace boost::ut;
constexpr ResourceId input = 0, state = 1, output = 2; ///< 三个独立外部缓冲区。

/** @brief 固定64B资源，state/input按API已初始化，output由末节点完整发布。 @return 合成图。 */
Description fixture() {
    Description d;
    d.key = {"range-fixture", "unchanged-math", "default-compile", 1, 1, 64, OutputMode::prefix};
    d.resources = {{"input", 64, 4, ResourceKind::input},
                   {"state", 64, 4, ResourceKind::state},
                   {"output", 64, 4, ResourceKind::output}};
    d.observables = {output};
    return d;
}
/** @brief 添加固定非空派发，入口名只作诊断、不加载shader。
 * @param d 图。 @param label 节点名。 @param bindings 真实访问。
 * @param dependencies 显式控制边。 @param indirect 可选12B几何读取。 @return 原节点号。 */
NodeId kernel(Description& d, std::string label, std::initializer_list<Binding> bindings = {},
              std::vector<NodeId> dependencies = {}, std::optional<Indirect> indirect = {}) {
    Kernel k;
    k.function = "synthetic-range-kernel";
    k.bindings = bindings;
    k.indirect = indirect;
    const auto id = static_cast<NodeId>(d.nodes.size());
    d.nodes.push_back({std::move(label), std::move(k), std::move(dependencies)});
    return id;
}
/** @brief 添加独立完整输出，不借额外资源边强制前面节点串行。 @param d 图。 */
void publish(Description& d) {
    kernel(d, "publish", {{0, output, 0, 64, Access::write}});
}
/** @brief 添加16B临时资源。 @param d 图。 @return 编号。 */
ResourceId temporary(Description& d) {
    const auto id = static_cast<ResourceId>(d.resources.size());
    d.resources.push_back({"temporary-" + std::to_string(id), 16, 16, ResourceKind::temporary});
    return id;
}

/** @brief 调度观察结果，segment相同表示允许同时在途。 */
struct Observation {
    bool safe = true;             ///< 每段内无跨节点数据冲突，且控制前序已完成。
    std::string error;            ///< 首个独立模拟诊断。
    std::vector<size_t> segment;  ///< 按原节点编号记录并发段。
    std::vector<size_t> position; ///< 按原节点编号记录提交位置。
};
/** @brief 按字节模拟：屏障使全部在途节点完成，同段可以任意交错。
 * @param p 编译后的逻辑资源及实际arena布局。 @param steps 可替换屏障的调度，用于校验oracle本身。
 * @return 逻辑字节与实际arena字节的冲突检查；不推导生产依赖或最小屏障。
 * @note Copy/Fill对应保守encoder边界，前后均独占；这些fixture的kernel网格全部非空。
 */
Observation observe(const Plan& p, std::span<const Step> steps) {
    const auto& d = p.description();
    const auto missing = std::numeric_limits<size_t>::max();
    Observation result{
        true, {}, std::vector<size_t>(d.nodes.size(), missing), std::vector<size_t>(d.nodes.size(), missing)};
    // false空间逐逻辑资源；true空间把全部temporary映射到同一真实arena。
    using Cell = std::tuple<bool, ResourceId, uint64_t>;
    using Bytes = std::map<Cell, unsigned>;
    std::map<Cell, std::vector<std::pair<NodeId, unsigned>>> pending;
    std::vector<NodeId> in_flight;
    std::vector<bool> completed(d.nodes.size());
    size_t segment = 0;
    const auto flush = [&] {
        for (auto id : in_flight) {
            completed[id] = true;
        }
        in_flight.clear();
        pending.clear();
        ++segment;
    };
    const auto fail = [&](std::string message) {
        result.safe = false;
        result.error = std::move(message);
    };
    for (size_t i = 0; i < steps.size(); ++i) {
        const auto step = steps[i];
        if (step.node >= d.nodes.size() || result.position[step.node] != missing) {
            fail("Missing/duplicate/invalid scheduled node");
            return result;
        }
        const auto& node = d.nodes[step.node];
        const bool transfer = !std::holds_alternative<Kernel>(node.operation);
        if (step.barrier_before || transfer) {
            flush();
        }
        result.segment[step.node] = segment;
        result.position[step.node] = i;
        for (auto dep : node.dependencies) {
            if (dep >= completed.size() || !completed[dep]) {
                fail(node.label + ": explicit predecessor is still in flight");
                return result;
            }
        }
        Bytes current;
        const auto touch = [&](ResourceId id, uint64_t begin, uint64_t bytes, Access access) {
            const unsigned flags = access == Access::read ? 1u : access == Access::write ? 2u : 3u;
            for (uint64_t byte = begin; byte < begin + bytes; ++byte) {
                current[{false, id, byte}] |= flags;
                if (d.resources[id].kind == ResourceKind::temporary) {
                    const auto offset = p.placements()[id].arena_offset;
                    if (!offset) {
                        fail(node.label + ": used temporary has no physical arena address");
                        return;
                    }
                    current[{true, 0, *offset + byte}] |= flags;
                }
            }
        };
        if (const auto* k = std::get_if<Kernel>(&node.operation)) {
            for (const auto& b : k->bindings) {
                touch(b.resource, b.offset, b.bytes, b.access);
            }
            if (k->indirect) {
                touch(k->indirect->resource, k->indirect->offset, 12, Access::read);
            }
        } else if (const auto* copy = std::get_if<Copy>(&node.operation)) {
            touch(copy->source, copy->source_offset, copy->bytes, Access::read);
            touch(copy->destination, copy->destination_offset, copy->bytes, Access::write);
        } else {
            const auto& fill = std::get<Fill>(node.operation);
            touch(fill.resource, fill.offset, fill.bytes, Access::write);
        }
        if (!result.safe) {
            return result;
        }
        // 同节点绑定先聚合，再与其他在途节点比较，允许节点内部合法的read/write别名。
        for (const auto& [cell, flags] : current) {
            for (const auto& [other, previous] : pending[cell]) {
                if ((flags | previous) & 2u) {
                    fail(node.label + " races with " + d.nodes[other].label +
                         (std::get<0>(cell) ? " in physical arena" : " in logical resource"));
                    return result;
                }
            }
        }
        for (const auto& [cell, flags] : current) {
            pending[cell].push_back({step.node, flags});
        }
        in_flight.push_back(step.node);
        if (transfer) {
            flush();
        }
    }
    flush();
    for (auto position : result.position) {
        if (position == missing) {
            fail("Schedule omitted an original node");
        }
    }
    return result;
}
/** @brief 默认API编译并通过独立并发模拟。 @param d 图。 @param budget arena预算。 @return 计划。 */
Plan checked(Description d, uint64_t budget = 0) {
    auto value = compile(std::move(d), budget);
    expect(value.has_value()) << (value ? "" : value.error().message) << fatal;
    auto p = std::move(*value);
    const auto observed = observe(p, p.steps());
    expect(observed.safe) << observed.error << fatal;
    return p;
}
/** @brief 真实冲突或控制边必须跨完成边界。 @param p 计划。 @param a 前序。 @param b 后序。 */
void waits(const Plan& p, NodeId a, NodeId b) {
    const auto o = observe(p, p.steps());
    expect(o.safe && o.position[a] < o.position[b] && o.segment[a] < o.segment[b])
        << "Required completion boundary missing" << fatal;
}
/** @brief 独立工作或已可见生产者不应引入额外屏障。 @param p 计划。 @param a 节点。 @param b 节点。 */
void concurrent(const Plan& p, NodeId a, NodeId b) {
    const auto o = observe(p, p.steps());
    expect(o.safe && o.segment[a] == o.segment[b]) << "Independent work was unnecessarily serialized" << fatal;
}
/** @brief 故意删除一道必要屏障，验证逐字节oracle会拒绝冲突。 @param p 计划。 @param id 屏障节点。 */
void detects_missing_barrier(const Plan& p, NodeId id) {
    std::vector<Step> steps(p.steps().begin(), p.steps().end());
    bool found = false;
    for (auto& step : steps) {
        if (step.node == id) {
            expect(step.barrier_before) << fatal;
            step.barrier_before = false;
            found = true;
        }
    }
    expect(found && !observe(p, steps).safe) << "Concurrency oracle failed to detect removed barrier" << fatal;
}

/** @brief 六类边界：半开区间、局部覆盖、节点聚合/读者、间接几何、可见性/控制、arena。 */
[[maybe_unused]]
suite<"graph byte ranges and visibility"> graph_ranges_suite = [] {
    "half-open-disjoint-and-partial-overlap"_test = [] {
        auto d = fixture();
        const auto a = kernel(d, "write-0-16", {{0, state, 0, 16, Access::write}});
        const auto b = kernel(d, "write-16-32", {{0, state, 16, 16, Access::write}});
        const auto c = kernel(d, "write-40-48", {{0, state, 40, 8, Access::write}});
        const auto overlap = kernel(d, "write-8-24", {{0, state, 8, 16, Access::write}});
        publish(d);
        const auto p = checked(std::move(d));
        concurrent(p, a, b);
        concurrent(p, b, c);
        waits(p, a, overlap);
        waits(p, b, overlap);
        detects_missing_barrier(p, overlap);
    };
    "partial-write-preserves-untouched-producer-ranges"_test = [] {
        auto d = fixture();
        const auto whole = kernel(d, "write-0-32", {{0, state, 0, 32, Access::write}});
        const auto middle = kernel(d, "overwrite-8-16", {{0, state, 8, 8, Access::write}});
        const auto left = kernel(d, "read-original-left", {{0, state, 0, 8, Access::read}});
        const auto right = kernel(d, "read-original-right", {{0, state, 16, 16, Access::read}});
        const auto changed = kernel(d, "read-new-middle", {{0, state, 8, 8, Access::read}});
        publish(d);
        const auto p = checked(std::move(d));
        waits(p, whole, middle);
        concurrent(p, middle, left);
        concurrent(p, left, right);
        waits(p, middle, changed);
    };
    "WAR-all-readers-and-read-read-concurrency"_test = [] {
        auto d = fixture();
        const auto a = kernel(d, "read-0-16", {{0, state, 0, 16, Access::read}});
        const auto b = kernel(d, "read-8-24", {{0, state, 8, 16, Access::read}});
        const auto w = kernel(d, "overwrite-both-readers", {{0, state, 12, 4, Access::write}});
        const auto read = kernel(d, "read-new-value", {{0, state, 12, 4, Access::read}});
        publish(d);
        const auto p = checked(std::move(d));
        concurrent(p, a, b);
        waits(p, a, w);
        waits(p, b, w);
        waits(p, w, read);
        detects_missing_barrier(p, w);
        detects_missing_barrier(p, read);
    };
    "same-node-overlapping-bindings-have-no-self-dependency"_test = [] {
        auto d = fixture();
        const auto independent = kernel(d, "read-outside", {{0, state, 32, 8, Access::read}});
        const auto combined = kernel(d,
                                     "read-and-two-writes",
                                     {{0, state, 0, 16, Access::read},
                                      {1, state, 8, 16, Access::write},
                                      {2, state, 16, 16, Access::read_write}});
        const auto consumer = kernel(d, "read-union", {{0, state, 8, 24, Access::read}});
        publish(d);
        const auto p = checked(std::move(d));
        concurrent(p, independent, combined);
        waits(p, combined, consumer);
    };
    "indirect-12-bytes-participate-in-RAW-and-WAR"_test = [] {
        auto d = fixture();
        const auto prepare = kernel(d, "write-indirect", {{0, state, 0, 12, Access::write}});
        const auto dispatch = kernel(d, "indirect-consumer", {{0, input, 0, 4, Access::read}}, {}, Indirect{state, 0});
        const auto adjacent = kernel(d, "write-after-args", {{0, state, 12, 12, Access::write}});
        const auto overwrite = kernel(d, "overwrite-args-y", {{0, state, 4, 4, Access::write}});
        publish(d);
        const auto p = checked(std::move(d));
        waits(p, prepare, dispatch);
        concurrent(p, dispatch, adjacent);
        waits(p, dispatch, overwrite);
        detects_missing_barrier(p, dispatch);
        detects_missing_barrier(p, overwrite);
    };
    "common-producer-visible-once-but-new-producer-needs-another-barrier"_test = [] {
        auto d = fixture();
        const auto producer = kernel(d, "produce-both-halves", {{0, state, 0, 32, Access::write}});
        const auto left =
            kernel(d, "left-and-new-value", {{0, state, 0, 16, Access::read}, {1, state, 32, 8, Access::write}});
        const auto right = kernel(d, "right", {{0, state, 16, 16, Access::read}}, {producer});
        const auto next = kernel(d, "consume-new-value", {{0, state, 32, 8, Access::read}});
        const auto control = kernel(d, "explicit-control-only", {}, {next});
        publish(d);
        const auto p = checked(std::move(d));
        waits(p, producer, left);
        concurrent(p, left, right);
        waits(p, left, next);
        waits(p, next, control);
        detects_missing_barrier(p, next);
        detects_missing_barrier(p, control);
    };
    "Copy-and-Fill-are-conservative-encoder-boundaries"_test = [] {
        auto d = fixture();
        const auto before = kernel(d, "before-fill", {{0, state, 0, 16, Access::write}});
        const auto fill = static_cast<NodeId>(d.nodes.size());
        d.nodes.push_back({"fill-disjoint", Fill{state, 32, 16, 0}, {}});
        const auto between = kernel(d, "between-transfers", {{0, state, 0, 16, Access::read}});
        const auto copy = static_cast<NodeId>(d.nodes.size());
        d.nodes.push_back({"copy", Copy{input, state, 0, 48, 16}, {}});
        const auto after = kernel(d, "after-copy", {{0, state, 48, 16, Access::read}});
        publish(d);
        const auto p = checked(std::move(d));
        waits(p, before, fill);
        waits(p, fill, between);
        waits(p, between, copy);
        waits(p, copy, after);
    };
    "frontier-uses-scheduled-position-not-original-node-ID"_test = [] {
        auto d = fixture();
        const auto early = kernel(d, "early-numbered-consumer", {{0, state, 0, 8, Access::read}});
        kernel(d, "independent-input", {{0, input, 0, 8, Access::read}});
        const auto producer = kernel(d, "later-numbered-producer", {{0, state, 0, 16, Access::write}});
        d.nodes[early].dependencies = {producer};
        const auto late = kernel(d, "second-consumer", {{0, state, 8, 8, Access::read}});
        publish(d);
        const auto p = checked(std::move(d));
        waits(p, producer, early);
        concurrent(p, early, late);
    };
    "retired-arena-address-needs-completion-even-for-different-resource-IDs"_test = [] {
        auto d = fixture();
        const auto a = temporary(d), b = temporary(d);
        const auto write_a = kernel(d, "write-A", {{0, a, 0, 16, Access::write}});
        const auto read_a = kernel(d, "last-read-A", {{0, a, 0, 16, Access::read}});
        const auto write_b = kernel(d, "write-B-reuses-A", {{0, b, 0, 16, Access::write}});
        const auto read_b = kernel(d, "read-B", {{0, b, 0, 16, Access::read}});
        publish(d);
        const auto p = checked(std::move(d), 16);
        expect(p.placements()[a].arena_offset == p.placements()[b].arena_offset && p.arena_bytes() == 16) << fatal;
        waits(p, write_a, read_a);
        waits(p, read_a, write_b);
        waits(p, write_b, read_b);
        detects_missing_barrier(p, write_b); // 删除后只能由物理arena冲突检出。
    };
    "same-node-last-read-and-first-write-cannot-alias-in-arena"_test = [] {
        auto d = fixture();
        const auto a = temporary(d), b = temporary(d);
        kernel(d, "write-A", {{0, a, 0, 16, Access::write}});
        kernel(d, "read-A-write-B", {{0, a, 0, 16, Access::read}, {1, b, 0, 16, Access::write}});
        kernel(d, "read-B", {{0, b, 0, 16, Access::read}});
        publish(d);
        const auto p = checked(d, 32);
        expect(p.placements()[a].arena_offset != p.placements()[b].arena_offset && p.arena_bytes() == 32) << fatal;
        expect(p.placements()[a].last_use == p.placements()[b].first_use) << fatal;
        const auto tight = compile(std::move(d), 16);
        expect(!tight) << fatal;
        expect(tight.error().code == ErrorCode::resource_limit) << fatal;
    };
};
} // namespace

/** @brief 仅执行Boost.UT的CPU合同。 @return 成功0，失败1。 */
int main() {
    return boost::ut::cfg<>.run() ? 1 : 0;
}
