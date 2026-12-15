/** @file
 * @brief 不创建设备的整图编译合同；独立构造依赖、初始化、arena和复用身份反例。
 */
#include <boost/ut.hpp>
#include <concepts>
#include <initializer_list>
#include <limits>
#include <utility>
#include "kernstride/graph.hpp"

namespace {
using namespace engine;
using namespace engine::graph;
using namespace boost::ut;
constexpr ResourceId input = 0, state = 1, output = 2; ///< 固定外部资源编号。
static_assert(std::same_as<decltype(std::declval<const Plan&>().description()), const Description&>);
static_assert(std::same_as<decltype(std::declval<const Plan&>().key()), const Key&>);
static_assert(std::same_as<decltype(std::declval<const Plan&>().steps()), std::span<const Step>>);
static_assert(std::same_as<decltype(std::declval<const Plan&>().placements()), std::span<const Placement>>);

/** @brief 用Boost.UT确认成功并保留编译诊断。 @param value 编译结果。 @return 完整拥有型计划。 */
Plan take(Result<Plan> value) {
    expect(value.has_value()) << (value ? "" : value.error().message) << fatal;
    return std::move(*value);
}
/** @brief 独立有效基图；三种外部资源不应占用arena。 @return 具有已写输出的描述。 */
Description base() {
    Description d;
    d.key = {"synthetic-model-A", "ordered-f32-v1", "whole-graph-v1", 1, 1, 256, OutputMode::full_logits};
    d.resources = {{"input", 32, 4, ResourceKind::input},
                   {"state", 32, 4, ResourceKind::state},
                   {"output", 32, 4, ResourceKind::output}};
    d.nodes.push_back({"initial-output", Fill{output, 0, 32, 0}, {}});
    d.observables = {output};
    return d;
}
/** @brief 添加临时资源。 @param d 图。 @param bytes 长度。 @param alignment 对齐。 @return 逻辑编号。 */
ResourceId temporary(Description& d, uint64_t bytes = 64, uint64_t alignment = 64) {
    const auto id = static_cast<ResourceId>(d.resources.size());
    d.resources.push_back({"temporary-" + std::to_string(id), bytes, alignment, ResourceKind::temporary});
    return id;
}
/** @brief 添加操作并返回原节点编号。 @tparam T 操作类型。
 * @param d 图。 @param operation 操作。 @return 原编号。 */
template <class T>
NodeId append(Description& d, T operation) {
    const auto id = static_cast<NodeId>(d.nodes.size());
    d.nodes.push_back({"node-" + std::to_string(id), std::move(operation), {}});
    return id;
}
/** @brief 构造原始入口的合成kernel，不执行数学。 @param bindings 完整访问表。 @return 操作。 */
Kernel kernel(std::initializer_list<Binding> bindings = {}) {
    Kernel k;
    k.function = "synthetic_entry";
    k.bindings = bindings;
    return k;
}
/** @brief 验证非法输入返回结构化错误。 @param d 图。 */
void rejects(Description d) {
    auto result = compile(std::move(d), std::numeric_limits<uint64_t>::max());
    expect(!result) << "Invalid graph was accepted" << fatal;
    expect(!result.error().message.empty()) << "Invalid graph lost its diagnostic" << fatal;
}
/** @brief 查询原节点的调度位置，同时验证每个原节点恰好出现一次。 @param p 计划。 @param id 原编号。
 * @return 调度序号。 */
size_t position(const Plan& p, NodeId id) {
    size_t found = p.steps().size(), count = 0;
    for (size_t i = 0; i < p.steps().size(); ++i) {
        if (p.steps()[i].node == id) {
            found = i;
            ++count;
        }
    }
    expect(count == 1) << "Original node is missing or duplicated in schedule" << fatal;
    return found;
}
/** @brief 验证逻辑依赖和执行屏障。 @param p 计划。 @param before 生产者。 @param after 消费者。 */
void dependency(const Plan& p, NodeId before, NodeId after) {
    expect(position(p, before) < position(p, after)) << "Required dependency was reordered" << fatal;
    expect(p.steps()[position(p, after)].barrier_before) << "Dependent work lost its visibility barrier" << fatal;
}
/** @brief 独立验证所有arena区间在预算内，且生命周期相交的资源不重叠。 @param p 计划。 */
void arena_contract(const Plan& p) {
    const auto& resources = p.description().resources;
    expect(p.placements().size() == resources.size()) << "Placement/resource cardinality differs" << fatal;
    for (size_t i = 0; i < resources.size(); ++i) {
        const auto& a = p.placements()[i];
        if (resources[i].kind != ResourceKind::temporary || !a.first_use) {
            expect(!a.arena_offset) << "External or unused resource entered temporary arena" << fatal;
            continue;
        }
        expect(a.arena_offset && a.last_use) << "Used temporary has no complete placement" << fatal;
        const uint64_t offset = *a.arena_offset;
        expect(offset % resources[i].alignment == 0 && offset <= p.arena_bytes() &&
               resources[i].bytes <= p.arena_bytes() - offset)
            << "Temporary is misaligned or exceeds arena" << fatal;
        for (size_t j = 0; j < i; ++j) {
            const auto& b = p.placements()[j];
            if (!b.arena_offset || *a.last_use < *b.first_use || *b.last_use < *a.first_use) {
                continue;
            }
            expect(offset + resources[i].bytes <= *b.arena_offset || *b.arena_offset + resources[j].bytes <= offset)
                << "Simultaneously live temporaries alias, including a shared last-use node" << fatal;
        }
    }
}
/** @brief RAW/WAR/WAW均建立依赖，显式控制边决定逻辑访问顺序。 */
void hazards() {
    for (auto access : {Access::read, Access::write, Access::read_write}) {
        boost::ut::test(access == Access::read    ? "RAW"
                        : access == Access::write ? "WAW"
                                                  : "read-write") = [=] {
            auto d = base();
            const auto first = append(d, kernel({{0, state, 4, 12, Access::write}}));
            const auto second = append(d, kernel({{0, state, 8, 8, access}}));
            const auto p = take(compile(d, 0));
            dependency(p, first, second);
            d.nodes[first].dependencies = {second};
            dependency(take(compile(d, 0)), second, first);
        };
    }
    "WAR-multiple-readers"_test = [] {
        auto d = base();
        const auto r0 = append(d, kernel({{0, state, 0, 16, Access::read}}));
        const auto r1 = append(d, kernel({{0, state, 8, 16, Access::read}}));
        const auto w = append(d, kernel({{0, state, 12, 4, Access::write}}));
        const auto p = take(compile(d, 0));
        dependency(p, r0, w);
        dependency(p, r1, w);
        d.nodes[r0].dependencies = {w};
        const auto reordered = take(compile(d, 0));
        dependency(reordered, w, r0);
        dependency(reordered, r1, w);
    };
    "read-read-no-false-cycle"_test = [] {
        auto d = base();
        const auto a = append(d, kernel({{0, input, 0, 16, Access::read}}));
        const auto b = append(d, kernel({{0, input, 0, 16, Access::read}}));
        d.nodes[a].dependencies = {b};
        const auto p = take(compile(d, 0));
        dependency(p, b, a);
    };
    "explicit-forward-dependency-and-determinism"_test = [] {
        auto d = base();
        const auto a = append(d, kernel());
        append(d, kernel());
        const auto b = append(d, kernel());
        d.nodes[a].dependencies = {b, b};
        const auto p = take(compile(d, 0));
        const auto again = take(compile(d, 0));
        dependency(p, b, a);
        expect(p.steps().size() == d.nodes.size()) << "Schedule has extra or omitted nodes" << fatal;
        for (NodeId id = 0; id < d.nodes.size(); ++id) {
            expect(position(p, id) == position(again, id)) << "Compilation is nondeterministic" << fatal;
        }
    };
    "explicit-cycle"_test = [] {
        auto d = base();
        const auto a = append(d, kernel());
        const auto b = append(d, kernel());
        d.nodes[a].dependencies = {b};
        d.nodes[b].dependencies = {a};
        rejects(std::move(d));
    };
    "self-and-missing-dependencies"_test = [] {
        auto d = base();
        d.nodes[0].dependencies = {0};
        rejects(d);
        d.nodes[0].dependencies = {123};
        rejects(std::move(d));
    };
}
/** @brief 初始化按完整范围检查；同一节点的写入不能满足该节点的首次读取。 */
void initialization() {
    "forward-producer-initializes-earlier-numbered-reader"_test = [] {
        auto d = base();
        const auto t = temporary(d, 32, 4);
        const auto reader = append(d, kernel({{0, t, 0, 32, Access::read}}));
        const auto producer = append(d, Copy{input, t, 0, 0, 32});
        d.nodes[reader].dependencies = {producer};
        const auto p = take(compile(d, 32));
        dependency(p, producer, reader);
        arena_contract(p);
        expect(*p.placements()[t].first_use == position(p, producer) &&
               *p.placements()[t].last_use == position(p, reader))
            << "Forward references used original node IDs instead of scheduled lifetime" << fatal;
        d.nodes[reader].dependencies.clear();
        rejects(std::move(d));
    };
    "external-initialized-and-immutable"_test = [] {
        auto d = base();
        d.resources.push_back({"weight", 32, 4, ResourceKind::weight});
        append(
            d,
            kernel(
                {{0, input, 0, 32, Access::read}, {1, state, 0, 32, Access::read_write}, {2, 3, 0, 32, Access::read}}));
        arena_contract(take(compile(d, 0)));
        for (auto id : {input, ResourceId{3}}) {
            auto bad = d;
            append(bad, kernel({{0, id, 0, 4, Access::write}}));
            rejects(std::move(bad));
        }
    };
    "temporary-first-read-and-read-write"_test = [] {
        for (auto access : {Access::read, Access::read_write}) {
            auto d = base();
            const auto t = temporary(d);
            append(d, kernel({{0, t, 0, 64, access}}));
            rejects(std::move(d));
        }
    };
    "output-first-read"_test = [] {
        auto d = base();
        d.nodes.clear();
        append(d, kernel({{0, output, 0, 32, Access::read}}));
        append(d, Fill{output, 0, 32, 0});
        rejects(std::move(d));
    };
    "fragmented-and-overlapping-initialization"_test = [] {
        auto d = base();
        const auto t = temporary(d, 32, 4);
        append(d, Fill{t, 16, 16, 0});
        append(d, Fill{t, 0, 20, 0});
        append(d, kernel({{0, t, 0, 32, Access::read}}));
        arena_contract(take(compile(d, 32)));
        std::get<Fill>(d.nodes[2].operation).bytes = 15;
        rejects(std::move(d)); // [15,16)的一字节空洞不可由累计写入长度掩盖。
    };
    "same-node-write-does-not-initialize-read"_test = [] {
        auto d = base();
        const auto t = temporary(d);
        append(d, kernel({{0, t, 0, 64, Access::write}, {1, t, 0, 64, Access::read}}));
        rejects(std::move(d));
    };
    "copy-initializes-only-destination-range"_test = [] {
        auto d = base();
        const auto t = temporary(d, 32, 4);
        const auto copy = append(d, Copy{input, t, 4, 8, 16});
        const auto read = append(d, kernel({{0, t, 8, 16, Access::read}}));
        const auto p = take(compile(d, 32));
        dependency(p, copy, read);
        std::get<Kernel>(d.nodes[read].operation).bindings[0].bytes = 17;
        rejects(std::move(d));
    };
    "copy-uninitialized-source"_test = [] {
        auto d = base();
        const auto t = temporary(d);
        append(d, Copy{t, output, 0, 0, 16});
        rejects(std::move(d));
    };
}
/** @brief 验证实际峰值、复用屏障、同节点生命周期和全部外部资源所有权。 */
void arenas() {
    "unaligned-size-budget-includes-padding"_test = [] {
        auto d = base();
        const auto a = temporary(d, 65, 64), b = temporary(d, 65, 64);
        append(d, Fill{a, 0, 65, 0});
        append(d, Fill{b, 0, 65, 0});
        append(d, kernel({{0, a, 0, 65, Access::read}, {1, b, 0, 65, Access::read}}));
        const auto p = take(compile(d, 512));
        arena_contract(p);
        expect(p.arena_bytes() >= 193) << "Alignment gaps disappeared from arena peak" << fatal;
        auto insufficient = compile(d, 130);
        expect(!insufficient && insufficient.error().code == ErrorCode::resource_limit)
            << "Sum of logical sizes incorrectly passed aligned arena budget" << fatal;
        arena_contract(take(compile(d, p.arena_bytes())));
        auto minus_one = compile(d, p.arena_bytes() - 1);
        expect(!minus_one && minus_one.error().code == ErrorCode::resource_limit)
            << "Peak minus one was accepted" << fatal;
    };
    "retired-address-reuse-needs-alias-barrier"_test = [] {
        auto d = base();
        const auto a = temporary(d), b = temporary(d);
        append(d, Fill{a, 0, 64, 0});
        const auto last_a = append(d, kernel({{0, a, 0, 64, Access::read}}));
        const auto first_b = append(d, Fill{b, 0, 64, 0});
        append(d, kernel({{0, b, 0, 64, Access::read}}));
        const auto p = take(compile(d, 64));
        arena_contract(p);
        expect(p.placements()[a].arena_offset == p.placements()[b].arena_offset && p.arena_bytes() == 64)
            << "Disjoint complete lifetimes did not reuse bounded storage" << fatal;
        expect(*p.placements()[a].last_use == position(p, last_a) &&
               *p.placements()[b].first_use == position(p, first_b))
            << "Lifetime uses wrong schedule indices" << fatal;
        expect(p.steps()[position(p, first_b)].barrier_before) << "Aliased resources lost visibility barrier" << fatal;
    };
    "retired-address-reuses-visible-prefix"_test = [] {
        auto d = base();
        const auto a = temporary(d), b = temporary(d);
        append(d, kernel({{0, a, 0, 64, Access::write}}));
        const auto last_a = append(d, kernel({{0, a, 0, 64, Access::read}}));
        const auto fence = append(d, kernel());
        d.nodes[fence].dependencies = {last_a};
        const auto first_b = append(d, kernel({{0, b, 0, 64, Access::write}}));
        const auto p = take(compile(d, 64));
        expect(p.placements()[a].arena_offset == p.placements()[b].arena_offset) << fatal;
        dependency(p, last_a, fence);
        expect(!p.steps()[position(p, first_b)].barrier_before) << "Visible retired access forced another barrier";
    };
    "independent-kernels-in-the-same-dependency-wave"_test = [] {
        auto d = base();
        d.group_independent_kernels = true;
        const auto a = temporary(d), b = temporary(d), c = temporary(d);
        const auto first = append(d, kernel({{0, a, 0, 64, Access::write}}));
        const auto second = append(d, kernel({{0, a, 0, 64, Access::read}, {1, b, 0, 64, Access::write}}));
        const auto last = append(d, kernel({{0, b, 0, 64, Access::read}}));
        const auto independent = append(d, kernel({{0, c, 0, 64, Access::write}}));
        const auto reader = append(d, kernel({{0, c, 0, 64, Access::read}}));
        const auto p = take(compile(d, 256));
        arena_contract(p);
        expect(position(p, first) < position(p, independent) &&
               position(p, independent) < position(p, second) &&
               position(p, second) < position(p, reader) &&
               position(p, reader) < position(p, last)) << fatal;
        dependency(p, first, second);
        dependency(p, second, last);
        expect(!p.steps()[position(p, independent)].barrier_before &&
               !p.steps()[position(p, reader)].barrier_before) << fatal;
    };
    "concurrent-split-scratch-respects-budget-without-reordering"_test = [] {
        auto d = base();
        const auto a = temporary(d), b = temporary(d);
        auto first = kernel({{0, a, 0, 64, Access::write}});
        auto second = kernel({{0, b, 0, 64, Access::write}});
        first.concurrent = second.concurrent = true;
        const auto left = append(d, first), right = append(d, second);
        for (const auto budget : {64u, 128u}) {
            const auto p = take(compile(d, budget));
            arena_contract(p);
            expect(position(p, left) < position(p, right)) << fatal;
            const bool reused = p.placements()[a].arena_offset == p.placements()[b].arena_offset;
            expect(reused == (budget == 64)) << fatal;
            expect(p.steps()[position(p, right)].barrier_before == reused) << fatal;
        }
    };
    "same-node-last-use-cannot-alias-new-output"_test = [] {
        auto d = base();
        const auto a = temporary(d), b = temporary(d);
        append(d, Fill{a, 0, 64, 0});
        const auto both = append(d, kernel({{0, a, 0, 64, Access::read}, {1, b, 0, 64, Access::write}}));
        append(d, kernel({{0, b, 0, 64, Access::read}}));
        const auto p = take(compile(d, 128));
        arena_contract(p);
        expect(*p.placements()[a].last_use == position(p, both) && *p.placements()[b].first_use == position(p, both))
            << "Shared node lifetime was truncated" << fatal;
        expect(!compile(d, 64)) << "Input storage was recycled during its consuming kernel" << fatal;
    };
    "last-of-multiple-consumers-keeps-storage-live"_test = [] {
        auto d = base();
        const auto a = temporary(d), b = temporary(d);
        append(d, Fill{a, 0, 64, 0});
        append(d, kernel({{0, a, 0, 64, Access::read}}));
        append(d, Fill{b, 0, 64, 0});
        append(d, kernel({{0, a, 0, 64, Access::read}, {1, b, 0, 64, Access::read}}));
        arena_contract(take(compile(d, 128)));
        expect(!compile(d, 64)) << "First reader incorrectly ended temporary lifetime" << fatal;
    };
    "external-output-state-and-unused-temporary-never-recycled"_test = [] {
        auto d = base();
        const auto unused = temporary(d, 4096, 256);
        append(d, kernel({{0, state, 0, 32, Access::read_write}}));
        d.observables.push_back(state);
        const auto p = take(compile(d, 0));
        arena_contract(p);
        expect(p.arena_bytes() == 0 && !p.placements()[unused].first_use && !p.placements()[unused].last_use)
            << "Unused temporary or external state consumed arena budget" << fatal;
    };
    "alignment-overflow-is-rejected"_test = [] {
        auto d = base();
        const auto a = temporary(d, std::numeric_limits<uint64_t>::max() - 15, 1);
        const auto b = temporary(d, 32, 64);
        append(d, Fill{a, 0, d.resources[a].bytes, 0});
        append(d, Fill{b, 0, 32, 0});
        append(d, kernel({{0, a, 0, 1, Access::read}, {1, b, 0, 32, Access::read}}));
        rejects(std::move(d));
    };
}
/** @brief 间接参数不是隐式主机常量；必须声明设备产生的完整12字节依赖。 */
void indirect_dispatch() {
    "GPU-produced-indirect-arguments"_test = [] {
        auto d = base();
        const auto args = temporary(d, 20, 4);
        const auto producer = append(d, Fill{args, 4, 12, 0});
        auto consumer = kernel({{0, input, 0, 4, Access::read}});
        consumer.indirect = Indirect{args, 4};
        const auto dispatch = append(d, consumer);
        const auto p = take(compile(d, 20));
        dependency(p, producer, dispatch);
        expect(*p.placements()[args].last_use == position(p, dispatch))
            << "Indirect read was omitted from lifetime" << fatal;
        d.nodes[producer].dependencies = {dispatch};
        rejects(std::move(d));
    };
    "indirect-uninitialized-last-word"_test = [] {
        auto d = base();
        const auto args = temporary(d, 12, 4);
        append(d, Fill{args, 0, 8, 0});
        auto k = kernel();
        k.indirect = Indirect{args, 0};
        append(d, k);
        rejects(std::move(d));
    };
    "indirect-alignment-and-bounds"_test = [] {
        for (auto offset : {uint64_t{1}, uint64_t{24}, std::numeric_limits<uint64_t>::max()}) {
            auto d = base();
            auto k = kernel();
            k.indirect = Indirect{input, offset};
            append(d, k);
            rejects(std::move(d));
        }
    };
}
/** @brief 检查计划身份、静态参数所有权及边界；不依赖编译器内部数据结构。 */
void identity_and_validation() {
    "all-Key-fields-participate"_test = [] {
        const auto original = base();
        for (unsigned field = 0; field < 7; ++field) {
            auto d = original;
            switch (field) {
            case 0:
                d.key.model_identity += "-B";
                break;
            case 1:
                d.key.math_profile += "-B";
                break;
            case 2:
                d.key.execution_profile += "-B";
                break;
            case 3:
                ++d.key.device_generation;
                break;
            case 4:
                ++d.key.weight_generation;
                break;
            case 5:
                ++d.key.capacity;
                break;
            case 6:
                d.key.output = OutputMode::selected;
                break;
            default:
                break;
            }
            const auto p = take(compile(d, 0));
            expect(p.key() == d.key && p.key() != original.key) << "Reuse key omitted an identity field" << fatal;
        }
        auto prefix = original;
        prefix.key.output = OutputMode::prefix;
        expect(take(compile(prefix, 0)).key().output == OutputMode::prefix) << "Prefix identity was rewritten" << fatal;
    };
    "plan-owns-description-and-constants"_test = [] {
        auto d = base();
        auto k = kernel({{0, input, 0, 4, Access::read}});
        k.constants = {{1, {std::byte{0x12}, std::byte{0x34}}}};
        const auto id = append(d, k);
        const auto p = take(compile(d, 0));
        std::get<Kernel>(d.nodes[id].operation).constants[0].bytes[0] = std::byte{0xff};
        d.resources[0].label = "changed";
        d.key.model_identity = "changed";
        d.nodes.clear();
        const auto& owned = std::get<Kernel>(p.description().nodes[id].operation);
        expect(owned.constants[0].bytes == std::vector<std::byte>{std::byte{0x12}, std::byte{0x34}} &&
               p.description().resources[0].label == "input" && p.key().model_identity == "synthetic-model-A")
            << "Plan borrowed mutable source storage" << fatal;
    };
    "observables-unique-written-external"_test = [] {
        auto d = base();
        d.observables.push_back(output);
        rejects(d);
        d.observables = {state}; // 有效初始state仍未被本轮写入。
        rejects(d);
        d.observables = {input};
        rejects(d);
        const auto t = temporary(d);
        append(d, Fill{t, 0, 64, 0});
        d.observables = {t};
        rejects(d);
        d.observables = {123};
        rejects(std::move(d));
    };
    "observable-output-requires-complete-initialization"_test = [] {
        auto d = base();
        std::get<Fill>(d.nodes[0].operation).bytes = 31;
        rejects(d);
        append(d, Fill{output, 31, 1, 0});
        arena_contract(take(compile(d, 0)));
    };
    "observable-state-allows-partial-update"_test = [] {
        auto d = base();
        const auto write = append(d, Fill{state, 8, 4, 0});
        d.observables = {state};
        const auto p = take(compile(d, 0));
        arena_contract(p);
        expect(!p.placements()[state].arena_offset && *p.placements()[state].first_use == position(p, write))
            << "Partial state update lost external ownership or was rejected as uninitialized output" << fatal;
    };
    "binding-nonzero-range-and-overflow"_test = [] {
        for (auto binding : {Binding{0, input, 0, 0, Access::read},
                             Binding{0, input, 32, 1, Access::read},
                             Binding{0, input, 1, 32, Access::read},
                             Binding{0, input, std::numeric_limits<uint64_t>::max(), 2, Access::read},
                             Binding{0, 99, 0, 4, Access::read}}) {
            auto d = base();
            append(d, kernel({binding}));
            rejects(std::move(d));
        }
    };
    "resource-alignment-boundaries"_test = [] {
        for (auto alignment : {uint64_t{0}, uint64_t{3}, uint64_t{2} * 1024 * 1024}) {
            auto d = base();
            d.resources[0].alignment = alignment;
            rejects(std::move(d));
        }
        auto d = base();
        d.resources[0].alignment = 1024 * 1024;
        take(compile(d, 0));
    };
    "threadgroup-product-not-just-dimensions"_test = [] {
        auto d = base();
        auto k = kernel();
        k.threads = {32, 32, 1};
        const auto id = append(d, k);
        take(compile(d, 0));
        std::get<Kernel>(d.nodes[id].operation).threads = {32, 32, 2};
        rejects(d);
        std::get<Kernel>(d.nodes[id].operation).threads = {0, 1, 1};
        rejects(std::move(d));
    };
    "binding-constant-slot-collision"_test = [] {
        auto d = base();
        auto k = kernel({{0, input, 0, 4, Access::read}});
        k.constants = {{0, {std::byte{1}}}};
        append(d, k);
        rejects(std::move(d));
    };
}
/** @brief 终态状态字必须有本轮完整定义，保持顺序、诊断及外部所有权。 */
void terminal_statuses() {
    "terminal-status-output-and-state-keep-order"_test = [] {
        auto d = base();
        append(d, Fill{state, 4, 4, 0});
        d.statuses = {{state, 4, "first stage"}, {output, 28, "last stage"}};
        const auto p = take(compile(d, 0));
        arena_contract(p);
        const auto& statuses = p.description().statuses;
        expect(statuses.size() == 2) << "Terminal checkpoint was lost" << fatal;
        expect(statuses[0].resource == state && statuses[0].offset == 4 && statuses[0].message == "first stage" &&
               statuses[1].resource == output && statuses[1].offset == 28 && statuses[1].message == "last stage")
            << "Compiler reordered or replaced terminal diagnostic identity" << fatal;
        d.statuses[0].message = "changed";
        d.statuses.clear();
        expect(statuses[0].message == "first stage") << "Plan borrowed caller-owned status diagnostics" << fatal;
    };
    "terminal-status-rejects-temporary-weight-input"_test = [] {
        for (auto kind : {ResourceKind::temporary, ResourceKind::weight, ResourceKind::input}) {
            auto d = base();
            const auto id = static_cast<ResourceId>(d.resources.size());
            d.resources.push_back({"invalid-status", 4, 4, kind});
            if (kind == ResourceKind::temporary) {
                append(d, Fill{id, 0, 4, 0});
            }
            d.statuses = {{id, 0, "invalid status ownership"}};
            rejects(std::move(d));
        }
    };
    "terminal-status-requires-aligned-complete-range"_test = [] {
        for (auto offset : {uint64_t{1}, uint64_t{32}, std::numeric_limits<uint64_t>::max()}) {
            auto d = base();
            d.statuses = {{output, offset, "bad status range"}};
            rejects(std::move(d));
        }
        auto d = base();
        d.statuses = {{123, 0, "missing status resource"}};
        rejects(std::move(d));
    };
    "terminal-status-requires-diagnostic"_test = [] {
        auto d = base();
        d.statuses = {{output, 0, ""}};
        rejects(std::move(d));
    };
    "terminal-status-unwritten-external-state-is-rejected"_test = [] {
        auto d = base();
        d.statuses = {{state, 0, "unwritten state"}};
        rejects(std::move(d));
    };
    "terminal-status-word-must-be-written-this-execution"_test = [] {
        auto d = base();
        append(d, Fill{state, 4, 4, 0});
        d.statuses = {{state, 0, "stale word outside this execution's writes"}};
        rejects(std::move(d));
    };
    "terminal-status-must-cover-all-four-initialized-bytes"_test = [] {
        auto d = base();
        const auto id = static_cast<ResourceId>(d.resources.size());
        d.resources.push_back({"partial-status", 4, 4, ResourceKind::output});
        append(d, Fill{id, 0, 3, 0});
        d.statuses = {{id, 0, "missing last status byte"}};
        rejects(d);
        append(d, Fill{id, 3, 1, 0});
        arena_contract(take(compile(d, 0)));
    };
    "terminal-status-partial-state-word-write-is-rejected"_test = [] {
        auto d = base();
        append(d, Fill{state, 0, 3, 0});
        d.statuses = {{state, 0, "stale high byte of status"}};
        rejects(std::move(d));
    };
}
/** @brief 直接零网格保留绑定生命周期，但不产生实际读取、写入、初始化或资源hazard。 */
void zero_grid() {
    "zero-grid-write-does-not-initialize-temporary"_test = [] {
        for (size_t axis = 0; axis < 3; ++axis) {
            auto d = base();
            const auto t = temporary(d, 32, 4);
            auto no_work = kernel({{0, t, 0, 32, Access::write}});
            no_work.groups[axis] = 0;
            append(d, no_work);
            append(d, kernel({{0, t, 0, 32, Access::read}}));
            rejects(std::move(d));
        }
    };
    "zero-grid-write-cannot-publish-uninitialized-output"_test = [] {
        auto d = base();
        d.nodes.clear();
        auto no_work = kernel({{0, output, 0, 32, Access::write}});
        no_work.groups = {0, 1, 1};
        append(d, no_work);
        rejects(std::move(d));
    };
    "zero-grid-write-is-not-current-state-or-status-update"_test = [] {
        auto d = base();
        auto no_work = kernel({{0, state, 0, 4, Access::read_write}});
        no_work.groups = {1, 0, 1};
        append(d, no_work);
        d.statuses = {{state, 0, "state word was not actually written"}};
        rejects(d);
        d.statuses.clear();
        d.observables = {state};
        rejects(std::move(d));
    };
    "zero-grid-uninitialized-bindings-retain-lifetime-without-access"_test = [] {
        auto d = base();
        const auto t = temporary(d, 32, 4);
        auto no_work = kernel({{0, t, 0, 32, Access::read}, {1, t, 0, 32, Access::write}});
        no_work.groups = {1, 1, 0};
        const auto id = append(d, no_work);
        const auto p = take(compile(d, 32));
        arena_contract(p);
        const auto& place = p.placements()[t];
        expect(place.first_use && place.last_use && place.arena_offset.has_value())
            << "Zero-grid binding lost its device resource lifetime" << fatal;
        expect(*place.first_use == position(p, id) && *place.last_use == position(p, id))
            << "Zero-grid binding lifetime has wrong scheduled endpoints" << fatal;
        expect(!p.steps()[position(p, id)].barrier_before)
            << "Zero-grid operation introduced a false resource dependency" << fatal;
    };
    "zero-grid-initialized-read-write-adds-no-RAW-WAW-hazard"_test = [] {
        for (auto access : {Access::read, Access::write, Access::read_write}) {
            auto d = base();
            const auto t = temporary(d, 32, 4);
            const auto producer = append(d, Fill{t, 0, 32, 0});
            auto no_work = kernel({{0, t, 0, 32, access}});
            no_work.groups = {0, 1, 1};
            const auto id = append(d, no_work);
            const auto p = take(compile(d, 32));
            arena_contract(p);
            expect(!p.steps()[position(p, id)].barrier_before)
                << "Initialized zero-grid binding was mistaken for an actual access" << fatal;
            expect(*p.placements()[t].first_use == position(p, producer) &&
                   *p.placements()[t].last_use == position(p, id))
                << "Removing actual access also removed the retained binding lifetime" << fatal;
        }
    };
    "zero-grid-read-adds-no-WAR-hazard"_test = [] {
        auto d = base();
        auto no_work = kernel({{0, state, 0, 4, Access::read}});
        no_work.groups = {1, 0, 1};
        const auto reader = append(d, no_work);
        const auto writer = append(d, Fill{state, 0, 4, 0});
        const auto p = take(compile(d, 0));
        expect(!p.steps()[position(p, reader)].barrier_before && !p.steps()[position(p, writer)].barrier_before)
            << "A zero-grid reader introduced a false write-after-read dependency" << fatal;
    };
    "zero-grid-bound-resources-cannot-alias-at-same-node"_test = [] {
        auto d = base();
        const auto a = temporary(d), b = temporary(d);
        append(d, Fill{a, 0, 64, 0});
        auto no_work = kernel({{0, a, 0, 64, Access::read}, {1, b, 0, 64, Access::write}});
        no_work.groups = {1, 1, 0};
        const auto both = append(d, no_work);
        const auto p = take(compile(d, 128));
        arena_contract(p);
        expect(*p.placements()[a].last_use == position(p, both) && *p.placements()[b].first_use == position(p, both))
            << "Zero dispatch incorrectly shortened retained bindings at a shared node" << fatal;
        expect(!compile(d, 64)) << "Zero-grid bindings reused storage during their shared lifetime" << fatal;
    };
    "indirect-dispatch-is-not-disabled-by-direct-zero-groups"_test = [] {
        auto d = base();
        const auto t = temporary(d, 32, 4);
        auto indirect = kernel({{0, t, 0, 32, Access::read}});
        indirect.groups = {0, 0, 0};
        indirect.indirect = Indirect{input, 0};
        const auto reader = append(d, indirect);
        rejects(d);
        const auto producer = append(d, Fill{t, 0, 32, 0});
        d.nodes[reader].dependencies = {producer};
        const auto p = take(compile(d, 32));
        dependency(p, producer, reader);
        arena_contract(p);
    };
    "zero-grid-still-validates-binding-range-and-immutable-kind"_test = [] {
        for (auto binding : {Binding{0, input, 0, 4, Access::write},
                             Binding{0, input, 0, 0, Access::read},
                             Binding{0, input, 32, 4, Access::read}}) {
            auto d = base();
            auto no_work = kernel({binding});
            no_work.groups = {0, 1, 1};
            append(d, no_work);
            rejects(std::move(d));
        }
    };
}
/** @brief 注册全部纯CPU计划合同，执行及失败统计由Boost.UT负责。 */
[[maybe_unused]]
suite<"graph plan CPU contracts"> graph_plan_suite = [] {
    hazards();
    initialization();
    arenas();
    indirect_dispatch();
    identity_and_validation();
    terminal_statuses();
    zero_grid();
};
} // namespace

/** @brief 执行已注册的Boost.UT合同。 @return 全部通过0，否则1。 */
int main() {
    return boost::ut::cfg<>.run() ? 1 : 0;
}
