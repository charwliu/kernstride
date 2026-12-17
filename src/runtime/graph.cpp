/**
 * @file
 * @brief 整图依赖、初始化覆盖和暂存生命周期编译；此模块不调用SDK或执行模型。
 */
#include <algorithm>
#include <concepts>
#include <functional>
#include <map>
#include <queue>
#include <ranges>
#include <type_traits>
#include <utility>

#include "kernstride/graph.hpp"

namespace engine::graph {
namespace {
    constexpr size_t graph_limit = 1u << 20; ///< 防止不受限的编号表与编译输入。

    /** @brief 一次真实逻辑访问，不包含CPU伪操作。 */
    struct Use {
        ResourceId resource; ///< 原资源编号。
        uint64_t begin;      ///< 区间起点。
        uint64_t end;        ///< 区间终点。
        bool read;           ///< 是否读取。
        bool write;          ///< 是否写入。
    };

    /** @brief 半开区间的最近写者及其后读者；局部覆盖不丢弃其余区间的生产者。 */
    struct Hazard {
        uint64_t end;                 ///< 本段不包含的右端点。
        std::optional<NodeId> writer; ///< 最近写者。
        std::vector<NodeId> readers;  ///< 该写者之后的全部未覆盖读者。
    };
    using HazardRanges = std::map<uint64_t, Hazard>; ///< 连续覆盖整个逻辑资源的分段表。

    /** @brief 在真实访问边界分段，保留两侧的写者及读者。
     * @param ranges 原分段表。 @param at 访问边界。 @return 边界段或末端哨兵。
     */
    HazardRanges::iterator split(HazardRanges& ranges, uint64_t at) {
        if (at == ranges.rbegin()->second.end) {
            return ranges.end();
        }
        const auto before = std::prev(ranges.upper_bound(at));
        if (before->first == at) {
            return before;
        }
        auto tail = before->second;
        before->second.end = at;
        return ranges.emplace(at, std::move(tail)).first;
    }

    /**
     * @brief 校验范围，使用减法避免加法溢出。
     * @param resources 原资源表。
     * @param id 原编号。
     * @param offset 偏移。
     * @param bytes 非零长度。 */
    void range(std::span<const Resource> resources, ResourceId id, uint64_t offset, uint64_t bytes) {
        require(id < resources.size() && bytes && offset <= resources[id].bytes &&
                    bytes <= resources[id].bytes - offset,
                ErrorCode::bounds,
                "Graph resource range");
    }

    /**
     * @brief 提取完整访问及检查静态派发合同。
     * @param node 原节点。
     * @param resources 原资源表。
     * @return 未丢失区间信息的读写表。 */
    std::vector<Use> uses(const Node& node, std::span<const Resource> resources) {
        std::vector<Use> result;
        bool executes = true;
        const auto add = [&](ResourceId id, uint64_t offset, uint64_t bytes, bool read, bool write) {
            range(resources, id, offset, bytes);
            require(!write || (resources[id].kind != ResourceKind::weight && resources[id].kind != ResourceKind::input),
                    ErrorCode::invalid_argument,
                    "Graph immutable resource write");
            result.push_back({id, offset, offset + bytes, read && executes, write && executes});
        };
        std::visit(
            [&](const auto& operation) {
                using T = std::remove_cvref_t<decltype(operation)>;
                if constexpr (std::same_as<T, Kernel>) {
                    require(!operation.function.empty(), ErrorCode::invalid_argument, "Graph kernel function");
                    executes = operation.indirect.has_value() ||
                               std::ranges::all_of(operation.groups, [](auto n) { return n != 0; });
                    uint64_t threads = 1;
                    for (auto n : operation.threads) {
                        require(n && n <= 1024, ErrorCode::invalid_argument, "Graph threadgroup dimension");
                        threads = checked_mul(threads, n);
                    }
                    require(threads <= 1024, ErrorCode::invalid_argument, "Graph threadgroup thread count");
                    std::array<bool, 31> slots{};
                    for (const auto& binding : operation.bindings) {
                        require(binding.index < slots.size() && !slots[binding.index],
                                ErrorCode::invalid_argument,
                                "Graph duplicate or invalid buffer slot");
                        slots[binding.index] = true;
                        require(std::to_underlying(binding.access) >= 0 && std::to_underlying(binding.access) <= 2,
                                ErrorCode::invalid_argument,
                                "Graph buffer access kind");
                        add(binding.resource,
                            binding.offset,
                            binding.bytes,
                            binding.access != Access::write,
                            binding.access != Access::read);
                    }
                    for (const auto& constant : operation.constants) {
                        require(constant.index < slots.size() && !slots[constant.index] && !constant.bytes.empty() &&
                                    constant.bytes.size() <= 4096,
                                ErrorCode::invalid_argument,
                                "Graph static constant slot/length");
                        slots[constant.index] = true;
                    }
                    if (operation.indirect) {
                        require(operation.indirect->offset % 4 == 0,
                                ErrorCode::invalid_argument,
                                "Graph indirect parameter alignment");
                        add(operation.indirect->resource, operation.indirect->offset, 12, true, false);
                    }
                } else if constexpr (std::same_as<T, Copy>) {
                    add(operation.source, operation.source_offset, operation.bytes, true, false);
                    add(operation.destination, operation.destination_offset, operation.bytes, false, true);
                    require(operation.source != operation.destination ||
                                operation.source_offset + operation.bytes <= operation.destination_offset ||
                                operation.destination_offset + operation.bytes <= operation.source_offset,
                            ErrorCode::invalid_argument,
                            "Graph overlapping self copy");
                } else {
                    add(operation.resource, operation.offset, operation.bytes, false, true);
                }
            },
            node.operation);
        return result;
    }

    /** @brief 资源初始化覆盖区间，不假定分散写入覆盖了中间空洞。 */
    using Coverage = std::vector<std::pair<uint64_t, uint64_t>>;

    /**
     * @brief 合并完整写入覆盖。
     * @param coverage 已覆盖区间。
     * @param begin 新起点。
     * @param end 新终点。 */
    void initialize(Coverage& coverage, uint64_t begin, uint64_t end) {
        coverage.emplace_back(begin, end);
        std::ranges::sort(coverage);
        size_t count = 0;
        for (auto [a, b] : coverage) {
            if (count && coverage[count - 1].second >= a) {
                coverage[count - 1].second = std::max(coverage[count - 1].second, b);
            } else {
                coverage[count++] = {a, b};
            }
        }
        coverage.resize(count);
    }
    /** @brief 可复用空洞及其前序GPU访问的可见性要求。 */
    struct Hole {
        uint64_t begin;           ///< 区间起点。
        uint64_t end;             ///< 区间终点。
        uint32_t required_prefix; ///< 必须可见的前缀长度，含上一次使用该区间的步骤。
    };
    /** @brief 合并相邻空洞并保守保留别名依赖。 @param holes 当前空洞。 */
    void coalesce(std::vector<Hole>& holes) {
        std::ranges::sort(holes, {}, &Hole::begin);
        size_t count = 0;
        for (auto hole : holes) {
            if (count && holes[count - 1].end == hole.begin) {
                holes[count - 1].end = hole.end;
                holes[count - 1].required_prefix = std::max(holes[count - 1].required_prefix, hole.required_prefix);
            } else {
                holes[count++] = hole;
            }
        }
        holes.resize(count);
    }
    /** @brief 按稳定编号进行拓扑排序；先尊重显式依赖，再建立资源先后。
     * @param dependencies 已检查且去重的前序表。 @return 无环的完整顺序。
     */
    std::vector<NodeId> schedule(const std::vector<std::vector<NodeId>>& dependencies) {
        const auto count = dependencies.size();
        std::vector<std::vector<NodeId>> successors(count);
        std::vector<size_t> degree(count);
        std::priority_queue<NodeId, std::vector<NodeId>, std::greater<>> ready;
        for (NodeId id = 0; id < count; ++id) {
            degree[id] = dependencies[id].size();
            if (!degree[id]) {
                ready.push(id);
            }
            for (auto predecessor : dependencies[id]) {
                successors[predecessor].push_back(id);
            }
        }
        std::vector<NodeId> result;
        result.reserve(count);
        while (!ready.empty()) {
            const auto id = ready.top();
            ready.pop();
            result.push_back(id);
            for (auto successor : successors[id]) {
                if (--degree[successor] == 0) {
                    ready.push(successor);
                }
            }
        }
        require(result.size() == count, ErrorCode::invalid_argument, "Graph dependency cycle");
        return result;
    }
} // namespace

Plan::Plan(Description description, std::vector<Placement> placements, std::vector<Step> steps, uint64_t bytes) :
    description_(std::move(description)), placements_(std::move(placements)), steps_(std::move(steps)),
    arena_bytes_(bytes) {
}
const Key& Plan::key() const noexcept {
    return description_.key;
}
const Description& Plan::description() const noexcept {
    return description_;
}
std::span<const Placement> Plan::placements() const noexcept {
    return placements_;
}
std::span<const Step> Plan::steps() const noexcept {
    return steps_;
}
uint64_t Plan::arena_bytes() const noexcept {
    return arena_bytes_;
}
Result<Plan> compile(Description description, uint64_t arena_budget) {
    return attempt([&] {
        const auto& key = description.key;
        require(!key.model_identity.empty() && !key.math_profile.empty() && !key.execution_profile.empty() &&
                    key.device_generation && key.weight_generation && key.capacity &&
                    std::to_underlying(key.output) >= 0 && std::to_underlying(key.output) <= 2,
                ErrorCode::invalid_argument,
                "Graph complete reuse identity");
        const auto n = description.nodes.size(), r = description.resources.size();
        require(n && n < graph_limit && r && r < graph_limit && !description.observables.empty(),
                ErrorCode::invalid_argument,
                "Graph bounded nonempty description");
        for (const auto& resource : description.resources) {
            require(!resource.label.empty() && resource.bytes && resource.alignment &&
                        resource.alignment <= graph_limit && (resource.alignment & (resource.alignment - 1)) == 0 &&
                        std::to_underlying(resource.kind) >= 0 && std::to_underlying(resource.kind) <= 4,
                    ErrorCode::invalid_argument,
                    "Graph resource identity/size/alignment/kind");
        }
        std::vector<std::vector<Use>> accesses(n);
        std::vector<std::vector<NodeId>> dependencies(n);
        for (NodeId id = 0; id < n; ++id) {
            dependencies[id] = description.nodes[id].dependencies;
            for (auto dep : dependencies[id]) {
                require(dep < n && dep != id, ErrorCode::invalid_argument, "Graph control dependency");
            }
            auto& deps = dependencies[id];
            std::ranges::sort(deps);
            deps.erase(std::unique(deps.begin(), deps.end()), deps.end());
        }
        const auto logical_order = schedule(dependencies);
        std::vector<HazardRanges> hazards(r);
        for (ResourceId id = 0; id < r; ++id) {
            hazards[id].emplace(0, Hazard{description.resources[id].bytes, {}, {}});
        }
        for (auto id : logical_order) {
            const auto& node = description.nodes[id];
            require(!node.label.empty(), ErrorCode::invalid_argument, "Graph node diagnostic identity");
            accesses[id] = uses(node, description.resources);
            auto& deps = dependencies[id];
            // 同节点先查询全部旧访问，再更新分段；重叠绑定不会产生自依赖。
            for (const auto& use : accesses[id]) {
                if ((!use.read && !use.write) || description.resources[use.resource].kind == ResourceKind::weight ||
                    description.resources[use.resource].kind == ResourceKind::input) {
                    continue;
                }
                const auto& ranges = hazards[use.resource];
                for (auto it = std::prev(ranges.upper_bound(use.begin)); it != ranges.end() && it->first < use.end;
                     ++it) {
                    if (it->second.writer) {
                        deps.push_back(*it->second.writer);
                    }
                    if (use.write) {
                        deps.insert(deps.end(), it->second.readers.begin(), it->second.readers.end());
                    }
                }
            }
            for (const auto& use : accesses[id]) {
                if ((!use.read && !use.write) || description.resources[use.resource].kind == ResourceKind::weight ||
                    description.resources[use.resource].kind == ResourceKind::input) {
                    continue;
                }
                auto& ranges = hazards[use.resource];
                const auto first = split(ranges, use.begin), last = split(ranges, use.end);
                if (use.write) {
                    ranges.erase(first, last);
                    ranges.emplace(use.begin, Hazard{use.end, id, {}});
                } else {
                    for (auto it = first; it != last; ++it) {
                        auto& readers = it->second.readers;
                        if (readers.empty() || readers.back() != id) {
                            readers.push_back(id);
                        }
                    }
                }
            }
            std::ranges::sort(deps);
            deps.erase(std::unique(deps.begin(), deps.end()), deps.end());
        }
        std::vector<Step> steps;
        std::vector<uint32_t> positions(n);
        auto order = schedule(dependencies);
        if (description.group_independent_kernels) {
            std::vector<uint32_t> depth(n);
            for (auto id : order) {
                for (auto parent : dependencies[id]) {
                    depth[id] = std::max(depth[id], depth[parent] + 1);
                }
            }
            std::ranges::stable_sort(order, {}, [&](NodeId id) { return depth[id]; });
        }
        for (auto id : order) {
            positions[id] = static_cast<uint32_t>(steps.size());
            steps.push_back({id, false});
        }
        std::vector<Placement> placements(r);
        std::vector<Coverage> initialized(r);
        std::vector<Coverage> written_ranges(r);
        std::vector<bool> written(r);
        for (ResourceId id = 0; id < r; ++id) {
            const auto kind = description.resources[id].kind;
            if (kind == ResourceKind::weight || kind == ResourceKind::state || kind == ResourceKind::input) {
                initialized[id].emplace_back(0, description.resources[id].bytes);
            }
        }
        for (uint32_t index = 0; index < steps.size(); ++index) {
            const auto& node_uses = accesses[steps[index].node];
            for (const auto& use : node_uses) {
                auto& placement = placements[use.resource];
                if (!placement.first_use) {
                    placement.first_use = index;
                }
                placement.last_use = index;
                if (use.read) {
                    require(std::ranges::any_of(
                                initialized[use.resource],
                                [&](auto covered) { return covered.first <= use.begin && covered.second >= use.end; }),
                            ErrorCode::invalid_argument,
                            "Graph read without preceding complete initialization");
                }
            }
            for (const auto& use : node_uses) {
                if (use.write) {
                    initialize(initialized[use.resource], use.begin, use.end);
                    initialize(written_ranges[use.resource], use.begin, use.end);
                    written[use.resource] = true;
                }
            }
        }
        std::vector<bool> observable(r);
        for (auto id : description.observables) {
            require(id < r && !observable[id] && written[id] &&
                        (description.resources[id].kind == ResourceKind::output ||
                         description.resources[id].kind == ResourceKind::state),
                    ErrorCode::invalid_argument,
                    "Graph observable must be unique written output or state");
            observable[id] = true;
            if (description.resources[id].kind == ResourceKind::output) {
                require(std::ranges::any_of(initialized[id],
                                            [&](auto covered) {
                                                return covered.first == 0 &&
                                                       covered.second == description.resources[id].bytes;
                                            }),
                        ErrorCode::invalid_argument,
                        "Graph observable output must be completely initialized");
            }
        }
        for (const auto& status : description.statuses) {
            range(description.resources, status.resource, status.offset, 4);
            const auto kind = description.resources[status.resource].kind;
            require(status.offset % 4 == 0 && !status.message.empty() && written[status.resource] &&
                        (kind == ResourceKind::state || kind == ResourceKind::output) &&
                        std::ranges::any_of(written_ranges[status.resource],
                                            [&](auto covered) {
                                                return covered.first <= status.offset &&
                                                       covered.second >= status.offset + 4;
                                            }),
                    ErrorCode::invalid_argument,
                    "Graph terminal status must be initialized non-reusable aligned state/output");
            for (const auto& failure : status.indexed_failures) {
                range(description.resources, failure.resource, failure.offset, 4);
                const auto resource_kind = description.resources[failure.resource].kind;
                require(failure.offset % 4 == 0 && !failure.message.empty() &&
                            (resource_kind == ResourceKind::state || resource_kind == ResourceKind::output) &&
                            (failure.input_required == 0 ||
                             ((failure.input_required & failure.input_allowed) == failure.input_required &&
                              !failure.input_message.empty())) &&
                            std::ranges::any_of(written_ranges[failure.resource],
                                                [&](auto covered) {
                                                    return covered.first <= failure.offset &&
                                                           covered.second >= failure.offset + 4;
                                                }),
                        ErrorCode::invalid_argument,
                        "Graph indexed failure policy/range/initialization");
            }
        }
        std::vector<std::vector<ResourceId>> starts(n);
        for (ResourceId id = 0; id < r; ++id) {
            if (description.resources[id].kind == ResourceKind::temporary && placements[id].first_use) {
                starts[*placements[id].first_use].push_back(id);
            }
        }
        using Active = std::pair<uint32_t, ResourceId>; ///< 最后使用序号及资源编号。
        std::priority_queue<Active, std::vector<Active>, std::greater<>> active;
        std::vector<Hole> holes;
        std::vector<uint32_t> arena_required_prefix(n);
        uint64_t arena_bytes = 0;
        uint32_t reuse_visible = 0;
        for (uint32_t index = 0; index < n; ++index) {
            const auto& step = steps[index];
            const bool kernel = std::holds_alternative<Kernel>(description.nodes[step.node].operation);
            // Explicit concurrent segments keep graph order but need the same
            // protection against premature scratch reuse as grouped kernels.
            const bool parallel = description.group_independent_kernels ||
                                  (kernel && std::get<Kernel>(description.nodes[step.node].operation).concurrent);
            const bool next_wave =
                parallel && (!kernel || std::ranges::any_of(dependencies[step.node], [&](NodeId dependency) {
                    return positions[dependency] >= reuse_visible;
                }));
            const auto ready_prefix = next_wave ? index : reuse_visible;
            while (!active.empty() && active.top().first < index) {
                const auto [last_use, id] = active.top();
                active.pop();
                const auto offset = *placements[id].arena_offset;
                holes.push_back({offset, offset + description.resources[id].bytes, last_use + 1});
            }
            coalesce(holes);
            for (auto id : starts[index]) {
                const auto& resource = description.resources[id];
                auto placed = false;
                const auto tail = align_up(arena_bytes, resource.alignment);
                const auto reuse_limit = parallel && tail <= arena_budget && resource.bytes <= arena_budget - tail
                                             ? ready_prefix
                                             : UINT32_MAX;
                for (size_t h = 0; h < holes.size(); ++h) {
                    const auto hole = holes[h];
                    const auto offset = align_up(hole.begin, resource.alignment);
                    if (hole.required_prefix > reuse_limit || offset > hole.end || resource.bytes > hole.end - offset) {
                        continue;
                    }
                    placements[id].arena_offset = offset;
                    arena_required_prefix[index] = std::max(arena_required_prefix[index], hole.required_prefix);
                    holes.erase(holes.begin() + static_cast<std::vector<Hole>::difference_type>(h));
                    if (hole.begin < offset) {
                        holes.push_back({hole.begin, offset, hole.required_prefix});
                    }
                    if (offset + resource.bytes < hole.end) {
                        holes.push_back({offset + resource.bytes, hole.end, hole.required_prefix});
                    }
                    placed = true;
                    break;
                }
                if (!placed) {
                    const auto offset = tail;
                    const auto end = checked_add(offset, resource.bytes);
                    require(end <= arena_budget, ErrorCode::resource_limit, "Graph temporary arena budget");
                    if (offset > arena_bytes) {
                        holes.push_back({arena_bytes, offset, 0});
                    }
                    placements[id].arena_offset = offset;
                    arena_bytes = end;
                }
                active.emplace(*placements[id].last_use, id);
            }
            if (!kernel) {
                reuse_visible = 0;
            } else if (next_wave || arena_required_prefix[index] > reuse_visible) {
                reuse_visible = index;
            }
        }
        // 同一已可见前缀覆盖逻辑依赖及arena地址复用。
        uint32_t visible = 0;
        for (uint32_t index = 0; index < n; ++index) {
            auto& step = steps[index];
            step.barrier_before = arena_required_prefix[index] > visible;
            if (!std::holds_alternative<Kernel>(description.nodes[step.node].operation)) {
                step.barrier_before |= !dependencies[step.node].empty();
                visible = 0; // 不跨Copy/Fill编码边界借用compute屏障证明。
                continue;
            }
            step.barrier_before |= std::ranges::any_of(
                dependencies[step.node], [&](auto dependency) { return positions[dependency] >= visible; });
            if (step.barrier_before) {
                visible = index;
            }
        }
        return Plan(std::move(description), std::move(placements), std::move(steps), arena_bytes);
    });
}
} // namespace engine::graph
