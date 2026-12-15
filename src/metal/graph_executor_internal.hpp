#pragma once

/**
 * @file
 * @brief 整图PSO／静态参数／arena预编译与单命令执行，由matvec.cpp末尾包含。
 */
#include "tensor_dispatch_plan.hpp"
#include <map>
#include <set>
#include <unistd.h>
#if defined(KS_TEST_GRAPH_STAGE_OBSERVER)
#include "../../tests/metal/graph_stage_observer.hpp"
#include <chrono>
#endif

namespace engine::gpu {
/** @brief 强拥有资源租约；复制句柄不增加逻辑费用。 */
struct MetalGraphBuffer::Impl {
    std::shared_ptr<detail::MetalContext> context; ///< 原设备上下文。
    NS::SharedPtr<MTL::Buffer> buffer;             ///< 唯一原SDK资源。
    std::shared_ptr<const MappedFile> mapping;     ///< NoCopy缓冲存活期间保持只读文件映射。
    std::shared_ptr<Impl> backing;                 ///< 只读范围保持原输出的拥有者和预算租约。
    uint64_t origin = 0;                           ///< 张量相对页对齐SDK缓冲的偏移。
    uint64_t logical_bytes = 0;                    ///< 对外暴露的张量区间，不含页填充。
    uint64_t shared_charge = 0;
    uint64_t charge = 0;                           ///< 最后拥有者归还的费用。
    graph::ResourceKind kind = graph::ResourceKind::temporary; ///< 原不可变资源标签。
    /** @brief 完成同步执行后释放持久资源，不归入逐算子空闲池。 */
    ~Impl() {
        auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        buffer.reset();
        if (shared_charge) {
            runtime::memory.mapped_experts -= shared_charge;
        }
        if (context) {
            context->resident -= charge;
        }
    }
};
/** @brief 已编译命令只含SDK引用和数值，不在运行时查名称或规划缓冲。 */
struct MetalGraph::Impl {
    /** @brief 一个已验证的实际绑定。 */
    using Binding=detail::Binding;
    using DirectBindings=detail::DirectBindings;
    /** @brief 已编译kernel，不借用调用者数据。 */
    struct Kernel {
        MTL::ComputePipelineState* pipeline = nullptr; ///< 图内去重的PSO。
        std::vector<Binding> bindings;                 ///< 编译时完成全部绑定寻址。
        DirectBindings::Range direct_full, direct_delta;
        bool concurrent = false;
        bool pipeline_changed = true;    ///< 与前一计算指令的PSO是否不同。
        MTL::Size groups;                ///< 线程组网格。
        MTL::Size threads;               ///< 组内线程形状。
        MTL::Buffer* indirect = nullptr; ///< 可选设备参数。
        uint64_t indirect_offset = 0;    ///< 已验证参数地址。
    };
    /** @brief 设备拷贝的完整原地址。 */
    struct Copy {
        MTL::Buffer* source = nullptr;      ///< 源拥有者由图保持。
        MTL::Buffer* destination = nullptr; ///< 目的拥有者由图保持。
        uint64_t source_offset = 0;         ///< 源偏移。
        uint64_t destination_offset = 0;    ///< 目的偏移。
        uint64_t bytes = 0;                 ///< 拷贝长度。
    };
    /** @brief 设备初始化的完整原地址。 */
    struct Fill {
        MTL::Buffer* buffer = nullptr; ///< 原目的资源。
        uint64_t offset = 0;           ///< 目的偏移。
        uint64_t bytes = 0;            ///< 初始化长度。
        uint8_t value = 0;             ///< 原字节。
    };
    /** @brief 不含主机回调的编译指令。 */
    struct Instruction {
        std::variant<Kernel, Copy, Fill> operation; ///< 完整设备操作。
        bool barrier_before = false;                ///< 图依赖或临时地址复用屏障。
    };
    std::shared_ptr<detail::MetalContext> context; ///< 图代际和共同预算。
    graph::Plan plan;                              ///< 不可变逻辑图。
    std::vector<MetalGraphBuffer> resources;       ///< 外部资源的共享预算租约。
    MetalGraphBuffer shared_workspace;             ///< 显式串行复用arena的预算租约，最后拥有者才归还。
    NS::SharedPtr<MTL::Buffer> arena;              ///< 唯一临时区。
    NS::SharedPtr<MTL::Buffer> parameters;         ///< 静态参数区。
    std::vector<NS::SharedPtr<MTL::ComputePipelineState>> pipelines; ///< 原函数去重后的PSO。
    std::vector<Instruction> instructions;                           ///< 执行时直接遍历的命令。
    struct HandoffPoint {
        size_t consumer;
        std::function<std::future<void>()> start;
    };
    std::map<size_t, HandoffPoint> handoffs;
    DirectBindings direct_bindings;
    std::weak_ptr<Impl> checked_parent;
    std::optional<std::pair<graph::NodeId, size_t>> submission_prefix; ///< 冷解析的逻辑前缀末指令。
    std::vector<const MTL::Buffer*> residency_allocations;
    bool residency_registered = false;
    uint64_t charge = 0; ///< arena 和参数费用。
    /** @brief 在稳定地址构造逻辑计划。 @param state 原上下文。 @param description 已编译图。 */
    Impl(std::shared_ptr<detail::MetalContext> state, graph::Plan description) :
        context(std::move(state)), plan(std::move(description)) {
    }
    template<class Visit>
    void for_each_write(Visit visit) const {
        const auto mark = [&](graph::ResourceId id) { visit(binding(id, 0).buffer); };
        const auto& desc = plan.description();
        for (const auto& node : desc.nodes) {
            if (auto* op = std::get_if<graph::Kernel>(&node.operation)) {
                for (const auto& b : op->bindings)
                    if (b.access != graph::Access::read) mark(b.resource);
            } else if (auto* copy = std::get_if<graph::Copy>(&node.operation)) {
                mark(copy->destination);
            } else {
                mark(std::get<graph::Fill>(node.operation).resource);
            }
        }
    }

    void retain_residency() {
        if (!context->graph_residency) return;
        std::set<const MTL::Buffer*> unique;
        for (const auto& resource : resources)
            if (resource.impl_) unique.insert(resource.impl_->buffer.get());
        if (arena) unique.insert(arena.get());
        if (parameters) unique.insert(parameters.get());
        residency_allocations.assign(unique.begin(), unique.end());
        context->graph_residency->retain(residency_allocations);
        residency_registered = true;
    }
    void prepare_direct_bindings() {
        MTL::ComputePipelineState* previous_pipeline = nullptr;
        std::map<uint32_t, Binding> slots;
        std::vector<Binding> changed, snapshot;
        for (auto& instruction : instructions) {
            if (auto* kernel = std::get_if<Kernel>(&instruction.operation)) {
                kernel->pipeline_changed = kernel->pipeline != previous_pipeline;
                previous_pipeline = kernel->pipeline;
                changed.clear();
                for (const auto& binding : kernel->bindings) {
                    auto [it, inserted] = slots.try_emplace(binding.index, binding);
                    if (inserted || it->second.buffer != binding.buffer || it->second.offset != binding.offset) {
                        changed.push_back(binding);
                        it->second = binding;
                    }
                }
                std::ranges::sort(changed, {}, &Binding::index);
                kernel->direct_delta = direct_bindings.append(changed);
                // A new encoder must restore inherited slots, including those unused by its first dispatch.
                snapshot.clear();
                for (const auto& [index, binding] : slots) {
                    (void)index;
                    snapshot.push_back(binding);
                }
                kernel->direct_full = direct_bindings.append(snapshot);
            } else {
                slots.clear();
                previous_pipeline = nullptr;
            }
        }
    }

    /** @brief 原命令均已同步终态，先释放资源再归还唯一费用。 */
    ~Impl() {
        auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        if (residency_registered) context->graph_residency->release(residency_allocations);
        instructions.clear();
        pipelines.clear();
        arena.reset();
        shared_workspace = {};
        parameters.reset();
        resources.clear();
        context->resident -= charge;
    }
    /** @brief 在编译时解析完整资源地址，不允许执行时重绑旧资源代际。
     * @param resource 逻辑编号。 @param offset 已检查相对偏移。 @param index MSL槽。
     * @return 原资源及arena绝对偏移。 */
    Binding binding(graph::ResourceId resource, uint64_t offset, uint32_t index = 0) const {
        const auto placed = plan.placements()[resource].arena_offset;
        return {placed ? arena.get() : resources[resource].impl_->buffer.get(),
                (placed ? *placed : resources[resource].impl_->origin) + offset,
                index};
    }
};
void MetalGraph::route_handoff(size_t step, graph::ResourceId routes, std::array<graph::ResourceId, 3> planes,
                               graph::ResourceId mask, graph::ResourceId pending, Handoff load) {
    const auto& resources = impl_->plan.description().resources;
    const auto span = [&](auto id, graph::ResourceKind kind) {
        require(id < resources.size() && resources[id].kind == kind && impl_->plan.placements()[id].first_use,
                ErrorCode::invalid_argument,
                "Host handoff resource");
        auto binding = impl_->binding(id, 0);
        auto* ptr = static_cast<std::byte*>(binding.buffer->contents());
        require(ptr && binding.offset + resources[id].bytes <= binding.buffer->length(),
                ErrorCode::bounds,
                "Host handoff storage");
        return std::span(ptr + binding.offset, resources[id].bytes);
    };
    auto ids = span(routes, graph::ResourceKind::temporary);
    auto missing = span(mask, graph::ResourceKind::state);
    std::array<std::span<std::byte>, 3> outputs;
    for (unsigned i = 0; i < 3; ++i) {
        outputs[i] = span(planes[i], graph::ResourceKind::state);
    }
    require(ids.size() % 4 == 0 && step < impl_->instructions.size(), ErrorCode::bounds, "Host route extent");
    const auto& plan = impl_->plan;
    auto first = step + 1;
    for (; first < plan.steps().size(); ++first) {
        const auto& op = plan.description().nodes[plan.steps()[first].node].operation;
        const auto* kernel = std::get_if<graph::Kernel>(&op);
        if (kernel && kernel->indirect && kernel->indirect->resource == pending) {
            break;
        }
    }
    require(first < plan.steps().size(), ErrorCode::bounds, "No routed consumer");
    impl_->handoffs.emplace(
        step,
        Impl::HandoffPoint{first, [ids, outputs, missing, load = std::move(load)] {
                               return load({reinterpret_cast<uint32_t*>(ids.data()), ids.size() / 4}, outputs, missing);
                           }});
}
MetalGraphBuffer::MetalGraphBuffer(std::shared_ptr<Impl> impl) : impl_(std::move(impl)) {
}
uint64_t MetalGraphBuffer::bytes() const noexcept {
    return impl_ ? impl_->logical_bytes : 0;
}
graph::ResourceKind MetalGraphBuffer::kind() const noexcept {
    return impl_ ? impl_->kind : graph::ResourceKind::temporary;
}

/** @brief Owns the complete graph lease across every submitted command. */
struct MetalGraphTicket::Impl {
    std::shared_ptr<MetalGraph::Impl> graph;
    std::vector<NS::SharedPtr<MTL::CommandBuffer>> commands;
    NS::SharedPtr<MTL::Fence> fence;
    std::vector<MetalGraphRead> outputs;
    std::vector<std::vector<std::byte>> result;
    struct ExpertWindow {
        size_t command;
        uint64_t start, end;
    };
    std::vector<ExpertWindow> windows;
    size_t committed = 0;
    bool continuation = false, has_successor = false;
    bool lease = false, finished = false, safe_input_rejection = false;
    enum class Settlement : uint8_t { pending, cancelled, accepted };
    std::atomic<Settlement> settlement{Settlement::pending};
#if defined(KS_TEST_GRAPH_STAGE_OBSERVER)
    test::graph_stages::Observer* observer = nullptr;
    test::graph_stages::EncodingStats stats{};
#endif

    void drain() noexcept {
        for (size_t i = 0; i < commands.size(); ++i) {
            if (i < committed || commands[i]->status() >= MTL::CommandBufferStatusCommitted)
                commands[i]->waitUntilCompleted();
        }
    }
    ~Impl() {
        if (!lease || finished) return;
        auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        drain();
        // An abandoned submitted graph may already have changed GPU state.
        // Its caller has not applied that state, so it must not reuse it.
        if (committed || std::ranges::any_of(commands, [](const auto& c) {
                return c->status() >= MTL::CommandBufferStatusCommitted;
            })) {
            graph->context->failed = true;
            graph->context->clear_workspace_cache();
        }
        --graph->context->graph_in_flight;
    }

    void finish() {
        require(has_successor || graph->context->graph_in_flight == 1, ErrorCode::invalid_argument,
                "Wait for the predecessor before its continuation");
        require(lease && !finished && !commands.empty() && committed == commands.size(),
                ErrorCode::invalid_argument, "Graph ticket terminal state");
        auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        struct Terminal {
            Impl& owner;
            bool success = false;
            ~Terminal() {
                if (!success && !owner.safe_input_rejection) {
                    owner.graph->context->failed = true;
                    owner.graph->context->clear_workspace_cache();
                }
                --owner.graph->context->graph_in_flight;
                owner.finished = true;
            }
        } terminal{*this};
#if defined(KS_TEST_GRAPH_STAGE_OBSERVER)
        // Attribute the tail to its consuming round without retaining an old observer.
        if (continuation) observer = test::graph_stages::active;
        const auto wait_started = std::chrono::steady_clock::now();
#endif
        drain();
#if defined(KS_TEST_GRAPH_STAGE_OBSERVER)
        // Capture failed commands too, before validation can throw. Never dereference a stale observer.
        stats.cpu_wait_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - wait_started).count();
        if (observer && test::graph_stages::active == observer) {
            observer->encoding_stats(stats);
            for (const auto& command : commands) observer->terminal(command.get());
        }
#endif
        for (const auto& command : commands)
            require_completed_command(command.get(), "Metal complete graph ticket");
        if (!windows.empty()) {
            uint64_t gpu = 0, overlap = 0, unavailable = 0;
            for (const auto& window : windows) {
                const auto& cmd = commands.at(window.command);
                const double start = cmd->GPUStartTime(), end = cmd->GPUEndTime();
                if (!(start > 0 && end >= start)) {
                    ++unavailable;
                    continue;
                }
                const auto a = uint64_t(start * 1e9), b = uint64_t(end * 1e9);
                gpu += b - a;
                auto first = std::max(a, window.start), last = std::min(b, window.end);
                if (last > first) {
                    overlap += last - first;
                }
            }
            auto& m = runtime::memory;
            runtime::WorkerMemory::Lease lock(m, 0);
            auto& stats = m.data->experts[m.slot];
            stats.gpu_ns += gpu;
            stats.overlap_ns += overlap;
            stats.gpu_unavailable += unavailable;
        }
        require(!graph->context->failed, ErrorCode::invalid_argument,
                "Graph context invalidated before ticket completion");
        require(settlement.load(std::memory_order_relaxed) != Settlement::cancelled, ErrorCode::invalid_argument,
                "Graph ticket cancelled; recreate the context before reuse");
#if defined(KS_TEST_GRAPH_STAGE_OBSERVER)
        require(!observer || test::graph_stages::active == observer, ErrorCode::invalid_argument,
                "Graph observer must outlive its ticket wait");
#endif
        for (const auto& status : graph->plan.description().statuses) {
            uint32_t value = 0;
            const auto* bytes = static_cast<const std::byte*>(graph->resources[status.resource].impl_->buffer->contents());
            std::memcpy(&value, bytes + status.offset, sizeof(value));
            if (!value) continue;
            if (value <= status.indexed_failures.size()) {
                const auto& failure = status.indexed_failures[value - 1];
                uint32_t flags = 0;
                const auto* original = static_cast<const std::byte*>(graph->resources[failure.resource].impl_->buffer->contents());
                std::memcpy(&flags, original + failure.offset, sizeof(flags));
                if (failure.input_required && (flags & failure.input_required) == failure.input_required &&
                    !(flags & ~failure.input_allowed)) {
                    safe_input_rejection = true;
                    fail(failure.input_code, failure.input_message);
                }
                fail(ErrorCode::numerical, failure.message);
            }
            fail(ErrorCode::numerical, std::format("{}: status={}", status.message, value));
        }
        auto pending = Settlement::pending;
        require(settlement.compare_exchange_strong(pending, Settlement::accepted, std::memory_order_relaxed),
                ErrorCode::invalid_argument, "Graph ticket cancelled; recreate the context before reuse");
#if defined(KS_TEST_GRAPH_STAGE_OBSERVER)
        if (observer && !continuation) observer->accepted();
#endif
        for (size_t i = 0; i < outputs.size(); ++i) {
            const auto& output = outputs[i];
            const auto* source = static_cast<const std::byte*>(graph->resources[output.resource].impl_->buffer->contents());
            std::memcpy(result[i].data(), source + output.offset, output.bytes);
        }
        terminal.success = true;
    }
};

MetalGraphTicket::MetalGraphTicket(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
MetalGraphTicket::MetalGraphTicket(MetalGraphTicket&&) noexcept = default;
MetalGraphTicket& MetalGraphTicket::operator=(MetalGraphTicket&&) noexcept = default;
MetalGraphTicket::~MetalGraphTicket() = default;
bool MetalGraphTicket::ready() const noexcept {
    return impl_ && !impl_->commands.empty() &&
        impl_->commands.back()->status() >= MTL::CommandBufferStatusCompleted;
}
void MetalGraphTicket::cancel() noexcept {
    if (impl_) {
        auto pending = Impl::Settlement::pending;
        impl_->settlement.compare_exchange_strong(pending, Impl::Settlement::cancelled,
                                                  std::memory_order_relaxed);
    }
}
Result<std::vector<std::vector<std::byte>>> MetalGraphTicket::wait() {
    return attempt([&] {
        require(impl_ && !impl_->finished, ErrorCode::invalid_argument, "Graph ticket already consumed or moved");
        impl_->finish();
        return std::move(impl_->result);
    });
}

MetalGraph::MetalGraph(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {
}
MetalGraph::MetalGraph(MetalGraph&& other) noexcept = default;
MetalGraph& MetalGraph::operator=(MetalGraph&& other) noexcept = default;
MetalGraph::~MetalGraph() = default;
const graph::Plan& MetalGraph::plan() const {
    require(static_cast<bool>(impl_), ErrorCode::invalid_argument, "Moved graph plan");
    return impl_->plan;
}

uint64_t MetalMatvec::graph_device_generation() const noexcept {
    return impl_ ? impl_->graph_device_generation : 0;
}

// ReSharper disable once CppMemberFunctionMayBeConst
Result<MetalGraphBuffer>
MetalMatvec::create_graph_buffer(graph::ResourceKind kind, uint64_t bytes, std::span<const std::byte> initial) {
    return attempt([&] {
        require(impl_ && !impl_->failed && std::to_underlying(kind) >= 0 && std::to_underlying(kind) < 4 && bytes &&
                    (initial.empty() || initial.size() == bytes),
                ErrorCode::invalid_argument,
                "Graph external resource creation contract");
        require(bytes <= impl_->budget - impl_->resident, ErrorCode::resource_limit, "Graph external resource budget");
        const auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        require(static_cast<bool>(pool), ErrorCode::resource_limit, "Graph resource autorelease pool");
        auto resource = std::make_shared<MetalGraphBuffer::Impl>();
        resource->context = impl_;
        resource->kind = kind;
        resource->buffer = buffer(*impl_, bytes, false);
        if (initial.empty()) {
            std::memset(resource->buffer->contents(), 0, bytes);
        } else {
            std::memcpy(resource->buffer->contents(), initial.data(), bytes);
        }
        impl_->resident += bytes;
        resource->charge = bytes;
        resource->logical_bytes = bytes;
        return MetalGraphBuffer(std::move(resource));
    });
}

Result<MetalGraphBuffer> MetalMatvec::mapped_expert_buffer(uint64_t offset, uint64_t bytes) {
    return attempt([&] {
        auto& m = runtime::memory;
        auto* base = m.expert_base();
        require(impl_ && !impl_->failed && offset <= m.data->expert_size && bytes <= m.data->expert_size - offset &&
                    bytes && offset % getpagesize() == 0 && bytes % getpagesize() == 0,
                ErrorCode::bounds,
                "Expert mapping");
        auto resource = std::make_shared<MetalGraphBuffer::Impl>();
        resource->context = impl_;
        resource->kind = graph::ResourceKind::state;
        resource->logical_bytes = bytes;
        runtime::WorkerMemory::Lease ledger(m, 0);
        auto before = impl_->device->currentAllocatedSize();
        resource->buffer =
            NS::TransferPtr(impl_->device->newBuffer(base + offset, bytes, MTL::ResourceStorageModeShared, nullptr));
        require(bool(resource->buffer), ErrorCode::resource_limit, "Metal shared expert mapping");
        auto after = impl_->device->currentAllocatedSize();
        resource->shared_charge = after > before ? std::min<uint64_t>(bytes, after - before) : 0;
        m.mapped_experts += resource->shared_charge;
        return MetalGraphBuffer(std::move(resource));
    });
}

Result<MetalGraphBuffer> MetalMatvec::create_graph_mapped_weight(const Tensor& tensor) {
    return attempt([&] {
        require(impl_ && !impl_->failed && tensor.owner && tensor.bytes,
                ErrorCode::invalid_argument,
                "Graph mapped weight requires live owned tensor");
        require(
            impl_->device->hasUnifiedMemory(), ErrorCode::unsupported, "Graph mapped weight requires unified memory");
        const auto data = tensor.data();
        const auto page = static_cast<uint64_t>(getpagesize());
        const auto origin = tensor.offset % page;
        const auto charge = align_up(checked_add(origin, data.size()), page);
        require(charge <= impl_->device->maxBufferLength() && charge <= impl_->budget - impl_->resident,
                ErrorCode::resource_limit,
                "Graph mapped weight page budget");
        const auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        require(static_cast<bool>(pool), ErrorCode::resource_limit, "Graph mapped weight autorelease pool");
        auto resource = std::make_shared<MetalGraphBuffer::Impl>();
        resource->context = impl_;
        resource->kind = graph::ResourceKind::weight;
        resource->mapping = tensor.owner;
        resource->origin = origin;
        resource->logical_bytes = data.size();
        const auto* page_start = tensor.owner->slice(tensor.offset - origin, 0).data();
        resource->buffer = NS::TransferPtr(budgeted_buffer(impl_->device.get(), charge, [&] {
            return impl_->device->newBuffer(page_start, charge, MTL::ResourceStorageModeShared, nullptr);
        }));
        require(static_cast<bool>(resource->buffer),
                ErrorCode::resource_limit,
                "Metal mapped weight NoCopy buffer allocation failed");
        impl_->resident += charge;
        resource->charge = charge;
        return MetalGraphBuffer(std::move(resource));
    });
}

Result<MetalGraphBuffer>
MetalMatvec::read_only_graph_output(const MetalGraphBuffer& output, uint64_t offset, uint64_t bytes) {
    return attempt([&] {
        require(impl_ && !impl_->failed && output.impl_ && output.impl_->context == impl_ &&
                    output.kind() == graph::ResourceKind::output,
                ErrorCode::invalid_argument,
                "Graph tensor output ownership");
        require(bytes && offset <= output.bytes() && bytes <= output.bytes() - offset,
                ErrorCode::bounds,
                "Graph tensor output view range");
        const auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        require(static_cast<bool>(pool), ErrorCode::resource_limit, "Graph output view autorelease pool");
        auto resource = std::make_shared<MetalGraphBuffer::Impl>();
        resource->context = impl_;
        resource->buffer = output.impl_->buffer;
        resource->backing = output.impl_;
        resource->origin = checked_add(output.impl_->origin, offset);
        resource->logical_bytes = bytes;
        resource->kind = graph::ResourceKind::weight;
        return MetalGraphBuffer(std::move(resource));
    });
}

Result<MetalGraph> MetalMatvec::compile_graph(graph::Plan plan, std::span<const MetalGraphBinding> bindings) {
    return compile_graph(std::move(plan), bindings, {});
}

Result<MetalGraph> MetalMatvec::compile_graph(graph::Plan plan, std::span<const MetalGraphBinding> bindings,
                                              const MetalGraphBuffer& workspace) {

    return attempt([&] {
        require(impl_ && !impl_->failed && impl_->graph_device_generation &&
                    plan.key().device_generation == impl_->graph_device_generation,
                ErrorCode::invalid_argument,
                "Graph compile context/generation");
        auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        require(static_cast<bool>(pool), ErrorCode::resource_limit, "Graph compile autorelease pool");
        auto compiled = std::make_unique<MetalGraph::Impl>(impl_, std::move(plan));
        const auto& description = compiled->plan.description();
        compiled->resources.resize(description.resources.size());
        std::set<MTL::Buffer*> unique;
        std::set<MTL::Buffer*> read_only_outputs;
        for (const auto& binding : bindings) {
            require(binding.resource < description.resources.size(), ErrorCode::bounds, "Graph binding resource id");
            const auto& resource = description.resources[binding.resource];
            require(resource.kind != graph::ResourceKind::temporary && binding.buffer.impl_ &&
                        binding.buffer.impl_->context == impl_ && binding.buffer.kind() == resource.kind &&
                        binding.buffer.bytes() == resource.bytes && !compiled->resources[binding.resource].impl_,
                    ErrorCode::invalid_argument,
                    "Graph binding ownership/size/kind/alias");
            const auto* view = binding.buffer.impl_.get();
            const bool read_only_output = resource.kind == graph::ResourceKind::weight && view->backing;
            auto* storage = view->buffer.get();
            const bool first = unique.insert(storage).second;
            require(first || (read_only_output && read_only_outputs.contains(storage)),
                    ErrorCode::invalid_argument,
                    "Graph binding ownership/size/kind/alias");
            if (first && read_only_output) {
                read_only_outputs.insert(storage);
            }
            compiled->resources[binding.resource] = binding.buffer;
        }
        uint64_t parameter_bytes = 0;
        for (auto step : compiled->plan.steps()) {
            if (const auto* kernel = std::get_if<graph::Kernel>(&description.nodes[step.node].operation)) {
                for (const auto& constant : kernel->constants) {
                    parameter_bytes = checked_add(align_up(parameter_bytes, 256), constant.bytes.size());
                }
            }
        }
        if (workspace.impl_) {
            require(workspace.impl_->context == impl_ && workspace.kind() == graph::ResourceKind::state &&
                        workspace.impl_->origin == 0 && workspace.bytes() >= compiled->plan.arena_bytes() &&
                        !unique.contains(workspace.impl_->buffer.get()),
                    ErrorCode::invalid_argument,
                    "Graph explicit workspace context/size/alias");
            compiled->shared_workspace = workspace;
        }
        const auto charge = checked_add(workspace.impl_ ? 0 : compiled->plan.arena_bytes(), parameter_bytes);
        require(charge <= impl_->budget - impl_->resident, ErrorCode::resource_limit, "Graph compiled storage budget");
        for (size_t id = 0; id < description.resources.size(); ++id) {
            require(description.resources[id].kind == graph::ResourceKind::temporary ||
                        !compiled->plan.placements()[id].first_use || compiled->resources[id].impl_,
                    ErrorCode::invalid_argument,
                    "Graph used external resource must be bound");
        }
        if (compiled->plan.arena_bytes()) {
            if (workspace.impl_) {
                compiled->arena = NS::RetainPtr(workspace.impl_->buffer.get());
            } else {
                compiled->arena = buffer(*impl_, compiled->plan.arena_bytes(), false);
                compiled->charge += compiled->plan.arena_bytes();
                impl_->resident += compiled->plan.arena_bytes();
            }
        }
        if (parameter_bytes) {
            compiled->parameters = buffer(*impl_, parameter_bytes, false);
            compiled->charge += parameter_bytes;
            impl_->resident += parameter_bytes;
        }
        std::map<std::string, MTL::ComputePipelineState*> pipelines;
        uint64_t cursor = 0;
        for (auto step : compiled->plan.steps()) {
            auto instruction = std::visit(
                [&](const auto& operation) -> MetalGraph::Impl::Instruction {
                    using T = std::remove_cvref_t<decltype(operation)>;
                    if constexpr (std::same_as<T, graph::Kernel>) {
                        const auto& name = operation.function;
                        auto& pipeline = pipelines[name];
                        if (!pipeline && !impl_->warmed.empty()) {
                            const auto found = impl_->warmed.find(name);
                            require(found != impl_->warmed.end(),
                                    ErrorCode::unsupported,
                                    "Missing prewarmed entry " + name);
                            pipeline = found->second.get();
                        }
                        if (!pipeline) {
                            auto function = NS::TransferPtr(impl_->library->newFunction(string(name.c_str())));
                            if (!function) {
                                // 仅失败时查库元数据：已声明函数的SDK创建nil不能冒充缺入口。
                                auto* names = impl_->library->functionNames();
                                require(names, ErrorCode::resource_limit, "Graph library function name metadata");
                                bool declared = false;
                                for (NS::UInteger i = 0; i < names->count(); ++i) {
                                    const auto* declared_name = names->object<NS::String>(i);
                                    const auto* text = declared_name ? declared_name->utf8String() : nullptr;
                                    require(text, ErrorCode::resource_limit, "Graph library function name string");
                                    if (name == text) {
                                        declared = true;
                                        break;
                                    }
                                }
                                fail(declared ? ErrorCode::resource_limit : ErrorCode::unsupported,
                                     declared ? "Graph kernel function allocation"
                                              : "Graph kernel entry missing " + name);
                            }
                            NS::Error* error = nullptr;
                            auto value = NS::TransferPtr(impl_->device->newComputePipelineState(function.get(), &error));
                            require_created_pipeline(value.get(), error, "Graph compute pipeline");
                            pipeline = value.get();
                            compiled->pipelines.push_back(std::move(value));
                        }
                        uint64_t threads = 1;
                        for (auto size : operation.threads) {
                            threads = checked_mul(threads, size);
                        }
                        require(threads <= pipeline->maxTotalThreadsPerThreadgroup() &&
                                    pipeline->staticThreadgroupMemoryLength() <=
                                        impl_->device->maxThreadgroupMemoryLength(),
                                ErrorCode::unsupported,
                                "Graph kernel device threadgroup limits");
                        MetalGraph::Impl::Kernel result;
                        result.pipeline = pipeline;
                        result.concurrent = operation.concurrent;
                        result.groups = MTL::Size(operation.groups[0], operation.groups[1], operation.groups[2]);
                        result.threads = MTL::Size(operation.threads[0], operation.threads[1], operation.threads[2]);
                        result.bindings.reserve(operation.bindings.size() + operation.constants.size());
                        for (const auto& binding : operation.bindings) {
                            result.bindings.push_back(
                                compiled->binding(binding.resource, binding.offset, binding.index));
                        }
                        for (const auto& constant : operation.constants) {
                            cursor = align_up(cursor, 256);
                            std::memcpy(static_cast<std::byte*>(compiled->parameters->contents()) + cursor,
                                        constant.bytes.data(),
                                        constant.bytes.size());
                            result.bindings.push_back({compiled->parameters.get(), cursor, constant.index});
                            cursor += constant.bytes.size();
                        }
                        if (operation.indirect) {
                            const auto binding =
                                compiled->binding(operation.indirect->resource, operation.indirect->offset);
                            result.indirect = binding.buffer;
                            result.indirect_offset = binding.offset;
                        }
                        return {std::move(result), step.barrier_before};
                    } else if constexpr (std::same_as<T, graph::Copy>) {
                        const auto source = compiled->binding(operation.source, operation.source_offset);
                        const auto destination = compiled->binding(operation.destination, operation.destination_offset);
                        return {
                            MetalGraph::Impl::Copy{
                                source.buffer, destination.buffer, source.offset, destination.offset, operation.bytes},
                            step.barrier_before};
                    } else {
                        const auto binding = compiled->binding(operation.resource, operation.offset);
                        return {
                            MetalGraph::Impl::Fill{binding.buffer, binding.offset, operation.bytes, operation.value},
                            step.barrier_before};
                    }
                },
                description.nodes[step.node].operation);
            compiled->instructions.push_back(std::move(instruction));
        }
        compiled->prepare_direct_bindings();
        if (!impl_->graph_residency) impl_->graph_residency = detail::GraphResidency::create(impl_->device.get());
        compiled->retain_residency();
        return MetalGraph(std::move(compiled));
    });
}

Result<MetalGraphTicket>
MetalGraph::submit(const graph::Key& key, std::span<const MetalGraphInput> inputs,
                    std::span<const MetalGraphRead> outputs, std::optional<graph::NodeId> prefix_before,
                    MetalGraphTicket* after) {
    return attempt([&] {
        require(impl_ && !impl_->context->failed && impl_->context->graph_in_flight == unsigned(after != nullptr) &&
                    key == impl_->plan.key() &&
                    key.device_generation == impl_->context->graph_device_generation,
                ErrorCode::invalid_argument,
                "Graph execution identity/state");
        const auto& description = impl_->plan.description();
        const bool tail = after && after->impl_ && !after->impl_->continuation;
        if (after) {
            const auto* parent = after->impl_.get();
            require(parent && parent->lease && !parent->finished && !parent->has_successor &&
                        parent->graph->context == impl_->context && !impl_->shared_workspace.bytes() &&
                        (!tail || (inputs.empty() && outputs.empty() && !prefix_before)),
                    ErrorCode::invalid_argument, "Invalid graph continuation");
            if (impl_->checked_parent.lock() != parent->graph) {
                // All graph buffers use tracked hazards on one queue. Allow
                // read -> write reuse, but never overwrite published storage.
                std::set<const MTL::Buffer*> busy;
                parent->graph->for_each_write([&](auto* buffer) { busy.insert(buffer); });
                impl_->for_each_write([&](auto* buffer) {
                    require(!busy.contains(buffer), ErrorCode::invalid_argument,
                            "Continuation overwrites predecessor storage");
                });
                // CPU writes are outside Metal hazard tracking.
                for (size_t i = 0; i < impl_->resources.size(); ++i) {
                    if (description.resources[i].kind != graph::ResourceKind::input ||
                        !impl_->resources[i].impl_) continue;
                    const auto* input = impl_->resources[i].impl_->buffer.get();
                    for (const auto& prior : parent->graph->resources)
                        require(!prior.impl_ || prior.impl_->buffer.get() != input, ErrorCode::invalid_argument,
                                "Continuation input overlaps an in-flight buffer");
                }
                impl_->checked_parent = parent->graph;
            }
        }
        const auto validate =
            [](const Impl& graph, graph::ResourceId id, uint64_t offset, uint64_t bytes, graph::ResourceKind kind) {
                const auto& resources = graph.plan.description().resources;
                require(id < graph.resources.size() && graph.resources[id].impl_ && resources[id].kind == kind &&
                            bytes && offset <= resources[id].bytes && bytes <= resources[id].bytes - offset,
                        ErrorCode::invalid_argument,
                        "Graph execution input/output range/kind");
            };
        for (size_t i = 0; i < inputs.size(); ++i) {
            const auto& input = inputs[i];
            validate(*impl_, input.resource, input.offset, input.data.size(), graph::ResourceKind::input);
            for (size_t j = 0; j < i; ++j) {
                require(input.resource != inputs[j].resource || input.offset + input.data.size() <= inputs[j].offset ||
                            inputs[j].offset + inputs[j].data.size() <= input.offset,
                        ErrorCode::invalid_argument,
                        "Graph overlapping CPU input updates");
            }
        }
        std::vector<std::vector<std::byte>> result;
        result.reserve(outputs.size());
        for (const auto& output : outputs) {
            validate(*impl_, output.resource, output.offset, output.bytes, graph::ResourceKind::output);
            require(std::ranges::find(description.observables, output.resource) != description.observables.end(),
                    ErrorCode::invalid_argument,
                    "Graph output must be a fully initialized declared observable");
            result.emplace_back(output.bytes);
        }
        std::optional<size_t> prefix_end;
        if (prefix_before) {
            require(*prefix_before && *prefix_before < description.nodes.size(), ErrorCode::invalid_argument,
                    "Graph early submission boundary");
        }
#if defined(KS_TEST_GRAPH_STAGE_OBSERVER)
        if (prefix_before && test::graph_stages::active &&
            !test::graph_stages::active->allow_early_submission()) prefix_before.reset();
#endif
        if (prefix_before) {
            if (!impl_->submission_prefix || impl_->submission_prefix->first != *prefix_before) {
                const auto steps = impl_->plan.steps();
                for (size_t i = 0; i < steps.size(); ++i)
                    if (steps[i].node < *prefix_before) prefix_end = i;
                require(prefix_end && *prefix_end + 1 < impl_->instructions.size(), ErrorCode::invalid_argument,
                        "Graph submission prefix must leave a nonempty tail");
                impl_->submission_prefix = std::pair{*prefix_before, *prefix_end};
            }
            prefix_end = impl_->submission_prefix->second;
        }
        auto state = std::make_unique<MetalGraphTicket::Impl>();
        state->graph = impl_;
        state->continuation = tail;
        state->outputs.assign(outputs.begin(), outputs.end());
        state->result = std::move(result);
        state->commands.reserve(prefix_end ? 2 : 1);
        MetalGraphTicket ticket(std::move(state));
        auto& completion = *ticket.impl_;
        completion.lease = true;
        ++impl_->context->graph_in_flight;
        if (impl_->context->graph_residency) impl_->context->graph_residency->use();
        const auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        require(static_cast<bool>(pool), ErrorCode::resource_limit, "Graph execution autorelease pool");
        /** @brief 未提交编码直接丢弃；提交后未知／错误终态隔离上下文。 */
        struct Frame {
            detail::MetalContext& state;                   ///< 原串行上下文。
            NS::SharedPtr<MTL::CommandBuffer> command;     ///< 唯一真实命令。
            MTL::ComputeCommandEncoder* compute = nullptr; ///< 当前并发encoder。
            MTL::BlitCommandEncoder* blit = nullptr;       ///< 当前连续copy/fill段。
            NS::SharedPtr<MTL::Fence> fence{};             ///< 仅在compute后确有下一encoder时创建。
            bool pending_fence = false;                    ///< 下一encoder消费一次显式可见性等待。
            bool submitted = false, accepted = false;      ///< 原提交及严格成功终态。
#if defined(KS_TEST_GRAPH_STAGE_OBSERVER)
            test::graph_stages::EncodingStats stats{};
            test::graph_stages::Observer* observer = nullptr; ///< 仅本次直接诊断范围，不拥有。
#endif
            /** @brief 结束当前encoder；跨encoder时保留原图数据/别名依赖，不提交或等待主机。
             * @param continuing 后续仍有编码；正常单compute尾关闭不创建fence。 */
            void close(bool continuing = false) {
                try {
                    // 分配失败时保留当前encoder，交由原异常回收路径结束编码。
                    if (compute && continuing && !fence) {
                        fence = NS::TransferPtr(state.device->newFence());
#if defined(KS_TEST_GRAPH_STAGE_OBSERVER)
                        ++stats.fences_created;
#endif
                        require(
                            static_cast<bool>(fence), ErrorCode::resource_limit, "Graph transition fence allocation");
                    }
                    if (auto* current = std::exchange(compute, nullptr)) {
                        if (continuing) {
                            current->updateFence(fence.get());
#if defined(KS_TEST_GRAPH_STAGE_OBSERVER)
                            ++stats.fence_updates;
#endif
                            pending_fence = true;
                        }
                        current->endEncoding();
#if defined(KS_TEST_GRAPH_STAGE_OBSERVER)
                        if (observer) {
                            observer->compute_encoder_closed(current);
                        }
#endif
                    }
                    if (auto* current = std::exchange(blit, nullptr)) {
                        if (continuing && fence) {
                            current->updateFence(fence.get());
#if defined(KS_TEST_GRAPH_STAGE_OBSERVER)
                            ++stats.fence_updates;
#endif
                            pending_fence = true;
                        }
                        current->endEncoding();
                    }
                }
                catch (...) {
                    // 直接关闭失败也隔离，不能依赖已摘除句柄的析构再次发现异常。
                    state.failed = true;
                    state.clear_workspace_cache();
                    throw;
                }
            }
            /** @brief 不在析构中制造第二次提交／等待。 */
            ~Frame() noexcept {
                try {
                    close();
                }
                catch (...) {
                    // 清理不能覆盖正在传播的原错误；未知SDK清理状态使上下文隔离。
                    state.failed = true;
                    state.clear_workspace_cache();
                }
                if (submitted && !accepted) {
                    state.failed = true;
                    state.clear_workspace_cache();
                }
            }
        } frame{*impl_->context, NS::RetainPtr(impl_->context->queue->commandBuffer())};
        require(frame.command && frame.command->retainedReferences(),
                ErrorCode::resource_limit,
                "Graph retained command allocation");
        const auto write_input = [](const Impl& graph, const MetalGraphInput& input) {
            auto* target = static_cast<std::byte*>(graph.resources[input.resource].impl_->buffer->contents());
            std::memcpy(target + input.offset, input.data.data(), input.data.size());
        };
        for (const auto& input : inputs) {
            write_input(*impl_, input);
        }
#if defined(KS_TEST_GRAPH_STAGE_OBSERVER)
        const auto encode_started = std::chrono::steady_clock::now();
        auto* stage_observer = tail ? nullptr : test::graph_stages::active;
        completion.observer = stage_observer;
        if (stage_observer) {
            stage_observer->begin(impl_->plan, impl_->context->device.get());
            frame.observer = stage_observer;
            stage_observer->temporary_arena(impl_->arena.get());
            for (size_t id = 0; id < impl_->resources.size(); ++id) {
                if (impl_->resources[id].impl_) {
                    stage_observer->resource(static_cast<graph::ResourceId>(id),
                                             impl_->resources[id].impl_->buffer.get());
                }
            }
            stage_observer->before_command(frame.command.get());
        }
#endif
        size_t instruction_index = 0;
        const auto commit = [&] {
            completion.fence = frame.fence;
            completion.commands.push_back(frame.command);
            frame.submitted = true;
            frame.command->commit();
            ++completion.committed;
            frame.accepted = true; // The owning ticket now drains this command.
        };
        const auto next_command = [&] {
            frame.command = NS::RetainPtr(impl_->context->queue->commandBuffer());
            frame.submitted = false;
            frame.accepted = false;
            require(frame.command && frame.command->retainedReferences(),
                    ErrorCode::resource_limit,
                    "Graph tail retained command allocation");
        };
        std::future<void> staging;
        auto join_load = [&] {
            auto start = std::chrono::steady_clock::now();
            staging.get();
            auto& m = runtime::memory;
            runtime::WorkerMemory::Lease lock(m, 0);
            m.data->experts[m.slot].wait_ns +=
                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count();
        };
        size_t consumer = 0, first_independent = 0;
        bool encoder_serial = false;
        const bool serial_profile = key.execution_profile.ends_with("-cpu-dispatch-v1");
        for (const auto& instruction : impl_->instructions) {
            if (staging.valid() && instruction_index == consumer) {
                const auto before = completion.committed;
                if (first_independent < consumer &&
                    staging.wait_for(std::chrono::seconds(0)) == std::future_status::timeout) {
                    frame.close(true);
                    commit();
                    next_command();
                }
                join_load();
                if (completion.committed > before) {
                    const auto& m = runtime::memory;
                    completion.windows.push_back({before, m.load_start, m.load_end});
                }
            }
            std::visit(
                [&](const auto& operation) {
                    using T = std::remove_cvref_t<decltype(operation)>;
                    if constexpr (std::same_as<T, Impl::Kernel>) {
                        const bool serial = serial_profile && !operation.concurrent;
                        if (frame.compute && serial != encoder_serial) frame.close(true);
                        encoder_serial = serial;
#if defined(KS_TEST_GRAPH_STAGE_OBSERVER)
                        auto* stage_descriptor =
                            stage_observer ? stage_observer->pass_descriptor(instruction_index) : nullptr;
                        if (stage_descriptor) {
                            if (serial)
                                stage_descriptor->setDispatchType(MTL::DispatchTypeSerial);
                            frame.close(true);
                        }
#endif
                        const bool new_encoder = !frame.compute;
                        if (new_encoder) {
                            frame.close(true);
#if defined(KS_TEST_GRAPH_STAGE_OBSERVER)
                            frame.compute =
                                stage_descriptor ? frame.command->computeCommandEncoder(stage_descriptor)
                                : serial ? frame.command->computeCommandEncoder()
                                         : frame.command->computeCommandEncoder(MTL::DispatchTypeConcurrent);
#else
                        frame.compute = serial
                                            ? frame.command->computeCommandEncoder()
                                            : frame.command->computeCommandEncoder(MTL::DispatchTypeConcurrent);
#endif
                            require(
                                frame.compute, ErrorCode::resource_limit, "Graph compute encoder allocation");
                            if (frame.pending_fence) {
                                frame.compute->waitForFence(frame.fence.get());
#if defined(KS_TEST_GRAPH_STAGE_OBSERVER)
                                ++frame.stats.fence_waits;
#endif
                                frame.pending_fence = false;
                            }
                            require(frame.compute->dispatchType() ==
                                        (serial ? MTL::DispatchTypeSerial : MTL::DispatchTypeConcurrent),
                                    ErrorCode::unsupported,
                                    "Graph compute dispatch type");
#if defined(KS_TEST_GRAPH_STAGE_OBSERVER)
                            if (stage_observer) {
                                stage_observer->compute_encoder(instruction_index, frame.compute);
                            }
#endif
                        } else if (!serial && instruction.barrier_before) {
                            frame.compute->memoryBarrier(MTL::BarrierScopeBuffers);
                        }
#if defined(KS_TEST_GRAPH_STAGE_OBSERVER)
                        if (new_encoder) ++frame.stats.compute_encoders;
#endif
                        if (new_encoder || operation.pipeline_changed) {
#if defined(KS_TEST_GRAPH_STAGE_OBSERVER)
                            ++frame.stats.pipelines;
#endif
                            frame.compute->setComputePipelineState(operation.pipeline);
                        }
                        const auto binding_range = new_encoder ? operation.direct_full : operation.direct_delta;
                        impl_->direct_bindings.encode(*frame.compute, binding_range);
#if defined(KS_TEST_GRAPH_STAGE_OBSERVER)
                        for (size_t i = binding_range.begin; i < binding_range.end; ++i) {
                            const auto count = impl_->direct_bindings.runs[i].count;
                            frame.stats.bound_slots += count;
                            if (count == 1) ++frame.stats.set_buffer;
                            else ++frame.stats.set_buffers;
                        }
#endif
                        if (operation.indirect) {
                            frame.compute->dispatchThreadgroups(
                                operation.indirect, operation.indirect_offset, operation.threads);
                        } else {
                            frame.compute->dispatchThreadgroups(operation.groups, operation.threads);
                        }
                    } else {
                        if (!frame.blit) {
                            frame.close(true);
                            frame.blit = frame.command->blitCommandEncoder();
                            require(frame.blit, ErrorCode::resource_limit, "Graph blit encoder allocation");
#if defined(KS_TEST_GRAPH_STAGE_OBSERVER)
                            ++frame.stats.blit_encoders;
#endif
                            if (frame.pending_fence) {
                                frame.blit->waitForFence(frame.fence.get());
#if defined(KS_TEST_GRAPH_STAGE_OBSERVER)
                                ++frame.stats.fence_waits;
#endif
                                frame.pending_fence = false;
                            }
                        }
                        if constexpr (std::same_as<T, Impl::Copy>) {
                            frame.blit->copyFromBuffer(operation.source,
                                                       operation.source_offset,
                                                       operation.destination,
                                                       operation.destination_offset,
                                                       operation.bytes);
                        } else {
                            frame.blit->fillBuffer(operation.buffer,
                                                   NS::Range::Make(operation.offset, operation.bytes),
                                                   operation.value);
                        }
                    }
                },
                instruction.operation);
#if defined(KS_TEST_GRAPH_STAGE_OBSERVER)
            if (stage_observer) {
                stage_observer->encoded(instruction_index);
                if (stage_observer->end_after(instruction_index)) {
                    frame.close(true);
                    stage_observer->between_encoders(instruction_index, frame.command.get());
                }
            }
#endif
            const auto handoff =
                impl_->handoffs.empty() ? impl_->handoffs.end() : impl_->handoffs.find(instruction_index);
            if ((prefix_end && instruction_index == *prefix_end) || handoff != impl_->handoffs.end()) {
                frame.close(true);
                commit();
                if (handoff != impl_->handoffs.end()) {
                    frame.command->waitUntilCompleted();
                    require(frame.command->status() == MTL::CommandBufferStatusCompleted,
                            ErrorCode::resource_limit,
                            "Route producer failed");
                    require(!staging.valid(), ErrorCode::bounds, "Overlapping route producers");
                    staging = handoff->second.start();
                    first_independent = instruction_index + 1;
                    consumer = handoff->second.consumer;
                    if (staging.valid() && !std::getenv("KS_WORKER_OVERLAP"))
                        join_load();
                }
                next_command();
            }
            ++instruction_index;
        }
        frame.close();
        commit();
#if defined(KS_TEST_GRAPH_STAGE_OBSERVER)
        frame.stats.cpu_encode_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - encode_started).count();
        completion.stats = frame.stats;
#endif
        if (after) after->impl_->has_successor = true;
        return ticket;
    });
}

Result<std::vector<std::vector<std::byte>>>
MetalGraph::execute(const graph::Key& key, std::span<const MetalGraphInput> inputs,
                    std::span<const MetalGraphRead> outputs) {
    auto submitted = submit(key, inputs, outputs);
    if (!submitted) return std::unexpected(std::move(submitted.error()));
    return submitted->wait();
}

Result<std::span<std::byte>> MetalMatvec::idle_graph_state(const MetalGraphBuffer& resource) {
    return attempt([&] {
        require(impl_ && !impl_->failed && !impl_->graph_in_flight && resource.impl_ &&
                    resource.impl_->context == impl_ && resource.kind() == graph::ResourceKind::state,
                ErrorCode::invalid_argument, "State requires an idle owning graph");
        return std::span(static_cast<std::byte*>(resource.impl_->buffer->contents()), resource.bytes());
    });
}

Result<std::vector<std::byte>>
MetalMatvec::snapshot_graph_state(const MetalGraphBuffer& resource, uint64_t offset, uint64_t bytes) const {
    return attempt([&] {
        require(impl_ && !impl_->failed && !impl_->graph_in_flight && resource.impl_ && resource.impl_->context == impl_ &&
                    resource.kind() == graph::ResourceKind::state && bytes && offset <= resource.bytes() &&
                    bytes <= resource.bytes() - offset,
                ErrorCode::invalid_argument,
                "Graph explicit state snapshot range/ownership");
        std::vector<std::byte> result(bytes);
        std::memcpy(result.data(), static_cast<const std::byte*>(resource.impl_->buffer->contents()) + offset, bytes);
        return result;
    });
}

} // namespace engine::gpu
