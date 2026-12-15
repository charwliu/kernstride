#pragma once
#include <Metal/Metal.hpp>
#include <array>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>
namespace engine::gpu::detail {
struct Binding {
    MTL::Buffer* buffer = nullptr; ///< 原强拥有资源或唯一arena。
    uint64_t offset = 0;           ///< 含arena基址的完整偏移。
    uint32_t index = 0;            ///< MSL槽位。
};
/** @brief Dense ranges of argument slots prepared once for direct encoding. */
struct DirectBindings {
    struct Range {
        size_t begin = 0, end = 0;
    };
    struct Run {
        size_t offset, count;
        uint32_t first;
    };
    std::vector<const MTL::Buffer*> buffers;
    std::vector<NS::UInteger> offsets;
    std::vector<Run> runs;

    Range append(std::span<const Binding> ordered) {
        const auto begin = runs.size();
        for (const auto& binding : ordered) {
            if (runs.size() == begin || binding.index != runs.back().first + runs.back().count) {
                runs.push_back({buffers.size(), 0, binding.index});
            }
            ++runs.back().count;
            buffers.push_back(binding.buffer);
            offsets.push_back(binding.offset);
        }
        return {begin, runs.size()};
    }

    void encode(MTL::ComputeCommandEncoder& encoder, Range range) const {
        for (size_t i = range.begin; i < range.end; ++i) {
            const auto& run = runs[i];
            if (run.count == 1) {
                encoder.setBuffer(buffers[run.offset], offsets[run.offset], run.first);
            } else {
                encoder.setBuffers(
                    buffers.data() + run.offset, offsets.data() + run.offset, NS::Range::Make(run.first, run.count));
            }
        }
    }
};

// Immutable dispatch topology is reusable. Only a bound invocation owns
// argument buffers. The final dispatch may have per-step scalar arguments.
struct TensorDispatchPlan {
    using Params = std::array<unsigned, 4>;
    struct Node {
        std::string kernel;
        NS::SharedPtr<MTL::ComputePipelineState> pipeline;
        size_t threads, group, scratch, arity;
        Params params;
    };
    std::vector<Node> nodes;
    uint64_t device = 0;
    struct Invocation {
        TensorDispatchPlan& plan;
        DirectBindings bindings;
        std::vector<DirectBindings::Range> ranges;
        std::vector<NS::SharedPtr<MTL::Buffer>> retain;
        bool reused;
        explicit Invocation(TensorDispatchPlan& p, MTL::Device* device) : plan(p), reused(!p.nodes.empty()) {
            if (p.device != device->registryID()) {
                p.nodes.clear();
                p.device = device->registryID();
                reused = false;
            }
        }
        NS::SharedPtr<MTL::ComputePipelineState> cached(const char* name) const {
            const auto i = ranges.size();
            if (i < plan.nodes.size() && plan.nodes[i].kernel == name) {
                return plan.nodes[i].pipeline;
            }
            return {};
        }
        void bind(const char* name, const NS::SharedPtr<MTL::ComputePipelineState>& pipeline,
                  std::initializer_list<NS::SharedPtr<MTL::Buffer>> buffers, Params params, size_t threads,
                  size_t group, size_t scratch, size_t output, size_t weight, size_t input = 0) {
            auto i = ranges.size();
            if (i < plan.nodes.size()) {
                auto& n = plan.nodes[i];
                if (n.kernel != name || n.threads != threads || n.group != group || n.scratch != scratch ||
                    n.arity != buffers.size() || n.params != params) {
                    plan.nodes.resize(i);
                    reused = false;
                }
            }
            if (i == plan.nodes.size()) {
                plan.nodes.push_back({name, pipeline, threads, group, scratch, buffers.size(), params});
                reused = false;
            }
            std::vector<Binding> args;
            for (const auto& b : buffers) {
                auto slot = uint32_t(args.size());
                auto off = slot + 1 == buffers.size() ? output : slot == 1 ? weight : slot == 0 ? input : 0;
                if (!b.get() || off >= b->length()) {
                    throw std::runtime_error("Invalid tensor plan binding");
                }
                retain.push_back(b);
                args.push_back({b.get(), off, slot});
            }
            ranges.push_back(bindings.append(args));
        }
        void encode(MTL::CommandBuffer* commands, Params tail) {
            if (ranges.empty() || ranges.size() > plan.nodes.size()) {
                throw std::runtime_error("Invalid tensor plan");
            }
            if (plan.nodes.size() != ranges.size()) {
                plan.nodes.resize(ranges.size());
                reused = false;
            }
            auto enc = commands->computeCommandEncoder();
            if (!enc) {
                throw std::runtime_error("Tensor plan encoder unavailable");
            }
            for (size_t i = 0; i < ranges.size(); ++i) {
                auto& node = plan.nodes[i];
                enc->setComputePipelineState(node.pipeline.get());
                bindings.encode(*enc, ranges[i]);
                auto& p = i + 1 == ranges.size() ? tail : node.params;
                enc->setBytes(p.data(), sizeof(p), std::max<size_t>(7, node.arity));
                if (node.scratch) {
                    enc->setThreadgroupMemoryLength((node.scratch + 15) & ~size_t(15), 0);
                }
                enc->dispatchThreads({node.threads, 1, 1}, {node.group, 1, 1});
            }
            enc->endEncoding();
        }
    };
};
} // namespace engine::gpu::detail
