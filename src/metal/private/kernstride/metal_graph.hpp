/** @file
 * @brief 整图编译资源及单次终态同步执行接口，公共头不暴露Metal SDK类型。
 */
#pragma once
#include <memory>
#include <functional>
#include <future>
#include <span>
#include <vector>
#include "kernstride/graph.hpp"

namespace engine::gpu {
namespace detail {
    class MetalTensorGraphBuilder;
}
class MetalMatvec;
class MetalGraphTicket;
/** @brief 由图和模型共同持有的外部资源租约，最后拥有者才归还预算。 */
class MetalGraphBuffer {
    struct Impl;
    std::shared_ptr<Impl> impl_;
    explicit MetalGraphBuffer(std::shared_ptr<Impl> impl);
    friend class MetalMatvec;
    friend class MetalGraph;
    friend class MetalGraphTicket;

public:
    /** @brief 空资源仅供容器占位，不能绑定到已使用的图资源。 */
    MetalGraphBuffer() noexcept = default;

    /**
     * @brief 查询逻辑区间长度，不含NoCopy页填充。
     * @return 空资源为0。
     */
    [[nodiscard]]
    uint64_t bytes() const noexcept;

    /**
     * @brief 查询实际资源标签。
     * @return 空资源为temporary。
     */
    [[nodiscard]]
    graph::ResourceKind kind() const noexcept;
};

/** @brief 图编译时绑定一个外部资源，不重新上传或复制权重。 */
struct MetalGraphBinding {
    graph::ResourceId resource = 0; ///< 图内稳定编号。
    MetalGraphBuffer buffer;        ///< 完整强拥有租约。
};

/** @brief 一次运行前更新的input区间，典型为token／position／有效长度小包。 */
struct MetalGraphInput {
    graph::ResourceId resource = 0;  ///< 仅允许input资源。
    uint64_t offset = 0;             ///< CPU共享区偏移。
    std::span<const std::byte> data; ///< submit返回前已复制；调用者无需保留至ticket完成。
};

/** @brief 一次运行末尾请求的输出范围，不暴露中间临时资源下载。 */
struct MetalGraphRead {
    graph::ResourceId resource = 0; ///< 仅允许output资源。
    uint64_t offset = 0;            ///< 返回区间起点。
    uint64_t bytes = 0;             ///< 返回长度。
};

/** @brief A submitted graph owns every command and resource until its terminal wait. */
class MetalGraphTicket {
    struct Impl;
    std::unique_ptr<Impl> impl_;
    explicit MetalGraphTicket(std::unique_ptr<Impl> impl);
    friend class MetalGraph;

public:
    MetalGraphTicket(const MetalGraphTicket&) = delete;
    MetalGraphTicket& operator=(const MetalGraphTicket&) = delete;
    MetalGraphTicket(MetalGraphTicket&&) noexcept;
    MetalGraphTicket& operator=(MetalGraphTicket&&) noexcept;
    /** @brief Drain abandoned work and quarantine its unpublished state. */
    ~MetalGraphTicket();
    [[nodiscard]] bool ready() const noexcept;
    /** @brief Cancel pending publication; a result already accepted by wait wins the race.
     * Submitted commands still drain, and a cancelled result invalidates its context. */
    void cancel() noexcept;
    /** @brief Validate all SDK/math results before publishing any owned output. */
    Result<std::vector<std::vector<std::byte>>> wait();
};

/** @brief 已预编译管线／参数／布局的整图，支持直接编码及拥有型异步提交。 */
class MetalGraph {
    friend class detail::MetalTensorGraphBuilder;
    using Handoff = std::function<std::future<void>(std::span<uint32_t>, std::array<std::span<std::byte>, 3>,
                                                    std::span<std::byte>)>;
    void route_handoff(size_t step, graph::ResourceId routes, std::array<graph::ResourceId, 3> planes,
                       graph::ResourceId mask, graph::ResourceId pending, Handoff load);
    struct Impl;
    std::shared_ptr<Impl> impl_;
    explicit MetalGraph(std::unique_ptr<Impl> impl);
    friend class MetalMatvec;
    friend class MetalGraphTicket;
public:
    /** @brief 禁止复制设备执行计划。 @param other 原计划。 */
    MetalGraph(const MetalGraph& other) = delete;

    /**
     * @brief 禁止复制赋值。
     * @param other 原计划。
     * @return 不可用。
     */
    MetalGraph& operator=(const MetalGraph& other) = delete;

    /**
     * @brief 转移完整图及资源租约。
     * @param other 原计划。
     */
    MetalGraph(MetalGraph&& other) noexcept;

    /**
     * @brief 释放旧图并转移新图。
     * @param other 原计划。
     * @return 当前图。
     */
    MetalGraph& operator=(MetalGraph&& other) noexcept;

    /** @brief 释放已完成执行计划及其唯一arena。 */
    ~MetalGraph();

    /** @brief 查询不可变逻辑图。
     * @return 完整计划；被移动对象不可调用。
     */
    [[nodiscard]]
    const graph::Plan& plan() const;
    /**
     * @brief Submit without a host wait. An outstanding ticket excludes unrelated submissions.
     * @param prefix_before Optionally submit all logical nodes before this node first,
     * then encode the remainder while that prefix runs on the same GPU queue.
     * @param after Optional sole predecessor. A normal submission may queue a GPU-only
     * tail, then a tail may queue the next normal submission. They must use
     * disjoint writes and CPU inputs. Always wait for the predecessor first.
     * Inputs are copied before submission; same-context GPU work and resource
     * mutations must wait for this ticket. Cancelling or abandoning committed
     * work invalidates the context because its GPU state is unpublished.
     */
    Result<MetalGraphTicket> submit(const graph::Key& key, std::span<const MetalGraphInput> inputs,
                                   std::span<const MetalGraphRead> outputs,
                                   std::optional<graph::NodeId> prefix_before = {}, MetalGraphTicket* after = nullptr);
    /**
     * @brief 更新必要输入并执行整图，只commit／wait一次，SDK错误先于数值状态。
     * @param key 本次完整复用身份，任何代际／数学／输出变化都拒绝。
     * @param inputs 已预检的小输入更新，不创建每算子缓冲。
     * @param outputs 末端返回范围；prefix可为空。
     * @return 与outputs顺序一致的拥有型字节；任一阶段失败均不发布部分结果。
     */
    Result<std::vector<std::vector<std::byte>>>
    execute(const graph::Key& key, std::span<const MetalGraphInput> inputs, std::span<const MetalGraphRead> outputs);
};
} // namespace engine::gpu
