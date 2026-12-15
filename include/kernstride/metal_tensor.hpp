/** @file @brief C++23 张量图的 Metal 编译与执行接口。 */
#pragma once
#include <filesystem>
#include <memory>
#include <span>

#include "kernstride/tensor.hpp"

namespace engine::gpu {

/** @brief 下游计划可只读绑定的设备输出。成功执行会发布该位置的最新值。 */
class MetalTensorOutput {
    struct Impl;
    std::shared_ptr<const Impl> impl_;
    explicit MetalTensorOutput(std::shared_ptr<const Impl> impl);
    friend class MetalTensorPlan;
    friend class MetalTensorDevice;

public:
    MetalTensorOutput(const MetalTensorOutput&) noexcept = default;
    MetalTensorOutput& operator=(const MetalTensorOutput&) noexcept = default;

    const tensor::Layout& layout() const noexcept;
};

struct MetalTensorInputBinding {
    tensor::TensorId input;
    MetalTensorOutput source;
};

struct MetalTensorCompileOptions {
    uint64_t arena_budget;
    bool retain_mapped_weights = false; ///< 为后续图保留相同文件区间的 NoCopy 映射，计入设备预算。
};

/** @brief 预编译的张量图持有 Metal 资源与原始权重映射。 */
class MetalTensorPlan {
    struct Impl;
    std::unique_ptr<Impl> impl_;
    explicit MetalTensorPlan(std::unique_ptr<Impl> impl);
    friend class MetalTensorDevice;

public:
    MetalTensorPlan(MetalTensorPlan&&) noexcept;
    MetalTensorPlan& operator=(MetalTensorPlan&&) noexcept;
    ~MetalTensorPlan();

    /** @brief 按声明顺序传入未绑定的主机输入，按标记顺序回读结果。 */
    Result<std::vector<std::vector<std::byte>>> execute(std::span<const std::span<const std::byte>> inputs);

    /** @brief 同步执行并发布设备输出，省去结果回读。 */
    Result<void> execute_resident(std::span<const std::span<const std::byte>> inputs = {});

    /** @brief 按标记顺序取得端口。端口可先用于编译下游计划，执行读取需要上游成功发布。 */
    Result<MetalTensorOutput> output(size_t index) const;
};

/** @brief Metal 设备和离线内核库的持有者。设备调用和资源释放由调用者串行执行。
 * @details 提交后的命令或数值检查失败会使设备执行上下文失效。继续执行时重新创建设备和计划。
 */
class MetalTensorDevice {
    struct Impl;
    std::unique_ptr<Impl> impl_;
    explicit MetalTensorDevice(std::unique_ptr<Impl> impl);

public:
    MetalTensorDevice(MetalTensorDevice&&) noexcept;
    MetalTensorDevice& operator=(MetalTensorDevice&&) noexcept;
    ~MetalTensorDevice();

    /** @brief 创建设备。空路径使用可执行文件内置的库，显式路径用于指定外部库。 */
    static Result<MetalTensorDevice> create(const std::filesystem::path& library, uint64_t buffer_budget);

    /** @brief 编译和绑定一次。设备输入来自同一设备，可在各次执行间复用同一缓冲。 */
    Result<MetalTensorPlan> compile(const tensor::Graph& graph, MetalTensorCompileOptions options,
                                    std::span<const MetalTensorInputBinding> resident_inputs = {});
};

} // namespace engine::gpu
