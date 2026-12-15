/** @file
 * @brief 由Qwen会话独占的MSL4 packed量化投影缓存。
 */
#pragma once
#include <memory>
#include "kernstride/metal_matvec.hpp"
#include "kernstride/quantized_projection.hpp"

namespace engine::gpu {
/**
 * @brief 按需复制普通/专家切片，保留原始GGUF行的同步量化后端。
 * @details 默认临时Q8激活在CPU产生；可显式选择GPU整数位模拟量化。
 * GPU模式在同一命令缓冲依序量化和投影；两种模式均使用固定packed归约。
 * 调用、reset及析构须串行。健康reset保留缓存；提交后失败时重建上下文并清空缓存。
 * 创建和失败恢复前后检查完整metallib SHA-256；库变化或恢复失败时保留失败上下文与缓存。
 */
class MetalQuantizedProjectionBackend final : public QuantizedProjectionBackend {
    struct Impl;
    std::unique_ptr<Impl> impl_;
    explicit MetalQuantizedProjectionBackend(std::unique_ptr<Impl> impl);

public:
    /** @brief 禁止复制。 @param other 原对象。 */
    MetalQuantizedProjectionBackend(const MetalQuantizedProjectionBackend& other) = delete;
    /** @brief 禁止复制赋值。 @param other 原对象。 @return 不可用。 */
    MetalQuantizedProjectionBackend& operator=(const MetalQuantizedProjectionBackend& other) = delete;
    /** @brief 释放常驻切片及设备状态。 */
    ~MetalQuantizedProjectionBackend() override;
    /**
     * @brief 加载MSL4库，创建空缓存。
     * @param library 含packed量化入口的离线库；整个会话及恢复期间须保持身份不变。
     * @param max_buffer_bytes 权重和一次工作区的逻辑预算，默认32GiB以容纳固定Qwen量化产物。
     * 不含CPU状态、映射驻留、SDK/驱动，不能当作物理内存上限。
     * @return 独占后端或设备/文件/预算错误。
     */
    static Result<std::unique_ptr<MetalQuantizedProjectionBackend>>
    create(const std::filesystem::path& library, uint64_t max_buffer_bytes = uint64_t{32} << 30);
    /** @brief 显式选择临时激活量化来源；默认入口的ABI及行为保留。
     * @param library 不可变离线库。 @param max_buffer_bytes 逻辑预算。 @param source 临时激活来源。
     * @return 独占后端；GPU模式在模型访问前要求对应离线入口。
     */
    static Result<std::unique_ptr<MetalQuantizedProjectionBackend>>
    create(const std::filesystem::path& library, uint64_t max_buffer_bytes, MetalActivationSource source);
    /** @brief 当前实例固定的激活量化来源；reset不改变此配置。 @return 来源。 */
    MetalActivationSource activation_source() const noexcept;
    /** @brief 支持四种量化格式的packed配置。 @param type 格式。 @param reduction 配置。 @return 支持标志。 */
    bool supports(DType type, cpu::Q8Reduction reduction) const noexcept override;
    /** @brief 按完整源身份缓存切片并同步投影。 @param weight 二维行主序切片。 @param input 输入。
     * @param reduction 必须为packed。 @return 有限F32结果或错误。 */
    Result<std::vector<float>>
    project(const Tensor& weight, std::span<const float> input, cpu::Q8Reduction reduction) override;
    /** @brief 健康时保留缓存，失败时先重建设备再清空旧缓存。 @return 恢复结果。 */
    Result<void> reset() override;
    /** @brief 常驻量化切片逻辑字节数。 @return 字节数。 */
    uint64_t resident_bytes() const noexcept;
    /** @brief 已缓存的普通/专家切片数。 @return 个数。 */
    size_t cached_matrices() const noexcept;
    /** @brief 上下文是否已提交后失败。 @return 失败标志。 */
    bool failed() const noexcept override;
    /** @brief 实际设备名，重建后旧视图失效。 @return UTF8视图。 */
    std::string_view device_name() const noexcept;
};
} // namespace engine::gpu
