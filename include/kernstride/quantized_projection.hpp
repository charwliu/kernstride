/** @file
 * @brief 会话独占的同步量化权重投影接口；不依赖Metal或外部运行库。
 */
#pragma once
#include "kernstride/activation_quant.hpp"

namespace engine {
/**
 * @brief 具备显式量化算术配置的行主序投影后端。
 * @details 会话独占并串行调用。权重视图为二维[rows,columns]，必须持有不可变映射；
 * 专家切片有独立名称、偏移及精确字节数，缓存不可仅凭名称跨身份复用。
 * 实现不得静默切换算术或回退CPU，返回结果须独立持有数据，返回后不再借用输入。
 */
class QuantizedProjectionBackend {
public:
    /** @brief 释放同步状态和权重缓存，不得遗留在途访问。 */
    virtual ~QuantizedProjectionBackend() = default;

    /**
     * @brief 查询精确存储/算术组合。
     * @param type 权重格式。
     * @param reduction 算术配置。
     * @return 支持标志。
     */
    [[nodiscard]]
    virtual bool supports(DType type, cpu::Q8Reduction reduction) const noexcept = 0;
    /**
     * @brief 同步投影完整二维权重视图。
     * @param weight 不可变行主序视图，含名称、源映射所有权、绝对文件偏移及物理字节数。
     * @param input 等于columns的有限F32输入。
     * @param reduction 必须明确支持的量化算术配置。
     * @return rows个有限F32值或结构化错误；会话再次核对输出契约。
     */
    virtual Result<std::vector<float>>
    project(const Tensor& weight, std::span<const float> input, cpu::Q8Reduction reduction) = 0;

    /**
     * @brief 恢复执行能力；健康时允许保留不可变缓存。
     * @return 成功或恢复错误。
     */
    virtual Result<void> reset() = 0;

    /**
     * @brief 查询后端是否须成功reset或重建，不执行计算、分配或恢复。
     * @return 后端自身失败标记，可与主机资源错误同时出现。
     * @note 所有实现须显式提供；代理须转发真实后端状态。与其他调用一样须串行。
     * reset返回成功仍须查询为false，才允许会话解除隔离。
     */
    [[nodiscard]]
    virtual bool failed() const noexcept = 0;
};
} // namespace engine
