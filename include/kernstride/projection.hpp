/**
 * @file
 * @brief 由模型会话独占的同步投影扩展接口。
 */
#pragma once
#include "kernstride/container.hpp"
#include "kernstride/ops.hpp"

namespace engine {
/**
 * @brief 行主序二维权重的同步投影提供者；实现可缓存权重，不得隐式更换算术配置。
 * @details 会话独占所有权并串行调用。张量及文件在会话期间不可变；输出必须独立拥有数据。
 * 实现须检查缓存身份，不得仅凭名称跨模型复用权重。失败由会话隔离，reset成功后方可继续。
 */
class ProjectionBackend {
public:
    /** @brief 释放后端及其缓存；不得遗留访问权重或输入的异步任务。 */
    virtual ~ProjectionBackend() = default;

    /** @brief 查询支持的显式归约。
     * @param reduction 归约配置。
     * @return 是否支持，不执行投影。
     */
    [[nodiscard]]
    virtual bool supports(cpu::DotReduction reduction) const noexcept = 0;

    /**
     * @brief 同步执行全部行；调用返回后不再借用输入。
     * @param weight 不可变二维行主序张量；名称和映射身份共同确定缓存身份。
     * @param input 长度等于列数的有限F32输入。
     * @param reduction 必须支持的归约；不允许静默降级。
     * @return 独立且有限的F32输出，长度必须等于行数，或结构化错误。
     */
    virtual Result<std::vector<float>>
    project(const Tensor& weight, std::span<const float> input, cpu::DotReduction reduction) = 0;
    /**
     * @brief 恢复后端到可执行状态；健康时允许保留不可变权重缓存。
     * @return 成功或恢复错误；失败时调用会话须保持隔离。
     * @note 本接口不拥有会话KV，不保证恢复失败时保留或回滚KV；由会话定义状态重建规则。
     */
    virtual Result<void> reset() = 0;

    /**
     * @brief 查询后端自身是否已失效，不执行计算、分配、恢复或清除错误。
     * @return 需要成功reset或重建时为true；可与主机资源错误同时出现。
     * @note 所有具体实现必须显式提供查询；代理须转发真实后端状态。查询及其他调用须串行。
     * reset返回成功仍须查询为false，才能允许会话重新发布健康状态。
     */
    [[nodiscard]]
    virtual bool failed() const noexcept = 0;
};
} // namespace engine
