/**
 * @file
 * @brief 不暴露设备SDK的常驻F32句柄与投影/RMS/逐项执行接口。
 */
#pragma once
#include "kernstride/rms_projection.hpp"

namespace engine {
/**
 * @brief 非空有限F32的设备所有权；句柄独立拥有存储，后端负责来源及reset代际检查。
 * @details 句柄可比后端活得更久，但调用算子须持有相应健康后端且串行访问。
 */
class ResidentVector {
protected:
    /** @brief 仅允许设备实现构造。 */
    ResidentVector() = default;

public:
    /**
     * @brief 禁止复制设备所有权。
     * @param other 源对象。
     */
    ResidentVector(const ResidentVector& other) = delete;
    /** @brief 禁止复制赋值。
     * @param other 源对象。
     * @return 不可用。
     */
    ResidentVector& operator=(const ResidentVector& other) = delete;
    /**
     * @brief 释放独立设备存储；析构不得遗留在途访问。 */
    virtual ~ResidentVector() = default;
    /**
     * @brief F32元素个数。
     * @return 成功创建的句柄必须非零。
     */
    [[nodiscard]]
    virtual uint64_t size() const noexcept = 0;
};
/** @brief 可移动的独占设备值；调用方检查Result及非空句柄后再解引用。 */
using ResidentValue = std::unique_ptr<ResidentVector>;
/** @brief 不融合的逐项F32运算。 */
enum class ResidentBinaryOperation {
    add,     ///< 每项独立F32加法。
    multiply ///< 每项独立F32乘法。
};
/**
 * @brief 在投影/RMS接口上显式增加同上下文常驻计算，不允许隐式回退CPU。
 * @details 成功输出必须独立拥有、形状正确且全为有限F32。下载是显式边界；观察器可以
 * 另行下载，但算子间不应通过主机中转。成功reset后旧临时句柄失效，缓存权重可保留。
 */
class ResidentProjectionBackend : public RmsProjectionBackend {
public:
    /**
     * @brief 查询是否支持全部常驻接口，不查询健康状态。
     * @return 能力标志。
     */
    [[nodiscard]]
    virtual bool supports_resident() const noexcept = 0;
    /**
     * @brief 上传有限非空输入。
     * @param input 原始F32。
     * @return 独立设备副本或错误。
     */
    virtual Result<ResidentValue> upload_resident(std::span<const float> input) = 0;
    /**
     * @brief 设备上构造全部正零，保持MoE从+0累加的语义。
     * @param count 正元素数。
     * @return 独立设备值或错误。
     */
    virtual Result<ResidentValue> zeros_resident(uint64_t count) = 0;
    /**
     * @brief 显式下载独立主机副本。
     * @param input 本后端当前代际的句柄。
     * @return 等长有限F32或错误。
     */
    virtual Result<std::vector<float>> download_resident(const ResidentVector& input) = 0;
    /**
     * @brief 不下载中间值的全行投影。
     * @param weight 具名不可变映射权重。
     * @param input 当前设备输入。
     * @param reduction 显式归约。
     * @return 独立常驻输出或错误。
     */
    virtual Result<ResidentValue>
    project_resident(const Tensor& weight, const ResidentVector& input, cpu::DotReduction reduction) = 0;
    /**
     * @brief 不下载中间值的具名增益RMS。
     * @param weight 具名一维增益。
     * @param input 当前设备输入。
     * @param epsilon 正有限F32。
     * @param gain 增益规则。
     * @param reduction 平方和顺序。
     * @return 独立常驻输出或错误。
     */
    virtual Result<ResidentValue> rms_resident(const Tensor& weight, const ResidentVector& input, float epsilon,
                                               cpu::Gain gain, cpu::RmsReduction reduction) = 0;
    /**
     * @brief 等长输入逐项运算。
     * @param left 左设备值。
     * @param right 右设备值。
     * @param operation 加法或乘法，不融合邻接运算。
     * @return 独立常驻输出或错误。
     */
    virtual Result<ResidentValue>
    binary_resident(const ResidentVector& left, const ResidentVector& right, ResidentBinaryOperation operation) = 0;
    /**
     * @brief 独立F32缩放。
     * @param input 当前设备值。
     * @param factor 有限F32。
     * @return 常驻输出或错误。
     */
    virtual Result<ResidentValue> scale_resident(const ResidentVector& input, float factor) = 0;
};
} // namespace engine
