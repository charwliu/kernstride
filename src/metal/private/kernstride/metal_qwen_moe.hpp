/** @file
 * @brief Qwen参考算术下的完整GPU MoE块参数、诊断边界及常驻结果。 */
#pragma once
#include <cstdint>
#include <functional>
#include <span>
#include <string_view>
#include <vector>
#include "kernstride/metal_expert_indices.hpp"
#include "kernstride/metal_vector.hpp"

namespace engine::gpu {
class MetalMatrix;
/** @brief packed专家投影、ARM激活/路由及顺序F32聚合的数学身份。 */
inline constexpr std::string_view metal_qwen_moe_math_profile = "msl400-qwen-packed-arm-reference-moe-block-v1";
/** @brief MoE 块形状。调用者可指定投影宽度和专家数量。 */
struct MetalQwenMoeShape {
    uint32_t hidden = 2048;       ///< 输入及块输出宽度。
    uint32_t expert_hidden = 512; ///< 每个路由专家的中间宽度。
    uint32_t shared_hidden = 512; ///< 共享专家的中间宽度。
    uint32_t experts = 256;       ///< 专家总数，介于1和256。
    uint32_t selected = 8;        ///< 选中专家数，介于1和experts。
};
/** @brief 已上传到同一上下文的八份权重；持有者必须覆盖整个同步调用。
 * @details 三维专家张量按原专家编号展平为连续输出行；此层不验证原GGUF映射身份，
 * 该责任由模型适配器承担。F32路由与packed专家算术分开，不解量化整矩阵。 */
struct MetalQwenMoeParameters {
    const MetalMatrix& router;        ///< F32[experts,hidden]。
    const MetalMatrix& expert_gate;   ///< packed[experts*expert_hidden,hidden]。
    const MetalMatrix& expert_up;     ///< packed[experts*expert_hidden,hidden]。
    const MetalMatrix& expert_down;   ///< packed[experts*hidden,expert_hidden]。
    const MetalMatrix& shared_gate;   ///< packed[shared_hidden,hidden]。
    const MetalMatrix& shared_up;     ///< packed[shared_hidden,hidden]。
    const MetalMatrix& shared_down;   ///< packed[hidden,shared_hidden]。
    const MetalMatrix& shared_router; ///< F32[1,hidden]。
};
/** @brief 同步主机诊断；视图仅在回调内有效，异常使本次块调用失败。
 * @details 使用Qwen既有阶段名及所选专家顺序；gate/up/swiglu/down各按专家连续拼接。 */
using MetalQwenMoeObserver = std::function<void(std::string_view, std::span<const float>)>;
/** @brief 可选同步活动累计器；块失败时仍保留此前已完成的操作计数。 */
struct MetalQwenMoeActivity {
    uint64_t projections = 0;        ///< 已成功完成的投影数。
    uint64_t observer_downloads = 0; ///< 已成功下载的诊断向量数，含回调随后抛异常的情况。
};
/** @brief 残差、RMS及完整MoE组中已确认的成功前缀；失败也保留累计值。 */
struct MetalQwenFfnActivity {
    MetalQwenMoeActivity moe;   ///< 原MoE投影及观察活动。
    uint64_t residual_adds = 0; ///< 已成功的外层残差，完整组为2。
    uint64_t norms = 0;         ///< 已成功的普通增益F64 RMS，完整组为1。
    uint64_t moe_blocks = 0;    ///< 最终残差之前已成功的完整MoE，完整组为1。
};
/** @brief 整个MoE块成功后发布的独立设备输出；没有持久递归状态。 */
struct MetalQwenMoeOutput {
    MetalVector value;               ///< 路由专家与门控共享专家相加后的[hidden]常驻输出。
    std::vector<uint32_t> experts;   ///< GPU参考排序下的实际调度编号。
    uint64_t projections = 0;        ///< 成功的设备投影数，完整调用为3*selected+5。
    uint64_t observer_downloads = 0; ///< 仅诊断路径发生的完整向量下载次数，普通执行为零。
};
/** @brief 无观察器的设备索引MoE结果；不把专家编号传回主机用于选行。 */
struct MetalDeviceQwenMoeOutput {
    MetalVector value;          ///< 保持原专家顺序聚合的常驻出口。
    MetalExpertIndices experts; ///< 实际路由编号，显式诊断才下载。
    uint64_t projections = 0;   ///< 成功投影数，完整调用3*selected+5。
};
} // namespace engine::gpu
