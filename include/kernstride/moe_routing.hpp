/**
 * @file
 * @brief 单行 MoE 路由、已计算专家输出聚合与独立共享门控。
 */
#pragma once
#include <cstdint>
#include <span>
#include <vector>

#include "kernstride/error.hpp"

/**
 * @brief 支持显式权重策略的专家路由、输出聚合及共享专家门控。
 */
namespace engine::moe {
/** @brief softmax 及选中权重归一化的算术配置。 */
enum class RoutingMath {
    stable,    ///< 保留 F64 做差、逐项求和和选中项 F32 求和的旧配置。
    arm_vector ///< 冻结 ARM 指数、四项 F32 分组求和后累加 F64，以及选中项 F64 求和。
};

/** @brief 选中专家的权重语义；不改变完整 softmax 概率。 */
enum class WeightPolicy {
    normalized_selected, ///< 对选中概率再归一化，保持 Qwen 既有行为。
    original_probability ///< 保留原始概率。
};
/** @brief 专家顺序独立于概率算术；顺序会影响后续F32聚合。 */
enum class ExpertOrder {
    probability_then_id,     ///< 概率降序，完全平局取小编号，保持通用路由既有确定性。
    llvm23_reference_argsort ///< 固定LLVM23 libc++全量std::sort，仅比较概率；复现llama.cpp的ARGSORT平局顺序。
};

/**
 * @brief 单个路由行的完整概率、选中专家及策略指定的权重。
 */
struct Selection {
    std::vector<float> probabilities; ///< 全部专家的 softmax 概率，保留原始专家编号顺序。
    std::vector<uint32_t> experts;    ///< top-k 专家编号，概率降序；平局顺序由ExpertOrder指定。
    std::vector<float> weights;       ///< 与 experts 对齐、遵守 WeightPolicy 的选中概率。
};

/**
 * @brief 计算完整 softmax、选择 top-k 专家并应用显式权重策略。
 * @param logits 单个路由行，含 1 至 256 个有限 F32 logit。
 * @param top_k 要选中的专家数，满足 1 <= top_k <= logits.size()。
 * @param math 默认保留旧稳定公式；arm_vector 要求最近偶数舍入环境。
 * @param policy 默认归一化；original_probability 保留选中概率，缩放系数固定为 1。
 * @return 完整概率及选中结果，或非法参数、非有限输入及分配失败错误。
 * @details 概率完全相同时按较小专家编号优先；无专家丢弃或额外选择偏置。
 * @note 这是 CPU 正确性实现；本实现的平局规则不代表外部后端的平局行为。
 */
Result<Selection> route(std::span<const float> logits, size_t top_k, RoutingMath math = RoutingMath::stable,
                        WeightPolicy policy = WeightPolicy::normalized_selected);
/**
 * @brief 显式选择专家排序语义；四参数入口仍使用确定性小编号规则。
 * @param logits 有限F32路由行。 @param top_k 选中数。 @param math 概率算术。
 * @param policy 选中权重策略。 @param order 排序策略，不改变完整概率。
 * @return 完整概率、有序专家及权重，或参数/数值错误。
 * @note 参考排序依赖固定libc++实现；不宣称跨标准库版本相同，不能代替一般平局语义验收。
 */
Result<Selection>
route(std::span<const float> logits, size_t top_k, RoutingMath math, WeightPolicy policy, ExpertOrder order);

/**
 * @brief 按给定路由权重对已计算的专家输出求和。
 * @param expert_outputs 按 [选中专家数, hidden] 排列的连续有限 F32 数据。
 * @param weights 1 至 256 个有限权重，均在 [0,1] 内；归一化策略要求总和约为 1，原始概率策略要求总和不超过
 * 1（容许舍入误差）。
 * @param hidden 正的输出宽度，输入元素数须等于 weights.size() * hidden。
 * @param policy 必须与路由权重策略一致；不会隐式归一化输入。
 * @return 长度为 hidden 的向量，或形状、归一化及数值错误。
 * @note 不执行专家矩阵投影，仅按选中专家顺序进行 F32 乘加。
 */
Result<std::vector<float>> weighted_sum(std::span<const float> expert_outputs, std::span<const float> weights,
                                        size_t hidden, WeightPolicy policy = WeightPolicy::normalized_selected);

/**
 * @brief 以 sigmoid 门值缩放共享专家输出。
 * @param shared_output 已计算的共享专家输出，须非空且全部有限。
 * @param gate_logit 有限的原始门控 logit，独立于路由专家的 top-k 权重。
 * @return 同长输出，或空输入、非有限输入及分配失败错误。
 * @details 采用 exp(-abs(gate_logit)) 的稳定形式，避免极端有限 logit 导致指数上溢。
 */
Result<std::vector<float>> gated_shared(std::span<const float> shared_output, float gate_logit);
} // namespace engine::moe
