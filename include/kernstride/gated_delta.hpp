/**
 * @file
 * @brief Qwen 因果卷积、门控参数与 GatedDeltaNet 标量 CPU 递推。
 */
#pragma once
#include <cstdint>
#include <span>
#include <vector>
#include "kernstride/error.hpp"
#include "kernstride/ops.hpp"
#include "kernstride/pointwise.hpp"

namespace engine::cpu {
/** @brief 单序列递归计算的逻辑形状，不含批或序列复用轴。 */
struct DeltaShape {
    uint64_t tokens;      ///< 本次连续词元数，必须为正。
    uint64_t key_heads;   ///< Q/K 头数；Qwen 固定配置为 16。
    uint64_t value_heads; ///< V 和状态头数；必须为 key_heads 的整数倍，Qwen 为 32。
    uint64_t head_dim;    ///< Q、K、V 每头相同维度；Qwen 为 128。
    bool grouped_value_heads = false; ///< MLX stores consecutive V heads for each K/Q head.
};
/** @brief 一次递推的输出及最终状态；输入状态不被修改。 */
struct DeltaOutput {
    std::vector<float> values; ///< 连续布局 [tokens, value_heads, head_dim]。
    std::vector<float> state;  ///< 连续布局 [value_heads, value_coordinate, key_coordinate]。
};
/** @brief 因果深度卷积的输出与最终历史。 */
struct ConvOutput {
    std::vector<float> raw;       ///< 激活前的 [tokens, channels] 卷积结果。
    std::vector<float> activated; ///< 对 raw 应用 SiLU 的结果。
    std::vector<float> history;   ///< 最终 [channels, kernel_size-1] 历史，时间从旧到新。
};
/** @brief 已按模型约定变换的递推门控。 */
struct DeltaGates {
    std::vector<float> log_decay; ///< 负衰减对数，递推时仅执行一次 exp。
    std::vector<float> beta;      ///< sigmoid 后处于 [0,1] 的更新率。
};
/**
 * @brief 执行逐通道因果卷积，并返回 SiLU 激活及新的历史。
 * @param input 连续布局 [tokens, channels] 的投影结果。
 * @param kernel 连续布局 [channels, kernel_size]；最后一项乘当前词元。
 * @param history 初始 [channels, kernel_size-1] 历史，从旧到新；初始序列由调用方提供零历史。
 * @param tokens 正的连续词元数。
 * @param channels 正的通道数；Qwen 固定配置为 8192。
 * @param kernel_size 正的卷积宽度；Qwen 固定配置为 4。
 * @param math SiLU 配置，默认保持稳定公式；四元素分组在每个词元通道行重新开始。
 * @return 完整输出与最终历史，或形状、溢出、非有限数值错误。
 * @note 输入均借用且不修改；失败时调用方状态保持原值，不执行状态提交。
 */
Result<ConvOutput>
causal_conv1d(std::span<const float> input, std::span<const float> kernel, std::span<const float> history,
              uint64_t tokens, uint64_t channels, uint64_t kernel_size, PointwiseMath math = PointwiseMath::stable);
/**
 * @brief 对每个连续头向量计算 x/sqrt(sum(x*x)+epsilon)。
 * @param input 若干完整头向量，不得为空。
 * @param head_dim 正的每头维度，必须整除输入元素数。
 * @param epsilon 有限正稳定项，作用于平方和而非均方。
 * @param reduction 默认 F32 合并公式；f64_sum 使用参考的 RMSNorm(x, epsilon/head_dim)
 * 再乘 1/sqrt(head_dim)，保留两次 F32 乘法的舍入边界。
 * @return 等长归一化向量，或参数和数值错误。
 * @note f32 保留原始诊断路径；f64_sum 只针对冻结 CPU 的分步图验证，不声明跨后端或整模型兼容。
 */
Result<std::vector<float>>
gdn_l2_norm(std::span<const float> input, uint64_t head_dim, float epsilon, RmsReduction reduction = RmsReduction::f32);
/**
 * @brief 计算 a*softplus(alpha+dt_bias) 和 sigmoid(beta_logits)。
 * @param alpha 连续布局 [tokens, heads] 的原始 alpha 投影。
 * @param beta_logits 与 alpha 等长的原始 beta 投影。
 * @param dt_bias 每头一个偏置。
 * @param negative_a 每头一个有限负数；GGUF 已保存 -exp(A_log)，不可再次变换。
 * @param math softplus 和 sigmoid 的数值配置，默认稳定公式。
 * @return 两组等长门控，或形状、参数和非有限数值错误。
 */
Result<DeltaGates>
delta_gates(std::span<const float> alpha, std::span<const float> beta_logits, std::span<const float> dt_bias,
            std::span<const float> negative_a, PointwiseMath math = PointwiseMath::stable);
/**
 * @brief 依次执行状态衰减、残差秩一更新及更新后状态投影。
 * @param shape 单序列词元、头数及维度。
 * @param q 已执行 L2 归一化的 [tokens, key_heads, head_dim] 查询。
 * @param k 已执行 L2 归一化的同形键。
 * @param v 连续布局 [tokens, value_heads, head_dim] 的值。
 * @param log_decay 连续布局 [tokens, value_heads] 的有限非正衰减对数。
 * @param beta 同形更新率，每项在 [0,1]。
 * @param initial_state 初始 [value_heads, value_coordinate, key_coordinate] 状态；由调用方初始化或续接。
 * @param reduction 点积配置；arm_fma16 同时对秩一状态更新使用显式 FMA，默认保留旧诊断路径。
 * @return 输出和最终状态，或参数、尺寸、数值错误；不修改任何输入。
 * @details 第 h 个 V 头使用 h % key_heads 的 Q/K；不得使用普通 GQA 连续分组。
 * 每步先令 S*=exp(g)，再计算 delta=(v-S*k)*beta，更新 S+=delta*k，输出 S*q/sqrt(head_dim)。
 * @note 不检查 Q/K 的范数是否接近 1；归一化属于调用方职责。不含输出门控归一化与投影。
 */
Result<DeltaOutput>
gated_delta(DeltaShape shape, std::span<const float> q, std::span<const float> k, std::span<const float> v,
            std::span<const float> log_decay, std::span<const float> beta, std::span<const float> initial_state,
            DotReduction reduction = DotReduction::sequential_f32);
} // namespace engine::cpu
