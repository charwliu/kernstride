/** @file
 * @brief 固定数值样本的显式判定、完整F32张量诊断及稳定词表统计，不初始化模型或设备。
 */
#pragma once
#include <optional>
#include <span>
#include <string_view>
#include <vector>
#include "kernstride/error.hpp"

namespace engine::validation {
/** @brief 完整词表F64诊断的数学身份；报告须与实际log_softmax实现共同记录。 */
inline constexpr std::string_view log_softmax_math_profile = "cpu-f64-max-shift-neumaier-tail-log1p-v2";
/** @brief 数值判定状态；缺少冻结门限时不能报告通过。 */
enum class Status {
    passed,    ///< 已提供门限且每项都符合要求。
    failed,    ///< 已提供门限且至少一项不符合要求。
    unverified ///< 没有门限；诊断值不构成数值验收。
};
/** @brief 明确的有限值比较方式。 */
enum class Mode {
    bitwise,          ///< 比较原始F32位，正负零也区分。
    absolute_relative ///< 每项满足abs(a-r)<=atol+rtol*abs(r)。
};
/** @brief 非有限值规则；NaN在所有配置下均不通过。 */
enum class Infinity {
    reject,        ///< 任意无穷值均不通过。
    matching_masks ///< 仅双方相同位置、相同符号的无穷值可通过。
};
/** @brief 样本显式提供的判定门限；bitwise要求atol/rtol均为零。 */
struct Threshold {
    Mode mode = Mode::bitwise; ///< 具体比较方式。
    double atol = 0;           ///< 非负有限绝对门限。
    double rtol = 0;           ///< 非负有限相对门限。
};
/** @brief 调用方明确提供的样本策略；默认状态为未验证。 */
struct Policy {
    std::optional<Threshold> threshold;   ///< 缺失时仅计算诊断，不使用隐式门限。
    Infinity infinity = Infinity::reject; ///< 是否允许匹配的无穷掩码。
};
/** @brief 带明确逻辑形状和轴语义的F32借用视图。
 * @note 本接口只比较F32。F16/BF16原始状态及其布局身份须由对应采集器另行检查。
 * rank0表示单个标量；其他维度必须为正，轴名非空、无NUL且不重复。
 */
struct TensorView {
    std::span<const float> values;          ///< 完整连续逻辑数据，不是抽样切片。
    std::span<const uint64_t> shape;        ///< 与values元素数精确一致。
    std::span<const std::string_view> axes; ///< 与shape一一对应的轴语义。
};
/** @brief 首个未通过项的原因。 */
enum class Reason {
    bits,      ///< 原始位不同，可能只是零符号。
    tolerance, ///< 显式绝对/相对门限不满足。
    nonfinite  ///< NaN、被拒绝的无穷或掩码位置/符号不符。
};
/** @brief 完整张量中首个未通过项，索引使用声明的连续逻辑顺序。 */
struct Mismatch {
    size_t index = 0;             ///< 零起始元素号。
    Reason reason = Reason::bits; ///< 明确的判定失败原因。
};
/** @brief 所有元素的完整检查及诊断；误差统计仅含双方均有限的元素对。
 * @note 最大相对误差使用abs(a-r)/max(abs(r),最小正F32正规数)，只作诊断。
 * RMSE以固定顺序F64显式fma累加平方，再开方，不替代逐元素门限。
 */
struct Report {
    Status status = Status::unverified;           ///< 完整张量的判定结果。
    size_t elements = 0;                          ///< 全部比较元素数。
    size_t finite_pairs = 0;                      ///< 双方均有限的元素对数。
    size_t actual_nan = 0;                        ///< 实际数据NaN数。
    size_t reference_nan = 0;                     ///< 参考数据NaN数。
    size_t actual_infinity = 0;                   ///< 实际数据无穷数。
    size_t reference_infinity = 0;                ///< 参考数据无穷数。
    size_t failed_elements = 0;                   ///< 有门限时的失败数；缺门限时保持零，不表示已通过。
    std::optional<size_t> first_bit_difference;   ///< 原始位首次不同，允许误差内也会记录。
    std::optional<Mismatch> first_failure;        ///< 有门限时的首次失败。
    std::optional<size_t> maximum_absolute_index; ///< 最大绝对误差首个位置；没有有限对时为空。
    std::optional<double> maximum_absolute_error; ///< 有限对最大绝对误差。
    std::optional<double> maximum_relative_error; ///< 有零值保护的相对误差诊断。
    std::optional<double> rmse;                   ///< 有限对均方根误差；没有有限对时为空。
};
/** @brief 检查双方完整形状/轴语义后逐元素比较，返回明确判定和完整诊断。
 * @param actual 引擎实际F32逻辑数据。 @param reference 固定参考F32逻辑数据。
 * @param policy 样本显式门限及无穷掩码策略。
 * @return 报告；形状/轴/策略非法为invalid_argument，尺寸或门限计算溢出为overflow；非最近偶数模式拒绝。
 * @note 缺门限始终返回unverified，同时仍记录全部非有限数量和有限误差。
 * 不核验样本身份、模型、参考修订或文件SHA，不等同完整engine-compare工具。
 */
Result<Report> compare(TensorView actual, TensorView reference, const Policy& policy = {});

/** @brief 用F64稳定log-softmax诊断完整F32词表，先减最大值再归一化。
 * @param logits 完整非空词表。 @param allow_negative_infinity 是否允许显式负无穷掩码。
 * @return 全部F64 logprob；NaN/正无穷/全掩码拒绝，未允许的负无穷及非最近偶数模式亦拒绝。
 * @note logprob直接计算(x-max)-log(sum_exp)，避免极端有限logit被exp下溢伪成负无穷。
 * 最大值项1单独保留，其余指数项补偿求和后用log1p归一化，保留可表示的微小负logprob。
 */
Result<std::vector<double>> log_softmax(std::span<const float> logits, bool allow_negative_infinity = false);

/** @brief 词表最高候选及同一完整词表上的稳定logprob。 */
struct Candidate {
    uint64_t token = 0; ///< 原始零起始词元ID。
    float logit = 0;    ///< 原始有限F32 logit或明确允许的负无穷掩码。
    double logprob = 0; ///< 完整词表F64稳定log-softmax结果。
};
/** @brief 按logit降序、完全平局最小ID返回候选，不把不同零符号当作不同分数。
 * @param logits 完整词表。 @param count 非零且不大于词表大小的候选数。
 * @param allow_negative_infinity 是否允许负无穷掩码。
 * @return 完整归一化后的前count项，不截断归一化域。
 */
Result<std::vector<Candidate>>
top_candidates(std::span<const float> logits, size_t count, bool allow_negative_infinity = false);
} // namespace engine::validation
