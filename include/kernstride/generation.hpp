/** @file
 * @brief 同步贪心生成控制；不包含分词、模板或文本解码。 */
#pragma once

#include <functional>
#include <optional>
#include <span>
#include <vector>

#include "kernstride/error.hpp"

namespace engine {

/** @brief 正常生成停止原因；计算或输出失败通过 Error 返回。 */
enum class StopReason {
    eos,
    max_tokens,
    context_limit
};

/** @brief 返回停止原因的稳定名称。 @param reason 原因。 @return 静态名称；非法枚举返回 unknown。 */
std::string_view stop_reason_name(StopReason reason) noexcept;

/** @brief 严格解析 ASCII 十进制正整数。 @param text 不含符号或空白的输入。 @return 数值或 invalid_argument。 */
Result<uint64_t> parse_positive_count(std::string_view text);

/** @brief 验证完整有限 logits 并取最大值，平局取小 ID。 @param logits 完整非空词表。 @return ID 或数值/形状错误。 */
Result<uint32_t> greedy_token(std::span<const float> logits);

/** @brief 后端成功消费一个输入词元的结果。 */
struct GenerationStep {
    std::vector<float> logits;  ///< 请求 logits 时必须提供完整词表；未请求时允许为空。
    uint64_t next_position = 0; ///< 从空会话开始，必须每次严格递增一。
};

/** @brief 生成配置；调用期间不可修改。 */
struct GenerationConfig {
    uint32_t vocab_size = 0;              ///< 完整词表大小。
    uint64_t capacity = 0;                ///< 可消费的总位置数；控制层不强加模型专属的全局上限。
    uint64_t max_tokens = 0;              ///< 最多选择数，包含结束词元，必须为正。
    std::span<const uint32_t> end_tokens; ///< 固定 profile 的 EOG 集合；不能重复或超出词表，允许空集合。
};

/** @brief 传给观察器的只读选择信息。 */
struct GenerationSelection {
    uint64_t index = 0;             ///< 零起始选择序号。
    uint32_t token = 0;             ///< 本轮选中 ID，尚未回写模型。
    bool is_eog = false;            ///< 是否属于本 profile 的 EOG。
    uint64_t consumed_count = 0;    ///< 产生本轮 logits 时已消费数。
    std::optional<StopReason> stop; ///< 本轮正常停止原因；空值表示需要继续消费选中 ID。
    std::span<const float> logits;  ///< 借用完整词表，仅在回调内有效。
};

/** @brief 完整的正常生成结果；错误时不返回伪装的正常停止。 */
struct GenerationResult {
    std::vector<uint32_t> selected_ids;       ///< 包含最终选中的 EOG（若有）。
    std::vector<uint32_t> emitted_ids;        ///< 交给后续字节解码器的非 EOG ID；不等于已消费数或可见字符数。
    uint64_t consumed_count = 0;              ///< 提示词长度加选择数减一。
    StopReason stop = StopReason::max_tokens; ///< 优先级为 eos、max_tokens、context_limit。
};

/**
 * @brief 后端消费函数；参数为输入 ID 和是否需要 logits。
 * @note 后端在调用前必须为空；控制层不负责回滚、重置或并发保护。
 */
using GenerationConsumer = std::function<Result<GenerationStep>(uint32_t, bool)>;

/** @brief 同步观察选择；包括 EOG，显示层必须依据 is_eog 排除结束标记。 */
using GenerationObserver = std::function<void(const GenerationSelection&)>;

/**
 * @brief 从空后端消费提示词并执行同步贪心生成。
 * @param prompt 完整显式提示词；全部 ID 在第一次后端调用前验证，提示中的 EOG 正常消费。
 * @param config 容量、输出上限、词表和 EOG 配置。
 * @param consume 后端函数；预填充仅最后一个词元请求 logits。
 * @param observe 可选选择观察器，可用于诊断或增量解码。
 * @return 正常结果或错误；任一后端/观察错误立即停止，不再消费后续词元。
 * @note 不消费最终选中的词元。后端和观察器可能已产生副作用；错误时调用方须丢弃或重置后端。
 * 正常结束同样不提供隐式续写，调用方须清楚最后一个选择尚未进入状态。
 */
Result<GenerationResult> generate_greedy(std::span<const uint32_t> prompt, const GenerationConfig& config,
                                         const GenerationConsumer& consume, const GenerationObserver& observe = {});
} // namespace engine
