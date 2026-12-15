/** @file
 * @brief 由后端提供贪心ID的生成控制，不要求回读完整词表。 */
#pragma once
#include "kernstride/generation.hpp"

namespace engine {
/** @brief 后端已完成消费并提交状态的结果，选择可来自设备。 */
struct SelectedGenerationStep {
    uint32_t token = 0;         ///< 请求选择时有效的贪心ID；后端负责有限性及最小ID平局规则。
    uint64_t next_position = 0; ///< 空后端起始，每次消费严格递增一。
};
/** @brief 无词表的同步选择通知，不提供伪造的logits。 */
struct SelectedGenerationSelection {
    uint64_t index = 0;             ///< 零起始选择序号。
    uint32_t token = 0;             ///< 尚未回写模型的选择ID。
    bool is_eog = false;            ///< 是否属于配置的结束集合。
    uint64_t consumed_count = 0;    ///< 产生该选择时已消费数。
    std::optional<StopReason> stop; ///< 正常停止原因，空值表示下一次将消费选择ID。
};
/** @brief 消费输入ID并按第二参数决定是否请求选择；非末尾提示不使用选择。
 * @note 后端必须初始为空；后端负责贪心数值计算，控制层只验证ID和位置契约。 */
using SelectedGenerationConsumer = std::function<Result<SelectedGenerationStep>(uint32_t, bool)>;
/** @brief 真正不执行选择的前缀消费，只返回成功提交的新位置；不构造占位ID。 */
using PrefixGenerationConsumer = std::function<Result<uint64_t>(uint32_t)>;
/** @brief 消费非空连续prefix批，仅返回整块成功位置；不得自行计算选择。
 * @note 后端自行实现真正batch，控制器不将逐词元prefix包装成此能力。 */
using ChunkPrefixGenerationConsumer = std::function<Result<uint64_t>(std::span<const uint32_t>)>;
/** @brief 消费最终提示批，只选择末行，返回整批成功位置。 */
using ChunkTailGenerationConsumer = std::function<Result<SelectedGenerationStep>(std::span<const uint32_t>)>;
/** @brief 同步通知包括EOG的每次选择，任何异常立即中断后续消费。 */
using SelectedGenerationObserver = std::function<void(const SelectedGenerationSelection&)>;
/** @brief 从空后端生成，接受设备贪心ID且不读取或构造词表。
 * @param prompt 显式提示；所有ID在第一次后端调用前验证，提示中的EOG正常消费。
 * @param config 词表、容量、选择数上限和EOG集合。
 * @param consume 后端消费及可选选择函数；预填充只有末尾请求选择。
 * @param observe 可选同步观察器；没有词表视图。
 * @param prefix 可选无输出头前缀消费者，仅用于前P-1项；为空保持原消费合同。
 * @return 选择/输出ID、已消费数和正常停止原因，或原始执行错误。
 * @note 停止优先级为EOG、选择数上限、容量；最终选择不回写模型。
 * 失败可能已有后端或文本副作用，调用方必须丢弃或重置后端；不隐式恢复或续写。 */
Result<GenerationResult>
generate_greedy_selected(std::span<const uint32_t> prompt, const GenerationConfig& config,
                         const SelectedGenerationConsumer& consume, const SelectedGenerationObserver& observe = {},
                         const PrefixGenerationConsumer& prefix = {});
/** @brief 以批接口消费提示；可选末批选择回调，否则末提示使用单词元入口。
 * @param prompt 完整输入，所有ID在首个调用前验证。 @param config 原停止和容量合同。
 * @param consume 单词元选择。 @param prefix_chunk 非空整块提交函数。
 * @param chunk 最大批行数，可为 1、8 或 32 至 4096 的二次幂。 @param observe 同步选择通知。
 * @param tail 可选最后一批消费和选择；decode仍走单词元入口。
 * @return 原选择/停止结果，任何失败不继续调用后端。
 */
Result<GenerationResult>
generate_greedy_selected_chunked(std::span<const uint32_t> prompt, const GenerationConfig& config,
                                 const SelectedGenerationConsumer& consume,
                                 const ChunkPrefixGenerationConsumer& prefix_chunk, uint32_t chunk,
                                 const SelectedGenerationObserver& observe = {},
                                 const ChunkTailGenerationConsumer& tail = {});
} // namespace engine
