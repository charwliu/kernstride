/** @file
 * @brief 可选主机生成计量，不改变后端算术、选择和停止协议。
 */
#pragma once
#include "kernstride/generation_selected.hpp"
#include "kernstride/json.hpp"

namespace engine {
/** @brief macOS进程账本快照；空字段表示内核未提供，不是零内存。
 * @note 峰值属于当前进程生命周期，不等于完整GPU/驱动物理峰值。
 */
struct GenerationMemory {
    int32_t kernel_status = 0;                       ///< task_info的原始返回码。
    uint32_t returned_words = 0;                     ///< 内核实际返回的natural_t数量。
    std::optional<uint64_t> resident_peak_bytes;     ///< 内核resident_size_peak。
    std::optional<uint64_t> footprint_peak_bytes;    ///< 非负ledger_phys_footprint_peak。
    std::optional<uint64_t> footprint_current_bytes; ///< 内核当前phys_footprint。
};
/** @brief 返回主机steady_clock纳秒读数，供差值计量，不表示UTC。
 * @return macOS单调时钟读数。 */
uint64_t generation_steady_nanoseconds() noexcept;
/** @brief 读取当前进程内存账本，逐字段检查内核返回长度。
 * @return 原始状态及实际可用字段；不创建GPU、轮询或分配模型缓存。 */
GenerationMemory generation_process_memory() noexcept;

/** @brief 一个已验证请求的显式计量器；必须串行且保持地址不变。
 * @details 构造时记录请求起点，generate仅调用一次，输出完整关闭后调用finish。
 * 失败不生成正常计量报告；不隐式重置或复用，不控制冷/热缓存。
 */
class GenerationMetrics {
public:
    using Clock = uint64_t (*)() noexcept;          ///< 可注入的单调纳秒读取器，不得抛出。
    using Memory = GenerationMemory (*)() noexcept; ///< 可注入的进程账本读取器，不得抛出。

private:
    Clock clock_;                     ///< 构造到finish保持有效的读取器。
    Memory memory_;                   ///< 仅输出关闭时调用一次。
    uint64_t request_start_ = 0;      ///< 构造时读数。
    uint64_t last_ = 0;               ///< 上一次读数，用于拒绝回退。
    uint64_t generation_start_ = 0;   ///< 生成循环之前的边界。
    uint64_t generation_end_ = 0;     ///< 成功生成循环返回后的边界。
    uint64_t prompt_tokens_ = 0;      ///< 实际提示词数量，包含BOS/模板。
    uint64_t consumed_ = 0;           ///< 实际成功返回的后端消费数。
    uint64_t selected_ = 0;           ///< 已通知的选择数，包含EOG。
    uint64_t emitted_ = 0;            ///< 正常结果中的非EOG发射ID数。
    uint64_t prefill_ns_ = 0;         ///< 提示词消费回调耗时之和。
    uint64_t decode_ns_ = 0;          ///< 提示之后消费回调耗时之和。
    uint64_t observer_ns_ = 0;        ///< 选择观察器耗时之和。
    std::optional<uint64_t> first_;   ///< 首个选择通知时间，早于显示/诊断观察。
    std::optional<uint64_t> visible_; ///< 首个非空可见输出成功刷出后的时间。
    bool reading_ = false;            ///< 拒绝注入时钟同步重入读取，不能覆盖首个可见时间。
    bool started_ = false;            ///< 已开始唯一生成循环。
    bool completed_ = false;          ///< 原生成循环正常返回。
    bool failed_ = false;             ///< 失败后不再发布正常计量。
    bool closed_ = false;             ///< finish已占用最终报告。
    /** @brief 读取并拒绝回退，不分配成功诊断。
     * @return 新的纳秒读数。 @throws Failure 时钟回退时invalid_argument。 */
    uint64_t read();
    /** @brief 装饰原同步生成，只有显式计量时增加回调包装。
     * @tparam Consumer 后端函数类型。 @tparam Observer 选择观察器类型。 @tparam Generate 原生成函数。
     * @param prompt 完整提示。 @param config 原配置。 @param consume 原后端。
     * @param observe 原观察器。 @param generate 原生成入口。 @param prefix 可选无输出头消费。
     * @return 原结果或计量契约错误。
     */
    template <class Consumer, class Observer, class Generate>
    Result<GenerationResult>
    run(std::span<const uint32_t> prompt, const GenerationConfig& config, const Consumer& consume,
        const Observer& observe, Generate generate, const PrefixGenerationConsumer& prefix = {});

public:
    /** @brief 在已验证请求开始时构造，不查询模型、GPU或内存。
     * @param clock 纳秒读取器。 @param memory 仅finish时读取内存。
     * @throws Failure 读取器为空时invalid_argument。 */
    explicit GenerationMetrics(Clock clock = generation_steady_nanoseconds, Memory memory = generation_process_memory);
    /** @brief 禁止复制计量状态。 @param other 原对象。 */
    GenerationMetrics(const GenerationMetrics& other) = delete;
    /** @brief 禁止复制赋值。 @param other 原对象。 @return 不可用。 */
    GenerationMetrics& operator=(const GenerationMetrics& other) = delete;
    /** @brief 禁止在回调借用期间移动地址。 @param other 原对象。 */
    GenerationMetrics(GenerationMetrics&& other) = delete;
    /** @brief 禁止移动赋值。 @param other 原对象。 @return 不可用。 */
    GenerationMetrics& operator=(GenerationMetrics&& other) = delete;
    /** @brief 执行原完整词表控制器并装饰消费/观察边界。
     * @param prompt 原提示。 @param config 原配置。 @param consume 原后端。 @param observe 原观察器。
     * @return 原选择/停止结果；失败保留原Error，不发布计量。 */
    Result<GenerationResult> logits(std::span<const uint32_t> prompt, const GenerationConfig& config,
                                    const GenerationConsumer& consume, const GenerationObserver& observe = {});
    /** @brief 执行原设备ID控制器；不要求下载或伪造词表。
     * @param prompt 原提示。 @param config 原配置。 @param consume 原后端。 @param observe 原观察器。
     * @param prefix 可选独立前缀消费，计入prefill时间及消费数。
     * @return 原选择/停止结果；失败保留原Error。 */
    Result<GenerationResult>
    selected(std::span<const uint32_t> prompt, const GenerationConfig& config,
             const SelectedGenerationConsumer& consume, const SelectedGenerationObserver& observe = {},
             const PrefixGenerationConsumer& prefix = {});
    /** @brief 记录整块prefix耗时并按真实成功行数计账，计入可选末批的全部行和耗时。
     * @param prompt 原提示。 @param config 限制。 @param consume 原选择。 @param prefix_chunk 整块消费。
     * @param chunk 最大行。 @param observe 通知。 @param tail 可选末批。 @return 真实生成结果。 */
    Result<GenerationResult>
    selected_chunked(std::span<const uint32_t> prompt, const GenerationConfig& config,
                     const SelectedGenerationConsumer& consume, const ChunkPrefixGenerationConsumer& prefix_chunk,
                     uint32_t chunk, const SelectedGenerationObserver& observe = {},
                     const ChunkTailGenerationConsumer& tail = {});
    /** @brief 非空可见文本已成功写入且刷出时通知；允许UTF-8尾部在生成结束后产生首字节。
     * @param bytes 本次可见字节数，零不读取时钟。
     * @throws Failure 尚未生成选择、已失败/关闭或时钟回退时拒绝。 */
    void visible_output(uint64_t bytes);
    /** @brief 输出全部成功关闭后生成唯一报告，并采样进程内存账本。
     * @param diagnostic_export 是否导出了诊断数组，必须和实际入口一致。
     * @return 精确纳秒/计数、分母明确的吞吐及可用内存字段；不声明正式性能验收通过。
     * @note 一次性操作，失败可能已终结记录器；不承诺重试或回滚生成/输出副作用。
     */
    Result<json::Value> finish(bool diagnostic_export = false);
};

/** @brief 可选计量的完整词表入口；空指针直接调用原函数，不读取计量时钟。
 * @param prompt 原提示。 @param config 原配置。 @param consume 原后端。 @param observe 原观察器。
 * @param metrics 显式记录器或空指针。 @return 原控制器结果或计量契约错误。 */
Result<GenerationResult> generate_greedy_measured(std::span<const uint32_t> prompt, const GenerationConfig& config,
                                                  const GenerationConsumer& consume, const GenerationObserver& observe,
                                                  GenerationMetrics* metrics);
/** @brief 可选计量的设备ID入口；空指针不增加时钟/词表读取。
 * @param prompt 原提示。 @param config 原配置。 @param consume 原后端。 @param observe 原观察器。
 * @param metrics 显式记录器或空指针。 @param prefix 可选独立前缀消费。
 * @return 原控制器结果或计量契约错误。 */
Result<GenerationResult>
generate_greedy_selected_measured(std::span<const uint32_t> prompt, const GenerationConfig& config,
                                  const SelectedGenerationConsumer& consume, const SelectedGenerationObserver& observe,
                                  GenerationMetrics* metrics, const PrefixGenerationConsumer& prefix = {});
} // namespace engine
