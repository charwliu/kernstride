/** @file
 * @brief 比较入口共用的必需检查点收集、实际数据保存和三态报告，不构造模型或GPU。
 */
#pragma once
#include <map>
#include <tuple>
#include "kernstride/attention.hpp"
#include "kernstride/comparison_fixture.hpp"

namespace engine::cli_compare {
/** Compare two independently captured bundles. Only the reference sets tolerances. */
json::Value compare_bundles(const validation::Fixture& reference, const validation::Fixture& actual);
/** @brief 一份原生逻辑张量，不依照参考反推实际形状。 */
struct ActualTensor {
    DType dtype = DType::f32;         ///< 实际原始存储类型。
    std::span<const std::byte> bytes; ///< 完整原始位，调用期间借用。
    std::vector<uint64_t> shape;      ///< 原生接口声明的逻辑形状。
    std::vector<std::string> axes;    ///< 原生轴顺序。
    json::Value metadata;             ///< KV全部索引字段；其他值为null。
};
/** @brief 独占一次固定样本的参考副本和必需项观察账本。
 * @note 构造前必须parse_fixture成功，随后样本及输入目录保持不变；该类不核验实际模型身份。
 */
class ComparisonRun {
    /** @brief 由位置/边界/层/公开阶段唯一确定的原生观察键。 */
    using Key = std::tuple<uint64_t, validation::CheckKind, uint32_t, std::string>;
    validation::Fixture fixture_;                               ///< 完整计划及显式门限的私有副本。
    std::filesystem::path output_;                              ///< 本次独占目录。
    std::vector<std::optional<std::vector<float>>> references_; ///< 已散列的完整参考副本。
    std::map<Key, size_t> indices_;                             ///< 原生边界至唯一必需检查。
    std::vector<json::Value> rows_;                             ///< 实际观察报告，未观察为null。
    std::vector<validation::Status> statuses_;                  ///< 每项当前判定。
    std::optional<std::string> first_failure_;                  ///< 实际观察顺序中的首个失败ID。
    uint64_t captured_bytes_ = 0;                               ///< 实际数组累计费用，默认不超过8GiB。
    /** @brief 保留完整实际原始位及独立描述文件后比较，不覆盖任何已有文件。
     * @param index 必需检查索引。 @param actual 实际原生张量。
     */
    void record(size_t index, const ActualTensor& actual);

public:
    /** @brief 完整读取所有参考后独占创建输出目录，格式/摘要错误不创建目录。
     * @param fixture 解析成功且尚未改变的样本。 @param output 新输出目录。
     * @throws Failure 输入、参考或独占创建错误。
     */
    ComparisonRun(validation::Fixture fixture, const std::filesystem::path& output);
    /** @brief 查询所有必需参考是否已就绪。 @return 缺失任一份为false。 */
    bool references_ready() const noexcept;
    /** @brief 查询该词元是否需要公开阶段观察器。 @param position 消费后位置。 @return 是否需要。 */
    bool wants_stages(uint64_t position) const;
    /** @brief 查询精确公开阶段，供设备回调避免下载未声明数组。
     * @param position 消费后位置。 @param layer 全局-1或实际层号。 @param name 公开阶段名。
     * @return 是否为必需观察边界。
     */
    bool wants_stage(uint64_t position, int32_t layer, std::string_view name) const;
    /** @brief 查询该层是否需要完整状态。 @param position 消费后位置。 @param layer 层号。 @return 是否需要。 */
    bool wants_state(uint64_t position, uint32_t layer) const;
    /** @brief 接收公开原生阶段；未声明边界忽略，重复必需边界拒绝。
     * @param position 消费后位置。 @param layer 全局-1或实际层号。 @param name 公开阶段。
     * @param values 完整F32逻辑视图。
     */
    void observe(uint64_t position, int32_t layer, std::string_view name, std::span<const float> values);
    /** @brief 接收完整返回词表。 @param position 消费后位置。 @param values 完整词表。 */
    void logits(uint64_t position, std::span<const float> values);
    /** @brief 先保存/比较所需词表，再核对一次真实消费的统一位置、健康状态和完整词表argmax。
     * @param expected_position 计划要求的消费后位置。 @param session_position 会话实际位置。
     * @param output_position 返回的实际位置。 @param healthy 会话是否健康。
     * @param selected 原生返回的最大值ID；未提供选择的logits API必须为空，不伪造设备ID。 @param vocabulary_size
     * 固定原生词表大小。
     * @param values 实际完整词表；非请求位置发生契约错误时也独占保留该数组。
     */
    void verify_step(uint64_t expected_position, uint64_t session_position, uint64_t output_position, bool healthy,
                     std::optional<uint32_t> selected, uint64_t vocabulary_size, std::span<const float> values);
    /** @brief 接收指定原生状态。 @param position 消费后位置。 @param layer 层号。
     * @param kind 明确状态边界。 @param actual 包含原始dtype/位、形状和元数据的实际值。
     */
    void state(uint64_t position, uint32_t layer, validation::CheckKind kind, const ActualTensor& actual);
    /** @brief 重新读取并校验原参考，成功不表示完整环境或模型后守卫已关闭。 */
    void verify_reference_post() const;
    /** @brief 汇总必需项，缺失观察/门限保持未验证；失败优先于未验证。
     * @return 仅检查点的数值/原生契约结果，不包含模型身份及运行终态。
     */
    validation::Status status() const noexcept;
    /** @brief 生成全部必需项和诊断；原生契约错误可在没有浮点门限时独立失败。
     * @return 自有报告；不发布清单、不声明模型已运行。
     */
    json::Value summary() const;
};
/** @brief 三态结果的稳定文本。 @param status 状态。 @return 静态名称。 */
std::string_view status_name(validation::Status status) noexcept;
/** @brief 共用比较工具入口。 @param argc 参数数。 @param argv 原始参数。
 * @return 通过0、比较失败1、未验证2、输入/执行/输出错误3。
 */
int compare_main(int argc, char** argv);
} // namespace engine::cli_compare
