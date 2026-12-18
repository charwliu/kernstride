/** @file
 * @brief 固定数值样本的严格元数据、教师强制计划及带内容摘要的原始参考读取。
 */
#pragma once
#include <filesystem>
#include "kernstride/comparison.hpp"
#include "kernstride/container.hpp"

namespace engine::validation {
/** @brief 比较样本的明确检查边界。 */
enum class CheckKind {
    logits,      ///< 完整返回词表。
    stage,       ///< 公开观察器的完整F32连续视图。
    key,         ///< 提交后逻辑KV键。
    value,       ///< 提交后逻辑KV值。
    convolution, ///< Qwen递归层[8192,3]历史。
    ple,         ///< PLE ring with preceding tokens.
    verification, ///< Pre-commit candidate logits and acceptance tree.
    recurrent    ///< Qwen递归层[32,128,128]状态。
};
/** @brief 一份参考文件的明确内容身份，不认证发布者。 */
struct ReferenceFile {
    std::filesystem::path path; ///< 已相对样本目录解析的路径，或声明的绝对外部路径。
    std::string sha256;         ///< 完整小写SHA-256。
    uint64_t bytes = 0;         ///< 精确原始字节数。
    bool external = false;      ///< 是否由external_file指定。
    std::optional<std::filesystem::path> package_root = std::nullopt; ///< 包内边界，读取时核对真实路径仍在包内。
};
/** @brief 一个必需检查点；由成功解析后保持不变的Fixture持有。 */
struct Checkpoint {
    std::string id;                     ///< 样本内唯一检查名称。
    uint64_t position = 0;              ///< 从新会话开始消费后的1起始位置。
    CheckKind kind = CheckKind::logits; ///< 明确的原生边界。
    std::optional<uint32_t> layer;      ///< 层号；全局观察/词表为空。
    std::string stage;                  ///< 仅stage检查使用的公开观察名称。
    DType dtype = DType::f32;           ///< I8 (u8 raw bits), F32/F16/BF16。
    std::vector<uint64_t> shape;        ///< 完整原生逻辑形状。
    std::vector<std::string> axes;      ///< 与原生声明一致的轴语义。
    json::Value metadata;               ///< KV、PLE 和验证树原生元数据。
    ReferenceFile source;               ///< 原始参考内容身份。
    Policy policy;                      ///< 显式数值门限及掩码策略。
    std::string committed_logits_sha256{}; ///< verification 最后接受行对应的提交后词表摘要。
};
/** @brief 只包含已验证元数据的教师强制样本；尚未访问模型或参考文件。 */
struct Fixture {
    std::string architecture;            ///< Qwen4的内容标识。
    std::string execution_profile;       ///< 由模型适配器进一步匹配的明确数学身份。
    json::Value model_artifact;          ///< 严格files身份列表，模型适配器仍须核验实际完整产物。
    json::Value reference;               ///< 参考种类、实现、完整Git或清单SHA修订及数学说明。
    uint64_t capacity = 0;               ///< 1..131072消费容量。
    std::vector<uint32_t> input_ids;     ///< 从位置0开始的完整教师强制前缀，不插入特殊词元。
    std::vector<uint64_t> chunks{}; ///< End positions, exclusive.
    std::vector<Checkpoint> checkpoints; ///< 与required_checks精确对应的全部必需项。
};
/** @brief 元数据和原始数组读取预算，独立于GPU实际内存。 */
struct FixtureLimits {
    uint64_t max_checkpoints = 65536;                       ///< 必需检查数量上限。
    uint64_t max_array_bytes = uint64_t{1} << 30;           ///< 单份原始参考大小上限。
    uint64_t max_total_reference_bytes = uint64_t{8} << 30; ///< 全部声明参考的累计大小上限。
};
/** @brief 严格解析样本元数据，绑定固定架构形状、教师强制前缀和必需检查集合。
 * @param document 已由严格JSON解析器读取的完整样本。
 * @param fixture_path 样本的非空路径；包内file均相对其目录解析，不依赖后续工作目录。
 * @param limits 明确资源预算。
 * @return 元数据；未知版本/架构/数据类型为unsupported，格式错误拒绝，不访问模型/原始参考。
 * @note 成功不表示模型或参考已校验，不表示数值通过，也不认证参考独立性。
 */
Result<Fixture>
parse_fixture(const json::Value& document, const std::filesystem::path& fixture_path, const FixtureLimits& limits = {});
/** @brief 从完整普通文件副本校验长度及SHA后解码F32载体，保留原dtype供调用方核对。
 * @param checkpoint 明确指定原始存储、完整形状和内容身份的检查点。
 * @param max_bytes 本次单份原始读取预算。
 * @return 完整参考，缺失文件为成功nullopt，调用方须记录未验证；摘要/长度/类型不符为输入错误。
 * @note 文件副本先完整读取再散列、解码，后续比较不借用可变文件映射；不接受最终路径符号链接。
 * F16/BF16有限值和符号零的扩展是一一对应，NaN仍由数值策略拒绝。
 */
Result<std::optional<std::vector<float>>>
load_reference(const Checkpoint& checkpoint, uint64_t max_bytes = uint64_t{1} << 30);
/** @brief 对完整固定字节视图计算SHA-256，供样本外部锚和实际捕获共用。
 * @param bytes 调用期间保持不变的完整字节。
 * @return 小写完整摘要；SDK或分配错误返回结构化失败，不认证发布者。
 */
Result<std::string> content_sha256(std::span<const std::byte> bytes);
} // namespace engine::validation
