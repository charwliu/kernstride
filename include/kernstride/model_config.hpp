/**
 * @file
 * @brief 固定模型配置、逐层计划与结构诊断清单。
 */
#pragma once
#include <array>

#include "kernstride/container.hpp"

namespace engine {

/** @brief 结构检查输出的逐层计算类别。 */
enum class LayerKind {
    full_attention,    ///< 完整上下文注意力层。
    gated_delta,       ///< Qwen 的门控 Delta 层。
    sparse_attention  ///< Qwen4 的分块索引注意力层。
};

/** @brief Qwen4-35B-A3B 固定文本配置。 */
struct Qwen4MoeConfig {
    uint64_t hidden = 2048;        ///< 语言模型隐藏宽度。
    uint64_t layers = 40;          ///< 主模型解码层数。
    uint64_t vocab = 248320;       ///< 词表大小。
    uint64_t streams = 4;          ///< Hyper-Connections 残差流数。
    uint64_t sparse_budget = 2048; ///< 稀疏注意力选取的完整块词元数。
    uint64_t context = 1048576;   ///< 权重元数据中的最大上下文长度。
    std::array<uint64_t, 3> ngram_multipliers{}; ///< 三个历史位置的哈希乘数。
    std::array<uint64_t, 16> ngram_offsets{}, ngram_sizes{}; ///< 各 N-gram 头在总表中的范围。
    uint64_t ngram_shard_rows = 0; ///< 官方权重每个 N-gram 分片的行数。
    float ngram_scale = 1; ///< MLX N-gram 输出尺度。
};

/**
 * @brief 已通过当前固定配置结构检查的模型描述。
 * @note 此对象没有执行整模型前向、分词或文本生成，也不自动证明文件身份。
 */
struct Model {
    Qwen4MoeConfig config; ///< 与已识别架构匹配的固定配置。
    std::vector<LayerKind> layer_plan;                                    ///< 按模型层序排列的计算类别。
    Container weights;                                                    ///< 已校验目录及其共享权重映射。
    json::Value sidecar;      ///< Safetensors 的 config.json；GGUF 输入保持默认 null。
    std::string architecture; ///< 已识别的固定模型架构。
    size_t text_tensors = 0;  ///< 已匹配固定文本配置的张量数量。
    std::map<std::string, Tensor, std::less<>> qwen_text_views{}; ///< Qwen Safetensors 文本权重的 K 连续视图。
};

/** @brief Capabilities derived from the bound tensor inventory, before device creation. */
struct ModelDescriptor {
    std::string architecture, format;
    uint64_t context, layers, hidden, vocabulary, bits, group_size;
    bool metal_graph, mtp, dflash2;
    json::Value describe() const;
};
ModelDescriptor describe_model(const Model& model);

/**
 * @brief 读取模型并执行当前已实现的固定架构及张量结构检查。
 * @param source 模型分片目录、Hugging Face 缓存根目录或受支持的 GGUF 文件。
 * @return 已检查的模型描述；未知架构、配置变体、目录或形状错误返回失败。
 * @note 根据目录与文件选择读取路径，并从内容识别架构；不按文件名猜测架构。
 */
Result<Model> inspect_model(const std::filesystem::path& source);

/**
 * @brief 导出文件、张量、轴序、类型统计及逐层计划的诊断清单。
 * @param model 由 inspect_model() 成功返回、内容未被修改的模型。
 * @param hash_files 为 true 时顺序读取所有权重文件并计算 SHA-256。
 * @return 独立的 JSON 清单；文件身份与推理状态默认均为未验证。
 * @throws Failure 尺寸运算溢出或哈希处理失败；分配失败可抛出 bad_alloc。
 * @note 计算哈希不等于核验文件身份；预期清单比较由 verify_weight_identity() 完成。
 */
json::Value model_manifest(const Model& model, bool hash_files = false);
} // namespace engine
