/**
 * @file
 * @brief 固定 Qwen GGUF 词元字节解码与可重置的增量 UTF-8 显示转换。 */
#pragma once

#include <span>
#include "kernstride/container.hpp"

namespace engine {

/**
 * @brief 反转 GPT-2 ByteLevel 的 256 字节字母表。
 * @param encoded 词表中的合法编码字符串。
 * @return 原始字节（可含
 * NUL/非法 UTF-8），或格式错误。
 */
Result<std::string> decode_bytelevel_piece(std::string_view encoded);

/**
 * @brief 控制词元的显式渲染策略；EOG 过滤仍由生成循环负责。
 */
enum class SpecialTokenRendering {
    literal,     ///< 输出词表中的标记字符串，保留非 EOG 协议标记。
    omit_control ///< 不输出 control 类型；user-defined 仍按字面量输出。
};

/** @brief 自有固定 Qwen GGUF 或 MLX 字节解码表；不包含编码、预分词或模板。 */
class QwenPieceDecoder {
    friend class QwenTokenizer;
    /** @brief 已拥有的字节片段与词元类型。 */
    struct Piece {
        std::string bytes; ///< 反映固定参考的原始片段，unused 为空。
        uint32_t type = 0; ///< GGUF normal/control/user-defined/unused。
    };
    std::vector<Piece> pieces_;
    QwenPieceDecoder() = default;

public:
    /**
     * @brief 从已解析元数据建立独立解码表。
     * @param metadata 固定 gpt2/qwen4 GGUF 元数据。
     * @return 解码器或不支持/格式错误。
     */
    static Result<QwenPieceDecoder> from_metadata(const json::Value& metadata);

    /**
     * @brief 从 GGUF、tiktoken.model 或 tokenizer-compat/tokenizer.json 建立解码表。
     * @param path 固定模型文件。
     * @return 独立解码表。
     */
    static Result<QwenPieceDecoder> load(const std::filesystem::path& path);

    /**
     * @brief 取得原始字节片段。
     * @param id 词元 ID。
     * @param rendering 控制标记策略。
     * @return 借用片段，解码器不移动/销毁前有效；非法 ID 返回错误。
     */
    [[nodiscard]]
    Result<std::string_view> piece(uint32_t id, SpecialTokenRendering rendering = SpecialTokenRendering::literal) const;
    /** @brief 返回此解码器对应的模型结束词元。 */
    std::span<const uint32_t> model_end_tokens() const noexcept;
};

/**
 * @brief 将跨词元字节片段转换为合法 UTF-8 显示文本。
 * @details 保留最多三个尚未完整的字节；错误按 maximal-subpart 替换为 U+FFFD。
 * 非最终 ED A0..BF 两字节前缀暂缓判错，保持固定 Python 增量参考的输出时机。
 * 本类不保存原始流，调用方应另存字节；不识别模型 EOG 或协议标记。
 * 调用失败不修改缓存；会话必须串行使用。
 */
class IncrementalUtf8 {
    std::string pending_;
    bool finished_ = false;

    /**
     * @brief 转换输入并在成功后提交状态。
     * @param bytes 原始字节。
     * @param final 是否结束。
     * @return 本次可显示片段。 */
    Result<std::string> convert(std::string_view bytes, bool final);

public:
    /**
     * @brief 追加字节，保留不完整序列。
     * @param bytes 可含任意字节。
     * @return 本次显示文本；finish 后拒绝追加。
     */
    Result<std::string> push(std::string_view bytes);

    /**
     * @brief 对截断尾部执行替换并标记结束；重复调用返回空文本。
     * @return 最终显示片段。
     */
    Result<std::string> finish();

    /** @brief 丢弃尾部、恢复空且未结束的状态。 */
    void reset() noexcept;

    /**
     * @brief 查询尚未输出的原始字节数。
     * @return 范围 0..3。
     */
    [[nodiscard]]
    size_t pending_bytes() const noexcept;

    /**
     * @brief 查询是否已正常收尾。
     * @return finish 成功后为 true。
     */
    [[nodiscard]]
    bool finished() const noexcept;
};
} // namespace engine
