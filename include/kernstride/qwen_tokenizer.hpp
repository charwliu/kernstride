/**
 * @file
 * @brief 固定Qwen GGUF的Qwen4 Unicode切分、ByteLevel BPE及非思考单轮模板。
 */
#pragma once
#include <functional>
#include <memory>
#include "kernstride/container.hpp"

namespace engine {
/**
 * @brief 无外部分词运行库的固定GGUF编码器，不实施HF profile的NFC归一化。
 * @details 不自动插入BOS/EOS；默认把control标记视为普通文本。
 * 分类绑定固定llama.cpp行为表；UTF-8非法时拒绝，不替换或截断。实例不可变，调用可并发。
 */
class QwenTokenizer {
    struct Impl;
    std::shared_ptr<const Impl> impl_;
    explicit QwenTokenizer(std::shared_ptr<const Impl> impl);

public:
    static constexpr size_t max_text_bytes = 16 * 1024 * 1024;

    /**
     * @brief 从固定元数据创建拥有全部表的编码器。
     * @param metadata gpt2/qwen4 GGUF 元数据。
     * @return 编码器或配置/格式/预算错误；调用方另验文件身份。
     */
    static Result<QwenTokenizer> from_metadata(const json::Value& metadata);

    /**
     * @brief 读取 GGUF 元数据或模型目录的词表，不展开权重。
     * @param path 受支持的模型文件或目录。
     * @return 编码器或错误。 */
    static Result<QwenTokenizer> load(const std::filesystem::path& path);

    /// 一个连续输出段的最少词元数。只保存最长词元所需的后缀和前缀代价。
    class MinimumTokens {
        std::string suffix_;
        std::vector<size_t> costs_{0};

    public:
        /// 追加任意分片的显示字节。整个段须使用同一个词表。
        void push(const QwenTokenizer& tokenizer, std::string_view bytes);
        /// 返回当前下限。包含 UTF-8 替换字符时按词表片段的解码结果估计。
        size_t count() const { return costs_.back(); }
    };

    /// 读取 Qwen3-VL 的普通字节词表。调用方处理 NFC 和模板标记。
    static Result<QwenTokenizer> load_qwen3_vl(const std::filesystem::path& processor);

    /**
     * @brief 按固定词表编码合法UTF-8，不归一化、不自动加边界词元。
     * @param text 原始文本。
     * @param recognize_control 是否识别control标记。
     * @return 完整IDs；16MiB总文本和1MiB单个BPE片段预算，不按模型容量截断。
     */
    [[nodiscard]]
    Result<std::vector<uint32_t>> encode(std::string_view text, bool recognize_control = false) const;

    /** @brief 编码期间周期调用 probe。中断异常传回请求方，不拆分词元或控制标记。 */
    [[nodiscard]]
    Result<std::vector<uint32_t>> encode_interruptibly(std::string_view text, bool recognize_control,
                                                       const std::function<void()>& probe) const;

    /**
     * @brief 对普通文本执行固定Qwen4切分，忽略特殊标记扫描。
     * @param text 合法UTF-8。
     * @return 原始字节片段，不进行ByteLevel显示替换。
     */
    [[nodiscard]]
    Result<std::vector<std::string>> pretokenize(std::string_view text) const;

    /**
     * @brief 固定无system/tools/视觉的单轮用户模板，禁用思考并添加生成提示。
     * @param content 用户 UTF-8。Qwen4 保留正文。
     * @return 完整模板字节。Qwen4 应通过 encode_user_prompt 区分正文和协议标记。
     */
    [[nodiscard]]
    Result<std::string> user_prompt(std::string_view content) const;

    /** @brief 按模型的单轮模板编码文本，Qwen4 正文中的控制标记按普通字节处理。 */
    Result<std::vector<uint32_t>> encode_user_prompt(std::string_view content) const;
};
} // namespace engine
