/**
 * @file
 * @brief 统一生成工具的拥有型请求与严格参数检查，不访问模型或设备。
 */
#pragma once
#include <filesystem>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include "kernstride/error.hpp"
#include "kernstride/json.hpp"
#include "kernstride/qwen4_model.hpp"

namespace engine::cli {

inline constexpr size_t prompt_byte_limit = 16 * 1024 * 1024;
inline constexpr char prompt_error[] = "Prompt must be UTF-8 within 16 MiB";
inline bool valid_prompt(std::string_view text, size_t used = 0) {
    return used <= prompt_byte_limit && text.size() <= prompt_byte_limit - used && json::valid_utf8(text);
}

/** @brief 统一入口允许的显式执行后端。 */
enum class GenerationBackend {
    cpu,  ///< 显式主机执行。
    metal ///< 模型的正式 Metal 后端。
};

/** @brief 文本是否先应用模型固定单轮模板。 */
enum class InputMode {
    raw, ///< 保持原始文本，不应用聊天模板。
    chat ///< 使用对应模型固定的单轮用户模板。
};
/** @brief 参数完整验证后交给架构适配器的请求，不借用argv内存。 */
struct GenerationRequest {
    std::filesystem::path model;                            ///< 待按内容检查的模型源。
    std::filesystem::path output;                           ///< 尚不存在的输出目录。
    std::string prompt;                                     ///< 原始UTF-8输入，不隐式套用模板。
    uint64_t capacity = 4096;                               ///< 最大消费位置，包含提示词。
    uint64_t max_tokens = 32;                               ///< 最大选择数，包含最终EOG。
    GenerationBackend backend = GenerationBackend::metal;   ///< 默认设备执行，不自动回退。
    InputMode input_mode = InputMode::raw;                  ///< 默认原始文本。
    bool metrics = false;                                   ///< 显式记录主机时间和进程内存；默认不计量。
    bool trace = false;                                     ///< 显式诊断导出。
    bool conversation = false;                              ///< run 使用聊天模板，bench 写入输出目录。
    bool single_turn = false;                               ///< 位置提示或管道输入只提交一次。
    bool local_options = false;                             ///< 指定了进程内执行参数，包括显式默认值。
    std::map<size_t, std::pair<uint64_t, uint64_t>> video_ranges; ///< 按 parts 下标关联半开微秒区间。
    std::vector<std::pair<std::string, std::string>> parts; ///< 有序的文本和媒体参数。
    bool mtp = false;                                       ///< Qwen4 官方快照的单词元 MTP 草稿验证。
    std::optional<Qwen4KvFormat> kv_format;
    std::optional<uint32_t> verify_rows;
    bool learn_lookup = false;
    std::filesystem::path draft_model; ///< Qwen4 DFlash2 的 BF16 Safetensors 草稿目录。
};
/** @brief 解析不含程序名的完整参数；重复、未知和不完整选项均拒绝。
 * @param arguments bench 或 run、模型位置及其选项；不访问文件系统、模型、tokenizer或GPU。
 * @return 拥有参数字节的请求，或指定的参数/资源错误。 */
Result<GenerationRequest> parse_generation_request(std::span<const std::string_view> arguments);
} // namespace engine::cli
