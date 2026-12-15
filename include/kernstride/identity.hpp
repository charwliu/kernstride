/**
 * @file
 * @brief 权重文件与预期身份清单的比较接口。
 */
#pragma once

#include "kernstride/model_config.hpp"

namespace engine {

/**
 * @brief 将已计算的权重文件哈希与保留的预期清单逐项比较。
 * @param computed model_manifest(model, true) 生成的清单，须声明 hashes_computed 为 true。
 * @param expected files 清单，或包含 primary_artifacts.qwen 的 GGUF 锁定文档。
 * @return 文件数量、基名、字节数和 SHA-256 全部匹配时成功，否则返回结构化错误。
 * @details 预期文件名必须是不含NUL、不带目录的唯一基名；SHA-256 须为 64 位小写十六进制。
 * 函数仅比较清单，不重新读取权重或修改传入的清单。
 * @note 只核验权重文件；config、tokenizer 等辅助文件身份不在此接口范围内，完整产物可使用verify_artifact_identity。
 */
Result<void> verify_weight_identity(const json::Value& computed, const json::Value& expected);

/** @brief 读取实际内容并核验固定架构的完整产物，返回带明确身份范围的清单。
 * @param model inspect_model成功返回的模型，输入文件、映射与路径在检查期间必须保持不变。
 * @param expected files 清单，或包含 primary_artifacts.qwen 的 GGUF 锁定文档。
 * @return 全部权重及所需侧文件身份一致时的完整诊断清单，否则返回错误。
 * @details Qwen4 GGUF 核验整文件。Safetensors 核验同目录的各分片与文本入口使用的配置、索引和分词器。
 * 侧文件先于权重哈希检查。
 * 其他架构明确拒绝；不改变旧verify_weight_identity的只比较权重语义。
 * @note 仅证明本次内容与调用方提供清单一致，不证明清单发布者、推理数值、文件未来不可变或模型会话绑定。 */
Result<json::Value> verify_artifact_identity(const Model& model, const json::Value& expected);
} // namespace engine
