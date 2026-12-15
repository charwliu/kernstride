/**
 * @file
 * @brief Qwen 模型配置的张量绑定、结构检查及清单导出。
 */
#include "kernstride/model_config.hpp"
#include "qwen4.hpp"
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#include <CommonCrypto/CommonDigest.h>

#include <algorithm>

namespace engine {
namespace {

    /**
     * @brief 将下层 Result 转为当前结构检查流程中的值或 Failure。
     * @tparam T 成功值类型。
     * @param value 下层检查结果。
     * @return 转移出的成功值。
     */
    template <class T>
    T unwrap(Result<T> value) {
        if (!value) {
            fail_owned(std::move(value).error());
        }
        return std::move(*value);
    }

    /**
     * @brief 使用 macOS SDK 的 SHA-256 按 16 MiB 分块计算文件哈希。
     * @param file 在计算期间保持内容不变的映射文件。
     * @return 64 个小写十六进制字符。
     * @throws Failure 哈希初始化或更新失败。
     */
    std::string digest(const MappedFile& file) {
        CC_SHA256_CTX ctx;
        require(CC_SHA256_Init(&ctx) == 1, ErrorCode::io, "SHA256 init failed");
        for (uint64_t pos = 0; pos < file.size();) {
            const auto n = std::min<uint64_t>(file.size() - pos, 16 * 1024 * 1024);
            auto bytes = file.slice(pos, n);
            require(CC_SHA256_Update(&ctx, bytes.data(), static_cast<CC_LONG>(n)) == 1,
                    ErrorCode::io,
                    "SHA256 update failed");
            pos += n;
        }
        unsigned char bytes[CC_SHA256_DIGEST_LENGTH];
        CC_SHA256_Final(bytes, &ctx);
        std::string out;
        for (auto c : bytes) {
            constexpr char hex[] = "0123456789abcdef";
            out += hex[c >> 4];
            out += hex[c & 15];
        }
        return out;
    }
} // namespace
Result<Model> inspect_model(const std::filesystem::path& input) {
    return attempt([&] {
        const auto source = unwrap(resolve_model_directory(input));
        std::error_code ec;
        bool directory = std::filesystem::is_directory(source, ec);
        require(!ec, ErrorCode::io, "Cannot stat model path: " + source.string());
        Model out;
        if (directory) {
            const auto& directory_path = source;
            out.sidecar = unwrap(read_json_file(directory_path / "config.json"));
            const auto& type = out.sidecar.at("model_type").string();
            require(type == "qwen4_moe",
                    ErrorCode::unsupported,
                    "Unsupported Safetensors model_type: " + type);
            out.weights = unwrap(read_safetensors_index(directory_path));
            detail::bind_qwen4_safetensors(out);
        } else {
            out.weights = unwrap(read_gguf(source));
            const auto& arch = out.weights.metadata.at("general.architecture").string();
            require(arch == "qwen4exp", ErrorCode::unsupported, "Unsupported GGUF architecture: " + arch);
            detail::bind_qwen4(out);
        }
        return out;
    });
}
ModelDescriptor describe_model(const Model& model) {
    const auto& config = model.config;
    const bool has_config = std::holds_alternative<json::Value::Object>(model.sidecar.data);
    const auto* quant = has_config ? model.sidecar.find("quantization") : nullptr;
    if (!quant && has_config) {
        quant = model.sidecar.find("quantization_config");
    }
    const auto bits = quant ? quant->at("bits").u64() : has_config ? 16u : 0u;
    return {model.architecture,
            model.weights.format,
            config.context,
            config.layers,
            config.hidden,
            config.vocab,
            bits,
            quant ? quant->at("group_size").u64() : 0,
            quant != nullptr,
            model.qwen_text_views.contains("mtp.embedding.weight"),
            quant != nullptr};
}
json::Value ModelDescriptor::describe() const {
    using V = json::Value;
    return V(V::Object{{"architecture", V(architecture)},
                       {"format", V(format)},
                       {"context", json::number(context)},
                       {"layers", json::number(layers)},
                       {"hidden", json::number(hidden)},
                       {"vocabulary", json::number(vocabulary)},
                       {"bits", json::number(bits)},
                       {"group_size", json::number(group_size)},
                       {"metal_graph", V(metal_graph)},
                       {"mtp", V(mtp)},
                       {"dflash2_backend", V(dflash2)}});
}
json::Value model_manifest(const Model& model, bool hash_files) {
    using V = json::Value;
    V::Array files, tensors;
    V::Object counts;
    uint64_t payload = 0, total = 0;
    for (const auto& file : model.weights.files) {
        V::Object entry{{"path", V(file->path().string())}, {"bytes", json::number(file->size())}};
        if (hash_files) {
            entry.emplace("sha256", V(digest(*file)));
        }
        files.emplace_back(std::move(entry));
        total = checked_add(total, file->size());
    }
    std::map<std::string, uint64_t> tally;
    for (const auto& [name, t] : model.weights.tensors) {
        V::Array shape;
        for (auto n : t.shape) {
            shape.push_back(json::number(n));
        }
        tensors.emplace_back(V::Object{{"name", V(name)},
                                       {"dtype", V(std::string(type_info(t.dtype).name))},
                                       {"shape", V(std::move(shape))},
                                       {"file", V(t.owner->path().string())},
                                       {"byte_offset", json::number(t.offset)},
                                       {"bytes", json::number(t.bytes)}});
        payload = checked_add(payload, t.bytes);
        ++tally[std::string(type_info(t.dtype).name)];
    }
    for (const auto& [key, n] : tally) {
        counts.emplace(key, json::number(n));
    }
    V::Array layer_plan;
    for (auto kind : model.layer_plan) {
        layer_plan.emplace_back(std::string(kind == LayerKind::full_attention     ? "full_attention"
                                            : kind == LayerKind::sparse_attention ? "sparse_attention"
                                                                                  : "gated_delta"));
    }
    return V(V::Object{
        {"format_version", json::number(static_cast<uint64_t>(1))},
        {"architecture", V(model.architecture)},
        {"descriptor", describe_model(model).describe()},
        {"format", V(model.weights.format)},
        {"structural_validation", V(std::string("PASS"))},
        {"hashes_computed", V(hash_files)},
        {"artifact_identity_verified", V(false)},
        {"weight_file_identity_verified", V(false)},
        {"inference_implemented", V(false)},
        {"metal_initialized", V(false)},
        {"file_bytes", json::number(total)},
        {"tensor_payload_bytes", json::number(payload)},
        {"text_tensor_count", json::number(static_cast<uint64_t>(model.text_tensors))},
        {"unexecuted_non_text_tensor_count",
         json::number(static_cast<uint64_t>(model.weights.tensors.size() - model.text_tensors))},
        {"shape_axis_order",
         V(std::string(model.weights.format == "gguf-v3" ? "GGUF axis0 contiguous"
                                                         : "Safetensors last axis contiguous; U32 is packed"))},
        {"dtype_tensor_counts", V(std::move(counts))},
        {"layer_plan", V(std::move(layer_plan))},
        {"files", V(std::move(files))},
        {"tensors", V(std::move(tensors))}});
}
} // namespace engine
#pragma clang diagnostic pop
