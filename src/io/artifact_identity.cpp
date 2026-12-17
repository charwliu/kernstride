/** @file
 * @brief Qwen4 GGUF 与 Safetensors 权重及文本侧文件的运行时内容身份核验。 */
#include <algorithm>
#include <array>
#include <set>
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#include <CommonCrypto/CommonDigest.h>

#include "kernstride/identity.hpp"
#include "../tokenizer/qwen_mlx_vocab.hpp"

namespace engine {
namespace {
    /** @brief 已校验字段类型的预期文件。 */
    struct ExpectedFile {
        uint64_t bytes;  ///< 完整文件字节数。
        std::string sha; ///< 64位小写十六进制SHA-256。
    };

    /** @brief 顺序散列不可变映射，使用macOS SDK而不引入第三方库。
     * @param file 保持不变的完整映射。 @return 小写完整SHA-256。 */
    std::string digest(const MappedFile& file) {
        CC_SHA256_CTX context;
        require(CC_SHA256_Init(&context) == 1, ErrorCode::io, "Artifact SHA256 init failed");
        for (uint64_t offset = 0; offset < file.size();) {
            const auto size = std::min<uint64_t>(file.size() - offset, 16 * 1024 * 1024);
            const auto bytes = file.slice(offset, size);
            require(CC_SHA256_Update(&context, bytes.data(), static_cast<CC_LONG>(size)) == 1,
                    ErrorCode::io,
                    "Artifact SHA256 update failed");
            offset += size;
        }
        std::array<unsigned char, CC_SHA256_DIGEST_LENGTH> bytes{};
        require(CC_SHA256_Final(bytes.data(), &context) == 1, ErrorCode::io, "Artifact SHA256 final failed");
        constexpr std::string_view hex = "0123456789abcdef";
        std::string result;
        result.reserve(bytes.size() * 2);
        for (auto byte : bytes) {
            result += hex[byte >> 4];
            result += hex[byte & 15];
        }
        return result;
    }

    /** @brief 提取已成功打开的侧文件映射。
     * @tparam T 成功类型。 @param result 打开结果。 @return 成功值。 */
    template <class T>
    T take(Result<T> result) {
        if (!result) {
            fail_owned(std::move(result).error());
        }
        return std::move(*result);
    }
} // namespace

Result<json::Value> verify_artifact_identity(const Model& model, const json::Value& expected) {
    return attempt([&] {
        using V = json::Value;
        require(model.architecture == "qwen4exp",
                ErrorCode::unsupported,
                "No complete artifact identity policy for this architecture");
        const bool mlx = model.weights.format == "sharded-safetensors" && !model.qwen_text_views.empty();
        require(!model.weights.files.empty() &&
                    (mlx || (model.weights.format == "gguf-v3" && model.weights.files.size() == 1)),
                ErrorCode::invalid_argument,
                "Artifact model has no valid weight file set");

        std::vector<std::string_view> protocol;
        if (mlx) {
            require(bool(model.weights.files.front()), ErrorCode::invalid_argument, "Missing first weight");
            const auto root = model.weights.files.front()->path().parent_path();
            protocol = {"config.json", "model.safetensors.index.json"};
            if (detail::has_qwen_tiktoken(root) ||
                !std::filesystem::is_regular_file(root / "tokenizer-compat/tokenizer.json")) {
                protocol.insert(protocol.end(), {"tiktoken.model", "tokenizer_config.json"});
            } else {
                protocol.push_back("tokenizer-compat/tokenizer.json");
            }
        }
        V::Array entries;
        if (const auto* files = expected.find("files")) {
            entries = files->array();
        } else {
            require(!mlx, ErrorCode::invalid_format, "Sharded model identity requires a files inventory");
            const auto& lock = expected.at("primary_artifacts").at("qwen");
            entries.emplace_back(V::Object{{"path", lock.at("filename")},
                                           {"bytes", lock.at("bytes")},
                                           {"sha256", lock.at("expected_sha256_from_remote_lfs")}});
        }
        std::map<std::string, ExpectedFile, std::less<>> inventory;
        for (const auto& entry : entries) {
            const auto& name = entry.at("path").string();
            const auto& sha = entry.at("sha256").string();
            const auto size = entry.at("bytes").u64();
            require(!name.empty() && name.find('\0') == std::string::npos && name != "." && name != ".." &&
                        (std::filesystem::path(name).filename() == name || name == "tokenizer-compat/tokenizer.json"),
                    ErrorCode::invalid_format,
                    "Artifact identity requires safe base filenames");
            require(
                size > 0 && sha.size() == 64 &&
                    std::ranges::all_of(sha, [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); }),
                ErrorCode::invalid_format,
                "Artifact identity requires positive size and lowercase SHA256");
            require(inventory.emplace(name, ExpectedFile{size, sha}).second,
                    ErrorCode::invalid_format,
                    "Duplicate artifact identity filename");
        }

        std::set<std::string, std::less<>> required;
        std::filesystem::path directory;
        for (const auto& file : model.weights.files) {
            require(bool(file), ErrorCode::invalid_argument, "Artifact weight mapping is null");
            const auto parent = file->path().parent_path().lexically_normal();
            if (required.empty()) {
                directory = parent;
            }
            require(
                protocol.empty() || parent == directory, ErrorCode::invalid_argument, "Sharded weight roots differ");
            const auto name = file->path().filename().string();
            require(!name.empty() && required.insert(name).second,
                    ErrorCode::invalid_argument,
                    "Duplicate or empty artifact weight filename");
        }
        if (!protocol.empty()) {
            for (auto name : protocol) {
                require(required.emplace(name).second, ErrorCode::invalid_argument, "Weight collides with sidecar");
            }
        }
        require(inventory.size() == required.size(),
                ErrorCode::invalid_format,
                "Complete artifact inventory size mismatch");
        for (const auto& name : required) {
            require(inventory.contains(name), ErrorCode::invalid_format, "Complete artifact file missing: " + name);
        }

        V::Array sidecars;
        uint64_t sidecar_bytes = 0;
        if (!protocol.empty()) {
            for (auto name : protocol) {
                const auto file = take(MappedFile::open(directory / name));
                const auto& lock = inventory.at(std::string(name));
                require(file->size() == lock.bytes,
                        ErrorCode::invalid_format,
                        "Artifact sidecar size mismatch: " + std::string(name));
                const auto sha = digest(*file);
                require(sha == lock.sha,
                        ErrorCode::invalid_format,
                        "Artifact sidecar SHA256 mismatch: " + std::string(name));
                sidecar_bytes = checked_add(sidecar_bytes, file->size());
                sidecars.emplace_back(V::Object{
                    {"path", V(file->path().string())}, {"bytes", json::number(file->size())}, {"sha256", V(sha)}});
            }
        }
        auto manifest = model_manifest(model, true);
        auto weights = verify_weight_identity(manifest, expected);
        if (!weights) {
            fail_owned(std::move(weights).error());
        }
        auto& object = std::get<V::Object>(manifest.data);
        object["weight_file_identity_verified"] = V(true);
        object["sidecar_file_identity_verified"] = V(!protocol.empty());
        object["sidecar_identity_status"] = V(std::string(mlx ? "verified-text-sidecars" : "embedded-in-gguf"));
        object["sidecar_hashes_computed"] = V(!protocol.empty());
        object["sidecar_files"] = V(std::move(sidecars));
        object["sidecar_file_bytes"] = json::number(sidecar_bytes);
        object["artifact_verified_file_count"] = json::number(uint64_t(required.size()));
        object["artifact_identity_scope"] =
            V(std::string(mlx ? "qwen4-safetensors-and-text-sidecars-v1" : "qwen4-complete-gguf-v1"));
        object["artifact_identity_verified"] = V(true);
        return manifest;
    });
}
} // namespace engine
#pragma clang diagnostic pop
