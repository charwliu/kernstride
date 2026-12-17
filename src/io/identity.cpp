/**
 * @file
 * @brief 比较已计算的权重哈希与预期清单，校验文件集合和逐项身份。
 *
 * 不重新计算哈希，不修改清单中的身份标志，也不涵盖配置和分词器辅助文件。
 */

#include <algorithm>
#include <set>

#include "kernstride/identity.hpp"

namespace engine {
Result<void> verify_weight_identity(const json::Value& computed, const json::Value& expected) {
    auto result = attempt([&] {
        require(computed.at("hashes_computed").boolean(),
                ErrorCode::invalid_argument,
                "Identity verification requires computed hashes");
        json::Value::Array files;
        if (const auto* list = expected.find("files")) {
            const auto* format = computed.find("format");
            const bool mlx = computed.at("architecture").string() == "qwen4exp" && format &&
                             format->string() == "sharded-safetensors";
            for (const auto& f : list->array()) {
                if (mlx) {
                    const auto& name = f.at("path").string();
                    if (name == "config.json" || name == "model.safetensors.index.json" ||
                        name == "tokenizer_config.json" || name == "tiktoken.model" ||
                        name == "tokenizer-compat/tokenizer.json") {
                        continue;
                    }
                }
                files.push_back(f);
            }
        } else {
            require(computed.at("architecture").string() == "qwen4exp",
                    ErrorCode::invalid_argument,
                    "Expected file inventory");
            const auto& qwen = expected.at("primary_artifacts").at("qwen");
            files.emplace_back(json::Value::Object{{"path", qwen.at("filename")},
                                                   {"bytes", qwen.at("bytes")},
                                                   {"sha256", qwen.at("expected_sha256_from_remote_lfs")}});
        }
        const auto& actual = computed.at("files").array();
        require(!files.empty() && files.size() == actual.size(),
                ErrorCode::invalid_format,
                "Weight identity file count mismatch");
        std::map<std::string, const json::Value*> by_name;
        for (const auto& f : actual) {
            auto name = std::filesystem::path(f.at("path").string()).filename().string();
            require(by_name.emplace(name, &f).second, ErrorCode::invalid_format, "Duplicate actual weight filename");
        }
        std::set<std::string> seen;
        for (const auto& f : files) {
            const auto& name = f.at("path").string();
            const auto& sha = f.at("sha256").string();
            require(!name.empty() && name.find('\0') == std::string::npos &&
                        std::filesystem::path(name).filename() == name && seen.insert(name).second,
                    ErrorCode::invalid_format,
                    "Unsafe/duplicate expected weight filename");
            require(
                sha.size() == 64 &&
                    std::ranges::all_of(sha, [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); }),
                ErrorCode::invalid_format,
                "Expected SHA256 must be 64 lowercase hex digits");
            auto it = by_name.find(name);
            require(it != by_name.end(), ErrorCode::invalid_format, "Expected weight file missing: " + name);
            require(it->second->at("bytes").u64() == f.at("bytes").u64() && it->second->at("sha256").string() == sha,
                    ErrorCode::invalid_format,
                    "Weight identity mismatch: " + name);
        }
        return true;
    });
    if (!result) {
        return std::unexpected(std::move(result).error());
    }
    return {};
}
} // namespace engine
