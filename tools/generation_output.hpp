/** @file
 * @brief 生成工具共用的独占输出创建及不覆盖清单发布，使用C++23和macOS SDK。
 */
#pragma once
#include <filesystem>
#include <fstream>
#include <string_view>
#include <sys/stdio.h>
#include "kernstride/error.hpp"

namespace engine::cli_output {
/** @brief 在任何文件系统访问前拒绝OS会截断的路径，不限制其他原生路径字节。
 * @param path 原生文件或目录路径。 @throws Failure 路径含内嵌NUL时为invalid_argument。
 */
inline void require_native_path(const std::filesystem::path& path) {
    require(path.native().find('\0') == std::filesystem::path::string_type::npos,
            ErrorCode::invalid_argument,
            "Output path contains NUL");
}
/** @brief 在模型访问前检查输出叶路径，不把悬空链接当作不存在。
 * @param root 非空的新输出目录路径。 @throws Failure 已有对象或状态查询失败。
 */
inline void require_new_directory(const std::filesystem::path& root) {
    require(!root.empty(), ErrorCode::invalid_argument, "Empty output directory");
    require_native_path(root);
    std::error_code error;
    const auto status = std::filesystem::symlink_status(root, error);
    require((!error || error == std::errc::no_such_file_or_directory) &&
                status.type() == std::filesystem::file_type::not_found,
            ErrorCode::invalid_argument,
            "Expected new output directory");
}
/** @brief 再次检查并独占保留目录，拒绝检查后被创建的路径。
 * @param root 新目录路径。 @throws Failure 目录已存在或创建失败。
 */
inline void reserve_directory(const std::filesystem::path& root) {
    require_new_directory(root);
    std::error_code error;
    const bool created = std::filesystem::create_directory(root, error);
    require(created && !error, ErrorCode::io, "Cannot create output directory");
}
/** @brief 独占创建二进制输出，已有文件、目录或任何链接均不截断。
 * @param path 新文件路径。 @return 拥有的检查流，写入和关闭失败会抛异常。
 * @throws Failure 无法独占创建输出。
 */
inline std::ofstream new_file(const std::filesystem::path& path) {
    require_native_path(path);
    std::ofstream file(path, std::ios::out | std::ios::binary | std::ios::noreplace);
    require(file.is_open(), ErrorCode::io, "Cannot exclusively create output");
    file.exceptions(std::ios::badbit | std::ios::failbit);
    return file;
}
/** @brief 临时清单完整关闭后原子且不覆盖地发布；失败保留临时文件供诊断。
 * @param root 已保留的输出目录。 @param content 包含所需换行的完整清单字节。
 * @param pending_name 工具固定的临时清单叶文件名；兼容已有Tiny与Qwen产物名称。
 * @throws Failure 无法独占创建或SDK发布失败；不删除调用前已有对象。
 * @throws std::ios_base::failure 写入或关闭失败。
 */
inline void publish_manifest(const std::filesystem::path& root, std::string_view content,
                             std::string_view pending_name = "manifest.pending") {
    require_native_path(root);
    const std::filesystem::path leaf(pending_name);
    require_native_path(leaf);
    require(!leaf.empty() && leaf == leaf.filename() && leaf != "." && leaf != ".." && leaf != "manifest.json",
            ErrorCode::invalid_argument,
            "Expected distinct pending manifest leaf name");
    const auto pending = root / leaf, final = root / "manifest.json";
    auto file = new_file(pending);
    file.write(content.data(), static_cast<std::streamsize>(content.size()));
    file.close();
    require(::renamex_np(pending.c_str(), final.c_str(), RENAME_EXCL) == 0,
            ErrorCode::io,
            "Cannot exclusively publish manifest");
}
} // namespace engine::cli_output
