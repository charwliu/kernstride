/** @file
 * @brief 真实文件系统回归：输出路径内嵌NUL不得截断或提前创建最终清单；不访问模型/GPU。
 */
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <optional>
#include <print>
#include <unistd.h>
#include "generation_output.hpp"

namespace {
using namespace engine;
namespace fs = std::filesystem;
uint64_t checks = 0; ///< 实际完成的断言数。
/** @brief 强制外部可观察结果。 @param condition 条件。 @param message 失败原因。 */
void check(bool condition, std::string_view message) {
    require(condition, ErrorCode::numerical, message);
    ++checks;
}
/** @brief 每个子例独占临时目录，析构只清理自己拥有的文件。 */
struct Directory {
    fs::path path; ///< 当前测试的实际目录。
    /** @brief 使用SDK独占创建，不接受已有路径。 */
    Directory() {
        char pattern[] = "/private/tmp/engine-output-path-XXXXXX";
        const auto* created = ::mkdtemp(pattern);
        require(created, ErrorCode::io, "Cannot create output-path test root");
        path = created;
    }
    /** @brief 仅清理本例，不抛异常。 */
    ~Directory() noexcept {
        std::error_code error;
        fs::remove_all(path, error);
    }
};
/** @brief 捕获实际结构化错误，保留意外成功作为空值。
 * @tparam F 无参数操作。 @param operation 实际生产助手。 @return 原错误类别或成功空值。 */
template <class F>
std::optional<ErrorCode> error_code(F&& operation) {
    try {
        operation();
        return std::nullopt;
    }
    catch (const Failure& error) {
        return error.error.code;
    }
}
/** @brief 在文件名任意指定边界插入实际NUL，路径对象必须保留后缀。
 * @param prefix 实际系统调用可能截取的前缀。 @return 拥有NUL和隐藏后缀的字符串。 */
std::string nul_suffix(std::string_view prefix) {
    std::string result(prefix);
    result.push_back('\0');
    result.append("hidden");
    return result;
}
/** @brief 读回完整小型文件字节。 @param path 正常文件。 @return 完整内容。 */
std::string read(const fs::path& path) {
    std::ifstream file(path, std::ios::binary);
    check(file.is_open(), "Readable output fixture required");
    return {std::istreambuf_iterator<char>(file), {}};
}
/** @brief 临时名截断成最终名时，连失败清单都不能提前留下。 */
void pending_alias() {
    for (const auto prefix : {"manifest.json", "manifest.pending", ""}) {
        Directory root;
        const auto pending = nul_suffix(prefix);
        check(pending.find('\0') != std::string::npos, "Fixture must contain actual NUL");
        const auto result = error_code([&] { cli_output::publish_manifest(root.path, "{\"bad\":true}\n", pending); });
        const bool final_exists = fs::exists(root.path / "manifest.json");
        std::println("NUL pending prefix='{}': code={} final_exists={}",
                     prefix,
                     result ? error_name(*result) : "success",
                     final_exists);
        check(!final_exists && fs::is_empty(root.path), "NUL pending name touched output or created final manifest");
        check(result == ErrorCode::invalid_argument, "NUL pending name must fail as invalid_argument");
    }
}
/** @brief 新目录检查与独占创建不能接受截断路径。 */
void directory_paths() {
    Directory root;
    const auto prefix = root.path / "uncreated";
    const fs::path invalid(nul_suffix(prefix.native()));
    check(invalid.native().size() > prefix.native().size(), "Path must retain hidden NUL suffix");
    check(error_code([&] { cli_output::require_new_directory(invalid); }) == ErrorCode::invalid_argument,
          "Output directory preflight accepted NUL path");
    check(error_code([&] { cli_output::reserve_directory(invalid); }) == ErrorCode::invalid_argument,
          "Output directory creation accepted NUL path");
    check(!fs::exists(prefix) && fs::is_empty(root.path), "NUL directory path created its truncated prefix");
}
/** @brief 新文件及已有文件的NUL别名均在访问前拒绝，不创建或截断前缀。 */
void file_paths() {
    Directory root;
    const auto prefix = root.path / "file";
    const fs::path invalid(nul_suffix(prefix.native()));
    check(error_code([&] { (void)cli_output::new_file(invalid); }) == ErrorCode::invalid_argument,
          "New output file accepted NUL path");
    check(!fs::exists(prefix), "NUL new_file created truncated prefix");
    {
        auto file = cli_output::new_file(prefix);
        file.write("keep", 4);
        file.close();
    }
    check(error_code([&] { (void)cli_output::new_file(invalid); }) == ErrorCode::invalid_argument,
          "Existing output NUL alias did not fail before open");
    check(read(prefix) == "keep", "NUL alias changed existing output bytes");
}
/** @brief 发布根包含NUL时，不在截断根写出清单或临时文件。 */
void publication_root() {
    Directory root;
    const fs::path invalid(nul_suffix(root.path.native()));
    check(error_code([&] { cli_output::publish_manifest(invalid, "must-not-write"); }) == ErrorCode::invalid_argument,
          "Publication root NUL must be rejected");
    check(fs::is_empty(root.path), "NUL publication root touched its prefix directory");
}
/** @brief 中文与空格路径是正常正控制，两种临时清单名的字节和发布语义保持。 */
void ordinary_paths() {
    Directory root;
    for (const auto name : {"manifest.pending", "manifest.json.pending"}) {
        const auto dir = root.path / (std::string("中文 空格 ") + name);
        cli_output::require_new_directory(dir);
        cli_output::reserve_directory(dir);
        cli_output::publish_manifest(dir, "{\"ok\":true}\n", name);
        check(read(dir / "manifest.json") == "{\"ok\":true}\n" && !fs::exists(dir / name),
              "Ordinary Unicode path publication changed");
    }
}
} // namespace

/** @brief 执行真实生产输出助手，不加载模型或创建GPU。
 * @return 所有NUL拒绝和正常发布通过0，否则1。 */
int main() {
    try {
        pending_alias();
        directory_paths();
        file_paths();
        publication_root();
        ordinary_paths();
        std::println("PASS {} output-path filesystem assertions; no model/GPU", checks);
        return 0;
    }
    catch (const std::exception& error) {
        std::println(stderr, "FAIL {}", error.what());
        return 1;
    }
}
