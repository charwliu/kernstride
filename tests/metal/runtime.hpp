/** @file
 * @brief GPU诊断程序实际LLVM运行库绑定与客户端映像记录。
 */
#pragma once
#include <cstdio>
#include <dlfcn.h>
#include <filesystem>
#include <mach-o/dyld.h>
#include <print>
#include <system_error>
#include "../runtime_provider.hpp"
#include "kernstride/error.hpp"

namespace engine::test {
/** @brief 核对本进程关键符号来自指定LLVM安装，并记录实际映像。
 * @param expected_root LLVM安装路径。 @param log 日志流。 */
inline void gpu_runtime_identity(const std::filesystem::path& expected_root, FILE* log = stderr) {
    verify_runtime_providers(expected_root, log, "runtime ");
    for (uint32_t i = 0; i < _dyld_image_count(); ++i) {
        if (const auto* path = _dyld_get_image_name(i)) {
            std::println(log, "image={}", path);
        }
    }
    require(std::fflush(log) == 0, ErrorCode::io, "GPU runtime log flush failed");
}
} // namespace engine::test
