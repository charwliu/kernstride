/** @file
 * @brief 核对LLVM标准库提供者；ASan模式同时核对显式的诊断拦截器与底层ABI提供者。
 */
#pragma once
#include <cstdio>
#include <dlfcn.h>
#include <filesystem>
#include <print>
#include <system_error>
#include "kernstride/error.hpp"

namespace engine::test {
/** @brief 验证标准库/ABI/展开器的实际来源并记录，拒绝任意其他诊断库替代。
 * @param expected_root 预期LLVM根目录。 @param log 输出流。 @param prefix 每条符号记录前缀。
 * @details ASan的__cxa_throw拦截器必须来自本构建声明的副本，同时独立检查
 * __cxa_current_exception_type确实来自预期LLVM ABI库；不把拦截器伪记为ABI实现。
 */
inline void verify_runtime_providers(const std::filesystem::path& expected_root, FILE* log, std::string_view prefix) {
    std::error_code error;
    const auto root = std::filesystem::canonical(expected_root, error).string() + "/";
    require(!error, ErrorCode::io, "LLVM runtime canonical path");
    const auto locate = [&](const void* address) {
        Dl_info info{};
        require(address && ::dladdr(address, &info) && info.dli_fname,
                ErrorCode::unsupported,
                "LLVM runtime symbol lookup");
        const auto path = std::filesystem::canonical(info.dli_fname, error).string();
        require(!error, ErrorCode::io, "LLVM runtime symbol canonical path");
        return path;
    };
    const auto provider = [&](const void* address, std::string_view name, std::string_view relative_file) {
        const auto path = locate(address);
        const auto expected = std::filesystem::canonical(std::filesystem::path(root) / relative_file, error).string();
        require(!error && path == expected, ErrorCode::unsupported, "Unexpected LLVM C++ runtime provider");
        std::println(log, "{}{} -> {}", prefix, name, path);
    };
    provider(reinterpret_cast<const void*>(&std::generic_category), "std::generic_category", "lib/c++/libc++.dylib");
    const auto* throwing = ::dlsym(RTLD_DEFAULT, "__cxa_throw");
#ifdef KS_EXPECTED_ASAN_RUNTIME
    const auto throwing_path = locate(throwing);
    const auto expected_sanitizer = std::filesystem::canonical(KS_EXPECTED_ASAN_RUNTIME, error).string();
    require(!error, ErrorCode::io, "Expected ASan runtime canonical path");
    if (throwing_path == expected_sanitizer) {
        std::println(log, "{}__cxa_throw -> {}", prefix, throwing_path);
        provider(::dlsym(RTLD_DEFAULT, "__cxa_current_exception_type"),
                 "__cxa_current_exception_type",
                 "lib/c++/libc++abi.dylib");
    } else {
        provider(throwing, "__cxa_throw", "lib/c++/libc++abi.dylib");
    }
#else
    provider(throwing, "__cxa_throw", "lib/c++/libc++abi.dylib");
#endif
    provider(::dlsym(RTLD_DEFAULT, "_Unwind_Resume"), "_Unwind_Resume", "lib/unwind/libunwind.dylib");
}
} // namespace engine::test
