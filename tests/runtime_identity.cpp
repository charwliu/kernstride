/**
 * @file
 * @brief 验证 libc++、libc++abi 和 libunwind 的实际符号绑定位置。
 */
#include <cstdio>
#include <dlfcn.h>
#include <filesystem>
#include <print>
#include <string_view>
#include <system_error>
#include "runtime_provider.hpp"

/**
 * @brief 检查关键 C++ 运行时符号实际绑定到指定 LLVM 安装。
 * @param argc 含程序名在内须为 2。
 * @param argv 第二项为预期 LLVM 根目录。
 * @return 三个符号均匹配时为 0，路径或绑定错误为 1，参数数目错误为 2。
 * @details 分别检查std::generic_category、__cxa_throw和_Unwind_Resume；
 * 显式ASan拦截器同时要求其声明路径和LLVM ABI提供者匹配。
 * 系统组件间接加载其他运行时库不等同于项目符号绑定错误。
 */
int main(int argc, char** argv) {
    if (argc != 2) {
        return 2;
    }
    try {
        engine::test::verify_runtime_providers(argv[1], stdout, "");
        return std::fflush(stdout) == 0 ? 0 : 1;
    }
    catch (const std::exception& error) {
        std::println(stderr, "{}", error.what());
        return 1;
    }
}
