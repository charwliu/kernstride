/** @file
 * @brief 验证默认Clang配置不会污染真实目标及所选私有运行库。 */
#include <cstdio>
#include <print>
#include "runtime_provider.hpp"
#ifdef KS_UNREQUESTED_DEFAULT_CONFIG
#error DEFAULT_CLANG_CONFIG_REACHED_TARGET
#endif

/** @brief 核对私有运行库提供者并输出完成标记。
 * @param argc 须含一个LLVM根目录参数。
 * @param argv 程序名及预期根目录。
 * @return 成功为零，参数错误为二，检查或输出失败为一。 */
int main(int argc, char** argv) {
    if (argc != 2) {
        return 2;
    }
    try {
        engine::test::verify_runtime_providers(argv[1], stdout, "");
        std::println("default_clang_config=isolated");
        return std::fflush(stdout) == 0 ? 0 : 1;
    }
    catch (const std::exception& error) {
        std::println(stderr, "{}", error.what());
        return 1;
    }
}
