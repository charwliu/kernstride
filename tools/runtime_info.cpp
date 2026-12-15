/** @file
 * @brief 检查构建或安装目录中实际加载的C++运行库，不加载模型或创建GPU。
 */
#include <csignal>
#include <cstdio>
#include <dlfcn.h>
#include <exception>
#include <filesystem>
#include <mach-o/dyld.h>
#include <print>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>
#include "kernstride/error.hpp"
#include "kernstride/json.hpp"

namespace {
using namespace engine;
/** @brief 拥有运行库诊断字段的JSON值。 */
using V = json::Value;
/** @brief 获取当前可执行文件的真实位置，支持相对路径及外部启动链接。
 * @return 去除符号链接后的可执行文件路径。 */
std::filesystem::path executable() {
    std::vector<char> path(1024);
    auto size = static_cast<uint32_t>(path.size());
    if (_NSGetExecutablePath(path.data(), &size) != 0) {
        path.resize(size);
        require(_NSGetExecutablePath(path.data(), &size) == 0, ErrorCode::io, "Cannot locate executable");
    }
    return std::filesystem::canonical(path.data());
}
/** @brief 返回地址的真实映像路径。
 * @param address 非空符号地址。 @return 提供者路径。 */
std::filesystem::path provider(const void* address) {
    Dl_info info{};
    require(address && ::dladdr(address, &info) && info.dli_fname,
            ErrorCode::unsupported,
            "Cannot resolve runtime symbol provider");
    return std::filesystem::canonical(info.dli_fname);
}
/** @brief 核对一个符号实际来自指定文件，拒绝仅名称或目录片段匹配。
 * @param providers 接收符号与路径的JSON对象。 @param name 符号名称。
 * @param address 实际地址。 @param expected 必须存在的预期库文件。 */
void check(V::Object& providers, std::string name, const void* address, const std::filesystem::path& expected) {
    const auto actual = provider(address);
    require(actual == std::filesystem::canonical(expected), ErrorCode::unsupported, "Unexpected C++ runtime provider");
    providers.emplace(std::move(name), V(actual.string()));
}
/** @brief 检查运行库来源，并实际经过异常构造、捕获、保存和重抛。
 * @param installed 是否按当前可执行文件位置检查包内运行库。
 * @return 含检查结果和已加载映像的JSON对象；不代表模型或GPU验收。 */
V inspect(bool installed) {
    const auto root =
        installed ? executable().parent_path().parent_path() : std::filesystem::canonical(KS_BUILD_LLVM_ROOT);
    V::Object providers;
    check(providers,
          "std::generic_category",
          reinterpret_cast<const void*>(&std::generic_category),
          root / "lib/c++/libc++.dylib");
    check(providers,
          "__cxa_current_exception_type",
          ::dlsym(RTLD_DEFAULT, "__cxa_current_exception_type"),
          root / "lib/c++/libc++abi.dylib");
    check(providers, "_Unwind_Resume", ::dlsym(RTLD_DEFAULT, "_Unwind_Resume"), root / "lib/unwind/libunwind.dylib");
#ifdef KS_EXPECTED_ASAN_RUNTIME
    const auto sanitizer = installed ? root / "lib/sanitizer/libclang_rt.asan_osx_dynamic.dylib"
                                     : std::filesystem::path(KS_EXPECTED_ASAN_RUNTIME);
    check(providers, "__cxa_throw", ::dlsym(RTLD_DEFAULT, "__cxa_throw"), sanitizer);
    check(providers, "__asan_init", ::dlsym(RTLD_DEFAULT, "__asan_init"), sanitizer);
    check(providers, "__ubsan_handle_add_overflow", ::dlsym(RTLD_DEFAULT, "__ubsan_handle_add_overflow"), sanitizer);
#else
    check(providers, "__cxa_throw", ::dlsym(RTLD_DEFAULT, "__cxa_throw"), root / "lib/c++/libc++abi.dylib");
#endif
    std::exception_ptr saved;
    try {
        throw std::runtime_error("muser-runtime-probe");
    }
    catch (...) {
        saved = std::current_exception();
    }
    bool rethrown = false;
    try {
        std::rethrow_exception(saved);
    }
    catch (const std::runtime_error& error) {
        rethrown = std::string_view(error.what()) == "muser-runtime-probe";
    }
    require(rethrown, ErrorCode::unsupported, "C++ exception roundtrip failed");
    V::Array images;
    const auto count = _dyld_image_count();
    for (uint32_t index = 0; index < count; ++index) {
        const auto* name = _dyld_get_image_name(index);
        require(name, ErrorCode::unsupported, "Cannot enumerate runtime image");
        images.emplace_back(std::string(name));
    }
    return V(V::Object{{"interface", V(std::string("engine-runtime-info-v1"))},
                       {"layout", V(std::string(installed ? "installed" : "build"))},
                       {"expected_root", V(root.string())},
                       {"providers", V(std::move(providers))},
                       {"exception_roundtrip", V(true)},
                       {"loaded_images", V(std::move(images))},
                       {"model_or_gpu_validation", V(false)}});
}
/** @brief 尽力输出错误，避免只读stderr导致异常越过main边界。
 * @param message 错误文本。 */
void report(std::string_view message) noexcept {
    try {
        std::println(stderr, "{}", message);
        std::fflush(stderr);
    }
    catch (...) {
    }
}
} // namespace
/** @brief 输出实际运行库检查结果。
 * @param argc 参数数。 @param argv 显式--build或--installed，或--help。
 * @return 成功零；参数错误二，运行库或输出错误一。 */
int main(int argc, char** argv) {
    try {
        require(std::signal(SIGPIPE, SIG_IGN) != SIG_ERR, ErrorCode::io, "Cannot configure output handling");
        if (argc == 2 && std::string_view(argv[1]) == "--help") {
            std::println("ks_runtime_info --build | --installed\nChecks exact LLVM C++ providers and exception "
                         "roundtrip; no model or GPU execution.");
        } else {
            require(argc == 2 && (std::string_view(argv[1]) == "--build" || std::string_view(argv[1]) == "--installed"),
                    ErrorCode::invalid_argument,
                    "Expected --build or --installed; see --help");
            std::println("{}", json::dump(inspect(std::string_view(argv[1]) == "--installed")));
        }
        require(std::fflush(stdout) == 0, ErrorCode::io, "Runtime information output failed");
        return 0;
    }
    catch (const Failure& error) {
        report(error.what());
        return error.error.code == ErrorCode::invalid_argument ? 2 : 1;
    }
    catch (const std::exception& error) {
        report(error.what());
        return 1;
    }
}
