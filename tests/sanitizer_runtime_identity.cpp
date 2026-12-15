/** @file
 * @brief 验证ASan/UBSan实际加载本构建重绑定的LLVM诊断库及真实堆红区功能。
 */
#include <array>
#include <cstdio>
#include <dlfcn.h>
#include <filesystem>
#include <memory>
#include <print>
#include <sanitizer/asan_interface.h>
#include <stdexcept>
#include "metal/runtime.hpp"

/** @brief 检查两个诊断入口的实际库位置，并验证已分配、红区和释放后的ASan元数据。
 * @param argc 参数数，须为2。 @param argv 预期诊断库目录，不接受其他路径代替。
 * @return 成功零，绑定/堆检查失败一，参数错误二。 */
int main(int argc, char** argv) {
    if (argc != 2) {
        return 2;
    }
    std::error_code error;
    const auto expected =
        std::filesystem::canonical(std::filesystem::path(argv[1]) / "libclang_rt.asan_osx_dynamic.dylib", error);
    if (error) {
        std::println(stderr, "Expected existing ASan runtime");
        return 1;
    }
    engine::test::gpu_runtime_identity(KS_EXPECTED_LLVM_ROOT);
    for (const auto name : std::array{"__asan_init", "__ubsan_handle_type_mismatch_v1"}) {
        const auto* address = ::dlsym(RTLD_DEFAULT, name);
        Dl_info info{};
        if (!address || !::dladdr(address, &info) || !info.dli_fname) {
            std::println(stderr, "Missing sanitizer runtime symbol {}", name);
            return 1;
        }
        const auto actual = std::filesystem::canonical(info.dli_fname, error);
        std::println("{} -> {}", name, actual.string());
        if (error || actual != expected) {
            std::println(stderr, "ASan runtime binding mismatch");
            return 1;
        }
    }
    std::exception_ptr saved;
    try {
        throw std::runtime_error("LLVM23 exception round trip");
    }
    catch (...) {
        saved = std::current_exception();
    }
    bool caught = false;
    try {
        std::rethrow_exception(saved);
    }
    catch (const std::runtime_error& exception) {
        caught = std::string_view(exception.what()) == "LLVM23 exception round trip";
    }
    if (!caught) {
        std::println(stderr, "C++ exception capture/rethrow mismatch");
        return 1;
    }
    auto values = std::make_unique<unsigned char[]>(16);
    for (size_t i = 0; i < 16; ++i) {
        if (__asan_address_is_poisoned(values.get() + i)) {
            std::println(stderr, "Live heap payload unexpectedly poisoned");
            return 1;
        }
    }
    if (!__asan_address_is_poisoned(values.get() + 16)) {
        std::println(stderr, "Heap redzone missing");
        return 1;
    }
    const auto* freed = values.get();
    values.reset();
    if (!__asan_address_is_poisoned(freed)) {
        std::println(stderr, "Freed heap payload unexpectedly addressable");
        return 1;
    }
    std::println("PASS local LLVM ASan/UBSan binding, exception rethrow, 16 heap bytes, redzone and freed metadata");
    return std::fflush(stdout) == 0 ? 0 : 1;
}
