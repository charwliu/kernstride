# 配置时验证选定LLVM运行库的C++23能力。
include(CheckCXXSourceRuns)
if(NOT KS_CXX_RUNTIME_CHECK_PROFILE STREQUAL KS_LLVM_PROFILE)
    unset(ENGINE_CXX23_RUNTIME_WORKS CACHE)
    unset(ENGINE_CXX23_PRINT_WORKS CACHE)
endif()
check_cxx_source_runs("#include <expected>\n#include <span>\n#include <cstdint>\n#include <__config>\n#if _LIBCPP_VERSION < 230000 || __cplusplus < 202302L\n#error Wrong C++ runtime\n#endif\nint main(){std::expected<int,int> x=7; return *x==7?0:1;}" ENGINE_CXX23_RUNTIME_WORKS)
if(NOT ENGINE_CXX23_RUNTIME_WORKS)
    message(FATAL_ERROR "C++23 expected + matching LLVM libc++ must compile, link and run")
endif()
check_cxx_source_runs([=[
#include <cstdio>
#include <format>
#include <print>
#if !defined(__cpp_lib_format) || !defined(__cpp_lib_print) || __cpp_lib_print < 202207L
#error Missing C++20 format or C++23 print
#endif
int main() {
    const auto message = std::format("LLVM {}: {:04x}", 23, 23);
    if (message != "LLVM 23: 0017") return 1;
    std::println("{}", message);
    std::print(stderr, "{}", message);
    return std::fflush(stdout) != 0 || std::fflush(stderr) != 0;
}
]=] ENGINE_CXX23_PRINT_WORKS)
if(NOT ENGINE_CXX23_PRINT_WORKS)
    message(FATAL_ERROR "C++20 format + C++23 print must compile, link and run with the selected LLVM libc++")
endif()
set(KS_CXX_RUNTIME_CHECK_PROFILE "${KS_LLVM_PROFILE}" CACHE INTERNAL "LLVM profile verified by the C++ runtime probes")
