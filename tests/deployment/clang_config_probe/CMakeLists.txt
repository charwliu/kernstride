cmake_minimum_required(VERSION 3.25)
project(clang_config_probe LANGUAGES CXX)
set(CMAKE_TRY_COMPILE_CONFIGURATION Release)
include(CheckCXXSourceCompiles)
check_cxx_source_compiles([=[
#ifdef KS_UNREQUESTED_DEFAULT_CONFIG
#error DEFAULT_CLANG_CONFIG_REACHED_TRY_COMPILE
#endif
int main() { return 0; }
]=] DEFAULT_CLANG_CONFIG_ISOLATED)
if(NOT DEFAULT_CLANG_CONFIG_ISOLATED)
    message(FATAL_ERROR "DEFAULT_CLANG_CONFIG_REACHED_TRY_COMPILE")
endif()
add_executable(clang-config-probe probe.cpp)
target_include_directories(clang-config-probe PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../.." "${ENGINE_SOURCE}/include")
if(PROBE_SANITIZERS)
    include("${ENGINE_SOURCE}/cmake/llvm23-sanitizer.cmake")
    target_compile_options(clang-config-probe PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(clang-config-probe PRIVATE -fsanitize=address,undefined -fno-sanitize-link-runtime)
    target_link_libraries(clang-config-probe PRIVATE "${KS_ASAN_RUNTIME}")
    target_compile_definitions(clang-config-probe PRIVATE KS_EXPECTED_ASAN_RUNTIME="${KS_ASAN_RUNTIME}")
endif()
