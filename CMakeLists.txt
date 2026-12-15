cmake_minimum_required(VERSION 3.30)

# Select the validated native toolchain before project() detects the compiler.
# This also supports IDEs that invoke CMake without a toolchain argument.
if(NOT CMAKE_TOOLCHAIN_FILE AND CMAKE_HOST_SYSTEM_NAME STREQUAL "Darwin")
    set(CMAKE_TOOLCHAIN_FILE "${CMAKE_CURRENT_LIST_DIR}/cmake/llvm23-macos.cmake"
        CACHE FILEPATH "Engine LLVM 23 toolchain")
endif()
project(kernstride VERSION 0.2.0 LANGUAGES CXX)
if(NOT APPLE OR NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang" OR NOT KS_LLVM_PROFILE)
    message(FATAL_ERROR "Use cmake/llvm23-macos.cmake with LLVM 23 on arm64 macOS")
endif()
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
include(cmake/check-runtime.cmake)
include(cmake/compiler-options.cmake)
# 子目录拥有目标定义，公开产物保持原顶层构建位置。
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
option(ENGINE_SANITIZERS "Enable address and undefined behavior sanitizers" OFF)
if(ENGINE_SANITIZERS)
    include(cmake/llvm23-sanitizer.cmake)
endif()
# 先完成基础配置，再由各目录建立生产与测试目标。
option(ENGINE_ENABLE_METAL_MATVEC "Build common MSL4 floating and packed-quantized projection" ON)
option(ENGINE_ENABLE_INSTALL "Build runtime diagnostics and a relocatable macOS command-line bundle" OFF)
include(CTest)
# 显式指定 Metal SDK 头文件目录时支持离线构建。
if(ENGINE_ENABLE_METAL_MATVEC)
    set(KS_METAL_CPP_ROOT "" CACHE PATH "Pinned metal-cpp source directory; empty downloads automatically")
    if(NOT KS_METAL_CPP_ROOT)
        include(FetchContent)
        FetchContent_Declare(ks_metal_cpp
            URL "https://codeload.github.com/apple/metal-cpp/tar.gz/27c4382b7151d55a51692cdcb27aaa98752240de"
            URL_HASH SHA256=01b6e76f10c0f5b6eb44be22a3d276cd9922da62a51d4d345b70c5177d720231
            DOWNLOAD_EXTRACT_TIMESTAMP FALSE)
        FetchContent_MakeAvailable(ks_metal_cpp)
        set(KS_METAL_CPP_ROOT "${ks_metal_cpp_SOURCE_DIR}")
    endif()
endif()
if(ENGINE_ENABLE_METAL_MATVEC)
    include(cmake/metal-matvec.cmake)
endif()
add_subdirectory(src)
add_subdirectory(tools)
if(BUILD_TESTING)
    add_subdirectory(tests)
endif()
if(ENGINE_ENABLE_INSTALL)
    add_subdirectory(packaging)
endif()
