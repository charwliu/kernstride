cmake_minimum_required(VERSION 3.25)
# 只导入冻结生产归档；独立服务目标不触碰原构建。
get_filename_component(ENGINE_SOURCE "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
set(CMAKE_TOOLCHAIN_FILE "${ENGINE_SOURCE}/cmake/llvm23-macos.cmake" CACHE FILEPATH "Frozen LLVM23 toolchain")
project(activation_simd_input_probe LANGUAGES CXX)
if(NOT APPLE OR NOT KS_LLVM_PROFILE OR NOT CMAKE_BUILD_TYPE STREQUAL "Release"
        OR NOT CMAKE_OSX_SYSROOT MATCHES "/MacOSX27[.]2[.]sdk$")
    message(FATAL_ERROR "Use Release arm64, private LLVM23 and frozen SDK27.2")
endif()
set(ENGINE_BUILD "${ENGINE_SOURCE}/build-activation-simd" CACHE PATH "Frozen nil-messaging-v1 engine static libraries")
set(KS_METAL_CPP_ROOT "" CACHE PATH "The same frozen metal-cpp headers as build-activation-simd")
foreach(_file IN ITEMS libengine_core.a libengine_metal.a CMakeCache.txt)
    if(NOT EXISTS "${ENGINE_BUILD}/${_file}")
        message(FATAL_ERROR "Missing frozen production input: ${ENGINE_BUILD}/${_file}")
    endif()
endforeach()
file(STRINGS "${ENGINE_BUILD}/CMakeCache.txt" _profile REGEX "^KS_LLVM_PROFILE:INTERNAL=")
file(STRINGS "${ENGINE_BUILD}/CMakeCache.txt" _release REGEX "^CMAKE_BUILD_TYPE:STRING=")
file(STRINGS "${ENGINE_BUILD}/CMakeCache.txt" _sdk REGEX "^CMAKE_OSX_SYSROOT:PATH=")
file(STRINGS "${ENGINE_BUILD}/CMakeCache.txt" _compat REGEX "^KS_METAL_CPP_COMPATIBILITY:INTERNAL=")
file(STRINGS "${ENGINE_BUILD}/CMakeCache.txt" _headers REGEX "^KS_METAL_CPP_ROOT:PATH=")
if(NOT _profile STREQUAL "KS_LLVM_PROFILE:INTERNAL=${KS_LLVM_PROFILE}"
        OR NOT _release STREQUAL "CMAKE_BUILD_TYPE:STRING=Release"
        OR NOT _sdk STREQUAL "CMAKE_OSX_SYSROOT:PATH=${CMAKE_OSX_SYSROOT}"
        OR NOT _compat STREQUAL "KS_METAL_CPP_COMPATIBILITY:INTERNAL=nil-messaging-v1")
    message(FATAL_ERROR "Probe must match frozen Release/private-runtime/SDK/nil-messaging-v1 contract")
endif()
if(NOT EXISTS "${KS_METAL_CPP_ROOT}/Metal/Metal.hpp")
    message(FATAL_ERROR "Set the frozen KS_METAL_CPP_ROOT")
endif()
string(REGEX REPLACE "^KS_METAL_CPP_ROOT:PATH=" "" _frozen_headers "${_headers}")
file(REAL_PATH "${_frozen_headers}" _frozen_headers_real)
file(REAL_PATH "${KS_METAL_CPP_ROOT}" _headers_real)
if(NOT _frozen_headers_real STREQUAL _headers_real)
    message(FATAL_ERROR "Probe and frozen engine metal-cpp headers differ")
endif()
include("${ENGINE_SOURCE}/cmake/metal-cpp-compat.cmake")
# 冻结旧配置可能已创建目标；新配置仅准备SDK，目标由本入口显式加载。
if(NOT TARGET ks_metal_cpp_compat)
    add_subdirectory("${ENGINE_SOURCE}/src/metal/compat" "${CMAKE_CURRENT_BINARY_DIR}/metal-cpp-compat")
endif()
if(NOT KS_METAL_CPP_COMPATIBILITY STREQUAL "nil-messaging-v1"
        OR NOT KS_METAL_CPP_HOST_FLAGS STREQUAL "-fno-delete-null-pointer-checks")
    message(FATAL_ERROR "Unexpected local metal-cpp compatibility interface")
endif()
add_library(activation_simd_input_probe_core STATIC IMPORTED)
set_target_properties(activation_simd_input_probe_core PROPERTIES IMPORTED_LOCATION "${ENGINE_BUILD}/libengine_core.a")
add_library(activation_simd_input_probe_metal STATIC IMPORTED)
set_target_properties(activation_simd_input_probe_metal PROPERTIES IMPORTED_LOCATION "${ENGINE_BUILD}/libengine_metal.a")
add_executable(ks_activation_simd_input_probe ../activation_simd_input_probe.cpp)
file(REAL_PATH "${ENGINE_BUILD}" _engine_build_real)
target_compile_features(ks_activation_simd_input_probe PRIVATE cxx_std_23)
target_include_directories(ks_activation_simd_input_probe PRIVATE "${ENGINE_SOURCE}/include" "${ENGINE_SOURCE}/tools")
target_include_directories(ks_activation_simd_input_probe SYSTEM PRIVATE "${KS_METAL_CPP_ROOT}")
target_compile_definitions(ks_activation_simd_input_probe PRIVATE KS_EXPECTED_LLVM_ROOT="${KS_LLVM_ROOT}"
    KS_EXPECTED_LLVM_PROFILE="${KS_LLVM_PROFILE}" KS_EXPECTED_ENGINE_BUILD="${_engine_build_real}"
    KS_METAL_CPP_POLICY="${KS_METAL_CPP_COMPATIBILITY}")
target_compile_options(ks_activation_simd_input_probe PRIVATE -Wall -Wextra -Wpedantic -Werror -ffp-contract=off)
target_link_libraries(ks_activation_simd_input_probe PRIVATE ks_metal_cpp_compat activation_simd_input_probe_metal activation_simd_input_probe_core
    "-framework Foundation" "-framework CoreFoundation" "-framework Metal")

# 只运行不加载模型或初始化GPU的帮助和实际私有运行库检查。
enable_testing()
add_test(NAME activation-simd-input-probe-help COMMAND ks_activation_simd_input_probe --help)
