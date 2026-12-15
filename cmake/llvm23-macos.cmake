# Native arm64 macOS toolchain example for the C++ inference-engine design.
# CMake >= 3.25.
set(KS_LLVM_ROOT "/opt/llvm/23.1" CACHE PATH "LLVM 23 installation root")
option(KS_ENABLE_LIBCXX_EXPERIMENTAL "Enable LLVM libc++ experimental APIs" OFF)

if(NOT KS_LLVM_ROOT)
    message(FATAL_ERROR "Set KS_LLVM_ROOT to the LLVM 23 installation")
endif()
file(REAL_PATH "${KS_LLVM_ROOT}" KS_LLVM_ROOT)
if(NOT CMAKE_OSX_SYSROOT)
    execute_process(COMMAND xcrun --sdk macosx --show-sdk-path
        RESULT_VARIABLE _sdk_result OUTPUT_VARIABLE _sdk_path
        ERROR_VARIABLE _sdk_error OUTPUT_STRIP_TRAILING_WHITESPACE)
    if(NOT _sdk_result EQUAL 0)
        message(FATAL_ERROR "Cannot locate macOS SDK using xcrun: ${_sdk_error}")
    endif()
    set(CMAKE_OSX_SYSROOT "${_sdk_path}" CACHE PATH "macOS SDK" FORCE)
endif()
if(NOT IS_DIRECTORY "${CMAKE_OSX_SYSROOT}")
    message(FATAL_ERROR
        "macOS SDK directory does not exist: '${CMAKE_OSX_SYSROOT}'\n"
        "Xcode updates can remove a versioned SDK path cached by CMake.\n"
        "Use 'xcrun --sdk macosx --show-sdk-path' to locate the current SDK and set CMAKE_OSX_SYSROOT.")
endif()

foreach(_file IN ITEMS
        bin/clang bin/clang++ include/c++/v1/__config
        lib/c++/libc++.dylib lib/c++/libc++abi.dylib
        lib/unwind/libunwind.dylib)
    if(NOT EXISTS "${KS_LLVM_ROOT}/${_file}")
        message(FATAL_ERROR "Missing LLVM toolchain file: ${_file}")
    endif()
endforeach()
if(KS_ENABLE_LIBCXX_EXPERIMENTAL AND
        NOT EXISTS "${KS_LLVM_ROOT}/lib/c++/libc++experimental.a")
    message(FATAL_ERROR "Missing LLVM libc++experimental.a")
endif()

# 默认.cfg可以改变编译参数而不改变--version文本；引擎只使用显式配置的参数。
execute_process(COMMAND "${KS_LLVM_ROOT}/bin/clang++" --no-default-config --version
    RESULT_VARIABLE _compiler_result OUTPUT_VARIABLE _compiler_version
    ERROR_VARIABLE _compiler_error)
if(NOT _compiler_result EQUAL 0 OR NOT _compiler_version MATCHES "clang version 23\\.")
    message(FATAL_ERROR "A working LLVM 23 clang++ is required: ${_compiler_error}")
endif()
file(STRINGS "${KS_LLVM_ROOT}/include/c++/v1/__config" _libcpp_version_line
    REGEX "^#[ \t]*define[ \t]+_LIBCPP_VERSION[ \t]+[0-9]+")
string(REGEX MATCH "[0-9]+" _libcpp_version "${_libcpp_version_line}")
if(NOT _libcpp_version MATCHES "^23[0-9]+$")
    message(FATAL_ERROR "LLVM 23 libc++ headers are required")
endif()

set(CMAKE_OSX_ARCHITECTURES arm64 CACHE STRING "Target architecture")
set(CMAKE_OSX_DEPLOYMENT_TARGET 27.2 CACHE STRING "Minimum macOS version")
if(NOT CMAKE_OSX_ARCHITECTURES STREQUAL "arm64")
    message(FATAL_ERROR "This example supports arm64 only")
endif()
if(CMAKE_OSX_DEPLOYMENT_TARGET VERSION_LESS 27.2)
    message(FATAL_ERROR "The validated LLVM runtime build requires macOS 27.2")
endif()

set(_profile "${KS_LLVM_ROOT}|${_compiler_version}|${_libcpp_version}|${CMAKE_OSX_SYSROOT}|${CMAKE_OSX_ARCHITECTURES}|${CMAKE_OSX_DEPLOYMENT_TARGET}|${KS_ENABLE_LIBCXX_EXPERIMENTAL}|clang-default-config=disabled")
set(_profile_libraries lib/c++/libc++.dylib lib/c++/libc++abi.dylib
    lib/unwind/libunwind.dylib)
if(KS_ENABLE_LIBCXX_EXPERIMENTAL)
    list(APPEND _profile_libraries lib/c++/libc++experimental.a)
endif()
foreach(_runtime IN LISTS _profile_libraries)
    file(SHA256 "${KS_LLVM_ROOT}/${_runtime}" _runtime_hash)
    string(APPEND _profile "|${_runtime_hash}")
endforeach()
string(SHA256 _profile "${_profile}")
get_property(_in_try_compile GLOBAL PROPERTY IN_TRY_COMPILE)
if(NOT _in_try_compile)
    # 同一路径上的 LLVM 安装也可能被替换，让增量构建重新运行 CMake。
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
        "$CACHE{KS_LLVM_ROOT}/bin/clang++" "${KS_LLVM_ROOT}/include/c++/v1/__config")
    foreach(_runtime IN LISTS _profile_libraries)
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${KS_LLVM_ROOT}/${_runtime}")
    endforeach()
    if(CMAKE_PLATFORM_INFO_DIR AND (NOT KS_LLVM_PROFILE STREQUAL _profile OR
            NOT CMAKE_CXX_COMPILER STREQUAL "${KS_LLVM_ROOT}/bin/clang++"))
        # 工具链文件先于编译器信息文件加载。丢弃旧探测结果，保留用户配置。
        foreach(_lang IN ITEMS C CXX)
            set(_compiler_info "${CMAKE_PLATFORM_INFO_DIR}/CMake${_lang}Compiler.cmake")
            if(EXISTS "${_compiler_info}")
                file(REMOVE "${_compiler_info}")
                foreach(_setting IN ITEMS ABI_COMPILED COMPILER_AR COMPILER_RANLIB COMPILER_CLANG_SCAN_DEPS)
                    unset(CMAKE_${_lang}_${_setting} CACHE)
                endforeach()
            endif()
        endforeach()
    endif()
endif()
set(KS_LLVM_PROFILE "${_profile}" CACHE INTERNAL "LLVM runtime profile")

# This toolchain owns the runtime-selection flags. Build-type flags remain
# available through CMAKE_CXX_FLAGS_DEBUG / CMAKE_CXX_FLAGS_RELEASE, etc.
set(CMAKE_C_COMPILER "${KS_LLVM_ROOT}/bin/clang" CACHE FILEPATH "" FORCE)
set(CMAKE_CXX_COMPILER "${KS_LLVM_ROOT}/bin/clang++" CACHE FILEPATH "" FORCE)
# ARG1也覆盖project()的编译器识别、ABI及try_compile，不能只在普通目标FLAGS中添加。
set(CMAKE_C_COMPILER_ARG1 "--no-default-config" CACHE STRING "Explicit LLVM compiler configuration" FORCE)
set(CMAKE_CXX_COMPILER_ARG1 "--no-default-config" CACHE STRING "Explicit LLVM compiler configuration" FORCE)
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# 指纹进入编译命令，即使编译器路径不变也会重建旧对象。
set(_flags "-nostdinc++ -isystem \"${KS_LLVM_ROOT}/include/c++/v1\" -nostdlib++ -DKS_LLVM_BUILD_PROFILE=${_profile}")
set(_libs "")
if(KS_ENABLE_LIBCXX_EXPERIMENTAL)
    string(APPEND _flags " -fexperimental-library")
    string(APPEND _libs "\"${KS_LLVM_ROOT}/lib/c++/libc++experimental.a\" ")
endif()
foreach(_runtime IN ITEMS
        lib/c++/libc++.dylib lib/c++/libc++abi.dylib
        lib/unwind/libunwind.dylib)
    string(APPEND _libs "\"${KS_LLVM_ROOT}/${_runtime}\" ")
endforeach()
set(CMAKE_CXX_FLAGS "${_flags}" CACHE STRING "LLVM runtime selection" FORCE)
set(CMAKE_CXX_STANDARD_LIBRARIES "${_libs}" CACHE STRING "LLVM runtime libraries" FORCE)
set(CMAKE_BUILD_RPATH "${KS_LLVM_ROOT}/lib/c++;${KS_LLVM_ROOT}/lib/unwind"
    CACHE STRING "LLVM build runtime paths" FORCE)

list(APPEND CMAKE_TRY_COMPILE_PLATFORM_VARIABLES
    KS_LLVM_ROOT KS_ENABLE_LIBCXX_EXPERIMENTAL)
list(REMOVE_DUPLICATES CMAKE_TRY_COMPILE_PLATFORM_VARIABLES)
