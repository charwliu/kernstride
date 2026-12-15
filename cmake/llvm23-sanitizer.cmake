# LLVM的Darwin ASan动态库默认可能导入系统C++。只修补构建目录内的副本，
# 不改LLVM安装或其他正在执行的冻结构建；签名后通过前置RPATH选择此副本。
execute_process(COMMAND "${CMAKE_CXX_COMPILER}" --no-default-config -print-runtime-dir
    RESULT_VARIABLE _muser_rt_result OUTPUT_VARIABLE _muser_rt_dir OUTPUT_STRIP_TRAILING_WHITESPACE)
if(NOT _muser_rt_result EQUAL 0)
    message(FATAL_ERROR "Cannot locate the selected LLVM sanitizer runtime")
endif()
set(KS_ORIGINAL_ASAN_RUNTIME "${_muser_rt_dir}/libclang_rt.asan_osx_dynamic.dylib")
if(NOT EXISTS "${KS_ORIGINAL_ASAN_RUNTIME}")
    message(FATAL_ERROR "Missing selected LLVM Darwin ASan runtime")
endif()
set(KS_ASAN_RUNTIME_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/llvm23-sanitizer-runtime")
set(KS_ASAN_RUNTIME "${KS_ASAN_RUNTIME_DIRECTORY}/libclang_rt.asan_osx_dynamic.dylib")
set(_muser_rt_profile "llvm23-own-cxx-asan-runtime-v1\nclang-default-config=disabled\n")
foreach(_muser_rt_input IN ITEMS "${KS_ORIGINAL_ASAN_RUNTIME}"
    "${KS_LLVM_ROOT}/lib/c++/libc++.dylib" "${KS_LLVM_ROOT}/lib/c++/libc++abi.dylib"
    "${KS_LLVM_ROOT}/lib/unwind/libunwind.dylib" /usr/bin/install_name_tool /usr/bin/codesign)
    file(SHA256 "${_muser_rt_input}" _muser_rt_hash)
    string(APPEND _muser_rt_profile "${_muser_rt_input}|${_muser_rt_hash}\n")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_muser_rt_input}")
endforeach()
set(_muser_rt_reuse FALSE)
if(EXISTS "${KS_ASAN_RUNTIME}" AND EXISTS "${KS_ASAN_RUNTIME_DIRECTORY}/profile.txt"
    AND EXISTS "${KS_ASAN_RUNTIME_DIRECTORY}/runtime.sha256")
    file(READ "${KS_ASAN_RUNTIME_DIRECTORY}/profile.txt" _muser_rt_previous_profile)
    file(READ "${KS_ASAN_RUNTIME_DIRECTORY}/runtime.sha256" _muser_rt_expected)
    file(SHA256 "${KS_ASAN_RUNTIME}" _muser_rt_actual)
    if(_muser_rt_previous_profile STREQUAL _muser_rt_profile AND _muser_rt_expected STREQUAL _muser_rt_actual)
        set(_muser_rt_reuse TRUE)
    endif()
endif()
if(NOT _muser_rt_reuse)
    file(MAKE_DIRECTORY "${KS_ASAN_RUNTIME_DIRECTORY}")
    string(RANDOM LENGTH 16 ALPHABET 0123456789abcdef _muser_rt_nonce)
    set(_muser_rt_pending "${KS_ASAN_RUNTIME_DIRECTORY}/runtime-${_muser_rt_nonce}.pending")
    configure_file("${KS_ORIGINAL_ASAN_RUNTIME}" "${_muser_rt_pending}" COPYONLY)
    file(CHMOD "${_muser_rt_pending}" PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE
        GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE)
    execute_process(COMMAND /usr/bin/install_name_tool
        -change /usr/lib/libc++.1.dylib @rpath/libc++.1.dylib
        -change /usr/lib/libc++abi.dylib @rpath/libc++abi.1.dylib
        -change /usr/lib/libc++abi.1.dylib @rpath/libc++abi.1.dylib
        "${_muser_rt_pending}" RESULT_VARIABLE _muser_rt_result ERROR_VARIABLE _muser_rt_error)
    if(NOT _muser_rt_result EQUAL 0)
        message(FATAL_ERROR "Cannot rebind the local ASan runtime: ${_muser_rt_error}")
    endif()
    execute_process(COMMAND /usr/bin/codesign --force --sign - --timestamp=none
        --identifier org.muser.llvm23.asan-runtime "${_muser_rt_pending}"
        RESULT_VARIABLE _muser_rt_result ERROR_VARIABLE _muser_rt_error)
    if(NOT _muser_rt_result EQUAL 0)
        message(FATAL_ERROR "Cannot sign the local ASan runtime: ${_muser_rt_error}")
    endif()
    execute_process(COMMAND /usr/bin/codesign --verify --strict "${_muser_rt_pending}"
        RESULT_VARIABLE _muser_rt_result ERROR_VARIABLE _muser_rt_error)
    if(NOT _muser_rt_result EQUAL 0)
        message(FATAL_ERROR "Invalid local ASan runtime signature: ${_muser_rt_error}")
    endif()
    execute_process(COMMAND /usr/bin/otool -L "${_muser_rt_pending}"
        RESULT_VARIABLE _muser_rt_result OUTPUT_VARIABLE _muser_rt_imports ERROR_VARIABLE _muser_rt_error)
    if(NOT _muser_rt_result EQUAL 0 OR _muser_rt_imports MATCHES "/usr/lib/libc[+][+]")
        message(FATAL_ERROR "Local ASan runtime still imports system C++: ${_muser_rt_imports} ${_muser_rt_error}")
    endif()
    file(RENAME "${_muser_rt_pending}" "${KS_ASAN_RUNTIME}")
    file(SHA256 "${KS_ASAN_RUNTIME}" _muser_rt_hash)
    file(WRITE "${KS_ASAN_RUNTIME_DIRECTORY}/runtime.sha256" "${_muser_rt_hash}")
    file(WRITE "${KS_ASAN_RUNTIME_DIRECTORY}/profile.txt" "${_muser_rt_profile}")
    file(WRITE "${KS_ASAN_RUNTIME_DIRECTORY}/imports.txt" "${_muser_rt_imports}")
endif()
execute_process(COMMAND /usr/bin/codesign --verify --strict "${KS_ASAN_RUNTIME}"
    RESULT_VARIABLE _muser_rt_result ERROR_VARIABLE _muser_rt_error)
if(NOT _muser_rt_result EQUAL 0)
    message(FATAL_ERROR "Invalid cached local ASan runtime signature: ${_muser_rt_error}")
endif()
execute_process(COMMAND /usr/bin/otool -L "${KS_ASAN_RUNTIME}"
    RESULT_VARIABLE _muser_rt_result OUTPUT_VARIABLE _muser_rt_imports ERROR_VARIABLE _muser_rt_error)
if(NOT _muser_rt_result EQUAL 0 OR _muser_rt_imports MATCHES "/usr/lib/libc[+][+]")
    message(FATAL_ERROR "Cached local ASan runtime imports system C++: ${_muser_rt_imports} ${_muser_rt_error}")
endif()
# Clang仍可自动追加其原始运行库目录，因此此目录必须先于原目录。
list(PREPEND CMAKE_BUILD_RPATH "${KS_ASAN_RUNTIME_DIRECTORY}")
