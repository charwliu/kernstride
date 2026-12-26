# 生产命令和共用CLI库；数值/故障探针由tests目录管理。
add_executable(ks_inspect inspect.cpp)
target_link_libraries(ks_inspect PRIVATE ks_core)
add_library(ks_generation_cli STATIC qwen4_generate.cpp generation_request.cpp chat.cpp)
target_link_libraries(ks_generation_cli PUBLIC ks_core)
target_compile_options(ks_generation_cli PRIVATE ${ENGINE_CXX_COMPILE_OPTIONS})
add_executable(kernstride generate.cpp)
if(BUILD_TESTING)
    target_compile_definitions(kernstride PRIVATE KS_TEST_MODEL_LOCK=1)
endif()
find_program(KS_SWIFTC swiftc REQUIRED)
set(KS_SPEECH_WORKER "${PROJECT_BINARY_DIR}/ks_speech_worker")
add_custom_command(OUTPUT "${KS_SPEECH_WORKER}"
    COMMAND "${KS_SWIFTC}" -parse-as-library -O -target "arm64-apple-macos${CMAKE_OSX_DEPLOYMENT_TARGET}"
            -import-objc-header "${CMAKE_CURRENT_SOURCE_DIR}/server/speech_locale.h"
            "${CMAKE_CURRENT_SOURCE_DIR}/SpeechWorker.swift" "${CMAKE_CURRENT_SOURCE_DIR}/QwenSpeech.swift" -o "${KS_SPEECH_WORKER}"
    DEPENDS SpeechWorker.swift QwenSpeech.swift server/speech_locale.h VERBATIM)
add_custom_target(ks_speech_backend DEPENDS "${KS_SPEECH_WORKER}")
add_dependencies(kernstride ks_speech_backend)
target_sources(kernstride PRIVATE speech.cpp)
target_link_libraries(kernstride PRIVATE ks_generation_cli)
target_compile_options(kernstride PRIVATE ${ENGINE_CXX_COMPILE_OPTIONS})
add_library(ks_comparison_cli STATIC comparison_run.cpp)
add_executable(ks_compare compare.cpp)
target_link_libraries(ks_compare PRIVATE ks_comparison_cli)
target_link_libraries(ks_comparison_cli PUBLIC ks_core)
target_compile_options(ks_comparison_cli PRIVATE ${ENGINE_CXX_COMPILE_OPTIONS})
if(ENGINE_ENABLE_METAL_MATVEC)
    target_include_directories(ks_generation_cli PRIVATE "${PROJECT_SOURCE_DIR}/src/metal")
    target_link_libraries(ks_generation_cli PRIVATE ks_metal)
    target_compile_definitions(ks_generation_cli PUBLIC ENGINE_HAS_METAL_PROJECTION=1 ENGINE_HAS_METAL_QUANTIZED_PROJECTION=1)
endif()

if(ENGINE_ENABLE_METAL_MATVEC)
    set(_cli_metallib "${PROJECT_BINARY_DIR}/matvec.metallib")
    set(_metal_tools kernstride)
    foreach(_tool IN LISTS _metal_tools)
        target_link_options(${_tool} PRIVATE
            "LINKER:SHELL:-sectcreate __TEXT __muser_metal \"${_cli_metallib}\""
            "LINKER:-sectalign,__TEXT,__muser_metal,10")
        set_property(TARGET ${_tool} APPEND PROPERTY LINK_DEPENDS "${_cli_metallib}")
        add_dependencies(${_tool} ks_metal_shaders)
    endforeach()
endif()

if(ENGINE_ENABLE_INSTALL)
    add_executable(ks_runtime_info runtime_info.cpp)
    target_link_libraries(ks_runtime_info PRIVATE ks_core)
    target_compile_definitions(ks_runtime_info PRIVATE KS_BUILD_LLVM_ROOT="${KS_LLVM_ROOT}")
    target_compile_options(ks_runtime_info PRIVATE ${ENGINE_CXX_COMPILE_OPTIONS})
endif()

target_sources(ks_generation_cli PRIVATE server/worker.cpp)
target_include_directories(ks_generation_cli PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")

if(ENGINE_ENABLE_METAL_MATVEC)
    target_sources(kernstride PRIVATE server/media.mm image.cpp)
    target_include_directories(kernstride PRIVATE "${PROJECT_SOURCE_DIR}/src/metal/qwen")
    set_source_files_properties(server/media.mm PROPERTIES LANGUAGE CXX COMPILE_OPTIONS "-x;objective-c++;-fobjc-arc;-fblocks;-Wno-deprecated-declarations")
    target_link_libraries(kernstride PRIVATE "-framework ImageIO" "-framework CoreGraphics" "-framework AVFoundation" "-framework CoreMedia" "-framework CoreVideo" "-framework Metal")
endif()

find_path(KS_BOOST_INCLUDE boost/json/src.hpp HINTS /opt/homebrew/include /usr/local/include REQUIRED)
add_library(ks_artifact STATIC server/json.cpp server/artifact_hash.cpp)
target_include_directories(ks_artifact SYSTEM PUBLIC "${KS_BOOST_INCLUDE}")
target_link_libraries(ks_artifact PUBLIC ks_core)
add_library(ks_frontend STATIC server/chat.cpp server/command.cpp server/protocol.cpp server/media.cpp server/http.cpp server/cli.cpp)
target_link_libraries(ks_frontend PUBLIC ks_artifact ks_generation_cli "-lcurl")
target_link_libraries(kernstride PRIVATE ks_frontend)

# App-facing local worker runtime. No listener or client-side HTTP transport.
add_library(ks_inference SHARED server/http.cpp server/chat.cpp)
target_link_libraries(ks_inference PRIVATE ks_frontend)
target_include_directories(ks_inference PUBLIC "${PROJECT_SOURCE_DIR}/include")
add_dependencies(ks_inference kernstride)
if(ENGINE_ENABLE_METAL_MATVEC)
    target_link_options(ks_inference PRIVATE
        "LINKER:SHELL:-sectcreate __TEXT __muser_metal ${_cli_metallib}"
        "LINKER:-sectalign,__TEXT,__muser_metal,10")
    set_property(TARGET ks_inference APPEND PROPERTY LINK_DEPENDS "${_cli_metallib}")
endif()

add_executable(ks_pack_image21 pack_image21.cpp)
target_link_libraries(ks_pack_image21 PRIVATE ks_artifact)
target_compile_options(ks_pack_image21 PRIVATE ${ENGINE_CXX_COMPILE_OPTIONS})

# Single-process text and vision API. Keep the LLVM C++ runtime private to
# this library so that a Swift host can continue using Apple's system libc++.
if(ENGINE_ENABLE_METAL_MATVEC)
    add_library(ks_chat SHARED local_chat.cpp server/media.mm)
    target_include_directories(ks_chat SYSTEM PRIVATE "${KS_BOOST_INCLUDE}")
    target_include_directories(ks_chat PRIVATE "${PROJECT_SOURCE_DIR}/src/metal/qwen")
    target_link_libraries(ks_chat PRIVATE ks_generation_cli
        "-framework ImageIO" "-framework CoreGraphics" "-framework AVFoundation"
        "-framework CoreMedia" "-framework CoreVideo" "-framework Metal")
    target_link_options(ks_chat PRIVATE
        "LINKER:SHELL:-sectcreate __TEXT __muser_metal \"${_cli_metallib}\""
        "LINKER:-sectalign,__TEXT,__muser_metal,10"
        "LINKER:-exported_symbol,_ks_chat_*"
        "LINKER:-exported_symbol,_ks_tts_*"
        "LINKER:-u,_ks_tts_open"
        "LINKER:-dead_strip_dylibs")
    target_link_libraries(ks_chat PRIVATE "${KS_LLVM_ROOT}/lib/c++/libc++.a"
        "${KS_LLVM_ROOT}/lib/c++/libc++abi.a" "${KS_LLVM_ROOT}/lib/unwind/libunwind.a")
    set_target_properties(ks_chat PROPERTIES SKIP_BUILD_RPATH YES LINK_DEPENDS "${_cli_metallib}")
    add_dependencies(ks_chat ks_metal_shaders)
endif()
