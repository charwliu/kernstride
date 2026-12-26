# 通用Metal生产库及离线MSL产物；SDK/工具链参数由cmake基础配置提供。
add_library(ks_metal STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/matvec.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/tensor.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/projection.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/qwen/qwen4_projection.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/qwen/qwen4_graph.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/quantized_projection.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/implementation.cpp"
)
# metal-cpp的SharedPtr析构通过空代理发送release；必须保留Objective-C的nil语义。
# 否则LLVM可把SDK返回nil后的异常清理优化为unreachable，实际错误将触发SIGTRAP。
# PUBLIC同时约束链接本目标、直接使用SDK代理的探针；不修改CPU核心或冻结vendor头。
target_link_libraries(ks_metal PUBLIC ks_metal_cpp_compat)
option(KS_TEST_EXPERT_IO "Enable worker short-read injection in an isolated test build" OFF)
if(KS_TEST_EXPERT_IO)
    target_compile_definitions(ks_metal PRIVATE KS_TEST_EXPERT_IO=1)
endif()
target_include_directories(ks_metal SYSTEM PRIVATE "${KS_METAL_CPP_ROOT}")
target_link_libraries(ks_metal PUBLIC ks_core "${_engine_foundation}" "${_engine_corefoundation}"
    "${_engine_metal_framework}" "${_engine_iokit}")
target_compile_options(ks_metal PRIVATE -fblocks ${ENGINE_CXX_FP_OPTIONS} ${ENGINE_CXX_WARNING_OPTIONS})
# 所有生产 AIR 单元共用构建指纹中的 Metal 浮点和优化参数。
add_custom_command(OUTPUT "${PROJECT_BINARY_DIR}/matvec.air"
    COMMAND "${_metal}" ${_metal_flags} -I "${CMAKE_CURRENT_SOURCE_DIR}" -MD -MF "${PROJECT_BINARY_DIR}/matvec.d"
        -c "${PROJECT_SOURCE_DIR}/src/metal/matvec.metal" -o "${PROJECT_BINARY_DIR}/matvec.air"
    DEPENDS "${PROJECT_SOURCE_DIR}/src/metal/matvec.metal"
        "${_metal}" "${CMAKE_OSX_SYSROOT}/SDKSettings.json"
    DEPFILE "${PROJECT_BINARY_DIR}/matvec.d" VERBATIM)
# Tensor reference arithmetic shares the production precision flags.
add_custom_command(OUTPUT "${PROJECT_BINARY_DIR}/tensor-reference.air"
    COMMAND "${_metal}" ${_metal_flags} -MD -MF "${PROJECT_BINARY_DIR}/tensor-reference.d"
        -c "${CMAKE_CURRENT_SOURCE_DIR}/tensor_reference_program.metal" -o "${PROJECT_BINARY_DIR}/tensor-reference.air"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tensor_reference_program.metal" "${_metal}" "${CMAKE_OSX_SYSROOT}/SDKSettings.json"
    DEPFILE "${PROJECT_BINARY_DIR}/tensor-reference.d" VERBATIM)
# BF16 RoPE 和 SDPA 独立编译，保留各自的浮点收缩行为。
add_custom_command(OUTPUT "${PROJECT_BINARY_DIR}/bf16-native-rope.air"
    COMMAND "${_metal}" ${_metal_flags} -MD -MF "${PROJECT_BINARY_DIR}/bf16-native-rope.d"
        -c "${PROJECT_SOURCE_DIR}/src/metal/bf16_native_rope.metal" -o "${PROJECT_BINARY_DIR}/bf16-native-rope.air"
    DEPENDS "${PROJECT_SOURCE_DIR}/src/metal/bf16_native_rope.metal" "${_metal}" "${CMAKE_OSX_SYSROOT}/SDKSettings.json"
    DEPFILE "${PROJECT_BINARY_DIR}/bf16-native-rope.d" VERBATIM)
add_custom_command(OUTPUT "${PROJECT_BINARY_DIR}/bf16-sdpa.air"
    COMMAND "${_metal}" ${_metal_flags} -MD -MF "${PROJECT_BINARY_DIR}/bf16-sdpa.d"
        -c "${PROJECT_SOURCE_DIR}/src/metal/bf16_sdpa.metal" -o "${PROJECT_BINARY_DIR}/bf16-sdpa.air"
    DEPENDS "${PROJECT_SOURCE_DIR}/src/metal/bf16_sdpa.metal" "${_metal}" "${CMAKE_OSX_SYSROOT}/SDKSettings.json"
    DEPFILE "${PROJECT_BINARY_DIR}/bf16-sdpa.d" VERBATIM)
add_custom_command(OUTPUT "${PROJECT_BINARY_DIR}/tensor-tiled-moe.air"
    COMMAND "${_metal}" ${_metal_flags} -Wall -Wextra -Werror
        -MD -MF "${PROJECT_BINARY_DIR}/tensor-tiled-moe.d"
        -c "${CMAKE_CURRENT_SOURCE_DIR}/tensor_tiled_moe.metal" -o "${PROJECT_BINARY_DIR}/tensor-tiled-moe.air"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tensor_tiled_moe.metal" "${_metal}" "${CMAKE_OSX_SYSROOT}/SDKSettings.json"
    DEPFILE "${PROJECT_BINARY_DIR}/tensor-tiled-moe.d" VERBATIM)
add_custom_command(OUTPUT "${PROJECT_BINARY_DIR}/tensor-tiled-affine.air"
    COMMAND "${_metal}" ${_metal_flags} -Wall -Wextra -Werror
        -MD -MF "${PROJECT_BINARY_DIR}/tensor-tiled-affine.d"
        -c "${CMAKE_CURRENT_SOURCE_DIR}/tensor_tiled_affine.metal" -o "${PROJECT_BINARY_DIR}/tensor-tiled-affine.air"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tensor_tiled_affine.metal" "${_metal}" "${CMAKE_OSX_SYSROOT}/SDKSettings.json"
    DEPFILE "${PROJECT_BINARY_DIR}/tensor-tiled-affine.d" VERBATIM)
add_custom_command(OUTPUT "${PROJECT_BINARY_DIR}/tensor-tiled-native-ops.air"
    COMMAND "${_metal}" ${_metal_flags} -Wall -Wextra -Werror
        -MD -MF "${PROJECT_BINARY_DIR}/tensor-tiled-native-ops.d"
        -c "${CMAKE_CURRENT_SOURCE_DIR}/tensor_tiled_native_ops.metal" -o "${PROJECT_BINARY_DIR}/tensor-tiled-native-ops.air"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tensor_tiled_native_ops.metal" "${_metal}" "${CMAKE_OSX_SYSROOT}/SDKSettings.json"
    DEPFILE "${PROJECT_BINARY_DIR}/tensor-tiled-native-ops.d" VERBATIM)
add_custom_command(OUTPUT "${PROJECT_BINARY_DIR}/tensor-vision.air"
    COMMAND "${_metal}" ${_metal_flags} -Wall -Wextra -Werror
        -MD -MF "${PROJECT_BINARY_DIR}/tensor-vision.d"
        -c "${CMAKE_CURRENT_SOURCE_DIR}/tensor_vision.metal" -o "${PROJECT_BINARY_DIR}/tensor-vision.air"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tensor_audio.metal" "${CMAKE_CURRENT_SOURCE_DIR}/tensor_image.metal" "${CMAKE_CURRENT_SOURCE_DIR}/tensor_vision.metal" "${_metal}" "${CMAKE_OSX_SYSROOT}/SDKSettings.json"
    DEPFILE "${PROJECT_BINARY_DIR}/tensor-vision.d" VERBATIM)
set(_matvec_shared_air
    "${PROJECT_BINARY_DIR}/tensor-vision.air"
    "${PROJECT_BINARY_DIR}/tensor-tiled-native-ops.air"
    "${PROJECT_BINARY_DIR}/tensor-tiled-moe.air"
    "${PROJECT_BINARY_DIR}/tensor-tiled-affine.air"
    "${PROJECT_BINARY_DIR}/matvec.air" "${PROJECT_BINARY_DIR}/bf16-native-rope.air" "${PROJECT_BINARY_DIR}/bf16-sdpa.air")
add_custom_command(OUTPUT "${PROJECT_BINARY_DIR}/matvec.metallib"
        "${PROJECT_BINARY_DIR}/metal-matvec-output.sha256"
    COMMAND "${_metallib}" "${PROJECT_BINARY_DIR}/tensor-reference.air" ${_matvec_shared_air}
        -o "${PROJECT_BINARY_DIR}/matvec.metallib"
    COMMAND "${CMAKE_COMMAND}" "-DMETAL_OUTPUT_DIRECTORY=${PROJECT_BINARY_DIR}"
        -P "${PROJECT_SOURCE_DIR}/cmake/metal-output-seal.cmake"
    DEPENDS "${PROJECT_BINARY_DIR}/tensor-reference.air" ${_matvec_shared_air} "${_metallib}"
        "${PROJECT_BINARY_DIR}/metal-matvec-profile.txt"
        "${PROJECT_BINARY_DIR}/metal-matvec-headers.sha256"
        "${PROJECT_SOURCE_DIR}/cmake/metal-output-seal.cmake" "${PROJECT_SOURCE_DIR}/cmake/metal-output-identity.cmake" VERBATIM)
add_custom_target(ks_metal_shaders ALL DEPENDS "${PROJECT_BINARY_DIR}/matvec.metallib"
    "${PROJECT_BINARY_DIR}/metal-matvec-output.sha256")
add_dependencies(ks_metal ks_metal_shaders)

add_library(ks_vision STATIC qwen/speech.cpp qwen/vision.cpp qwen/image21.cpp)
target_compile_definitions(ks_vision PRIVATE ACCELERATE_NEW_LAPACK KS_TTS_SESSION)
target_link_libraries(ks_vision PRIVATE "-framework Accelerate" "-framework CoreGraphics" "-framework ImageIO" "-framework CoreFoundation" z)
target_include_directories(ks_vision SYSTEM PRIVATE "${KS_METAL_CPP_ROOT}")
target_compile_options(ks_vision PRIVATE -fblocks)
target_link_libraries(ks_vision PRIVATE ks_core ks_metal_cpp_compat)
target_link_libraries(ks_metal PUBLIC ks_vision)
