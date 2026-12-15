# Metal SDK、工具、数学选项和来源指纹等基础配置；目标定义位于src/metal与tests。
set(KS_METAL_CPP_ROOT "" CACHE PATH "Offline metal-cpp source directory")
include("${CMAKE_CURRENT_LIST_DIR}/metal-cpp-compat.cmake")
if(DEFINED KS_METAL_CPP_SOURCE_ROOT)
    set(KS_METAL_CPP_ROOT "${KS_METAL_CPP_SOURCE_ROOT}")
endif()
file(REAL_PATH "${KS_METAL_CPP_ROOT}" KS_METAL_CPP_ROOT)
foreach(_file IN ITEMS Foundation/Foundation.hpp Metal/Metal.hpp LICENSE.txt)
    if(NOT EXISTS "${KS_METAL_CPP_ROOT}/${_file}")
        message(FATAL_ERROR "Missing metal-cpp file: ${_file}")
    endif()
endforeach()

# Hash the original headers, in sorted relative-path order; no network or Git
# executable is needed during configuration or normal builds.
file(GLOB _headers CONFIGURE_DEPENDS RELATIVE "${KS_METAL_CPP_ROOT}"
    "${KS_METAL_CPP_ROOT}/Foundation/*.hpp"
    "${KS_METAL_CPP_ROOT}/Metal/*.hpp")
list(SORT _headers)
set(_header_manifest "")
foreach(_header IN LISTS _headers)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
        "${KS_METAL_CPP_ROOT}/${_header}")
    file(SHA256 "${KS_METAL_CPP_ROOT}/${_header}" _hash)
    string(APPEND _header_manifest "${_header}|${_hash}\n")
endforeach()
string(SHA256 _header_hash "${_header_manifest}")
if(NOT _header_hash STREQUAL "07c7c942886738a42b00c84404596c6cb051ecfb8cf3b451ce6ec94b731ff526")
    message(FATAL_ERROR "Use unmodified apple/metal-cpp 27c4382b7151d55a51692cdcb27aaa98752240de headers")
endif()
file(SHA256 "${KS_METAL_CPP_ROOT}/LICENSE.txt" _license_hash)
if(NOT _license_hash STREQUAL "f4e92c7fe2aa066e294c0da9d08683dc9fb741ee6e6debbfad99a0c96e07c1f2")
    message(FATAL_ERROR "Unexpected metal-cpp license file")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/metal-matvec-headers.sha256" "${_header_manifest}")
engine_prepare_metal_cpp("${KS_METAL_CPP_ROOT}")

set(KS_METAL_TOOLCHAIN_BIN "" CACHE PATH "Explicit Apple Metal toolchain bin directory")
foreach(_tool IN ITEMS metal metallib)
    if(KS_METAL_TOOLCHAIN_BIN)
        set(_path "${KS_METAL_TOOLCHAIN_BIN}/${_tool}")
        set(_result 0)
    else()
        execute_process(COMMAND xcrun --sdk "${CMAKE_OSX_SYSROOT}" --find "${_tool}"
            RESULT_VARIABLE _result OUTPUT_VARIABLE _path OUTPUT_STRIP_TRAILING_WHITESPACE)
    endif()
    if(NOT _result EQUAL 0 OR NOT EXISTS "${_path}")
        message(FATAL_ERROR "The selected SDK needs the ${_tool} tool")
    endif()
    set(_${_tool} "${_path}")
endforeach()
execute_process(COMMAND "${_metal}" --version RESULT_VARIABLE _result
    OUTPUT_VARIABLE _metal_version ERROR_VARIABLE _metal_error)
if(NOT _result EQUAL 0)
    message(FATAL_ERROR "Metal compiler unavailable: ${_metal_error}")
endif()
file(SHA256 "${_metal}" _metal_hash)
file(SHA256 "${_metallib}" _metallib_hash)
file(SHA256 "${CMAKE_OSX_SYSROOT}/SDKSettings.json" _sdk_hash)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_metal}" "${_metallib}")
file(GLOB _tiled_kernel_sources CONFIGURE_DEPENDS
    RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}/src/metal"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/kernels/*.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/tensor_tiled_*.metal")
list(SORT _tiled_kernel_sources)
set(_tiled_kernel_manifest "")
foreach(_file IN LISTS _tiled_kernel_sources)
    set(_source "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/${_file}")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_source}")
    file(SHA256 "${_source}" _digest)
    string(APPEND _tiled_kernel_manifest "${_file}|${_digest}\n")
endforeach()
string(SHA256 _tiled_kernel_hash "${_tiled_kernel_manifest}")
file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/matvec.metal" _shader_hash)
file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/floating_expert.metal" _floating_expert_hash)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/floating_expert.metal")
file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/activation_quant.metal" _activation_shader_hash)
file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/rms_norm.metal" _rms_shader_hash)
file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/rms_certified.metal" _rms_certified_shader_hash)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/rms_certified.metal")
file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/pointwise.metal" _pointwise_shader_hash)
file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/rotary.metal" _rotary_shader_hash)
file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/embedding.metal" _embedding_shader_hash)
file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/embedding_q8.metal" _q8_embedding_shader_hash)
file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/argmax.metal" _argmax_shader_hash)
file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/mxfp8.metal" _mxfp8_shader_hash)
file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/bf16.metal" _bf16_shader_hash)
file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/bf16_grouped_rms.metal" _bf16_norm_shader_hash)
file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/bf16_native_rope.metal" _bf16_rope_shader_hash)
file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/bf16_eager_rope.metal" _bf16_eager_rope_shader_hash)
file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/bf16_eager_rope_frequencies.inc" _bf16_eager_rope_frequencies_hash)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/bf16_eager_rope.metal"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/bf16_eager_rope_frequencies.inc")
file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/bf16_sdpa.metal" _bf16_attention_shader_hash)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/bf16_sdpa.metal")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/bf16_native_rope.metal")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/bf16_grouped_rms.metal")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/bf16.metal")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/mxfp8.metal")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/argmax.metal")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/embedding_q8.metal")
file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/fma.metal" _fma_shader_hash)
file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/attention.metal" _attention_shader_hash)
file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/silu.metal" _silu_shader_hash)
file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/routing.metal" _routing_shader_hash)
file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/tensor_argsort.metal" _qwen_argsort_shader_hash)
file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/tensor_routing.metal" _qwen_routing_shader_hash)
file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/tensor_moe_dispatch.metal" _qwen_graph_shader_hash)
file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/tensor_fused_graph.metal" _qwen_fused_graph_shader_hash)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/tensor_fused_graph.metal")
file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/tensor_moe_pipeline.metal" _qwen_moe_pipeline_shader_hash)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/tensor_moe_pipeline.metal")
file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/packed_native.metal" _packed_native_shader_hash)
file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/arm16_native.metal" _arm16_native_shader_hash)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/tensor_argsort.metal"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/tensor_routing.metal")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/tensor_moe_dispatch.metal"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/packed_native.metal")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/arm16_native.metal")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/routing.metal")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${KS_METAL_CPP_ROOT}/LICENSE.txt"
    "${CMAKE_OSX_SYSROOT}/SDKSettings.json"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/matvec.metal")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/activation_quant.metal"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/rms_norm.metal")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/pointwise.metal"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/rotary.metal")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/embedding.metal")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/fma.metal")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/attention.metal")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/silu.metal")
file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/delta.metal" _delta_shader_hash)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/delta.metal")
file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/conv.metal" _conv_shader_hash)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/conv.metal")
file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/gdn_norm.metal" _gdn_norm_shader_hash)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/gdn_norm.metal")
file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/gdn_gates.metal" _gdn_gates_shader_hash)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/gdn_gates.metal")
file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/head_norm.metal" _head_norm_shader_hash)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/head_norm.metal")
# 新参考数学的独立包含文件也进入配置指纹，避免只更新子着色器却沿用旧来源记录。
file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/reference_math.metal" _reference_math_hash)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/reference_math.metal")
file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/src/math/reference_tables.hpp" _reference_table_hash)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/math/reference_tables.hpp")
file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/half_fma.metal" _half_fma_shader_hash)
file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/half_dot.metal" _half_dot_shader_hash)
file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/f16_attention.metal" _f16_attention_shader_hash)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/f16_attention.metal")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/half_dot.metal")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/half_fma.metal")
# Use the Metal compiler default floating-point mode for every AIR unit.
set(_metal_flags -std=metal4.0 -O3
    "-mmacosx-version-min=${CMAKE_OSX_DEPLOYMENT_TARGET}"
    -isysroot "${CMAKE_OSX_SYSROOT}")
string(SHA256 _profile "${KS_LLVM_PROFILE}|${KS_METAL_CPP_ROOT}|${_header_hash}|${_metal}|${_metal_hash}|${_metal_version}|${_metallib}|${_metallib_hash}|${_sdk_hash}|${_metal_flags}|${KS_METAL_CPP_COMPATIBILITY}|${KS_METAL_CPP_HOST_FLAGS}|${KS_METAL_CPP_OVERLAY_SHA}")
set(ENGINE_METAL_BUILD_PROFILE "${_profile}" CACHE INTERNAL "Metal build profile")
# 让 Ninja 在工具链指纹变化时重编译 AIR，并为新工具链隔离模块缓存。
set(_metal_module_cache_flag "-fmodules-cache-path=${CMAKE_CURRENT_BINARY_DIR}/metal-module-cache/${_profile}")
list(APPEND _metal_flags "${_metal_module_cache_flag}")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/metal-matvec-profile.txt"
    "metal-cpp=apple/metal-cpp@27c4382b7151d55a51692cdcb27aaa98752240de\nheaders_sha256=${_header_hash}\nlicense_sha256=${_license_hash}\nshader_sha256=${_shader_hash}\nmetal=${_metal}\nmetal_sha256=${_metal_hash}\n${_metal_version}metallib=${_metallib}\nmetallib_tool_sha256=${_metallib_hash}\nsdk_sha256=${_sdk_hash}\nflags=${_metal_flags}\nprofile_sha256=${_profile}\n")
file(APPEND "${CMAKE_CURRENT_BINARY_DIR}/metal-matvec-profile.txt" "activation_shader_sha256=${_activation_shader_hash}\n")
file(APPEND "${CMAKE_CURRENT_BINARY_DIR}/metal-matvec-profile.txt"
    "metal_cpp_compatibility=${KS_METAL_CPP_COMPATIBILITY}\nhost_sdk_flags=${KS_METAL_CPP_HOST_FLAGS}\nmetal_cpp_source_root=${KS_METAL_CPP_SOURCE_ROOT}\nmetal_cpp_include_root=${KS_METAL_CPP_ROOT}\nmetal_cpp_sharedptr_sha256=${KS_METAL_CPP_OVERLAY_SHA}\n")
file(APPEND "${CMAKE_CURRENT_BINARY_DIR}/metal-matvec-profile.txt" "tiled_kernel_shader_sha256=${_tiled_kernel_hash}\n")
file(APPEND "${CMAKE_CURRENT_BINARY_DIR}/metal-matvec-profile.txt" "floating_expert_shader_sha256=${_floating_expert_hash}\n")
file(APPEND "${CMAKE_CURRENT_BINARY_DIR}/metal-matvec-profile.txt" "rms_shader_sha256=${_rms_shader_hash}\n")
file(APPEND "${CMAKE_CURRENT_BINARY_DIR}/metal-matvec-profile.txt" "rms_certified_shader_sha256=${_rms_certified_shader_hash}\n")
file(APPEND "${CMAKE_CURRENT_BINARY_DIR}/metal-matvec-profile.txt" "pointwise_shader_sha256=${_pointwise_shader_hash}\n")
file(APPEND "${CMAKE_CURRENT_BINARY_DIR}/metal-matvec-profile.txt" "rotary_shader_sha256=${_rotary_shader_hash}\n")
file(APPEND "${CMAKE_CURRENT_BINARY_DIR}/metal-matvec-profile.txt" "embedding_shader_sha256=${_embedding_shader_hash}\n")
file(APPEND "${CMAKE_CURRENT_BINARY_DIR}/metal-matvec-profile.txt" "q8_embedding_shader_sha256=${_q8_embedding_shader_hash}\n")
file(APPEND "${CMAKE_CURRENT_BINARY_DIR}/metal-matvec-profile.txt" "argmax_shader_sha256=${_argmax_shader_hash}\n")
file(APPEND "${CMAKE_CURRENT_BINARY_DIR}/metal-matvec-profile.txt" "mxfp8_shader_sha256=${_mxfp8_shader_hash}\n")
file(APPEND "${CMAKE_CURRENT_BINARY_DIR}/metal-matvec-profile.txt" "bf16_shader_sha256=${_bf16_shader_hash}\n")
file(APPEND "${CMAKE_CURRENT_BINARY_DIR}/metal-matvec-profile.txt" "bf16_norm_shader_sha256=${_bf16_norm_shader_hash}\n")
file(APPEND "${CMAKE_CURRENT_BINARY_DIR}/metal-matvec-profile.txt" "bf16_rope_shader_sha256=${_bf16_rope_shader_hash}\n")
file(APPEND "${CMAKE_CURRENT_BINARY_DIR}/metal-matvec-profile.txt"
    "bf16_eager_rope_shader_sha256=${_bf16_eager_rope_shader_hash}\nbf16_eager_rope_frequencies_sha256=${_bf16_eager_rope_frequencies_hash}\n")
file(APPEND "${CMAKE_CURRENT_BINARY_DIR}/metal-matvec-profile.txt" "bf16_attention_shader_sha256=${_bf16_attention_shader_hash}\n")
file(APPEND "${CMAKE_CURRENT_BINARY_DIR}/metal-matvec-profile.txt" "fma_shader_sha256=${_fma_shader_hash}\n")
file(APPEND "${CMAKE_CURRENT_BINARY_DIR}/metal-matvec-profile.txt" "attention_shader_sha256=${_attention_shader_hash}\n")
file(APPEND "${CMAKE_CURRENT_BINARY_DIR}/metal-matvec-profile.txt" "silu_shader_sha256=${_silu_shader_hash}\n")

file(APPEND "${CMAKE_CURRENT_BINARY_DIR}/metal-matvec-profile.txt" "routing_shader_sha256=${_routing_shader_hash}\n")
file(APPEND "${CMAKE_CURRENT_BINARY_DIR}/metal-matvec-profile.txt"
    "qwen_argsort_shader_sha256=${_qwen_argsort_shader_hash}\nqwen_routing_shader_sha256=${_qwen_routing_shader_hash}\n")
file(APPEND "${CMAKE_CURRENT_BINARY_DIR}/metal-matvec-profile.txt"
    "qwen_graph_shader_sha256=${_qwen_graph_shader_hash}\npacked_native_shader_sha256=${_packed_native_shader_hash}\n")
file(APPEND "${CMAKE_CURRENT_BINARY_DIR}/metal-matvec-profile.txt"
    "qwen_fused_graph_shader_sha256=${_qwen_fused_graph_shader_hash}\n")
file(APPEND "${CMAKE_CURRENT_BINARY_DIR}/metal-matvec-profile.txt"
    "qwen_moe_pipeline_shader_sha256=${_qwen_moe_pipeline_shader_hash}\n")
file(APPEND "${CMAKE_CURRENT_BINARY_DIR}/metal-matvec-profile.txt"
    "arm16_native_shader_sha256=${_arm16_native_shader_hash}\n")

file(APPEND "${CMAKE_CURRENT_BINARY_DIR}/metal-matvec-profile.txt" "delta_shader_sha256=${_delta_shader_hash}\n")

file(APPEND "${CMAKE_CURRENT_BINARY_DIR}/metal-matvec-profile.txt" "conv_shader_sha256=${_conv_shader_hash}\n")

file(APPEND "${CMAKE_CURRENT_BINARY_DIR}/metal-matvec-profile.txt" "gdn_norm_shader_sha256=${_gdn_norm_shader_hash}\n")

file(APPEND "${CMAKE_CURRENT_BINARY_DIR}/metal-matvec-profile.txt" "gdn_gates_shader_sha256=${_gdn_gates_shader_hash}\n")

file(APPEND "${CMAKE_CURRENT_BINARY_DIR}/metal-matvec-profile.txt" "head_norm_shader_sha256=${_head_norm_shader_hash}\n")

file(APPEND "${CMAKE_CURRENT_BINARY_DIR}/metal-matvec-profile.txt" "reference_math_shader_sha256=${_reference_math_hash}\n")
file(APPEND "${CMAKE_CURRENT_BINARY_DIR}/metal-matvec-profile.txt" "reference_table_sha256=${_reference_table_hash}\n")
file(APPEND "${CMAKE_CURRENT_BINARY_DIR}/metal-matvec-profile.txt" "half_fma_shader_sha256=${_half_fma_shader_hash}\nhalf_dot_shader_sha256=${_half_dot_shader_hash}\nf16_attention_shader_sha256=${_f16_attention_shader_hash}\n")
find_library(_engine_foundation Foundation REQUIRED)
find_library(_engine_corefoundation CoreFoundation REQUIRED)
find_library(_engine_metal_framework Metal REQUIRED)
find_library(_engine_iokit IOKit REQUIRED)


foreach(_tensor_shader IN ITEMS tensor_bf16_batch tensor_bf16_batch_mma tensor_bf16_batch_activation
        tensor_vision tensor_image tensor_audio tensor_bf16_index tensor_graph_ops tensor_sequence tensor_simd_mma tensor_expert_grouping
        tensor_attention tensor_embedding tensor_float_storage tensor_integer_projection
        tensor_packed_params tensor_packed_projection tensor_precision tensor_rotary
        tensor_compensated_gdn tensor_compensated_rms
        tensor_reference_program tensor_reference_projection tensor_reference
        tensor_reference_routing tensor_reference_gdn tensor_tiled_moe tensor_tiled_affine tensor_tiled_native_ops
        qwen/qwen4_graph qwen/qwen4_dflash2)
    set(_tensor_shader_path "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/${_tensor_shader}.metal")
    file(SHA256 "${_tensor_shader_path}" _tensor_shader_hash)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_tensor_shader_path}")
    file(APPEND "${CMAKE_CURRENT_BINARY_DIR}/metal-matvec-profile.txt"
        "${_tensor_shader}_shader_sha256=${_tensor_shader_hash}\n")
endforeach()
