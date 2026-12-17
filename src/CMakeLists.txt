# Metal 设备原语仅在 Engine 自身目标及内部诊断中可见。
include_directories("${PROJECT_SOURCE_DIR}/src/metal/private")

# 核心库及其sanitizer配置，供生产工具与测试共同使用。
if(ENGINE_ENABLE_METAL_MATVEC)
    add_subdirectory(metal/compat)
endif()

add_library(ks_core STATIC
        support/error.cpp
        support/json.cpp
        support/comparison.cpp
        support/comparison_fixture.cpp
        io/mapped_file.cpp
        io/container.cpp
        io/identity.cpp
        io/artifact_identity.cpp
        cpu/quant.cpp
        cpu/ops.cpp
        cpu/attention.cpp
        cpu/gated_delta.cpp
        cpu/activation_quant.cpp
        cpu/pointwise.cpp
        model/inspect.cpp
        model/image21_checkpoint.cpp
        model/qwen4.cpp
        model/qwen4_lookup.cpp
        moe/routing.cpp
        runtime/generation.cpp
        runtime/generation_selected.cpp
        runtime/generation_metrics.cpp
        runtime/graph.cpp
        runtime/tensor.cpp
        tokenizer/text_decoder.cpp
        tokenizer/qwen_tokenizer.cpp
        tokenizer/qwen_mlx_vocab.cpp
)
find_library(_engine_tokenizer_cf CoreFoundation REQUIRED)
target_link_libraries(ks_core PRIVATE "${_engine_tokenizer_cf}")
# 公开头显式登记，供IDE和CMake文件集展示；可选Metal实现仍由独立目标控制。
set(_engine_core_headers
        "${PROJECT_SOURCE_DIR}/include/kernstride/activation_quant.hpp"
        "${PROJECT_SOURCE_DIR}/include/kernstride/attention.hpp"
        "${PROJECT_SOURCE_DIR}/include/kernstride/comparison.hpp"
        "${PROJECT_SOURCE_DIR}/include/kernstride/comparison_fixture.hpp"
        "${PROJECT_SOURCE_DIR}/include/kernstride/container.hpp"
        "${PROJECT_SOURCE_DIR}/include/kernstride/error.hpp"
        "${PROJECT_SOURCE_DIR}/include/kernstride/gated_delta.hpp"
        "${PROJECT_SOURCE_DIR}/include/kernstride/generation.hpp"
        "${PROJECT_SOURCE_DIR}/include/kernstride/generation_metrics.hpp"
        "${PROJECT_SOURCE_DIR}/include/kernstride/generation_selected.hpp"
        "${PROJECT_SOURCE_DIR}/include/kernstride/graph.hpp"
        "${PROJECT_SOURCE_DIR}/include/kernstride/identity.hpp"
        "${PROJECT_SOURCE_DIR}/include/kernstride/json.hpp"
        "${PROJECT_SOURCE_DIR}/include/kernstride/mapped_file.hpp"
        "${PROJECT_SOURCE_DIR}/include/kernstride/model_config.hpp"
        "${PROJECT_SOURCE_DIR}/include/kernstride/moe_routing.hpp"
        "${PROJECT_SOURCE_DIR}/include/kernstride/ops.hpp"
        "${PROJECT_SOURCE_DIR}/include/kernstride/pointwise.hpp"
        "${PROJECT_SOURCE_DIR}/include/kernstride/projection.hpp"
        "${PROJECT_SOURCE_DIR}/include/kernstride/quant.hpp"
        "${PROJECT_SOURCE_DIR}/include/kernstride/quantized_projection.hpp"
        "${PROJECT_SOURCE_DIR}/include/kernstride/qwen4_model.hpp"
        "${PROJECT_SOURCE_DIR}/include/kernstride/qwen_tokenizer.hpp"
        "${PROJECT_SOURCE_DIR}/include/kernstride/resident_attention.hpp"
        "${PROJECT_SOURCE_DIR}/include/kernstride/resident_embedding.hpp"
        "${PROJECT_SOURCE_DIR}/include/kernstride/resident_greedy.hpp"
        "${PROJECT_SOURCE_DIR}/include/kernstride/resident_projection.hpp"
        "${PROJECT_SOURCE_DIR}/include/kernstride/resident_rope.hpp"
        "${PROJECT_SOURCE_DIR}/include/kernstride/resident_routing.hpp"
        "${PROJECT_SOURCE_DIR}/include/kernstride/resident_silu.hpp"
        "${PROJECT_SOURCE_DIR}/include/kernstride/rms_projection.hpp"
        "${PROJECT_SOURCE_DIR}/include/kernstride/tensor.hpp"
        "${PROJECT_SOURCE_DIR}/include/kernstride/text_decoder.hpp"
)
set(_engine_metal_headers
        "${PROJECT_SOURCE_DIR}/include/kernstride/image.hpp"
        "${PROJECT_SOURCE_DIR}/include/kernstride/inference_bridge.h"
        "${PROJECT_SOURCE_DIR}/include/kernstride/inference.hpp"
        "${PROJECT_SOURCE_DIR}/include/kernstride/qwen_gdn_math_profile.hpp"
        "${PROJECT_SOURCE_DIR}/include/kernstride/metal_tensor.hpp"
)
target_sources(ks_core PUBLIC
        FILE_SET HEADERS
        BASE_DIRS "${PROJECT_SOURCE_DIR}/include"
        FILES ${_engine_core_headers} ${_engine_metal_headers}
)
source_group("Public Headers\\Core" FILES ${_engine_core_headers})
source_group("Public Headers\\Metal" FILES ${_engine_metal_headers})
target_include_directories(ks_core PUBLIC "${PROJECT_SOURCE_DIR}/include")
target_compile_features(ks_core PUBLIC cxx_std_23)
target_compile_options(ks_core PRIVATE ${ENGINE_CXX_COMPILE_OPTIONS})
if (ENGINE_SANITIZERS)
    target_compile_options(ks_core PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(ks_core PUBLIC -fsanitize=address,undefined -fno-sanitize-link-runtime)
    target_link_libraries(ks_core PUBLIC "${KS_ASAN_RUNTIME}")
    target_compile_definitions(ks_core PUBLIC KS_EXPECTED_ASAN_RUNTIME="${KS_ASAN_RUNTIME}")
endif ()

if (ENGINE_ENABLE_METAL_MATVEC)
    add_subdirectory(metal)
endif ()
