# 共用Metal的组件、性能和故障测试；仅BUILD_TESTING且Metal启用时加载。

# 测试侧观测当前完整会话的SDK buffer创建；采样运行不作为正式计时。

# 新旧逐头RMS入口及原Qwen首错守卫；默认不运行GPU，仅显式--run采集小资源。
add_executable(ks_qwen_head_rms_tests EXCLUDE_FROM_ALL "${PROJECT_SOURCE_DIR}/tests/metal/qwen_head_rms.cpp")
target_link_libraries(ks_qwen_head_rms_tests PRIVATE ks_metal Boost::ut)
target_compile_options(ks_qwen_head_rms_tests PRIVATE ${ENGINE_CXX_COMPILE_OPTIONS})

# 唯一Top8与原fused路由的完整小组件；只显式--run执行设备。
add_executable(ks_qwen_route_top8_tests EXCLUDE_FROM_ALL "${PROJECT_SOURCE_DIR}/tests/metal/qwen_routing_top8.cpp")
target_link_libraries(ks_qwen_route_top8_tests PRIVATE ks_metal Boost::ut)
target_compile_options(ks_qwen_route_top8_tests PRIVATE ${ENGINE_CXX_COMPILE_OPTIONS})

# 两库F16单次舍入与独立int128 oracle；仅手动--run，不读取模型。
add_executable(ks_half_native_tests EXCLUDE_FROM_ALL "${PROJECT_SOURCE_DIR}/tests/metal/half_native.cpp")
target_link_libraries(ks_half_native_tests PRIVATE ks_metal Boost::ut)
target_compile_options(ks_half_native_tests PRIVATE ${ENGINE_CXX_COMPILE_OPTIONS})
add_executable(ks_conditional_fallback_tests EXCLUDE_FROM_ALL "${PROJECT_SOURCE_DIR}/tests/metal/conditional_fallback.cpp")
target_link_libraries(ks_conditional_fallback_tests PRIVATE ks_metal Boost::ut)
target_compile_options(ks_conditional_fallback_tests PRIVATE ${ENGINE_CXX_COMPILE_OPTIONS})

add_executable(ks_metal_shared_ptr_tests "${PROJECT_SOURCE_DIR}/tests/metal/shared_ptr_nil.cpp")
target_include_directories(ks_metal_shared_ptr_tests SYSTEM PRIVATE "${KS_METAL_CPP_ROOT}")
target_link_libraries(ks_metal_shared_ptr_tests PRIVATE ks_core Boost::ut ks_metal_cpp_compat)
target_compile_options(ks_metal_shared_ptr_tests PRIVATE ${ENGINE_CXX_COMPILE_OPTIONS})
add_test(NAME metal-shared-ptr-nil-unit COMMAND ks_metal_shared_ptr_tests)
set_tests_properties(metal-shared-ptr-nil-unit PROPERTIES ENVIRONMENT
    "ASAN_OPTIONS=halt_on_error=1:abort_on_error=0:detect_leaks=1;UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1;LSAN_OPTIONS=exitcode=86")
# 八槽完整流水独立4096入口；普通engine_metal，无SDK observer。
add_executable(ks_command_timing_sdk_tests EXCLUDE_FROM_ALL "${PROJECT_SOURCE_DIR}/tests/metal/command_timing_sdk.cpp")
target_link_libraries(ks_command_timing_sdk_tests PRIVATE ks_metal Boost::ut)
target_include_directories(ks_command_timing_sdk_tests SYSTEM PRIVATE "${KS_METAL_CPP_ROOT}")
target_compile_definitions(ks_command_timing_sdk_tests PRIVATE KS_EXPECTED_LLVM_ROOT="${KS_LLVM_ROOT}")
target_compile_options(ks_command_timing_sdk_tests PRIVATE ${ENGINE_CXX_COMPILE_OPTIONS})
add_test(NAME command-timing-sdk-help COMMAND ks_command_timing_sdk_tests --help)
add_test(NAME command-timing-sdk-runtime COMMAND ks_command_timing_sdk_tests --runtime-identity)
# 相同公共完整词表服务，baseline始终为原融合整图，候选显式joint。
# PRIVATE显式流水宿主：baseline保持已接受联合投影，candidate一次启用完整八槽流水。
add_executable(ks_sdk_hook_scope_tests EXCLUDE_FROM_ALL "${PROJECT_SOURCE_DIR}/tests/metal/sdk_hook_scope.cpp")
target_link_libraries(ks_sdk_hook_scope_tests PRIVATE ks_metal Boost::ut)
target_include_directories(ks_sdk_hook_scope_tests SYSTEM PRIVATE "${KS_METAL_CPP_ROOT}")
target_compile_options(ks_sdk_hook_scope_tests PRIVATE ${ENGINE_CXX_COMPILE_OPTIONS})
add_test(NAME sdk-hook-scope-unit COMMAND ks_sdk_hook_scope_tests)
add_executable(ks_metal_sdk_creation_failure_tests EXCLUDE_FROM_ALL "${PROJECT_SOURCE_DIR}/tests/metal/sdk_creation_failure.cpp")
target_link_libraries(ks_metal_sdk_creation_failure_tests PRIVATE ks_metal)
target_include_directories(ks_metal_sdk_creation_failure_tests PRIVATE "${PROJECT_SOURCE_DIR}/tools")
target_compile_definitions(ks_metal_sdk_creation_failure_tests PRIVATE KS_EXPECTED_LLVM_ROOT="${KS_LLVM_ROOT}")
target_compile_options(ks_metal_sdk_creation_failure_tests PRIVATE ${ENGINE_CXX_COMPILE_OPTIONS})
# 新整词元入口必须有自身长测，不能用旧投影/状态块目标代替；仅显式构建和执行。
# 单次非法读取的测试库与正常生产库分开；仅显式构建，不安装、不进入默认目标或CTest。
# 先用8x256小缓冲区验证trap能否产生实际命令Error；不默认构建、执行或安装。
set(_matvec_fixture_includes
    -I "${PROJECT_SOURCE_DIR}/src/metal")
add_custom_command(OUTPUT "${PROJECT_BINARY_DIR}/metal-command-trap.air"
    COMMAND "${_metal}" ${_metal_flags} ${_matvec_fixture_includes}
    -MD -MF "${PROJECT_BINARY_DIR}/metal-command-trap.d"
    -c "${PROJECT_SOURCE_DIR}/tests/metal/command_trap.metal"
    -o "${PROJECT_BINARY_DIR}/metal-command-trap.air"
    DEPENDS "${PROJECT_SOURCE_DIR}/tests/metal/command_trap.metal" "${PROJECT_SOURCE_DIR}/src/metal/matvec.metal"
    "${_metal}" "${CMAKE_OSX_SYSROOT}/SDKSettings.json"
    DEPFILE "${PROJECT_BINARY_DIR}/metal-command-trap.d" VERBATIM)
add_custom_command(OUTPUT "${PROJECT_BINARY_DIR}/metal-command-trap.metallib"
    COMMAND "${_metallib}" "${PROJECT_BINARY_DIR}/metal-command-trap.air"
    "${PROJECT_BINARY_DIR}/bf16-native-rope.air" "${PROJECT_BINARY_DIR}/bf16-sdpa.air"
    -o "${PROJECT_BINARY_DIR}/metal-command-trap.metallib"
    DEPENDS "${PROJECT_BINARY_DIR}/metal-command-trap.air"
    "${PROJECT_BINARY_DIR}/bf16-native-rope.air" "${PROJECT_BINARY_DIR}/bf16-sdpa.air"
    "${_metallib}" VERBATIM)
add_custom_target(ks_metal_command_trap_shaders
    DEPENDS "${PROJECT_BINARY_DIR}/metal-command-trap.metallib")
# GPU时间戳与原始数组的手动投影基准，模型/GPU执行不进入默认CTest。
add_executable(ks_mxfp8_profile EXCLUDE_FROM_ALL "${PROJECT_SOURCE_DIR}/tests/performance/mxfp8_profile.cpp")
target_link_libraries(ks_mxfp8_profile PRIVATE ks_metal)
target_include_directories(ks_mxfp8_profile PRIVATE "${PROJECT_SOURCE_DIR}/tools")
target_include_directories(ks_mxfp8_profile SYSTEM PRIVATE "${KS_METAL_CPP_ROOT}")
target_compile_definitions(ks_mxfp8_profile PRIVATE KS_EXPECTED_LLVM_ROOT="${KS_LLVM_ROOT}")
target_compile_options(ks_mxfp8_profile PRIVATE ${ENGINE_CXX_COMPILE_OPTIONS})
add_custom_command(OUTPUT "${PROJECT_BINARY_DIR}/mxfp8-arithmetic.air"
    COMMAND "${_metal}" ${_metal_flags} ${_matvec_fixture_includes}
    -MD -MF "${PROJECT_BINARY_DIR}/mxfp8-arithmetic.d"
    -c "${PROJECT_SOURCE_DIR}/tests/performance/mxfp8_arithmetic.metal"
    -o "${PROJECT_BINARY_DIR}/mxfp8-arithmetic.air"
    DEPENDS "${PROJECT_SOURCE_DIR}/tests/performance/mxfp8_arithmetic.metal" "${PROJECT_SOURCE_DIR}/src/metal/matvec.metal" "${PROJECT_SOURCE_DIR}/src/metal/mxfp8.metal"
    ks_metal_shaders "${_metal}" "${CMAKE_OSX_SYSROOT}/SDKSettings.json"
    DEPFILE "${PROJECT_BINARY_DIR}/mxfp8-arithmetic.d" VERBATIM)
add_custom_command(OUTPUT "${PROJECT_BINARY_DIR}/mxfp8-arithmetic.metallib"
    COMMAND "${_metallib}" "${PROJECT_BINARY_DIR}/mxfp8-arithmetic.air"
    -o "${PROJECT_BINARY_DIR}/mxfp8-arithmetic.metallib"
    DEPENDS "${PROJECT_BINARY_DIR}/mxfp8-arithmetic.air" "${_metallib}" VERBATIM)
add_custom_target(ks_mxfp8_arithmetic_shaders DEPENDS "${PROJECT_BINARY_DIR}/mxfp8-arithmetic.metallib")
add_executable(ks_mxfp8_arithmetic_tests EXCLUDE_FROM_ALL "${PROJECT_SOURCE_DIR}/tests/performance/mxfp8_arithmetic.cpp")
target_link_libraries(ks_mxfp8_arithmetic_tests PRIVATE ks_metal)
target_include_directories(ks_mxfp8_arithmetic_tests PRIVATE "${PROJECT_SOURCE_DIR}/tools")
target_include_directories(ks_mxfp8_arithmetic_tests SYSTEM PRIVATE "${KS_METAL_CPP_ROOT}")
target_compile_definitions(ks_mxfp8_arithmetic_tests PRIVATE KS_EXPECTED_LLVM_ROOT="${KS_LLVM_ROOT}")
target_compile_options(ks_mxfp8_arithmetic_tests PRIVATE ${ENGINE_CXX_COMPILE_OPTIONS})
add_dependencies(ks_mxfp8_arithmetic_tests ks_mxfp8_arithmetic_shaders)
add_executable(ks_mxfp8_projection_tests EXCLUDE_FROM_ALL "${PROJECT_SOURCE_DIR}/tests/performance/mxfp8_projection.cpp")
target_link_libraries(ks_mxfp8_projection_tests PRIVATE ks_metal)
target_include_directories(ks_mxfp8_projection_tests PRIVATE "${PROJECT_SOURCE_DIR}/tools")
target_compile_definitions(ks_mxfp8_projection_tests PRIVATE KS_EXPECTED_LLVM_ROOT="${KS_LLVM_ROOT}")
target_compile_options(ks_mxfp8_projection_tests PRIVATE ${ENGINE_CXX_COMPILE_OPTIONS})
# 同步批次、BF16边界及可选真实SDK故障，仅显式构建和串行运行。
add_executable(ks_mxfp8_batch_tests EXCLUDE_FROM_ALL "${PROJECT_SOURCE_DIR}/tests/performance/mxfp8_batch.cpp")
target_link_libraries(ks_mxfp8_batch_tests PRIVATE ks_metal)
target_include_directories(ks_mxfp8_batch_tests PRIVATE "${PROJECT_SOURCE_DIR}/tools")
target_include_directories(ks_mxfp8_batch_tests SYSTEM PRIVATE "${KS_METAL_CPP_ROOT}")
target_compile_definitions(ks_mxfp8_batch_tests PRIVATE KS_EXPECTED_LLVM_ROOT="${KS_LLVM_ROOT}")
target_compile_options(ks_mxfp8_batch_tests PRIVATE ${ENGINE_CXX_COMPILE_OPTIONS})
# 能力夹具仅显式构建；保留通用路由，分别隐藏无关投影与必需的编号验证入口。
set(_routing_fixture_outputs "")
foreach(_routing_variant IN ITEMS routing-only no-index)
    if(_routing_variant STREQUAL "no-index")
        set(_hide_routing_index 1)
    else()
        set(_hide_routing_index 0)
    endif()
    set(_routing_fixture "${PROJECT_BINARY_DIR}/device-${_routing_variant}")
    add_custom_command(OUTPUT "${_routing_fixture}.air"
        COMMAND "${_metal}" ${_metal_flags} -DENGINE_TEST_HIDE_INDEX_VALIDATION=${_hide_routing_index}
        -I "${PROJECT_SOURCE_DIR}/src/metal"
        -MD -MF "${_routing_fixture}.d"
        -c "${PROJECT_SOURCE_DIR}/tests/metal/device_routing_capability.metal"
        -o "${_routing_fixture}.air"
        DEPENDS "${PROJECT_SOURCE_DIR}/tests/metal/device_routing_capability.metal" "${PROJECT_SOURCE_DIR}/src/metal/matvec.metal"
        "${_metal}" "${CMAKE_OSX_SYSROOT}/SDKSettings.json"
        DEPFILE "${_routing_fixture}.d" VERBATIM)
    add_custom_command(OUTPUT "${_routing_fixture}.metallib"
        COMMAND "${_metallib}" "${_routing_fixture}.air"
        "${PROJECT_BINARY_DIR}/bf16-native-rope.air" "${PROJECT_BINARY_DIR}/bf16-sdpa.air"
        -o "${_routing_fixture}.metallib"
        DEPENDS "${_routing_fixture}.air" "${PROJECT_BINARY_DIR}/bf16-native-rope.air"
        "${PROJECT_BINARY_DIR}/bf16-sdpa.air" "${_metallib}" VERBATIM)
    list(APPEND _routing_fixture_outputs "${_routing_fixture}.metallib")
endforeach()
add_custom_target(ks_metal_device_routing_fixtures DEPENDS ${_routing_fixture_outputs})
add_dependencies(ks_metal_device_routing_fixtures ks_metal_shaders)
add_executable(ks_metal_command_trap_probe EXCLUDE_FROM_ALL "${PROJECT_SOURCE_DIR}/tests/metal/command_trap.cpp")
target_link_libraries(ks_metal_command_trap_probe PRIVATE ks_metal)
target_include_directories(ks_metal_command_trap_probe PRIVATE "${PROJECT_SOURCE_DIR}/tools")
target_compile_definitions(ks_metal_command_trap_probe PRIVATE KS_EXPECTED_LLVM_ROOT="${KS_LLVM_ROOT}")
target_compile_options(ks_metal_command_trap_probe PRIVATE ${ENGINE_CXX_COMPILE_OPTIONS})
add_dependencies(ks_metal_command_trap_probe ks_metal_command_trap_shaders)
# 单独验收完成状态4下的SDK校验日志，不改旧trap探针要求真实状态5的合同。
add_executable(ks_metal_validation_log_probe EXCLUDE_FROM_ALL "${PROJECT_SOURCE_DIR}/tests/metal/command_trap.cpp")
target_link_libraries(ks_metal_validation_log_probe PRIVATE ks_metal)
target_include_directories(ks_metal_validation_log_probe PRIVATE "${PROJECT_SOURCE_DIR}/tools")
target_compile_definitions(ks_metal_validation_log_probe PRIVATE
    KS_EXPECTED_LLVM_ROOT="${KS_LLVM_ROOT}" KS_VALIDATION_LOG_PROBE=1)
target_compile_options(ks_metal_validation_log_probe PRIVATE ${ENGINE_CXX_COMPILE_OPTIONS})
add_dependencies(ks_metal_validation_log_probe ks_metal_command_trap_shaders)
# 显式有限循环超时候选；不默认构建、运行或安装，不改正常库与既有故障证据。
add_custom_command(OUTPUT "${PROJECT_BINARY_DIR}/metal-command-timeout.air"
    COMMAND "${_metal}" ${_metal_flags} ${_matvec_fixture_includes}
    -MD -MF "${PROJECT_BINARY_DIR}/metal-command-timeout.d"
    -c "${PROJECT_SOURCE_DIR}/tests/metal/command_timeout.metal"
    -o "${PROJECT_BINARY_DIR}/metal-command-timeout.air"
    DEPENDS "${PROJECT_SOURCE_DIR}/tests/metal/command_timeout.metal" "${PROJECT_SOURCE_DIR}/src/metal/matvec.metal"
    "${_metal}" "${CMAKE_OSX_SYSROOT}/SDKSettings.json"
    DEPFILE "${PROJECT_BINARY_DIR}/metal-command-timeout.d" VERBATIM)
add_custom_command(OUTPUT "${PROJECT_BINARY_DIR}/metal-command-timeout.metallib"
    COMMAND "${_metallib}" "${PROJECT_BINARY_DIR}/metal-command-timeout.air"
    "${PROJECT_BINARY_DIR}/bf16-native-rope.air" "${PROJECT_BINARY_DIR}/bf16-sdpa.air"
    -o "${PROJECT_BINARY_DIR}/metal-command-timeout.metallib"
    DEPENDS "${PROJECT_BINARY_DIR}/metal-command-timeout.air"
    "${PROJECT_BINARY_DIR}/bf16-native-rope.air" "${PROJECT_BINARY_DIR}/bf16-sdpa.air"
    "${_metallib}" VERBATIM)
add_custom_target(ks_metal_command_timeout_shaders
    DEPENDS "${PROJECT_BINARY_DIR}/metal-command-timeout.metallib")
add_executable(ks_metal_command_timeout_probe EXCLUDE_FROM_ALL "${PROJECT_SOURCE_DIR}/tests/metal/command_timeout.cpp")
target_link_libraries(ks_metal_command_timeout_probe PRIVATE ks_metal)
target_include_directories(ks_metal_command_timeout_probe PRIVATE "${PROJECT_SOURCE_DIR}/tools")
target_compile_definitions(ks_metal_command_timeout_probe PRIVATE KS_EXPECTED_LLVM_ROOT="${KS_LLVM_ROOT}")
target_compile_options(ks_metal_command_timeout_probe PRIVATE ${ENGINE_CXX_COMPILE_OPTIONS})
add_dependencies(ks_metal_command_timeout_probe ks_metal_command_timeout_shaders)
# 测试专用直接执行器插桩；不链接正常engine_metal，避免同名实现或影响生产库。
get_target_property(_engine_stage_sources ks_metal SOURCES)
add_library(ks_metal_stage_diagnostics STATIC EXCLUDE_FROM_ALL ${_engine_stage_sources})
target_include_directories(ks_metal_stage_diagnostics SYSTEM PRIVATE "${KS_METAL_CPP_ROOT}")
target_link_libraries(ks_metal_stage_diagnostics PUBLIC ks_metal_cpp_compat ks_core
    "${_engine_foundation}" "${_engine_corefoundation}" "${_engine_metal_framework}" "${_engine_iokit}")
target_compile_options(ks_metal_stage_diagnostics PRIVATE -fblocks ${ENGINE_CXX_FP_OPTIONS} ${ENGINE_CXX_WARNING_OPTIONS})
target_compile_definitions(ks_metal_stage_diagnostics PRIVATE KS_TEST_GRAPH_STAGE_OBSERVER=1)
# 同一完整数值/阶段采集器的显式MoE候选；正常目标不定义此开关。
add_executable(ks_graph_stage_failure_tests EXCLUDE_FROM_ALL "${PROJECT_SOURCE_DIR}/tests/metal/graph_stage_failure.cpp")
target_link_libraries(ks_graph_stage_failure_tests PRIVATE ks_metal_stage_diagnostics Boost::ut)
target_include_directories(ks_graph_stage_failure_tests SYSTEM PRIVATE "${KS_METAL_CPP_ROOT}")
target_compile_definitions(ks_graph_stage_failure_tests PRIVATE KS_EXPECTED_LLVM_ROOT="${KS_LLVM_ROOT}")
target_compile_options(ks_graph_stage_failure_tests PRIVATE ${ENGINE_CXX_COMPILE_OPTIONS})
add_test(NAME graph-stage-failure-help COMMAND ks_graph_stage_failure_tests --help)
add_test(NAME graph-stage-failure-runtime COMMAND ks_graph_stage_failure_tests --runtime-identity)
add_test(NAME graph-stage-failure-cpu COMMAND ks_graph_stage_failure_tests --cpu-self-test)
# 新调度必须用自己的计划／getter／真实故障证据，不能迁移旧融合回执。
# 完整八槽流水拥有独立恢复宿主，不影响已冻结联合调度入口。
# 真实短程预填充探针必须显式传入模型/旧捕获和新目录，不加入默认构建或CTest。
# 真实Foundation快速枚举的CPU合同；不创建设备或提交Metal命令。
add_executable(ks_metal_command_log_sdk_tests "${PROJECT_SOURCE_DIR}/tests/metal/command_logs_sdk.cpp")
target_link_libraries(ks_metal_command_log_sdk_tests PRIVATE ks_metal)
target_include_directories(ks_metal_command_log_sdk_tests PRIVATE
    "${PROJECT_SOURCE_DIR}/src" "${KS_METAL_CPP_ROOT}")
target_compile_definitions(ks_metal_command_log_sdk_tests PRIVATE
    KS_EXPECTED_LLVM_ROOT="${KS_LLVM_ROOT}")
target_compile_options(ks_metal_command_log_sdk_tests PRIVATE ${ENGINE_CXX_COMPILE_OPTIONS})
add_test(NAME metal-command-log-sdk-unit COMMAND ks_metal_command_log_sdk_tests)
add_executable(ks_metal_sdk_diagnostic_tests "${PROJECT_SOURCE_DIR}/tests/metal/sdk_diagnostics.cpp")
target_link_libraries(ks_metal_sdk_diagnostic_tests PRIVATE ks_metal)
target_include_directories(ks_metal_sdk_diagnostic_tests PRIVATE
    "${PROJECT_SOURCE_DIR}/src" "${KS_METAL_CPP_ROOT}")
target_compile_definitions(ks_metal_sdk_diagnostic_tests PRIVATE KS_EXPECTED_LLVM_ROOT="${KS_LLVM_ROOT}")
target_compile_options(ks_metal_sdk_diagnostic_tests PRIVATE ${ENGINE_CXX_COMPILE_OPTIONS})
add_test(NAME metal-sdk-diagnostic-unit COMMAND ks_metal_sdk_diagnostic_tests)
# This test replaces only its own SDK device entry with a no-device stub.
add_executable(ks_metal_library_path_tests "${PROJECT_SOURCE_DIR}/tests/metal/library_path.cpp")
target_link_libraries(ks_metal_library_path_tests PRIVATE ks_metal)
target_compile_options(ks_metal_library_path_tests PRIVATE ${ENGINE_CXX_COMPILE_OPTIONS})
add_test(NAME metal-library-path-preflight COMMAND ks_metal_library_path_tests)
foreach(_part head-norm gdn-cache reference-math reference-gates half-fma half-dot f16-attention)
    string(REPLACE "-" "_" _file "${_part}")
    add_executable(ks_metal_${_file}_tests "${PROJECT_SOURCE_DIR}/tests/metal/${_file}.cpp")
    target_link_libraries(ks_metal_${_file}_tests PRIVATE ks_metal)
    target_compile_definitions(ks_metal_${_file}_tests PRIVATE KS_EXPECTED_LLVM_ROOT="${KS_LLVM_ROOT}")
    target_compile_options(ks_metal_${_file}_tests PRIVATE ${ENGINE_CXX_COMPILE_OPTIONS})
    add_test(NAME metal-${_part}-unit COMMAND ks_metal_${_file}_tests "${PROJECT_BINARY_DIR}/matvec.metallib")
    set_tests_properties(metal-${_part}-unit PROPERTIES ENVIRONMENT
        "MTL_DEBUG_LAYER=1;MTL_DEBUG_LAYER_ERROR_MODE=assert;MTL_SHADER_VALIDATION=1;MTL_SHADER_VALIDATION_ENABLE_ERROR_REPORTING=1;MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1;MTL_SHADER_VALIDATION_ABORT_ON_FAULT=1")
endforeach()
add_executable(ks_metal_gdn_gates_tests "${PROJECT_SOURCE_DIR}/tests/metal/gdn_gates.cpp")
target_link_libraries(ks_metal_gdn_gates_tests PRIVATE ks_metal)
target_compile_definitions(ks_metal_gdn_gates_tests PRIVATE KS_EXPECTED_LLVM_ROOT="${KS_LLVM_ROOT}")
target_compile_options(ks_metal_gdn_gates_tests PRIVATE ${ENGINE_CXX_COMPILE_OPTIONS})
add_test(NAME metal-gdn-gates-unit COMMAND ks_metal_gdn_gates_tests "${PROJECT_BINARY_DIR}/matvec.metallib")
set_tests_properties(metal-gdn-gates-unit PROPERTIES ENVIRONMENT
    "MTL_DEBUG_LAYER=1;MTL_DEBUG_LAYER_ERROR_MODE=assert;MTL_SHADER_VALIDATION=1;MTL_SHADER_VALIDATION_ENABLE_ERROR_REPORTING=1;MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1;MTL_SHADER_VALIDATION_ABORT_ON_FAULT=1")
add_executable(ks_metal_gdn_norm_tests "${PROJECT_SOURCE_DIR}/tests/metal/gdn_norm.cpp")
target_link_libraries(ks_metal_gdn_norm_tests PRIVATE ks_metal)
target_compile_definitions(ks_metal_gdn_norm_tests PRIVATE KS_EXPECTED_LLVM_ROOT="${KS_LLVM_ROOT}")
target_compile_options(ks_metal_gdn_norm_tests PRIVATE ${ENGINE_CXX_COMPILE_OPTIONS})
add_test(NAME metal-gdn-norm-unit COMMAND ks_metal_gdn_norm_tests "${PROJECT_BINARY_DIR}/matvec.metallib")
set_tests_properties(metal-gdn-norm-unit PROPERTIES ENVIRONMENT
    "MTL_DEBUG_LAYER=1;MTL_DEBUG_LAYER_ERROR_MODE=assert;MTL_SHADER_VALIDATION=1;MTL_SHADER_VALIDATION_ENABLE_ERROR_REPORTING=1;MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1;MTL_SHADER_VALIDATION_ABORT_ON_FAULT=1")
add_executable(ks_metal_conv_tests "${PROJECT_SOURCE_DIR}/tests/metal/conv.cpp")
target_link_libraries(ks_metal_conv_tests PRIVATE ks_metal)
target_compile_definitions(ks_metal_conv_tests PRIVATE KS_EXPECTED_LLVM_ROOT="${KS_LLVM_ROOT}")
target_compile_options(ks_metal_conv_tests PRIVATE ${ENGINE_CXX_COMPILE_OPTIONS})
add_test(NAME metal-conv-unit COMMAND ks_metal_conv_tests "${PROJECT_BINARY_DIR}/matvec.metallib")
set_tests_properties(metal-conv-unit PROPERTIES ENVIRONMENT
    "MTL_DEBUG_LAYER=1;MTL_DEBUG_LAYER_ERROR_MODE=assert;MTL_SHADER_VALIDATION=1;MTL_SHADER_VALIDATION_ENABLE_ERROR_REPORTING=1;MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1;MTL_SHADER_VALIDATION_ABORT_ON_FAULT=1")
add_executable(ks_metal_delta_tests "${PROJECT_SOURCE_DIR}/tests/metal/delta.cpp")
target_link_libraries(ks_metal_delta_tests PRIVATE ks_metal)
target_compile_definitions(ks_metal_delta_tests PRIVATE KS_EXPECTED_LLVM_ROOT="${KS_LLVM_ROOT}")
target_compile_options(ks_metal_delta_tests PRIVATE ${ENGINE_CXX_COMPILE_OPTIONS})
add_test(NAME metal-delta-unit COMMAND ks_metal_delta_tests "${PROJECT_BINARY_DIR}/matvec.metallib")
set_tests_properties(metal-delta-unit PROPERTIES ENVIRONMENT
    "MTL_DEBUG_LAYER=1;MTL_DEBUG_LAYER_ERROR_MODE=assert;MTL_SHADER_VALIDATION=1;MTL_SHADER_VALIDATION_ENABLE_ERROR_REPORTING=1;MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1;MTL_SHADER_VALIDATION_ABORT_ON_FAULT=1")
if(ENGINE_RECURRENT_REFERENCE_FIXTURE)
    add_test(NAME metal-delta-reference COMMAND ks_metal_delta_tests "${PROJECT_BINARY_DIR}/matvec.metallib" "${ENGINE_RECURRENT_REFERENCE_FIXTURE}")
    set_tests_properties(metal-delta-reference PROPERTIES ENVIRONMENT
        "MTL_DEBUG_LAYER=1;MTL_DEBUG_LAYER_ERROR_MODE=assert;MTL_SHADER_VALIDATION=1;MTL_SHADER_VALIDATION_ENABLE_ERROR_REPORTING=1;MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1;MTL_SHADER_VALIDATION_ABORT_ON_FAULT=1")
endif()
add_executable(ks_metal_routing_tests "${PROJECT_SOURCE_DIR}/tests/metal/routing.cpp")
target_link_libraries(ks_metal_routing_tests PRIVATE ks_metal)
target_compile_definitions(ks_metal_routing_tests PRIVATE KS_EXPECTED_LLVM_ROOT="${KS_LLVM_ROOT}")
target_compile_options(ks_metal_routing_tests PRIVATE ${ENGINE_CXX_COMPILE_OPTIONS})
add_test(NAME metal-routing-unit COMMAND ks_metal_routing_tests "${PROJECT_BINARY_DIR}/matvec.metallib")
set_tests_properties(metal-routing-unit PROPERTIES ENVIRONMENT
    "MTL_DEBUG_LAYER=1;MTL_DEBUG_LAYER_ERROR_MODE=assert;MTL_SHADER_VALIDATION=1;MTL_SHADER_VALIDATION_ENABLE_ERROR_REPORTING=1;MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1;MTL_SHADER_VALIDATION_ABORT_ON_FAULT=1")
add_executable(ks_metal_device_routing_tests EXCLUDE_FROM_ALL "${PROJECT_SOURCE_DIR}/tests/metal/device_routing.cpp")
target_link_libraries(ks_metal_device_routing_tests PRIVATE ks_metal)
target_compile_definitions(ks_metal_device_routing_tests PRIVATE KS_EXPECTED_LLVM_ROOT="${KS_LLVM_ROOT}")
target_compile_options(ks_metal_device_routing_tests PRIVATE ${ENGINE_CXX_COMPILE_OPTIONS})
# 手动后端缓存/代际GPU合同；只允许显式调用，不能加入默认CTest。
add_executable(ks_metal_resident_experts_tests EXCLUDE_FROM_ALL "${PROJECT_SOURCE_DIR}/tests/metal/resident_experts.cpp")
target_link_libraries(ks_metal_resident_experts_tests PRIVATE ks_metal)
target_compile_definitions(ks_metal_resident_experts_tests PRIVATE KS_EXPECTED_LLVM_ROOT="${KS_LLVM_ROOT}")
target_compile_options(ks_metal_resident_experts_tests PRIVATE ${ENGINE_CXX_COMPILE_OPTIONS})
add_executable(ks_metal_floating_expert_tests EXCLUDE_FROM_ALL "${PROJECT_SOURCE_DIR}/tests/metal/floating_expert.cpp")
target_link_libraries(ks_metal_floating_expert_tests PRIVATE ks_metal)
target_compile_definitions(ks_metal_floating_expert_tests PRIVATE KS_EXPECTED_LLVM_ROOT="${KS_LLVM_ROOT}")
target_compile_options(ks_metal_floating_expert_tests PRIVATE ${ENGINE_CXX_COMPILE_OPTIONS})
add_executable(ks_metal_silu_tests "${PROJECT_SOURCE_DIR}/tests/metal/silu.cpp")
target_link_libraries(ks_metal_silu_tests PRIVATE ks_metal)
target_compile_definitions(ks_metal_silu_tests PRIVATE KS_EXPECTED_LLVM_ROOT="${KS_LLVM_ROOT}")
target_compile_options(ks_metal_silu_tests PRIVATE ${ENGINE_CXX_COMPILE_OPTIONS})
add_test(NAME metal-stable-silu-unit COMMAND ks_metal_silu_tests "${PROJECT_BINARY_DIR}/matvec.metallib")
set_tests_properties(metal-stable-silu-unit PROPERTIES ENVIRONMENT
    "MTL_DEBUG_LAYER=1;MTL_DEBUG_LAYER_ERROR_MODE=assert;MTL_SHADER_VALIDATION=1;MTL_SHADER_VALIDATION_ENABLE_ERROR_REPORTING=1;MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1;MTL_SHADER_VALIDATION_ABORT_ON_FAULT=1")
add_executable(ks_metal_attention_tests "${PROJECT_SOURCE_DIR}/tests/metal/attention.cpp")
target_link_libraries(ks_metal_attention_tests PRIVATE ks_metal)
target_compile_definitions(ks_metal_attention_tests PRIVATE KS_EXPECTED_LLVM_ROOT="${KS_LLVM_ROOT}")
target_compile_options(ks_metal_attention_tests PRIVATE ${ENGINE_CXX_COMPILE_OPTIONS})
add_test(NAME metal-attention-unit COMMAND ks_metal_attention_tests "${PROJECT_BINARY_DIR}/matvec.metallib")
set_tests_properties(metal-attention-unit PROPERTIES ENVIRONMENT
    "MTL_DEBUG_LAYER=1;MTL_DEBUG_LAYER_ERROR_MODE=assert;MTL_SHADER_VALIDATION=1;MTL_SHADER_VALIDATION_ENABLE_ERROR_REPORTING=1;MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1;MTL_SHADER_VALIDATION_ABORT_ON_FAULT=1")
if(ENGINE_ATTENTION_SDK128_REFERENCE_FIXTURE)
    add_test(NAME metal-attention-reference COMMAND ks_metal_attention_tests
        "${PROJECT_BINARY_DIR}/matvec.metallib" "${ENGINE_ATTENTION_SDK128_REFERENCE_FIXTURE}")
    set_tests_properties(metal-attention-reference PROPERTIES ENVIRONMENT
        "MTL_DEBUG_LAYER=1;MTL_DEBUG_LAYER_ERROR_MODE=assert;MTL_SHADER_VALIDATION=1;MTL_SHADER_VALIDATION_ENABLE_ERROR_REPORTING=1;MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1;MTL_SHADER_VALIDATION_ABORT_ON_FAULT=1")
endif()
add_executable(ks_metal_fma_tests "${PROJECT_SOURCE_DIR}/tests/metal/fma.cpp")
target_link_libraries(ks_metal_fma_tests PRIVATE ks_metal)
target_compile_definitions(ks_metal_fma_tests PRIVATE KS_EXPECTED_LLVM_ROOT="${KS_LLVM_ROOT}")
target_compile_options(ks_metal_fma_tests PRIVATE ${ENGINE_CXX_COMPILE_OPTIONS})
add_test(NAME metal-fma-unit COMMAND ks_metal_fma_tests "${PROJECT_BINARY_DIR}/matvec.metallib")
set_tests_properties(metal-fma-unit PROPERTIES ENVIRONMENT
    "MTL_DEBUG_LAYER=1;MTL_DEBUG_LAYER_ERROR_MODE=assert;MTL_SHADER_VALIDATION=1;MTL_SHADER_VALIDATION_ENABLE_ERROR_REPORTING=1;MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1;MTL_SHADER_VALIDATION_ABORT_ON_FAULT=1")
add_executable(ks_metal_resident_embedding_tests "${PROJECT_SOURCE_DIR}/tests/metal/projection.cpp")
target_link_libraries(ks_metal_resident_embedding_tests PRIVATE ks_metal)
target_compile_definitions(ks_metal_resident_embedding_tests PRIVATE ENGINE_METAL_RMS_PROJECTION_TEST=1
    ENGINE_METAL_RESIDENT_GRAPH_TEST=1 ENGINE_METAL_RESIDENT_ROPE_TEST=1 ENGINE_METAL_RESIDENT_EMBEDDING_TEST=1
    KS_EXPECTED_LLVM_ROOT="${KS_LLVM_ROOT}")
target_compile_options(ks_metal_resident_embedding_tests PRIVATE ${ENGINE_CXX_COMPILE_OPTIONS})
add_test(NAME metal-resident-embedding-cache COMMAND ks_metal_resident_embedding_tests "${PROJECT_BINARY_DIR}/matvec.metallib")
set_tests_properties(metal-resident-embedding-cache PROPERTIES ENVIRONMENT
    "MTL_DEBUG_LAYER=1;MTL_DEBUG_LAYER_ERROR_MODE=assert;MTL_SHADER_VALIDATION=1;MTL_SHADER_VALIDATION_ENABLE_ERROR_REPORTING=1;MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1;MTL_SHADER_VALIDATION_ABORT_ON_FAULT=1")
add_executable(ks_metal_embedding_tests "${PROJECT_SOURCE_DIR}/tests/metal/embedding.cpp")
target_link_libraries(ks_metal_embedding_tests PRIVATE ks_metal)
target_compile_definitions(ks_metal_embedding_tests PRIVATE KS_EXPECTED_LLVM_ROOT="${KS_LLVM_ROOT}")
target_compile_options(ks_metal_embedding_tests PRIVATE ${ENGINE_CXX_COMPILE_OPTIONS})
add_test(NAME metal-embedding-unit COMMAND ks_metal_embedding_tests "${PROJECT_BINARY_DIR}/matvec.metallib")
set_tests_properties(metal-embedding-unit PROPERTIES ENVIRONMENT
    "MTL_DEBUG_LAYER=1;MTL_DEBUG_LAYER_ERROR_MODE=assert;MTL_SHADER_VALIDATION=1;MTL_SHADER_VALIDATION_ENABLE_ERROR_REPORTING=1;MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1;MTL_SHADER_VALIDATION_ABORT_ON_FAULT=1")
add_executable(ks_metal_resident_rope_tests "${PROJECT_SOURCE_DIR}/tests/metal/projection.cpp")
target_link_libraries(ks_metal_resident_rope_tests PRIVATE ks_metal)
target_compile_definitions(ks_metal_resident_rope_tests PRIVATE ENGINE_METAL_RMS_PROJECTION_TEST=1
    ENGINE_METAL_RESIDENT_GRAPH_TEST=1 ENGINE_METAL_RESIDENT_ROPE_TEST=1 KS_EXPECTED_LLVM_ROOT="${KS_LLVM_ROOT}")
target_compile_options(ks_metal_resident_rope_tests PRIVATE ${ENGINE_CXX_COMPILE_OPTIONS})
add_test(NAME metal-resident-rope-cache COMMAND ks_metal_resident_rope_tests "${PROJECT_BINARY_DIR}/matvec.metallib")
set_tests_properties(metal-resident-rope-cache PROPERTIES ENVIRONMENT
    "MTL_DEBUG_LAYER=1;MTL_DEBUG_LAYER_ERROR_MODE=assert;MTL_SHADER_VALIDATION=1;MTL_SHADER_VALIDATION_ENABLE_ERROR_REPORTING=1;MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1;MTL_SHADER_VALIDATION_ABORT_ON_FAULT=1")
add_executable(ks_metal_rope_tests "${PROJECT_SOURCE_DIR}/tests/metal/rotary.cpp")
target_link_libraries(ks_metal_rope_tests PRIVATE ks_metal)
target_compile_definitions(ks_metal_rope_tests PRIVATE KS_EXPECTED_LLVM_ROOT="${KS_LLVM_ROOT}")
target_compile_options(ks_metal_rope_tests PRIVATE ${ENGINE_CXX_COMPILE_OPTIONS})
add_test(NAME metal-rope-unit COMMAND ks_metal_rope_tests "${PROJECT_BINARY_DIR}/matvec.metallib")
set_tests_properties(metal-rope-unit PROPERTIES ENVIRONMENT
    "MTL_DEBUG_LAYER=1;MTL_DEBUG_LAYER_ERROR_MODE=assert;MTL_SHADER_VALIDATION=1;MTL_SHADER_VALIDATION_ENABLE_ERROR_REPORTING=1;MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1;MTL_SHADER_VALIDATION_ABORT_ON_FAULT=1")
add_executable(ks_metal_resident_graph_tests "${PROJECT_SOURCE_DIR}/tests/metal/projection.cpp")
target_link_libraries(ks_metal_resident_graph_tests PRIVATE ks_metal)
target_compile_definitions(ks_metal_resident_graph_tests PRIVATE ENGINE_METAL_RMS_PROJECTION_TEST=1
    ENGINE_METAL_RESIDENT_GRAPH_TEST=1 KS_EXPECTED_LLVM_ROOT="${KS_LLVM_ROOT}")
target_compile_options(ks_metal_resident_graph_tests PRIVATE ${ENGINE_CXX_COMPILE_OPTIONS})
add_test(NAME metal-resident-graph-cache COMMAND ks_metal_resident_graph_tests "${PROJECT_BINARY_DIR}/matvec.metallib")
set_tests_properties(metal-resident-graph-cache PROPERTIES ENVIRONMENT
    "MTL_DEBUG_LAYER=1;MTL_DEBUG_LAYER_ERROR_MODE=assert;MTL_SHADER_VALIDATION=1;MTL_SHADER_VALIDATION_ENABLE_ERROR_REPORTING=1;MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1;MTL_SHADER_VALIDATION_ABORT_ON_FAULT=1")
add_executable(ks_metal_pointwise_tests "${PROJECT_SOURCE_DIR}/tests/metal/pointwise.cpp")
target_link_libraries(ks_metal_pointwise_tests PRIVATE ks_metal)
target_compile_definitions(ks_metal_pointwise_tests PRIVATE KS_EXPECTED_LLVM_ROOT="${KS_LLVM_ROOT}")
target_compile_options(ks_metal_pointwise_tests PRIVATE ${ENGINE_CXX_COMPILE_OPTIONS})
add_test(NAME metal-pointwise-unit COMMAND ks_metal_pointwise_tests "${PROJECT_BINARY_DIR}/matvec.metallib")
set_tests_properties(metal-pointwise-unit PROPERTIES ENVIRONMENT
    "MTL_DEBUG_LAYER=1;MTL_DEBUG_LAYER_ERROR_MODE=assert;MTL_SHADER_VALIDATION=1;MTL_SHADER_VALIDATION_ENABLE_ERROR_REPORTING=1;MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1;MTL_SHADER_VALIDATION_ABORT_ON_FAULT=1")
add_executable(ks_metal_rms_projection_tests "${PROJECT_SOURCE_DIR}/tests/metal/projection.cpp")
target_link_libraries(ks_metal_rms_projection_tests PRIVATE ks_metal)
target_compile_definitions(ks_metal_rms_projection_tests PRIVATE ENGINE_METAL_RMS_PROJECTION_TEST=1
    KS_EXPECTED_LLVM_ROOT="${KS_LLVM_ROOT}")
target_compile_options(ks_metal_rms_projection_tests PRIVATE ${ENGINE_CXX_COMPILE_OPTIONS})
add_test(NAME metal-rms-projection-cache COMMAND ks_metal_rms_projection_tests "${PROJECT_BINARY_DIR}/matvec.metallib")
set_tests_properties(metal-rms-projection-cache PROPERTIES ENVIRONMENT
    "MTL_DEBUG_LAYER=1;MTL_DEBUG_LAYER_ERROR_MODE=assert;MTL_SHADER_VALIDATION=1;MTL_SHADER_VALIDATION_ENABLE_ERROR_REPORTING=1;MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1;MTL_SHADER_VALIDATION_ABORT_ON_FAULT=1")
add_executable(ks_metal_rms_tests "${PROJECT_SOURCE_DIR}/tests/metal/rms.cpp")
target_link_libraries(ks_metal_rms_tests PRIVATE ks_metal)
target_compile_definitions(ks_metal_rms_tests PRIVATE KS_EXPECTED_LLVM_ROOT="${KS_LLVM_ROOT}")
target_compile_options(ks_metal_rms_tests PRIVATE ${ENGINE_CXX_COMPILE_OPTIONS})
add_test(NAME metal-rms-unit COMMAND ks_metal_rms_tests "${PROJECT_BINARY_DIR}/matvec.metallib")
set_tests_properties(metal-rms-unit PROPERTIES ENVIRONMENT
    "MTL_DEBUG_LAYER=1;MTL_DEBUG_LAYER_ERROR_MODE=assert;MTL_SHADER_VALIDATION=1;MTL_SHADER_VALIDATION_ENABLE_ERROR_REPORTING=1;MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1;MTL_SHADER_VALIDATION_ABORT_ON_FAULT=1")
foreach(_resident IN ITEMS vector matvec quantized)
    if(_resident STREQUAL "vector")
        set(_resident_name ks_metal_vector_tests)
    else()
        set(_resident_name ks_metal_resident_${_resident}_tests)
    endif()
    add_executable(${_resident_name} "${PROJECT_SOURCE_DIR}/tests/metal/${_resident}.cpp")
    target_link_libraries(${_resident_name} PRIVATE ks_metal)
    target_compile_definitions(${_resident_name} PRIVATE KS_EXPECTED_LLVM_ROOT="${KS_LLVM_ROOT}"
        KS_TEST_RESIDENT_VECTORS=1 KS_TEST_GPU_ACTIVATION=1)
    target_compile_options(${_resident_name} PRIVATE ${ENGINE_CXX_COMPILE_OPTIONS})
    add_test(NAME metal-resident-${_resident}-unit COMMAND ${_resident_name} "${PROJECT_BINARY_DIR}/matvec.metallib")
    set_tests_properties(metal-resident-${_resident}-unit PROPERTIES ENVIRONMENT
        "MTL_DEBUG_LAYER=1;MTL_DEBUG_LAYER_ERROR_MODE=assert;MTL_SHADER_VALIDATION=1;MTL_SHADER_VALIDATION_ENABLE_ERROR_REPORTING=1;MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1;MTL_SHADER_VALIDATION_ABORT_ON_FAULT=1")
endforeach()
add_executable(ks_metal_activation_tests "${PROJECT_SOURCE_DIR}/tests/metal/activation.cpp")
target_link_libraries(ks_metal_activation_tests PRIVATE ks_metal)
target_compile_definitions(ks_metal_activation_tests PRIVATE KS_EXPECTED_LLVM_ROOT="${KS_LLVM_ROOT}")
target_compile_options(ks_metal_activation_tests PRIVATE ${ENGINE_CXX_COMPILE_OPTIONS})
add_test(NAME metal-activation-unit COMMAND ks_metal_activation_tests "${PROJECT_BINARY_DIR}/matvec.metallib")
set_tests_properties(metal-activation-unit PROPERTIES ENVIRONMENT
    "MTL_DEBUG_LAYER=1;MTL_DEBUG_LAYER_ERROR_MODE=assert;MTL_SHADER_VALIDATION=1;MTL_SHADER_VALIDATION_ENABLE_ERROR_REPORTING=1;MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1;MTL_SHADER_VALIDATION_ABORT_ON_FAULT=1")
add_executable(ks_metal_quantized_tests "${PROJECT_SOURCE_DIR}/tests/metal/quantized.cpp")
add_executable(ks_metal_quantized_gpu_activation_tests "${PROJECT_SOURCE_DIR}/tests/metal/quantized.cpp")
target_link_libraries(ks_metal_quantized_gpu_activation_tests PRIVATE ks_metal)
target_compile_definitions(ks_metal_quantized_gpu_activation_tests PRIVATE
    KS_EXPECTED_LLVM_ROOT="${KS_LLVM_ROOT}" KS_TEST_GPU_ACTIVATION=1)
target_compile_options(ks_metal_quantized_gpu_activation_tests PRIVATE ${ENGINE_CXX_COMPILE_OPTIONS})
add_test(NAME metal-quantized-gpu-activation-unit COMMAND ks_metal_quantized_gpu_activation_tests "${PROJECT_BINARY_DIR}/matvec.metallib")
set_tests_properties(metal-quantized-gpu-activation-unit PROPERTIES ENVIRONMENT
    "MTL_DEBUG_LAYER=1;MTL_DEBUG_LAYER_ERROR_MODE=assert;MTL_SHADER_VALIDATION=1;MTL_SHADER_VALIDATION_ENABLE_ERROR_REPORTING=1;MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1;MTL_SHADER_VALIDATION_ABORT_ON_FAULT=1")
target_link_libraries(ks_metal_quantized_tests PRIVATE ks_metal)
target_compile_definitions(ks_metal_quantized_tests PRIVATE KS_EXPECTED_LLVM_ROOT="${KS_LLVM_ROOT}")
target_compile_options(ks_metal_quantized_tests PRIVATE ${ENGINE_CXX_COMPILE_OPTIONS})
add_test(NAME metal-quantized-unit COMMAND ks_metal_quantized_tests "${PROJECT_BINARY_DIR}/matvec.metallib")
add_test(NAME metal-quantized-validation COMMAND ks_metal_quantized_tests "${PROJECT_BINARY_DIR}/matvec.metallib")
set_tests_properties(metal-quantized-validation PROPERTIES ENVIRONMENT
    "MTL_DEBUG_LAYER=1;MTL_DEBUG_LAYER_ERROR_MODE=assert;MTL_SHADER_VALIDATION=1;MTL_SHADER_VALIDATION_ENABLE_ERROR_REPORTING=1;MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1;MTL_SHADER_VALIDATION_ABORT_ON_FAULT=1")
if(ENGINE_PACKED_K_REFERENCE_FIXTURE AND ENGINE_PACKED_Q8_REFERENCE_FIXTURE)
    add_test(NAME metal-quantized-reference COMMAND ks_metal_quantized_tests
        "${PROJECT_BINARY_DIR}/matvec.metallib" "${ENGINE_PACKED_K_REFERENCE_FIXTURE}" "${ENGINE_PACKED_Q8_REFERENCE_FIXTURE}")
    set_tests_properties(metal-quantized-reference PROPERTIES ENVIRONMENT
        "MTL_DEBUG_LAYER=1;MTL_DEBUG_LAYER_ERROR_MODE=assert;MTL_SHADER_VALIDATION=1;MTL_SHADER_VALIDATION_ENABLE_ERROR_REPORTING=1;MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1;MTL_SHADER_VALIDATION_ABORT_ON_FAULT=1")
endif()
add_executable(ks_metal_projection_tests "${PROJECT_SOURCE_DIR}/tests/metal/projection.cpp")
target_link_libraries(ks_metal_projection_tests PRIVATE ks_metal)
target_compile_definitions(ks_metal_projection_tests PRIVATE KS_EXPECTED_LLVM_ROOT="${KS_LLVM_ROOT}")
target_compile_options(ks_metal_projection_tests PRIVATE ${ENGINE_CXX_COMPILE_OPTIONS})
add_test(NAME metal-projection-cache COMMAND ks_metal_projection_tests "${PROJECT_BINARY_DIR}/matvec.metallib")
add_executable(ks_metal_matvec_tests "${PROJECT_SOURCE_DIR}/tests/metal/matvec.cpp")
add_executable(ks_metal_matvec16_tests "${PROJECT_SOURCE_DIR}/tests/metal/matvec16.cpp")
add_executable(ks_metal_qwen_routing_tests "${PROJECT_SOURCE_DIR}/tests/metal/qwen_routing.cpp")
# 探针要求全新采集目录及显式旧库、模型或CPU状态基线。
# 默认CTest不运行这些重模型探针，避免覆盖证据或隐式依赖本机模型缓存。
add_executable(ks_metal_embedding_q8_tests "${PROJECT_SOURCE_DIR}/tests/metal/embedding_q8.cpp")
add_executable(ks_metal_argmax_tests "${PROJECT_SOURCE_DIR}/tests/metal/argmax.cpp")
foreach(_resident_probe IN ITEMS ks_metal_embedding_q8_tests ks_metal_argmax_tests)
    target_link_libraries(${_resident_probe} PRIVATE ks_metal)
    target_compile_definitions(${_resident_probe} PRIVATE KS_EXPECTED_LLVM_ROOT="${KS_LLVM_ROOT}")
    target_compile_options(${_resident_probe} PRIVATE ${ENGINE_CXX_COMPILE_OPTIONS})
endforeach()
# 手动新旧库逐位/SDK路由验收；需要两个明确库路径，不放入默认CTest。
add_executable(ks_metal_qwen_routing_parallel_tests EXCLUDE_FROM_ALL "${PROJECT_SOURCE_DIR}/tests/metal/qwen_routing_parallel.cpp")
target_link_libraries(ks_metal_qwen_routing_parallel_tests PRIVATE ks_metal)
target_include_directories(ks_metal_qwen_routing_parallel_tests SYSTEM PRIVATE "${KS_METAL_CPP_ROOT}")
target_compile_definitions(ks_metal_qwen_routing_parallel_tests PRIVATE KS_EXPECTED_LLVM_ROOT="${KS_LLVM_ROOT}")
target_compile_options(ks_metal_qwen_routing_parallel_tests PRIVATE ${ENGINE_CXX_COMPILE_OPTIONS})
add_executable(ks_metal_qwen_moe_tests "${PROJECT_SOURCE_DIR}/tests/metal/qwen_moe.cpp")
# 联合投影只通过显式串行--run执行真实GPU，默认CTest不启动设备。
add_executable(ks_metal_qwen_joint_projection_tests EXCLUDE_FROM_ALL "${PROJECT_SOURCE_DIR}/tests/metal/qwen_joint_projection.cpp")
target_link_libraries(ks_metal_qwen_joint_projection_tests PRIVATE ks_metal Boost::ut)
target_compile_definitions(ks_metal_qwen_joint_projection_tests PRIVATE KS_EXPECTED_LLVM_ROOT="${KS_LLVM_ROOT}")
target_compile_options(ks_metal_qwen_joint_projection_tests PRIVATE ${ENGINE_CXX_COMPILE_OPTIONS})
add_executable(ks_metal_qwen_input_projection_group_tests EXCLUDE_FROM_ALL "${PROJECT_SOURCE_DIR}/tests/metal/qwen_input_projection_group.cpp")
target_link_libraries(ks_metal_qwen_input_projection_group_tests PRIVATE ks_metal)
target_include_directories(ks_metal_qwen_input_projection_group_tests PRIVATE "${PROJECT_SOURCE_DIR}/tools")
target_include_directories(ks_metal_qwen_input_projection_group_tests SYSTEM PRIVATE "${KS_METAL_CPP_ROOT}")
target_compile_definitions(ks_metal_qwen_input_projection_group_tests PRIVATE KS_EXPECTED_LLVM_ROOT="${KS_LLVM_ROOT}")
target_compile_options(ks_metal_qwen_input_projection_group_tests PRIVATE ${ENGINE_CXX_COMPILE_OPTIONS})
target_link_libraries(ks_metal_qwen_moe_tests PRIVATE ks_metal)
target_compile_definitions(ks_metal_qwen_moe_tests PRIVATE KS_EXPECTED_LLVM_ROOT="${KS_LLVM_ROOT}")
target_compile_options(ks_metal_qwen_moe_tests PRIVATE ${ENGINE_CXX_COMPILE_OPTIONS})
add_test(NAME metal-qwen-moe-unit COMMAND ks_metal_qwen_moe_tests "${PROJECT_BINARY_DIR}/matvec.metallib")
add_test(NAME metal-qwen-moe-validation COMMAND ks_metal_qwen_moe_tests "${PROJECT_BINARY_DIR}/matvec.metallib")
set_tests_properties(metal-qwen-moe-validation PROPERTIES ENVIRONMENT
    "MTL_DEBUG_LAYER=1;MTL_DEBUG_LAYER_ERROR_MODE=assert;MTL_SHADER_VALIDATION=1;MTL_SHADER_VALIDATION_ENABLE_ERROR_REPORTING=1;MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1;MTL_SHADER_VALIDATION_ABORT_ON_FAULT=1")
target_link_libraries(ks_metal_qwen_routing_tests PRIVATE ks_metal)
target_compile_definitions(ks_metal_qwen_routing_tests PRIVATE KS_EXPECTED_LLVM_ROOT="${KS_LLVM_ROOT}")
target_compile_options(ks_metal_qwen_routing_tests PRIVATE ${ENGINE_CXX_COMPILE_OPTIONS})
add_test(NAME metal-qwen-routing-unit COMMAND ks_metal_qwen_routing_tests "${PROJECT_BINARY_DIR}/matvec.metallib")
add_test(NAME metal-qwen-routing-validation COMMAND ks_metal_qwen_routing_tests "${PROJECT_BINARY_DIR}/matvec.metallib")
set_tests_properties(metal-qwen-routing-validation PROPERTIES ENVIRONMENT
    "MTL_DEBUG_LAYER=1;MTL_DEBUG_LAYER_ERROR_MODE=assert;MTL_SHADER_VALIDATION=1;MTL_SHADER_VALIDATION_ENABLE_ERROR_REPORTING=1;MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1;MTL_SHADER_VALIDATION_ABORT_ON_FAULT=1")
target_link_libraries(ks_metal_matvec16_tests PRIVATE ks_metal)
target_compile_definitions(ks_metal_matvec16_tests PRIVATE KS_EXPECTED_LLVM_ROOT="${KS_LLVM_ROOT}")
target_compile_options(ks_metal_matvec16_tests PRIVATE ${ENGINE_CXX_COMPILE_OPTIONS})
add_test(NAME metal-matvec16-unit COMMAND ks_metal_matvec16_tests "${PROJECT_BINARY_DIR}/matvec.metallib")
add_test(NAME metal-matvec16-validation COMMAND ks_metal_matvec16_tests "${PROJECT_BINARY_DIR}/matvec.metallib")
set_tests_properties(metal-matvec16-validation PROPERTIES ENVIRONMENT
    "MTL_DEBUG_LAYER=1;MTL_DEBUG_LAYER_ERROR_MODE=assert;MTL_SHADER_VALIDATION=1;MTL_SHADER_VALIDATION_ENABLE_ERROR_REPORTING=1;MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1;MTL_SHADER_VALIDATION_ABORT_ON_FAULT=1")
target_link_libraries(ks_metal_matvec_tests PRIVATE ks_metal)
target_compile_definitions(ks_metal_matvec_tests PRIVATE KS_EXPECTED_LLVM_ROOT="${KS_LLVM_ROOT}")
target_compile_options(ks_metal_matvec_tests PRIVATE ${ENGINE_CXX_COMPILE_OPTIONS})
add_test(NAME metal-matvec-unit COMMAND ks_metal_matvec_tests "${PROJECT_BINARY_DIR}/matvec.metallib")
add_test(NAME metal-matvec-validation COMMAND ks_metal_matvec_tests "${PROJECT_BINARY_DIR}/matvec.metallib")
set_tests_properties(metal-matvec-validation PROPERTIES ENVIRONMENT
    "MTL_DEBUG_LAYER=1;MTL_DEBUG_LAYER_ERROR_MODE=assert;MTL_SHADER_VALIDATION=1;MTL_SHADER_VALIDATION_ENABLE_ERROR_REPORTING=1;MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1;MTL_SHADER_VALIDATION_ABORT_ON_FAULT=1")
set(ENGINE_METAL_PROJECTION_FIXTURE "" CACHE FILEPATH "Optional fixed209-case projection fixture")
if(ENGINE_METAL_PROJECTION_FIXTURE)
    if(NOT EXISTS "${ENGINE_METAL_PROJECTION_FIXTURE}")
        message(FATAL_ERROR "Missing fixed Metal projection fixture")
    endif()
    add_test(NAME metal-matvec-reference COMMAND ks_metal_matvec_tests "${PROJECT_BINARY_DIR}/matvec.metallib" "${ENGINE_METAL_PROJECTION_FIXTURE}")
endif()

# 跨目录着色器依赖显式连接生产AIR提供者，保持Ninja与Make生成器的顺序。
foreach(_shader_target IN ITEMS ks_metal_command_trap_shaders
        ks_mxfp8_arithmetic_shaders ks_metal_device_routing_fixtures
        ks_metal_command_timeout_shaders)
    add_dependencies(${_shader_target} ks_metal_shaders)
endforeach()
add_dependencies(ks_metal_stage_diagnostics ks_metal_shaders)
get_property(_metal_tests DIRECTORY PROPERTY TESTS)
set_tests_properties(${_metal_tests} PROPERTIES WORKING_DIRECTORY "${PROJECT_BINARY_DIR}")

# 固定逐元素整图execute性能工具；显式构建，不进入默认构建或自动GPU测试。
add_executable(ks_pointwise_service EXCLUDE_FROM_ALL "${PROJECT_SOURCE_DIR}/tests/performance/pointwise_service.cpp")
target_link_libraries(ks_pointwise_service PRIVATE ks_metal)
target_include_directories(ks_pointwise_service SYSTEM PRIVATE "${KS_METAL_CPP_ROOT}")
target_compile_definitions(ks_pointwise_service PRIVATE KS_EXPECTED_LLVM_ROOT="${KS_LLVM_ROOT}")
target_compile_options(ks_pointwise_service PRIVATE -fblocks ${ENGINE_CXX_COMPILE_OPTIONS})

# 外部参考数学诊断与性能入口，与旧整数流水分离。
# 仅显式执行一次小数组，验证NoCopy页内偏移与图持有映射的生命周期。
add_executable(ks_graph_mapped_weight_tests EXCLUDE_FROM_ALL "${PROJECT_SOURCE_DIR}/tests/metal/graph_mapped_weight.cpp")
target_link_libraries(ks_graph_mapped_weight_tests PRIVATE ks_metal Boost::ut)
target_compile_definitions(ks_graph_mapped_weight_tests PRIVATE KS_EXPECTED_LLVM_ROOT="${KS_LLVM_ROOT}")
target_compile_options(ks_graph_mapped_weight_tests PRIVATE ${ENGINE_CXX_COMPILE_OPTIONS})


add_executable(ks_graph_stage_bindings_tests EXCLUDE_FROM_ALL "${PROJECT_SOURCE_DIR}/tests/metal/graph_stage_bindings.cpp")
target_link_libraries(ks_graph_stage_bindings_tests PRIVATE ks_metal_stage_diagnostics Boost::ut)
target_include_directories(ks_graph_stage_bindings_tests SYSTEM PRIVATE "${KS_METAL_CPP_ROOT}")
target_compile_definitions(ks_graph_stage_bindings_tests PRIVATE KS_EXPECTED_LLVM_ROOT="${KS_LLVM_ROOT}")
target_compile_options(ks_graph_stage_bindings_tests PRIVATE -fblocks ${ENGINE_CXX_COMPILE_OPTIONS})

# 最小无模型图字节转移与arena别名依赖，不重复目标模型矩阵。
add_executable(ks_metal_graph_transfers_tests EXCLUDE_FROM_ALL "${PROJECT_SOURCE_DIR}/tests/metal/graph_transfers.cpp")
target_link_libraries(ks_metal_graph_transfers_tests PRIVATE ks_metal Boost::ut)
target_compile_options(ks_metal_graph_transfers_tests PRIVATE ${ENGINE_CXX_COMPILE_OPTIONS})
