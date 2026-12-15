# 可搬移命令行包的目标RPATH与安装规则；输入及校验脚本由cmake基础配置提供。
set(_bundle_tools ks_inspect kernstride ks_runtime_info)
set(_bundle_rpaths "@executable_path/../lib/c++;@executable_path/../lib/unwind")
if(ENGINE_SANITIZERS)
    list(PREPEND _bundle_rpaths "@executable_path/../lib/sanitizer")
endif()
include("${PROJECT_SOURCE_DIR}/cmake/install-bundle.cmake")

foreach(_tool IN LISTS _bundle_tools)
    set_target_properties(${_tool} PROPERTIES INSTALL_RPATH "${_bundle_rpaths}"
        INSTALL_RPATH_USE_LINK_PATH FALSE INSTALL_REMOVE_ENVIRONMENT_RPATH TRUE)
endforeach()

install(SCRIPT "${PROJECT_BINARY_DIR}/bundle-preflight.cmake" COMPONENT Runtime)
install(TARGETS ${_bundle_tools} RUNTIME DESTINATION bin COMPONENT Runtime)
install(PROGRAMS "${PROJECT_BINARY_DIR}/ks_speech_worker" DESTINATION bin COMPONENT Runtime)

foreach(_library IN ITEMS "c++/libc++" "c++/libc++abi" "unwind/libunwind")
    file(REAL_PATH "${KS_LLVM_ROOT}/lib/${_library}.dylib" _real)
    get_filename_component(_directory "${_library}" DIRECTORY)
    get_filename_component(_name "${_library}" NAME)
    install(FILES "${_real}" DESTINATION "lib/${_directory}" RENAME "${_name}.1.dylib" COMPONENT Runtime)
endforeach()
if(ENGINE_SANITIZERS)
    install(FILES "${KS_ASAN_RUNTIME}" DESTINATION lib/sanitizer COMPONENT Runtime)
    install(FILES "${KS_ASAN_RUNTIME_DIRECTORY}/profile.txt"
        DESTINATION share/kernstride RENAME sanitizer-source-profile.txt COMPONENT Runtime)
endif()
foreach(_license IN LISTS _bundle_licenses)
    file(REAL_PATH "${KS_LLVM_LICENSE_ROOT}/${_license}/LICENSE.TXT" _license_file)
    install(FILES "${_license_file}" DESTINATION "share/kernstride/licenses/${_license}"
        RENAME LICENSE.TXT COMPONENT Runtime)
endforeach()
if(ENGINE_ENABLE_METAL_MATVEC)
    install(FILES "${PROJECT_BINARY_DIR}/matvec.metallib" DESTINATION share/kernstride COMPONENT Runtime)
    install(FILES "${PROJECT_BINARY_DIR}/metal-matvec-profile.txt"
        "${PROJECT_BINARY_DIR}/metal-matvec-headers.sha256"
        "${PROJECT_BINARY_DIR}/metal-matvec-output.sha256" DESTINATION share/kernstride COMPONENT Runtime)
    install(FILES "${KS_METAL_CPP_ROOT}/LICENSE.txt"
        DESTINATION share/kernstride/licenses/metal-cpp COMPONENT Runtime)
    install(FILES "${PROJECT_SOURCE_DIR}/src/metal/NOTICE.MLX"
        DESTINATION share/kernstride/licenses/mlx-reference COMPONENT Runtime)
    install(FILES "${PROJECT_SOURCE_DIR}/src/metal/kernels/LICENSE.Splash"
        "${PROJECT_SOURCE_DIR}/src/metal/kernels/THIRD_PARTY_NOTICES.Splash"
        "${PROJECT_SOURCE_DIR}/src/metal/kernels/LICENSE.PyTorch"
        "${PROJECT_SOURCE_DIR}/src/metal/kernels/NOTICE.Splash.md"
        DESTINATION share/kernstride/licenses/metal-kernels COMPONENT Runtime)
endif()
install(FILES "${PROJECT_BINARY_DIR}/bundle-profile.txt" DESTINATION share/kernstride COMPONENT Runtime)
install(FILES "${PROJECT_SOURCE_DIR}/tests/tokenizer/LICENSE.llama-reference.txt"
    DESTINATION share/kernstride/licenses/llama-reference COMPONENT Runtime)
install(FILES "${PROJECT_SOURCE_DIR}/docs/design.md" DESTINATION share/kernstride
    RENAME install-bundle.md COMPONENT Runtime)
install(SCRIPT "${PROJECT_BINARY_DIR}/bundle-finalize.cmake" COMPONENT Runtime)
