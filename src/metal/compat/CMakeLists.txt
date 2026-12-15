# metal-cpp使用方共享的宿主编译配置；SDK来源与覆层由cmake基础配置准备。
add_library(ks_metal_cpp_compat INTERFACE)
target_compile_options(ks_metal_cpp_compat INTERFACE ${KS_METAL_CPP_HOST_FLAGS})
