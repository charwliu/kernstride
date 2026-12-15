# 主项目C++目标共用策略；由目标PRIVATE使用，不传递给外部使用方。
include_guard(GLOBAL)
set(ENGINE_CXX_WARNING_OPTIONS -Wall -Wextra -Wpedantic -Werror)
set(ENGINE_CXX_FP_OPTIONS -ffp-contract=off)
set(ENGINE_CXX_COMPILE_OPTIONS ${ENGINE_CXX_WARNING_OPTIONS} ${ENGINE_CXX_FP_OPTIONS})
