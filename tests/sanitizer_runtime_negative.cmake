# 必须明确拒绝原LLVM目录的运行库绑定；任意崩溃或非零不算正确拒绝。
cmake_minimum_required(VERSION 3.25)
execute_process(COMMAND "${TEST}" "${ORIGINAL}" RESULT_VARIABLE result
    OUTPUT_VARIABLE output ERROR_VARIABLE error TIMEOUT 20)
string(FIND "${error}" "ASan runtime binding mismatch" found)
if(NOT result STREQUAL "1" OR found EQUAL -1)
    message(FATAL_ERROR "Expected specific original-runtime rejection, got ${result}: ${output} ${error}")
endif()
message(STATUS "PASS original sanitizer directory is explicitly rejected")
