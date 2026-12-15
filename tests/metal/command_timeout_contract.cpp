/** @file
 * @brief 超时候选严格识别的CPU反例；不调用SDK，不运行模型或GPU。
 */
#include "command_timeout_contract.hpp"
#include <array>
#include <print>
/** @brief 核对实际诊断格式，同时拒绝其他域/码、操作、状态及主机超时。
 * @return 全部通过0，否则1。
 */
int main() {
    using namespace engine;
    using test::command_timeout::embedding_timeout;
    try {
        constexpr std::string_view prefix =
            "Metal MXFP8 embedding command: status=5; domain=MTLCommandBufferErrorDomain code=2; ";
        for (const auto* message : {"GPU timeout", "命令执行超时"}) {
            require(embedding_timeout({ErrorCode::io, std::string(prefix) + message}),
                    ErrorCode::numerical,
                    "Actual legacy embedding timeout must be recognized");
        }
        const std::array invalid{
            Error{ErrorCode::resource_limit, std::string(prefix) + "allocation"},
            Error{ErrorCode::numerical, std::string(prefix) + "numeric"},
            Error{ErrorCode::invalid_argument, std::string(prefix) + "argument"},
            Error{ErrorCode::io,
                  "Metal MXFP8 embedding command: status=4; domain=MTLCommandBufferErrorDomain code=2; x"},
            Error{ErrorCode::io,
                  "Metal MXFP8 embedding command: status=50; domain=MTLCommandBufferErrorDomain code=2; x"},
            Error{ErrorCode::io,
                  "Metal MXFP8 projection command: status=5; domain=MTLCommandBufferErrorDomain code=2; x"},
            Error{ErrorCode::io,
                  "Metal MXFP8 embedding command: status=5; domain=MTL4CommandQueueErrorDomain code=2; x"},
            Error{ErrorCode::io,
                  "Metal MXFP8 embedding command: status=5; domain=MTL4CommandQueueErrorDomain code=1; x"},
            Error{ErrorCode::io,
                  "Metal MXFP8 embedding command: status=5; domain=MTLCommandBufferErrorDomain code=3; x"},
            Error{ErrorCode::io,
                  "Metal MXFP8 embedding command: status=5; domain=MTLCommandBufferErrorDomain code=4; x"},
            Error{ErrorCode::io,
                  "Metal MXFP8 embedding command: status=5; domain=MTLCommandBufferErrorDomain code=20; x"},
            Error{ErrorCode::io, "Metal MXFP8 embedding command: status=5; SDK supplied no error description"},
            Error{ErrorCode::io, std::string(prefix)},
            Error{ErrorCode::io, "prefix " + std::string(prefix) + "x"},
            Error{ErrorCode::io, "Timed out waiting for child process"},
            Error{ErrorCode::io, "Shader Validation: Trap hit"},
            Error{ErrorCode::io, ""}};
        for (const auto& error : invalid) {
            require(!embedding_timeout(error), ErrorCode::numerical, "Non-timeout result was misclassified");
        }
        std::println("2 legacy timeout controls and {} rejected alternatives; no GPU", invalid.size());
        return 0;
    }
    catch (const std::exception& error) {
        std::println(stderr, "{}", error.what());
        return 1;
    }
}
