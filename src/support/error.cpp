/**
 * @file
 * @brief 结构化错误类别到稳定诊断名称的映射。
 */
#include "kernstride/error.hpp"
namespace engine {
std::string_view error_name(ErrorCode code) noexcept {
    switch (code) {
    case ErrorCode::io:
        return "io";
    case ErrorCode::invalid_format:
        return "invalid_format";
    case ErrorCode::bounds:
        return "bounds";
    case ErrorCode::overflow:
        return "overflow";
    case ErrorCode::unsupported:
        return "unsupported";
    case ErrorCode::invalid_argument:
        return "invalid_argument";
    case ErrorCode::resource_limit:
        return "resource_limit";
    case ErrorCode::numerical:
        return "numerical";
    }
    return "unknown";
}
} // namespace engine
