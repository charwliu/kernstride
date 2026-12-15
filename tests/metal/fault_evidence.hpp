/** @file
 * @brief Metal故障探针的原始KV取证及终态错误记录，不访问模型或GPU。
 */
#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <exception>
#include <filesystem>
#include <format>
#include <ios>
#include <new>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>
#include <variant>
#include "kernstride/error.hpp"
#include "kernstride/json.hpp"
#include "generation_output.hpp"

namespace engine::test::metal_evidence {
using V = json::Value;                    ///< 独占保存的取证对象。
/** @brief 独占保存完整JSON；写入/关闭错误不降级为成功。
 * @param path 新文件。 @param value 完整内容。 */
inline void save_json(const std::filesystem::path& path, const V& value) {
    const auto data = json::dump(value) + "\n";
    auto file = cli_output::new_file(path);
    file.write(data.data(), std::streamsize(data.size()));
    file.close();
}
/** @brief 构造保留原始ErrorCode的结构化失败，普通异常没有伪造类别。
 * @param phase 实际失败阶段。
 * @param code 原始或明确转换的错误码，未知普通异常为空。 @param kind 异常来源。
 * @param message 原始消息。 @return 不声称成功发布的失败对象。
 */
inline V
error_document(std::string_view phase, std::optional<ErrorCode> code, std::string_view kind, std::string_view message) {
    return V(V::Object{{"schema", V(std::string("metal-command-fault-error-v1"))},
                       {"status", V(std::string("error"))},
                       {"phase", V(std::string(phase))},
                       {"exception_kind", V(std::string(kind))},
                       {"error_code", code ? V(std::string(error_name(*code))) : V{}},
                       {"error_code_value", code ? json::number(int64_t(std::to_underlying(*code))) : V{}},
                       {"message", V(std::string(message))},
                       {"this_probe_published_success", V(false)}});
}
/** @brief 按真实异常动态类型构造错误，不从what文本猜测错误码。
 * @param phase 实际阶段。 @param failure 当前已捕获的异常。
 * @return 引擎Failure保留原码；bad_alloc映射资源限制，IO异常映射IO，其余标准异常类别为空。
 */
inline V exception_document(std::string_view phase, std::exception_ptr failure) {
    require(bool(failure), ErrorCode::invalid_argument, "Fault evidence needs a captured exception");
    try {
        std::rethrow_exception(failure);
    }
    catch (const Failure& error) {
        return error_document(phase, error.error.code, "engine_failure", error.what());
    }
    catch (const std::bad_alloc& error) {
        return error_document(phase, ErrorCode::resource_limit, "bad_alloc", error.what());
    }
    catch (const std::ios_base::failure& error) {
        return error_document(phase, ErrorCode::io, "io_failure", error.what());
    }
    catch (const std::exception& error) {
        return error_document(phase, std::nullopt, "std_exception", error.what());
    }
}
} // namespace engine::test::metal_evidence
