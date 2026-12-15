/** @file
 * @brief 用SDK的CFString接口复制诊断文本，避免对tagged NSString调用C++代理成员。
 */
#pragma once
#include <CoreFoundation/CoreFoundation.h>
#include <Foundation/Foundation.hpp>
#include <format>
#include <string>
#include <string_view>

namespace engine::gpu::detail {
/** @brief 将仍由调用方持有的NSString完整复制为UTF8，包括嵌入的零字节。
 * @param value 可空SDK字符串，允许真实tagged表示；不得用C++代理解引用或向上转换。
 * @param fallback 空指针或不可完整转换的UTF16所用说明。
 * @return 独立字符串；空源保持为空，分配异常交由调用方原有attempt处理。
 * @note 调用方持有自动释放池并串行访问对象；不修改源、不取得其所有权或禁用sanitizer。
 */
inline std::string sdk_string(const NS::String* value, std::string_view fallback) {
    if (!value) {
        return std::string(fallback);
    }
    const auto source = reinterpret_cast<CFStringRef>(value);
    const auto length = CFStringGetLength(source);
    const auto range = CFRangeMake(0, length);
    CFIndex needed = 0;
    const auto converted = CFStringGetBytes(source, range, kCFStringEncodingUTF8, 0, false, nullptr, 0, &needed);
    if (converted != length || needed < 0) {
        return std::string(fallback);
    }
    if (!needed) {
        return {};
    }
    std::string result(static_cast<size_t>(needed), '\0');
    CFIndex actual = 0;
    const auto copied = CFStringGetBytes(
        source, range, kCFStringEncodingUTF8, 0, false, reinterpret_cast<UInt8*>(result.data()), needed, &actual);
    if (copied != length || actual != needed) {
        return std::string(fallback);
    }
    return result;
}
/** @brief 保留SDK错误说明的原空值合同。 @param error 可空错误。 @return 独立UTF8文本。 */
inline std::string sdk_error_message(NS::Error* error) {
    return sdk_string(error ? error->localizedDescription() : nullptr, "SDK supplied no error description");
}
/** @brief 仅失败诊断需要时读取错误域、完整码与说明。
 * @param error 可空SDK错误。 @return 原格式的独立错误文本，不截断嵌入零字节。 */
inline std::string sdk_diagnostic(NS::Error* error) {
    if (!error) {
        return sdk_error_message(error);
    }
    return std::format(
        "domain={} code={}; {}", sdk_string(error->domain(), "unknown"), error->code(), sdk_error_message(error));
}
} // namespace engine::gpu::detail
