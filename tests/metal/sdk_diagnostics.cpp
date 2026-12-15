/** @file
 * @brief 纯CPU验证真实Foundation诊断字符串，包括未对齐tagged对象、完整UTF8和自动释放池寿命。
 */
#include "metal/sdk_diagnostics.hpp"
#include <CoreFoundation/CoreFoundation.h>
#include <Foundation/Foundation.hpp>
#include <array>
#include <cstdint>
#include <cstdio>
#include <format>
#include <limits>
#include <objc/runtime.h>
#include <print>
#include <string>
#include <string_view>
#include <vector>
#include "../runtime_provider.hpp"

namespace {
using namespace engine;
using gpu::detail::sdk_diagnostic;
using gpu::detail::sdk_error_message;
using gpu::detail::sdk_string;
using namespace std::literals;

constexpr auto no_description = "SDK supplied no error description"sv;

/** @brief 仅通过CF管理Create规则对象；绝不把字符串交给C++代理的所有权包装器。 */
struct CFGuard {
    CFTypeRef value; ///< 由CF的Create接口返回的引用。
    explicit CFGuard(CFTypeRef object) : value(object) {
        require(value, ErrorCode::resource_limit, "CF fixture allocation failed");
    }
    CFGuard(const CFGuard&) = delete;
    CFGuard& operator=(const CFGuard&) = delete;
    ~CFGuard() {
        CFRelease(value);
    }
};

/** @brief 检查完整字节序列，NDEBUG构建也必须执行，内嵌NUL不终止比较。 */
void expect_equal(std::string_view actual, std::string_view expected, std::string_view label) {
    require(actual == expected,
            ErrorCode::numerical,
            std::format("{}: actual_bytes={} expected_bytes={}", label, actual.size(), expected.size()));
    std::println("PASS {} bytes={}", label, actual.size());
}

/** @brief 查询真实类名和整数地址，返回是否tagged；不解引用或向上转换代理。 */
bool inspect_string(const NS::String* value, std::string_view label) {
    require(value, ErrorCode::resource_limit, "Missing Foundation string fixture");
    const auto* name = object_getClassName(reinterpret_cast<id>(const_cast<NS::String*>(value)));
    require(name, ErrorCode::unsupported, "Missing Objective-C string class");
    const auto remainder = reinterpret_cast<std::uintptr_t>(value) % alignof(NS::String);
    const auto tagged = std::string_view(name).find("TaggedPointerString") != std::string_view::npos;
    std::println("fixture={} class={} pointer_mod_alignment={} required_alignment={} tagged={}",
                 label,
                 name,
                 remainder,
                 alignof(NS::String),
                 tagged);
    require(std::fflush(stdout) == 0, ErrorCode::io, "String fixture log flush failed");
    return tagged;
}

/** @brief 将CF桥接指针原样传给NSString静态工厂或诊断函数；没有C++代理upcast。 */
NS::String* ns_string(CFTypeRef value) {
    return reinterpret_cast<NS::String*>(const_cast<void*>(value));
}

/** @brief 以显式字节数创建UTF8串，保留内嵌NUL；调用方按Create规则释放。 */
CFStringRef make_utf8(std::string_view value) {
    return CFStringCreateWithBytes(kCFAllocatorDefault,
                                   reinterpret_cast<const UInt8*>(value.data()),
                                   static_cast<CFIndex>(value.size()),
                                   kCFStringEncodingUTF8,
                                   false);
}

/** @brief 用CF的const void*字典回调装入说明；静态NSError工厂不需要字符串upcast。 */
NS::Error* make_error(NS::String* domain, NS::Integer code, const NS::String* description) {
    require(domain && description, ErrorCode::resource_limit, "Missing NSError string fixture");
    const void* keys[]{kCFErrorLocalizedDescriptionKey};
    const void* values[]{description};
    auto dictionary = CFDictionaryCreate(
        kCFAllocatorDefault, keys, values, 1, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
    const CFGuard guard(dictionary);
    auto* error = NS::Error::error(domain, code, reinterpret_cast<NS::Dictionary*>(const_cast<void*>(guard.value)));
    require(error && reinterpret_cast<std::uintptr_t>(error) % alignof(NS::Error) == 0,
            ErrorCode::unsupported,
            "NSError fixture must be heap aligned before C++ member calls");
    const auto* actual_domain = error->domain();
    const auto* actual_description = error->localizedDescription();
    require(actual_domain && actual_description, ErrorCode::numerical, "NSError lost the fixture string fields");
    require(CFEqual(reinterpret_cast<CFStringRef>(actual_domain), reinterpret_cast<CFStringRef>(domain)),
            ErrorCode::numerical,
            "NSError changed the fixture domain");
    require(CFEqual(reinterpret_cast<CFStringRef>(actual_description), reinterpret_cast<CFStringRef>(description)),
            ErrorCode::numerical,
            "CF localized-description key did not preserve the fixture");
    return error;
}

/** @brief 静态工厂创建真实tagged短串；未对齐覆盖由预定多进程批次汇总。 */
void test_tagged_strings() {
    bool saw_tagged = false;
    for (const auto* text : {"first", "bad", "x", "MPS", "err", "1234567", "cpu"}) {
        auto* value = NS::String::string(text, NS::UTF8StringEncoding);
        saw_tagged |= inspect_string(value, text);
        expect_equal(sdk_string(value, "unexpected fallback"), text, "short NSString");
    }
    auto* domain = NS::String::string("first", NS::UTF8StringEncoding);
    auto* description = NS::String::string("bad", NS::UTF8StringEncoding);
    auto* error = make_error(domain, 37, description);
    saw_tagged |= inspect_string(error->domain(), "NSError short domain");
    saw_tagged |= inspect_string(error->localizedDescription(), "NSError short description");
    expect_equal(sdk_error_message(error), "bad", "tagged NSError description");
    expect_equal(sdk_diagnostic(error), "domain=first code=37; bad", "tagged NSError diagnostic");
    require(saw_tagged,
            ErrorCode::unsupported,
            "Required actual tagged NSString was not observed; this is not a skipped test");
    std::println("PASS actual tagged NSString conversions; alignment coverage is recorded by the batch");
}

/** @brief 空串、空指针、长堆串和Unicode逐字节比较；fallback使用有界视图。 */
void test_text_and_fallbacks() {
    expect_equal(
        sdk_string(nullptr, "unused/custom/fallback/tail"sv.substr(7, 15)), "custom/fallback", "null bounded fallback");
    expect_equal(sdk_string(nullptr, "fallback\0尾部"sv), "fallback\0尾部"sv, "null NUL fallback");
    expect_equal(sdk_string(nullptr, {}), {}, "null empty fallback");
    expect_equal(sdk_error_message(nullptr), no_description, "null NSError message");
    expect_equal(sdk_diagnostic(nullptr), no_description, "null NSError diagnostic");
    for (const auto* text : {"", "中文", "🙂", "原始域名：引擎.诊断 🚀；组合字符 e\u0301"}) {
        auto* value = NS::String::string(text, NS::UTF8StringEncoding);
        inspect_string(value, "empty or Unicode");
        expect_equal(sdk_string(value, "must not replace empty or Unicode"), text, "empty or Unicode string");
    }
    const auto long_text = std::string(512, 'L') + " 原始长字符串；保留中文与emoji 🧪";
    auto* heap = NS::String::string(long_text.c_str(), NS::UTF8StringEncoding);
    inspect_string(heap, "long heap NSString");
    require(reinterpret_cast<std::uintptr_t>(heap) % alignof(NS::String) == 0 &&
                std::string_view(object_getClassName(reinterpret_cast<id>(heap))).find("TaggedPointerString") ==
                    std::string_view::npos,
            ErrorCode::unsupported,
            "Long NSString fixture must be an aligned heap object");
    expect_equal(sdk_string(heap, "unexpected fallback"), long_text, "long heap string");

    for (const auto text : {"\0"sv, "\0中文\0🙂\0尾部\0"sv, "prefix\0suffix"sv}) {
        const CFGuard value(make_utf8(text));
        expect_equal(sdk_string(ns_string(value.value), "unexpected fallback"), text, "CF explicit NUL bytes");
    }
}

/** @brief 用未配对UTF16代理项验证完整转换失败，禁止返回已转换的有效前缀。 */
void test_invalid_utf16() {
    constexpr std::array<std::array<UniChar, 4>, 3> cases{
        {{'o', 'k', 0xd800, 'x'}, {'o', 'k', 0xdc00, 'x'}, {'o', 'k', 'x', 0xdfff}}};
    for (const auto& units : cases) {
        const CFGuard invalid(CFStringCreateWithCharacters(kCFAllocatorDefault, units.data(), units.size()));
        expect_equal(sdk_string(ns_string(invalid.value), "完整\0fallback"sv),
                     "完整\0fallback"sv,
                     "invalid UTF16 full fallback");
        expect_equal(sdk_string(ns_string(invalid.value), {}), {}, "invalid UTF16 empty fallback");
        auto* valid = NS::String::string("bad", NS::UTF8StringEncoding);
        expect_equal(sdk_diagnostic(make_error(ns_string(invalid.value), -37, valid)),
                     "domain=unknown code=-37; bad",
                     "invalid domain fallback");
        auto* error = make_error(valid, -37, ns_string(invalid.value));
        expect_equal(sdk_error_message(error), no_description, "invalid error description fallback");
        expect_equal(sdk_diagnostic(error),
                     "domain=bad code=-37; SDK supplied no error description",
                     "invalid description diagnostic");
    }
}

/** @brief 完整保留NSError的域名、带符号码和说明，包括空串、Unicode及零字节。 */
void test_error_fields() {
    static_assert(sizeof(NS::Integer) == 8, "The target NSError code is a 64-bit NSInteger");
    auto* domain = NS::String::string("first", NS::UTF8StringEncoding);
    auto* description = NS::String::string("bad", NS::UTF8StringEncoding);
    struct CodeCase {
        NS::Integer code;          ///< SDK原始码。
        std::string_view expected; ///< 独立写出的十进制完整诊断。
    };
    const std::array cases{
        CodeCase{0, "domain=first code=0; bad"},
        CodeCase{-37, "domain=first code=-37; bad"},
        CodeCase{4294967333LL, "domain=first code=4294967333; bad"},
        CodeCase{std::numeric_limits<NS::Integer>::min(), "domain=first code=-9223372036854775808; bad"},
        CodeCase{std::numeric_limits<NS::Integer>::max(), "domain=first code=9223372036854775807; bad"}};
    for (const auto& item : cases) {
        expect_equal(sdk_diagnostic(make_error(domain, item.code, description)), item.expected, "NSError full code");
    }

    const auto long_domain = std::string(256, 'D') + ".完整域名.🙂";
    const auto long_description = std::string(512, 'E') + "; 原始错误说明 🚀 e\u0301";
    auto* long_error = make_error(NS::String::string(long_domain.c_str(), NS::UTF8StringEncoding),
                                  -37,
                                  NS::String::string(long_description.c_str(), NS::UTF8StringEncoding));
    expect_equal(sdk_error_message(long_error), long_description, "long Unicode error message");
    expect_equal(sdk_diagnostic(long_error),
                 "domain=" + long_domain + " code=-37; " + long_description,
                 "long Unicode diagnostic fields");

    const CFGuard nul_domain(make_utf8("域\0名🙂"sv));
    const CFGuard nul_description(make_utf8("说明\0后缀🚀\0"sv));
    auto* nul_error = make_error(ns_string(nul_domain.value), -37, ns_string(nul_description.value));
    expect_equal(sdk_error_message(nul_error), "说明\0后缀🚀\0"sv, "NSError NUL message");
    expect_equal(
        sdk_diagnostic(nul_error), "domain=域\0名🙂 code=-37; 说明\0后缀🚀\0"sv, "NSError NUL diagnostic fields");

    auto* empty = NS::String::string("", NS::UTF8StringEncoding);
    auto* empty_error = make_error(empty, 0, empty);
    expect_equal(sdk_error_message(empty_error), {}, "empty NSError message");
    expect_equal(sdk_diagnostic(empty_error), "domain= code=0; ", "empty NSError fields");
}

/** @brief 保存独立输出及预期值，在源CF对象和整个自动释放池销毁后再次检查。 */
struct Snapshot {
    std::string actual;   ///< 由被测API返回的拥有型文本。
    std::string expected; ///< 独立构造的完整预期字节。
};

/** @brief 在局部CF对象有效时复制，返回后它们销毁；NSError随后随外层pool销毁。 */
std::vector<Snapshot> make_snapshots() {
    const auto text = "寿命\0检查🙂\0"sv;
    const CFGuard source(make_utf8(text));
    auto* short_string = NS::String::string("first", NS::UTF8StringEncoding);
    const auto heap_text = std::string(1024, 'H') + "寿命🧪";
    auto* heap = NS::String::string(heap_text.c_str(), NS::UTF8StringEncoding);
    auto* error = make_error(short_string, -37, ns_string(source.value));
    const auto fallback_storage = std::string("owned\0fallback"sv);
    return {{sdk_string(ns_string(source.value), "unused"), std::string(text)},
            {sdk_string(short_string, "unused"), "first"},
            {sdk_string(heap, "unused"), heap_text},
            {sdk_string(nullptr, fallback_storage), fallback_storage},
            {sdk_error_message(error), std::string(text)},
            {sdk_diagnostic(error), std::string("domain=first code=-37; ") + std::string(text)}};
}
} // namespace

/** @brief 无参数执行全部CPU断言并记录私有LLVM/真实ASan ABI拦截器提供者。
 * @return 所有断言通过为0；缺少真实tagged夹具或任何失败为1，不跳过。 */
int main() {
    try {
        test::verify_runtime_providers(KS_EXPECTED_LLVM_ROOT, stderr, "runtime ");
        require(std::fflush(stderr) == 0, ErrorCode::io, "Runtime log flush failed");
        std::vector<Snapshot> snapshots;
        {
            auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
            require(bool(pool), ErrorCode::resource_limit, "SDK diagnostics autorelease pool");
            test_tagged_strings();
            test_text_and_fallbacks();
            test_invalid_utf16();
            test_error_fields();
            snapshots = make_snapshots();
        }
        for (const auto& snapshot : snapshots) {
            expect_equal(snapshot.actual, snapshot.expected, "owned output after autorelease pool destruction");
        }
        std::println("PASS all actual Foundation SDK string diagnostics; CPU only");
        require(std::fflush(stdout) == 0, ErrorCode::io, "SDK diagnostics output flush failed");
        return 0;
    }
    catch (const std::exception& error) {
        std::println(stderr, "SDK string diagnostics failed: {}", error.what());
        return 1;
    }
}
