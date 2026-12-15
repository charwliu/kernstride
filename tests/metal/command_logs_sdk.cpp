/** @file
 * @brief 仅用真实Foundation容器验证Metal日志所用的快速枚举协议，不创建GPU设备或命令。
 */
#include <Foundation/Foundation.hpp>
#include <array>
#include <cstdint>
#include <cstdio>
#include <print>
#include "../runtime_provider.hpp"
#include "metal/command_completion.hpp"

namespace {
using namespace engine;
/** @brief 验证真实NSFastEnumeration返回的itemsPtr，调用方只读取第一对象。 */
void enumerate_first() {
    auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
    require(bool(pool), ErrorCode::resource_limit, "SDK enumeration pool");
    // 使用长字符串并在代理向上转换前检查对齐，不让短字符串的对象表示混入枚举合同。
    std::array<NS::String*, 3> strings{
        NS::String::string("first long Foundation object reserved for completed command log enumeration",
                           NS::UTF8StringEncoding),
        NS::String::string("second long Foundation object reserved for completed command log enumeration",
                           NS::UTF8StringEncoding),
        NS::String::string("third long Foundation object reserved for completed command log enumeration",
                           NS::UTF8StringEncoding)};
    for (auto* string : strings) {
        require(string && reinterpret_cast<std::uintptr_t>(string) % alignof(NS::String) == 0,
                ErrorCode::unsupported,
                "SDK enumeration fixture requires aligned string objects before proxy upcast");
    }
    std::array<const NS::Object*, 3> objects{strings[0], strings[1], strings[2]};
    auto values = NS::TransferPtr(NS::Array::alloc()->init(objects.data(), objects.size()));
    require(bool(values), ErrorCode::resource_limit, "SDK enumeration array");
    // Array代理未声明FastEnumeration基类；使用SDK公开的Enumerator协议实现。
    auto* enumeration = values->objectEnumerator();
    require(enumeration, ErrorCode::resource_limit, "SDK array enumerator");
    NS::FastEnumerationState state{};
    std::array<NS::Object*, 1> storage{};
    auto* first = gpu::detail::first_command_log(enumeration, state, std::span(storage));
    require(first == objects.front(), ErrorCode::numerical, "Actual Foundation first object differs");
    require(state.itemsPtr && state.itemsPtr[0] == first, ErrorCode::numerical, "Actual SDK itemsPtr differs");

    auto empty = NS::TransferPtr(NS::Array::alloc()->init());
    require(bool(empty), ErrorCode::resource_limit, "SDK enumeration empty array");
    auto* empty_enumeration = empty->objectEnumerator();
    require(empty_enumeration, ErrorCode::resource_limit, "SDK empty array enumerator");
    state = {};
    storage[0] = first;
    require(gpu::detail::first_command_log(empty_enumeration, state, std::span(storage)) == nullptr,
            ErrorCode::numerical,
            "Actual empty Foundation container returned a stale object");
}
} // namespace

/** @brief 核对私有LLVM提供者并运行真实SDK枚举；不调用Metal设备或队列API。
 * @return 全部完成为0，否则1。 */
int main() {
    try {
        test::verify_runtime_providers(KS_EXPECTED_LLVM_ROOT, stderr, "runtime ");
        require(std::fflush(stderr) == 0, ErrorCode::io, "Runtime log flush failed");
        enumerate_first();
        std::println("PASS actual Foundation enumeration; no Metal device or command created");
        require(std::fflush(stdout) == 0, ErrorCode::io, "SDK enumeration output flush failed");
        return 0;
    }
    catch (const std::exception& error) {
        std::println(stderr, "SDK enumeration failed: {}", error.what());
        return 1;
    }
}
