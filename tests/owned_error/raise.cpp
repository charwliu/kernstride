/** @file
 * @brief 已拥有Error右值直接提升为Failure的消息零拷贝、资源拒绝和借用异常保护。
 */
#include <array>
#include <cstdlib>
#include <exception>
#include <new>
#include <print>
#include "kernstride/error.hpp"

namespace {
thread_local bool reject = false;   ///< 只拒绝测试进程普通new，不模拟异常运行时malloc耗尽。
thread_local uint64_t rejected = 0; ///< 实际拒绝次数。
uint64_t checks = 0;                ///< 成功断言数。
/** @brief 检查单参数错误提升是否可调用。 @tparam T 错误值类别。 */
template <class T>
concept CanRaise = requires(T&& error) { engine::fail_owned(std::forward<T>(error)); };
using LegacyFail = void (*)(engine::ErrorCode, std::string); ///< 原接口函数指针类型，不需消歧。
constexpr auto legacy_fail = &engine::fail;                  ///< 新增具名接口不能破坏原auto地址推导。
static_assert(std::same_as<decltype(legacy_fail), LegacyFail const>);
static_assert(CanRaise<engine::Error> && !CanRaise<engine::Error&> && !CanRaise<const engine::Error&> &&
              !CanRaise<const engine::Error>);
} // namespace
/** @brief 注入普通分配失败。 @param size 字节数。 @return malloc存储。 @throws std::bad_alloc 注入或实际失败。 */
void* operator new(std::size_t size) {
    if (reject) {
        ++rejected;
        throw std::bad_alloc();
    }
    if (auto* memory = std::malloc(size ? size : 1)) {
        return memory;
    }
    throw std::bad_alloc();
}
/** @brief 释放普通存储。 @param memory 存储。 */
void operator delete(void* memory) noexcept {
    std::free(memory);
}
/** @brief 释放具有大小信息的存储。 @param memory 存储。 @param size 原大小。 */
void operator delete(void* memory, std::size_t size) noexcept {
    (void)size;
    std::free(memory);
}

namespace {
using namespace engine;
/** @brief 在撤销注入后验证。 @param value 条件。 @param message 说明。 */
void check(bool value, std::string_view message) {
    require(!reject && value, ErrorCode::numerical, message);
    ++checks;
}
/** @brief 各类别长/空说明都能在普通分配全拒绝时直接转移到Failure。 */
void owned() {
    const std::array codes{ErrorCode::io,
                           ErrorCode::invalid_format,
                           ErrorCode::bounds,
                           ErrorCode::overflow,
                           ErrorCode::unsupported,
                           ErrorCode::invalid_argument,
                           ErrorCode::resource_limit,
                           ErrorCode::numerical};
    for (auto code : codes) {
        for (bool empty : {false, true}) {
            std::string text(empty ? 0 : 8192, 'z');
            if (!empty) {
                text[4096] = '\0';
            }
            Error error{code, text};
            const auto before = rejected;
            bool caught = false, exact = false;
            reject = true;
            try {
                fail_owned(std::move(error));
            }
            catch (const Failure& failure) {
                caught = true;
                exact = failure.error.code == code && failure.error.message == text;
            }
            catch (...) {
                reject = false;
                throw;
            }
            reject = false;
            check(caught && exact && rejected == before, "Owned Error-to-Failure allocated or changed payload");
        }
    }
}
/** @brief attempt必须继续复制借用的共享异常，内存不足时降级而不移动原始对象。 */
void borrowed() {
    std::string text(8192, 'b');
    text[100] = '\0';
    const auto saved = std::make_exception_ptr(Failure(ErrorCode::bounds, text));
    const auto before = rejected;
    reject = true;
    auto result = attempt([&]() -> int { std::rethrow_exception(saved); });
    reject = false;
    check(!result && result.error().code == ErrorCode::resource_limit && result.error().message.empty() &&
              rejected == before + 1,
          "Borrowed Failure clone was moved or allocation failure escaped");
    try {
        std::rethrow_exception(saved);
    }
    catch (const Failure& error) {
        check(error.error.code == ErrorCode::bounds && error.error.message == text, "Shared exception changed");
    }
    const auto restored = attempt([&]() -> int { std::rethrow_exception(saved); });
    check(!restored && restored.error().code == ErrorCode::bounds && restored.error().message == text,
          "Borrowed error failed after recovery");
    // 原两参数API仍接受借用文本，消息构造和复制语义保持。
    const auto original = attempt([&]() -> int { fail(ErrorCode::unsupported, text); });
    check(!original && original.error().code == ErrorCode::unsupported && original.error().message == text,
          "Existing two-argument fail changed");
}
} // namespace
/** @brief 执行右值约束及实际普通分配拒绝，不加载模型/GPU。 @return 全通过零。 */
int main() {
    try {
        owned();
        borrowed();
        std::println("PASS {} owned-error raise assertions; no model/GPU", checks);
        return 0;
    }
    catch (const std::exception& error) {
        reject = false;
        std::println(stderr, "FAIL {}", error.what());
        return 1;
    }
}
