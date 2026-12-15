/**
 * @file
 * @brief 结构化错误、异常边界及带检查的尺寸运算。
 */
#pragma once
#include <concepts>
#include <exception>
#include <expected>
#include <limits>
#include <new>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

/**
 * @brief 推理引擎的文件解析、模型结构与基础算子接口。
 */
namespace engine {

/** @brief 可跨解析器和数值算子传递的错误类别。 */
enum class ErrorCode {
    io,               ///< 文件打开、映射、读取或写入失败。
    invalid_format,   ///< 输入格式、字段类型或数据一致性校验失败。
    bounds,           ///< 字节范围、缓冲区长度或文件切片越界。
    overflow,         ///< 无符号尺寸运算溢出。
    unsupported,      ///< 存储类型、模型架构或固定配置尚不支持。
    invalid_argument, ///< 调用参数、算子维度或权重约束不合法。
    resource_limit,   ///< 超过解析预算或内存分配失败。
    numerical         ///< 非有限数值或数值运算结果不合法。
};

/**
 * @brief 返回错误类别的稳定英文名称，供日志和命令行诊断使用。
 * @param code 错误类别。
 * @return 静态字符串视图；未知枚举值返回 "unknown"。
 */
std::string_view error_name(ErrorCode code) noexcept;

/** @brief 错误类别及可读的诊断原因。 */
struct Error {
    ErrorCode code;      ///< 用于程序分支判断的错误类别。
    std::string message; ///< 具体失败原因，可包含文件路径或张量名称。
};

/**
 * @brief 公共接口的成功值或结构化错误。
 * @tparam T 成功值类型；无返回数据时使用 void。
 */
template <class T>
using Result = std::expected<T, Error>;

/** @brief 在保护范围内构造失败说明；说明本身内存不足时返回resource_limit和空说明。
 * @tparam F 无参数调用并返回Error的构造操作。
 * @param make_error 在其内部执行复制、拼接或格式化，避免进入保护范围之前分配实参。
 * @return 原错误；构造期间bad_alloc则返回不需要说明存储的资源错误。
 * @note 不移动借用的异常对象，不重试分配；其他异常保持原样传播，不提供状态回滚。
 */
template <class F>
    requires std::invocable<F> && std::same_as<std::invoke_result_t<F>, Error>
std::unexpected<Error> unexpected_error(F&& make_error) {
    try {
        return std::unexpected(std::forward<F>(make_error)());
    }
    catch (const std::bad_alloc&) {
        static_assert(std::is_nothrow_default_constructible_v<std::string> &&
                      std::is_nothrow_move_constructible_v<Error> &&
                      std::is_nothrow_constructible_v<std::unexpected<Error>, Error>);
        return std::unexpected(Error{ErrorCode::resource_limit, {}});
    }
}
/** @brief 保护静态或借用说明的复制；已拥有的局部Result仍应直接移动Error。
 * @param code 原错误类别。 @param message 在调用期间有效的借用文本，允许内嵌NUL。
 * @return 原错误，复制内存不足时为resource_limit和空说明。
 * @note 需要分配的格式化或拼接应使用构造操作重载，将表达式置于其保护范围内。
 */
inline std::unexpected<Error> unexpected_error(ErrorCode code, std::string_view message) {
    return unexpected_error([&] { return Error{code, std::string(message)}; });
}

/**
 * @brief 在嵌套解析和校验中传播 Error 的内部异常。
 * @details 返回 Result 的入口通常通过 attempt() 将此异常转换为失败值。
 * 直接调用抛异常的辅助接口时，调用方应自行捕获此类型。
 */
class Failure final : public std::exception {
public:
    Error error; ///< 保留原始错误类别和消息。

    /**
     * @brief 构造带错误类别和消息的异常。
     * @param code 错误类别。
     * @param message 将转移到异常对象中的诊断消息。
     */
    Failure(ErrorCode code, std::string message) : error{code, std::move(message)} {
    }

    /**
     * @brief 返回以空字符结尾的诊断消息。
     * @return 指针在消息未修改且异常对象存活期间有效。
     */
    [[nodiscard]]
    const char* what() const noexcept override {
        return error.message.c_str();
    }
};

/**
 * @brief 抛出携带结构化错误的异常，不返回。
 * @param code 错误类别。
 * @param message 诊断消息。
 * @throws Failure 始终抛出，并保留传入的错误信息。
 */
[[noreturn]]
inline void fail(ErrorCode code, std::string message) {
    throw Failure(code, std::move(message));
}

/** @brief 消费已拥有的错误右值并抛出Failure，不再复制其诊断字符串。
 * @param error 必须独占且允许移动的错误；通常来自std::move(local_result).error()。
 * @throws Failure 保留原类别及完整字节，包括内嵌NUL。
 * @note 不接受Error左值或const错误，避免误移动借用/共享异常；不保护调用前的实参构造。
 * 仅保证消息转移不分配，不承诺C++异常运行时本身在全系统OOM时仍能分配异常对象。
 */
[[noreturn]]
inline void fail_owned(Error&& error) {
    throw Failure(error.code, std::move(error.message));
}

/**
 * @brief 校验条件，并在不满足时中断当前内部操作。
 * @param condition 必须成立的条件。
 * @param code 校验失败时使用的错误类别。
 * @param message 本次调用期间借用的诊断消息；仅失败时复制，成功热路径不分配错误字符串。
 * @throws Failure 当 condition 为 false 时抛出。
 */
inline void require(bool condition, ErrorCode code, std::string_view message) {
    if (!condition) {
        fail(code, std::string(message));
    }
}

/**
 * @brief 执行带溢出检查的无符号加法。
 * @param a 第一个加数。
 * @param b 第二个加数。
 * @return 精确的 a + b。
 * @throws Failure 结果超出 uint64_t 时，错误类别为 ErrorCode::overflow。
 */
inline uint64_t checked_add(uint64_t a, uint64_t b) {
    require(b <= std::numeric_limits<uint64_t>::max() - a, ErrorCode::overflow, "Integer addition overflow");
    return a + b;
}

/**
 * @brief 执行带溢出检查的无符号乘法。
 * @param a 第一个乘数。
 * @param b 第二个乘数。
 * @return 精确的 a * b。
 * @throws Failure 结果超出 uint64_t 时，错误类别为 ErrorCode::overflow。
 */
inline uint64_t checked_mul(uint64_t a, uint64_t b) {
    require(a == 0 || b <= std::numeric_limits<uint64_t>::max() / a,
            ErrorCode::overflow,
            "Integer multiplication overflow");
    return a * b;
}

/**
 * @brief 将尺寸向上对齐到给定的二次幂边界。
 * @param n 原始尺寸或偏移，单位为字节。
 * @param alignment 非零且为二次幂的对齐字节数。
 * @return 不小于 n 的最小对齐值。
 * @throws Failure 对齐参数非法或中间加法溢出。
 */
inline uint64_t align_up(uint64_t n, uint64_t alignment) {
    require(alignment != 0 && (alignment & (alignment - 1)) == 0,
            ErrorCode::invalid_format,
            "Alignment must be a power of two");
    return checked_add(n, alignment - 1) & ~(alignment - 1);
}

/**
 * @brief 执行内部操作，并将已知失败转换为 Result。
 * @tparam F 可无参数调用、具有非 void 返回值的操作类型。
 * @param fn 要执行的操作。
 * @return 操作的返回值；正常Failure保留其Error，bad_alloc转为resource_limit。
 * Failure说明复制自身若分配失败，返回resource_limit和空说明，原异常对象保持不变。
 * @note 不捕获其他异常；不为失败操作提供状态回滚。
 */
template <class F>
auto attempt(F&& fn) -> Result<decltype(fn())> {
    try {
        return fn();
    }
    catch (const Failure& e) {
        return unexpected_error(e.error.code, e.error.message);
    }
    catch (const std::bad_alloc&) {
        return unexpected_error(ErrorCode::resource_limit, "Allocation failed");
    }
}
} // namespace engine
