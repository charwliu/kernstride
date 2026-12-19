/**
 * @file
 * @brief 严格 UTF-8 JSON 值、资源预算和数值字面量保真。
 */
#pragma once

#include <functional>
#include <map>
#include <variant>
#include <vector>

#include "kernstride/error.hpp"

/**
 * @brief 保留数值字面量的严格 JSON 解析与序列化接口。
 */
namespace engine::json {
/**
 * @brief 保留原始十进制字面量的 JSON 数字。
 * @details 张量尺寸和标识符以整数解析，避免经过 double 丢失精度。
 * 手工构造时应保证 text 是合法 JSON 数值；dump() 不会重新校验其语法。
 */
struct Number {
    std::string text; ///< 数值字面量文本，可包含符号、小数和指数。
};
/**
 * @brief 持有单个 JSON 值，并提供带类型检查的访问接口。
 * @details 所有类型不匹配、缺失键或数值转换失败均抛出 Failure，
 * 错误类别为 ErrorCode::invalid_format。返回的引用和指针依赖本对象的生命周期。
 */
struct Value {
    /// @brief 按输入顺序保存的 JSON 数组。
    using Array = std::vector<Value>;
    /// @brief 按键排序、支持 string_view 查找的 JSON 对象。
    using Object = std::map<std::string, Value, std::less<>>;
    /// @brief 值的实际存储；默认状态为 JSON null。
    std::variant<std::nullptr_t, bool, Number, std::string, Array, Object> data = nullptr;
    /**
     * @brief 构造 JSON null。
     */
    Value() = default;
    /**
     * @brief 从受支持的存储类型构造 JSON 值。
     * @tparam T data 可容纳的值类型。
     * @param value 将转移到本对象中的值。
     */
    template <class T>
    explicit Value(T value) : data(std::move(value)) {
    }

    /**
     * @brief 取得对象；非对象时抛出 Failure。
     * @return 对内部对象的只读引用。
     */
    [[nodiscard]]
    const Object& object() const;

    /**
     * @brief 取得数组；非数组时抛出 Failure。
     * @return 对内部数组的只读引用。
     */
    [[nodiscard]]
    const Array& array() const;

    /**
     * @brief 取得字符串；非字符串时抛出 Failure。
     * @return 对内部字符串的只读引用。
     */
    [[nodiscard]]
    const std::string& string() const;

    /**
     * @brief 将完整数值字面量解析为 uint64_t。
     * @return 无精度损失的非负整数。
     * @throws Failure 负数、小数、指数写法、越界或值类型不匹配。
     */
    [[nodiscard]]
    uint64_t u64() const;

    /**
     * @brief 将完整数值字面量转换为有限的 double。
     * @return 转换后的有限浮点数，可能存在浮点舍入。
     * @throws Failure 转换失败、结果非有限或值类型不匹配。
     */
    [[nodiscard]]
    double real() const;

    /**
     * @brief 取得布尔值；非布尔类型时抛出 Failure。
     * @return 存储的布尔值。
     */
    [[nodiscard]]
    bool boolean() const;

    /**
     * @brief 取得对象中必须存在的键。
     * @param key 要查找的键。
     * @return 对该键对应值的只读引用。
     * @throws Failure 当前值不是对象，或键不存在。
     */
    [[nodiscard]]
    const Value& at(std::string_view key) const;

    /**
     * @brief 查找可选对象字段。
     * @param key 要查找的键。
     * @return 指向内部值的只读指针；键不存在时返回 nullptr。
     * @throws Failure 当前值不是对象；此情形不返回 nullptr。
     */
    [[nodiscard]]
    const Value* find(std::string_view key) const;
};
/**
 * @brief 解析单个 JSON 文档时使用的资源预算。
 */
struct Limits {
    size_t max_bytes = 64 * 1024 * 1024; ///< 输入字节数上限。
    size_t max_nodes = 4'000'000;        ///< 值节点总数上限，包含容器节点。
    size_t max_depth = 64;               ///< 最大嵌套深度；根节点深度为零。
};
/**
 * @brief 解析完整的 UTF-8 JSON 文档，并拒绝重复键与尾随数据。
 * @param input 原始输入；结果持有自身数据，不保留该视图。
 * @param limits 字节、节点和深度预算。
 * @return 解析树，或格式、资源预算及分配失败对应的 Error。
 */
Result<Value> parse(std::string_view input, Limits limits = {});

/** @brief 在 UTF-8 验证和解析期间周期调用 probe，允许调用方中断处理。 */
Result<Value> parse_interruptibly(std::string_view input, const std::function<void()>& probe, Limits limits = {});
/**
 * @brief 检查 UTF-8 编码，拒绝过长编码、代理码点和超出 Unicode 范围的码点。
 * @param input 待检查的字节序列。
 * @return 编码合法时为 true；空输入合法。
 */
bool valid_utf8(std::string_view input) noexcept;
/**
 * @brief 序列化为紧凑 JSON，对象键按字典序输出。
 * @param value 待输出的值；手工构造的字符串和 Number 应已满足 JSON 约束。
 * @return 序列化文本，不附加换行。
 * @note 数字按 Number::text 原样写出，不重新校验或归一化。
 */
std::string dump(const Value& value);
/**
 * @brief 构造精确的无符号整数 JSON 数字。
 * @param n 整数值。
 * @return 以十进制文本存储的 JSON 数字。
 */
Value number(uint64_t n);
/**
 * @brief 构造精确的有符号整数 JSON 数字。
 * @param n 整数值。
 * @return 以十进制文本存储的 JSON 数字。
 */
Value number(int64_t n);
/**
 * @brief 构造有限浮点数的 JSON 数字。
 * @param n 有限的 double 值。
 * @return 使用标准数值转换生成的 JSON 数字。
 * @throws Failure 输入非有限或格式化失败，错误类别为 invalid_format。
 */
Value number(double n);
} // namespace engine::json
