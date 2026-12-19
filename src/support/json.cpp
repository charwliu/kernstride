/**
 * @file
 * @brief 带资源预算的严格 JSON 解析、Unicode 校验和紧凑序列化实现。
 */
#include <charconv>
#include <cmath>

#include "kernstride/json.hpp"

namespace engine::json {
namespace {
    /**
     * @brief 获取 JSON 值的指定存储类型。
     * @tparam T 期望的 variant 分支类型。
     * @param v 待访问的值。
     * @return 内部存储的只读引用。
     * @throws Failure 类型不匹配，错误类别为 invalid_format。
     */
    template <class T>
    const T& get(const Value& v) {
        const auto* p = std::get_if<T>(&v.data);
        require(p != nullptr, ErrorCode::invalid_format, "JSON value has wrong type");
        return *p;
    }
    /**
     * @brief 将单个 Unicode 标量编码追加到 UTF-8 字符串。
     * @param[in,out] out 接收编码字节的字符串。
     * @param c 已校验的 Unicode 标量，不含代理码点。
     * @pre 调用方已完成代理对组合及 Unicode 范围检查。
     */
    void utf8(std::string& out, uint32_t c) {
        if (c <= 0x7f) {
            out += static_cast<char>(c);
        } else if (c <= 0x7ff) {
            out += static_cast<char>(0xc0 | (c >> 6));
            out += static_cast<char>(0x80 | (c & 63));
        } else if (c <= 0xffff) {
            out += static_cast<char>(0xe0 | (c >> 12));
            out += static_cast<char>(0x80 | ((c >> 6) & 63));
            out += static_cast<char>(0x80 | (c & 63));
        } else {
            out += static_cast<char>(0xf0 | (c >> 18));
            out += static_cast<char>(0x80 | ((c >> 12) & 63));
            out += static_cast<char>(0x80 | ((c >> 6) & 63));
            out += static_cast<char>(0x80 | (c & 63));
        }
    }
    /**
     * @brief 持有当前游标和资源预算的递归下降 JSON 解析器。
     * @note 输入视图只在同步解析期间借用；结果持有独立存储。
     */
    class Parser {
        std::string_view s;
        Limits limits;
        const std::function<void()>& probe;
        size_t pos = 0, nodes = 0, next_check = 0;

        void poll() {
            if (pos >= next_check) {
                next_check = pos + (16 << 10);
                if (probe) probe();
            }
        }

        [[nodiscard]]
        char peek() const {
            return pos == s.size() ? '\0' : s[pos];
        }

        char next() {
            require(pos < s.size(), ErrorCode::invalid_format, "Truncated JSON");
            poll();
            return s[pos++];
        }

        void space() {
            while (peek() == ' ' || peek() == '\r' || peek() == '\n' || peek() == '\t') {
                poll();
                ++pos;
            }
        }

        [[nodiscard]]
        bool digit() const {
            return peek() >= '0' && peek() <= '9';
        }

        uint32_t hex4() {
            uint32_t n = 0;
            for (int i = 0; i < 4; ++i) {
                const char c = next();
                const int d = c >= '0' && c <= '9'   ? c - '0'
                              : c >= 'a' && c <= 'f' ? c - 'a' + 10
                              : c >= 'A' && c <= 'F' ? c - 'A' + 10
                                                     : -1;
                require(d >= 0, ErrorCode::invalid_format, "Invalid JSON Unicode escape");
                n = n * 16 + static_cast<uint32_t>(d);
            }
            return n;
        }

        std::string string_value() {
            require(next() == '"', ErrorCode::invalid_format, "Expected JSON string");
            std::string out;
            while (true) {
                const auto c = static_cast<unsigned char>(next());
                if (c == '"') {
                    break;
                }
                require(c >= 32, ErrorCode::invalid_format, "Unescaped JSON control byte");
                if (c != '\\') {
                    out += static_cast<char>(c);
                    continue;
                }
                switch (next()) {
                case '"':
                    out += '"';
                    break;
                case '\\':
                    out += '\\';
                    break;
                case '/':
                    out += '/';
                    break;
                case 'b':
                    out += '\b';
                    break;
                case 'f':
                    out += '\f';
                    break;
                case 'n':
                    out += '\n';
                    break;
                case 'r':
                    out += '\r';
                    break;
                case 't':
                    out += '\t';
                    break;
                case 'u':
                {
                    uint32_t cc = hex4();
                    if (cc >= 0xd800 && cc <= 0xdbff) {
                        require(next() == '\\' && next() == 'u', ErrorCode::invalid_format, "Missing low surrogate");
                        const uint32_t low = hex4();
                        require(low >= 0xdc00 && low <= 0xdfff, ErrorCode::invalid_format, "Invalid low surrogate");
                        cc = 0x10000 + ((cc - 0xd800) << 10) + low - 0xdc00;
                    } else {
                        require(cc < 0xdc00 || cc > 0xdfff, ErrorCode::invalid_format, "Unpaired low surrogate");
                    }
                    utf8(out, cc);
                    break;
                }
                default:
                    fail(ErrorCode::invalid_format, "Invalid JSON escape");
                }
            }
            return out;
        }
        Value value(size_t depth) {
            poll();
            require(depth <= limits.max_depth && ++nodes <= limits.max_nodes,
                    ErrorCode::resource_limit,
                    "JSON depth/node limit");
            space();
            if (peek() == '"') {
                return Value(string_value());
            }
            if (peek() == '{') {
                ++pos;
                space();
                Value::Object obj;
                if (peek() == '}') {
                    ++pos;
                    return Value(std::move(obj));
                }
                while (true) {
                    space();
                    auto key = string_value();
                    space();
                    require(next() == ':', ErrorCode::invalid_format, "Missing JSON colon");
                    auto v = value(depth + 1);
                    require(obj.emplace(std::move(key), std::move(v)).second,
                            ErrorCode::invalid_format,
                            "Duplicate JSON key");
                    space();
                    char c = next();
                    if (c == '}') {
                        break;
                    }
                    require(c == ',', ErrorCode::invalid_format, "Missing JSON comma");
                }
                return Value(std::move(obj));
            }
            if (peek() == '[') {
                ++pos;
                space();
                Value::Array array;
                if (peek() == ']') {
                    ++pos;
                    return Value(std::move(array));
                }
                while (true) {
                    array.push_back(value(depth + 1));
                    space();
                    char c = next();
                    if (c == ']') {
                        break;
                    }
                    require(c == ',', ErrorCode::invalid_format, "Missing JSON comma");
                }
                return Value(std::move(array));
            }
            for (const auto literal : {std::string_view("true"), std::string_view("false"), std::string_view("null")}) {
                if (s.substr(pos, literal.size()) == literal) {
                    pos += literal.size();
                    if (literal == "null") {
                        return {};
                    }
                    return Value(literal == "true");
                }
            }
            const size_t begin = pos;
            if (peek() == '-') {
                ++pos;
            }
            require(digit(), ErrorCode::invalid_format, "Expected JSON value");
            if (peek() == '0') {
                ++pos;
            } else {
                while (digit()) {
                    poll();
                    ++pos;
                }
            }
            if (peek() == '.') {
                ++pos;
                require(digit(), ErrorCode::invalid_format, "JSON fraction missing");
                while (digit()) {
                    poll();
                    ++pos;
                }
            }
            if (peek() == 'e' || peek() == 'E') {
                ++pos;
                if (peek() == '+' || peek() == '-') {
                    ++pos;
                }
                require(digit(), ErrorCode::invalid_format, "JSON exponent missing");
                while (digit()) {
                    poll();
                    ++pos;
                }
            }
            require(pos - begin <= 128, ErrorCode::resource_limit, "JSON number too long");
            return Value(Number{std::string(s.substr(begin, pos - begin))});
        }

    public:
        /**
         * @brief 创建使用指定输入视图和资源预算的解析器。
         * @param input 在解析结束前保持有效的 UTF-8 文档。
         * @param lim 节点和嵌套深度限制，字节及 UTF-8 检查由外层 parse 完成。
         */
        Parser(std::string_view input, Limits lim, const std::function<void()>& check)
            : s(input), limits(lim), probe(check) {
        }
        /**
         * @brief 读取唯一根值，并要求其后仅有 JSON 空白。
         * @return 独立持有数据的根值。
         * @throws Failure 格式错误、重复键、尾随数据或预算超限。
         */
        Value parse_all() {
            auto out = value(0);
            space();
            require(pos == s.size(), ErrorCode::invalid_format, "Trailing JSON input");
            return out;
        }
    };

    /**
     * @brief 为字符串添加 JSON 引号，并转义控制字符、双引号和反斜杠。
     * @param[in,out] out 接收序列化文本的缓冲区。
     * @param s 已满足 UTF-8 约束的字符串内容。
     */
    void quoted(std::string& out, std::string_view s) {
        out += '"';
        for (unsigned char c : s) {
            if (c == '"' || c == '\\') {
                out += '\\';
                out += static_cast<char>(c);
            } else if (c < 32) {
                char buf[7];
                std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                out += buf;
            } else {
                out += static_cast<char>(c);
            }
        }
        out += '"';
    }
    /**
     * @brief 递归追加 JSON 值；对象按有序键输出。
     * @param[in,out] out 接收紧凑 JSON 文本的缓冲区。
     * @param v 待输出的值，手工构造的 Number 须为合法字面量。
     * @note 不重复校验手工构造的字符串编码或数字语法。
     */
    void emit(std::string& out, const Value& v) {
        std::visit(
            [&](const auto& item) {
                using T = std::decay_t<decltype(item)>;
                if constexpr (std::is_same_v<T, std::nullptr_t>) {
                    out += "null";
                } else if constexpr (std::is_same_v<T, bool>) {
                    out += item ? "true" : "false";
                } else if constexpr (std::is_same_v<T, Number>) {
                    out += item.text;
                } else if constexpr (std::is_same_v<T, std::string>) {
                    quoted(out, item);
                } else if constexpr (std::is_same_v<T, Value::Array>) {
                    out += '[';
                    bool first = true;
                    for (const auto& x : item) {
                        if (!first) {
                            out += ',';
                        }
                        first = false;
                        emit(out, x);
                    }
                    out += ']';
                } else {
                    out += '{';
                    bool first = true;
                    for (const auto& [key, x] : item) {
                        if (!first) {
                            out += ',';
                        }
                        first = false;
                        quoted(out, key);
                        out += ':';
                        emit(out, x);
                    }
                    out += '}';
                }
            },
            v.data);
    }
} // namespace
const Value::Object& Value::object() const {
    return get<Object>(*this);
}
const Value::Array& Value::array() const {
    return get<Array>(*this);
}
const std::string& Value::string() const {
    return get<std::string>(*this);
}
bool Value::boolean() const {
    return get<bool>(*this);
}
uint64_t Value::u64() const {
    const auto& s = get<Number>(*this).text;
    uint64_t n = 0;
    const auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), n);
    require(ec == std::errc{} && end == s.data() + s.size(),
            ErrorCode::invalid_format,
            "Expected exact uint64 JSON integer");
    return n;
}
double Value::real() const {
    const auto& s = get<Number>(*this).text;
    double n = 0;
    const auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), n);
    require(ec == std::errc{} && end == s.data() + s.size() && std::isfinite(n),
            ErrorCode::invalid_format,
            "Expected finite JSON number");
    return n;
}
const Value& Value::at(std::string_view key) const {
    auto p = find(key);
    require(p != nullptr, ErrorCode::invalid_format, "Missing JSON key: " + std::string(key));
    return *p;
}
const Value* Value::find(std::string_view key) const {
    const auto& obj = object();
    auto it = obj.find(key);
    return it == obj.end() ? nullptr : &it->second;
}
static bool valid_utf8_impl(std::string_view s, const std::function<void()>& probe) {
    size_t i = 0, next_check = 0;
    while (i < s.size()) {
        if (i >= next_check) {
            next_check = i + (64 << 10);
            if (probe) probe();
        }
        auto c = static_cast<unsigned char>(s[i++]);
        if (c < 128) {
            continue;
        }
        unsigned count;
        uint32_t cp, minimum;
        if (c >= 0xc2 && c <= 0xdf) {
            count = 1;
            cp = c & 31;
            minimum = 128;
        } else if (c >= 0xe0 && c <= 0xef) {
            count = 2;
            cp = c & 15;
            minimum = 0x800;
        } else if (c >= 0xf0 && c <= 0xf4) {
            count = 3;
            cp = c & 7;
            minimum = 0x10000;
        } else {
            return false;
        }
        if (count > s.size() - i) {
            return false;
        }
        while (count--) {
            const auto d = static_cast<unsigned char>(s[i++]);
            if ((d & 0xc0) != 0x80) {
                return false;
            }
            cp = (cp << 6) | (d & 63);
        }
        if (cp < minimum || cp > 0x10ffff || (cp >= 0xd800 && cp <= 0xdfff)) {
            return false;
        }
    }
    return true;
}
bool valid_utf8(std::string_view s) noexcept {
    return valid_utf8_impl(s, {});
}
Result<Value> parse(std::string_view input, Limits limits) {
    return parse_interruptibly(input, {}, limits);
}
Result<Value> parse_interruptibly(std::string_view input, const std::function<void()>& probe, Limits limits) {
    return attempt([&] {
        require(input.size() <= limits.max_bytes, ErrorCode::resource_limit, "JSON size limit");
        require(valid_utf8_impl(input, probe), ErrorCode::invalid_format, "Invalid JSON UTF-8");
        auto result = Parser(input, limits, probe).parse_all();
        if (probe) probe();
        return result;
    });
}
std::string dump(const Value& v) {
    std::string out;
    emit(out, v);
    return out;
}
Value number(uint64_t n) {
    return Value(Number{std::to_string(n)});
}
Value number(int64_t n) {
    return Value(Number{std::to_string(n)});
}
Value number(double n) {
    require(std::isfinite(n), ErrorCode::invalid_format, "Cannot emit nonfinite JSON number");
    char out[64];
    auto [end, ec] = std::to_chars(out, out + sizeof(out), n);
    require(ec == std::errc{}, ErrorCode::invalid_format, "Number formatting failed");
    return Value(Number{std::string(out, end)});
}
} // namespace engine::json
