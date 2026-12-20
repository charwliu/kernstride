#include <algorithm>
#include <array>
#include <charconv>
#include <span>
#include <utility>
#include <boost/locale/utf.hpp>
#include "kernstride/json.hpp"
#include "native.hpp"
namespace ks {
bool control_free_utf8(std::string_view text) {
    for (auto it = text.begin(); it != text.end();) {
        const auto point = boost::locale::utf::utf_traits<char>::decode(it, text.end());
        // Invalid/incomplete sequences decode above the Unicode range.
        if (point > 0x10ffff || point < 0x20 || (point >= 0x7f && point <= 0x9f)) {
            return false;
        }
    }
    return true;
}

namespace {
    const S prompt = R"TOOLS(# Tools

You may call one or more functions to assist with the user query.
You are provided with function signatures within <tools></tools> XML tags:
<tools>
{}
</tools>

If you choose to call a function, use exactly this format:
<tool_call>
<function=FUNCTION_NAME>
<parameter=PARAMETER_NAME>
PARAMETER_VALUE
</parameter>
</function>
</tool_call>
Use one parameter block per argument. Use raw text for strings and JSON for other values.
Spaces and tabs inside a string parameter are part of its value. Do not add indentation to the value or before its closing tag.)TOOLS";
    const S open(engine::cli::OutputParser::tool), close(engine::cli::OutputParser::tool_end);
    constexpr std::string_view tool_space = " \t\r\n";
    bool contains(const V& set, const V& v) {
        if (!set.is_array()) {
            return set == v;
        }
        return std::ranges::find(set.as_array(), v) != set.as_array().end();
    }
    // Preserve 64-bit integer bounds even on targets where long double is binary64.
    int numeric_order(const V& a, const V& b) {
        if (a.is_double() && b.is_double()) {
            return (a.as_double() > b.as_double()) - (a.as_double() < b.as_double());
        }
        if (a.is_double()) {
            return -numeric_order(b, a);
        }
        auto integer = [](const V& x) -> __int128 {
            return x.is_int64() ? __int128(x.as_int64()) : __int128(x.as_uint64());
        };
        const auto x = integer(a);
        if (!b.is_double()) {
            const auto y = integer(b);
            return (x > y) - (x < y);
        }
        double d = b.as_double();
        if (d >= 0x1p64) {
            return -1;
        }
        if (d < -0x1p63) {
            return 1;
        }
        const auto y = __int128(d);
        if (x != y) {
            return x > y ? 1 : -1;
        }
        return (std::trunc(d) > d) - (std::trunc(d) < d);
    }
    struct PreparationPoll {
        std::function<void()> probe;
        mutable size_t steps = 0;

        void step() const {
            if (++steps % 128 == 0 && probe) probe();
        }
    };

    // Schema equality is recursive. Compare integer storage directly, including
    // when only one side was written with a decimal point or exponent.
    bool equivalent(const V& a, const V& b, const PreparationPoll& poll = {}) {
        poll.step();
        if (a.is_number() && b.is_number()) {
            return numeric_order(a, b) == 0;
        }
        if (a.is_array() && b.is_array()) {
            return std::ranges::equal(a.as_array(), b.as_array(),
                                      [&](const V& x, const V& y) { return equivalent(x, y, poll); });
        }
        if (a.is_object() && b.is_object()) {
            if (a.as_object().size() != b.as_object().size()) {
                return false;
            }
            for (const auto& [name, value] : a.as_object()) {
                auto other = b.as_object().if_contains(name);
                if (!other || !equivalent(value, *other, poll)) {
                    return false;
                }
            }
            return true;
        }
        return a == b;
    }
    bool parameter_name(std::string_view name) {
        return !name.empty() && name.find_first_of("<>") == name.npos && control_free_utf8(name);
    }
    bool function_name(const S& name) {
        static const std::regex pattern("[A-Za-z0-9_.-]{1,128}");
        return std::regex_match(name, pattern);
    }
    size_t find_marker(std::string_view text, std::string_view marker, const PreparationPoll& poll) {
        constexpr size_t block = 64 << 10;
        for (size_t offset = 0; offset < text.size(); offset += block) {
            if (offset && poll.probe) poll.probe();
            const auto at = text.substr(offset, block + marker.size() - 1).find(marker);
            if (at != text.npos) return offset + at;
        }
        return text.npos;
    }
    bool safe_argument_text(std::string_view text, const PreparationPoll& poll) {
        for (auto tag : {"</parameter>", "</function>", "<tool_call>", "</tool_call>"}) {
            if (find_marker(text, tag, poll) != text.npos) {
                return false;
            }
        }
        return true;
    }
    // Only direct argument names become tag attributes. Nested keys stay in JSON.
    bool renderable_literal(const V& value, bool parameters, const PreparationPoll& poll) {
        poll.step();
        if (parameters && value.is_object()) {
            return std::ranges::all_of(value.as_object(), [&](const auto& field) {
                return parameter_name(field.key()) && renderable_literal(field.value(), false, poll);
            });
        }
        if (value.is_string()) return safe_argument_text(value.as_string(), poll);
        if (!value.is_object() && !value.is_array()) return true;
        return safe_argument_text(serialize_checked(value, poll.probe), poll);
    }
    bool valid(const V&, const O&, const V* knownEnum = nullptr, const PreparationPoll& poll = {});
    bool possible(std::vector<const O*>, const PreparationPoll&, bool parameters = false, size_t = 0);
    bool finite_objects(const O& object) {
        if (const auto* literal = object.if_contains("const"); literal && literal->is_object()) return true;
        const auto* values = object.if_contains("enum");
        return values && values->is_array() && !values->as_array().empty() &&
               std::ranges::all_of(values->as_array(), [](const V& value) { return value.is_object(); });
    }
    bool object_variant(const V& value) {
        const auto* object = value.if_object();
        if (!object) return false;
        if (object->contains("properties") || contains(get(*object, "type"), "object") || finite_objects(*object)) return true;
        const auto* branches = object->if_contains("anyOf");
        return branches && branches->is_array() && !branches->as_array().empty() &&
               std::ranges::all_of(branches->as_array(), object_variant);
    }
    void spec(O& o, int strict, const S& path, const PreparationPoll& poll, bool parameters = true) {
        poll.step();
        const auto prefix = path + ".";
        const auto* title = o.if_contains("title");
        const auto* description = o.if_contains("description");
        if (title && title->is_string() && description && description->is_string()) {
            check(!foundation_source_marker(title->as_string(), description->as_string()), path);
        }
        for (const auto& [name, value] : o) {
            check(tool_schema_keyword(name), prefix + S(name));
            if (value.is_null()) {
                check(name == "const" || name == "default", prefix + S(name));
            }
        }
        for (auto key : {"title", "description"}) {
            if (auto v = o.if_contains(key)) {
                check(v->is_string(), prefix + key);
            }
        }
        if (auto examples = o.if_contains("examples")) {
            check(examples->is_array(), prefix + "examples");
        }
        for (auto key : {"minimum", "maximum"}) {
            if (auto v = o.if_contains(key)) {
                check(v->is_number() && std::isfinite(v->to_number<double>()), prefix + key);
            }
        }
        for (auto key : {"minItems", "maxItems"}) {
            if (auto v = o.if_contains(key)) {
                check(v->is_uint64() || (v->is_int64() && v->as_int64() >= 0), prefix + key);
            }
        }
        if (o.contains("minimum") && o.contains("maximum")) {
            check(numeric_order(o.at("minimum"), o.at("maximum")) <= 0, prefix + "maximum");
        }
        if (o.contains("minItems") && o.contains("maxItems")) {
            check(o.at("minItems").to_number<size_t>() <= o.at("maxItems").to_number<size_t>(), prefix + "maxItems");
        }
        for (auto key : {"enum", "anyOf"}) {
            if (auto a = o.if_contains(key)) {
                check(a->is_array() && !a->as_array().empty(), prefix + key);
            }
        }
        auto kinds = get(o, "type", A{});
        if (!kinds.is_array()) {
            kinds = A{kinds};
        }
        check(!o.contains("type") || !kinds.as_array().empty(), prefix + "type");
        std::set<S> types;
        for (auto& k : kinds.as_array()) {
            check(contains(A{"null", "integer", "boolean", "number", "object", "array", "string"}, k) &&
                      types.insert(str(k)).second,
                  prefix + "type");
        }
        if (types.size() == 1 && types.contains("integer") && o.contains("minimum") && o.contains("maximum")) {
            auto low = o.at("minimum"), high = o.at("maximum");
            if (low.is_double()) {
                low = std::ceil(low.as_double());
            }
            if (high.is_double()) {
                high = std::floor(high.as_double());
            }
            check(numeric_order(low, high) <= 0, prefix + "maximum");
        }
        auto nested = [&](V& child, const S& key, bool top = false) {
            check(child.is_object(), prefix + key);
            spec(child.as_object(), strict, prefix + key, poll, top);
        };
        A names;
        if (auto props = o.if_contains("properties")) {
            check(props->is_object(), prefix + "properties");
            for (auto& [k, v] : props->as_object()) {
                if (parameters) {
                    check(parameter_name(k), prefix + "properties." + S(k));
                }
                names.emplace_back(k);
                nested(v, "properties." + S(k));
            }
        }
        const V empty = A{};
        const auto& req = o.contains("required") ? o.at("required") : empty;
        check(req.is_array(), prefix + "required");
        std::set<S> fields;
        size_t index = 0;
        for (auto& x : req.as_array()) {
            poll.step();
            const auto* props = o.if_contains("properties");
            const bool declared = x.is_string() && props && props->as_object().contains(x.as_string());
            const bool open = strict == 0 && get(o, "additionalProperties", true) != false;
            check(x.is_string() && (declared || open) && (!parameters || parameter_name(x.as_string())) &&
                      fields.insert(str(x)).second, prefix + "required[" + std::to_string(index++) + "]");
        }
        if (auto a = o.if_contains("additionalProperties"); a && !a->is_bool()) {
            nested(*a, "additionalProperties");
        }
        if (contains(kinds, "object") || o.contains("properties") || o.contains("required") ||
            o.contains("additionalProperties")) {
            // Close each object variant over the union of common and local keys.
            // The wrapper still validates the common constraints. Empty rules in
            // the branches allow those keys without duplicating nested schemas.
            const bool variants =
                o.contains("anyOf") && std::ranges::all_of(o.at("anyOf").as_array(), [&](const V& branch) {
                    poll.step();
                    return object_variant(branch);
                });
            // A finite object literal already fixes the allowed keys.
            if (strict < 0 && (o.contains("properties") || !finite_objects(o))) {
                o["required"] = names;
                if (!variants) {
                    o["additionalProperties"] = false;
                } else {
                    o.erase("additionalProperties");
                    for (auto& branch : o.at("anyOf").as_array()) {
                        poll.step();
                        auto& b = branch.as_object();
                        if (!b.contains("properties") && !finite_objects(b)) {
                            b["properties"] = O{};
                        }
                        if (auto props = b.if_contains("properties"); props && props->is_object()) {
                            for (auto& name : names) {
                                poll.step();
                                props->as_object().emplace(str(name), O{});
                            }
                        }
                    }
                }
            }
            if (strict > 0) {
                check(get(o, "additionalProperties") == false, prefix + "additionalProperties");
                // Every required name is unique and belongs to properties.
                check(fields.size() == names.size(), prefix + "required");
            }
        }
        if (auto a = o.if_contains("anyOf")) {
            size_t branch = 0;
            for (auto& v : a->as_array()) {
                auto key = "anyOf[" + std::to_string(branch++) + "]";
                check(v.is_object() && !v.as_object().empty(), prefix + key);
                nested(v, key, parameters);
            }
        }
        if (auto a = o.if_contains("items")) {
            nested(*a, "items");
        }
        if (auto literal = o.if_contains("const")) {
            check(renderable_literal(*literal, parameters, poll) && valid(*literal, o, nullptr, poll), prefix + "const");
        } else if (auto values = o.if_contains("enum")) {
            check(std::ranges::any_of(
                      values->as_array(),
                      [&](const V& v) { return renderable_literal(v, parameters, poll) && valid(v, o, values, poll); }),
                  prefix + "enum");
        } else if (o.contains("anyOf")) {
            check(possible({&o}, poll, parameters), prefix + "anyOf");
        }
    }
    bool valid(const V& v, const O& o, const V* knownEnum, const PreparationPoll& poll) {
        poll.step();
        if (auto k = o.if_contains("type"); k &&
                                            !contains(*k,
                                                      v.is_object()   ? "object"
                                                      : v.is_string() ? "string"
                                                      : v.is_array()  ? "array"
                                                      : v.is_bool()   ? "boolean"
                                                      : v.is_null()   ? "null"
                                                                      : "number") &&
                                            !(v.is_number() && contains(*k, "integer") &&
                                              (!v.is_double() || std::trunc(v.as_double()) == v.as_double()))) {
            return false;
        }
        if (auto a = o.if_contains("anyOf");
            a && !std::ranges::any_of(a->as_array(), [&](auto& x) { return valid(v, x.as_object(), knownEnum, poll); })) {
            return false;
        }
        if (auto a = o.if_contains("enum");
            a && a != knownEnum &&
            !std::ranges::any_of(a->as_array(), [&](const V& x) { return equivalent(v, x, poll); })) {
            return false;
        }
        if (auto a = o.if_contains("const"); a && !equivalent(v, *a, poll)) {
            return false;
        }
        if (v.is_object()) {
            const auto* props = o.if_contains("properties");
            const auto* extra = o.if_contains("additionalProperties");
            if (auto req = o.if_contains("required")) {
                for (const auto& k : req->as_array()) {
                    poll.step();
                    if (!v.as_object().contains(k.as_string())) return false;
                }
            }
            for (const auto& [k, x] : v.as_object()) {
                poll.step();
                auto rule = props ? props->as_object().if_contains(k) : nullptr;
                if (!rule) rule = extra;
                if (rule && *rule != true &&
                    (!rule->is_object() || !valid(x, rule->as_object(), nullptr, poll))) return false;
            }
        }
        if (v.is_array()) {
            auto n = v.as_array().size();
            if (n < get(o, "minItems", 0).to_number<size_t>() || n > get(o, "maxItems", SIZE_MAX).to_number<size_t>()) {
                return false;
            }
            if (auto a = o.if_contains("items")) {
                for (auto& x : v.as_array()) {
                    if (!valid(x, a->as_object(), nullptr, poll)) {
                        return false;
                    }
                }
            }
        }
        if (v.is_number()) {
            return (!v.is_double() || std::isfinite(v.as_double())) &&
                   (!o.contains("minimum") || numeric_order(v, o.at("minimum")) >= 0) &&
                   (!o.contains("maximum") || numeric_order(v, o.at("maximum")) <= 0);
        }
        return true;
    }
    // Intersect each anyOf path with its enclosing constraints. A branch that
    // cannot match is harmless when another branch still admits a value.
    bool possible(std::vector<const O*> rules, const PreparationPoll& poll, bool parameters, size_t next) {
        poll.step();
        // A finite domain can be checked against all the other rules directly.
        for (auto rule : rules) {
            auto matches = [&](const V& value, const V* known = nullptr) {
                if (!renderable_literal(value, parameters, poll)) {
                    return false;
                }
                return std::ranges::all_of(rules, [&](const O* other) { return valid(value, *other, known, poll); });
            };
            if (auto v = rule->if_contains("const")) {
                return matches(*v);
            }
            if (auto values = rule->if_contains("enum")) {
                return std::ranges::any_of(values->as_array(), [&](const V& v) { return matches(v, values); });
            }
        }
        // Common and branch-local properties may each have alternatives.
        // Keep both wrappers and select one branch from every outstanding anyOf.
        while (next < rules.size()) {
            if (auto branches = rules[next++]->if_contains("anyOf")) {
                for (const auto& branch : branches->as_array()) {
                    rules.push_back(&branch.as_object());
                    if (possible(rules, poll, parameters, next)) {
                        return true;
                    }
                    rules.pop_back();
                }
                return false;
            }
        }
        auto allows = [&](const char* kind) {
            return std::ranges::all_of(rules, [&](const O* rule) {
                auto type = rule->if_contains("type");
                return !type || contains(*type, kind) ||
                       (std::string_view(kind) == "integer" && contains(*type, "number"));
            });
        };
        for (auto kind : {"null", "string", "boolean"}) {
            if (allows(kind)) {
                return true;
            }
        }
        if (allows("integer")) {
            const V *lo = nullptr, *hi = nullptr;
            for (auto rule : rules) {
                if (auto v = rule->if_contains("minimum"); v && (!lo || numeric_order(*v, *lo) > 0)) {
                    lo = v;
                }
                if (auto v = rule->if_contains("maximum"); v && (!hi || numeric_order(*v, *hi) < 0)) {
                    hi = v;
                }
            }
            if (!lo || !hi) {
                return true;
            }
            if (allows("number")) {
                if (numeric_order(*lo, *hi) <= 0) {
                    return true;
                }
            } else if (numeric_order(lo->is_double() ? V(std::ceil(lo->as_double())) : *lo,
                                     hi->is_double() ? V(std::floor(hi->as_double())) : *hi) <= 0) {
                return true;
            }
        }
        if (allows("array")) {
            uint64_t low = 0, high = UINT64_MAX;
            for (auto rule : rules) {
                if (auto v = rule->if_contains("minItems")) {
                    low = std::max(low, v->to_number<uint64_t>());
                }
                if (auto v = rule->if_contains("maxItems")) {
                    high = std::min(high, v->to_number<uint64_t>());
                }
            }
            if (!low) {
                return true;
            }
            if (low <= high) {
                std::vector<const O*> items;
                for (auto rule : rules) {
                    if (auto v = rule->if_contains("items")) {
                        items.push_back(&v->as_object());
                    }
                }
                if (items.size() < 2 || possible(std::move(items), poll)) {
                    return true;
                }
            }
        }
        if (!allows("object")) {
            return false;
        }
        std::set<S> required;
        for (auto rule : rules) {
            if (auto keys = rule->if_contains("required")) {
                for (const auto& key : keys->as_array()) {
                    poll.step();
                    required.insert(str(key));
                }
            }
        }
        for (const auto& key : required) {
            poll.step();
            std::vector<const O*> fields;
            for (auto rule : rules) {
                auto props = rule->if_contains("properties");
                auto field = props ? props->as_object().if_contains(key) : nullptr;
                if (!field) {
                    field = rule->if_contains("additionalProperties");
                }
                if (!field || *field == true) {
                    continue;
                }
                if (*field == false) {
                    return false;
                }
                fields.push_back(&field->as_object());
            }
            if (fields.size() > 1 && !possible(std::move(fields), poll)) {
                return false;
            }
        }
        return true;
    }
    enum class ToolNode {
        definition,
        schema,
        properties,
        literal,
        length,
        lower,
        upper
    };

    // Only schema bounds may be rounded inwards. An object inside const, enum
    // or an argument can have the same keys and must remain ordinary data.
    ToolNode tool_child(ToolNode parent, const O& object, std::string_view key) {
        if (parent == ToolNode::definition) {
            return key == "parameters" ? ToolNode::schema : ToolNode::definition;
        }
        if (parent == ToolNode::properties) {
            return ToolNode::schema;
        }
        if (parent == ToolNode::schema) {
            if (key == "properties") {
                return ToolNode::properties;
            }
            if (key == "items" || key == "additionalProperties" || key == "anyOf") {
                return ToolNode::schema;
            }
            if (key == "minItems" || key == "maxItems") {
                return ToolNode::length;
            }
            if (key == "minimum" || key == "maximum") {
                auto type = object.if_contains("type");
                if (type && (*type == "integer" || *type == A{"integer"})) {
                    return key == "minimum" ? ToolNode::lower : ToolNode::upper;
                }
            }
        }
        return ToolNode::literal;
    }

    // Canonical decimal coefficient and scale, independent of the spelling on
    // the wire. Never allocate space proportional to an untrusted exponent.
    struct Decimal {
        bool negative;
        S digits;
        int64_t exponent = 0;
        bool operator==(const Decimal&) const = default;
    };
    Decimal decimal_parts(S text, bool* overflow = nullptr) {
        Decimal result{text.starts_with('-'), std::move(text)};
        auto& [negative, digits, exponent] = result;
        if (auto e = digits.find_first_of("eE"); e != S::npos) {
            auto first = digits.data() + e + 1;
            if (*first == '+') ++first;
            int power = 0;
            if (std::from_chars(first, digits.data() + digits.size(), power).ec != std::errc{}) {
                if (overflow) *overflow = true;
                power = *first == '-' ? INT_MIN : INT_MAX;
            }
            exponent = power;
            digits.resize(e);
        }
        if (negative) digits.erase(0, 1);
        if (auto dot = digits.find('.'); dot != S::npos) {
            exponent -= static_cast<int64_t>(digits.size() - dot - 1);
            digits.erase(dot, 1);
        }
        digits.erase(0, digits.find_first_not_of('0'));
        while (digits.ends_with('0')) {
            digits.pop_back();
            ++exponent;
        }
        return result;
    }

    bool restore_tool_number(V& value, const S& text, ToolNode node) {
        if (!std::isfinite(value.as_double())) return false;
        auto decimal = decimal_parts(text);
        auto& [negative, digits, exponent] = decimal;
        if (digits.empty()) return true;
        const bool fractional = exponent < 0;
        if (fractional) {
            // Distinct wire decimals must not compare equal after conversion.
            // Test the actual JSON representation used for replay and dispatch.
            if (std::trunc(value.as_double()) != value.as_double()) {
                return decimal == decimal_parts(serialize(value));
            }
            if (node != ToolNode::lower && node != ToolNode::upper) return false;
            digits.resize(std::max<int64_t>(0, static_cast<int64_t>(digits.size()) + exponent));
        } else {
            // Preserve the JSON storage kind for exact small doubles.
            if (std::abs(value.as_double()) < 0x1p53) return true;
            if (digits.size() + exponent > 20) return false;
            digits.append(exponent, '0');
        }
        uint64_t magnitude = 0;
        if (!digits.empty() &&
            std::from_chars(digits.data(), digits.data() + digits.size(), magnitude).ec != std::errc{}) {
            return false;
        }
        // ceil(minimum) and floor(maximum) preserve exactly the legal integers.
        if (fractional && ((node == ToolNode::lower) != negative)) {
            if (magnitude == UINT64_MAX) {
                return false;
            }
            ++magnitude;
        }
        if (!negative) {
            value = magnitude;
        } else if (magnitude <= uint64_t(INT64_MAX) + 1) {
            value = magnitude == uint64_t(INT64_MAX) + 1 ? INT64_MIN : -static_cast<int64_t>(magnitude);
        } else {
            return false;
        }
        return true;
    }

    // Construct the field path only on failure.
    std::optional<S> restore_tool_numbers(V& value, const engine::json::Value& source, ToolNode node,
                                          const PreparationPoll& poll = {}) {
        poll.step();
        if (node == ToolNode::length) {
            // Validate the token before restoring mathematically integral doubles.
            const auto* number = std::get_if<engine::json::Number>(&source.data);
            if (!number) return S{};
            const std::string_view token = number->text == "-0" ? std::string_view("0") : number->text;
            uint64_t length = 0;
            const auto end = token.data() + token.size();
            const auto parsed = std::from_chars(token.data(), end, length);
            if (parsed.ec != std::errc{} || parsed.ptr != end) return S{};
            value = length;
            return std::nullopt;
        }
        if (auto array = value.if_array()) {
            const auto& raw = source.array();
            for (size_t i = 0; i < array->size(); ++i) {
                if (auto path = restore_tool_numbers((*array)[i], raw.at(i), node, poll)) {
                    return "[" + std::to_string(i) + "]" + *path;
                }
            }
        } else if (auto object = value.if_object()) {
            for (auto& [key, child] : *object) {
                if (auto path = restore_tool_numbers(child, source.at(key), tool_child(node, *object, key), poll)) {
                    return "." + S(key) + *path;
                }
            }
        } else if (value.is_double() &&
                   !restore_tool_number(value, std::get<engine::json::Number>(source.data).text, node)) {
            return S{};
        }
        return std::nullopt;
    }
    bool parse_argument(V& value, const PreparationPoll& poll = {}) {
        if (!value.is_string()) {
            return false;
        }
        const auto text = str(value);
        auto source = engine::json::parse_interruptibly(text, poll.probe);
        if (!source) {
            return false; // Reject duplicate keys before Boost collapses them.
        }
        boost::system::error_code ec;
        value = parse_precise(text, poll.probe, ec);
        if (ec) {
            return false;
        }
        return !restore_tool_numbers(value, *source, ToolNode::literal, poll);
    }
    S render_argument(const V& value, const S& path, const PreparationPoll& poll = {}) {
        auto text = value.is_string() ? str(value) : serialize_checked(value, poll.probe);
        check(safe_argument_text(text, poll), path);
        return text;
    }
    // Keep raw strings when the schema permits them. Try each object-level
    // alternative as a unit, so values cannot be mixed across incompatible branches.
    bool convert_arguments(const O& raw, const O& schema, O& result, const O& root, const O& original,
                           const PreparationPoll& poll) {
        poll.step();
        // Nested branches inherit conversions. Decode each wire value at most once,
        // even when decoding a quoted JSON value produces another string.
        auto decode = [&](std::string_view key, V& value) {
            return value == original.at(key) && parse_argument(value, poll);
        };
        O candidate = raw;
        auto props = schema.if_contains("properties");
        for (auto& [key, value] : candidate) {
            poll.step();
            const V* rule = props ? props->as_object().if_contains(key) : nullptr;
            if (!rule) {
                rule = schema.if_contains("additionalProperties");
            }
            if (!rule || *rule == true) {
                continue;
            }
            if (*rule == false) {
                return false;
            }
            if (valid(value, rule->as_object(), nullptr, poll)) {
                continue;
            }
            if (!decode(key, value) || !valid(value, rule->as_object(), nullptr, poll)) {
                return false;
            }
        }
        if (valid(candidate, schema, nullptr, poll) && (&schema == &root || valid(candidate, root, nullptr, poll))) {
            result = std::move(candidate);
            return true;
        }
        size_t best = 0;
        bool found = false;
        auto consider = [&](O converted) {
            size_t preserved = 0;
            for (const auto& field : converted) {
                poll.step();
                preserved += field.value() == original.at(field.key());
            }
            if (!found || preserved > best ||
                (preserved == best && serialize_checked(converted, poll.probe) < serialize_checked(result, poll.probe))) {
                best = preserved;
                found = true;
                result = std::move(converted);
            }
        };
        // Object literals constrain several fields together. Follow their types
        // directly instead of enumerating every string/JSON combination.
        auto literal = [&](const V& target) {
            poll.step();
            if (!target.is_object() || target.as_object().size() != candidate.size()) {
                return;
            }
            O converted = candidate;
            for (auto& [key, value] : converted) {
                poll.step();
                auto expected = target.as_object().if_contains(key);
                if (!expected) {
                    return;
                }
                if (equivalent(value, *expected, poll)) {
                    continue;
                }
                if (!decode(key, value) || !equivalent(value, *expected, poll)) {
                    return;
                }
            }
            if (valid(converted, schema, nullptr, poll) && valid(converted, root, nullptr, poll)) {
                consider(std::move(converted));
            }
        };
        if (auto v = schema.if_contains("const")) {
            literal(*v);
        }
        if (auto values = schema.if_contains("enum")) {
            for (const auto& v : values->as_array()) {
                literal(v);
            }
        }
        if (auto branches = schema.if_contains("anyOf")) {
            for (auto& branch : branches->as_array()) {
                O converted;
                if (convert_arguments(candidate, branch.as_object(), converted, root, original, poll) &&
                    valid(converted, schema, nullptr, poll)) {
                    consider(std::move(converted));
                }
            }
        }
        return found;
    }
    // History metadata is validated but never included in the prompt.
    template <class F>
    void history_array(const O& part, const S& key, const S& path, F validate, const PreparationPoll& poll) {
        auto values = part.if_contains(key);
        if (!values) {
            return;
        }
        const auto base = path + "." + key;
        check(values->is_array(), base);
        size_t i = 0;
        for (auto& value : values->as_array()) {
            poll.step();
            const auto item = base + "[" + std::to_string(i++) + "]";
            check(value.is_object(), item);
            validate(value.as_object(), item);
        }
    }
    bool nonnegative_integer(const V& value) {
        return value.is_uint64() || (value.is_int64() && value.as_int64() >= 0);
    }
    void annotation(const O& item, const S& path) {
        auto type = get(item, "type");
        auto fields = [&](const S& strings, const S& indices) {
            keys(item, "type " + strings + " " + indices, path + ".");
            std::istringstream names(strings), numbers(indices);
            S key;
            while (names >> key) {
                check(get(item, key).is_string(), path + "." + key);
            }
            while (numbers >> key) {
                check(nonnegative_integer(get(item, key)), path + "." + key);
            }
        };
        if (type == "file_citation") {
            fields("file_id filename", "index");
        } else if (type == "file_path") {
            fields("file_id", "index");
        } else {
            if (type == "url_citation") {
                fields("url title", "start_index end_index");
            } else if (type == "container_file_citation") {
                fields("container_id file_id filename", "start_index end_index");
            } else {
                throw Error(path + ".type");
            }
            check(numeric_order(item.at("start_index"), item.at("end_index")) <= 0, path + ".end_index");
        }
    }
    // Keep type and shape errors in the normal history validator. Check the
    // original decimal sign here before a tiny positive score rounds to zero.
    using Json = engine::json::Value;
    const Json* raw_field(const Json& object, std::string_view key) {
        return std::holds_alternative<Json::Object>(object.data) ? object.find(key) : nullptr;
    }
    void each_raw(const Json& object, std::string_view key, auto visit) {
        const auto* value = raw_field(object, key);
        if (!value || !std::holds_alternative<Json::Array>(value->data)) return;
        size_t i = 0;
        for (const auto& item : value->array()) visit(item, i++);
    }
    void check_probability_signs(const Json& part, const S& prefix, const PreparationPoll& poll = {}) {
        each_raw(part, "logprobs", [&](const Json& token, size_t k) {
            auto validate = [&](const Json& item, size_t top = S::npos) {
                poll.step();
                const auto* score = raw_field(item, "logprob");
                const auto* number = score ? std::get_if<engine::json::Number>(&score->data) : nullptr;
                if (!number || decimal_order(number->text, 0) <= 0) return;
                S path = prefix + ".logprobs[" + std::to_string(k) + "]";
                if (top != S::npos) path += ".top_logprobs[" + std::to_string(top) + "]";
                throw Error(path + ".logprob");
            };
            validate(token);
            each_raw(token, "top_logprobs", validate);
        });
    }
    void token_probability(const O& item, const S& path, bool top, const PreparationPoll& poll) {
        keys(item, top ? "token logprob bytes" : "token logprob bytes top_logprobs", path + ".");
        check(get(item, "token").is_string(), path + ".token");
        auto score = get(item, "logprob");
        check(score.is_number() && std::isfinite(score.to_number<double>()) && score.to_number<double>() <= 0,
              path + ".logprob");
        if (auto bytes = item.if_contains("bytes"); bytes && !bytes->is_null()) {
            check(bytes->is_array(), path + ".bytes");
            size_t i = 0;
            for (auto& byte : bytes->as_array()) {
                poll.step();
                check(nonnegative_integer(byte) && byte.to_number<uint64_t>() <= 255,
                      path + ".bytes[" + std::to_string(i++) + "]");
            }
        }
        if (!top) {
            history_array(item, "top_logprobs", path,
                          [&](const O& v, const S& p) { token_probability(v, p, true, poll); }, poll);
        }
    }
    constexpr std::string_view media_markers[] = {
        "<|vision_start|>", "<|vision_end|>", "<|vision_pad|>", "<|image_pad|>", "<|video_pad|>"};
    // Adjacent text parts are concatenated. Scan the join as well as the
    // new text, without repeatedly scanning the entire preceding message.
    void check_media_markers(std::string_view text, const S& path, size_t offset = 0,
                             const PreparationPoll& poll = {}) {
        for (auto marker : media_markers) {
            auto start = offset >= marker.size() ? offset - marker.size() + 1 : 0;
            if (find_marker(text.substr(start), marker, poll) != text.npos) throw Error(path);
        }
    }
    enum class TextContext {
        chat,
        user,
        assistant,
        instruction,
        chat_tool_result,
        responses_tool_result
    };
    bool is_tool_result(TextContext context) {
        return context == TextContext::chat_tool_result || context == TextContext::responses_tool_result;
    }
    void append_text(S& text, const O& part, const S& path, TextContext context, const PreparationPoll& poll = {}) {
        auto type = get(part, "type");
        const bool chat = context == TextContext::chat || context == TextContext::chat_tool_result;
        check((type == "text" && (chat || context == TextContext::instruction ||
                                 context == TextContext::responses_tool_result)) ||
                  (type == "input_text" && !chat) ||
                  (type == "output_text" && context == TextContext::assistant),
              path + ".type");
        keys(part, type == "output_text" ? "type text annotations logprobs" : "type text", path + ".");
        if (type == "output_text") {
            history_array(part, "annotations", path, annotation, poll);
            history_array(part, "logprobs", path,
                          [&](const O& v, const S& p) { token_probability(v, p, false, poll); }, poll);
        }
        check(get(part, "text").is_string(), path + ".text");
        auto offset = text.size();
        text += part.at("text").as_string();
        if (!is_tool_result(context)) check_media_markers(text, path + ".text", offset, poll);
    }
    S content(const V& v, const S& path, TextContext context, const PreparationPoll& poll = {}) {
        if (v.is_string()) {
            if (!is_tool_result(context)) check_media_markers(v.as_string(), path, 0, poll);
            return str(v);
        }
        check(v.is_array(), path);
        S s;
        size_t index = 0;
        for (auto& x : v.as_array()) {
            poll.step();
            auto part = path + "[" + std::to_string(index++) + "]";
            check(x.is_object(), part);
            append_text(s, x.as_object(), part, context, poll);
        }
        return s;
    }
} // namespace
void validate_foundation_media_text(std::string_view text, const S& path) {
    check_media_markers(text, path);
}

void validate_foundation_inline_schema(std::string_view input, const Json& source) {
    const S path = "parameters";
    auto schema = parse_precise(input, {}, path);
    check(schema.is_object() && get(schema.as_object(), "type") == "object", path);
    if (auto suffix = restore_tool_numbers(schema, source, ToolNode::schema)) {
        check(false, path + *suffix);
    }
    check_media_markers(serialize(schema), path);
    // Foundation tool definitions are sent with strict:false. Validate a
    // separate copy so the projection still sees the original numeric tokens.
    spec(schema.as_object(), 0, path, {});
}

void validate_message_fields(const O& message, const S& path) {
    keys(message, "type role content id status phase", path + ".");
    if (auto phase = message.if_contains("phase"); phase && !phase->is_null()) {
        check(get(message, "role") == "assistant" && (*phase == "commentary" || *phase == "final_answer"),
              path + ".phase");
    }
}

// Check the original decimal sign before the probe response loses precision.
void validate_probe_scores(const Json& response) {
    each_raw(response, "output", [&](const Json& message, size_t i) {
        each_raw(message, "content", [&](const Json& part, size_t j) {
            check_probability_signs(part, "probe.output[" + std::to_string(i) + "].content[" + std::to_string(j) + "]");
        });
    });
}

void validate_output_part(const O& part, const Json& raw) {
    check_probability_signs(raw, "part");
    validate_output_part(part);
}

void validate_output_part(const O& part) {
    S text;
    append_text(text, part, "part", TextContext::assistant);
}

// Compare the original JSON trees. Object order is immaterial, but even a
// decimal change smaller than a binary64 ulp must invalidate a completed item.
bool same_json_value(const Json& a, const Json& b) {
    if (a.data.index() != b.data.index()) return false;
    if (auto number = std::get_if<engine::json::Number>(&a.data)) {
        const auto& other = std::get<engine::json::Number>(b.data);
        if (number->text == other.text) return true;
        bool overflow = false;
        auto x = decimal_parts(number->text, &overflow), y = decimal_parts(other.text, &overflow);
        if (x.digits.empty() && y.digits.empty()) return true;
        // The tool converter saturates enormous exponents. Do not equate
        // different values on that basis.
        return !overflow && x == y;
    }
    if (auto object = std::get_if<Json::Object>(&a.data)) {
        return object->size() == b.object().size() && std::ranges::equal(*object, b.object(), [](auto& x, auto& y) {
            return x.first == y.first && same_json_value(x.second, y.second);
        });
    }
    if (auto array = std::get_if<Json::Array>(&a.data)) return std::ranges::equal(*array, b.array(), same_json_value);
    if (auto text = std::get_if<S>(&a.data)) return *text == b.string();
    if (auto flag = std::get_if<bool>(&a.data)) return *flag == std::get<bool>(b.data);
    return true; // null
}

O Request::parse_body(std::string_view body, const char* error, const std::function<void()>& probe) {
    PreparationPoll poll{probe};
    constexpr std::array fields{"max_output_tokens", "max_completion_tokens", "max_tokens"};
    std::array<bool, fields.size()> unsigned_literal{};
    engine::json::Value tools;
    bool positive_temperature = false;
    {
        auto parsed = engine::json::parse_interruptibly(body, probe);
        check(bool(parsed), "JSON");
        check(std::holds_alternative<engine::json::Value::Object>(parsed->data), error);
        auto& object = std::get<engine::json::Value::Object>(parsed->data);
        for (std::string_view key : {"temperature", "top_p"}) {
            const auto* value = parsed->find(key);
            const auto* number = value ? std::get_if<engine::json::Number>(&value->data) : nullptr;
            if (!number) continue; // The request constructor handles types and null defaults.
            const bool temp = key == "temperature";
            const auto sign = decimal_order(number->text, 0);
            check((temp ? sign >= 0 : sign > 0) && decimal_order(number->text, temp ? 2 : 1) <= 0, S(key));
            if (temp) positive_temperature = sign > 0;
        }
        each_raw(*parsed, "input", [&](const Json& message, size_t i) {
            poll.step();
            each_raw(message, "content", [&](const Json& part, size_t j) {
                poll.step();
                const auto* type = raw_field(part, "type");
                if (type && std::holds_alternative<S>(type->data) && type->string() == "output_text") {
                    check_probability_signs(
                        part, "input[" + std::to_string(i) + "].content[" + std::to_string(j) + "]", poll);
                }
            });
        });
        if (auto it = object.find("tools"); it != object.end()) {
            tools = std::move(it->second);
        }
        for (size_t i = 0; i < fields.size(); ++i) {
            const auto* value = parsed->find(fields[i]);
            const auto* number = value ? std::get_if<engine::json::Number>(&value->data) : nullptr;
            unsigned_literal[i] = number && number->text.find_first_not_of("0123456789") == S::npos;
        }
    }
    auto decoded = parse_precise(body, probe, error);
    check(decoded.is_object(), error);
    auto& obj = decoded.as_object();
    // An underflowed temperature would silently enable greedy decoding.
    check(!positive_temperature || obj.at("temperature").to_number<double>() > 0, "temperature");
    if (auto definitions = obj.if_contains("tools")) {
        if (auto path = restore_tool_numbers(*definitions, tools, ToolNode::definition, poll)) {
            throw Error("tools" + *path);
        }
    }
    // Boost promotes integers beyond uint64_t to double. Saturate only those
    // literals so the normal field conflict and context checks retain priority.
    for (size_t i = 0; i < fields.size(); ++i) {
        if (unsigned_literal[i] && obj.at(fields[i]).is_double()) {
            obj.at(fields[i]) = UINT64_MAX;
        }
    }
    return std::move(obj);
}

Request::Request(const O& b, bool c, bool native, image_grid::VisionProfile profile, const MediaControl& control,
                 const ResolveProfile& resolve) : chat(c) {
    auto probe = [&] { control.check_service(); };
    PreparationPoll poll{probe};
    keys(
        b,
        "model stream temperature top_p tools tool_choice parallel_tool_calls store metadata prompt_cache_key user stream_options "s +
            (chat ? "messages max_tokens max_completion_tokens n reasoning_effort"
                  : "input instructions max_output_tokens include text client_metadata truncation background reasoning "
                    "previous_response_id"));
    for (auto key : {"metadata", "client_metadata"}) {
        if (auto map = b.if_contains(key); map && !map->is_null()) {
            check(map->is_object() && map->as_object().size() <= 16, key);
            for (const auto& [name, value] : map->as_object()) {
                check(!name.empty() && name.size() <= 64 && name.find('\0') == S::npos, key);
                check(value.is_string() && value.as_string().size() <= 512 && value.as_string().find('\0') == S::npos,
                      S(key) + "." + S(name));
            }
        }
    }
    for (auto key : {"prompt_cache_key", "user"}) {
        if (auto v = b.if_contains(key); v && !v->is_null()) {
            check(v->is_string() && v->as_string().size() <= 512 && v->as_string().find('\0') == S::npos, key);
        }
    }
    check(get(b, "model").is_string(), "model");
    model = field(b, "model");
    check(!model.empty(), "model");
    auto flag = [&](const S& key, bool fallback) {
        auto value = get(b, key, fallback);
        check(value.is_bool(), key);
        return value.as_bool();
    };
    stream = flag("stream", false);
    parallel = flag("parallel_tool_calls", true);
    auto options = get(b, "stream_options", O{});
    check(options.is_object(), "stream_options");
    keys(options.as_object(), "include_usage", "stream_options.");
    auto includeUsage = get(options.as_object(), "include_usage", false);
    check(includeUsage.is_bool(), "stream_options.include_usage");
    usage = includeUsage.as_bool();
    check(!flag("store", false), "store");
    check(!flag("background", false), "background");
    check(get(b, "previous_response_id").is_null(), "previous_response_id");
    check(get(b, "n", 1) == 1, "n");
    check(get(b, "truncation", "disabled") == "disabled", "truncation");
    if (chat) {
        auto effort = get(b, "reasoning_effort", "none");
        check(effort == "none" || effort == "medium", "reasoning_effort");
        reasoning = effort == "medium";
    }
    if (auto option = b.if_contains("reasoning"); option && !option->is_null()) {
        check(option->is_object(), "reasoning");
        keys(option->as_object(), "effort", "reasoning.");
        check(get(option->as_object(), "effort", "none").is_string(), "reasoning.effort");
        auto effort = field(option->as_object(), "effort", "none");
        check(effort == "none" || effort == "medium", "reasoning.effort");
        reasoning = effort == "medium";
    }
    auto inc = get(b, "include", A{});
    check(inc == A{}, "include");
    auto text = get(b, "text", O{});
    check(text.is_object(), "text");
    keys(text.as_object(), "format", "text.");
    auto format = get(text.as_object(), "format", O{});
    check(format.is_object(), "text.format");
    keys(format.as_object(), "type", "text.format.");
    check(!format.as_object().contains("type") || format.at("type") == "text", "text.format.type");
    if (chat && !get(b, "max_completion_tokens").is_null()) {
        check(get(b, "max_tokens").is_null(), "max_tokens");
    }
    limit_field = !chat                                       ? "max_output_tokens"
                  : get(b, "max_completion_tokens").is_null() ? "max_tokens"
                                                              : "max_completion_tokens";
    auto cap = get(b, limit_field);
    limit = 0;
    if (!cap.is_null()) {
        check((cap.is_int64() && cap.as_int64() > 0) || (cap.is_uint64() && cap.as_uint64() > 0), limit_field);
        auto count = cap.to_number<uint64_t>();
        if (count > 131072) {
            throw Error(limit_field, 400, "context_length_exceeded");
        }
        limit = static_cast<int>(count);
    }
    auto temp = get(b, "temperature", 0), probability = get(b, "top_p", 1);
    check(temp.is_number(), "temperature");
    check(probability.is_number(), "top_p");
    temperature = temp.to_number<double>();
    top = probability.to_number<double>();
    check(temperature >= 0 && temperature <= 2, "temperature");
    check(top > 0 && top <= 1, "top_p");
    auto add = [&](const V& tool, S ns, S path) {
        check(tool.is_object(), path);
        const auto& t = tool.as_object();
        check(get(t, "type") == "function", path + ".type");
        if (chat) {
            keys(t, "type function", path + ".");
            path += ".function";
            check(t.contains("function") && t.at("function").is_object(), path);
        }
        const auto& f = chat ? t.at("function").as_object() : t;
        keys(f, chat ? "name description parameters strict" : "type name description parameters strict", path + ".");
        check(get(f, "name").is_string() && !field(f, "name").empty(), path + ".name");
        check(get(f, "description", "").is_string(), path + ".description");
        check(!f.contains("strict") || f.at("strict").is_bool(), path + ".strict");
        auto name = ns + field(f, "name");
        check(function_name(name) && !tools.contains(name), path + ".name");
        const int strict = f.contains("strict") ? f.at("strict").as_bool() : chat ? 0 : -1;
        O defaults{{"type", "object"}, {"properties", O{}}};
        if (strict > 0) {
            defaults["additionalProperties"] = false;
            defaults["required"] = A{};
        }
        auto schema = get(f, "parameters", std::move(defaults));
        check(schema.is_object() && get(schema.as_object(), "type") == "object", path + ".parameters");
        check_media_markers(field(f, "description"), path + ".description", 0, poll);
        check_media_markers(serialize_checked(schema, probe), path + ".parameters", 0, poll);
        spec(schema.as_object(), strict, path + ".parameters", poll);
        if (!ns.empty()) {
            namespaces.insert(name);
        }
        tools[name] = O{{"name", name}, {"description", field(f, "description")}, {"parameters", std::move(schema)}};
        return name;
    };
    const V empty_tools = A{};
    const auto* definitions = b.if_contains("tools");
    const auto& ts = definitions && !definitions->is_null() ? *definitions : empty_tools;
    check(ts.is_array(), "tools");
    A namespace_context;
    size_t index = 0;
    for (auto& t : ts.as_array()) {
        poll.step();
        auto path = "tools[" + std::to_string(index++) + "]";
        if (!chat && t.is_object() && get(t.as_object(), "type") == "namespace") {
            keys(t.as_object(), "type name description tools", path + ".");
            check(get(t.as_object(), "description", "").is_string(), path + ".description");
            check_media_markers(field(t.as_object(), "description"), path + ".description", 0, poll);
            check(get(t.as_object(), "name").is_string(), path + ".name");
            auto ns = str(t.at("name"));
            check(std::regex_match(ns, std::regex("[A-Za-z0-9_-]+")), path + ".name");
            check(t.as_object().contains("tools") && t.at("tools").is_array(), path + ".tools");
            auto description = field(t.as_object(), "description");
            A functions;
            size_t child = 0;
            for (auto& f : t.at("tools").as_array()) {
                poll.step();
                auto name = add(f, ns + ".", path + ".tools[" + std::to_string(child++) + "]");
                if (!description.empty()) {
                    functions.emplace_back(std::move(name));
                }
            }
            if (!functions.empty()) {
                namespace_context.emplace_back(O{{"namespace", std::move(ns)},
                                                 {"description", std::move(description)},
                                                 {"functions", std::move(functions)}});
            }
        } else {
            add(t, "", path);
        }
    }
    auto choice = get(b, "tool_choice", "auto");
    if (choice.is_object()) {
        keys(choice.as_object(), chat ? "type function" : "type name", "tool_choice.");
        check(get(choice.as_object(), "type") == "function", "tool_choice.type");
        if (chat) {
            check(choice.as_object().contains("function") && choice.at("function").is_object(), "tool_choice.function");
            keys(choice.at("function").as_object(), "name", "tool_choice.function.");
        }
        auto name = get((chat ? choice.at("function") : choice).as_object(), "name");
        check(name.is_string() && tools.contains(str(name)), chat ? "tool_choice.function.name" : "tool_choice.name");
        forced = str(name);
        choice = "required";
    }
    check(contains(A{"auto", "none", "required"}, choice), "tool_choice");
    required = choice == "required";
    if (choice == "none") {
        tools.clear();
    }
    check(!required || !tools.empty(), "tools");
    std::vector<S> sys, func;
    if (auto x = b.if_contains("instructions"); x && !x->is_null()) {
        sys.push_back(content(*x, "instructions", TextContext::instruction, poll));
    }
    for (auto& [key, f] : tools) {
        poll.step();
        func.push_back(serialize_checked(O{{"type", "function"}, {"function", f}}, probe));
    }
    if (!func.empty()) {
        sys.push_back(S(prompt).replace(prompt.find("{}"), 2, join(func, "\n", probe)));
        if (!namespace_context.empty()) {
            sys.push_back("Tool namespace descriptions (applies to the listed function names):\n" +
                          serialize_checked(namespace_context, probe));
        }
        if (required) {
            sys.push_back(forced.empty() ? "Respond with a tool call using the exact format above."
                                         : "Respond with a call to " + forced + " using the exact format above.");
        }
        if (!parallel) {
            sys.push_back("Call at most one function per turn.");
        }
    }
    const S inputKey = chat ? "messages" : "input";
    const auto* items = b.if_contains(inputKey);
    const bool string_input = !chat && items && items->is_string();
    V normalized;
    if (string_input) {
        normalized = A{O{{"role", "user"}, {"content", *items}}};
        items = &normalized;
    }
    check(items && items->is_array() && !items->as_array().empty(), inputKey);
    // Keep the original call ordinal even when results arrive out of order.
    // Random protocol IDs must not become part of the model's token history.
    struct PendingCall {
        size_t ordinal;
        S path;
    };
    std::map<S, PendingCall> pending;
    auto require_results = [&] {
        if (!pending.empty()) {
            // Report the first unresolved call in input order, independent of random call IDs.
            auto first = std::ranges::min_element(pending, {}, [](const auto& entry) { return entry.second.ordinal; });
            throw Error(first->second.path);
        }
    };
    std::set<S> seen;
    size_t groupSize = 0;
    struct Turn {
        S role;
        S text;
        std::vector<S> calls;
        S path{};
        // Borrow content only while rendering this request. The body and
        // normalized input both outlive turns.
        const A* parts = nullptr;
    };
    std::vector<Turn> turns;
    const V missing, empty_text = "";
    size_t messageIndex = 0;
    for (auto& v : items->as_array()) {
        poll.step();
        const auto path = inputKey + "[" + std::to_string(messageIndex++) + "]";
        check(v.is_object(), path);
        auto& o = v.as_object();
        check(!o.contains("type") || o.at("type").is_string(), path + ".type");
        check(get(o, "role", "").is_string(), path + ".role");
        auto kind = field(o, "type", "message"), role = field(o, "role");
        if (!chat && (kind == "function_call" || kind == "function_call_output") && o.contains("status")) {
            check(o.at("status") == "completed", path + ".status");
        }
        if (!chat && o.contains("id")) {
            check(o.at("id").is_string() && !field(o, "id").empty(), path + ".id");
        }
        if (chat && o.contains("name")) {
            check(o.at("name").is_string() && !field(o, "name").empty(), path + ".name");
        }
        std::span<const V> calls;
        if ((chat && role == "tool") || (!chat && kind == "function_call_output")) {
            keys(o, chat ? "role tool_call_id content" : "type id status call_id output", path + ".");
            const S key = chat ? "tool_call_id" : "call_id", output = chat ? "content" : "output";
            check(get(o, key).is_string(), path + "." + key);
            auto call = pending.find(field(o, key));
            check(call != pending.end(), path + "." + key);
            // This result becomes a plain-text segment. Only media parts can add visual spans.
            auto result = content(o.contains(output) ? o.at(output) : missing, path + "." + output,
                                  chat ? TextContext::chat_tool_result : TextContext::responses_tool_result, poll);
            if (groupSize > 1) {
                result = "Result for tool call #" + std::to_string(call->second.ordinal) + ":\n" + result;
            }
            pending.erase(call);
            turns.push_back({"tool", std::move(result), {}});
            continue;
        }
        if (!chat && kind == "function_call") {
            if (turns.empty() || turns.back().role != "assistant") {
                require_results();
                turns.push_back({"assistant", "", {}});
            }
            calls = {&v, 1};
        } else {
            check(kind == "message", path + ".type");
            require_results();
            check(contains(A{"user", "system", "assistant", "developer"}, V(role)), path + ".role");
            if (chat) {
                keys(o, role == "assistant" ? "role name content tool_calls" : "role name content", path + ".");
            } else {
                validate_message_fields(o, path);
                if (auto status = o.if_contains("status")) {
                    check(*status == "completed" || *status == "incomplete", path + ".status");
                }
            }
            const auto* value = o.if_contains("content");
            if (auto history = o.if_contains("tool_calls"); history && !history->is_null()) {
                check(history->is_array(), path + ".tool_calls");
                calls = history->as_array();
            }
            if (chat && role == "assistant" && (!value || value->is_null()) && (value || !calls.empty())) {
                value = &empty_text;
            }
            if (!value) value = &missing;
            if (role == "developer") {
                role = "system";
            }
            auto context = chat                  ? TextContext::chat
                           : role == "assistant" ? TextContext::assistant
                           : role == "system"    ? TextContext::instruction
                                                 : TextContext::user;
            if (role == "system" && turns.empty()) {
                sys.push_back(content(*value, path + ".content", context, poll));
                continue;
            }
            if (role == "user" && value->is_array()) {
                turns.push_back({role, {}, {}, path + ".content", &value->as_array()});
            } else {
                turns.push_back({role, content(*value, string_input ? inputKey : path + ".content", context, poll), {}});
            }
        }
        if (pending.empty()) {
            groupSize = 0;
        }
        size_t callIndex = 0;
        for (auto& call : calls) {
            poll.step();
            auto base = chat ? path + ".tool_calls[" + std::to_string(callIndex++) + "]" : path;
            check(call.is_object(), base);
            auto& item = call.as_object();
            keys(item, chat ? "id type function" : response_call_fields, base + ".");
            const S idKey = chat ? "id" : "call_id";
            check(get(item, idKey).is_string(), base + "." + idKey);
            auto id = field(item, idKey);
            check(!id.empty() && seen.insert(id).second, base + "." + idKey);
            pending.emplace(id, PendingCall{++groupSize, base + "." + idKey});
            if (chat) {
                check(get(item, "type") == "function", base + ".type");
                base += ".function";
                check(item.contains("function") && item.at("function").is_object(), base);
                keys(item.at("function").as_object(), "name arguments", base + ".");
            }
            auto& f = (chat ? call.at("function") : call).as_object();
            check(get(f, "name").is_string() && !field(f, "name").empty(), base + ".name");
            S name = field(f, "name");
            if (!get(f, "namespace").is_null()) {
                check(f.at("namespace").is_string() &&
                          std::regex_match(field(f, "namespace"), std::regex("[A-Za-z0-9_-]+")),
                      base + ".namespace");
                name = field(f, "namespace") + "." + name;
            }
            check(function_name(name), base + ".name");
            check(get(f, "arguments").is_string(), base + ".arguments");
            V args = f.at("arguments");
            check(parse_argument(args, poll) && args.is_object(), base + ".arguments");
            S body = "<function=" + name + ">\n";
            for (auto& [k, x] : args.as_object()) {
                poll.step();
                check(parameter_name(k), base + ".arguments");
                const auto json = serialize_checked(x, probe);
                check(safe_argument_text(json, poll), base + ".arguments");
                body += "<parameter=" + S(k) + ">\n" + json + "\n</parameter>\n";
            }
            check_media_markers(body, base + ".arguments", 0, poll);
            turns.back().calls.push_back(body + "</function>\n");
        }
    }
    require_results();
    if (!seen.empty() && !tools.empty()) {
        sys.emplace_back("Historical tool calls display all argument values as JSON. "
                         "For new tool calls, use raw text for string arguments.");
    }
    if (!sys.empty()) {
        turns.insert(turns.begin(), Turn{"system", join(sys, "\n\n", probe), {}});
    }
    std::vector<std::pair<size_t, Media::Source>> sources;
    auto part = [&](bool special, const S& t) { segments.emplace_back(A{special, t}); };
    for (auto& t : turns) {
        poll.step();
        part(true, "<|im_start|>" + t.role + "\n" + (t.role == "assistant" ? "<think></think>" : ""));
        if (t.parts) {
            S buf;
            size_t partIndex = 0;
            for (const auto& x : *t.parts) {
                poll.step();
                const auto path = t.path + "[" + std::to_string(partIndex++) + "]";
                check(x.is_object(), path);
                if (contains(A{"input_text", "text"}, get(x.as_object(), "type"))) {
                    append_text(buf, x.as_object(), path, chat ? TextContext::chat : TextContext::user, poll);
                } else {
                    if (!buf.empty()) {
                        part(false, buf);
                    }
                    buf.clear();
                    sources.emplace_back(segments.size(),
                                         Media::parse(x.as_object(), chat, native, path, sources.size(), control));
                }
            }
            if (!buf.empty()) {
                part(false, buf);
            }
        } else {
            part(false, t.text);
        }
        for (auto& call : t.calls) {
            poll.step();
            part(true, open + "\n");
            part(false, call);
            part(true, close);
        }
        part(true, (t.role == "tool" ? "\n"s : ""s) + "<|im_end|>\n");
    }
    part(true, reasoning ? "<|im_start|>assistant\n<think>" : "<|im_start|>assistant\n<think></think>");
    // Validate every part before registry access. Probing and grid selection require the resolved model.
    if (resolve) {
        control.check_service();
        try {
            profile = resolve(model, sources.empty() ? S{} : sources.front().second.path);
        }
        catch (...) {
            control.check_service();
            throw;
        }
        control.check_service();
    }
    if (!sources.empty()) {
        A values = std::move(segments);
        segments.clear();
        size_t cursor = 0;
        for (auto& [offset, input] : sources) {
            while (cursor < offset) {
                poll.step();
                segments.push_back(std::move(values[cursor++]));
            }
            media.append(segments, input, profile, control);
        }
        while (cursor < values.size()) {
            poll.step();
            segments.push_back(std::move(values[cursor++]));
        }
    }
}


A Request::calls(std::string_view raw, const std::function<void()>& probe) const {
    PreparationPoll poll{probe};
    A result;
    size_t repaired = 0;
    std::string_view rest(raw);
    auto ws = [&] {
        while (!rest.empty() && tool_space.find(rest.front()) != std::string_view::npos) {
            if (rest.size() % 65536 == 0 && probe) probe();
            rest.remove_prefix(1);
        }
    };
    auto consume = [&](std::string_view tag) {
        ws();
        check(rest.starts_with(tag), "tool_call");
        rest.remove_prefix(tag.size());
    };
    auto take = [&](std::string_view end) {
        auto i = find_marker(rest, end, poll);
        check(i != S::npos, "arguments");
        S x(rest.substr(0, i));
        rest.remove_prefix(i + end.size());
        return x;
    };
    ws();
    while (!rest.empty()) {
        poll.step();
        consume(open);
        consume("<function=");
        // Some Qwen4 outputs omit just the function opener's final '>'. Never
        // scan across the next tag or guess a name from a registered prefix.
        const auto end = rest.find_first_of("<>");
        check(end != S::npos, "function");
        S name(rest.substr(0, end));
        rest.remove_prefix(end);
        if (rest.front() == '>') {
            rest.remove_prefix(1);
        } else {
            check(rest.starts_with("<parameter=") || rest.starts_with("</function>"), "function");
            while (!name.empty() && tool_space.find(name.back()) != S::npos) {
                name.pop_back();
            }
            ++repaired;
        }
        check(tools.contains(name) && (forced.empty() || forced == name), "tool_choice");
        auto& schema = tools.at(name).at("parameters").as_object();
        O rawArgs, args;
        ws();
        while (rest.starts_with("<parameter=")) {
            poll.step();
            consume("<parameter=");
            auto k = take(">");
            check(parameter_name(k) && !rawArgs.contains(k), "arguments");
            auto value = take("</parameter>");
            // The opening line break identifies CRLF framing. With LF framing,
            // a trailing CR can be the last byte of the original string.
            const bool crlf = value.starts_with("\r\n");
            if (crlf || value.starts_with('\n')) {
                value.erase(0, crlf ? 2 : 1);
            }
            if (crlf && value.ends_with("\r\n")) {
                value.resize(value.size() - 2);
            } else if (value.ends_with('\n')) {
                value.pop_back();
            }
            rawArgs[k] = std::move(value);
            ws();
        }
        consume("</function>");
        consume(close);
        ws();
        check(convert_arguments(rawArgs, schema, args, schema, rawArgs, poll), "arguments");
        for (const auto& field : args) {
            poll.step();
            check_media_markers(render_argument(field.value(), "arguments", poll), "arguments", 0, poll);
        }
        auto arguments = serialize_checked(args, probe);
        // Per-parameter parsing does not account for the enclosing object or
        // the total document budget that replay applies to its arguments.
        check(bool(engine::json::parse_interruptibly(arguments, probe)), "arguments");
        O call{{"name", name}, {"arguments", std::move(arguments)}, {"call_id", uid("call_")}};
        if (namespaces.contains(name)) {
            auto pos = name.find('.');
            call["namespace"] = name.substr(0, pos);
            call["name"] = name.substr(pos + 1);
        }
        result.emplace_back(std::move(call));
    }
    check((parallel || result.size() < 2) && (!required || !result.empty()), "tool_choice");
    if (repaired) {
        std::clog << "tool_function_delimiter_repairs=" << repaired << '\n';
    }
    return result;
}
void Output::event(S k, O data) {
    data["type"] = "response." + k;
    data["sequence_number"] = seq;
    emit(data);
    ++seq;
}
O Output::chat(A choices, V usage, bool chunk) {
    O o{{"id", id},
        {"model", r.model},
        {"created", created},
        {"choices", choices},
        {"object", chunk ? "chat.completion.chunk" : "chat.completion"}};
    if (!usage.is_null() || r.usage) {
        o["usage"] = usage;
    }
    return o;
}
void Output::chunk(O delta, V reason) {
    emit(chat(A{O{{"index", 0}, {"delta", delta}, {"finish_reason", reason}}}));
}
O Output::response(S status, V usage, V error) {
    O o{{"id", id},
        {"object", "response"},
        {"created_at", created},
        {"model", r.model},
        {"status", status},
        {"output", items},
        {"usage", usage},
        {"error", error},
        {"store", false},
        {"parallel_tool_calls", r.parallel},
        {"incomplete_details", nullptr}};
    if (status == "incomplete") {
        o["incomplete_details"] = O{{"reason", "max_output_tokens"}};
    }
    return o;
}
namespace {
    void require_accounting(bool valid) {
        if (!valid) {
            throw Error("Invalid worker accounting", 502, "invalid_model_output");
        }
    }
    // Work backwards from the last verification. Before the first batch of
    // a suffix, all earlier anchors and any acceptances that cannot fit in
    // the suffix have already consumed selections. Once a full window fits,
    // all earlier windows fit too.
    uint64_t proposal_limit(uint64_t budget, uint64_t batches, uint64_t width, uint64_t depth, uint64_t accepted) {
        auto limit = batches * width;
        for (uint64_t suffix = 1; suffix <= batches; ++suffix) {
            const auto earlier_anchors = batches - suffix;
            const auto earlier_accepted = accepted - std::min(accepted, suffix * depth);
            const auto consumed = 1 + earlier_anchors + earlier_accepted;
            require_accounting(consumed + 2 <= budget);
            const auto available = budget - consumed - 1; // Reserve the current anchor.
            if (available >= width) {
                break;
            }
            limit -= width - available;
        }
        return limit;
    }
    uint64_t counter(const V& value) {
        require_accounting(nonnegative_integer(value));
        return value.to_number<uint64_t>();
    }
    uint64_t counter(const O& object, const char* key) {
        auto value = object.if_contains(key);
        require_accounting(value != nullptr);
        return counter(*value);
    }
} // namespace
int Output::cached_count(const V& prefix, int tokens) {
    require_accounting(prefix.is_object() && tokens > 0);
    auto cached = counter(prefix.as_object(), "cached");
    require_accounting(cached <= uint64_t(tokens));
    return int(cached);
}
O Output::finish_worker(const A& record, int budget, uint64_t& next) {
    require_accounting(record.size() == 5 && record[1].is_bool() && record[4].is_object());
    const auto count = counter(record[0]), position = counter(record[2]), reasoning = counter(record[3]);
    const bool stopped = record[1].as_bool();
    require_accounting(budget > 0 && count > 0 && count <= uint64_t(budget) && (stopped || count == uint64_t(budget)));
    // The last selection is returned without consuming it into the resident session.
    require_accounting(position == uint64_t(tokens) + count - 1 && reasoning <= count - uint64_t(stopped));
    const auto& details = record[4].as_object();
    // UTF-8 decoding can combine multiple tokens into one piece. Qwen type 5
    // tokens decode to no bytes and must be accounted for separately.
    const auto* empty = details.if_contains("empty_reasoning_tokens");
    const auto empty_count = empty ? counter(*empty) : 0;
    require_accounting(empty_count <= reasoning && (!reasoning || parser.saw_reasoning));
    const auto nonempty = reasoning - empty_count;
    // A truncated marker belongs to the current segment until complete.
    const auto hidden = parser.reasoning_bytes + (parser.thinking ? parser.pending.size() : 0);
    const bool pending_segment = !parser.pending.empty() && !parser.segment_started;
    const auto reasoning_segments = parser.reasoning_segments + (pending_segment && parser.thinking);
    const auto text_segments = parser.text_segments + (pending_segment && !parser.thinking);
    auto required_text = text_segments;
    auto required_reasoning = reasoning_segments;
    size_t required_tools = !parser.raw.empty();
    if (tokenizer) {
        // Include pending bytes without mutating the parser before validation.
        auto last = segment;
        last.push(*tokenizer, parser.pending);
        required_text = std::max(required_text, text_minimum + (parser.thinking ? 0 : last.count()));
        required_reasoning = std::max(required_reasoning, reasoning_minimum + (parser.thinking ? last.count() : 0));
        engine::QwenTokenizer::MinimumTokens tools;
        // MinimumTokens retains its suffix across blocks, including split UTF-8 and control tokens.
        std::string_view remaining(parser.raw);
        while (!remaining.empty()) {
            if (probe) probe();
            auto block = remaining.substr(0, 1024);
            tools.push(*tokenizer, block);
            remaining.remove_prefix(block.size());
        }
        if (probe) probe();
        required_tools = tools.count();
    }
    require_accounting(required_reasoning <= nonempty && nonempty <= hidden);
    const auto ordinary = count - uint64_t(stopped) - reasoning;
    const auto reserved = parser.reasoning_markers + required_text;
    require_accounting(reserved + required_tools <= ordinary);
    // Each complete call needs an opening token, a nonempty function body,
    // and a closing token. Check the entire parsed group before publication.
    const auto max_calls = (ordinary - reserved) / 3;
    auto draft = counter(details, "draft_tokens"), accepted = counter(details, "accepted_draft_tokens");
    const auto rejected = counter(details, "rejected_draft_tokens");
    require_accounting(accepted <= draft && accepted < count && rejected == draft - accepted);
    auto rows = counter(details, "max_valid_rows"), depth = counter(details, "max_draft_depth");
    auto physical = counter(details, "max_physical_rows");
    require_accounting(physical <= verification_rows(opt.mode, opt.rows, !r.media.jobs.empty()));
    require_accounting(rows ? rows <= physical && depth < rows : physical == 0 && depth == 0);
    auto batches = counter(details, "verification_batches");
    require_accounting(batches < count &&
                       (batches ? rows > 0 && r.temperature == 0 && batches + 1 < uint64_t(budget) : !draft && !rows));
    // A valid row other than the anchor represents one proposal. Accepted
    // proposals follow a single path, even when the tree has many siblings.
    // Both factors are bounded above by the checked budget and configured width.
    if (batches) {
        require_accounting((depth == 0) == (rows == 1));
        const auto proposals = rows - 1;
        // The widest batch can accept at most one root-to-leaf path.
        require_accounting(draft >= proposals && rejected >= proposals - depth && accepted <= batches * depth);
        // DFlash2 can reuse an already built eight-row tree for a short
        // tail. The GPU limits commits, but can still propose all seven nodes.
        const bool reusable = opt.mode == "dflash2" && opt.rows == 8 && physical == 8;
        require_accounting(reusable || physical < uint64_t(budget));
        const auto limit = reusable ? batches * proposals
                                    : proposal_limit(budget, batches, proposals, depth, accepted);
        require_accounting(draft <= limit);
        if (opt.mode == "mtp") {
            if (!r.media.jobs.empty()) {
                require_accounting(physical == 2 && rows == 2 && depth == 1 && draft == batches);
            }
        } else if (opt.mode == "dflash2") {
            // Anchor-only fallbacks do not count as verification batches.
            // The widest batch proposed rows - 1, every other batch at least one.
            require_accounting(rows >= 2 && draft >= proposals + (batches - 1));
        }
    }

    // Every round consumes an anchor after the first selection. A matched
    // terminal pair is the only acceptance without an additional selection.
    const auto* match = details.if_contains("matched_pair_end");
    require_accounting(!match || match->is_bool());
    if (match && match->as_bool()) {
        require_accounting(opt.mode == "mtp" && stopped && count < uint64_t(budget) && batches && accepted &&
                           accepted == count - batches);
        // Reserve one pair before checking what the other rounds can explain.
        require_accounting(rows >= 2 && (batches > 1 || physical == 2));
        require_accounting(accepted - 1 <= (batches - 1) * depth &&
                           draft - 1 <= (batches - 1) * (rows - 1) && (rows == 2 || draft >= rows));
    } else {
        const auto after_anchors = count - 1 - batches;
        require_accounting(accepted <= after_anchors);
        if (opt.mode == "mtp" && r.temperature == 0) {
            // Greedy MTP verifies whenever at least two selections remain.
            // Only the very last budget slot can be a scalar decode.
            require_accounting(after_anchors - accepted <= uint64_t(count == uint64_t(budget)));
        }
    }
    O usage{{"draft_tokens", draft},
            {"accepted_draft_tokens", accepted},
            {"rejected_draft_tokens", rejected},
            {"verification_batches", batches},
            {"max_valid_rows", rows},
            {"max_physical_rows", physical},
            {"max_draft_depth", depth}};
    auto result = finish(int(count), stopped, int(reasoning), std::move(usage), max_calls);
    next = position;
    return result;
}
void Output::failed(O error) {
    if (terminal) {
        return;
    }
    terminal = true;
    if (r.chat) {
        emit({{"error", std::move(error)}});
        return;
    }
    if (text.empty() && !items.empty() && items[0].at("type") == "message") {
        // The first delta never made it to the client.
        items.clear();
    }
    if (!text.empty()) {
        items[0].at("status") = "incomplete";
        items[0].at("content").at(0).at("text") = text;
    }
    event("failed", {{"response", response("failed", nullptr, std::move(error))}});
}
void Output::start() {
    check(!started && !terminal, "output already started", 500);
    started = true;
    if (r.chat) {
        chunk({{"role", "assistant"}, {"content", ""}});
    } else {
        for (auto k : {"created", "in_progress"}) {
            event(k, {{"response", response("in_progress")}});
        }
    }
}
S Output::confirm_text(S t) {
    // Check the same visible concatenation that history will replay, including
    // joins across hidden reasoning. Never stream a reserved marker prefix.
    if (!media_prefix.empty()) {
        t.insert(0, media_prefix);
        media_prefix.clear();
    }
    for (auto marker : media_markers) {
        if (t.contains(marker)) {
            throw Error("Reserved media marker in generated text", 502, "invalid_model_output");
        }
    }
    if (auto start = t.rfind('<'); start != S::npos) {
        auto tail = std::string_view(t).substr(start);
        if (std::ranges::any_of(media_markers, [&](auto marker) { return marker.starts_with(tail); })) {
            media_prefix = tail;
            t.resize(start);
        }
    }
    return t;
}
void Output::publish_text(S t) {
    if (t.empty()) {
        return;
    }
    if (r.chat) {
        chunk({{"content", t}});
    } else {
        if (text.empty()) {
            items.emplace_back(O{
                {"id", mid}, {"type", "message"}, {"role", "assistant"}, {"status", "in_progress"}, {"content", A{}}});
            event("output_item.added", {{"output_index", 0}, {"item", items[0]}});
            O part{{"type", "output_text"}, {"text", ""}, {"annotations", A{}}};
            items[0].at("content") = A{part};
            event("content_part.added", {{"item_id", mid}, {"output_index", 0}, {"content_index", 0}, {"part", part}});
        }
        event("output_text.delta",
              {{"item_id", mid}, {"output_index", 0}, {"content_index", 0}, {"delta", t}, {"logprobs", A{}}});
    }
    text += t;
}
void Output::push(S piece) {
    check(started && !terminal, "output not active", 500);
    try {
        auto observe = [&](std::string_view bytes, bool thinking) {
            if (!tokenizer) return;
            if (!bytes.empty()) {
                segment.push(*tokenizer, bytes);
            } else {
                (thinking ? reasoning_minimum : text_minimum) += segment.count();
                segment = {};
            }
        };
        parser.push(piece, [&](S t) { publish_text(confirm_text(std::move(t))); }, observe);
    }
    catch (const engine::cli::OutputParser::Invalid& e) {
        throw Error(e.message, 502, e.code);
    }
}
O Output::finish(int n, bool stopped, int reasoningTokens, O diagnostics, size_t max_calls) {
    check(started && !terminal, "output not active", 500);
    diagnostics["reasoning_tokens"] = reasoningTokens;
    if (reasoningTokens < 0 || reasoningTokens > n) {
        throw Error("Invalid reasoning segment", 502, "invalid_model_output");
    }
    S tail;
    try {
        parser.finish(stopped, [&](S t) { tail += confirm_text(std::move(t)); });
    }
    catch (const engine::cli::OutputParser::Invalid& e) {
        throw Error(e.message, 502, e.code);
    }
    A calls;
    try {
        if (stopped) {
            calls = r.calls(parser.raw, probe);
        }
    }
    catch (const Error& e) {
        // Preserve an interruption from inside validation. Recheck the deadline
        // before classifying a model error detected since the previous probe.
        if (e.status != 400) throw;
        if (probe) probe();
        throw Error("Invalid generated tool call", 502, "invalid_tool_call");
    }
    if (probe) probe();
    require_accounting(calls.size() <= max_calls);
    // EOS disambiguates pending text. Publish it only after terminal validation.
    if (stopped) tail += media_prefix;
    media_prefix.clear();
    publish_text(std::move(tail));
    O usage{{"total_tokens", tokens + n}}, details{{"cached_tokens", cached}};
    if (r.chat) {
        usage["prompt_tokens"] = tokens;
        usage["completion_tokens"] = n;
        usage["completion_tokens_details"] = std::move(diagnostics);
        usage["prompt_tokens_details"] = details;
        O msg{{"role", "assistant"}, {"content", text.empty() && !calls.empty() ? V(nullptr) : V(text)}};
        A tc;
        for (auto& v : calls) {
            if (probe) probe();
            auto& f = v.as_object();
            auto key = f.at("call_id");
            f.erase("call_id");
            O x{{"id", key}, {"type", "function"}, {"function", f}};
            tc.emplace_back(x);
            x["index"] = tc.size() - 1;
            chunk({{"tool_calls", A{x}}});
        }
        if (!tc.empty()) {
            msg["tool_calls"] = tc;
        }
        V reason = !stopped ? "length" : tc.empty() ? "stop" : "tool_calls";
        chunk({}, reason);
        terminal = true;
        if (r.usage) {
            emit(chat({}, usage));
        }
        return chat(A{O{{"index", 0}, {"message", msg}, {"finish_reason", reason}}}, usage, false);
    }
    usage["input_tokens"] = tokens;
    usage["output_tokens"] = n;
    usage["input_tokens_details"] = details;
    usage["output_tokens_details"] = std::move(diagnostics);
    S status = stopped ? "completed" : "incomplete";
    if (!text.empty()) {
        auto& part = items[0].at("content").at(0).as_object();
        part["text"] = text;
        event("output_text.done",
              {{"item_id", mid}, {"output_index", 0}, {"content_index", 0}, {"text", text}, {"logprobs", A{}}});
        event("content_part.done", {{"item_id", mid}, {"output_index", 0}, {"content_index", 0}, {"part", part}});
        items[0].at("status") = status;
        event("output_item.done", {{"output_index", 0}, {"item", items[0]}});
    }
    for (auto& v : calls) {
        if (probe) probe();
        auto i = items.size();
        auto& f = v.as_object();
        auto args = f.at("arguments");
        auto key = uid("fc_");
        f["id"] = key;
        f["arguments"] = "";
        f["status"] = "in_progress";
        f["type"] = "function_call";
        event("output_item.added", {{"output_index", i}, {"item", f}});
        event("function_call_arguments.delta", {{"item_id", key}, {"output_index", i}, {"delta", args}});
        event("function_call_arguments.done",
              {{"item_id", key}, {"output_index", i}, {"arguments", args}, {"name", f.at("name")}});
        f["arguments"] = args;
        f["status"] = "completed";
        event("output_item.done", {{"output_index", i}, {"item", f}});
        items.emplace_back(f);
    }
    auto result = response(status, usage);
    event(status, {{"response", result}});
    terminal = true;
    return result;
}
} // namespace ks
