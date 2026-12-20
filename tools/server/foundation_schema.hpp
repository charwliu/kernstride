#pragma once
#include "kernstride/comparison_fixture.hpp"
#ifdef __APPLE__
#include <CoreFoundation/CoreFoundation.h>
#endif

namespace ks {
inline constexpr std::string_view foundation_projection_prefix = "KernstrideProjection_";
inline constexpr std::string_view foundation_source_description = "Kernstride requires the original inline tool schema";

inline S foundation_schema_digest(std::string_view original) {
    const auto bytes = std::as_bytes(std::span(original.data(), original.size()));
    const auto digest = engine::validation::content_sha256(bytes);
    check(bool(digest), "Cannot identify Foundation schema projection", 500);
    return *digest;
}

// A legacy marker has only the byte-exact digest in the title.
inline std::optional<std::string_view> foundation_source_marker(const engine::json::Value::Object& schema) {
    using Json = engine::json::Value;
    const auto title = schema.find("title");
    const auto description = schema.find("description");
    const auto choices = schema.find("anyOf");
    if (title == schema.end() || description == schema.end() || choices == schema.end()) return std::nullopt;
    const auto* name = std::get_if<S>(&title->second.data);
    const auto* text = std::get_if<S>(&description->second.data);
    const auto* branches = std::get_if<Json::Array>(&choices->second.data);
    constexpr std::string_view suffix = "_source";
    if (!name || !text || !branches || branches->size() != 1 ||
        !name->starts_with(foundation_projection_prefix) || !name->ends_with(suffix) ||
        name->size() != foundation_projection_prefix.size() + 64 + suffix.size()) return std::nullopt;
    auto hex_digest = [](std::string_view value) {
        return value.size() == 64 &&
               std::ranges::all_of(value, [](char c) { return std::string_view("0123456789abcdef").contains(c); });
    };
    const auto identity = std::string_view(*name).substr(foundation_projection_prefix.size(), 64);
    if (!hex_digest(identity)) return std::nullopt;
    if (*text == foundation_source_description) return std::string_view{};
    if (text->starts_with(foundation_source_description) &&
        text->size() > foundation_source_description.size() && (*text)[foundation_source_description.size()] == '\n') {
        auto digest = std::string_view(*text).substr(foundation_source_description.size() + 1);
        if (hex_digest(digest)) return digest;
    }
    return std::nullopt;
}

inline bool foundation_typed_map(const engine::json::Value::Object& schema) {
    const auto type = schema.find("type");
    const auto extra = schema.find("additionalProperties");
    return type != schema.end() && std::get_if<S>(&type->second.data) && type->second.string() == "object" &&
           !schema.contains("properties") && extra != schema.end() &&
           std::holds_alternative<engine::json::Value::Object>(extra->second.data);
}

// Translate the finite local references emitted by GenerationSchema. Values in
// const, enum, default and examples are data and must never be traversed as schemas.
class FoundationSchema {
    using Json = engine::json::Value;
    using Object = Json::Object;
    const Object& root;
    std::string_view definitions_key = "$defs";
    bool sdk_encoded;
    using Path = std::vector<S>;
    using BoundPaths = std::set<Path>;
    using AliasSources = std::map<S, std::map<Path, const Json*>>;
    std::set<S> active;
    std::map<S, Path> inferred_paths;
    size_t expanded = 0;
    size_t bytes_left = 32 * 1024 * 1024;

    void charge(size_t bytes) {
        check(bytes <= bytes_left, "Foundation schema expansion size", 413);
        bytes_left -= bytes;
    }

    static std::optional<S> pointer_key(std::string_view path) {
        if (path.contains('/')) return std::nullopt;
        S key;
        for (size_t i = 0; i < path.size(); ++i) {
            if (path[i] == '~') {
                if (i + 1 == path.size() || (path[i + 1] != '0' && path[i + 1] != '1')) return std::nullopt;
                key += path[++i] == '0' ? '~' : '/';
            } else {
                key += path[i];
            }
        }
        return key;
    }

    static std::optional<S> uri_fragment(std::string_view ref) {
        if (!ref.starts_with('#')) return std::nullopt;
        auto hex = [](char c) {
            if (c >= '0' && c <= '9') return c - '0';
            if (c >= 'A' && c <= 'F') return c - 'A' + 10;
            if (c >= 'a' && c <= 'f') return c - 'a' + 10;
            return -1;
        };
        S result;
        for (size_t i = 1; i < ref.size(); ++i) {
            if (ref[i] != '%') {
                result += ref[i];
                continue;
            }
            if (i + 2 >= ref.size()) return std::nullopt;
            const int high = hex(ref[i + 1]), low = hex(ref[i + 2]);
            if (high < 0 || low < 0) return std::nullopt;
            result += static_cast<char>((high << 4) | low);
            i += 2;
        }
        if (!engine::json::valid_utf8(result)) return std::nullopt;
        return result;
    }

    const Object::value_type& target(std::string_view ref) const {
        constexpr std::string_view literal_prefix = "#/$defs/", pointer_prefix = "/$defs/";
        const bool literal = ref.starts_with(literal_prefix);
        const auto fragment = uri_fragment(ref);
        const bool pointer = fragment && fragment->starts_with(pointer_prefix);
        check(literal || pointer, "Only local Foundation schema definitions are supported");
        const auto defs = root.find(definitions_key);
        check(defs != root.end(), "Missing Foundation schema definitions");
        const auto& object = defs->second.object();
        auto raw = literal ? object.find(ref.substr(literal_prefix.size())) : object.end();
        const auto key = pointer ? pointer_key(std::string_view(*fragment).substr(pointer_prefix.size())) : std::nullopt;
        const auto decoded = key ? object.find(*key) : object.end();
        check(raw == object.end() || decoded == object.end() || raw == decoded ||
                  engine::json::dump(raw->second) == engine::json::dump(decoded->second),
              "Ambiguous Foundation schema definition reference");
        if (raw == object.end()) raw = decoded;
        check(raw != object.end(), "Unknown Foundation schema definition");
        return *raw;
    }

    static bool inferred_name(const S& name, const Path& path) {
        S inferred;
        S unindexed;
        for (size_t i = 0; i < path.size(); ++i) {
            if (i) inferred += '.';
            inferred += path[i];
            // SDK-inferred names for unnamed union branches omit the branch index.
            if (i && path[i - 1] == "anyOf" &&
                std::ranges::all_of(path[i], [](char c) { return c >= '0' && c <= '9'; })) continue;
            if (!unindexed.empty()) unindexed += '.';
            unindexed += path[i];
        }
        return inferred == name || unindexed == name;
    }

    void check_origin(const S& name, const Path& path) {
        if (!inferred_name(name, path)) return;
        const auto [it, inserted] = inferred_paths.emplace(name, path);
        check(inserted || it->second == path, "Colliding Foundation schema paths require an inline tool schema");
    }

    static void normalize_assertions(Object& schema) {
        auto normalize_child = [](Json& value) {
            normalize_assertions(std::get<Object>(value.data));
        };
        if (auto properties = schema.find("properties"); properties != schema.end()) {
            for (auto& [name, child] : std::get<Object>(properties->second.data)) normalize_child(child);
        }
        for (const auto* key : {"items", "additionalProperties"}) {
            if (auto child = schema.find(key); child != schema.end() && std::holds_alternative<Object>(child->second.data)) {
                normalize_child(child->second);
            }
        }
        if (auto branches = schema.find("anyOf"); branches != schema.end()) {
            for (auto& branch : std::get<Json::Array>(branches->second.data)) normalize_child(branch);
        }
        auto sort_strings = [&](const char* key) {
            const auto entry = schema.find(key);
            if (entry == schema.end()) return;
            auto* values = std::get_if<Json::Array>(&entry->second.data);
            if (values && std::ranges::all_of(*values, [](const Json& value) {
                    return std::holds_alternative<S>(value.data);
                })) {
                std::ranges::sort(*values, {}, [](const Json& value) -> const S& { return value.string(); });
            }
        };
        sort_strings("required");
        sort_strings("type");
        sort_strings("enum");
        if (auto type = schema.find("type"); type != schema.end()) {
            if (const auto* types = std::get_if<Json::Array>(&type->second.data); types && types->size() == 1) {
                auto only = types->front();
                type->second = std::move(only);
            }
            // The SDK may omit the string type when a literal already implies it.
            const auto literal = schema.find("const"), enumeration = schema.find("enum");
            const auto* values = enumeration == schema.end() ? nullptr : std::get_if<Json::Array>(&enumeration->second.data);
            if (const auto* name = std::get_if<S>(&type->second.data); name && *name == "string" &&
                ((literal != schema.end() && std::holds_alternative<S>(literal->second.data)) ||
                 (values && !values->empty() && std::ranges::all_of(*values, [](const Json& value) {
                     return std::holds_alternative<S>(value.data);
                 })))) {
                schema.erase(type);
            }
        }
        if (auto names = schema.find("required"); names != schema.end()) {
            if (const auto* fields = std::get_if<Json::Array>(&names->second.data); fields && fields->empty()) {
                schema.erase(names);
            }
        }
        if (auto properties = schema.find("properties"); properties != schema.end() && properties->second.object().empty()) {
            schema.erase(properties);
        }
        if (auto extra = schema.find("additionalProperties"); extra != schema.end()) {
            const auto* allowed = std::get_if<bool>(&extra->second.data);
            if (allowed && *allowed) schema.erase(extra);
        }
    }

    static bool nonassertion(std::string_view key) {
        return key == "title" || key == "description" || key == "default" || key == "examples" || key == "x-order";
    }

    Json expand(const Json& node, size_t depth, Path& path, const BoundPaths* bound = nullptr, bool mask_here = true) {
        check(depth <= 64 && ++expanded <= 16384, "Foundation schema expansion limit");
        Object output;
        if (bound && mask_here && bound->contains(path)) return Json(std::move(output));
        const auto& source = node.object();
        // Inspect each schema node before a reference sibling can replace its metadata.
        // Literal data such as enum and const never goes through this traversal.
        check(!sdk_encoded || !foundation_source_marker(source),
              "Foundation tool projection requires the original inline schema");
        if (auto ref = source.find("$ref"); ref != source.end()) {
            const auto& [name, definition] = target(ref->second.string());
            if (!bound) check_origin(name, path);
            check(active.insert(name).second, "Recursive Foundation schema definition");
            auto resolved = expand(definition, depth + 1, path, bound);
            output = std::move(std::get<Object>(resolved.data));
            active.erase(name);
        }
        for (const auto& [key, input] : source) {
            if (key == "$ref" || key == "x-order" || (depth == 0 && key == definitions_key)) continue;
            if (bound && nonassertion(key)) continue;
            charge(key.size() + 4);
            Json value;
            if (key == "properties") {
                Object fields;
                path.push_back(key);
                for (const auto& [name, schema] : input.object()) {
                    charge(name.size() + 4);
                    path.push_back(name);
                    fields.emplace(name, expand(schema, depth + 1, path, bound));
                    path.pop_back();
                }
                path.pop_back();
                value = Json(std::move(fields));
            } else if (key == "items" || (key == "additionalProperties" && std::holds_alternative<Object>(input.data))) {
                path.push_back(key);
                value = expand(input, depth + 1, path, bound);
                path.pop_back();
            } else if (key == "anyOf") {
                Json::Array branches;
                path.push_back(key);
                for (const auto& branch : input.array()) {
                    path.push_back(std::to_string(branches.size()));
                    branches.push_back(expand(branch, depth + 1, path, bound));
                    path.pop_back();
                }
                path.pop_back();
                value = Json(std::move(branches));
            } else {
                charge(engine::json::dump(input).size());
                value = input;
            }
            const auto prior = output.find(key);
            check(prior == output.end() || key == "title" || key == "description" ||
                      engine::json::dump(prior->second) == engine::json::dump(value),
                  "Conflicting Foundation schema reference constraints");
            output.insert_or_assign(key, std::move(value));
        }
        return Json(std::move(output));
    }

    bool root_uses_field(const Object& schema, std::string_view field, Path& path, size_t depth, size_t& visited) {
        check(depth <= 64 && ++visited <= 16384, "Foundation schema expansion limit");
        if (const auto fields = schema.find("properties"); fields != schema.end() &&
            fields->second.object().contains(field)) return true;
        if (const auto required = schema.find("required"); required != schema.end() &&
            std::ranges::any_of(required->second.array(), [&](const Json& name) { return name.string() == field; })) {
            return true;
        }
        const auto literal_uses_field = [&](const Json& literal) {
            const auto* fields = std::get_if<Object>(&literal.data);
            return fields && fields->contains(field);
        };
        if (const auto literal = schema.find("const"); literal != schema.end() && literal_uses_field(literal->second)) {
            return true;
        }
        if (const auto enumeration = schema.find("enum"); enumeration != schema.end()) {
            const auto* values = std::get_if<Json::Array>(&enumeration->second.data);
            if (values && std::ranges::any_of(*values, literal_uses_field)) return true;
        }
        if (const auto ref = schema.find("$ref"); ref != schema.end()) {
            const auto& [name, definition] = target(ref->second.string());
            check_origin(name, path);
            check(active.insert(name).second, "Recursive Foundation schema definition");
            const bool reserved = root_uses_field(definition.object(), field, path, depth + 1, visited);
            active.erase(name);
            if (reserved) return true;
        }
        const auto alternatives = schema.find("anyOf");
        if (alternatives == schema.end()) return false;
        path.push_back("anyOf");
        size_t index = 0;
        bool reserved = false;
        for (const auto& branch : alternatives->second.array()) {
            path.push_back(std::to_string(index++));
            reserved = root_uses_field(branch.object(), field, path, depth + 1, visited);
            path.pop_back();
            if (reserved) break;
        }
        path.pop_back();
        return reserved;
    }

    static constexpr auto source_mismatch = "Original inline schema does not match Foundation projection";

    static bool same_assertions(Json a, Json b) {
        normalize_assertions(std::get<Object>(a.data));
        normalize_assertions(std::get<Object>(b.data));
        return same_json_value(a, b);
    }

    void check_bound_siblings(const Object& node, const Json& original, Path& path,
                              const BoundPaths& bound, bool marker, size_t depth) {
        Object siblings;
        for (const auto& [key, value] : node) {
            if (key == "$ref" || nonassertion(key) || (path.empty() && key == definitions_key) ||
                (marker && key == "anyOf")) continue;
            charge(key.size() + engine::json::dump(value).size());
            siblings.emplace(key, value);
        }
        if (siblings.empty()) return;
        auto assertions = expand(Json(std::move(siblings)), depth, path, &bound, false);
        auto source = FoundationSchema(original, false).expand(original, depth, path, &bound, false);
        auto combined = source.object();
        for (auto& [key, value] : std::get<Object>(assertions.data)) {
            combined.insert_or_assign(key, std::move(value));
        }
        check(same_assertions(std::move(source), Json(std::move(combined))), source_mismatch);
    }

    // Match schema positions before flattening references or synthetic one-branch unions.
    void check_source(const Object& node, const Json* original, std::string_view original_bytes,
                      Path& path, BoundPaths& bound, AliasSources& aliases, size_t depth) {
        check(depth <= 64 && ++expanded <= 16384, "Foundation schema expansion limit");
        const auto marker = foundation_source_marker(node);
        if (marker) {
            check(original && std::holds_alternative<Object>(original->data), source_mismatch);
            const auto identity = std::string_view(node.at("title").string()).substr(foundation_projection_prefix.size(), 64);
            if (path.empty()) {
                check(identity == foundation_schema_digest(original_bytes), source_mismatch);
            } else {
                auto canonical = engine::json::dump(*original);
                charge(canonical.size());
                const auto digest = foundation_schema_digest(canonical);
                if (marker->empty()) {
                    check(identity == digest, "Rebuild the nested Foundation projection from its original inline schema");
                } else {
                    check(*marker == digest, source_mismatch);
                }
            }
            bound.insert(path);
        }
        if (const auto ref = node.find("$ref"); ref != node.end()) {
            const auto& [name, definition] = target(ref->second.string());
            check(active.insert(name).second, "Recursive Foundation schema definition");
            check_source(definition.object(), original, original_bytes, path, bound, aliases, depth + 1);
            active.erase(name);
            if (original && std::holds_alternative<Object>(original->data) && !bound.contains(path) &&
                !definition.object().contains("$ref") &&
                std::ranges::all_of(node, [](const auto& field) {
                    return field.first == "$ref" || nonassertion(field.first);
                })) {
                const auto* title = original->find("title");
                const auto* explicit_name = title ? std::get_if<S>(&title->data) : nullptr;
                if (inferred_name(name, path) || (explicit_name && *explicit_name == name)) {
                    aliases[name].emplace(path, original);
                }
            }
        }
        auto field = [](const Json* owner, std::string_view key) -> const Json* {
            return owner && std::holds_alternative<Object>(owner->data) ? owner->find(key) : nullptr;
        };
        auto verify = [&](S key, const Json& child, const Json* source) {
            path.push_back(std::move(key));
            check_source(child.object(), source, original_bytes, path, bound, aliases, depth + 1);
            path.pop_back();
        };
        if (const auto properties = node.find("properties"); properties != node.end()) {
            const auto* originals = field(original, "properties");
            path.emplace_back("properties");
            for (const auto& [name, schema] : properties->second.object()) verify(name, schema, field(originals, name));
            path.pop_back();
        }
        for (const auto* key : {"items", "additionalProperties"}) {
            if (const auto child = node.find(key); child != node.end() && std::holds_alternative<Object>(child->second.data)) {
                verify(key, child->second, field(original, key));
            }
        }
        if (const auto alternatives = node.find("anyOf"); !marker && alternatives != node.end()) {
            const auto* source = field(original, "anyOf");
            const auto* originals = source ? std::get_if<Json::Array>(&source->data) : nullptr;
            const auto& branches = alternatives->second.array();
            path.emplace_back("anyOf");
            for (size_t i = 0; i < branches.size(); ++i) {
                verify(std::to_string(i), branches[i], originals && i < originals->size() ? &(*originals)[i] : nullptr);
            }
            path.pop_back();
        }
        if (bound.contains(path)) check_bound_siblings(node, *original, path, bound, bool(marker), depth);
    }

    // Older SDK declarations can merge independently named nodes into one definition.
    // Preserve source recovery only at the collapsed aliases, and require the SDK's
    // surviving definition to correspond to one of the supplied source nodes.
    void bind_colliding_aliases(const AliasSources& aliases, BoundPaths& bound) {
        for (const auto& [name, locations] : aliases) {
            if (locations.size() < 2) continue;
            const auto& definition = root.find(definitions_key)->second.at(name);
            auto matches_sdk = [&](const auto& location) {
                auto path = location.first;
                auto expanded_sdk = expand(definition, 1, path, &bound);
                auto source = FoundationSchema(*location.second, false).expand(*location.second, 1, path, &bound);
                return same_assertions(std::move(expanded_sdk), std::move(source));
            };
            check(std::ranges::any_of(locations, matches_sdk), source_mismatch);
            for (const auto& [path, original] : locations) bound.insert(path);
        }
    }

public:
    FoundationSchema(const Json& schema, bool sdk) : root(schema.object()), sdk_encoded(sdk) {
        // GenerationSchema encodes definitions under a different key for a root typed map.
        if (sdk && foundation_typed_map(root) && root.contains("definitions")) {
            check(!root.contains("$defs"), "Conflicting Foundation schema definition tables");
            definitions_key = "definitions";
        }
    }

    void check_tool_field(const Json& schema, std::string_view host_key) {
        size_t visited = 0;
        Path path;
        check(!root_uses_field(schema.object(), host_key, path, 0, visited), "Tool schema collision");
    }

    void check_original_source(const Json& projection, const Json& source, std::string_view original_bytes) {
        Path path;
        BoundPaths bound;
        AliasSources aliases;
        check_source(root, &source, original_bytes, path, bound, aliases, 0);
        if (bound.contains(Path{})) return;
        bind_colliding_aliases(aliases, bound);
        auto expected = FoundationSchema(projection, true).expand(projection, 0, path, &bound);
        auto supplied = FoundationSchema(source, false).expand(source, 0, path, &bound);
        auto& sdk_shape = std::get<Object>(expected.data);
        if (sdk_shape.contains("anyOf")) sdk_shape.try_emplace("type", Json(S("object")));
        check(same_assertions(std::move(expected), std::move(supplied)), source_mismatch);
    }

    Json inline_schema(const Json& schema, const char* host_key) {
        Path path;
        auto value = expand(schema, 0, path);
        auto& object = std::get<Object>(value.data);
        // The SDK union encoding omits the object type required on tool parameters.
        if (sdk_encoded && object.contains("anyOf")) object.try_emplace("type", Json(S("object")));
        // The ledger attaches its credential to the delivered arguments, after
        // native validation. SDK and original declarations contain business fields.
        if (host_key) check_tool_field(value, host_key);
        return value;
    }
};


inline engine::json::Value foundation_value_shape(const engine::json::Value& value);

inline engine::json::Value foundation_shapes(const engine::json::Value::Array& values) {
    using Json = engine::json::Value;
    Json::Array alternatives;
    std::set<S> seen;
    for (const auto& value : values) {
        auto shape = foundation_value_shape(value);
        if (seen.insert(engine::json::dump(shape)).second) alternatives.push_back(std::move(shape));
    }
    if (alternatives.empty()) return Json(Json::Object{{"type", Json(S("null"))}});
    if (alternatives.size() == 1) return std::move(alternatives.front());
    return Json(Json::Object{{"anyOf", Json(std::move(alternatives))}});
}

inline engine::json::Value foundation_value_shape(const engine::json::Value& value) {
    using Json = engine::json::Value;
    if (const auto* object = std::get_if<Json::Object>(&value.data)) {
        Json::Object properties;
        Json::Array required;
        for (const auto& [name, child] : *object) {
            properties.emplace(name, foundation_value_shape(child));
            required.emplace_back(name);
        }
        return Json(Json::Object{{"type", Json(S("object"))}, {"properties", Json(std::move(properties))},
                                 {"required", Json(std::move(required))}, {"additionalProperties", Json(false)}});
    }
    if (const auto* array = std::get_if<Json::Array>(&value.data)) {
        return Json(Json::Object{{"type", Json(S("array"))}, {"items", foundation_shapes(*array)}});
    }
    const S type = std::holds_alternative<bool>(value.data) ? "boolean" :
                   std::holds_alternative<engine::json::Number>(value.data) ? "number" :
                   std::holds_alternative<S>(value.data) ? "string" : "null";
    return Json(Json::Object{{"type", Json(type)}});
}

inline bool foundation_bound_supported(const engine::json::Number& number, bool integer_schema) {
    using Json = engine::json::Value;
    const auto begin = number.text.data(), end = begin + number.text.size();
    if (integer_schema) {
        int64_t integer;
        const auto parsed = std::from_chars(begin, end, integer);
        return parsed.ec == std::errc{} && parsed.ptr == end;
    }
    double decimal;
    const auto parsed = std::from_chars(begin, end, decimal);
    if (parsed.ec != std::errc{} || parsed.ptr != end || !std::isfinite(decimal) ||
        decimal <= -0x1p63 || decimal >= 0x1p63) return false;
    // Foundation reads "number" bounds through Double even for integer
    // spellings. Compare decimal values with the same rules as native replay.
    return same_json_value(Json(number), Json(engine::json::Number{serialize(V(decimal))}));
}

inline bool foundation_length_supported(const engine::json::Value& value) {
    const auto* number = std::get_if<engine::json::Number>(&value.data);
    if (!number) return false;
    const auto begin = number->text.data(), end = begin + number->text.size();
    int64_t length;
    const auto parsed = std::from_chars(begin, end, length);
    return parsed.ec == std::errc{} && parsed.ptr == end && length >= 0;
}

inline void project_foundation_types(engine::json::Value::Object& schema) {
    using Json = engine::json::Value;
    auto type = schema.find("type");
    const auto& kinds = type->second.array();
    check(!kinds.empty(), "Empty Foundation schema type list");
    Json::Array branches;
    std::set<S> seen;
    for (const auto& kind : kinds) {
        const auto& name = kind.string();
        check(name == "null" || name == "boolean" || name == "string" || name == "number" ||
              name == "integer" || name == "object" || name == "array", "Invalid Foundation schema type");
        check(seen.insert(name).second, "Duplicate Foundation schema type");
        Json::Object branch{{"type", kind}};
        auto copy = [&](std::initializer_list<std::string_view> keys) {
            for (auto key : keys) {
                if (auto field = schema.find(key); field != schema.end()) branch.emplace(field->first, field->second);
            }
        };
        if (name == "object") copy({"properties", "required", "additionalProperties"});
        if (name == "array") copy({"items", "minItems", "maxItems"});
        if (name == "integer" || name == "number") copy({"minimum", "maximum"});
        branches.emplace_back(std::move(branch));
    }
    // An SDK union is only a shape. The original native schema also enforces
    // siblings such as const, enum, and the intersection with any existing anyOf.
    Json::Object projected{{"anyOf", Json(std::move(branches))}};
    if (auto description = schema.find("description"); description != schema.end()) {
        projected.emplace(description->first, description->second);
    }
    schema = std::move(projected);
}

// The SDK selects a single union or string-literal shape and does not
// intersect it with sibling assertions. Keep those assertions in the native copy.
inline void project_foundation_siblings(engine::json::Value::Object& object, bool& needs_inline) {
    const auto literal = object.find("const");
    const bool string_literal = literal != object.end() && std::holds_alternative<S>(literal->second.data);
    const bool alternatives = object.contains("anyOf");
    if (!alternatives && !string_literal) return;
    const std::string_view selected = alternatives ? "anyOf" : "const";
    for (auto field = object.begin(); field != object.end();) {
        const auto& key = field->first;
        if (key == selected || key == "title" || key == "description" || key == "default" ||
            key == "examples" || key == "x-order") {
            ++field;
            continue;
        }
        // A string literal already implies this particular type.
        const auto* name = key == "type" ? std::get_if<S>(&field->second.data) : nullptr;
        if (alternatives || !name || *name != "string") needs_inline = true;
        field = object.erase(field);
    }
}

#ifdef __APPLE__
inline S foundation_property_identity(const S& name) {
    if (std::ranges::all_of(name, [](unsigned char byte) { return byte < 128; })) return name;
    const auto source = CFStringCreateWithBytes(nullptr, reinterpret_cast<const UInt8*>(name.data()),
                                                name.size(), kCFStringEncodingUTF8, false);
    check(source, "Invalid Foundation property name");
    const auto normalized = CFStringCreateMutableCopy(nullptr, 0, source);
    CFRelease(source);
    check(normalized, "Cannot normalize Foundation property name");
    CFStringNormalize(normalized, kCFStringNormalizationFormC);
    const auto count = CFStringGetLength(normalized);
    S result(CFStringGetMaximumSizeForEncoding(count, kCFStringEncodingUTF8), '\0');
    CFIndex written = 0;
    const auto read = CFStringGetBytes(normalized, CFRangeMake(0, count), kCFStringEncodingUTF8, 0, false,
                                       reinterpret_cast<UInt8*>(result.data()), result.size(), &written);
    CFRelease(normalized);
    check(read == count, "Cannot normalize Foundation property name");
    result.resize(written);
    return result;
}
#endif

// Keep only SDK-representable constraints in the Foundation copy. The native
// declaration remains authoritative for enums, literals and numeric bounds.
inline void project_foundation_schema(engine::json::Value& value, const S& prefix, size_t& serial, bool& needs_inline) {
    using Json = engine::json::Value;
    auto* object = std::get_if<Json::Object>(&value.data);
    check(bool(object), "Expected an inline Foundation tool schema");
    check(!object->contains("$ref") && !object->contains("$defs"), "Use an inline schema to construct Foundation tools");
    if (auto type = object->find("type"); type != object->end() && std::holds_alternative<Json::Array>(type->second.data)) {
        project_foundation_types(*object);
        needs_inline = true;
    }
    project_foundation_siblings(*object, needs_inline);
    Json::Array finite;
    if (auto literal = object->find("const"); literal != object->end() && !std::holds_alternative<S>(literal->second.data)) {
        finite.push_back(literal->second);
        object->erase(literal);
        needs_inline = true;
    }
    if (auto enumerated = object->find("enum"); enumerated != object->end()) {
        const auto& domain = enumerated->second.array();
        check(!domain.empty(), "Empty Foundation enum");
        const auto type = object->find("type");
        const auto* name = type == object->end() ? nullptr : std::get_if<S>(&type->second.data);
        const bool sdk_string = (type == object->end() || (name && *name == "string")) &&
                                !object->contains("const") && !object->contains("anyOf") &&
                                std::ranges::all_of(domain, [](const Json& candidate) {
                                    return std::holds_alternative<S>(candidate.data);
                                });
        if (!sdk_string) {
            if (finite.empty()) finite = domain;
            object->erase(enumerated);
            needs_inline = true;
        } else if (!object->contains("type") && !object->contains("const") && !object->contains("anyOf")) {
            object->emplace("type", Json(S("string")));
        }
    }
    if (!finite.empty()) {
        auto inferred = foundation_shapes(finite);
        auto& shape = std::get<Json::Object>(inferred.data);
        if (!object->contains("type") && !object->contains("anyOf") && !object->contains("const")) {
            for (auto& [key, child] : shape) object->try_emplace(key, std::move(child));
        } else if (auto type = object->find("type"); type != object->end() &&
                   std::get_if<S>(&type->second.data) && type->second.string() == "array" &&
                   !object->contains("items")) {
            Json::Array elements;
            for (auto& entry : finite) {
                if (auto* array = std::get_if<Json::Array>(&entry.data)) {
                    for (auto& child : *array) elements.push_back(std::move(child));
                }
            }
            object->emplace("items", foundation_shapes(elements));
        } else if (type != object->end() && std::get_if<S>(&type->second.data) &&
                   type->second.string() == "object" && !object->contains("properties")) {
            // Foundation closes object types without a property declaration.
            // Use the literal object shapes for its copy instead.
            object->erase(type);
            for (auto& [key, child] : shape) object->try_emplace(key, std::move(child));
        }
    }
    if (!object->contains("type") && !object->contains("anyOf") && !object->contains("const")) {
        // Native assertions apply by actual value kind. Keep each kind and
        // project the assertions that apply to it into the corresponding branch.
        Json::Array kinds;
        for (std::string_view name : {"array", "string", "number", "boolean", "null", "object"}) {
            kinds.emplace_back(S(name));
        }
        object->emplace("type", Json(std::move(kinds)));
        project_foundation_types(*object);
        needs_inline = true;
    }
    const auto declared_type = object->find("type");
    const auto* declared_name = declared_type == object->end() ? nullptr : std::get_if<S>(&declared_type->second.data);
    const bool integer_schema = declared_name && *declared_name == "integer";
    for (auto key : {"minimum", "maximum"}) {
        if (auto bound = object->find(key); bound != object->end()) {
            const auto* number = std::get_if<engine::json::Number>(&bound->second.data);
            if (number && !foundation_bound_supported(*number, integer_schema)) {
                object->erase(bound);
                needs_inline = true;
            }
        }
    }

    for (auto key : {"minItems", "maxItems"}) {
        if (auto bound = object->find(key); bound != object->end() && !foundation_length_supported(bound->second)) {
            // The SDK uses a signed length and may coerce decimal spellings
            // to integers. Only native validation can see the original literal.
            object->erase(bound);
            needs_inline = true;
        }
    }

    const auto* name = declared_name;
#ifdef __APPLE__
    if (auto fields = object->find("properties"); fields != object->end()) {
        // Swift's String keys use canonical equivalence. Pick a stable SDK
        // representative and require the byte-exact source for native use.
        auto& properties = std::get<Json::Object>(fields->second.data);
        std::set<S> names;
        for (auto field = properties.begin(); field != properties.end();) {
            if (names.insert(foundation_property_identity(field->first)).second) {
                ++field;
            } else {
                field = properties.erase(field);
                needs_inline = true;
            }
        }
    }
#endif
    const bool is_object = name && *name == "object";
    if (is_object) {
        const auto extra = object->find("additionalProperties");
        const auto* flag = extra == object->end() ? nullptr : std::get_if<bool>(&extra->second.data);
        const auto* rule = extra == object->end() ? nullptr : std::get_if<Json::Object>(&extra->second.data);
        if (extra == object->end() || (flag && *flag)) {
            // The SDK encodes an open object as closed. The narrower SDK shape
            // is suitable only when native validation still sees the source.
            object->insert_or_assign("additionalProperties", Json(false));
            needs_inline = true;
        } else if (rule) {
            auto fields = object->find("properties");
            const auto* named = fields == object->end() ? nullptr : std::get_if<Json::Object>(&fields->second.data);
            if (named && !named->empty()) {
                // GenerationSchema can represent named fields or a typed map,
                // but not both at this level. Keep the named fields in its copy.
                object->insert_or_assign("additionalProperties", Json(false));
                needs_inline = true;
            } else if (named) {
                // An empty properties map must not select the SDK's named-field decoder.
                object->erase(fields);
            }
        }
        if (auto required = object->find("required"); required != object->end()) {
            const auto fields = object->find("properties");
            const auto* properties = fields == object->end() ? nullptr : std::get_if<Json::Object>(&fields->second.data);
            auto* names = std::get_if<Json::Array>(&required->second.data);
            check(bool(names), "Invalid inline schema required fields");
            const auto count = names->size();
            std::erase_if(*names, [&](const Json& field) { return !properties || !properties->contains(field.string()); });
            needs_inline |= count != names->size();
        }
    } else if (name && *name == "array") {
        if (!object->contains("items")) {
            // GenerationSchema needs an item shape even for an unrestricted array.
            object->insert_or_assign("items", Json(Json::Object{{"type", Json(S("null"))}}));
            needs_inline = true;
        }
    }
    if (name && *name == "string" && !object->contains("enum") &&
        !object->contains("const") && !object->contains("anyOf")) {
        // Foundation interprets a named string type as an enum.
        object->erase("title");
    } else if (is_object || object->contains("properties") || object->contains("anyOf") || object->contains("title")) {
        object->insert_or_assign("title", Json(prefix + "_" + std::to_string(++serial)));
    }
    if (auto fields = object->find("properties"); fields != object->end()) {
        auto* properties = std::get_if<Json::Object>(&fields->second.data);
        check(bool(properties), "Invalid inline schema properties");
        for (auto& [name, field] : *properties) project_foundation_schema(field, prefix, serial, needs_inline);
    }
    for (auto key : {"items", "additionalProperties"}) {
        if (auto child = object->find(key); child != object->end() &&
            std::holds_alternative<Json::Object>(child->second.data)) {
            project_foundation_schema(child->second, prefix, serial, needs_inline);
        }
    }
    if (auto alternatives = object->find("anyOf"); alternatives != object->end()) {
        auto* branches = std::get_if<Json::Array>(&alternatives->second.data);
        check(bool(branches), "Invalid inline schema alternatives");
        for (auto& branch : *branches) project_foundation_schema(branch, prefix, serial, needs_inline);
    }
}

} // namespace ks
