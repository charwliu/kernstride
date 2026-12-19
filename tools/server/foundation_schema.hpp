#pragma once

namespace ks {
// Translate the finite local references emitted by GenerationSchema. Values in
// const, enum, default and examples are data and must never be traversed as schemas.
class FoundationSchema {
    using Json = engine::json::Value;
    using Object = Json::Object;
    const Object& root;
    using Path = std::vector<S>;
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

    const Object::value_type& target(std::string_view ref) const {
        constexpr std::string_view prefix = "#/$defs/";
        check(ref.starts_with(prefix), "Only local Foundation schema definitions are supported");
        ref.remove_prefix(prefix.size());
        const auto defs = root.find("$defs");
        check(defs != root.end(), "Missing Foundation schema definitions");
        const auto& object = defs->second.object();
        auto raw = object.find(ref);
        const auto key = pointer_key(ref);
        const auto decoded = key ? object.find(*key) : object.end();
        check(raw == object.end() || decoded == object.end() || raw == decoded ||
                  engine::json::dump(raw->second) == engine::json::dump(decoded->second),
              "Ambiguous Foundation schema definition reference");
        if (raw == object.end()) raw = decoded;
        check(raw != object.end(), "Unknown Foundation schema definition");
        return *raw;
    }

    void check_origin(const S& name, const Path& path) {
        S inferred;
        bool first = true;
        for (const auto& segment : path) {
            if (!first) inferred += '.';
            first = false;
            inferred += segment;
        }
        if (inferred != name) return;
        const auto [it, inserted] = inferred_paths.emplace(name, path);
        check(inserted || it->second == path, "Colliding Foundation schema paths require an inline tool schema");
    }

    Json expand(const Json& node, size_t depth, Path& path) {
        check(depth <= 64 && ++expanded <= 16384, "Foundation schema expansion limit");
        Object output;
        const auto& source = node.object();
        if (auto ref = source.find("$ref"); ref != source.end()) {
            const auto& [name, definition] = target(ref->second.string());
            check_origin(name, path);
            check(active.insert(name).second, "Recursive Foundation schema definition");
            auto resolved = expand(definition, depth + 1, path);
            output = std::move(std::get<Object>(resolved.data));
            active.erase(name);
        }
        for (const auto& [key, input] : source) {
            if (key == "$ref" || key == "x-order" || (depth == 0 && key == "$defs")) continue;
            charge(key.size() + 4);
            Json value;
            if (key == "properties") {
                Object fields;
                path.push_back(key);
                for (const auto& [name, schema] : input.object()) {
                    charge(name.size() + 4);
                    path.push_back(name);
                    fields.emplace(name, expand(schema, depth + 1, path));
                    path.pop_back();
                }
                path.pop_back();
                value = Json(std::move(fields));
            } else if (key == "items" || (key == "additionalProperties" && std::holds_alternative<Object>(input.data))) {
                path.push_back(key);
                value = expand(input, depth + 1, path);
                path.pop_back();
            } else if (key == "anyOf") {
                Json::Array branches;
                path.push_back(key);
                for (const auto& branch : input.array()) {
                    path.push_back(std::to_string(branches.size()));
                    branches.push_back(expand(branch, depth + 1, path));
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

public:
    explicit FoundationSchema(const Json& schema) : root(schema.object()) {}

    Json inline_schema(const Json& schema, std::string_view host_key) {
        Path path;
        auto value = expand(schema, 0, path);
        auto& object = std::get<Object>(value.data);
        if (auto it = object.find("properties"); it != object.end()) {
            std::get<Object>(it->second.data).erase(S(host_key));
        }
        if (auto it = object.find("required"); it != object.end()) {
            auto& fields = std::get<Json::Array>(it->second.data);
            std::erase_if(fields, [&](const Json& name) { return name.string() == host_key; });
        }
        return value;
    }
};
// Give each inline schema a distinct SDK identifier before GenerationSchema
// builds $defs. Keep the original inline schema separately for native validation.
inline void unique_foundation_titles(engine::json::Value& value, size_t& serial) {
    using Json = engine::json::Value;
    auto* object = std::get_if<Json::Object>(&value.data);
    check(bool(object), "Expected an inline Foundation tool schema");
    check(!object->contains("$ref") && !object->contains("$defs"), "Use an inline schema to construct Foundation tools");
    const auto type = object->find("type");
    const bool is_object = type != object->end() && std::get_if<S>(&type->second.data) &&
                           type->second.string() == "object";
    if (is_object || object->contains("properties") || object->contains("anyOf") || object->contains("title")) {
        object->insert_or_assign("title", Json("KernstrideToolSchema" + std::to_string(++serial)));
    }
    if (auto fields = object->find("properties"); fields != object->end()) {
        auto* properties = std::get_if<Json::Object>(&fields->second.data);
        check(bool(properties), "Invalid inline schema properties");
        for (auto& [name, field] : *properties) unique_foundation_titles(field, serial);
    }
    for (auto key : {"items", "additionalProperties"}) {
        if (auto child = object->find(key); child != object->end() &&
            std::holds_alternative<Json::Object>(child->second.data)) {
            unique_foundation_titles(child->second, serial);
        }
    }
    if (auto alternatives = object->find("anyOf"); alternatives != object->end()) {
        auto* branches = std::get_if<Json::Array>(&alternatives->second.data);
        check(bool(branches), "Invalid inline schema alternatives");
        for (auto& branch : *branches) unique_foundation_titles(branch, serial);
    }
}

} // namespace ks
