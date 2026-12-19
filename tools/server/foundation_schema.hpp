#pragma once

namespace ks {
// Translate the finite local references emitted by GenerationSchema. Values in
// const, enum, default and examples are data and must never be traversed as schemas.
class FoundationSchema {
    using Json = engine::json::Value;
    using Object = Json::Object;
    const Object& root;
    std::set<std::string> active;
    size_t expanded = 0;
    size_t bytes_left = 32 * 1024 * 1024;

    void charge(size_t bytes) {
        check(bytes <= bytes_left, "Foundation schema expansion size", 413);
        bytes_left -= bytes;
    }

    static S pointer_key(std::string_view path) {
        S key;
        for (size_t i = 0; i < path.size(); ++i) {
            if (path[i] == '~') {
                check(i + 1 < path.size() && (path[i + 1] == '0' || path[i + 1] == '1'), "Invalid schema pointer");
                key += path[++i] == '0' ? '~' : '/';
            } else {
                key += path[i];
            }
        }
        return key;
    }

    const Json& target(std::string_view ref) const {
        constexpr std::string_view prefix = "#/$defs/";
        check(ref.starts_with(prefix), "Only local Foundation schema definitions are supported");
        ref.remove_prefix(prefix.size());
        check(!ref.contains('/'), "Invalid Foundation schema definition pointer");
        const auto defs = root.find("$defs");
        check(defs != root.end(), "Missing Foundation schema definitions");
        const auto& object = defs->second.object();
        const auto item = object.find(pointer_key(ref));
        check(item != object.end(), "Unknown Foundation schema definition");
        return item->second;
    }

    Json expand(const Json& node, size_t depth) {
        check(depth <= 64 && ++expanded <= 16384, "Foundation schema expansion limit");
        Object output;
        const auto& source = node.object();
        if (auto ref = source.find("$ref"); ref != source.end()) {
            const auto& name = ref->second.string();
            check(active.insert(name).second, "Recursive Foundation schema definition");
            auto resolved = expand(target(name), depth + 1);
            output = std::move(std::get<Object>(resolved.data));
            active.erase(name);
        }
        for (const auto& [key, input] : source) {
            if (key == "$ref" || key == "x-order" || (depth == 0 && key == "$defs")) continue;
            charge(key.size() + 4);
            Json value;
            if (key == "properties") {
                Object fields;
                for (const auto& [name, schema] : input.object()) {
                    charge(name.size() + 4);
                    fields.emplace(name, expand(schema, depth + 1));
                }
                value = Json(std::move(fields));
            } else if (key == "items" || (key == "additionalProperties" && std::holds_alternative<Object>(input.data))) {
                value = expand(input, depth + 1);
            } else if (key == "anyOf") {
                Json::Array branches;
                for (const auto& branch : input.array()) branches.push_back(expand(branch, depth + 1));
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
        auto value = expand(schema, 0);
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
} // namespace ks
