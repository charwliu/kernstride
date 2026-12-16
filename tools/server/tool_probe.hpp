#pragma once
#include "native.hpp"

namespace ks {
inline bool accepts_red_probe(const V& result) {
    if (!result.is_object() || get(result.as_object(), "status") != "completed" ||
        !get(result.as_object(), "error").is_null()) {
        return false;
    }
    const auto& output = result.at("output").as_array();
    if (output.size() != 1 || output.front().at("type") != "message" || output.front().at("role") != "assistant" ||
        output.front().at("status") != "completed") {
        return false;
    }
    const auto& parts = output.front().at("content").as_array();
    if (parts.size() != 1 || parts.front().at("type") != "output_text") {
        return false;
    }
    static const std::regex red(R"(red[.!]?)", std::regex::icase);
    return std::regex_match(trim(str(parts.front().at("text"))), red) &&
           result.at("usage").at("input_tokens").to_number<int>() > 64;
}

// Never invoke a host tool. Only the synthetic tool result contains the challenge.
template <class Send>
bool probe_tools(const S& model, int mode, Send send) {
    check(mode >= 0 && mode <= 3, "invalid tool probe");
    const bool parallel = mode == 1;
    const S instruction = parallel
                              ? "Call readTaskStatus twice in parallel, once for task alpha and once for task beta. "
                                "Return both exact status values."
                              : "Call readTaskStatus exactly once for task test. Return the exact status received.";
    A history{O{{"role", "user"}, {"content", instruction}}};
    auto tool = j::parse(
        R"({"type":"function","name":"readTaskStatus","description":"Return the current status of a task","parameters":{"type":"object","properties":{"task":{"type":"string"}},"required":["task"],"additionalProperties":false},"strict":true})");
    O body{{"model", model},
           {"input", history},
           {"tools", A{tool}},
           {"temperature", 0},
           {"max_output_tokens", 256},
           {"parallel_tool_calls", parallel},
           {"tool_choice", "auto"}};
    if (mode == 2) {
        body["tool_choice"] = "required";
    }
    if (mode == 3) {
        auto other = tool;
        other.as_object()["name"] = "readOtherStatus";
        body.at("tools").as_array().emplace_back(other);
        body["tool_choice"] = O{{"type", "function"}, {"name", "readTaskStatus"}};
    }
    auto response = send(body);
    if (response.at("status") != "completed") {
        return false;
    }
    std::set<S> expected = parallel ? std::set<S>{"alpha", "beta"} : std::set<S>{"test"};
    A outputs;
    std::set<S> ids;
    std::vector<S> challenges;
    for (const auto& item : response.at("output").as_array()) {
        if (item.at("type") == "message") {
            continue;
        }
        if (item.at("type") != "function_call" || item.at("name") != "readTaskStatus") {
            return false;
        }
        auto args = j::parse(str(item.at("arguments")));
        auto id = str(item.at("call_id"));
        if (id.empty() || !ids.insert(id).second || args.as_object().size() != 1 ||
            !expected.erase(str(args.at("task")))) {
            return false;
        }
        history.push_back(item);
        challenges.push_back("KS_" + sha(uid("probe_")).substr(0, 8));
        outputs.emplace_back(O{{"type", "function_call_output"}, {"call_id", id}, {"output", challenges.back()}});
    }
    if (!expected.empty()) {
        return false;
    }
    for (const auto& output : outputs) {
        history.push_back(output);
    }
    body["input"] = std::move(history);
    body["tool_choice"] = "none";
    auto resumed = send(body);
    if (resumed.at("status") != "completed") {
        return false;
    }
    S text;
    for (const auto& item : resumed.at("output").as_array()) {
        if (item.at("type") != "message") {
            return false;
        }
        for (const auto& part : item.at("content").as_array()) {
            text += str(part.at("text"));
        }
    }
    for (const auto& value : challenges) {
        if (!text.contains(value)) {
            return false;
        }
    }
    return true;
}
} // namespace ks
