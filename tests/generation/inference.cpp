#include "model_lock.hpp"
#include "response_audit.hpp"
#include "kernstride/inference.hpp"
#include <iostream>
#include <future>
#include <thread>
#include <stdexcept>
using namespace kernstride;
template <class T>
T take(Result<T> r) {
    if (!r) {
        throw std::runtime_error(r.error().message);
    }
    return std::move(*r);
}
int main(int argc, char** argv) try {
    ChatRequest sample;
    sample.input = {Message{Role::user, {std::string("before"), ImageInput{"image", ImageDetail::high},
                       VideoInput{"video", VideoInput::Interval{10,20}, TemporalMode::paired}}},
                    ToolCall{"a", "read", {{"n", engine::json::Value(engine::json::Number{"9007199254740993"})}}},
                    ToolResult{"a", "ok"}};
    sample.tools = {FunctionTool{"read", "lookup", {{"type", engine::json::Value(std::string("object"))}}, false}};
    sample.options.toolChoice = std::string("read");
    sample.options.reasoning = true;
    auto encoded = take(sample.encode());
    if (!encoded.contains("9007199254740993") || !encoded.contains("\"start_us\":10") ||
        !encoded.contains("\"end_us\":20") || !encoded.contains("\"temporal_mode\":\"paired\"") ||
        !encoded.contains("\"detail\":\"high\"") || !encoded.contains("function_call_output") ||
        !encoded.contains("\"effort\":\"medium\"")) return 10;
    {
        using J = engine::json::Value;
        using N = engine::json::Number;
        auto check = [](bool matches, const char* message) {
            if (!matches) throw std::runtime_error(message);
        };
        auto no_arguments = ChatRequest::text("Call ping.");
        no_arguments.tools = {FunctionTool{"ping", "Check availability", {}, true}};
        auto empty = engine::json::parse(take(no_arguments.encode()));
        check(empty && !empty->at("tools").array().front().find("parameters"),
              "Empty typed tool parameters must be omitted");

        // An integer written as a decimal, and an exact fractional literal
        // that would round in binary64, must reach native validation unchanged.
        auto precise = ChatRequest::text("Read x.");
        const auto bound = J(N{"9007199254740993.0"});
        precise.tools = {FunctionTool{"read", "Read", {
            {"type", J(std::string("object"))},
            {"properties", J(Fields{{"x", J(Fields{{"minimum", bound}})}})},
        }, false}};
        precise.input.emplace_back(ToolCall{"a", "read", {
            {"values", J(J::Array{J(N{"0.100000000000000005"}), J(N{"18446744073709551615.0"}), bound})},
        }});
        precise.input.emplace_back(ToolResult{"a", "ok"});
        const auto wire = engine::json::parse(take(precise.encode()));
        check(bool(wire), "Typed chat produced invalid JSON");
        const auto& minimum = wire->at("tools").array().front().at("parameters").at("properties").at("x").at("minimum");
        check(std::get<N>(minimum.data).text == "9007199254740993.0", "Typed tool bound lost its decimal lexeme");
        const auto args = engine::json::parse(wire->at("input").array().at(1).at("arguments").string());
        check(args && engine::json::dump(args->at("values")) ==
              "[0.100000000000000005,18446744073709551615.0,9007199254740993.0]",
              "Typed replay arguments lost numeric precision");
        auto& call = std::get<ToolCall>(precise.input.at(1));
        for (const auto* invalid : {"1,\"extra\":2", "true", "01", "1."}) {
            call.arguments["values"] = J(N{invalid});
            auto malformed = precise.encode();
            check(!malformed && malformed.error().code == 400, "Malformed typed number accepted");
        }
    }
    if (argc == 1) {
        if (Model::open("", "", 0) || ks_begin(nullptr, nullptr) || ks_next(nullptr) || ks_reset(nullptr, nullptr)) {
            return 1;
        }
        return 0;
    }
    if (argc != 4 && argc != 5) {
        return 2;
    }
    if (argc == 5 && std::string_view(argv[4]) != "int8") return 2;
    ks_test::ModelLock model_lock;
    auto kv = argc == 5 ? KVFormat::int8 : KVFormat::bf16;
    auto otherKV = argc == 5 ? KVFormat::bf16 : KVFormat::int8;
    // An existing non-checkpoint must not pin the process to the failed open.
    if (Model::open(argv[1], argv[1], 8192, argv[3], otherKV)) return 11;
    auto model = take(Model::open(argv[1], argv[2], 8192, argv[3], kv));
    auto conflict = Model::open(argv[1], argv[2], 8192, argv[3], otherKV);
    if (conflict || conflict.error().code != 409 ||
        !model.descriptor().json.contains(argc == 5 ? "\"kv_format\":\"int8\"" : "\"kv_format\":\"bf16\"")) return 12;
    if (Runtime::contextLimit(model) != 8192 ||
        model.prepare(ChatRequest::text("x", 8192))) {
        return 3;
    }
    auto p = take(model.prepare(
        ChatRequest::text("请用中文解释什么是前缀复用，字数限制在一百字之内。", 32)));
    auto q = take(model.prepare(ChatRequest::text("other")));
    const auto budget = p.chatResources();
    if (budget.input_tokens != p.countInputTokens() || budget.output_tokens != 32 ||
        budget.context != 8192 || !budget.state_bytes || budget.media_count || budget.media_workspace_bytes ||
        q.chatResources().output_tokens != 4096 || p.mediaResources(0).width || p.mediaFormat(0).channels ||
        p.mediaTimestampUs(0, 0)) return 35;
    // A cold slot becomes visible before the worker finishes warming up.
    using namespace std::chrono_literals;
    auto opening = std::async(std::launch::async, [&] { return Runtime::admit(p, "starting"); });
    while (!Runtime::contextLimit(model, "starting")) {
        if (opening.wait_for(1ms) == std::future_status::ready) return 36;
    }
    if (!Runtime::reset(model, "starting") || Runtime::contextLimit(model, "starting")) return 37;
    auto obsolete = opening.get();
    if (obsolete || obsolete.error().code != 409 || Runtime::contextLimit(model, "starting")) return 38;
    auto dormant = take(model.prepare(ChatRequest::text("cancel before activation")));
    const std::string invalid_id("test\0x", 6);
    if (Runtime::admit(dormant, invalid_id)) return 33;
    auto revoked = take(Runtime::admit(dormant, "test"));
    dormant.cancel();
    // Keep the revoked permit alive across re-admission on the same session.
    auto old = take(Runtime::admit(p, "test"));
    if (take(Runtime::contextLimit(model, "test")) != 8192 || Runtime::contextLimit(model, "missing") ||
        Runtime::contextLimit(model, invalid_id) || Runtime::reset(model, invalid_id)) return 31;
    if (Runtime::begin(dormant, std::move(revoked))) {
        return 11;
    }
    auto pending = take(model.prepare(ChatRequest::text("cancel queued admission")));
    auto queued = std::async(std::launch::async, [&] { return Runtime::admit(pending, "test"); });
    if (queued.wait_for(50ms) != std::future_status::timeout) {
        return 8;
    }
    pending.cancel();
    if (queued.wait_for(1s) != std::future_status::ready) {
        return 9;
    }
    auto aborted = queued.get();
    if (aborted || aborted.error().code != 499) {
        return 10;
    }
    if (Runtime::begin(q, std::move(old)) || !Runtime::reset(model, "test") || Runtime::begin(p, std::move(old))) {
        return 4;
    }
    {
        if (Runtime::contextLimit(model, "test")) return 32;
        auto fresh = take(Runtime::admit(p, "test"));
        old = std::move(fresh); // Destroy the stale ticket while the new lease is live.
        if (Runtime::admit(p, "other") || !Runtime::reset(model, "test")) return 13;
    }
    auto ticket = take(Runtime::admit(q, "other"));
    auto cancelled = take(Runtime::begin(q, std::move(ticket)));
    cancelled.cancel();
    cancelled.cancel();
    // Keep the cancelled generation alive without advancing it. No named
    // session should remain queued behind a reader that has stopped polling.
    auto retry = take(model.prepare(ChatRequest::text("same session", 1)));
    auto waiting = std::async(std::launch::async, [&] { return Runtime::admit(retry, "other"); });
    if (waiting.wait_for(std::chrono::seconds(60)) != std::future_status::ready) {
        retry.cancel();
        return 34;
    }
    { auto replacement = take(waiting.get()); }
    auto error = cancelled.next();
    if (error || error.error().code != 499) {
        return 5;
    }
    auto other = take(model.prepare(
        ChatRequest::text("请用中文解释什么是前缀复用，字数限制在一百字之内。", 32)));
    auto permit = take(Runtime::admit(other)); // anonymous chat
    auto stream = take(Runtime::begin(other, std::move(permit)));
    if (Runtime::begin(other, std::move(permit))) {
        return 6;
    }
    if (audit::read_response(stream, other.countInputTokens()).empty()) return 7;
    auto fresh = take(Runtime::admit(other, "reused"));
    stream.cancel(); // stale generation cannot release the new lease
    if (Runtime::admit(other, "another") || !Runtime::reset(model, "reused")) return 39;
    std::cout << "Prepared input matched generated usage and streamed text\n";
    return 0;
}
catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
