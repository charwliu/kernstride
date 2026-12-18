#include <iostream>
#include "visual_contract.hpp"

using namespace audit;
using namespace std::string_literals;

template <class F>
void reject(F test) {
    try {
        test();
    }
    catch (const std::exception&) {
        return;
    }
    throw std::runtime_error("Invalid stream accepted");
}

void visual_mutations() {
    const std::string hit =
        "audit media_ms=1.000\nworker_first_token_ms 1.500 suffix_prefill_ms=0.000 selection_ms=0.125\n";
    const std::string miss = hit + "audit media_ms=2.500\nvision encoded rows=4\naudit vit_ms=3.000\n";
    require(stage_timings(hit).contains("vit_ms=N/A") && stage_timings(miss).contains("media_ms=3.500000"));
    for (const auto& bad : {hit + hit,
                            hit + "audit vit_ms=1.000\n",
                            miss.substr(0, miss.find("audit vit")),
                            hit.substr(hit.find("worker")),
                            "audit media_ms=1.000\n"s}) {
        reject([&] { stage_timings(bad); });
    }
    const auto feature = hit + "vision hit rows=4\n";
    require(visual_source("cold", miss, true) == "cold" && visual_source("cold", feature, false) == "feature-hit" &&
            visual_source("cold", miss + feature, false) == "mixed-features" &&
            visual_source("ram", hit, false) == "ram");
    reject([&] { visual_source("cold", feature, true); });
    reject([&] { visual_source("cold", hit, false); });
    require(visual_equivalent(true, false, false) && !visual_equivalent(false, true, false));
    reject([] { visual_equivalent(true, false, true); });
    reject([] { visual_equivalent(false, true, true); });
    const std::string grid = "audit visual start=5 height=2 width=3 base=5\n";
    const std::string plan = "audit input=12 delta=-3\n";
    VisualPlan valid(grid + plan);
    VisualPlan rotated("audit visual start=5 height=3 width=2 base=5\n" + plan);
    require(valid.spans != rotated.spans && valid.delta == rotated.delta);
    require(valid.offset(5) == 0 && valid.offset(11) == -3 && valid.input == 12);
    for (int i = 6; i < 11; ++i) {
        require(valid.safe(i) == 5 && valid.offset(valid.safe(i)) == 0);
        reject([&] { valid.offset(i); });
    }
    for (auto text : {"audit input=12 delta=0\n"s,
                      "audit visual start=5 height=0 width=0 base=5\naudit input=12 delta=0\n"s,
                      grid + "audit visual start=6 height=1 width=1 base=3\n" + plan,
                      grid + plan + plan,
                      grid + "audit input=12 delta=0\n",
                      "audit visual start=5 height=65536 width=65536 base=5\n" + plan}) {
        reject([&] { VisualPlan bad(text); });
    }
    const std::string log = "prefix cold 0 restore_ms 1 request_id=req_A\naudit input 12 cached 0 output 2 "
                            "response_id=x request_id=req_A\n";
    Responses response;
    response.id = "x";
    response.accounting =
        j::parse(R"({"input_tokens":12,"output_tokens":2,"input_tokens_details":{"cached_tokens":0}})");
    auto validate = [&](const std::string& record, bool stop = true) {
        visual_accounting(response, false, record, 12, 0, 2, 32, stop, "req_A");
    };
    validate(log);
    reject([&] { validate(log, false); });
    reject([&] { validate(log + log); });
    auto changed = log;
    changed.replace(changed.rfind("req_A"), 5, "req_B");
    reject([&] { validate(changed); });
    reject([&] { visual_accounting(response, false, log, 12, 0, 2, 32, true, "req_B"); });
    for (auto field : {"input_tokens", "output_tokens"}) {
        auto old = response.accounting.at(field);
        response.accounting.at(field) = 1;
        reject([&] { validate(log); });
        response.accounting.at(field) = old;
    }
    response.accounting.at("input_tokens_details").at("cached_tokens") = 1;
    reject([&] { validate(log); });
}

int main() try {
    visual_mutations();
    j::object response{{"id", "r"},
                       {"model", "m"},
                       {"object", "response"},
                       {"created_at", 1},
                       {"status", "in_progress"},
                       {"usage", nullptr},
                       {"output", j::array{}},
                       {"error", nullptr},
                       {"incomplete_details", nullptr}};
    auto frame = [](std::string name, int sequence, j::object obj) {
        obj["type"] = name;
        obj["sequence_number"] = sequence;
        return "event: " + name + "\ndata: " + j::serialize(obj) + "\n\n";
    };
    auto start = frame("response.created", 0, {{"response", response}}) +
                 frame("response.in_progress", 1, {{"response", response}});
    j::object msg{
        {"type", "message"}, {"id", "msg"}, {"role", "assistant"}, {"status", "in_progress"}, {"content", j::array{}}};
    j::object piece{{"type", "output_text"}, {"annotations", j::array{}}, {"text", ""}};
    auto added = frame("response.output_item.added", 2, {{"output_index", 0}, {"item", msg}}) +
                 frame("response.content_part.added",
                       3,
                       {{"output_index", 0}, {"content_index", 0}, {"item_id", "msg"}, {"part", piece}});
    piece["text"] = "response.completed";
    msg["status"] = "completed";
    msg["content"] = j::array{piece};
    auto content = [&](std::string type, int seq, j::object fields) {
        fields["item_id"] = "msg";
        fields["output_index"] = 0;
        fields["content_index"] = 0;
        return frame("response.output_text." + type, seq, fields);
    };
    auto delta = content("delta", 4, {{"delta", piece.at("text")}});
    auto closed = content("done", 5, {{"text", piece.at("text")}});
    auto body = start + added + delta + closed +
                frame("response.content_part.done",
                      6,
                      {{"output_index", 0}, {"content_index", 0}, {"item_id", "msg"}, {"part", piece}}) +
                frame("response.output_item.done", 7, {{"output_index", 0}, {"item", msg}});
    response["status"] = "completed";
    response["usage"] = j::object{{"input_tokens", 12},
                                  {"output_tokens", 2},
                                  {"total_tokens", 14},
                                  {"input_tokens_details", j::object{{"cached_tokens", 1}}},
                                  {"output_tokens_details", j::object{{"reasoning_tokens", 0}}}};
    response["output"] = j::array{msg};
    auto finish = [&](int seq = 8) { return frame("response.completed", seq, {{"response", response}}); };
    auto check = [](const std::string& data, bool chat = false, bool tools = false) {
        VisualStream stream(chat);
        stream.response.expected_tokens = 12;
        stream.response.allow_tools = tools;
        stream.feed(data);
        require(stream.done);
    };
    check(body + finish());
    require(visual_result(response, false).text == "response.completed");
    VisualStream partial(false);
    partial.feed(start + added);
    for (char c : delta.substr(0, delta.size() - 1)) {
        partial.feed({&c, 1}, true);
        require(partial.response.text.empty());
    }
    partial.feed("\n", true);
    require(partial.response.text == "response.completed" && !partial.done);
    reject([&] { check(body); });
    reject([&] { check(body + finish() + finish()); });
    reject([&] { check(start + finish(2)); });
    auto invalid_event = [&](std::string data) {
        reject([&] {
            VisualStream stream(false);
            stream.feed(data);
        });
    };
    invalid_event(start + frame("note", 2, {}));
    invalid_event(start + added +
                  frame("response.output_text.delta",
                        4,
                        {{"delta", "x"}, {"item_id", "msg"}, {"output_index", 3}, {"content_index", 0}}));
    invalid_event(start + added + content("delta", 5, {{"delta", "x"}}));
    invalid_event(start + added + "event: incorrect" + delta.substr(delta.find('\n')));
    invalid_event(start + added + delta + closed + content("done", 6, {{"text", piece.at("text")}}));
    invalid_event(start + added + delta + closed + content("delta", 6, {{"delta", "x"}}));
    invalid_event(start + frame("response.function_call_arguments.delta", 2, {}));
    const auto valid = response;
    auto invalid_end = [&] {
        reject([&] { check(body + finish()); });
        reject([&] { visual_result(response, false); });
        response = valid;
    };
    response.at("output").as_array().push_back(msg);
    invalid_end();
    response.at("output").at(0).at("role") = "user";
    invalid_end();
    response.at("output").at(0).at("content").at(0).at("type") = "input_text";
    invalid_end();
    response.at("status") = "unknown";
    invalid_end();
    for (auto field : {"input_tokens", "output_tokens", "total_tokens"}) {
        response.at("usage").at(field) = -1;
        invalid_end();
    }
    response.at("usage").at("input_tokens") = 120;
    invalid_end();
    j::object tool{{"type", "function_call"},
                   {"name", "read"},
                   {"call_id", "c"},
                   {"id", "fc"},
                   {"status", "in_progress"},
                   {"arguments", ""}};
    auto tool_start = start + frame("response.output_item.added", 2, {{"output_index", 0}, {"item", tool}});
    auto tool_args =
        frame("response.function_call_arguments.delta", 3, {{"item_id", "fc"}, {"output_index", 0}, {"delta", "{}"}});
    tool["status"] = "completed";
    tool["arguments"] = "{}";
    response["output"] = j::array{tool};
    auto tool_end = frame("response.function_call_arguments.done",
                          4,
                          {{"item_id", "fc"}, {"output_index", 0}, {"arguments", "{}"}, {"name", "read"}}) +
                    frame("response.output_item.done", 5, {{"output_index", 0}, {"item", tool}}) + finish(6);
    check(tool_start + tool_args + tool_end, false, true);
    reject([&] { check(tool_start + tool_args + tool_end); });
    reject([&] {
        check(tool_start + frame("response.function_call_arguments.delta", 3, {{"output_index", 0}}) + tool_end,
              false,
              true);
    });
    auto chunk = [](j::object delta, j::value reason) {
        j::object choice{{"index", 0}, {"delta", delta}, {"finish_reason", reason}};
        return "data: " +
               j::serialize(j::object{{"object", "chat.completion.chunk"},
                                      {"id", "x"},
                                      {"created", 1},
                                      {"model", "m"},
                                      {"choices", j::array{choice}}}) +
               "\n\n";
    };
    auto role = chunk({{"role", "assistant"}}, nullptr);
    auto text = chunk({{"content", "ok"}}, nullptr);
    auto stop = chunk({}, "stop");
    auto done = "data: [DONE]\n\n"s;
    check(role + text + stop + done, true);
    for (const auto& bad : {text + stop + done,
                            role + stop,
                            role + done,
                            role + stop + stop + done,
                            role + stop + text + done,
                            role + stop + done + done,
                            role + stop + done + "x"}) {
        reject([&] { check(bad, true); });
    }
    for (auto field : {"id", "model", "created"}) {
        auto bad = j::parse(role.substr(6));
        bad.at(field) = nullptr;
        reject([&] {
            VisualStream stream(true);
            stream.feed("data: " + j::serialize(bad) + "\n\n");
        });
    }
    response["output"] = j::array{};
    check(start + finish(2));
    require(visual_result(response, false).text.empty());
    auto chat = j::parse(R"({"object":"chat.completion","created":1,"id":"x","model":"m",
        "usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2,
        "prompt_tokens_details":{"cached_tokens":0},"completion_tokens_details":{"reasoning_tokens":0}},
        "choices":[{"index":0,"message":{"role":"assistant","content":""},"finish_reason":"stop"}]})");
    require(visual_result(chat.as_object(), true).text.empty());
    auto error = chat;
    error.as_object()["error"] = j::object{{"message", "failed"}};
    reject([&] { visual_result(error.as_object(), true); });
    for (auto key : {"role", "content", "finish_reason"}) {
        auto bad = chat;
        auto& choice = bad.at("choices").at(0);
        if (key == "finish_reason"s) {
            choice.at(key) = "tool_calls";
        } else {
            choice.at("message").at(key) = nullptr;
        }
        reject([&] { visual_result(bad.as_object(), true); });
    }
    return 0;
}
catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
