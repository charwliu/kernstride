#include "visual_stream.hpp"
#include <iostream>

using namespace audit;
using namespace std::string_literals;

template <class F>
void reject(F test) {
    try {
        test();
    } catch (const std::exception&) {
        return;
    }
    throw std::runtime_error("Invalid stream accepted");
}

int main() try {
    j::object response{{"id","r"}, {"model","m"}, {"created_at",1}, {"status","in_progress"},
                       {"output", j::array{}}, {"error", nullptr}, {"incomplete_details", nullptr}};
    auto frame = [](std::string name, int sequence, j::object obj) {
        obj["type"] = name;
        obj["sequence_number"] = sequence;
        return "event: " + name + "\ndata: " + j::serialize(obj) + "\n\n";
    };
    auto start = frame("response.created", 0, {{"response", response}}) +
                 frame("response.in_progress", 1, {{"response", response}});
    auto delta = frame("response.output_text.delta", 2, {{"delta", "response.completed"}});
    response["status"] = "completed";
    response["usage"] = j::object{{"input_tokens",12}};
    response["output"] = j::array{j::object{{"type","message"}, {"status","completed"},
        {"content", j::array{j::object{{"text", "response.completed"}}}}}};
    auto finish = [&] { return frame("response.completed", 3, {{"response", response}}); };
    auto check = [](const std::string& data, bool chat = false) {
        VisualStream stream(chat);
        stream.response.expected_tokens = 12;
        stream.feed(data);
        require(stream.done);
    };
    check(start + delta + finish());
    VisualStream partial(false);
    partial.feed(start);
    for (char c : delta.substr(0, delta.size()-1)) {
        partial.feed({&c, 1}, true);
        require(partial.response.text.empty());
    }
    partial.feed("\n", true);
    require(partial.response.text == "response.completed" && !partial.done);
    reject([&] { check(start + delta); });
    reject([&] { check(start + delta + finish() + finish()); });
    reject([&] { check(start + frame("note", 2, {{"text","response.completed"}}) + finish()); });
    reject([&] { check(start + frame("response.output_text.delta", 1, {{"delta","x"}}) + finish()); });
    reject([&] { check(start + "event: incorrect" + delta.substr(delta.find('\n')) + finish()); });
    response.at("usage").at("input_tokens") = 120;
    reject([&] { check(start + delta + finish()); });
    auto chunk = [](j::object delta, j::value reason) {
        j::object choice{{"index",0},{"delta",delta},{"finish_reason",reason}};
        return "data: " + j::serialize(j::object{{"object","chat.completion.chunk"}, {"id","x"},
            {"created",1},{"model","m"},{"choices",j::array{choice}}}) + "\n\n";
    };
    auto role = chunk({{"role","assistant"}}, nullptr);
    auto text = chunk({{"content","ok"}}, nullptr);
    auto stop = chunk({}, "stop");
    auto done = "data: [DONE]\n\n"s;
    check(role + text + stop + done, true);
    for (const auto& bad : {text+stop+done, role+stop, role+done, role+stop+stop+done,
                            role+stop+text+done, role+stop+done+done, role+stop+done+"x"}) {
        reject([&] { check(bad, true); });
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
