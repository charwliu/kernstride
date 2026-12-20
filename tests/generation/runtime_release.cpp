// Exercise private slot transitions without adding test hooks to the server ABI.
#include "model_lock.hpp"
#include "kernstride/text_decoder.hpp"
#include "../../tools/server/http.cpp"

using namespace ks;

template <class F>
static void expect_error(int status, const S& code, F action) {
    try {
        action();
    } catch (const Error& e) {
        check(e.status == status && e.code == code, code + " expected, got " + std::to_string(e.status) + " " + e.code);
        return;
    }
    throw Error("expected " + code);
}

static void interrupt_protocol(const engine::QwenTokenizer& tokenizer) {
    // Split a Unicode scalar across blocks in both JSON passes.
    S raw = R"({"input":")";
    raw.resize(65535, 'a');
    raw += "你好" + S(256 << 10, 'x') + R"(","temperature":0.12345678901234567})";
    MediaEndpoints media;
    auto disconnect = [n = 0]() mutable {
        if (++n == 10) throw ClientDisconnected{};
    };
    for (bool text : {false, true}) {
        auto parse = [&](const S& data, const std::function<void()>& probe = {}) {
            return text ? Request::parse_body(data, "body", probe) : media.parse_body("", data, probe);
        };
        check(parse(raw) == j::parse(raw, {}, {.numbers = j::number_precision::precise}), "split JSON changed");
        expect_error(499, "cancelled", [&] { parse(raw, disconnect); });
        expect_error(400, "invalid_request", [&] { parse(raw.substr(0, raw.size() - 1) + R"(,"input":"x"})"); });
    }
    expect_error(499, "cancelled", [&] { (void)parse_precise(raw, disconnect, "body"); });
    expect_error(400, "invalid_request", [&] { (void)parse_precise(raw + S(65536, ' ') + "{}", {}, "body"); });

    S split_number = R"({"temperature":)";
    split_number.resize(16381, ' ');
    split_number += "0.12345678901234567}";
    check(Request::parse_body(split_number, "body").at("temperature") == 0.12345678901234567, "split decimal");

    Request omitted(O{{"model", "fixture"}, {"input", "hello"}}, false, false);
    Request null_tools(O{{"model", "fixture"}, {"input", "hello"}, {"tools", nullptr}}, false, false);
    check(null_tools.segments == omitted.segments, "null tools changed the prompt");
    A messages;
    O properties;
    A required;
    for (int i = 0; i < 2048; ++i) {
        messages.emplace_back(O{{"role", "user"}, {"content", "hello"}});
        auto name = "arg" + std::to_string(i);
        properties[name] = O{{"type", "string"}};
        required.emplace_back(name);
    }
    O schema{{"type", "object"}, {"properties", properties}, {"required", required}, {"additionalProperties", false}};
    O tool{{"type", "function"}, {"name", "submit"}, {"strict", true}, {"parameters", schema}};
    O tools{{"model", "fixture"}, {"input", "hi"}, {"tools", A{tool}}};
    Model model{O{{"context", 131072}}, {}, tokenizer, 0, 0, 0, "fixture"};
    for (const auto& body : {O{{"model", "fixture"}, {"input", messages}}, tools}) {
        Request valid(body, false, false);
        check(model.prepare(valid).budget > 0, "valid request rejected");
        MediaControl control;
        control.cancelled = [n = 0]() mutable { return ++n == 10; };
        expect_error(499, "cancelled", [&] { Request interrupted(body, false, false, {}, control); });
    }
    O call{{"type", "function_call"}, {"name", "submit"}, {"call_id", "abc"},
           {"arguments", serialize(O{{"input", S(256 << 10, 'x')}})}};
    O result{{"type", "function_call_output"}, {"call_id", "abc"}, {"output", "done"}};
    O history{{"model", "fixture"}, {"input", A{call, result}}};
    Request accepted(history, false, false);
    MediaControl stop;
    stop.cancelled = [n = 0]() mutable { return ++n == 10; };
    expect_error(499, "cancelled", [&] { Request interrupted(history, false, false, {}, stop); });
    // History requires exact decimal replay, unlike sampling controls.
    history.at("input").at(0).at("arguments") = raw;
    expect_error(400, "invalid_request", [&] { Request inexact(history, false, false); });
    for (auto tag : {"<|image_pad|>", "</parameter>"}) {
        history.at("input").at(0).at("arguments") = serialize(O{{"arg", S(65534, 'x') + tag}});
        expect_error(400, "invalid_request", [&] { Request invalid(history, false, false); });
    }

    A parts;
    for (int i = 0; i < 5000; ++i) parts.emplace_back(O{{"type", "input_text"}, {"text", "x"}});
    O nested{{"model", "fixture"}, {"input", A{O{{"role", "user"}, {"content", parts}}}}};
    Request joined(nested, false, false);
    Request flat(O{{"model", "fixture"}, {"input", S(5000, 'x')}}, false, false);
    check(joined.segments == flat.segments, "content part order");
    stop.cancelled = [n = 0]() mutable { return ++n == 10; };
    expect_error(499, "cancelled", [&] { Request interrupted(nested, false, false, {}, stop); });
    auto& names = tools.at("tools").at(0).at("parameters").at("required").as_array();
    for (auto bad : {"unknown", "arg0"}) {
        names.back() = bad;
        expect_error(400, "invalid_request", [&] { Request invalid(tools, false, false); });
    }
    names.pop_back();
    expect_error(400, "invalid_request", [&] { Request invalid(tools, false, false); });

    A choices;
    for (int i = 0; i < 4096; ++i) choices.emplace_back(i);
    choices.emplace_back("allowed");
    auto& params = tools.at("tools").at(0).at("parameters");
    params = O{{"type", "object"}, {"properties", O{{"arg", O{{"type", "string"}, {"enum", choices}}}}},
               {"required", A{"arg"}}, {"additionalProperties", false}};
    Request allowed(tools, false, false);
    const S invocation = "<tool_call><function=submit><parameter=arg>allowed</parameter></function></tool_call>";
    check(allowed.calls(invocation).size() == 1, "last enum value rejected");
    expect_error(499, "cancelled", [&] {
        allowed.calls(invocation, [n = 0]() mutable {
            if (++n == 5) throw ClientDisconnected{};
        });
    });
    stop.cancelled = [n = 0]() mutable { return ++n == 10; };
    expect_error(499, "cancelled", [&] { Request interrupted(tools, false, false, {}, stop); });

    S text;
    for (int i = 0; i < 131061; ++i) text += " hello";
    Request request(O{{"input", text}, {"model", "fixture"}}, false, false);
    size_t polls = 0;
    MediaControl control;
    control.cancelled = [&] { ++polls; return false; };
    auto prepared = model.prepare(request, control);
    check(prepared.tokens == 131071 && prepared.budget == 1 && polls > 10, "maximum context");
    size_t encoding = 0;
    for (const auto& part : request.segments) {
        auto ids = tokenizer.encode_interruptibly(part.at(1).as_string(), part.at(0).as_bool(), [&] { ++encoding; });
        check(bool(ids), "tokenization");
    }
    check(polls >= encoding + 32 + prepared.payload.size() / 16384, "missing post-tokenization checks");
    // Interrupt near the end of worker payload serialization, after tokenization.
    control.cancelled = [&] { return --polls == 3; };
    expect_error(499, "cancelled", [&] { model.prepare(request, control); });
}

static void interrupt_preparation(const engine::QwenTokenizer& tokenizer) {
    using namespace std::chrono_literals;
    auto disconnect = [checks = 0]() mutable {
        if (++checks == 3) throw Error("disconnected", 499, "cancelled");
    };
    const S data = "\x89PNG\r\n\x1a\n" + S(1 << 20, 'x');
    const auto encoded = base64(data, false);
    expect_error(499, "cancelled", [&] { base64(data, false, disconnect); });
    expect_error(499, "cancelled", [&] { base64(encoded, true, disconnect); });
    const S prefix(3 * 65536, 'A');
    for (const S tail : {"AA==", "AAA=", "AAAA"}) {
        const auto text = prefix + tail;
        check(base64(base64(text, true), false) == text, "base64 chunk boundary");
    }
    for (const S tail : {"AB==", "AAB=", "A===", "AA==AAAA"}) {
        expect_error(400, "invalid_request", [&] { base64(prefix + tail, true); });
    }
    auto interior = prefix + "AAAA";
    interior[prefix.size() - 1] = '=';
    expect_error(400, "invalid_request", [&] { base64(interior, true); });
    MediaControl control;
    control.cancelled = [n = 0]() mutable { return ++n == 3; };
    O image{{"type", "input_image"}, {"image_url", "data:image/png;base64," + encoded}};
    expect_error(499, "cancelled", [&] { Media::parse(image, false, false, "content", 0, control); });

    MediaEndpoints media;
    const S head = "--B\r\nContent-Disposition: form-data; name=\"file\"\r\n\r\n";
    for (size_t length : {(256u << 10) - 1, (256u << 10), (256u << 10) + 1}) {
        const S payload = S(length, 'a') + "\r\n--Bpartial";
        auto fields = media.parse_body("B", head + payload + "\r\n--B--\r\n", [] {});
        check(base64(fields.at("file").as_string(), true) == payload, "multipart delimiter prefix");
    }
    expect_error(499, "cancelled", [&] { media.parse_body("B", head + data + "\r\n--B--", disconnect); });
    expect_error(499, "cancelled", [&] {
        media.handle("/v1/audio/transcriptions", {{"model", "missing"}, {"file", encoded}},
                     {disconnect, {}, 1s, 0ms, false});
    });

    const S prompt = "--B\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\n";
    for (const S value : {S(32768, 'x'), S(65535, 'x') + "你好"}) {
        auto parsed = media.parse_body("B", prompt + value + "\r\n--B--");
        check(str(parsed.at("prompt")) == value, "multipart text chunk changed");
    }
    expect_error(400, "invalid_request", [&] {
        media.parse_body("B", prompt + S(65535, 'x') + "\xe4\xb8\r\n--B--");
    });
    // Cancel after the delimiter scan, while copying a large UTF-8 field.
    expect_error(499, "cancelled", [&] {
        media.parse_body("B", prompt + S(1 << 20, 'x') + "\r\n--B--", [n = 0]() mutable {
            if (++n == 12) throw ClientDisconnected{};
        });
    });
    S brands(1 << 20, 'x');
    brands.replace(0, 8, "\0\x10\0\0ftyp", 8);
    brands.replace(brands.size() - 4, 4, "isom");
    check(Media::matches_signature(brands, "video/mp4", true), "last compatible brand");
    MediaControl scan;
    scan.cancelled = [n = 0]() mutable { return ++n == 3; };
    expect_error(499, "cancelled", [&] { Media::matches_signature(brands, "video/mp4", true, scan); });
    brands.replace(8, 4, "qt  ");
    check(!Media::matches_signature(brands, "video/mp4", true), "ignored major brand");

    Temp tmp;
    auto path = tmp.path / "output";
    atomic(path, data);
    MediaEndpoints::Transfer transfer{disconnect, {}, 1s, 1ms, true};
    expect_error(499, "cancelled", [&] { MediaEndpoints::read_output(path, transfer); });
    transfer.connected = disconnect;
    expect_error(499, "cancelled", [&] { MediaEndpoints::terminal({{"payload", encoded}}, "image.completed", transfer); });
    transfer.connected = [] {};
    check(MediaEndpoints::read_output(path, transfer) == data, "published file changed");
    O terminal{{"text", "你好\nworld"}};
    auto [mime, frame] = MediaEndpoints::terminal(terminal, "speech.completed", transfer);
    terminal["type"] = "speech.completed";
    check(mime == "text/event-stream" && frame == MediaEndpoints::sse(terminal), "terminal SSE framing");

    S text;
    for (int i = 0; i < 10922; ++i) text += " hello";
    text += "abc你好<|im_end|>"; // First multibyte scalar straddles the validation boundary.
    for (bool special : {false, true}) {
        auto expected = tokenizer.encode(text, special);
        int probes = 0;
        auto actual = tokenizer.encode_interruptibly(text, special, [&] { ++probes; });
        check(expected && actual && *expected == *actual && probes > 10, "tokenization changed");
        expect_error(499, "cancelled", [&] { (void)tokenizer.encode_interruptibly(text, special, disconnect); });
    }
    check(!tokenizer.encode(S(65535, 'a') + "\xf0\x80"), "accepted truncated UTF-8");
    // Cancel during merges, well after validation and pre-tokenization.
    expect_error(499, "cancelled", [&] {
        (void)tokenizer.encode_interruptibly(S(65536, 'a'), false, [n = 0]() mutable {
            if (++n == 80) throw Error("disconnected", 499, "cancelled");
        });
    });
}

static void split_reasoning(const engine::QwenTokenizer& tokenizer, const engine::QwenPieceDecoder& decoder) {
    using engine::cli::ReasoningCounter;
    auto trial = [&](bool initial, bool split_open, bool split_close, bool multiple, bool tool) {
        O body{{"model", "fixture"}, {"input", "hi"}, {"stream", true}};
        if (initial) body["reasoning"] = O{{"effort", "medium"}};
        Request request(body, false, false);
        request.tools["submit"] = O{{"parameters", O{{"type", "object"}}}};
        Output out{request, [](O) {}, 10, 0, &tokenizer};
        out.start();
        ReasoningCounter counter(initial);
        engine::IncrementalUtf8 utf8;
        int count = 0;
        auto feed = [&](const S& data, bool special) {
            auto ids = tokenizer.encode(data, special);
            check(bool(ids), "encode marker fixture");
            for (auto id : *ids) {
                ++count;
                auto bytes = decoder.piece(id);
                check(bool(bytes), "decode marker fixture");
                counter.push(*bytes);
                auto piece = utf8.push(*bytes);
                check(bool(piece), "assemble marker fixture");
                if (!piece->empty()) out.push(*piece);
            }
            return ids->size();
        };
        int expected = 0;
        if (!tool || multiple) {
            if (!initial) check((feed("<think>", !split_open) > 1) == split_open, "opening split");
            expected += feed("a", false);
            check((feed("</think>", !split_close) > 1) == split_close, "closing split");
        }
        if (multiple && !tool) {
            feed("<think>", true);
            for (int i = 0; i < 8; ++i) expected += feed("a", false);
            feed("</think>", true);
        }
        if (tool) {
            check(feed("<tool_call>", false) > 1, "tool split");
            feed("<function=submit><parameter=x><think>inside</think></parameter></function></tool_call>", true);
        } else {
            feed("answer", false);
        }
        counter.finish();
        check(counter.tokens == size_t(expected) && !counter.empty, "split marker reasoning count");
        ++count; // EOS
        O stats{{"draft_tokens", 0}, {"accepted_draft_tokens", 0}, {"rejected_draft_tokens", 0},
                {"verification_batches", 0}, {"max_valid_rows", 0}, {"max_physical_rows", 0}, {"max_draft_depth", 0}};
        uint64_t position = 0;
        out.finish_worker(A{count, true, count + 9, expected, stats}, count, position);
        check(out.terminal && out.text == (tool ? "" : "answer"), "split marker publication");
    };
    for (bool open : {false, true}) {
        for (bool close : {false, true}) trial(false, open, close, false, false);
    }
    trial(true, false, true, false, false);
    trial(false, true, true, true, false);
    for (bool prior : {false, true}) trial(false, false, false, prior, true);

    auto pieces = [](std::initializer_list<const char*> parts, size_t expected, size_t empty = 0) {
        ReasoningCounter counter(false);
        for (auto part : parts) counter.push(part);
        counter.finish();
        check(counter.tokens == expected && counter.empty == empty, "pending marker accounting");
    };
    pieces({"<", "think", ">\n", "a</", "think", ">answer"}, 2);
    pieces({"<think>", "a<", "/", "th"}, 3);
    pieces({"<think>", "<", "<", "x", "", "</", "think>"}, 4, 1);
    pieces({"<think>", "\xe4", "\xb8", "\xad", "</think>"}, 3);
    pieces({"<think>", "<tool_call>", "</think>", "<tool", "_call>", "<think>", "x"}, 1);
}

static void output_minimum(const engine::QwenTokenizer& tokenizer) {
    const S repeated(129, 'a');
    const S ping = "<tool_call><function=ping></function></tool_call>";
    O stats{{"draft_tokens", 0}, {"accepted_draft_tokens", 0}, {"rejected_draft_tokens", 0},
            {"verification_batches", 0}, {"max_physical_rows", 0}, {"max_valid_rows", 0}, {"max_draft_depth", 0}};
    for (bool chat : {false, true}) {
        O input{{"model", "fixture"}, {"stream", true}};
        input[chat ? "messages" : "input"] = A{O{{"role", "user"}, {"content", "hi"}}};
        Request request(input, chat, false);
        request.tools["ping"] = O{{"parameters", O{{"type", "object"}}}};
        request.parallel = true;
        auto trial = [&](const S& bytes, int count, int reasoning, bool valid, bool stopped = true) {
            size_t events = 0;
            Output output{request, [&](O) { ++events; }, 10, 0, &tokenizer};
            output.start();
            for (char byte : bytes) output.push(S(1, byte));
            const auto before = events;
            uint64_t position = 7;
            auto finish = [&] { output.finish_worker(A{count, stopped, count + 9, reasoning, stats}, count, position); };
            if (valid) {
                finish();
                check(output.terminal && position == uint64_t(count + 9), "valid tokenizer accounting");
            } else {
                expect_error(502, "invalid_model_output", finish);
                check(!output.terminal && position == 7 && events == before, "published impossible output");
            }
        };
        // Qwen4 has an eight-byte 'a' piece. A longer split is legal too.
        trial("<|im_end|>", 2, 0, false);
        trial("errawing", 3, 0, true);
        trial(repeated + "�", 2, 0, false);
        trial(repeated + "�", 18, 0, false);
        trial(repeated + "�", 19, 0, true);
        trial("<think>�" + repeated + "</think>", 20, 17, false);
        trial("<think>�" + repeated + "</think>", 21, 18, true);
        trial(repeated, 2, 0, false);
        trial(repeated, 17, 0, false);
        trial(repeated, 18, 0, true);
        trial(repeated, 130, 0, true);
        const auto hidden = "<think>" + repeated + "</think>";
        trial(hidden, 4, 1, false);
        trial(hidden, 20, 16, false);
        trial(hidden, 20, 17, true);
        trial("<think>" + repeated, 17, 16, false, false);
        trial("<think>" + repeated, 18, 17, true, false);
        S batch;
        for (int i = 0; i < 128; ++i) batch += ping;
        engine::QwenTokenizer::MinimumTokens minimum;
        minimum.push(tokenizer, batch);
        trial(batch, int(minimum.count()) + 1, 0, true);
        const S split = "<tool_call><function=ping><parameter=x>";
        auto argument = S(65535, 'a') + "</parameter></function></tool_call>";
        check(request.calls(split + argument).size() == 1, "split tool delimiter");
        trial(batch, int(minimum.count()), 0, false);
        auto interrupted = [&](S raw, int stop, int status, const S& code) {
            int events = 0, checks = 0;
            Output output{request, [&](O) { ++events; }, 10, 0, &tokenizer};
            output.start();
            output.push(raw);
            auto before = events;
            uint64_t position = 7;
            output.probe = [&] {
                if (++checks == stop) throw Error("expired", 504, "service_timeout");
            };
            expect_error(status, code, [&] { output.finish_worker(A{4096, true, 4105, 0, stats}, 4096, position); });
            check(!output.terminal && position == 7 && events == before, "partial tool publication");
        };
        interrupted(batch, 3, 504, "service_timeout");
        const S invalid = "<tool_call><function=unknown></function></tool_call>";
        interrupted(invalid, 0, 502, "invalid_tool_call");
        interrupted(invalid, 3, 504, "service_timeout");
        expect_error(499, "cancelled", [&] {
            request.calls(batch, [n = 0]() mutable {
                if (++n == 5) throw ClientDisconnected{};
            });
        });
        trial(ping, 4, 0, false);
        trial(ping, 9, 0, false);
        trial(ping, 10, 0, true);
        trial(ping + " " + ping, 19, 0, false);
        trial(ping + " " + ping, 20, 0, true);
        trial(repeated + hidden + ping, 45, 17, false);
        trial(repeated + hidden + ping, 46, 17, true);
    }
}

static void exit_worker(Child& child) {
    child.start({"--exit-now"});
    siginfo_t info{};
    check(waitid(P_PID, child.pid, &info, WEXITED | WNOWAIT) == 0, "worker exit fixture");
}

static volatile sig_atomic_t interrupted = 0;
static void cleanup_boundaries() {
    using namespace std::chrono_literals;
    // Keep the child alive until after the signal so waitpid really blocks.
    Child waiting;
    waiting.start({"--stall"});
    check(waiting.line(2000) == "ready", "wait handshake");
    const auto pid = waiting.pid;
    struct sigaction action{}, previous{};
    sigemptyset(&action.sa_mask);
    action.sa_handler = [](int) { interrupted = 1; };
    check(!sigaction(SIGUSR1, &action, &previous), "install interrupt");
    std::jthread signaler([target = pthread_self(), pid] {
        std::this_thread::sleep_for(50ms);
        pthread_kill(target, SIGUSR1);
        std::this_thread::sleep_for(50ms);
        kill(pid, SIGKILL);
    });
    waiting.wait_for_exit();
    signaler.join();
    sigaction(SIGUSR1, &previous, nullptr);
    check(interrupted && waitpid(pid, nullptr, 0) == -1 && errno == ECHILD, "interrupted reap lost child");

    for (bool speech : {false, true}) {
        Child child;
        child.start({"--stall"});
        check(child.line(2000) == "ready", "stalled worker");
        const auto started = AdmissionClock::now();
        if (speech) {
            child.worker_deadline = started + 100ms;
            expect_error(503, "worker_timeout", [&] { embedded::finish_speech_worker(child, false); });
        } else {
            int pair[2];
            check(!socketpair(AF_UNIX, SOCK_STREAM, 0, pair), "response socket");
            int no_pipe = 1;
            setsockopt(pair[0], SOL_SOCKET, SO_NOSIGPIPE, &no_pipe, sizeof no_pipe);
            close(pair[1]);
            bool closed = false;
            try {
                child.deliver_response([&] { send_response(pair[0], "data: partial\n\n"); });
            }
            catch (const ResponseClosed&) {
                closed = true;
            }
            close(pair[0]);
            check(closed && S(child.failure_code) == "cancelled", "response write did not cancel");
        }
        child.close();
        check(AdmissionClock::now() - started < 1s && waitpid(-1, nullptr, WNOHANG) == -1 && errno == ECHILD,
              "failed worker was not promptly reaped");
    }

    Temp home;
    auto saved = std::exchange(opt.home, home.path);
    fs::create_directories(cache());
    fs::permissions(cache(), fs::perms::owner_all);
    // A long RAM copy must not serialize status or independent media with it.
    std::binary_semaphore acquired{0}, release{0};
    std::jthread ring([&] {
        SharedMemory::Lease ram(shared_memory, 1);
        acquired.release();
        (void)release.try_acquire_for(3s);
    });
    acquired.acquire();
    const auto start = AdmissionClock::now();
    runtime.report();
    std::jthread ram_clear([] { runtime.release({}, true); });
    bool isolated;
    {
        std::unique_lock lock(runtime.mutex);
        isolated = runtime.changed.wait_for(lock, 1s, [] { return runtime.clearing_cache; }) &&
                   runtime.unavailable("model", "") && !runtime.unavailable("@speech", "") &&
                   !runtime.unavailable("@image", "");
    }
    release.release();
    ring.join();
    ram_clear.join();
    check(isolated && AdmissionClock::now() - start < 2s, "RAM lock serialized status or admission");

    Child holder;
    holder.start({"--cache-lock", cache().string()});
    check(holder.line(2000) == "ready", "cache lock handshake");
    std::jthread clear([] { runtime.release({}, true); });
    bool available;
    {
        std::unique_lock lock(runtime.mutex);
        available = runtime.changed.wait_for(lock, 1s, [] { return runtime.clearing_cache; }) &&
                    runtime.unavailable("model", "") && !runtime.unavailable("@image", "") &&
                    !runtime.unavailable("@speech", "");
    }
    if (available) runtime.report();
    holder.close();
    clear.join();
    check(available && !runtime.clearing_cache, "disk clear blocked status or media");
    fs::permissions(cache(), fs::perms::group_read, fs::perm_options::add);
    expect_error(400, "invalid_request", [] { runtime.release({}, true); });
    check(!runtime.clearing_cache, "failed clear blocked language");
    opt.home = saved;
}

static void shutdown_locks() {
    using namespace std::chrono_literals;
    Temp tmp;
    auto home = std::exchange(opt.home, tmp.path);
    fs::create_directories(cache());
    fs::permissions(cache(), fs::perms::owner_all);
    const auto end = shutdown_deadline();
    std::this_thread::sleep_until(end - 1s);
    Child holder;
    holder.start({"--cache-lock", cache().string()}, {{"LOCK", std::to_string(shared_memory.lock)}});
    check(holder.line(2000) == "ready", "shutdown lock handshake");
    stopping = true;
    // A different process owns both the RAM byte range and the SSD directory.
    // Exercise a local ledger mutex at the same time.
    auto disk = std::async(std::launch::async, [] { expect_error(503, "shutdown", [] { clean(true); }); });
    auto ram = std::async(std::launch::async, [] { expect_error(503, "shutdown", [] { runtime.release({}, true); }); });
    std::binary_semaphore held{0}, resume{0};
    std::jthread account([&] {
        SharedMemory::Lease ledger(shared_memory, 0);
        held.release();
        (void)resume.try_acquire_for(3s);
    });
    held.acquire();
    expect_error(503, "shutdown", [] { runtime.report(); });
    resume.release();
    disk.get();
    ram.get();
    check(AdmissionClock::now() >= end && AdmissionClock::now() < end + 500ms && !runtime.clearing_cache,
          "cache or ledger wait exceeded shared shutdown deadline");
    holder.close();
    stopping = false;
    runtime.release({}, true);
    opt.home = home;
}

static void snapshot_turn(const char* exe, const char* model) {
    using namespace std::chrono_literals;
    Temp tmp;
    opt.home = tmp.path;
    opt.disk = 2048;
    fs::create_directories(cache());
    fs::permissions(cache(), fs::perms::owner_all);
    auto m = ks_model_open(exe, model, 2048, "native", "bf16");
    check(m, ks_error_message());
    auto body = serialize(O{{"input", "Answer with one word. What color is the sky during a clear summer day at noon?"},
                            {"max_output_tokens", 32}, {"temperature", 0}});
    auto p = ks_prepare(m, KS_CHAT, body.c_str(), nullptr);
    check(p, ks_error_message());
    for (S source : {"cold", "ssd", "ram"}) {
        auto ticket = ks_admit(p, nullptr);
        check(ticket, ks_error_message());
        auto& slot = ticket->lease->permit->slot;
        check(slot.pinned_source == source, "unexpected snapshot source");
        std::optional<SharedMemory::Lease> busy;
        if (source != "cold") busy.emplace(shared_memory, 1);
        KSGeneration* g = nullptr;
        S failure;
        const auto hits = shared_memory.data->hits.load();
        std::binary_semaphore restored{0};
        std::jthread restore([&] {
            g = ks_begin(p, ticket);
            if (!g) failure = ks_error_message();
            restored.release();
        });
        if (source == "ram") {
            const bool independent = restored.try_acquire_for(5s) && shared_memory.data->hits.load() == hits + 1;
            busy.reset();
            check(independent, "RAM hit accounting waited for publication");
        } else if (busy) {
            auto& progress = shared_memory.data->progress[slot.index];
            const auto limit = AdmissionClock::now() + 5s;
            while (progress.load().command != SharedMemory::Command::resume && AdmissionClock::now() < limit)
                std::this_thread::sleep_for(1ms);
            // The competing process cannot complete resume until we release
            // the RAM ring. Allow the short restore upload to finish first.
            std::this_thread::sleep_for(700ms);
            struct flock f{};
            f.l_type = F_WRLCK;
            f.l_whence = SEEK_SET;
            f.l_start = 2;
            f.l_len = 1;
            const auto rc = fcntl(shared_memory.lock, F_GETLK, &f);
            const bool handed_off = rc == 0 && f.l_type == F_UNLCK &&
                                    progress.load().command == SharedMemory::Command::resume;
            busy.reset();
            check(handed_off, "RAM publication held the device");
        }
        restore.join();
        check(g, failure);
        for (;;) {
            auto event = ks_next(g);
            check(event, ks_error_message());
            if (j::parse(event).at("type") == "response.completed") break;
        }
        ks_generation_close(g);
        ks_permit_close(ticket);
        runtime.release();
        if (source == "cold") {
            SharedMemory::Lease lock(shared_memory, 1);
            for (auto& entry : shared_memory.data->entries) entry = {};
        }
    }
    ks_prepared_close(p);
    ks_model_close(m);
}

static void cancel_tool_output(const engine::QwenTokenizer& tokenizer, bool during_count) {
    using namespace std::chrono_literals;
    const auto mode = opt.mode;
    opt.mode = "native";
    auto model = std::make_shared<Model>(Model{O{{"context", 131072}, {"descriptor", O{{"bits", 4}}}},
                                                {}, tokenizer, 0, 0, 0, "fixture"});
    O tool{{"type", "function"}, {"name", "submit"}, {"strict", false}};
    O body{{"model", "fixture"}, {"input", "hi"}, {"tools", A{tool}}, {"max_output_tokens", 60000}};
    auto input = std::make_shared<embedded::Input>(model, body);
    S raw;
    for (int i = 0; i < 1000; ++i) raw += "<tool_call>\n<function=submit>\n</function>\n</tool_call>\n";
    auto ids = tokenizer.encode(raw, true);
    check(bool(ids), "tool encoding");
    auto count = ids->size() + 1;
    O diag{{"draft_tokens", 0}, {"accepted_draft_tokens", 0}, {"rejected_draft_tokens", 0},
           {"verification_batches", 0}, {"max_valid_rows", 0}, {"max_physical_rows", 0}, {"max_draft_depth", 0}};
    A record{count, true, input->prepared.tokens + count - 1, 0, diag};
    KSGeneration g{};
    g.lease = std::make_shared<embedded::Lease>();
    auto& l = *g.lease;
    auto& slot = runtime.slots[0];
    slot.busy = true;
    slot.phase = "ready";
    slot.child.failure_code = "execution_aborted";
    int sockets[2];
    check(!socketpair(AF_UNIX, SOCK_STREAM, 0, sockets), "tool socket");
    slot.child.fd = sockets[0];
    slot.child.pending = serialize(record) + "\n";
    l.input = input;
    l.permit = std::make_unique<Runtime::Permit>(runtime, slot, 0, "cancel-tools");
    l.permit->consumed = true;
    l.permit->activated = AdmissionClock::now();
    std::binary_semaphore started{0};
    l.start_output(0);
    l.events.clear();
    l.output->push(raw);
    auto interrupt = [&] {
        started.release();
        const auto end = AdmissionClock::now() + 2s;
        while (!l.cancelled && AdmissionClock::now() < end) std::this_thread::yield();
    };
    int emitted = 0, checks = 0;
    auto probe = std::move(l.output->probe);
    l.output->probe = [&] {
        if (during_count && ++checks == 3) interrupt();
        probe();
    };
    auto emit = std::move(l.output->emit);
    l.output->emit = [&](O event) {
        emit(std::move(event));
        if (++emitted == 1 && !during_count) interrupt();
    };
    std::jthread cancel([&] {
        if (started.try_acquire_for(2s)) ks_cancel(&g);
    });
    auto v = ks_next(&g);
    cancel.join();
    ::close(sockets[1]);
    opt.mode = mode;
    check(!v && ks_error_code() == 499 && emitted == (during_count ? 0 : 1) && l.events.empty(),
          "continued cancelled tool delivery");
    check(!slot.busy && !l.permit && !slot.committed && S(slot.failure_code) == "cancelled",
          "cancelled tools committed");
    slot.failure.clear();
    slot.phase = "idle";
}

static void abnormal_release() {
    using namespace std::chrono_literals;
    auto& slot = runtime.slots[0];
    for (S action : {"cancel", "reset", "invalid"}) {
        slot.busy = true;
        slot.phase = "ready";
        slot.child.failure_code = "execution_aborted";
        slot.child.start({"--stall"});
        const auto pid = slot.child.pid;
        KSGeneration g{};
        g.lease = std::make_shared<embedded::Lease>();
        auto& permit = g.lease->permit;
        permit = std::make_unique<Runtime::Permit>(runtime, slot, 0, action);
        permit->consumed = true;
        permit->activated = AdmissionClock::now();
        const auto started = permit->activated;
        if (action == "cancel") {
            check(slot.child.line(1000) == "ready", "pause before cancel");
            ks_cancel(&g);
            ks_cancel(&g);
            check(!ks_next(&g) && ks_error_code() == 499, "cancelled handle");
        } else if (action == "reset") {
            slot.child.cancelled = []() -> bool { throw Error("session reset", 409); };
            check(!ks_next(&g) && ks_error_code() == 409, "lost epoch conflict");
        } else {
            check(!ks_next(&g) && ks_error_code() == 503, "accepted malformed worker reply");
        }
        const S expected = action == "invalid" ? "invalid_worker_reply" : "cancelled";
        check(AdmissionClock::now() - started < 1s && !slot.busy && !permit && slot.failure_code == expected &&
                  slot.child.fd < 0 && waitpid(pid, nullptr, WNOHANG) == -1 && errno == ECHILD,
              action + " failed to reap or lost diagnostic");
    }
    slot.failure.clear();
    slot.phase = "idle";
}

static void contention() {
    using namespace std::chrono_literals;
    Child child;
    child.start({"--stall"});
    check(child.line(2000) == "ready", "stall handshake");
    child.cancelled = []() -> bool { throw Error("disconnected", 499); };
    auto start = AdmissionClock::now();
    expect_error(499, "invalid_request", [&] { child.line(); });
    child.close();
    check(AdmissionClock::now() - start < 1s && S(child.failure_code) == "cancelled" && child.pid < 0,
          "disconnect did not abort stalled child");

    Temp home;
    auto saved = std::exchange(opt.home, home.path);
    fs::create_directories(cache());
    fs::permissions(cache(), fs::perms::owner_all);
    std::binary_semaphore held{0}, resume{0}, cleared{0};
    auto probe = [](MediaControl control) {
        Media media;
        A segments;
        media.append(segments, O{{"type", "input_image"}, {"image_url", "data:image/png;base64,iVBORw0KGgo="}},
                     false, false, {}, "content", control);
    };
    std::jthread preview([&] {
        MediaControl control;
        int calls = 0;
        control.cancelled = [&] {
            // Pause at the first worker launch, after the cache lookup.
            if (++calls == 7) {
                held.release();
                check(resume.try_acquire_for(5s), "preview stalled");
            }
            return false;
        };
        probe(control);
    });
    const bool reached = held.try_acquire_for(2s);
    std::jthread clear([&] { runtime.release({}, true); cleared.release(); });
    bool completed = cleared.try_acquire_for(1s);
    bool available = runtime.mutex.try_lock();
    if (available) runtime.mutex.unlock();
    resume.release();
    clear.join();
    preview.join();
    opt.home = saved;
    check(reached && completed && available, "preview blocked cache clear or admission");
    MediaControl retry;
    retry.cancelled = [calls = 0]() mutable { return ++calls == 7; };
    expect_error(499, "cancelled", [&] { probe(retry); }); // A stale cache hit skips the worker.
}

static void transport_limits() {
    using namespace std::chrono_literals;
    constexpr size_t limit = 1 << 20;
    for (bool cancel : {false, true}) {
        int pair[2];
        check(socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0, "stalled worker socket");
        Child worker, peer;
        worker.fd = pair[0];
        peer.fd = pair[1];
        int size = 4096;
        timeval watchdog{2, 0};
        check(setsockopt(worker.fd, SOL_SOCKET, SO_SNDBUF, &size, sizeof(size)) == 0 &&
                  setsockopt(worker.fd, SOL_SOCKET, SO_SNDTIMEO, &watchdog, sizeof(watchdog)) == 0,
              "worker send watchdog");
        worker.await_command();
        const auto end = AdmissionClock::now() + 60ms;
        if (cancel) {
            worker.cancelled = [end] { return AdmissionClock::now() >= end; };
        } else {
            worker.deadline = end;
        }
        expect_error(cancel ? 499 : 504, cancel ? "cancelled" : "service_timeout",
                     [&] { worker.send("begin " + S(limit, 'x'), nullptr, true); });
        char first;
        check(worker.fd < 0 && recv(peer.fd, &first, 1, MSG_DONTWAIT) == 1 && first == 'b',
              "partial begin was eligible for drop");
        check(AdmissionClock::now() < end + 500ms, "worker write ignored deadline");
    }
    {
        int pair[2];
        check(socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0, "worker round trip");
        Child worker, peer;
        worker.fd = pair[0];
        peer.fd = pair[1];
        std::atomic<bool> cancelled{true};
        expect_error(499, "cancelled", [&] { worker.send("discard", &cancelled); });
        cancelled = false;
        const S payload(limit, 'a');
        worker.deadline = AdmissionClock::now() + 5s;
        auto received = std::async(std::launch::async, [&] { return peer.line(5000); });
        worker.send(payload, &cancelled);
        check(received.get() == payload, "partial worker write changed payload");
        peer.send("ready");
        check(worker.line() == "ready", "worker response after nonblocking send");
    }
    for (bool oversized : {false, true}) {
        int pair[2];
        check(socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0, "worker socket");
        Child worker;
        worker.fd = pair[0];
        worker.pending.assign(limit - 1, 'x');
        // The final read crosses the limit or ends exactly on it. A subsequent
        // reply in the same write must not count against this one.
        const S tail = oversized ? "xy\n" : "x\nnext\n";
        check(::write(pair[1], tail.data(), tail.size()) == ssize_t(tail.size()), "worker tail");
        ::close(pair[1]);
        if (oversized) {
            expect_error(503, "invalid_worker_reply", [&] { worker.line(); });
            check(worker.failure_code == S("invalid_worker_reply"), "worker overflow diagnostic");
        } else {
            check(worker.line() == S(limit, 'x') && worker.line() == "next", "worker exact limit");
        }
    }
    Child buffered;
    buffered.pending = "ok\n" + S(limit + 1, 'x') + "\n";
    check(buffered.line() == "ok", "worker reply isolation");
    expect_error(503, "invalid_worker_reply", [&] { buffered.line(); });

    net::io_context context;
    Local::socket client(context), peer(context);
    net::local::connect_pair(client, peer);
    net::write(peer, net::buffer(S("abc\n")));
    check(management_line(client, 4, AdmissionClock::now() + 1s) == "abc", "management exact limit");
    net::write(peer, net::buffer(S("abcd\n")));
    try {
        management_line(client, 4, AdmissionClock::now() + 1s);
        throw Error("accepted long management response");
    } catch (const Error& e) {
        check(S(e.what()) == "management response too long", "management size diagnostic");
    }
    for (bool partial : {false, true}) {
        Local::socket reader(context), writer(context);
        net::local::connect_pair(reader, writer);
        std::jthread trickle([&](std::stop_token stop) {
            for (int i = 0; partial && i < 50 && !stop.stop_requested(); ++i) {
                net::write(writer, net::buffer("x", 1));
                std::this_thread::sleep_for(10ms);
            }
        });
        const auto end = AdmissionClock::now() + 60ms;
        try {
            management_line(reader, 1024, end);
            throw Error("accepted incomplete management response");
        } catch (const Error& e) {
            auto now = AdmissionClock::now();
            check(S(e.what()) == "management response timeout" && now >= end && now < end + 300ms,
                  "management deadline");
        }
    }
}

static void failure_priority() {
    using namespace std::chrono_literals;
    // The child publishes its denial while retaining the cross-process ledger.
    // Error classification must not wait for it or for another local allocator.
    for (auto bytes : {0, 4096}) {
        Child holder;
        holder.start({"--ledger-lock"}, {{"SHARED", std::to_string(shared_memory.fd)},
                                         {"LOCK", std::to_string(shared_memory.lock)},
                                         {"SLOT", "0"}, {"DENIED", std::to_string(bytes)}});
        check(holder.line(2000) == "ready", "denial handshake");
        auto end = AdmissionClock::now() + 1s;
        for (bool cancel : {false, true}) {
            Child worker;
            worker.slot = 0;
            if (cancel) worker.cancelled = [end] { return AdmissionClock::now() >= end; };
            else worker.deadline = end;
            worker.pending = R"({"worker_failure":true})" "\n";
            expect_error(503, bytes ? "device_memory_limit" : "worker_execution_failed", [&] { worker.receive(); });
            worker.pending = R"({"worker_failure":true})" "\n";
            expect_error(503, bytes ? "device_memory_limit" : "invalid_worker_reply",
                         [&] { worker.receive(Child::ReplyPhase::startup); });
            int pair[2];
            check(socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0, "denial EOF socket");
            worker.fd = pair[0];
            ::close(pair[1]);
            expect_error(503, bytes ? "device_memory_limit" : "worker_exit", [&] { worker.line(); });
            expect_error(503, bytes ? "device_memory_limit" : "worker_exit", [&] { worker.require_quiet(); });
            worker.slot = 9;
            worker.pending = R"({"type":"speech.error","param":"voice"})" "\n";
            expect_error(bytes ? 503 : 400, bytes ? "device_memory_limit" : "invalid_request",
                         [&] { embedded::speech_event(worker); });
            // An interruption already observed before reading the reply wins.
            worker.pending = R"({"worker_failure":true})" "\n";
            if (cancel) worker.cancelled = [] { return true; };
            else worker.deadline = AdmissionClock::now();
            expect_error(cancel ? 499 : 504, cancel ? "cancelled" : "service_timeout", [&] { worker.receive(); });
        }
        check(AdmissionClock::now() < end, "failure lookup waited for the ledger");
        holder.close();
    }
    for (int i : {0, 9}) shared_memory.data->workers[i].record_denial(0);
}

static void worker_errors() {
    Child worker;
    worker.slot = 0;
    auto& denied = shared_memory.data->workers[0].denied;
    for (auto bytes : {0, 4096}) {
        denied = bytes;
        worker.pending = R"({"worker_failure":true})" "\n";
        expect_error(503, bytes ? "device_memory_limit" : "worker_execution_failed", [&] { worker.receive(); });
        check(worker.failure_code == S(bytes ? "device_memory_limit" : "worker_execution_failed"), "diagnostic code");

        worker.pending = R"({"worker_failure":true})" "\n";
        expect_error(503, bytes ? "device_memory_limit" : "invalid_worker_reply",
                     [&] { worker.receive(Child::ReplyPhase::startup); });
        check(worker.failure_code == S(bytes ? "device_memory_limit" : "invalid_worker_reply"), "startup diagnostic");

        int pair[2];
        check(socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0, "worker EOF socket");
        Child exited;
        exited.slot = 0;
        exited.fd = pair[0];
        ::close(pair[1]);
        try {
            exited.line();
            throw Error("accepted worker EOF");
        } catch (const Error& e) {
            check(e.status == 503 && e.code == exited.failure_code && (bytes || S(e.what()) == "worker read"),
                  "worker EOF classification");
        }
        check(exited.failure_code == S(bytes ? "device_memory_limit" : "worker_exit"), "EOF diagnostic");
    }
    denied = 0;
    int pair[2];
    check(socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0, "worker timeout socket");
    Child stalled;
    stalled.slot = 0;
    stalled.fd = pair[0];
    expect_error(503, "worker_timeout", [&] { stalled.line(0); });
    ::close(pair[1]);
    check(S(stalled.failure_code) == "worker_timeout", "timeout diagnostic");
    for (auto raw : {"{bad", R"({"cached":5,"cached":9})", R"([{"a":1,"\u0061":2}])"}) {
        worker.pending = S(raw) + "\n";
        expect_error(503, "invalid_worker_reply", [&] { worker.receive(); });
        check(S(worker.failure_code) == "invalid_worker_reply", "malformed worker diagnostic");
    }
    for (auto raw : {"true", "42", "{}", R"({"worker_failure":false})", "null"}) {
        worker.pending = S(raw) + "\n";
        expect_error(503, "invalid_worker_reply", [&] { worker.generation_part(false); });
    }
    for (bool prefill : {true, false}) {
        worker.pending = "\"\"\n";
        expect_error(503, "invalid_worker_reply", [&] { worker.generation_part(prefill); });
    }
    worker.pending = "\" \"\n";
    check(worker.generation_part(true) == " ", "whitespace is a valid text fragment");
    worker.pending = "null\n\"ok\"\n";
    expect_error(503, "invalid_worker_reply", [&] { worker.generation_part(true); });
    worker.slot = 9;
    auto& speech = shared_memory.data->workers[9];
    for (auto bytes : {4096, 0}) {
        speech.denied = bytes;
        worker.pending = R"({"type":"speech.error","message":"failure"})" "\n";
        expect_error(bytes ? 503 : 422, bytes ? "device_memory_limit" : "invalid_request", [&] {
            embedded::speech_event(worker);
        });
    }
    for (auto raw : {"[]", "{bad", "null", "{}", R"({"type":5})",
                     R"({"type":"speech.segment","text":"ok","start_us":-1,"start_us":0,"end_us":2})",
                     R"({"type":"speech.completed","data":{"a":1,"\u0061":2}})"}) {
        worker.pending = S(raw) + "\n";
        expect_error(503, "invalid_speech_event", [&] { embedded::speech_event(worker); });
    }
    expect_error(503, "device_memory_limit", [] {
        MediaEndpoints::checked(embedded::boundary<int>([] { check_device_budget(false); return 1; }));
    });
    expect_error(400, "invalid_request", [] { MediaEndpoints::checked(ks_next(nullptr)); });
}

#ifdef ENGINE_HAS_METAL_PROJECTION
static void image_failures(const KSModel& model) {
    using namespace std::chrono_literals;
    using Plan = engine::image::Plan;
    auto plan = std::make_shared<Plan>();
    plan->bytes = 4096;
    plan->verify = [](const auto&) {};
    auto run = [&](MediaEndpoints::Transfer transfer) {
        auto request = std::make_unique<KSPrepared>();
        request->image = plan;
        MediaEndpoints::run(request.release(), transfer);
    };
    const MediaEndpoints::Transfer transfer{[] {}, {}, 1s, 0ms, false};
    auto& image = shared_memory.data->workers[8];
    auto released = [&] {
        check(!runtime.media_busy[0] && !runtime.verifying_media[0] && !image.charge() && !image.denied && !runtime.queue.size(),
              "image reservation leaked");
    };
    shared_memory.slot = 8;
    for (int stage : {1, 2, 3}) {
        int calls = 0;
        bool interrupted = false;
        plan->verify = [&](const auto& probe) {
            if (++calls != stage) return;
            std::this_thread::sleep_for(40ms);
            try {
                probe();
            } catch (const Error& e) {
                interrupted = e.status == (stage == 1 ? 429 : 504);
                throw;
            }
            throw Error("verification ignored deadline");
        };
        expect_error(stage == 1 ? 429 : 504, stage == 1 ? "queue_timeout" : "service_timeout", [&] {
            run({[] {}, {}, stage == 1 ? 20ms : 1s, stage == 1 ? 0ms : 20ms, false});
        });
        check(interrupted, "image inventory not interrupted");
        released();
    }
    plan->verify = [](const auto&) {};
    auto blocked_image = [&](bool remote, bool disconnect) {
        std::binary_semaphore waiting{0}, done{0};
        std::atomic<bool> disconnected = false;
        auto connected = [&] {
            if (disconnected) throw Error("cancelled", 499, "cancelled");
        };
        int status = 0;
        S code;
        bool submitted = false;
        plan->execute = [&](auto) -> engine::image::Result {
            waiting.release();
            engine::runtime::DeviceTurn turn;
            submitted = true;
            return {};
        };
        std::jthread request;
        bool stopped;
        {
            Child holder;
            std::optional<engine::runtime::DeviceTurn> busy;
            if (remote) {
                holder.start({"--hold-turn"}, {{"LOCK", std::to_string(shared_memory.lock)}});
                check(holder.line(2000) == "held", "external device turn");
            } else {
                busy.emplace();
            }
            request = std::jthread([&] {
                try {
                    run({connected, {}, 1s, disconnect ? 0ms : 100ms, false});
                }
                catch (const Error& e) {
                    status = e.status;
                    code = e.code;
                }
                done.release();
            });
            check(waiting.try_acquire_for(2s), "image did not reach device turn");
            disconnected = disconnect;
            stopped = done.try_acquire_for(1s);
        }
        request.join();
        check(stopped && !submitted && status == (disconnect ? 499 : 504) &&
                  code == (disconnect ? "cancelled" : "service_timeout"),
              "aborted image waited for device or submitted work");
        released();
    };
    for (bool remote : {false, true}) {
        blocked_image(remote, false);
        blocked_image(remote, true);
    }
    plan->execute = [](auto) -> engine::image::Result {
        shared_memory.measure = []() -> uint64_t { return 17ULL << 30; };
        shared_memory.sample();
        throw Error("device overrun went undetected");
    };
    expect_error(503, "device_memory_limit", [&] { run(transfer); });
    shared_memory.measure = nullptr;
    released();

    plan->verify = [](const auto&) {
        if (runtime.media_busy[0]) {
            std::this_thread::sleep_for(40ms);
            throw Error("changed", 409, "model_changed");
        }
    };
    expect_error(504, "service_timeout", [&] { run({[] {}, {}, 1s, 5ms, false}); });
    expect_error(409, "model_changed", [&] { run(transfer); });
    released();

    // Simulate the previous image task releasing its slot after the snapshot changes.
    runtime.media_busy[0] = true;
    int polls = 0;
    bool stale = false;
    plan->verify = [&](const auto&) {
        if (stale) {
            check(!image.charge(), "stale model reserved before verification");
            throw Error("changed", 409, "model_changed");
        }
    };
    auto probe = [&] {
        if (++polls == 2) {
            stale = true;
            runtime.media_busy[0] = false;
        }
    };
    expect_error(409, "model_changed", [&] { run({probe, {}, 1s, 0ms, false}); });
    released();

    // Both successful and failed verification must yield to an expired queue deadline.
    auto& h = *shared_memory.data;
    auto& slot = runtime.slots[0];
    slot.model = model.model;
    h.workers[0].planned = h.device_limit - 1024;
    for (bool changed : {true, false}) {
        plan->verify = [changed](const auto&) {
            std::this_thread::sleep_for(40ms);
            if (changed) {
                throw Error("changed", 409, "model_changed");
            }
        };
        expect_error(429, "queue_timeout", [&] { run({[] {}, {}, 5ms, 0ms, false}); });
        check(slot.model == model.model && h.workers[0].planned == h.device_limit - 1024,
              "expired image evicted language slot");
        released();
    }
    h.workers[0] = {};
    slot.model.reset();

    // Keep the image turn, but allow speech to acquire its independent slot.
    std::binary_semaphore entered{0}, admitted{0};
    std::jthread speech([&] {
        if (!entered.try_acquire_for(2s)) {
            return;
        }
        runtime.admit_media(true, 0ms, [] {}, [&](const auto& validate, const auto&, const auto&) {
            validate();
            check(runtime.unavailable("@image", ""), "concurrent image verification");
        });
        std::lock_guard guard(runtime.mutex);
        runtime.media_busy[1] = false;
        admitted.release();
    });
    plan->verify = [&](const auto&) {
        entered.release();
        check(admitted.try_acquire_for(2s), "speech blocked by image verification");
        throw Error("changed", 409, "model_changed");
    };
    expect_error(409, "model_changed", [&] { run({[] {}, {}, 5s, 0ms, false}); });
    speech.join();
    released();

    // A slow inventory check must not shorten the permit lifetime. Revocation
    // during activation must win even when verification itself also fails.
    for (bool fail : {false, true}) {
        KSPrepared request;
        request.image = plan;
        AdmissionClock::time_point verified;
        plan->verify = [&](const auto&) {
            std::this_thread::sleep_for(10ms);
            verified = AdmissionClock::now();
        };
        auto ticket = ks_admit(&request, nullptr);
        check(ticket && ticket->limit >= verified + 60s, "image lifetime started before admission");
        plan->verify = [&](const auto&) {
            ks_cancel_prepared(&request);
            if (fail) {
                throw Error("changed", 409, "model_changed");
            }
        };
        check(!ks_begin(&request, ticket) && ks_error_code() == 499, "activation ignored cancellation");
        released();
        ks_permit_close(ticket);
    }

    // A half-close remains writable on this transport. After publication it
    // must stop forwarding, never turn the committed result into an SSE error.
    for (bool disconnect : {false, true}) {
        int pair[2];
        check(!socketpair(AF_UNIX, SOCK_STREAM, 0, pair), "media HTTP transport");
        net::io_context io;
        Socket server(io);
        server.assign(net::ip::tcp::v4(), pair[0]);
        Child client;
        client.fd = pair[1];
        MediaEndpoints api;
        auto& entry = api.registry["fixture"];
        entry.architecture = "Qwen-Image-2.1";
        entry.model = std::make_shared<KSModel>();
        bool published = false;
        entry.model->image.emplace().prepare = [&](auto request, bool, const auto&) {
            Plan result{};
            result.bytes = 4096;
            result.verify = [](const auto&) {};
            result.execute = [&, out = request.output](auto cb) {
                cb.progress(1, 1);
                cb.begin_publish();
                atomic(out / "png", "hello");
                published = true;
                if (disconnect) check(!shutdown(client.fd, SHUT_WR), "half-close");
                return engine::image::Result{out / "png", out / "json", 128, 128, false};
            };
            return result;
        };
        S body = R"({"model":"fixture","prompt":"hi","stream":true,"size":"128x128","steps":1})";
        auto request = "POST /v1/images/generations HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
                       "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
        check(write(client.fd, request.data(), request.size()) == ssize_t(request.size()), "media HTTP request");
        handle(std::move(server), api);
        S reply;
        char buffer[4096];
        for (;;) {
            const auto n = read(client.fd, buffer, sizeof(buffer));
            if (n < 0 && errno == EINTR) continue;
            check(n >= 0, "media HTTP reply");
            if (!n) break;
            reply.append(buffer, n);
        }
        check(published && reply.contains("event: image.progress") && !reply.contains("event: error") &&
                  reply.contains("event: image.completed") == !disconnect && reply.contains("aGVsbG8=") == !disconnect,
              "invalid post-publication delivery");
        released();
    }

    // Once publication wins, waiting for the producer must not turn a committed
    // result into a service timeout. The HTTP connection is still checked.
    plan->verify = [](const auto&) {};
    plan->execute = [](engine::image::Callbacks callbacks) -> engine::image::Result {
        callbacks.begin_publish();
        std::this_thread::sleep_for(80ms);
        return {};
    };
    for (bool disconnect : {false, true}) {
        auto request = std::make_unique<KSPrepared>();
        request->image = plan;
        const auto caller = std::this_thread::get_id();
        bool admitted = false;
        auto check_connection = [&] {
            if (std::this_thread::get_id() != caller) return;
            if (runtime.media_busy[0]) admitted = true;
            else if (admitted && disconnect) throw Error("disconnected", 499, "cancelled");
        };
        auto pull = [&] { return MediaEndpoints::run(request.release(), {check_connection, {}, 1s, 40ms, false}); };
        if (disconnect) expect_error(499, "cancelled", pull);
        else check(pull().at("type") == "image.completed", "committed image timed out");
        released();
    }

    // Run without the HTTP monitor so polling cannot hide a missed deadline.
    {
        KSPrepared request;
        request.image = plan;
        plan->verify = [](const auto&) {};
        bool published = false;
        plan->execute = [&](engine::image::Callbacks callbacks) -> engine::image::Result {
            callbacks.begin_publish();
            published = true;
            return {};
        };
        auto [ticket, end] = MediaEndpoints::admit(&request, {[] {}, {}, 1s, 3ms, false});
        auto g = ks_begin(&request, ticket);
        check(g && g->image->service_end == end, "image service deadline");
        std::this_thread::sleep_until(end);
        expect_error(504, "service_timeout", [&] { MediaEndpoints::checked(ks_next(g)); });
        check(!published, "late image publication");
        ks_generation_close(g);
        ks_permit_close(ticket);
        released();
    }

    // The step may complete after cancellation even if it checked at dispatch.
    for (bool cancel : {false, true}) {
        KSGeneration pending{};
        std::binary_semaphore started{0};
        plan->verify = [](const auto&) {};
        plan->execute = [&](engine::image::Callbacks callbacks) -> engine::image::Result {
            started.release();
            const auto limit = AdmissionClock::now() + 2s;
            if (cancel) {
                while (!callbacks.cancelled() && AdmissionClock::now() < limit) std::this_thread::sleep_for(1ms);
            } else {
                std::this_thread::sleep_until(pending.image->service_end);
            }
            callbacks.progress(1, 2);
            throw Error("continued after interrupted progress");
        };
        runtime.admit_media(false, 0ms, [] {}, [&](const auto& validate, const auto& verify, const auto& evict) {
            pending.image = std::make_unique<embedded::ImageTask>(plan, validate, verify, evict);
        });
        if (!cancel) pending.image->service_end = AdmissionClock::now() + 100ms;
        std::jthread interrupt([&] {
            if (cancel && started.try_acquire_for(2s)) ks_cancel(&pending);
        });
        check(!ks_next(&pending) && ks_error_code() == (cancel ? 499 : 504), "late progress escaped ks_next");
        interrupt.join();
        released();
    }
    // Check the actual HTTP emission callback as well as the internal pull.
    for (bool timeout : {false, true}) {
        unsigned emitted = 0;
        plan->execute = [](engine::image::Callbacks callbacks) -> engine::image::Result {
            std::this_thread::sleep_for(150ms);
            callbacks.progress(1, 2);
            callbacks.begin_publish();
            return {};
        };
        auto stream = [&] {
            auto emit = [&](const S& frame) {
                check(frame.starts_with("event: image.progress\ndata: ") && frame.ends_with("\n\n"), "progress SSE");
                ++emitted;
            };
            run({[] {}, emit, 1s, timeout ? 50ms : 0ms, true});
        };
        if (timeout) expect_error(504, "service_timeout", stream);
        else stream();
        check(emitted == (timeout ? 0u : 1u), "wrong progress count on HTTP stream");
        released();
    }

    // Expire the budget in the forwarding thread's post-pull probe, after a valid progress event.
    {
        const auto owner = std::this_thread::get_id();
        std::atomic<bool> ready{false};
        bool delayed = false, emitted = false;
        plan->execute = [&](engine::image::Callbacks callbacks) -> engine::image::Result {
            ready = true;
            callbacks.progress(1, 2);
            callbacks.begin_publish();
            return {};
        };
        auto probe = [&] {
            if (std::this_thread::get_id() == owner && ready && !delayed) {
                delayed = true;
                std::this_thread::sleep_for(150ms);
            }
        };
        expect_error(504, "service_timeout", [&] {
            run({probe, [&](const S&) { emitted = true; }, 1s, 100ms, true});
        });
        check(delayed && !emitted, "late HTTP progress");
        released();
    }

    // Hold the worker at the final identity check until cancellation wins.
    std::binary_semaphore verifying{0};
    bool published = false;
    plan->verify = [](const auto&) {};
    plan->execute = [&](engine::image::Callbacks callbacks) -> engine::image::Result {
        verifying.release();
        const auto until = AdmissionClock::now() + 2s;
        while (!callbacks.cancelled() && AdmissionClock::now() < until) {
            std::this_thread::sleep_for(1ms);
        }
        callbacks.begin_publish();
        published = true;
        return {};
    };
    KSGeneration generation{};
    runtime.admit_media(false, 0ms, [] {}, [&](const auto& validate, const auto& verify_model, const auto& evict) {
        generation.image = std::make_unique<embedded::ImageTask>(plan, validate, verify_model, evict);
    });
    std::jthread cancel([&] {
        if (verifying.try_acquire_for(2s)) {
            ks_cancel(&generation);
        }
    });
    auto result = ks_next(&generation);
    cancel.join();
    check(!result && ks_error_code() == 499 && !published, "cancelled image was published");
    released();
}
#endif

static void qwen_speech_options() {
    using embedded::QwenSpeechOptions;
    for (S tag : {"zh", "ZH_hans_CN", "es-419", "sl-rozaj-biske-1994", "de-CH-1901", "zh-cmn-Hans-CN",
                  "en-US-u-ca-gregory-x-test", "zh-a-12-b-34", "x-private", "en-GB-oed", "i-klingon"}) {
        check(ks_speech_locale(tag.data(), tag.size()), "valid speech locale " + tag);
    }
    MediaEndpoints endpoints;
    for (const auto& [code, name] : ks_speech_languages) {
        for (auto suffix : {"-", "_", "__CN", "--CN", "-!!!", "-😀", "-a", "-123456789", "-CN CN",
                            "-x", "-a-b", "-a-foo-A-bar", "-abcde-ABCDE", "-US-CN", "-1234-1234"}) {
            const auto tag = S(code) + suffix;
            check(!ks_speech_locale(tag.data(), tag.size()), "invalid locale accepted " + tag);
            for (auto path : {"/v1/audio/speech", "/v1/audio/transcriptions"}) {
                try {
                    endpoints.handle(path, O{{"model", "missing"}, {"language", tag}}, {});
                    throw std::runtime_error("invalid HTTP locale accepted");
                } catch (const Error& e) {
                    check(e.status == 400 && e.param == "language", "speech locale error field");
                }
            }
        }
    }
    O talker{{"codec_language_id", O{{"chinese", 2055}}}, {"spk_id", O{{"Serena", 3066}, {"Vivian", 3065}}}};
    for (bool base : {false, true}) {
        QwenSpeechOptions options(talker, base);
        check(options.language("ZH-CN") == "chinese" && options.language("zh_Hans_CN") == "chinese",
              "configured TTS language");
        expect_error(400, "invalid_request", [&] { options.language("zh--CN"); });
        expect_error(400, "invalid_request", [&] { options.language("en-US"); });
        if (base) {
            check(options.voices.empty(), "Base advertised preset voices");
        } else {
            check(options.voices == A{"Serena", "Vivian"} && options.voice("Serena") == "Serena" &&
                      options.voice("sERENA") == "Serena" && options.voice("") == "Vivian",
                  "lost configured TTS voice spelling");
        }
    }
    for (auto name : {"clone", "ClOnE", "serena", "\u3000"}) {
        auto bad = talker;
        bad.at("spk_id").as_object()[name] = 1;
        expect_error(400, "invalid_request", [&] { QwenSpeechOptions options(bad, false); });
    }
    expect_error(400, "invalid_request", [] { embedded::QwenSpeech::talker_config({}); });
    for (const auto& codes : A{nullptr, O{}, O{{"unknown", 2050}}}) {
        expect_error(400, "invalid_request", [&] {
            QwenSpeechOptions options(O{{"codec_language_id", codes}}, true);
        });
    }
    for (const auto& id : A{-1, 3072, 1.5, false, "2055"}) {
        talker.at("codec_language_id").as_object()["english"] = id;
        expect_error(400, "invalid_request", [&] { QwenSpeechOptions options(talker, true); });
    }
}

static void speech_formats() {
    auto invalid = [](const O& event, bool recognize = true, bool clone = false) {
        expect_error(503, "invalid_speech_event", [&] { embedded::speech_ready(event, recognize, clone); });
    };
    const O ready{{"type", "ready"}, {"sample_rate", 8000}, {"frames", 4800000}, {"channels", 2}};
    check(embedded::speech_ready(ready, true, false).audio_frames == 4800000, "ten minute ASR");
    for (const auto& [key, value] : O{{"frames", 4800001}, {"sample_rate", 0}, {"channels", 3}}) {
        auto bad = ready;
        bad[key] = value;
        invalid(bad);
        bad.erase(key);
        invalid(bad);
    }
    for (const V& value : A{0, -1, 1.5, "2", UINT64_MAX}) {
        auto bad = ready;
        bad["frames"] = value;
        invalid(bad);
    }
    for (const V& value : A{42, nullptr, "", " ", "\u3000", "\v\f\u00a0\u2003\u2028", S("a\0b", 3)}) {
        invalid(O{{"type", "ready"}, {"voice", value}}, false);
    }
    embedded::speech_ready(O{{"type", "ready"}, {"voice", "\u3000音色 A\u3000"}}, false, false);
    for (auto invalid : {"a\xff", "a\xc0\x80", "a\xed\xa0\x80", "a\xf4\x90\x80\x80", "a\xe4\xb8", "\u3000"}) {
        expect_error(400, "invalid_request", [&] {
            embedded::SpeechPlan plan("", KS_SPEECH_SYNTHESIZE, invalid, "en", "", 1, "", nullptr);
        });
    }
    auto clone = ready;
    clone["voice"] = "clone";
    for (int frames : {7999, 8000, 240000, 240001}) {
        clone["frames"] = frames;
        if (frames == 7999 || frames == 240001) {
            invalid(clone, false, true);
        } else {
            check(embedded::speech_ready(clone, false, true).sample_rate == 8000, "clone duration");
        }
    }
    O params{{"type", "speech.prepared"}, {"mode", "icl-auto"}, {"transcript", "text"}};
    check(embedded::clone_mode(params, {}) == "icl-auto", "automatic mode");
    expect_error(503, "invalid_speech_event", [&] { embedded::clone_mode(params, O{{"transcript", "text"}}); });
    auto blank = params;
    blank["transcript"] = "\u3000";
    expect_error(503, "invalid_speech_event", [&] { embedded::clone_mode(blank, {}); });
    params["mode"] = "x-vector";
    expect_error(503, "invalid_speech_event", [&] { embedded::clone_mode(params, {}); });
}

static int speech_worker(const S& scenario) {
    S line;
    if (!std::getline(std::cin, line)) return 1;
    if (scenario == "probe-wait") {
        atomic(std::getenv("KS_TEST_STARTED"), "ready");
        std::this_thread::sleep_for(std::chrono::seconds(3));
        return 1;
    }
    if (scenario == "probe-stall") {
        std::cout << "bad" << std::endl;
        std::this_thread::sleep_for(std::chrono::seconds(2));
        return 0;
    }
    const S voice = scenario == "changed" ? "other" : scenario == "probe-blank" ? "\u3000" : "test";
    O fields{{"type", "ready"}, {"voice", voice}};
    if (scenario == "extra") fields["path"] = "/private/ignored";
    if (scenario.starts_with("asr")) {
        fields = {{"type", "ready"}, {"sample_rate", 24000}, {"channels", 1}, {"frames", 24000}};
        if (scenario == "asr-extra") fields["transcript"] = "ignored";
        if (scenario == "asr-rate") fields["sample_rate"] = 16000;
        if (scenario == "asr-channels") fields["channels"] = 2;
        if (scenario == "asr-frames") fields["frames"] = 24001;
    }
    const S ready = serialize(fields);
    const S pcm = R"({"type":"speech.audio","format":"pcm_s16le","sample_rate":24000,"channels":1,)"
                  R"("frames":1,"start_frame":0,"audio":"AAA="})";
    const S end = R"({"type":"speech.completed","voice":"test","frames":1,"channels":1,"sample_rate":24000})";
    std::cout << ready;
    if (scenario == "probe") std::cout << "\n{bad";
    if (scenario == "early") std::cout << "\n" << pcm;
    std::cout << std::endl;
    if (!std::getline(std::cin, line)) return scenario == "probe-exit" ? 1 : 0;
    if (line != "begin") return 1;
    if (scenario.starts_with("asr")) {
        std::cout << R"({"type":"speech.completed","text":""})" << std::endl;
        return 0;
    }
    if (scenario != "early") std::cout << pcm << '\n';
    std::cout << end << std::endl;
    if (scenario == "tail") std::cout << "{bad" << std::endl;
    if (scenario == "late") {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        std::cout << "{" << std::flush;
    }
    return scenario == "exit" ? 1 : 0;
}

static void model_load_boundaries() {
    using namespace std::chrono_literals;
    Temp tmp;
    auto file = tmp.path / "model.safetensors";
    atomic(file, S(4 << 20, 'x'));
    auto cancel = [] { throw Error("disconnected", 499, "cancelled"); };
    auto files = inventory(tmp.path);
    unsigned checks = 0;
    expect_error(499, "cancelled", [&] {
        inventory(tmp.path, [&] { if (++checks == 2) cancel(); });
    });
    checks = 0;
    expect_error(499, "cancelled", [&] {
        hash_file(file, [&] { if (++checks == 3) cancel(); });
    });
    auto manifest = seal(tmp.path, files);
    check(manifest == seal(tmp.path, files, &manifest, [] {}), "probe changed checkpoint identity");

    // Keep the owner inside the global descriptor lock until the waiter has left.
    std::binary_semaphore held{0}, release{0};
    auto owner = std::async(std::launch::async, [&] {
        unsigned calls = 0;
        expect_error(499, "cancelled", [&] {
            Model::resolve({{"path", tmp.path.string()}}, [&] {
                if (++calls == 2) {
                    held.release();
                    check(release.try_acquire_for(3s), "descriptor owner stuck");
                    cancel();
                }
            });
        });
    });
    check(held.try_acquire_for(2s), "descriptor lock not acquired");
    auto wait = [&](auto load, auto unlock) {
        auto waiter = std::async(std::launch::async, [&] {
            unsigned calls = 0;
            expect_error(499, "cancelled", [&] { load([&] { if (++calls >= 2) cancel(); }); });
        });
        const bool exited = waiter.wait_for(1s) == std::future_status::ready;
        unlock(); // A failing regression must not block the future destructor.
        check(exited, "disconnect waited for model lock");
        waiter.get();
    };
    wait([&](auto probe) { Model::resolve({}, probe); }, [&] { release.release(); });
    owner.get();

    MediaEndpoints media;
    auto& entry = media.registry["fixture"];
    entry.architecture = "Qwen-Image-2.1";
    entry.path = tmp.path;
    for (bool warm : {false, true}) {
        if (warm) entry.model = std::make_shared<KSModel>();
        auto original = entry.model;
        std::unique_lock guard(entry.mutex);
        wait([&](auto probe) { media.load("fixture", probe); }, [&] { guard.unlock(); });
        check(entry.model == original, "waiter changed shared model");
        if (warm) check(media.load("fixture") == original, "warm model lost");
    }
    entry.model.reset();
    // A broken checkpoint must not hide a disconnect during the failing open.
    checks = 0;
    expect_error(499, "cancelled", [&] {
        media.load("fixture", [&] { if (++checks >= 3) cancel(); });
    });
    check(!entry.loaded && !entry.model, "published failed load");
    expect_error(400, "invalid_request", [&] { media.load("fixture"); });

    for (bool connected : {false, true}) {
        MediaControl control;
        bool resolved = false;
        control.cancelled = [&] { return !connected && resolved; };
        expect_error(connected ? 503 : 499, connected ? "invalid_registration" : "cancelled", [&] {
            Request r({{"model", "fixture"}, {"input", "hi"}}, false, false, {}, control,
                      [&](const S&, const S&) -> image_grid::VisionProfile {
                          resolved = true;
                          throw Error("snapshot", 503, "invalid_registration");
                      });
        });
    }
}

static void http_delivery_boundaries() {
    using namespace std::chrono_literals;
    for (bool chat : {false, true}) {
        O body{{"model", "fixture"}, {"stream", true}};
        if (chat) {
            body["messages"] = A{O{{"role", "user"}, {"content", "hello"}}};
            body["stream_options"] = O{{"include_usage", true}};
        } else {
            body["input"] = "hello";
        }
        for (bool during : {false, true}) {
            bool resolved = false;
            MediaControl control;
            control.cancelled = [&] { return !during || resolved; };
            expect_error(499, "cancelled", [&] {
                Request request(body, chat, false, {}, control, [&](const S&, const S&) {
                    resolved = true;
                    return image_grid::VisionProfile{};
                });
            });
            check(resolved == during, "resolution continued after disconnect");
        }

        Request request(body, chat, false);
        {
            O event{{"type", "speech.segment"}, {"text", S(1 << 20, 'x')}};
            auto interrupt = [n = 0]() mutable {
                if (++n == 3) throw ClientDisconnected{};
            };
            Output out{request, [](O) {}, 4, 0};
            Child worker;
            expect_error(499, "cancelled", [&] {
                worker.deliver_response([&] { text_frame(out, event, AdmissionClock::time_point::max(), interrupt); });
            });
            check(S(worker.failure_code) == "cancelled" && !out.terminal, "lost encoding disconnect");
            expect_error(499, "cancelled", [&] { MediaEndpoints::sse(event, interrupt); });
            int checks = 0;
            const auto end = AdmissionClock::now() + 20ms;
            expect_error(504, "service_timeout", [&] {
                text_frame(out, event, end, [&] {
                    if (++checks == 2) std::this_thread::sleep_until(end);
                });
            });
            check(checks == 2 && !out.terminal, "continued encoding after timeout");
            out.terminal = true;
            auto prefix = chat ? "data: " : "event: speech.segment\ndata: ";
            check(text_frame(out, event, AdmissionClock::now()) == prefix + serialize(event) + "\n\n",
                  "changed committed frame");
        }
        // Move the deadline across each write, including the first and final frames.
        for (int expire = 0; expire <= (chat ? 3 : 8); ++expire) {
            auto deadline = AdmissionClock::time_point::max();
            A sent;
            Output out{request, [&](O data) {
                if (int(sent.size()) == expire) deadline = AdmissionClock::now();
                auto frame = text_frame(out, data, deadline);
                check(frame.ends_with("\n\n"), "bad SSE frame");
                if (!chat) check(data.at("sequence_number").to_number<size_t>() == sent.size(), "SSE sequence gap");
                sent.emplace_back(std::move(data));
            }, 4, 0};
            auto deliver = [&] {
                out.start();
                out.push("hello");
                out.finish(2, true);
            };
            if (chat && expire == 3) {
                deliver();
                out.failed({});
                check(out.terminal && sent.size() == 4 && sent.back().at("choices").as_array().empty(),
                      "lost usage after committed finish_reason");
                continue;
            }
            Child worker;
            expect_error(504, "service_timeout", [&] { worker.deliver_response(deliver); });
            check(S(worker.failure_code) == "service_timeout", "lost delivery timeout diagnostic");
            check(!out.terminal && int(sent.size()) == expire, "late SSE frame");
            out.failed({{"code", "service_timeout"}});
            out.failed({});
            check(out.terminal && int(sent.size()) == expire + 1, "missing or duplicate failure");
            if (chat) {
                check(sent.back().at("error").at("code") == "service_timeout", "Chat failure");
            } else {
                auto& response = sent.back().at("response");
                check(response.at("status") == "failed", "Responses failure");
                auto& items = response.at("output").as_array();
                check(expire < 5 ? items.empty() : items.size() == 1 && items.at(0).at("status") == "incomplete" &&
                          items.at(0).at("content").at(0).at("text") == "hello", "failed response text");
            }
        }
    }
#ifdef ENGINE_HAS_METAL_PROJECTION
    MediaEndpoints media;
    auto& entry = media.registry["fixture"];
    entry.architecture = "Qwen-Image-2.1";
    entry.model = std::make_shared<KSModel>();
    auto& image = entry.model->image.emplace();
    for (bool edit : {false, true}) {
        for (bool during : {false, true}) {
            bool started = false, finished = false;
            image.prepare = [&](auto, bool editing, const auto& probe) {
                check(editing == edit, "image mode");
                started = true;
                probe();
                finished = true;
                return engine::image::Plan{};
            };
            O body{{"model", "fixture"}, {"prompt", "test"}};
            if (edit) body["image"] = "AAA=";
            auto connected = [&] {
                if (!during || started) throw Error("disconnected", 499, "cancelled");
            };
            expect_error(499, "cancelled", [&] {
                media.handle(edit ? "/v1/images/edits" : "/v1/images/generations", body, {connected, {}, 1s, 1s, false});
            });
            check(started == during && !finished && !runtime.media_busy[0] && !shared_memory.data->workers[8].charge(),
                  "disconnected image preparation");
        }
    }
#endif
}

static void client_boundaries() {
    using namespace std::chrono_literals;
    int pair[2];
    check(socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0, "client transport");
    Child client, server;
    client.fd = pair[0];
    server.fd = pair[1];
    check_client(server.fd);
    int attempts = 0;
    auto ready = probe_io([&] {
        if (++attempts <= 2) {
            errno = EINTR;
            return -1;
        }
        return 1;
    });
    check(ready == 1 && attempts == 3, "interrupted connection probe");
    client.send("GET /v1/models HTTP/1.1");
    check_client(server.fd);
    check_client(server.fd);
    check(server.line(1000) == "GET /v1/models HTTP/1.1", "client probe consumed request");
    client.close();
    expect_error(499, "cancelled", [&] { check_client(server.fd); });

    // Disconnect only after the pre-admission worker has received its request.
    Temp tmp;
    auto marker = tmp.path / "started";
    MediaEndpoints media;
    auto& entry = media.registry["fixture"];
    entry.architecture = "system";
    entry.model = std::make_shared<KSModel>();
    entry.model->speech = opt.exe;
    check(!setenv("KS_TEST_STARTED", marker.c_str(), 1) && !setenv("KS_TEST_SPEECH", "probe-wait", 1), "probe setup");
    for (bool asr : {false, true}) {
        check(socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0, "preparation transport");
        server.close();
        client.fd = pair[0];
        server.fd = pair[1];
        auto connected = [&] {
            if (fs::exists(marker)) client.close();
            check_client(server.fd);
        };
        const auto start = AdmissionClock::now();
        expect_error(499, "cancelled", [&] {
            O body{{"model", "fixture"}, {asr ? "file" : "input", asr ? "AAA=" : "hello"}};
            media.handle(asr ? "/v1/audio/transcriptions" : "/v1/audio/speech", body, {connected, {}, 1ms, 1ms, false});
        });
        check(fs::remove(marker) && AdmissionClock::now() - start < 2s && waitpid(-1, nullptr, WNOHANG) == -1 &&
                  errno == ECHILD && !runtime.media_busy[1] && !shared_memory.data->workers[9].charge(),
              "disconnected speech preparation not reaped");
    }
    unsetenv("KS_TEST_STARTED");
    unsetenv("KS_TEST_SPEECH");
}

static void speech_boundaries() {
    using namespace std::chrono_literals;
    Temp tmp;
    auto trial = [&](S scenario) {
        auto wav = tmp.path / (scenario + ".wav");
        auto run = [&] {
            check(!setenv("KS_TEST_SPEECH", scenario.starts_with("probe") ? scenario.c_str() : "ok", 1), "probe");
            auto plan = std::make_shared<embedded::SpeechPlan>(
                opt.exe, KS_SPEECH_SYNTHESIZE, "hello", "en", "test", 1, wav.string(), nullptr);
            check(!scenario.starts_with("probe"), "accepted invalid probe");
            check(!setenv("KS_TEST_SPEECH", scenario.c_str(), 1), "execution");
            std::unique_ptr<embedded::SpeechTask> task;
            runtime.admit_media(true, 0ms, [] {}, [&](const auto& validate, const auto& verify, const auto& evict) {
                task = std::make_unique<embedded::SpeechTask>(plan, validate, verify, evict);
            });
            check(j::parse(task->next()).at("type") == "speech.completed", "missing speech completion");
        };
        if (scenario == "ok" || scenario == "extra") {
            run();
            check(fs::file_size(wav) == 46, "missing WAV");
        } else {
            expect_error(503, "invalid_speech_event", run);
            check(!fs::exists(wav), "published invalid WAV");
        }
        unsetenv("KS_TEST_SPEECH");
        check(!runtime.media_busy[1] && !shared_memory.data->workers[9].charge(), "speech reservation leaked");
    };
    const auto start = AdmissionClock::now();
    trial("probe-stall");
    check(AdmissionClock::now() - start < 1s && waitpid(-1, nullptr, WNOHANG) == -1 && errno == ECHILD,
          "invalid speech probe not promptly reaped");
    for (auto scenario : {"probe", "probe-exit", "probe-blank", "changed", "early", "tail", "late", "exit", "extra", "ok"}) {
        trial(scenario);
    }

    auto source = tmp.path / "ok.wav";
    for (S scenario : {"asr-extra", "asr-rate", "asr-channels", "asr-frames"}) {
        check(!setenv("KS_TEST_SPEECH", "asr", 1), "ASR probe");
        auto plan = std::make_shared<embedded::SpeechPlan>(
            opt.exe, KS_SPEECH_RECOGNIZE, source.c_str(), "en", "", 1, "", nullptr);
        check(!setenv("KS_TEST_SPEECH", scenario.c_str(), 1), "ASR execution");
        std::unique_ptr<embedded::SpeechTask> task;
        runtime.admit_media(true, 0ms, [] {}, [&](const auto& validate, const auto& verify, const auto& evict) {
            task = std::make_unique<embedded::SpeechTask>(plan, validate, verify, evict);
        });
        if (scenario == "asr-extra") {
            check(j::parse(task->next()).at("text") == "", "ASR ready metadata");
        } else {
            expect_error(409, "invalid_request", [&] { task->next(); });
        }
        unsetenv("KS_TEST_SPEECH");
        check(!runtime.media_busy[1], "ASR reservation leaked");
    }

    for (bool asr : {false, true}) {
        check(!setenv("KS_TEST_SPEECH", asr ? "asr" : "ok", 1), "speech stream probe");
        auto plan = std::make_shared<embedded::SpeechPlan>(
            opt.exe, asr ? KS_SPEECH_RECOGNIZE : KS_SPEECH_SYNTHESIZE,
            asr ? source.c_str() : "hello", "en", asr ? "" : "test", 1, "", nullptr);
        unsetenv("KS_TEST_SPEECH");
        {
            KSPrepared input;
            input.speech = plan;
            auto permit = ks_admit(&input, nullptr);
            auto generation = ks_begin(&input, permit);
            check(generation, "speech permit");
            // A failed spawn would mask the service deadline with 503.
            auto executable = std::exchange(plan->worker, (tmp.path / "absent").string());
            generation->speech->service_end = AdmissionClock::now();
            check(!ks_next(generation) && ks_error_code() == 504, "expired speech attempted spawn");
            plan->worker = executable;
            ks_generation_close(generation);
            ks_permit_close(permit);
            check(!runtime.media_busy[1], "expired speech retained slot");
        }
        for (S scenario : {"active", "timeout", "cancel"}) {
            KSGeneration generation{};
            runtime.admit_media(true, 0ms, [] {}, [&](const auto& validate, const auto& verify, const auto& evict) {
                generation.speech = std::make_unique<embedded::SpeechTask>(plan, validate, verify, evict);
            });
            auto& task = *generation.speech;
            task.output = &task.child;
            task.child.pending =
                asr ? R"({"type":"speech.segment","text":"ok","start_us":0,"end_us":1})"
                    : R"({"type":"speech.audio","format":"pcm_s16le","sample_rate":24000,"channels":1,)"
                      R"("frames":1,"start_frame":0,"audio":"AAA="})";
            task.child.pending += '\n';
            // Leave transport usable and expire only the delivery budget, without a timing race.
            std::binary_semaphore reading{0};
            task.child.cancelled = [&] {
                if (scenario == "timeout") task.service_end = AdmissionClock::now();
                if (scenario == "cancel") {
                    reading.release();
                    const auto limit = AdmissionClock::now() + 2s;
                    while (!task.cancelled && AdmissionClock::now() < limit) std::this_thread::yield();
                }
                return false;
            };
            std::jthread interrupt([&] {
                if (scenario == "cancel" && reading.try_acquire_for(2s)) ks_cancel(&generation);
            });
            auto line = ks_next(&generation);
            if (scenario == "active") {
                check(line && j::parse(line).at("type") == (asr ? "speech.segment" : "speech.audio"), "missing event");
                ks_cancel(&generation);
            } else {
                check(!line && ks_error_code() == (scenario == "cancel" ? 499 : 504), "late speech event");
            }
            interrupt.join();
            check(!runtime.media_busy[1] && !shared_memory.data->workers[9].charge(), "speech stream leaked");
        }
    }

    int pair[2];
    check(socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0, "resident speech transport");
    Child worker, peer;
    worker.fd = pair[0];
    peer.fd = pair[1];
    embedded::finish_speech_worker(worker, true);
    peer.send("{bad");
    expect_error(503, "invalid_speech_event", [&] {
        embedded::speech_transport([&] { worker.send("next"); });
    });
    expect_error(503, "invalid_speech_event", [&] { embedded::finish_speech_worker(worker, true); });
}

// Keep the real header and offsets but use a sparse payload. Opening a bad
// snapshot must fail on the schema before hashing or running any weights.
static void speech_snapshot_checks(const P& root) {
    MediaEndpoints media;
    auto& entry = media.registry["voice"];
    entry.path = root;
    entry.architecture = "Qwen3-TTS";
    const auto caller = std::this_thread::get_id();
    unsigned checks = 0;
    expect_error(499, "cancelled", [&] {
        media.load("voice", [&] {
            check(std::this_thread::get_id() == caller, "connection probed from codec thread");
            if (++checks >= 256) throw Error("disconnected", 499, "cancelled");
        });
    });
    check(!entry.loaded && !entry.model, "published interrupted speech manifest");
    Temp tmp;
    for (const auto& file : fs::directory_iterator(fs::absolute(root))) {
        const auto name = file.path().filename();
        if (name != "model.safetensors" && name != "vocab.json") {
            fs::create_symlink(file.path(), tmp.path / name);
        }
    }
    const auto config = object(root / "config.json");
    auto reject = [&](const S& reason) {
        try {
            embedded::QwenSpeech bad(tmp.path, config, "");
        } catch (const Error& e) {
            check(e.status == 400 && e.code == "invalid_request" && S(e.what()).contains(reason),
                  "unexpected snapshot failure: "s + e.what());
            return;
        }
        throw Error("accepted invalid speech snapshot: " + reason);
    };
    const auto source = root / "model.safetensors", target = tmp.path / "model.safetensors";
    const auto size = fs::file_size(source);
    std::ifstream input(source, std::ios::binary);
    uint64_t length = 0;
    check(input.read(reinterpret_cast<char*>(&length), sizeof length) && length <= (64ULL << 20), "speech header");
    S header(length, 0);
    check(bool(input.read(header.data(), length)), "speech header read");
    auto write = [&](const O& tensors) {
        S json = serialize(tensors);
        json.append((8 - json.size() % 8) % 8, ' ');
        const uint64_t bytes = json.size();
        std::ofstream out(target, std::ios::binary);
        out.write(reinterpret_cast<const char*>(&bytes), sizeof bytes);
        out << json;
        out.close();
        check(bool(out), "speech header write");
        fs::resize_file(target, size - length + bytes);
    };
    auto tensors = j::parse(header).as_object();
    write(tensors);
    atomic(tmp.path / "vocab.json", "{}");
    reject("vocabulary");
    fs::create_symlink(fs::absolute(root / "vocab.json"), tmp.path / "valid-vocab");
    fs::rename(tmp.path / "valid-vocab", tmp.path / "vocab.json");

    for (const S key : {"talker.model.text_embedding.weight", "talker.code_predictor.lm_head.14.weight"}) {
        auto renamed = tensors;
        renamed["talker.model.unknown.weight"] = tensors.at(key);
        renamed.erase(key);
        write(renamed);
        reject(key);
    }
    const S codec = "talker.model.codec_embedding.weight";
    tensors.at(codec).as_object()["shape"] = A{2048, 3072};
    write(tensors);
    reject(codec);
}

// Reserve real CustomVoice plans, simulating completion without launching a GPU worker.
static ks::O fixture_pcm(unsigned frames) {
    using namespace ks;
    return {{"type", "speech.audio"}, {"format", "pcm_s16le"}, {"channels", 1},
            {"sample_rate", 24000}, {"start_frame", 0}, {"frames", frames}, {"audio", base64(S(frames * 2, 0), false)}};
}

static void speech_release(const ks::P& root, const KSModel& model) {
    using namespace ks;
    using namespace std::chrono_literals;
    auto speech = std::make_shared<embedded::QwenSpeech>(root, object(root / "config.json"), opt.exe);
    auto plan = std::make_shared<embedded::SpeechPlan>("", KS_SPEECH_SYNTHESIZE, "test", "en", "", 1, "", speech);
    auto reserve = [&] {
        std::unique_ptr<embedded::SpeechTask> task;
        runtime.admit_media(true, 0ms, [] {}, [&](const auto& validate, const auto& verify_model, const auto& evict) {
            task = std::make_unique<embedded::SpeechTask>(plan, validate, verify_model, evict);
        });
        {
            std::unique_lock lock(runtime.mutex);
            check(!evict_idle_speech(lock), "evicted active speech");
        }
        return task;
    };
    Temp tmp;
    auto wav = tmp.path / "output.wav";
    fs::create_symlink(tmp.path / "missing", wav);
    expect_error(400, "invalid_request", [&] {
        embedded::SpeechPlan bad("", KS_SPEECH_SYNTHESIZE, "test", "en", "", 1, wav.string(), speech);
    });
    check(fs::is_symlink(wav), "dangling output replaced");
    {
        embedded::WaveFile file;
        auto output = tmp.path / "late.wav";
        file.append(output, S(2, 0));
        std::atomic<bool> cancelled{false};
        expect_error(504, "service_timeout", [&] {
            file.publish(output, 1, 24000, cancelled, AdmissionClock::now());
        });
        check(!fs::exists(output), "late WAV publication");
    }
    {
        KSPrepared request;
        request.speech = plan;
        auto files = speech->mainFiles;
        auto& h = *shared_memory.data;
        auto& slot = runtime.slots[0];
        slot.model = model.model;
        h.workers[0].planned = h.device_limit - 1024;
        speech->mainFiles.clear();
        check(!ks_admit(&request, nullptr) && ks_error_code() == 409, "admitted stale TTS");
        check(!runtime.verifying_media[1] && !runtime.media_busy[1], "stale TTS blocked admission");
        check(slot.model == model.model && h.workers[0].planned == h.device_limit - 1024,
              "stale TTS evicted language worker");
        slot.model.reset();
        h.workers[0] = {};
        speech->mainFiles = files;
        auto ticket = ks_admit(&request, nullptr);
        check(ticket, "speech permit");
        speech->mainFiles.clear();
        check(!ks_begin(&request, ticket) && ks_error_code() == 409, "activated stale TTS");
        check(!runtime.media_busy[1] && !shared_memory.data->workers[9].charge(), "stale TTS leaked slot");
        ks_permit_close(ticket);
        speech->mainFiles = files;
    }
    const O pcm{{"type", "speech.audio"}, {"format", "pcm_s16le"}, {"channels", 1},
                {"sample_rate", 24000}, {"start_frame", 0}, {"frames", 1}, {"audio", "AAA="}};
    for (const auto& [key, value] : O{{"channels", 2}, {"sample_rate", 0}, {"format", "float32"},
                                      {"start_frame", 1}, {"frames", 1.5}, {"audio", "AAB="}}) {
        auto bad = pcm;
        bad[key] = value;
        Child worker;
        worker.pending = serialize(bad) + "\n";
        KSGeneration generation{};
        generation.speech = reserve();
        generation.speech->output = &worker;
        expect_error(503, "invalid_speech_audio", [&] { MediaEndpoints::checked(ks_next(&generation)); });
        check(!runtime.media_busy[1] && !shared_memory.data->workers[9].charge(), "invalid audio leaked reservation");
    }
    {
        Child worker;
        worker.pending = R"({"type":"speech.error","code":"invalid_speech_audio"})" "\n";
        plan->output = tmp.path / "invalid-reference.wav";
        KSGeneration generation{};
        generation.speech = reserve();
        generation.speech->output = &worker;
        generation.speech->wave = std::make_unique<embedded::WaveFile>();
        expect_error(503, "invalid_speech_audio", [&] { MediaEndpoints::checked(ks_next(&generation)); });
        check(!fs::exists(plan->output) && !runtime.media_busy[1] && !shared_memory.data->workers[9].charge(),
              "invalid reference published WAV or retained speech slot");
        plan->output.clear();
    }
    // The final legal sample may stream. Reject the next chunk before delivery or WAV append.
    for (bool file : {false, true}) {
        constexpr unsigned limit = 8191 * 1920;
        auto last = pcm, over = pcm;
        last["start_frame"] = limit - 1;
        over["start_frame"] = limit;
        Child worker;
        worker.pending = serialize(last) + "\n" + serialize(over) + "\n";
        auto task = reserve();
        task->frames = limit - 1;
        task->output = &worker;
        if (file) {
            plan->output = tmp.path / "over.wav";
            task->wave = std::make_unique<embedded::WaveFile>();
        } else {
            check(j::parse(task->next()) == last, "last legal Qwen sample");
        }
        expect_error(503, "invalid_speech_audio", [&] { task->next(); });
        check(task->frames == limit && !runtime.media_busy[1] && !fs::exists(plan->output), "oversized Qwen stream");
        plan->output.clear();
    }
    // Supply worker events directly, without depending on installed ASR assets.
    plan->qwen.reset();
    for (bool missing : {false, true}) {
        O end{{"type", "speech.completed"}, {"frames", 1}, {"sample_rate", 24000}, {"channels", 1}};
        if (!missing) {
            end["voice"] = "wrong";
        }
        Child worker;
        worker.pending = serialize(pcm) + "\n" + serialize(end) + "\n";
        plan->output = tmp.path / "system.wav";
        auto task = reserve();
        task->output = &worker;
        task->wave = std::make_unique<embedded::WaveFile>();
        expect_error(503, "invalid_speech_event", [&] { task->next(); });
        check(!runtime.media_busy[1] && !fs::exists(plan->output), "wrong system voice published");
        plan->output.clear();
    }
    plan->recognize = true;
    plan->audio = {24000, 24000, 1};
    for (auto bad : {"[]", "{bad", R"({"type":"speech.completed","text":"wrong","text":""})"}) {
        Child worker;
        worker.pending = S(bad) + "\n";
        KSGeneration generation{};
        generation.speech = reserve();
        generation.speech->output = &worker;
        expect_error(503, "invalid_speech_event", [&] { MediaEndpoints::checked(ks_next(&generation)); });
        check(!runtime.media_busy[1] && !shared_memory.data->workers[9].charge(), "bad event leaked reservation");
    }
    const O segment{{"type", "speech.segment"}, {"text", "a"}, {"start_us", 10}, {"end_us", 20}};
    for (auto bad : {O{{"type", "speech.segment"}, {"text", "b"}, {"start_us", -1}, {"end_us", 20}},
                     O{{"type", "speech.segment"}, {"start_us", 21}, {"end_us", 22}},
                     O{{"type", "speech.segment"}, {"text", "b"}, {"start_us", 22}, {"end_us", 21}},
                     O{{"type", "speech.segment"}, {"text", "b"}, {"start_us", 9}, {"end_us", 30}},
                     O{{"type", "speech.segment"}, {"text", "b"}, {"start_us", 20}, {"end_us", 1000001}},
                     O{{"type", "speech.completed"}}, O{{"type", "speech.completed"}, {"text", "wrong"}}}) {
        Child worker;
        worker.pending = serialize(segment) + "\n" + serialize(bad) + "\n";
        auto task = reserve();
        task->output = &worker;
        check(task->transcript.duration_us == 1000000, "expected one second transcript");
        try {
            check(j::parse(task->next()) == segment, "valid speech segment");
        } catch (const Error& e) {
            throw Error("initial segment before " + serialize(bad) + ": " + e.what());
        }
        expect_error(503, "invalid_speech_transcript", [&] { task->next(); });
        check(!runtime.media_busy[1] && !shared_memory.data->workers[9].charge(), "invalid transcript leaked slot");
    }
    check(plan->audio.audio_frames == 24000 && plan->audio.sample_rate == 24000, "changed ASR format");
    embedded::Transcript empty(plan->audio);
    empty.accept(O{{"type", "speech.completed"}, {"text", ""}});
    embedded::Transcript valid(plan->audio);
    check(valid.duration_us == 1000000, "invalid ASR duration");
    valid.accept(segment);
    valid.accept(O{{"type", "speech.segment"}, {"text", " b"}, {"start_us", 20}, {"end_us", 1000000}});
    check(valid.text == "a b", "segment accumulation");
    valid.accept(O{{"type", "speech.completed"}, {"text", "a b"}});
    plan->recognize = false;
    plan->qwen = speech;

    const O terminal{{"type", "speech.completed"}, {"sample_rate", 24000}, {"channels", 1}, {"frames", 3840},
                     {"voice", "vivian"}, {"model", "Qwen3-TTS"}, {"mode", "custom_voice"}, {"worker_generation", 1},
                     {"transcript", "private"}, {"wav", "/fake.wav"}};
    auto& worker = shared_memory.data->workers[9];
    {
        auto delayed = terminal;
        delayed["delay"] = true;
        plan->request["text"] = serialize(delayed);
        auto task = reserve();
        task->service_end = AdmissionClock::now() + 100ms;
        expect_error(504, "service_timeout", [&] { task->next(); });
        check(!runtime.media_busy[1] && !worker.charge() && speech->worker.pid < 0,
              "late speech retained reservation");
    }
    auto reject = [&](const O& bad, const S& code = "invalid_speech_event") {
        plan->request["text"] = serialize(bad);
        plan->output = tmp.path / "wrong.wav";
        auto task = reserve();
        expect_error(503, code, [&] { task->next(); });
        check(!runtime.media_busy[1] && !worker.charge() && !fs::exists(plan->output) &&
                  speech->worker.pid < 0 && !embedded::QwenSpeech::resident, "invalid speech published or retained");
        plan->output.clear();
    };
    for (const auto& [key, value] : O{{"model", "wrong"}, {"voice", "clone"}, {"mode", "icl-auto"}}) {
        auto bad = terminal;
        bad[key] = value;
        reject(bad);
    }
    for (unsigned frames : {1920, 3839, 3841}) {
        auto bad = terminal;
        bad["frames"] = frames;
        reject(bad, "invalid_speech_audio");
    }
    auto missing = terminal;
    missing.erase("worker_generation");
    reject(missing);
    for (const auto& value : A{0, -1, 2, 1.0, "1", nullptr}) {
        auto bad = terminal;
        bad["worker_generation"] = value;
        reject(bad);
    }
    // The reply is valid, but the snapshot has changed and the deadline
    // elapses before terminal verification. Neither result has committed.
    for (bool expired : {false, true}) {
        plan->request["text"] = serialize(terminal);
        auto task = reserve();
        check(j::parse(task->next()) == fixture_pcm(3840), "missing pre-terminal audio");
        auto files = std::exchange(speech->mainFiles, {});
        if (expired) task->service_end = AdmissionClock::now();
        expect_error(expired ? 504 : 409, expired ? "service_timeout" : "invalid_request", [&] { task->next(); });
        speech->mainFiles = std::move(files);
        check(!runtime.media_busy[1] && !worker.charge() && !speech->completed_generations, "stale speech committed");
    }
    // Hold accounting across the terminal reply. Cancellation must reap the
    // worker, but cannot expose the slot or advance the generation meanwhile.
    for (bool file : {false, true}) {
        for (bool timeout : {false, true}) {
            const auto sent = tmp.path / uid("terminal_");
            auto end = terminal;
            end["sent"] = sent.string();
            plan->request["text"] = serialize(end);
            if (file) plan->output = tmp.path / "cancelled.wav";
            KSGeneration generation{};
            generation.speech = reserve();
            auto& task = *generation.speech;
            if (!file) check(j::parse(ks_next(&generation)) == fixture_pcm(3840), "missing speech audio");
            std::future<int> read;
            std::future<void> cancel;
            {
                SharedMemory::Lease held(shared_memory, 0);
                const auto charge = worker.charge();
                if (timeout) task.service_end = AdmissionClock::now() + 300ms;
                read = std::async(std::launch::async, [&] { return ks_next(&generation) ? 200 : ks_error_code(); });
                const auto limit = AdmissionClock::now() + 2s;
                while (!fs::exists(sent) && AdmissionClock::now() < limit) std::this_thread::sleep_for(1ms);
                check(fs::exists(sent) && read.wait_for(50ms) == std::future_status::timeout, "terminal not blocked");
                const auto pid = std::stoi(ks::read(sent));
                if (!timeout) cancel = std::async(std::launch::async, [&] { ks_cancel(&generation); });
                while (!kill(pid, 0) && AdmissionClock::now() < limit) std::this_thread::sleep_for(1ms);
                check(kill(pid, 0) < 0 && errno == ESRCH, "interrupted worker waited for ledger");
                {
                    std::lock_guard lock(runtime.mutex);
                    check(runtime.media_busy[1] && charge && worker.charge() == charge,
                          "speech terminal released reservation early");
                }
                expect_error(429, "queue_timeout", [] {
                    runtime.admit_media(true, 50ms, [] {}, [](const auto&, const auto&, const auto&) {});
                });
                check(read.wait_for(0ms) == std::future_status::timeout, "returned before ledger cleanup");
            }
            if (cancel.valid()) cancel.get();
            check(read.get() == (timeout ? 504 : 499), "interrupted speech returned success");
            check(!runtime.media_busy[1] && !worker.charge() && !embedded::QwenSpeech::resident &&
                      speech->worker.pid < 0 && !speech->completed_generations && !fs::exists(plan->output),
                  "interrupted terminal retained worker, advanced generation or published WAV");
            plan->output.clear();
        }
    }

    // Block the final commit after device sampling. A published WAV wins;
    // a streaming result can still be cancelled until accounting commits.
    for (bool file : {false, true}) {
        plan->request["text"] = serialize(terminal);
        if (file) plan->output = tmp.path / "published.wav";
        KSGeneration generation{};
        generation.speech = reserve();
        if (!file) check(j::parse(ks_next(&generation)) == fixture_pcm(3840), "missing speech audio");
        std::future<int> read;
        std::future<void> cancel;
        {
            std::unique_lock lock(runtime.mutex);
            read = std::async(std::launch::async, [&] { return ks_next(&generation) ? 200 : ks_error_code(); });
            const auto limit = AdmissionClock::now() + 2s;
            while (file && !fs::exists(plan->output) && AdmissionClock::now() < limit) std::this_thread::sleep_for(1ms);
            check((!file || fs::exists(plan->output)) && read.wait_for(50ms) == std::future_status::timeout,
                  "missed terminal commit");
            cancel = std::async(std::launch::async, [&] { ks_cancel(&generation); });
            while (!generation.speech->cancelled && AdmissionClock::now() < limit) std::this_thread::sleep_for(1ms);
            check(generation.speech->cancelled && runtime.media_busy[1], "missed cancellation");
        }
        cancel.get();
        check(read.get() == (file ? 200 : 499) && !runtime.media_busy[1] &&
                  speech->completed_generations == unsigned(file) && bool(embedded::QwenSpeech::resident) == file,
              "wrong speech publication boundary");
        if (file) {
            check(fs::file_size(plan->output) == 44 + 3840 * 2, "published WAV lost");
            std::unique_lock lock(runtime.mutex);
            check(evict_idle_speech(lock), "expected resident after WAV publication");
            plan->output.clear();
        }
    }
    auto complete = [&](unsigned generation) {
        auto end = terminal;
        end["worker_generation"] = generation;
        plan->request["text"] = serialize(end);
        auto task = reserve();
        task->service_end = AdmissionClock::now() + 5s;
        check(j::parse(task->next()) == fixture_pcm(3840), "leaked PCM metadata");
        auto result = j::parse(task->next()).as_object();
        check(speech->worker.deadline == AdmissionClock::time_point::max(), "resident retained speech deadline");
        check(result.at("type") == "speech.completed" && result.at("worker_generation") == generation &&
                  !result.contains("transcript") && !result.contains("wav"), "speech completion metadata");
    };
    complete(1);
    reject(terminal); // Repeated generation on the same process.
    complete(1);
    complete(2);
    reject(terminal); // Stale generation on the same process.
    complete(1);
    auto skipped = terminal;
    skipped["worker_generation"] = 3;
    reject(skipped);
    complete(1);
    worker.current = speech->deviceBytes;
    speech->worker.close();
    exit_worker(speech->worker);
    runtime.status(true);
    check(!worker.charge() && !embedded::QwenSpeech::resident && speech->worker.pid < 0 && speech->worker.fd < 0,
          "dead TTS worker remained charged");
    for (bool unload : {false, true}) {
        complete(1);
        worker.current = speech->deviceBytes;
        const auto start = AdmissionClock::now();
        auto waiting = runtime.queue.push("other", "backoff", start + 1s);
        runtime.queue.pressure(waiting, start);
        complete(2); // Reuse the same resident slot without releasing memory.
        check(runtime.queue.backing_off(waiting, start + 1ms), "unchanged TTS charge interrupted backoff");
        runtime.queue.cancel(waiting);
        check(worker.charge() && embedded::QwenSpeech::resident == speech.get(), "speech residency");
        if (!unload) {
            auto other = std::make_shared<embedded::QwenSpeech>(root, object(root / "config.json"), "");
            auto replacement = std::make_shared<embedded::SpeechPlan>(
                "", KS_SPEECH_SYNTHESIZE, "test", "en", "", 1, "", other);
            auto& limit = shared_memory.data->device_limit;
            const auto previous = limit;
            const auto charge = worker.charge();
            limit = 1;
            expect_error(503, "device_memory_limit", [&] {
                runtime.admit_media(true, 0ms, [] {}, [&](const auto& validate, const auto& verify_model, const auto& evict) {
                    embedded::SpeechTask task(replacement, validate, verify_model, evict);
                });
            });
            limit = previous;
            check(embedded::QwenSpeech::resident == speech.get() && worker.charge() == charge,
                  "hard budget denial evicted resident speech");
        }
        const auto now = AdmissionClock::now();
        auto ticket = runtime.queue.push("other", "wait", now + 50ms);
        runtime.queue.pressure(ticket, now);
        if (unload) {
            plan.reset();
            std::future<void> unload_voice;
            {
                SharedMemory::Lease ledger(shared_memory, 0);
                unload_voice = std::async(std::launch::async, [&] { speech.reset(); });
                std::unique_lock lock(runtime.mutex);
                check(runtime.changed.wait_for(lock, 1s, [&] { return runtime.media_busy[1]; }),
                      "speech unload missed busy state");
                lock.unlock();
                check(unload_voice.wait_for(450ms) == std::future_status::timeout, "early speech unload");
                const auto until = AdmissionClock::now() + 200ms;
                while (!lock.try_lock() && AdmissionClock::now() < until) std::this_thread::sleep_for(1ms);
                check(lock.owns_lock(), "speech cleanup blocked admission");
                check(runtime.media_busy[1] && worker.charge(), "speech became available before ledger cleanup");
            }
            unload_voice.get();
        } else {
            std::jthread evict([] {
                std::unique_lock lock(runtime.mutex);
                evict_idle_speech(lock);
            });
            {
                std::unique_lock lock(runtime.mutex);
                check(runtime.changed.wait_for(lock, 2s, [&] { return runtime.media_busy[1]; }),
                      "speech exit held admission lock");
                check(worker.charge() && runtime.unavailable("@speech", ""), "early speech slot release");
            }
            runtime.admit_media(false, 100ms, [] {}, [&](const auto& validate, const auto&, const auto&) {
                validate();
                check(runtime.media_busy[1], "image blocked on speech exit");
            });
            std::lock_guard lock(runtime.mutex);
            runtime.media_busy[0] = false;
            runtime.changed.notify_all();
        }
        check(!worker.charge() && !embedded::QwenSpeech::resident, "speech charge retained");
        check(!runtime.queue.backing_off(ticket, now + 1ms), unload ? "speech unload retry" : "speech eviction retry");
        runtime.queue.cancel(ticket);
    }
}

static void reclamation(const KSModel& fixture) {
    using namespace std::chrono_literals;
    auto& h = *shared_memory.data;
    auto& first = runtime.slots[0];
    auto& second = runtime.slots[1];
    first.model = second.model = fixture.model;
    first.child.start({"--slow-release"});
    h.workers[0].planned = h.workers[1].planned = 2ULL << 30;
    auto large = std::make_shared<Model>(*fixture.model);
    large->bytes = 15ULL << 30;
    large->digest = "large";
    std::exception_ptr failure;
    std::jthread request([&] {
        try {
            expect_error(429, "queue_timeout", [&] {
                runtime.admit(large, "timeout", {}, {}, 50ms);
            });
        } catch (...) {
            failure = std::current_exception();
        }
    });
    {
        std::unique_lock lock(runtime.mutex);
        check(runtime.changed.wait_for(lock, 2s, [&] { return first.busy && first.discard_on_release; }),
              "worker exit blocked admission mutex");
        check(first.model && h.workers[0].charge() == (2ULL << 30), "early worker release");
    }
    runtime.admit_media(true, 100ms, [] {}, [&](const auto& validate, const auto&, const auto&) {
        validate();
        check(first.busy && first.model, "speech waited for language exit");
    });
    {
        std::lock_guard lock(runtime.mutex);
        runtime.media_busy[1] = false;
        runtime.changed.notify_all();
    }
    request.join();
    if (failure) {
        std::rethrow_exception(failure);
    }
    check(!first.busy && !first.model && !h.workers[0].charge() && second.model == fixture.model &&
              h.workers[1].charge() == (2ULL << 30) && !runtime.queue.size(),
          "expired request kept evicting workers");
    runtime.release();

    first.phase = "failed";
    first.failure = "warming";
    first.retries = 2;
    first.retry.store({"warming", "worker_exit"});
    for (std::string_view mode : {"unchanged", "temporary", "device"}) {
        const auto temporary = mode == "temporary" ? 4096u : 0u;
        const auto now = AdmissionClock::now();
        auto waiting = runtime.queue.push("other", "other", now + 1s);
        runtime.queue.pressure(waiting, now);
        {
            auto grant = runtime.admit(large, "active", {}, {temporary, 0});
            check(grant.slot.busy && S(grant.slot.phase.load()) == "loading" && grant.slot.failure.empty() &&
                      !grant.slot.retries && !*grant.slot.retry.load().reason && !*grant.slot.retry.load().stage,
                  "reused slot retained recovery state");
            if (mode == "device") {
                h.workers[0].current = large->bytes - 4096;
            }
            grant.healthy = true;
        }
        check(runtime.queue.backing_off(waiting, now + 1ms) == (mode == "unchanged"),
              "permit release did not respect memory backoff");
        runtime.queue.cancel(waiting);
        runtime.release();
    }
}

static void prefix_replies(const std::shared_ptr<Model>& model) {
    auto& slot = runtime.slots[0];
    slot.model = model;
    slot.committed = 128;
    Request request(O{{"model", "fixture"}, {"input", "hello"}}, false, false);
    int pair[2];
    check(socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0, "prefix transport");
    slot.child.fd = pair[0];
    Child peer;
    peer.fd = pair[1];
    {
        slot.busy = true;
        Runtime::Permit permit(runtime, slot, 0, "prefix-audit");
        for (const auto& bad : {A{256, 0, "cold"}, A{0, 1, "cold"}, A{64, 0, "live"}, A{128, 1, "live"},
                                A{512, 8, "ssd"}, A{256, 0, "ram"}, A{1.5, 1, "ssd"}, A{1, -1, "ram"}, A{1}}) {
            expect_error(503, "invalid_worker_reply", [&] { permit.pin(bad, 512); });
        }
        for (auto source : {"ram", "ssd"}) {
            expect_error(503, "invalid_worker_reply", [&] { permit.pin(A{256, 2048, source}, 512); });
        }
        opt.disk = 1;
        auto& capacity = shared_memory.data->capacity;
        const auto saved = capacity;
        capacity = 1 << 20;
        for (auto source : {"ram", "ssd"}) {
            for (int bytes : {1, 511, 512}) {
                expect_error(503, "invalid_worker_reply", [&] { permit.pin(A{128, bytes, source}, 512); });
            }
            permit.pin(A{128, 1024, source}, 512);
        }
        capacity = saved;
        opt.disk = 8192;
        expect_error(503, "invalid_worker_reply", [&] { permit.pin(A{256, snapshot_limit + 1, "ssd"}, 512); });
        opt.disk = 1;
        expect_error(503, "invalid_worker_reply", [&] { permit.pin(A{256, 1048577, "ssd"}, 512); });
        permit.live_floor = 128;
        permit.pin(A{128, 0, "live"}, 512);
        permit.live_floor = 0;
        permit.pin(A{0, 0, "cold"}, 512);
        permit.pin(A{256, 2048, "ssd"}, 512);
        auto activate = [&](const S& first, const S& fallback = {}) {
            auto replies = std::async(std::launch::async, [&] {
                for (const auto* reply : {&first, &fallback}) {
                    if (reply->empty()) break;
                    check(peer.line(5000).starts_with("begin "), "expected activation");
                    peer.send(*reply);
                }
            });
            auto result = prepare_prefix(permit, request, *model);
            replies.get();
            return result;
        };
        for (auto bad : {R"({"cached":123,"source":"ssd","restore_ms":0})",
                         R"({"cached":256,"source":"ram","restore_ms":0})",
                         R"({"cached":256.0,"source":"ssd","restore_ms":0})",
                         R"({"cached":256,"source":"ssd","restore_ms":0,"extra":true})",
                         R"({"cached":256,"source":"ssd","restore_ms":-1})",
                         R"({"cached":256,"source":"ssd","restore_ms":-1e-400})",
                         R"({"cached":256,"source":"ssd","restore_ms":1e400})",
                         R"([256,2048,"ssd"])", R"([256,0,"live"])"}) {
            expect_error(503, "invalid_worker_reply", [&] { activate(bad); });
            permit.pin(A{256, 2048, "ssd"}, 512);
        }
        auto invalid_decode = [&](A indices) {
            expect_error(503, "invalid_worker_reply", [&] {
                activate(serialize(O{{"decode", indices}}));
            });
            permit.pin(A{256, 2048, "ssd"}, 512);
        };
        invalid_decode({0}); // No media in the request.
        permit.visual = {{260, 264, "first"}, {270, 274, "second"}};
        for (const auto& bad : {A{}, A{-1}, A{1.5}, A{"1"}, A{2}, A{1, 1}, A{1, 0}}) {
            invalid_decode(bad);
        }
        permit.visual.clear();
        permit.live_floor = 128;
        auto result = activate(R"([128,0,"live"])", R"({"cached":128,"source":"live","restore_ms":0})");
        check(Output::cached_count(result, 512) == 128 && slot.pinned_source == "live", "shorter lease");
        permit.pin(A{128, 0, "live"}, 512);
        expect_error(503, "invalid_worker_reply", [&] {
            activate(R"([0,0,"cold"])");
        });
        permit.live_floor = 0;
        permit.pin(A{256, 2048, "ssd"}, 258); // Only the fallback has room for continuations.
        result = activate(R"([0,0,"cold"])", R"({"cached":0,"source":"cold","restore_ms":0.125})");
        check(Output::cached_count(result, 512) == 0, "snapshot fallback to cold");
        auto resume = [&] {
            peer.send("null");
            check(permit.generation_part().is_null(), "prefill continuation");
            slot.child.send("go");
            check(peer.line(1000) == "go", "missing prefill acknowledgement");
        };
        resume();
        resume();
        peer.send("\"ok\"\nnull");
        check(permit.generation_part() == "ok", "prefill after fallback");
        expect_error(503, "invalid_worker_reply", [&] { permit.generation_part(); });
        for (int remaining : {1, 2, 3}) {
            permit.pin(A{256, 2048, "ssd"}, 256 + remaining);
            activate(R"({"cached":256,"source":"ssd","restore_ms":0})");
            if (remaining == 3) resume();
            peer.send("null");
            expect_error(503, "invalid_worker_reply", [&] { permit.generation_part(); });
        }
        opt.disk = 0;
        permit.healthy = true;
    }
    slot.child.close();
    runtime.release();

    auto live = [&](double temperature, int tokens, int ready, bool valid) {
        if (!slot.model) {
            slot.model = model;
            slot.child.start({"--prefix-worker"});
        }
        slot.busy = true;
        request.temperature = temperature;
        const auto at = slot.committed;
        A replies{serialize(A{tokens, ready}), serialize(A{at, 0, at ? "live" : "cold"}),
                  serialize(O{{"cached", at}, {"source", at ? "live" : "cold"}, {"restore_ms", 0}})};
        Runtime::Permit permit(runtime, slot, 0, "live-audit");
        auto pin = [&] { pin_prefix(permit, request, PreparedRequest{serialize(replies), tokens, 1}, *model); };
        if (!valid) {
            expect_error(503, "invalid_worker_reply", pin);
            return;
        }
        pin();
        auto result = prepare_prefix(permit, request, *model);
        check(Output::cached_count(result, tokens) == int(at), "live cached count");
        if (at == uint64_t(tokens)) {
            slot.child.pending = "null\n";
            expect_error(503, "invalid_worker_reply", [&] { permit.generation_part(); });
            return;
        }
        permit.next = tokens;
        permit.healthy = true;
    };
    live(0, 128, 0, true);
    const bool audit = std::getenv("KS_VISION_AUDIT") != nullptr;
    live(0, 128, 128, !audit);
    check(!slot.model, "invalid full-hit reply retained worker");
    live(0, 128, 0, true);
    live(0.9, 128, 0, false); // Even if the early reply hides the full hit.
    live(0, 128, 0, true);
    live(0.9, 256, 128, true);
    live(0, 256, 0, false); // The previous selection was sampled.
    live(0, 128, 0, true);
    live(0.9, 128, 128, false);
    live(0, 128, 0, true);
    live(0, 256, 64, false); // A live cursor cannot claim a partial match below its committed position.
    runtime.release();
}

static void prefix_boundaries(const std::shared_ptr<Model>& model) {
    auto& slot = runtime.slots[0];
    opt.disk = 1;
    Request request(O{{"model", "fixture"}, {"input", S(2048, 'a')}}, false, false);
    auto prepared = model->prepare(request);
    auto trial = [&](int ready, A pin, A retry, A decode, bool valid, bool repeat_decode = false) {
        if (!slot.model) {
            slot.model = model;
            slot.child.start({"--prefix-worker"});
        }
        slot.busy = true;
        slot.committed = 128;
        const auto& last = retry.empty() ? pin : retry;
        A replies{serialize(A{prepared.tokens, ready}), serialize(pin)};
        if (!retry.empty()) replies.emplace_back(serialize(retry));
        if (!decode.empty()) replies.emplace_back(serialize(O{{"decode", decode}}));
        O receipt{{"cached", last[0]}, {"source", last[2]}, {"restore_ms", 0}};
        if (repeat_decode) receipt["decode"] = A{999};
        replies.emplace_back(serialize(receipt));
        prepared.payload = serialize(replies);
        Runtime::Permit permit(runtime, slot, 0, "boundary-audit");
        permit.media = request.media.pin(model->digest);
        auto run = [&] {
            pin_prefix(permit, request, prepared, *model);
            auto result = prepare_prefix(permit, request, *model);
            check(result.at("cached") == last[0], "unexpected restore position");
            permit.healthy = true;
        };
        if (valid) run();
        else expect_error(503, "invalid_worker_reply", run);
    };
    auto premature = [&](A replies, bool before_pin) {
        if (!slot.model) {
            slot.model = model;
            slot.child.start({"--prefix-worker"});
        }
        slot.busy = true;
        prepared.payload = serialize(replies);
        {
            Runtime::Permit permit(runtime, slot, 0, "premature-reply");
            permit.media = request.media.pin(model->digest);
            auto pin = [&] { pin_prefix(permit, request, prepared, *model); };
            if (before_pin) {
                expect_error(503, "invalid_worker_reply", pin);
            } else {
                pin();
                expect_error(503, "invalid_worker_reply", [&] { prepare_prefix(permit, request, *model); });
            }
        }
        check(!slot.model && slot.child.pid < 0 && slot.child.pending.empty(), "reused premature worker");
    };
    const S cold = R"([0,0,"cold"])";
    auto ready = [&] { return serialize(A{prepared.tokens, 0}); };
    premature({ready() + "\n" + cold}, true); // Before go.
    auto ssd = [](int at) { return A{at, 4096, "ssd"}; };
    trial(0, {128, 0, "live"}, {}, {}, false);
    trial(0, ssd(192), {128, 0, "live"}, {}, false);
    trial(0, ssd(192), {64, 256, "ssd"}, {}, false);
    trial(0, ssd(192), ssd(64), {}, true);
    trial(128, {0, 0, "cold"}, {}, {}, false);
    trial(128, ssd(64), {}, {}, false);
    trial(128, ssd(128), {}, {}, false);
    trial(128, ssd(192), ssd(64), {}, false);
    trial(128, ssd(192), {128, 0, "live"}, {}, true);

    // Two verified images separated by text. Measure boundaries using the real tokenizer.
    auto image = [&](S name) {
        S path = request.media.root.path / name;
        atomic(path, name);
        auto& job = request.media.jobs.emplace_back(Media::Job{
            {"--media-worker", "decode", path, "image", "0", "-1"}, A{64, 64, A{0}, 1},
            request.segments.size(), 3, 2, 2, sha(name), {sha("patch" + name)}, true});
        job.render(request.segments);
        request.segments.emplace_back(A{false, "after"});
    };
    const int start = prepared.tokens + 1; // vision_start
    image("first");
    const int second = model->prepare(request).tokens + 1;
    image("second");
    prepared = model->prepare(request);
    premature({ready() + "\n" + cold}, true); // Before patch digests.
    const S decode = R"({"decode":[0]})";
    premature({ready(), cold, decode + "\n" + R"({"cached":0,"source":"cold","restore_ms":0})"}, false);
    premature({ready(), cold, decode + "\n{"}, false);
    trial(0, {128, 0, "live"}, {}, {}, true); // Media identity is resolved after ready.
    trial(0, ssd(start), {}, {0}, false, true);
    trial(0, ssd(start + 1), {}, {}, false);
    trial(0, ssd(second + 4), ssd(second + 2), {}, false);
    trial(0, ssd(start), {}, {0, 1}, true);
    trial(0, ssd(start + 4), {}, {0}, false);
    trial(0, ssd(start + 4), {}, {1}, true);
    trial(0, ssd(second + 4), {}, {1}, false);
    trial(0, ssd(second + 4), ssd(second), {1}, true);

    check(image_grid::feature_prefix("decoder", false, false, 64, 96, 2, 3) ==
              "decoder/image-grid-v3/00/64/96/2/3/" &&
              image_grid::feature_prefix("decoder", true, true, 64, 96, 2, 3) ==
              "decoder/patch1/11/64/96/2/3/", "visual cache key compatibility");
    // The first uncovered occurrence owns the feature, even when the worker
    // requests only the later copy. A covered occurrence is not a candidate.
    auto& jobs = request.media.jobs;
    jobs[1].patches = jobs[0].patches;
    trial(0, ssd(start), {}, {0, 1}, false);
    trial(0, ssd(start), {}, {1}, false);
    trial(0, ssd(start), {}, {0}, true);
    trial(0, ssd(start + 4), {}, {1}, true);
    trial(0, ssd(second), ssd(start), {1}, false);
    // The same digest on a different source raster is a different feature.
    request.segments.at(jobs[1].offset + 1).at(1).at(3) = 128;
    prepared = model->prepare(request);
    trial(0, ssd(start), {}, {0, 1}, true);
    opt.disk = 0;
    runtime.release();
}

static void reply_boundaries(const std::shared_ptr<Model>& model) {
    const S restore = R"({"cached":0,"source":"cold","restore_ms":0})";
    const S terminal = R"([1,true,4,0,{"draft_tokens":0,"accepted_draft_tokens":0,"rejected_draft_tokens":0,)"
                       R"("verification_batches":0,"max_physical_rows":0,"max_valid_rows":0,"max_draft_depth":0}])";
    auto& slot = runtime.slots[0];
    auto trial = [&](bool early, const S& tail) {
        slot.model = model;
        slot.child.start({"--prefix-worker"});
        slot.busy = true;
        auto run = [&] {
            Runtime::Permit permit(runtime, slot, 0, "reply-boundary");
            Request request(O{{"model", "fixture"}, {"input", "hello"}}, false, false);
            S pin = R"([0,0,"cold"])";
            if (early) pin += "\n" + restore;
            A replies{"[4,0]", pin, (early ? S{} : restore + "\n") + "\"text\"\n" + terminal + tail};
            pin_prefix(permit, request, PreparedRequest{serialize(replies), 4, 1}, *model);
            check(!early, "accepted restore before begin");
            prepare_prefix(permit, request, *model);
            check(permit.generation_part() == "text", "missing fragment");
            check(permit.generation_part() == j::parse(terminal), "missing terminal");
            permit.healthy = true;
        };
        if (early || !tail.empty()) {
            expect_error(503, "invalid_worker_reply", run);
            check(!slot.model && slot.child.pid < 0 && slot.child.pending.empty(), "retained invalid worker");
        } else {
            run();
            check(slot.model && slot.child.pid > 0, "discarded valid worker");
            runtime.release();
        }
    };
    trial(false, "");
    trial(true, "");
    trial(false, "\n[999,0]");
    trial(false, "\n[");

    {
        int pair[2];
        check(socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0, "prefill transport");
        Child child, peer;
        child.fd = pair[0];
        peer.fd = pair[1];
        peer.send("null");
        check(child.generation_part(true).is_null(), "clean continuation");
        peer.send("\"early\"");
        expect_error(503, "invalid_worker_reply", [&] { child.send("go"); });
        char c;
        check(recv(peer.fd, &c, 1, MSG_DONTWAIT) < 0 && (errno == EAGAIN || errno == EWOULDBLOCK),
              "sent go after premature text");
    }
    int pair[2];
    check(socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0, "terminal transport");
    Child child, peer;
    child.fd = pair[0];
    peer.fd = pair[1];
    peer.send(terminal);
    check(child.generation_part(false).is_array(), "clean terminal");
    peer.send("[999,0]");
    expect_error(503, "invalid_worker_reply", [&] { child.send("next"); });
}

static void verify_text_limits(const Model& fixture) {
    constexpr size_t segment_limit = 16 * 1024 * 1024;
    auto model = fixture;
    model.entry["context"] = 128;
    S many_tokens;
    for (int i = 0; i < 512; ++i) many_tokens += " x";
    const O call{{"type", "function_call"}, {"name", "read"}, {"call_id", "a"}, {"arguments", "{}"}};
    auto receipt = [](S text) {
        return O{{"type", "function_call_output"}, {"call_id", "a"}, {"output", std::move(text)}};
    };
    for (const auto* field : {"message", "result", "declaration"}) {
        auto prepare = [&](size_t length) {
            O body{{"model", "q"}, {"input", many_tokens}};
            if (S(field) == "declaration") {
                body["tools"] = A{O{{"type", "function"}, {"name", "read"}, {"description", S(length, 'x')}}};
            } else {
                auto& input = (body["input"] = A{O{{"role", "user"}, {"content", many_tokens}}}).as_array();
                if (S(field) == "result") {
                    input.push_back(call);
                    input.push_back(receipt(S(length, 'x')));
                } else {
                    input.emplace_back(O{{"role", "assistant"}, {"content", S(length, 'x')}});
                }
            }
            Request request(body, false, false);
            (void)model.prepare(request);
        };
        expect_error(413, "input_segment_too_large", [&] { prepare(segment_limit + 1); });
        expect_error(400, "context_length_exceeded", [&] { prepare(16); });
        if (S(field) == "result") {
            expect_error(400, "context_length_exceeded", [&] { prepare(segment_limit); });
        }
    }
    O body{{"model", "q"}, {"input", A{call, receipt(S(1024 * 1024 + 1, 'x'))}}};
    Request request(body, false, false);
    expect_error(413, "input_tokenization_limit", [&] { (void)model.prepare(request); });
}

static void interrupt_verification(const std::shared_ptr<Model>& fixture) {
    using namespace std::chrono_literals;
    auto model = std::make_shared<Model>(*fixture);
    model->entry["id"] = "verification";
    model->entry["descriptor"] = O{{"bits", 4}};
    KSModel handle{};
    handle.model = model;
    const auto body_limit = ks_request_body_limit();
    S body = R"({"input":"hello"})";
    body.resize(body_limit, ' ');
    auto prepared = ks_prepare(&handle, KS_CHAT, body.c_str(), nullptr);
    check(prepared, ks_error_message());
    body.push_back(' ');
    auto oversized = std::unique_ptr<KSPrepared, decltype(&ks_prepared_close)>(
        ks_prepare(&handle, KS_CHAT, body.c_str(), nullptr), ks_prepared_close);
    check(!oversized && ks_error_code() == 413 && S(ks_error_message()) == "body",
          "embedded request body limit");
    for (bool language : {false, true}) {
        for (bool cancel : {false, true}) {
            std::unique_lock held(runtime.mutex);
            auto waiting = std::async(std::launch::async, [&] {
                auto probe = [&] { if (cancel) throw Error("cancelled", 499, "cancelled"); };
                expect_error(cancel ? 499 : 429, cancel ? "cancelled" : "queue_timeout", [&] {
                    auto timeout = cancel ? 5s : 10ms;
                    if (language) runtime.admit(model, "locked", probe, {}, timeout);
                    else runtime.admit_media(false, timeout, probe, [](auto&&...) { throw Error("unexpected grant"); });
                });
            });
            const auto result = waiting.wait_for(1s);
            held.unlock();
            waiting.get();
            check(result == std::future_status::ready && !runtime.queue.size(), "blocked before admission");
        }
    }
    auto session = embedded::slot(embedded::key(*model, "held"));
    std::unique_lock guard(session->mutex);
    auto waiter = std::async(std::launch::async, [&] {
        auto ticket = ks_admit(prepared, "held");
        if (ticket) ks_permit_close(ticket);
        return ks_error_code();
    });
    auto until = AdmissionClock::now() + 2s;
    while (!prepared->input->leased && AdmissionClock::now() < until) std::this_thread::yield();
    const bool leased = prepared->input->leased;
    ks_cancel_prepared(prepared);
    const bool stopped = waiter.wait_for(1s) == std::future_status::ready;
    guard.unlock();
    const auto status = waiter.get();
    check(leased && stopped && status == 499 && !prepared->input->leased, "cancel blocked on session reset");
    ks_prepared_close(prepared);

    Temp tmp;
    const auto file = tmp.path / "source";
    {
        const S data(MediaLimits::imageTokens * 4 * 1536 * 2, 'x');
        auto stop = [n = 0]() mutable {
            if (++n == 4) throw Error("cancelled", 499, "cancelled");
        };
        expect_error(499, "cancelled", [&] { atomic(file, data, true, stop); });
        check(fs::is_empty(tmp.path), "interrupted source left temporary file");
        expect_error(499, "cancelled", [&] { sha(data, stop); });
        atomic(file, data);
        expect_error(499, "cancelled", [&] { hash_patch(file, data.size(), stop); });
        check(hash_patch(file, data.size(), [] {}) == sha(data), "maximum patch digest");
        const S short_patch(4 * 1536 * 2, 'y');
        auto padded = short_patch;
        padded.resize((padded.size() + getpagesize() - 1) / getpagesize() * getpagesize(), 'z');
        atomic(file, padded);
        check(hash_patch(file, short_patch.size(), [] {}) == sha(short_patch), "hashed patch padding");
        atomic(file, padded + "z");
        expect_error(503, "media_worker_failed", [&] { hash_patch(file, short_patch.size(), [] {}); });
    }
    atomic(file, S(4 << 20, 'x'));
    Media media;
    auto& job = media.jobs.emplace_back();
    job.args = {"--media-worker", "decode", file.string(), "image"};
    job.w = job.h = 2;
    job.plan = A{64, 64, A{0}, true};
    job.patches = {"digest"};
    job.decoded = true;
    job.digest = "stale";
    expect_error(503, "invalid_request", [&] { media.resolve(model->digest); });
    expect_error(409, "invalid_request", [&] { media.pin(model->digest).verify(model->digest); });
    model->files.clear(); // Both comparisons would fail if allowed to finish.
    for (bool cancel : {false, true}) {
        const int expected = cancel ? 499 : 504;
        const S code = cancel ? "cancelled" : "service_timeout";
        MediaControl control;
        control.cancelled = [&, calls = 0]() mutable {
            if (++calls != 4) return false;
            control.deadline = AdmissionClock::now();
            return cancel;
        };
        expect_error(expected, code, [&] { media.resolve(model->digest, nullptr, control); });
        Child waiting;
        if (cancel) waiting.cancelled = [] { return true; };
        else waiting.deadline = AdmissionClock::now();
        expect_error(expected, code, [&] { waiting.resolve_media(media, model->digest); });
        check(waiting.failure_code == code, "lost media interruption diagnostic");
        for (bool source : {false, true}) {
            for (bool activate : {false, true}) {
                auto& slot = runtime.slots[0];
                slot.busy = true;
                slot.model = model;
                Runtime::Permit permit(runtime, slot, 0, "verification");
                if (source) permit.media = media.pin(model->digest);
                slot.child.cancelled = [&, calls = 0]() mutable {
                    if (++calls != 4) return false;
                    slot.child.deadline = AdmissionClock::now();
                    return cancel;
                };
                permit.pinned = activate;
                expect_error(expected, code, [&] { activate ? permit.activate() : permit.begin(); });
                check(permit.pinned == activate && permit.consumed == (!source && !activate), "verification ownership");
                permit.pinned = false; // No transport in this fixture. drop_replies exercises real cleanup.
            }
        }
    }
    check(!runtime.slots[0].busy, "interrupted verification retained slot");
}

static void drop_replies(const std::shared_ptr<Model>& fixture) {
    auto model = std::make_shared<Model>(*fixture);
    model->entry["id"] = "drop";
    model->bytes = model->host = 4096;
    Temp tmp;
    auto trial = [&](const S& reply, const S& error, uint64_t denied = 0, int cancel_at = 0) {
        const auto marker = tmp.path / uid("unload_");
        auto& slot = runtime.slots[0];
        {
            auto permit = runtime.admit(model, "drop");
            check(&permit.slot == &slot, "drop slot");
            slot.child.start({"--drop-reply", reply, marker.string()}, {{"SHARED", "1"}, {"SLOT", "0"}});
            permit.begin();
            shared_memory.data->progress[0].store({SharedMemory::Command::pin, 0});
            shared_memory.data->workers[0].denied = denied;
            permit.pin(A{0, 0, "cold"}, 4);
            if (cancel_at) {
                slot.child.cancelled = [remaining = cancel_at]() mutable { return --remaining == 0; };
                expect_error(499, "cancelled", [&] { permit.activate(); });
                check(permit.pinned && slot.child.pid > 0, "killed pinned worker before begin");
            }
        }
        check(!slot.busy, "drop retained lease");
        if (error.empty()) {
            check(slot.model && slot.child.pid > 0 && slot.child.pending.empty(), "drop did not recycle");
            slot.child.send("probe");
            check(slot.child.line(1000) == "ok", "stale reply after drop");
            runtime.release();
            check(fs::exists(marker), "normal unload did not let the worker finish on EOF");
        } else {
            check(!slot.model && slot.child.pid < 0 && slot.child.fd < 0 && slot.child.pending.empty(),
                  "invalid drop recycled worker");
            const auto report = runtime.report();
            const auto& failed = report.at("sessions").at(0);
            check(failed.at("failure") == "pin" && failed.at("command") == "cache.pin" &&
                      failed.at("failure_code") == V(error) && failed.at("denied_bytes") == denied &&
                      failed.at("reserved_bytes") == 0, "drop expected " + error + ", got " + slot.failure_code);
        }
    };
    int probes = 0;
    check(model->unchanged([&] { ++probes; }), "drop model");
    trial("dropped", "", 0, 2); // During inventory.
    trial("dropped", "", 0, probes); // After model verification.
    trial("dropped", "", 0, probes + 1); // At the first write boundary.
    trial("dropped", "");
    trial("oops", "invalid_worker_reply");
    trial(R"("dropped")", "invalid_worker_reply");
    trial(R"({"worker_failure":false})", "invalid_worker_reply");
    trial(R"({"worker_failure":true,"worker_failure":true})", "invalid_worker_reply");
    trial(R"({"worker_failure":true})", "worker_execution_failed");
    trial(R"({"worker_failure":true})", "device_memory_limit", 4096);
    trial("dropped\n[999,0]", "invalid_worker_reply");
    trial("dropped\n", "invalid_worker_reply");
    trial("dropped", "");

    // Extra bytes can arrive after a clean acknowledgement and before reuse.
    int pair[2];
    check(socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0, "drop transport");
    Child child, peer;
    child.fd = pair[0];
    peer.fd = pair[1];
    auto ack = std::async(std::launch::async, [&] {
        check(peer.line(1000) == "drop", "drop request");
        peer.send("dropped");
    });
    child.drop_prefix();
    ack.get();
    check(::write(peer.fd, "[", 1) == 1, "delayed extra byte");
    expect_error(503, "invalid_worker_reply", [&] { child.send("next"); });
    char c;
    check(recv(peer.fd, &c, 1, MSG_DONTWAIT) < 0 && (errno == EAGAIN || errno == EWOULDBLOCK),
          "sent request to contaminated worker");
}

static void replacement_admission(const std::shared_ptr<Model>& fixture) {
    using namespace std::chrono_literals;
    auto model = std::make_shared<Model>(*fixture);
    model->entry["id"] = "replacement";
    model->bytes = model->host = 4096;
    auto& ledger = *shared_memory.data;
    const auto limit = ledger.device_limit;
    ledger.device_limit = ledger.expert_size + 8192;
    model->bytes += 4096;
    for (uint64_t media : {4096, 6144}) {
        expect_error(503, "device_memory_limit", [&] {
            runtime.admit(model, "media", {}, {8192, media + 1}, 100ms);
        });
        // With a busy preview the same request must wait, not discard a
        // fitting warm slot or consume the final byte twice.
        ledger.preview_device = 1;
        expect_error(429, "queue_timeout", [&] {
            runtime.admit(model, "media", {}, {8192, media}, 50ms);
        });
        ledger.preview_device = 0;
        auto grant = runtime.admit(model, "media", {}, {8192, media}, 100ms);
        auto& allocation = ledger.workers[grant.slot.index];
        const auto resident = 8192 - media;
        const auto original_slot = shared_memory.slot;
        shared_memory.slot = 8;
        check(!shared_memory.fits(1), "image worker ignored media reservation");
        shared_memory.slot = grant.slot.index;
        check(allocation.charge() == model->host + resident + 8192 && allocation.decode_device == media &&
                  !ledger.can_reserve(1, 1) && shared_memory.fits(resident) && !shared_memory.fits(resident + 1),
              "media device reservation");
        shared_memory.slot = original_slot;
        // Replace the cold estimate with a lower measured value.
        allocation.current = 2048;
        grant.healthy = true;
    }
    check(ledger.can_reserve(6144, 6144) && ledger.workers[0].charge() == model->host + 2048,
          "warm media device release");
    ledger.device_limit = limit;
    runtime.release();
    model->bytes = model->host;
    auto other = std::make_shared<Model>(*model);
    other->digest = "independent";
    other->entry["id"] = "independent";
    check(setenv("KS_TEST_STARTUP_REPLY", "\"ready\"", 1) == 0, "replacement fixture");
    for (bool replace : {false, true}) {
        auto grant = runtime.admit(model, "first");
        auto& slot = grant.slot;
        if (replace) {
            // The previous process dies after admission, before begin checks its status.
            check(slot.child.pid > 0 && kill(slot.child.pid, SIGKILL) == 0, "missing resident");
            siginfo_t info{};
            check(waitid(P_PID, slot.child.pid, &info, WEXITED | WNOWAIT) == 0, "resident exit");
        }
        bool sampled = false;
        slot.child.cancelled = [&] {
            if (!sampled && std::string_view(slot.phase.load()) == "warming") {
                sampled = true;
                check(!slot.retries, "unexpected startup retry");
                // Pause the owner before reading ready, with the second slot free.
                std::async(std::launch::async, [&] {
                    auto same = [&] { runtime.admit(model, "second", {}, {}, 200ms); };
                    if (replace) {
                        expect_error(503, "worker_recovering", same);
                    } else {
                        same();
                    }
                    runtime.admit(other, "independent", {}, {}, 200ms);
                }).get();
            }
            return false;
        };
        grant.begin();
        check(sampled && !slot.retries, "missed startup window");
        runtime.admit(model, "second", {}, {}, 200ms);
        grant.healthy = true;
    }
    unsetenv("KS_TEST_STARTUP_REPLY");
    runtime.release();
}

static void ledger_contention(const std::shared_ptr<Model>& fixture) {
    using namespace std::chrono_literals;
    auto model = std::make_shared<Model>(*fixture);
    model->entry["id"] = "ledger";
    model->host = model->bytes = 4096;
    auto held = [](auto action) {
        std::binary_semaphore acquired{0}, resume{0};
        std::jthread blocker([&] {
            SharedMemory::Lease ledger(shared_memory, 0);
            acquired.release();
            (void)resume.try_acquire_for(2s);
        });
        acquired.acquire();
        const auto start = AdmissionClock::now();
        action();
        resume.release();
        check(AdmissionClock::now() - start < 1s, "ledger contention delayed cancellation or admission");
    };
    auto chat = [&] { return runtime.admit(model, "ledger", {}, {}, 50ms); };
    held([&] {
        expect_error(429, "queue_timeout", [&] { chat(); });
        for (bool speech : {false, true}) {
            expect_error(429, "queue_timeout", [&] {
                runtime.admit_media(speech, 50ms, [] {}, [](const auto&, const auto&, const auto&) {});
            });
        }
        check(!runtime.queue.size(), "expired ledger waiter remained queued");
        MediaControl control;
        auto end = AdmissionClock::now() + 150ms;
        control.cancelled = [end] { return AdmissionClock::now() >= end; };
        Media media;
        A segments;
        expect_error(499, "cancelled", [&] {
            media.append(segments, O{{"type", "input_image"}, {"image_url", "data:image/png;base64,iVBORw0KGgo="}},
                         false, false, {}, "content", control);
        });
        check(!shared_memory.data->preview_host && !shared_memory.data->preview_device, "cancelled preview charged");
    });
    Child holder;
    holder.start({"--ledger-lock"}, {{"LOCK", std::to_string(shared_memory.lock)}});
    check(holder.line(2000) == "ready", "ledger lock handshake");
    const auto start = AdmissionClock::now();
    expect_error(429, "queue_timeout", [&] { chat(); });
    expect_error(503, "shutdown", [&] {
        int polls = 0;
        runtime.admit_media(true, 1s, [&] { if (++polls == 2) stopping = true; },
                            [](const auto&, const auto&, const auto&) {});
    });
    stopping = false;
    check(AdmissionClock::now() - start < 1s, "cross-process ledger ignored deadline");
    holder.close();
    auto cleanup = [&](size_t index, auto release, auto duplicate) {
        std::future<void> result;
        held([&] {
            const auto charge = shared_memory.data->workers[index].charge();
            check(charge, "expected original reservation");
            result = std::async(std::launch::async, release);
            check(result.wait_for(50ms) == std::future_status::timeout, "released without ledger");
            {
                std::lock_guard guard(runtime.mutex);
                check(index < 8 ? runtime.slots[index].busy : runtime.media_busy[index - 8], "slot released early");
                check(shared_memory.data->workers[index].charge() == charge, "charge released early");
            }
            expect_error(429, "queue_timeout", duplicate);
        });
        result.get();
        check(!shared_memory.data->workers[index].charge() &&
                  !(index < 8 ? runtime.slots[index].busy : runtime.media_busy[index - 8]),
              "cleanup retained charge or ownership");
    };
    auto permit = std::unique_ptr<Runtime::Permit>(new Runtime::Permit(chat()));
    cleanup(permit->slot.index, [&] { permit.reset(); }, [&] { chat(); });
    {
        auto warm = chat();
        warm.healthy = true;
    }
    cleanup(0, [] { runtime.release("ledger"); }, [&] { chat(); });

    check(!setenv("KS_TEST_SPEECH", "ok", 1), "speech fixture");
    auto plan = std::make_shared<embedded::SpeechPlan>(
        opt.exe, KS_SPEECH_SYNTHESIZE, "hello", "en", "test", 1, "", nullptr);
    unsetenv("KS_TEST_SPEECH");
    std::unique_ptr<embedded::SpeechTask> voice;
    auto speech = [&] {
        runtime.admit_media(true, 50ms, [] {}, [&](const auto& validate, const auto& verify, const auto& evict) {
            voice = std::make_unique<embedded::SpeechTask>(plan, validate, verify, evict);
        });
    };
    speech();
    cleanup(9, [&] { voice.reset(); }, speech);
#ifdef ENGINE_HAS_METAL_PROJECTION
    auto image = std::make_shared<engine::image::Plan>();
    image->bytes = 4096;
    image->verify = [](const auto&) {};
    std::unique_ptr<embedded::ImageTask> task;
    auto generate = [&] {
        runtime.admit_media(false, 50ms, [] {}, [&](const auto& validate, const auto& verify, const auto& evict) {
            task = std::make_unique<embedded::ImageTask>(image, validate, verify, evict);
        });
    };
    generate();
    cleanup(8, [&] { task.reset(); }, generate);
#endif
}

static void first_recovery_admission(const std::shared_ptr<Model>& fixture) {
    using namespace std::chrono_literals;
    // Preserve the executable digest but force posix_spawn to fail.
    Temp tmp;
    const auto executable = opt.exe;
    auto blocked = tmp.path / "blocked";
    fs::copy_file(executable, blocked);
    fs::permissions(blocked, fs::perms::owner_read);
    opt.exe = blocked;
    auto model = std::make_shared<Model>(*fixture);
    model->entry["id"] = "recovery";
    {
        auto interrupted = runtime.admit(model, "interrupted");
        stopping = true;
        expect_error(503, "shutdown", [&] { interrupted.begin(); });
        stopping = false;
        check(!interrupted.slot.retries, "retried startup during shutdown");
    }
    auto grant = runtime.admit(model, "same-session");
    auto& slot = grant.slot;
    std::atomic<bool> cancel = false;
    slot.child.cancelled = [&] { return cancel.load(); };
    std::exception_ptr failure;
    std::jthread worker;
    {
        // Hold cleanup between publication of the first retry and the counter update.
        SharedMemory::Lease ledger(shared_memory, 0);
        worker = std::jthread([&] {
            try {
                expect_error(499, "cancelled", [&] { grant.begin(); });
            } catch (...) {
                failure = std::current_exception();
            }
        });
        const auto until = AdmissionClock::now() + 5s;
        while (std::string_view(slot.phase.load()) != "recovering" && AdmissionClock::now() < until) {
            std::this_thread::sleep_for(1ms);
        }
        check(std::string_view(slot.phase.load()) == "recovering" && !slot.retries &&
                  std::string_view(slot.retry.load().reason) == "spawn", "first recovery window");
        cancel = true;
        // A duplicate named session cannot reserve memory, even on a free second slot.
        expect_error(503, "worker_recovering", [&] { runtime.admit(model, "same-session", {}, {}, 100ms); });
    }
    worker.join();
    opt.exe = executable;
    if (failure) std::rethrow_exception(failure);
    check(!slot.retries && !runtime.queue.size(), "cancelled cleanup counted a retry");
}

static void startup_replies(const std::shared_ptr<Model>& fixture) {
    const auto saved = opt;
    auto model = std::make_shared<Model>(*fixture);
    const S invalid = "invalid_worker_reply";
    auto run = [&](const char* lines, const S& error = "") {
        Resident slot;
        slot.model = model;
        check(setenv("KS_TEST_STARTUP_REPLY", lines, 1) == 0, "startup fixture");
        if (error.empty()) {
            slot.open_once();
        } else {
            expect_error(503, error, [&] { slot.open_once(); });
            check(slot.child.failure_code == error, "startup failure code");
        }
        unsetenv("KS_TEST_STARTUP_REPLY");
    };
    opt.compile_mib = 0;
    opt.mode = "native";
    opt.warmup = false;
    run("\"ready\"");
    run("\"ready\"\n[4,0]", invalid);
    run("\"ready\"\n[", invalid);
    run("\"decode\"\n\"ready\"", invalid);
    run("\"compiling\"\n\"ready\"", invalid);
    run("\"unknown\"", invalid);
    run("{}", invalid);
    run("false", "worker_initialization_failed");

    opt.warmup = true;
    run("\"ready\""); // Native sessions without a Metal graph skip warmup.
    run("\"prefill\"\n\"decode\"\n\"ready\"");
    run("\"decode\"\n\"verify\"\n\"ready\"", invalid);
    run("\"decode\"\n\"prefill\"\n\"ready\"", invalid);
    run("\"decode\"\n\"decode\"\n\"ready\"", invalid);
    run("\"prefill\"\n\"ready\"", invalid);
    run("\"decode\"\nfalse", "worker_initialization_failed");

    opt.compile_mib = 64;
    opt.mode = "mtp";
    opt.rows = 8;
    run("\"compiling\"\n\"prefill\"\n\"decode\"\n\"verify\"\n\"ready\"");
    run("\"decode\"\n\"verify\"\n\"ready\"", invalid);
    run("\"compiling\"\n\"compiling\"\n\"decode\"\n\"verify\"\n\"ready\"", invalid);
    run("\"compiling\"\n\"decode\"\n\"ready\"", invalid);
    run("\"compiling\"\nfalse", "worker_initialization_failed");
    model->entry["context"] = 3;
    run("\"compiling\"\n\"decode\"\n\"verify\"\n\"ready\"");
    run("\"compiling\"\n\"prefill\"\n\"decode\"\n\"verify\"\n\"ready\"", invalid);
    model->entry["context"] = 2;
    run("\"compiling\"\n\"decode\"\n\"ready\"");
    run("\"compiling\"\n\"decode\"\n\"verify\"\n\"ready\"", invalid);
    opt = saved;
}

int main(int argc, char** argv) try {
    using namespace ks;
    using namespace std::chrono_literals;
    if ((argc == 7 || argc == 8) && S(argv[1]) == "--media-worker" && S(argv[2]) == "probe") {
        puts(argc == 7 ? "[288,288,[0],1]" : "[288,288,[0],1,[1000,0,0,0,1000]]");
        return 0;
    }
    if (argc == 2 && S(argv[1]) == "--ledger-lock") {
        shared_memory.lock = std::stoi(std::getenv("KS_WORKER_LOCK"));
        shared_memory.attach();
        SharedMemory::Lease ledger(shared_memory, 0);
        if (auto bytes = std::getenv("KS_WORKER_DENIED")) {
            for (int i : {0, 9}) shared_memory.data->workers[i].record_denial(std::stoull(bytes));
        }
        std::cout << "ready" << std::endl;
        pollfd input{STDIN_FILENO, POLLIN, 0};
        poll(&input, 1, 3000);
        return 0;
    }
    if (argc == 3 && S(argv[1]) == "--cache-lock") {
        Lock guard(argv[2]);
        std::optional<SharedMemory::Lease> ram;
        if (auto fd = std::getenv("KS_WORKER_LOCK")) {
            shared_memory.lock = std::stoi(fd);
            ram.emplace(shared_memory, 1);
        }
        std::cout << "ready" << std::endl;
        pollfd input{STDIN_FILENO, POLLIN, 0};
        poll(&input, 1, 3000);
        return 0;
    }
    if (argc == 4 && S(argv[1]) == "--snapshot-turn") {
        ks_test::ModelLock model_lock;
        snapshot_turn(argv[2], argv[3]);
        return 0;
    }
    if (argc == 2 && S(argv[1]) == "--stall") {
        std::cout << "ready" << std::endl;
        std::this_thread::sleep_for(2s);
        return 0;
    }
    if (argc == 5 && S(argv[1]) == "--vision-turn") {
        ks_test::ModelLock model_lock;
        auto m = ks_model_open(argv[2], argv[3], 8192, "native", "bf16");
        check(m, ks_error_message());
        auto p = ks_prepare(m, KS_CHAT, read(argv[4]).c_str(), nullptr);
        check(p, ks_error_message());
        auto permit = ks_admit(p, nullptr);
        check(permit, ks_error_message());
        const auto& slot = permit->lease->permit->slot;
        const auto pid = slot.child.pid;
        const auto index = slot.index;
        unsigned turns = 0;
        std::jthread rival([&](std::stop_token stop) {
            while (!stop.stop_requested()) {
                struct flock f{};
                f.l_type = F_WRLCK;
                f.l_whence = SEEK_SET;
                f.l_start = 2;
                f.l_len = 1;
                if (fcntl(shared_memory.lock, F_GETLK, &f) == 0 && f.l_type != F_UNLCK && f.l_pid == pid &&
                    shared_memory.data->progress[index].load().command == SharedMemory::Command::encode) {
                    engine::runtime::DeviceTurn turn;
                    ++turns;
                }
                std::this_thread::sleep_for(1ms);
            }
        });
        auto g = ks_begin(p, permit);
        check(g, ks_error_message());
        for (;;) {
            auto event = ks_next(g);
            check(event, ks_error_message());
            if (j::parse(event).at("type") == "response.completed") break;
        }
        rival.request_stop();
        rival.join();
        ks_generation_close(g);
        ks_permit_close(permit);
        ks_prepared_close(p);
        ks_model_close(m);
        check(turns >= 2, "no device handoff between visual batches");
        return 0;
    }
    if (argc == 2 && S(argv[1]) == "--hold-turn") {
        engine::runtime::DeviceTurn turn(std::stoi(std::getenv("KS_WORKER_LOCK")));
        std::cout << "held" << std::endl;
        S line;
        std::getline(std::cin, line);
        return 0;
    }
    if (argc == 4 && S(argv[1]) == "--warmup-turn") {
        ks_test::ModelLock model_lock;
        shared_memory.create(fs::temp_directory_path().string(), 96ULL << 30, 96ULL << 30, 0);
        Child worker;
        {
            engine::runtime::DeviceTurn busy;
            worker.start({"--resident-worker", argv[3], "2048"},
                         {{"SHARED", std::to_string(shared_memory.fd)}, {"LOCK", std::to_string(shared_memory.lock)},
                          {"SLOT", "0"}, {"WARMUP", "1"}, {"DRAFT", "mtp"}, {"ID", S(64, 'a')}, {"RAM", "0"}},
                         argv[2]);
            check(worker.line(120000) == R"("prefill")", "warmup status blocked by device");
        }
        // Join the queue during prefill and inspect the last submitted command
        // while holding the turn. A single lock around warmup would reach ready first.
        auto command = [] { return shared_memory.data->progress[0].load().command; };
        const auto limit = AdmissionClock::now() + 30s;
        while (command() != SharedMemory::Command::prefix) {
            check(AdmissionClock::now() < limit, "warmup prefill not observed");
            std::this_thread::sleep_for(1ms);
        }
        {
            engine::runtime::DeviceTurn competitor;
            check(command() == SharedMemory::Command::prefix, "device held across warmup stages");
        }
        check(worker.line() == R"("decode")", "warmup decode");
        check(worker.line() == R"("verify")", "warmup verify");
        check(worker.line() == R"("ready")", "warmup ready");
        return 0;
    }
    if (argc == 7 && S(argv[1]) == "--media-worker" && S(argv[2]) == "turn") {
        auto fd = std::getenv("KS_WORKER_LOCK");
        if (!fd || std::getenv("KS_WORKER_SHARED") || std::getenv("KS_WORKER_SLOT")) return 1;
        struct flock f{};
        f.l_type = F_WRLCK;
        f.l_whence = SEEK_SET;
        f.l_start = 2;
        f.l_len = 1;
        if (fcntl(std::stoi(fd), F_GETLK, &f) < 0) return 1;
        std::cout << (f.l_type == F_UNLCK ? "[1,1,[0],1]" : "[2,1,[0],1]") << std::endl;
        return 0;
    }
    if (argc == 2 && S(argv[1]) == "--qwen-tts-worker") {
        S line;
        while (std::getline(std::cin, line)) {
            // Match the declared total so only the Qwen-specific checks can reject it.
            auto end = j::parse(field(j::parse(line).as_object(), "text")).as_object();
            if (end.contains("delay")) std::this_thread::sleep_for(400ms);
            auto audio = fixture_pcm(end.at("frames").to_number<unsigned>());
            audio["transcript"] = "private";
            std::cout << serialize(audio) << '\n' << serialize(end) << std::endl;
            if (end.contains("sent")) atomic(field(end, "sent"), std::to_string(getpid()));
        }
        std::this_thread::sleep_for(300ms); // Keep eviction observable during shutdown.
        return 0;
    }
    if (argc == 1 && std::getenv("KS_TEST_SPEECH")) return speech_worker(std::getenv("KS_TEST_SPEECH"));
    if (argc == 4 && S(argv[1]) == "--drop-reply") {
        S line;
        if (!std::getline(std::cin, line) || line != "drop") return 1;
        std::cout << argv[2] << std::endl;
        if (std::getline(std::cin, line) && line == "probe") {
            std::cout << "ok" << std::endl;
            if (!std::getline(std::cin, line) && std::cin.eof()) atomic(argv[3], "done");
        }
        return 0;
    }
    if (argc == 2 && S(argv[1]) == "--exit-now") {
        return 0;
    }
    if (argc == 2 && S(argv[1]) == "--prefix-worker") {
        // The request carries one scripted response per parent command.
        S line;
        while (std::getline(std::cin, line)) {
            auto script = j::parse(line);
            bool first = true;
            for (const auto& reply : script.as_array()) {
                if (!first && !std::getline(std::cin, line)) return 0;
                std::cout << str(reply) << std::endl;
                first = false;
            }
        }
        return 0;
    }
    if (argc == 2 && S(argv[1]) == "--slow-release") {
        char c;
        while (::read(STDIN_FILENO, &c, 1) > 0) {}
        std::this_thread::sleep_for(300ms);
        return 0;
    }
    if (argc == 4 && S(argv[1]) == "--resident-worker") {
        if (const auto* lines = std::getenv("KS_TEST_STARTUP_REPLY")) {
            std::puts(lines);
            std::fflush(stdout);
            char c;
            while (::read(STDIN_FILENO, &c, 1) > 0) {}
            return 0;
        }
        return 1; // Simulate a worker exiting before the ready handshake.
    }
    check(argc == 2 || argc == 3, "usage: ks_runtime_release MODEL_DIR [CUSTOM_VOICE_DIR]");
    ks_test::ModelLock model_lock;
    auto tokenizer = engine::QwenTokenizer::load(argv[1]);
    check(bool(tokenizer), "tokenizer");
    interrupt_protocol(*tokenizer);
    interrupt_preparation(*tokenizer);
    output_minimum(*tokenizer);
    {
        auto decoder = engine::QwenPieceDecoder::load(argv[1]);
        check(bool(decoder), "piece decoder");
        split_reasoning(*tokenizer, *decoder);
    }
    // Exercise byte-level alignment here. CLI reports only allow whole MiB of RAM.
    const auto page = uint64_t(getpagesize());
    for (const auto capacity : {uint64_t(1), page - 1, page}) {
        const auto size = sizeof(SharedMemory::Header) + capacity;
        const auto aligned = (size + page - 1) / page * page;
        check(SharedMemory::expert_padding(capacity) == aligned - size, "expert pool alignment");
    }
    opt.expert_mib = 0;
    shared_memory.create(fs::temp_directory_path().string(), 16ULL << 30, 16ULL << 30, 0);
    for (size_t i = 0; i < runtime.slots.size(); ++i) {
        runtime.slots[i].index = i;
    }
    opt.exe = fs::canonical(argv[0]).string();
    cleanup_boundaries();
    abnormal_release();
    cancel_tool_output(*tokenizer, true);
    cancel_tool_output(*tokenizer, false);
    contention();
    transport_limits();
    worker_errors();
    failure_priority();
    speech_formats();
    qwen_speech_options();
    shutdown_locks();
    stopping = true;
    const auto end = shutdown_deadline();
    check_drain(end - 1ms);
    expect_error(503, "shutdown", [&] { check_drain(end); });
    for (bool speech : {false, true}) {
        expect_error(503, "shutdown", [&] {
            runtime.admit_media(speech, 0ms, [] {}, [](const auto&, const auto&, const auto&) {});
        });
    }
    KSModel model{};
    model.model = std::make_shared<Model>(Model{O{{"context", 4096}}, {}, std::move(*tokenizer), 0, 0, 0, "fixture"});
    expect_error(503, "shutdown", [&] { runtime.admit(model.model); });
    stopping = false;
    auto& slot = runtime.slots[0];
#ifdef ENGINE_HAS_METAL_PROJECTION
    image_failures(model);
#endif
    auto install = [&] {
        slot.model = model.model;
        slot.label = "test";
        slot.target = embedded::key(*model.model, "s");
        slot.last = AdmissionClock::now() - language_idle_timeout;
        slot.failure.clear();
    };
    for (std::string_view action : {"unrelated", "stop", "expiry", "reset", "evict"}) {
        install();
        const auto now = AdmissionClock::now();
        auto ticket = runtime.queue.push("other", "wait", now + 50ms);
        runtime.queue.pressure(ticket, now);
        if (action == "expiry") {
            runtime.status(true);
        } else if (action == "reset") {
            check(ks_reset(&model, "s"), "session reset");
        } else if (action == "evict") {
            std::unique_lock lock(runtime.mutex);
            check(runtime.evict_language(lock), "eviction");
        } else {
            runtime.release(action == "stop" ? "test" : "other");
        }
        // Use a logical clock so scheduling latency cannot mask a missed retry.
        const bool unrelated = action == "unrelated";
        check(bool(slot.model) == unrelated && runtime.queue.backing_off(ticket, now + 1ms) == unrelated,
              "unexpected release state: " + S(action));
        runtime.queue.cancel(ticket);
    }
    install();
    auto denied = [] { return runtime.report().at("sessions").at(0).at("denied_bytes").to_number<uint64_t>(); };
    shared_memory.data->workers[0].denied = 4096;
    check(denied() == 4096, "live device denial");
    slot.failure = "warming";
    slot.close();
    check(denied() == 4096, "failure diagnostics");
    install();
    check(!denied(), "stale device denial on reuse");
    runtime.release();
    auto held = [] {
        auto plan = media_plan({"--media-worker", "turn", "unused", "image", "0", "-1"}, {}, 4096);
        return plan[0].as_int64() == 2;
    };
    check(!held(), "unexpected media turn");
    std::binary_semaphore started{0}, acquired{0};
    std::jthread contender;
    {
        engine::runtime::DeviceTurn outer;
        {
            engine::runtime::DeviceTurn inner;
            check(held(), "media did not inherit the device lock");
        }
        check(held(), "nested turn released the outer turn");
        contender = std::jthread([&] {
            started.release();
            engine::runtime::DeviceTurn turn;
            acquired.release();
        });
        started.acquire();
        check(!acquired.try_acquire_for(50ms), "concurrent thread entered active turn");
    }
    check(acquired.try_acquire_for(2s), "local device turn not released");
    contender.join();
    check(!held(), "outer turn not released");
    model_load_boundaries();
    http_delivery_boundaries();
    client_boundaries();
    speech_boundaries();
    install();
    slot.last = AdmissionClock::now();
    slot.committed = 128;
    auto generation = slot.generation;
    shared_memory.data->workers[0].current = 1ULL << 29;
    exit_worker(slot.child);
    slot.busy = true;
    runtime.status(true);
    check(slot.model && slot.child.pid > 0, "reaped active worker");
    slot.busy = false;
    runtime.report();
    check(!slot.model && !slot.committed && slot.generation > generation && slot.child.fd < 0 &&
              !shared_memory.data->workers[0].charge(), "dead language slot retained state");
    install();
    slot.child.start({"--slow-release"});
    {
        auto reaper = start_idle_reaper();
        std::unique_lock lock(runtime.mutex);
        check(runtime.changed.wait_for(lock, 2s, [&] { return slot.busy && slot.discard_on_release; }),
              "idle expiry blocked caller");
        lock.unlock();
        runtime.admit_media(true, 100ms, [] {}, [&](const auto& validate, const auto&, const auto&) {
            validate();
            check(slot.busy && slot.model, "independent admission waited for idle expiry");
        });
        lock.lock();
        runtime.media_busy[1] = false;
        runtime.changed.notify_all();
    }
    check(!slot.busy && !slot.model, "idle reaper failed to drain");
    reclamation(model);
    auto fixture = std::make_shared<Model>(*model.model);
    fixture->entry["path"] = argv[1];
    fixture->entry["manifest"] = O{{"draft", A{}}};
    fixture->files = inventory(argv[1]);
    verify_text_limits(*fixture);
    interrupt_verification(fixture);
    startup_replies(fixture);
    drop_replies(fixture);
    for (bool report : {true, false}) {
        auto resident = std::make_shared<Model>(*fixture);
        resident->entry["bits"] = 4;
        slot.model = resident;
        std::binary_semaphore started{0};
        std::jthread query;
        bool available;
        {
            SharedMemory::Lease ledger(shared_memory, 0);
            query = std::jthread([&] {
                started.release();
                if (report) runtime.report();
                else runtime.status();
            });
            started.acquire();
            std::this_thread::sleep_for(100ms);
            available = runtime.mutex.try_lock();
            if (available) runtime.mutex.unlock();
        }
        query.join();
        check(available, "ledger wait blocked admission");
        slot.model.reset();
    }
    replacement_admission(fixture);
    ledger_contention(fixture);
    first_recovery_admission(fixture);
    prefix_replies(fixture);
    prefix_boundaries(fixture);
    reply_boundaries(fixture);
    slot.model = fixture;
    slot.identity = fixture->digest;
    slot.busy = true;
    expect_error(503, "worker_recovery_exhausted", [&] {
        Runtime::Permit permit(runtime, slot, 0, "retry-audit");
        permit.begin();
    });
    const auto report = runtime.report();
    const auto& failed = report.at("sessions").at(0);
    check(failed.at("failure_code") == "worker_recovery_exhausted" && failed.at("recovery_attempts") == 2 &&
              failed.at("recovery_stage") == "warming" && failed.at("recovery_reason") == "worker_exit",
          "recovery diagnostics");
    if (argc == 3) {
        speech_snapshot_checks(argv[2]);
        speech_release(argv[2], model);
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
