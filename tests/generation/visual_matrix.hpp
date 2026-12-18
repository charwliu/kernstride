// Included by server_audit.cpp inside its private test namespace.
struct VisualRun {
    S output, stop;
    std::vector<S> hashes;
    std::vector<int> ids;
    P logits;
    int input = 0;
    std::vector<S> positions;
};
struct VisualInput {
    S name;
    A parts;
    bool video = false;
    int target = 0;
    S follow;
};
// Disconnect after the first published text delta. The server must retire the
// interrupted worker before the next request can consume a snapshot.
void cancel_visual(const VisualInput& item) {
    auto offset = fs::file_size(logfile);
    const S url = "http://" + host + "/v1/responses";
    const S body = serialize(O{{"model", "audit"},
                               {"temperature", 0},
                               {"stream", true},
                               {"max_output_tokens", 32},
                               {"input", A{O{{"role", "user"}, {"content", item.parts}}}}});
    audit::VisualStream received(false);
    std::unique_ptr<CURL, decltype(&curl_easy_cleanup)> handle(curl_easy_init(), curl_easy_cleanup);
    auto h = handle.get();
    check(h, "cancel curl");
    curl_easy_setopt(h, CURLOPT_URL, url.c_str());
    curl_easy_setopt(h, CURLOPT_PROXY, "");
    curl_easy_setopt(h, CURLOPT_TIMEOUT, 600L);
    curl_easy_setopt(h, CURLOPT_POSTFIELDS, body.c_str());
    curl_easy_setopt(h, CURLOPT_WRITEDATA, &received);
    auto interrupt = +[](char* data, size_t size, size_t count, void* target) -> size_t {
        auto& stream = *static_cast<audit::VisualStream*>(target);
        try {
            stream.feed({data, size * count}, true);
            return stream.response.text.empty() ? size * count : 0;
        } catch (...) {
            return 0; // Never propagate C++ exceptions through libcurl.
        }
    };
    curl_easy_setopt(h, CURLOPT_WRITEFUNCTION, interrupt);
    check(curl_easy_perform(h) == CURLE_WRITE_ERROR && !received.response.text.empty(),
          "missing cancellation point");
    for (int i = 0; i < 300; ++i) {
        auto log = read(logfile).substr(offset);
        if (log.contains("execution_ms ")) {
            check(!log.contains("audit input ") && log.contains("audit token="), "cancellation after completion");
            fs::remove(root / "output.f32");
            std::cout << mode << " cancelled during generation" << std::endl;
            return;
        }
        usleep(50000);
    }
    throw Error("cancel did not release permit");
}
VisualRun run_visual(const VisualInput& item, const S& label, bool stream, bool chat, const S& expected, int width) {
    const S endpoint = item.video ? "/kernstride/v1/responses" : chat ? "/v1/chat/completions" : "/v1/responses";
    A content;
    for (const auto& part : item.parts) {
        if (!chat) {
            content.emplace_back(part);
        } else if (part.at("type") == "input_text") {
            content.emplace_back(O{{"type", "text"}, {"text", part.at("text")}});
        } else {
            content.emplace_back(O{{"type", "image_url"}, {"image_url", O{{"url", part.at("image_url")}}}});
        }
    }
    A history{O{{"role", "user"}, {"content", content}}};
    if (!item.follow.empty()) {
        history.emplace_back(O{{"role", "assistant"}, {"content", "Acknowledged."}});
        history.emplace_back(O{{"role", "user"}, {"content", item.follow}});
    }
    O body{{"model", "audit"},
           {"temperature", 0},
           {"stream", stream},
           {chat ? "max_tokens" : "max_output_tokens", 32},
           {chat ? "messages" : "input", history}};
    auto offset = fs::file_size(logfile);
    auto response = post("http://" + host + endpoint, serialize(body), 200, stream);
    auto log = read(logfile).substr(offset);
    VisualRun r;
    audit::VisualStream events(chat);
    if (stream) {
        events.feed(str(response));
        check(events.done, "missing stream terminator");
    } else {
        events.response = audit::visual_result(response.as_object(), chat);
    }
    const auto response_id = str(events.response.id);
    check(events.response.model == "audit", "wrong response model");
    r.output = events.response.text;
    r.stop = events.response.status;
    if (r.stop == "completed") {
        r.stop = "stop";
    }
    if (r.stop == "incomplete") {
        r.stop = "length";
    }
    check(!r.stop.empty(), "missing terminal event");
    std::smatch match;
    check(std::regex_search(log, match, std::regex("prefix ([a-z]+) ([0-9]+) ")), "missing cache source");
    auto source = match[1].str();
    auto cached = std::stoi(match[2]);
    check(expected.empty() || source == expected, "unexpected " + source + " cache: " + item.name);
    check(std::regex_search(log, match, std::regex("audit input=([0-9]+) delta=(-?[0-9]+)")), "input plan");
    r.input = std::stoi(match[1]);
    const int delta = std::stoi(match[2]);
    check(!item.target || item.target == r.input, "long input token count");
    if (expected == "ram" || expected == "ssd") {
        check(cached == r.input - 1, "snapshot cursor");
    }
    if (expected == "cold") {
        check(cached == 0, "cold cursor");
    }
    if (!item.follow.empty()) {
        check(cached > 0, "append/fork prefix not reused");
    }
    int shift = 0;
    const std::regex segment("audit visual start=([0-9]+) height=([0-9]+) width=([0-9]+) base=([0-9]+)");
    bool crossed = false;
    for (std::sregex_iterator it(log.begin(), log.end(), segment), end; it != end; ++it) {
        const auto& m = *it;
        int start = std::stoi(m[1]), h = std::stoi(m[2]), w = std::stoi(m[3]);
        check(std::stoi(m[4]) == start + shift && start + h * w <= r.input, "visual position");
        shift += std::max(h, w) - h * w;
        if (start < 16384 && start + h * w > 16384) {
            crossed = true;
            if (item.name == "cut16k" && expected == "cold") {
                check(log.contains("prefix published tokens=" + std::to_string(start) + " ") &&
                          !log.contains("prefix published tokens=16384 "),
                      "periodic snapshot inside the visual segment or missing safe snapshot");
            }
        }
        r.positions.push_back(m.str());
    }
    check(shift == delta && (item.name != "cut16k" || crossed), "visual boundary or RoPE delta");
    const std::regex row("fp32 ([0-9a-f]{64}) top1=([0-9]+)");
    for (std::sregex_iterator i(log.begin(), log.end(), row), end; i != end; ++i) {
        r.hashes.push_back((*i)[1].str());
        r.ids.push_back(std::stoi((*i)[2].str()));
    }
    check(!r.ids.empty() && log.contains(" output " + std::to_string(r.ids.size()) +
                                         " response_id=" + response_id + " request_id="), "visual row count");
    const std::regex token("audit token=([0-9]+) cursor=([0-9]+) rope=([0-9]+)");
    size_t pos = 0;
    for (std::sregex_iterator it(log.begin(), log.end(), token), end; it != end; ++it, ++pos) {
        const auto& m = *it;
        const int cursor = r.input + int(pos);
        check(std::stoi(m[1]) == r.ids.at(pos) && std::stoi(m[2]) == cursor && std::stoi(m[3]) == cursor + delta,
              "committed cursor or text M-RoPE");
        r.positions.push_back(m.str());
    }
    check(pos == r.ids.size(), "incomplete position trace");
    const std::regex boundary("audit cursor=([0-9]+) delta=(-?[0-9]+)");
    int last = -1;
    for (std::sregex_iterator it(log.begin(), log.end(), boundary), end; it != end; ++it) {
        const int cursor = std::stoi((*it)[1]);
        check(last < 0 ? cursor == cached : cursor > last, "nonmonotone commit");
        int expectedDelta = 0;
        for (std::sregex_iterator span(log.begin(), log.end(), segment); span != end; ++span) {
            const int start = std::stoi((*span)[1]), h = std::stoi((*span)[2]), w = std::stoi((*span)[3]);
            if (start + h * w <= cursor) {
                expectedDelta += std::max(h, w) - h * w;
            }
        }
        check(std::stoi((*it)[2]) == expectedDelta, "boundary delta");
        last = cursor;
    }
    check(last == r.input + int(pos) - 1, "final commit");
    auto summary = audit::visual_rounds(log, mode, width, r.ids.size(), r.stop == "stop");
    if (log.contains("vision encoded rows=")) summary += " feature=encoded";
    if (log.contains("vision hit rows=")) summary += " feature=ram";
    if (log.contains("vision ssd rows=")) summary += " feature=ssd";
    if (label.ends_with("-feature")) {
        check(log.contains("vision ssd rows=") && !log.contains("vision encoded") && !log.contains("vision hit"),
              "expected isolated SSD feature hit");
    }
    r.logits = root / (label + "-" + item.name + ".f32");
    fs::rename(root / "output.f32", r.logits);
    check(fs::file_size(r.logits) == r.ids.size() * audit::vocabulary * sizeof(float), "logit extent");
    if (r.ids.size() >= 3 && width >= 4) {
        check(log.contains("audit tree physical=" + std::to_string(width) + " "),
              "requested DFlash2 width was not exercised");
    } else if (r.ids.size() >= 3 && width == 2) {
        check(log.contains(" valid=2 parents=0,0, "), "missing MTP pair");
    }
    std::cout << label << " " << item.name << " " << source << " input=" << r.input << " restored=" << cached
              << " tokens=" << r.ids.size() << " " << summary
              << std::endl;
    return r;
}
bool compare_visual(const VisualRun& a, const VisualRun& b, const S& name, bool exact) {
    const size_t rows = std::min(a.ids.size(), b.ids.size());
    size_t common = 0;
    while (common < rows && a.ids[common] == b.ids[common]) {
        ++common;
    }
    const size_t comparable = std::min(rows, common + 1);
    double peak = 0, sum = 0;
    bool identical = true;
    std::ifstream left(a.logits, std::ios::binary), right(b.logits, std::ios::binary);
    std::vector<float> x(audit::vocabulary), y(audit::vocabulary);
    auto read_row = [](std::ifstream& file, std::vector<float>& row, const VisualRun& run, size_t i) {
        check(bool(file.read(reinterpret_cast<char*>(row.data()), row.size() * sizeof(float))), "missing FP32 row");
        audit::check_row(row, run.ids.at(i), run.hashes.at(i));
    };
    // Validate even the divergent suffix, but compare only rows with identical history.
    for (size_t i = 0; i < std::max(a.ids.size(), b.ids.size()); ++i) {
        if (i < a.ids.size()) read_row(left, x, a, i);
        if (i < b.ids.size()) read_row(right, y, b, i);
        if (i >= comparable) continue;
        identical &= std::memcmp(x.data(), y.data(), x.size() * sizeof(float)) == 0;
        for (size_t j = 0; j < x.size(); ++j) {
            const double d = std::abs(double(x[j]) - y[j]);
            peak = std::max(peak, d);
            sum += d * d;
        }
    }
    const bool tokens = a.ids == b.ids && a.output == b.output && a.stop == b.stop;
    const bool bits = identical && a.hashes == b.hashes;
    if (tokens) {
        check(a.positions == b.positions, "state positions differ: " + name);
    }
    std::cout << name << " tokens=" << tokens << " bits=" << bits << " first_fork=" << (a.ids == b.ids ? 0 : common + 1)
              << " same_history_rows=" << comparable << " max_abs=" << peak
              << " rmse=" << std::sqrt(sum / (comparable * x.size())) << std::endl;
    check(!exact || (tokens && bits), "cache replay mismatch " + name);
    return tokens && bits;
}
void visual_matrix(const char* const* argv, bool full) {
    auto image = [](const S& file) {
        return O{{"type", "input_image"}, {"image_url", "data:image/png;base64," + base64(read(file), false)}};
    };
    O a = image(argv[4]), b = image(argv[5]), c = image(argv[6]);
    O clip{{"type", "input_video"}, {"video_data", "data:video/mp4;base64," + base64(read(argv[7]), false)}};
    O question{{"type", "input_text"}, {"text", "Read all visible codes in order. Return only the codes."}};
    std::vector<VisualInput> samples{{"image", {a, question}}, {"video", {clip, question}, true}};
    if (full && !long_matrix) {
        samples.push_back({"frames", {a, b, c, question}});
        samples.push_back({"repeat", {a, question, a, question}});
        samples.push_back({"mixed", {b, question, clip, a, question}, true});
        samples.push_back({"append", {a, question}, false, 0, "Read the code again."});
        samples.push_back({"fork", {a, question}, false, 0, "Repeat it in lowercase."});
    }
    check(setenv("KS_VISION_AUDIT_DIR", root.c_str(), 1) == 0, "visual audit directory");
    std::map<S, VisualRun> baseline;
    bool equal = true;
    const char* filter = std::getenv("KS_MATRIX_WIDTH");
    const S selected = filter ? filter : "all";
    check(selected == "all" || selected == "0" || selected == "2" || selected == "4" || selected == "8" ||
              selected == "16",
          "invalid KS_MATRIX_WIDTH");
    for (int width : {0, 2, 4, 8, 16}) {
        if (width && selected != "all" && selected != std::to_string(width)) {
            continue;
        }
        mode = width == 0 ? "native" : width == 2 ? "mtp" : "dflash2";
        const S label = mode + "-" + std::to_string(width);
        std::map<S, VisualRun> cold;
        {
            Server server(long_matrix ? 4096 : full ? 2048 : 512, width);
            if (long_matrix && !width) {
                auto calibration = run_visual(samples.front(), "calibrate", false, false, "cold", width);
                samples.clear();
                for (int target : {16384 + 48, 131072 - 32}) {
                    S padding;
                    for (int j = 0; j < target - calibration.input; ++j) {
                        padding += target < 20000 ? " x" : " y";
                    }
                    samples.push_back({target < 20000 ? "cut16k" : "end128k",
                                       {O{{"type", "input_text"}, {"text", padding}}, a, question},
                                       false,
                                       target});
                }
            }
            for (auto& item : samples) {
                auto run = run_visual(item, label, false, false, item.follow.empty() ? "cold" : "", width);
                if (!width) {
                    baseline[item.name] = run;
                } else {
                    equal &= compare_visual(baseline.at(item.name), run, label + "/" + item.name, false);
                }
                cold[item.name] = run;
                auto replay = run_visual(item, label + "-ram", true, !item.video, "ram", width);
                compare_visual(run, replay, label + "/ram/" + item.name, true);
                fs::remove(replay.logits);
            }
            if (full && !long_matrix) {
                cancel_visual(samples.front());
            }
        }
        if (full) {
            Server server(0, width);
            for (auto& item : samples) {
                auto replay = run_visual(item, label + "-ssd", false, !item.video, "ssd", width);
                compare_visual(cold.at(item.name), replay, label + "/ssd/" + item.name, true);
                fs::remove(replay.logits);
            }
            if (!long_matrix) {
                // This server has no RAM cache. Remove only private prefix snapshots
                // so the same input must prefill again from persisted visual features.
                for (const auto& file : fs::directory_iterator(root / "prefix-v1")) {
                    if (file.path().extension() == ".ksp") fs::remove(file.path());
                }
                for (const auto& item : samples) {
                    if (item.name != "image" && item.name != "video") continue;
                    auto replay = run_visual(item, label + "-feature", false, false, "cold", width);
                    compare_visual(cold.at(item.name), replay, label + "/feature/" + item.name, true);
                    fs::remove(replay.logits);
                }
            }
        }
    }
    check(equal, "cross-mode visual mismatch (see per-case metrics)");
}
