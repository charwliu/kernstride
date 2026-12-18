// Included by server_audit.cpp inside its private test namespace.
struct VisualRun {
    S output, stop;
    std::vector<S> hashes;
    std::vector<int> ids;
    P logits;
    int input = 0, periodic = 0;
    std::vector<audit::VisualPlan::Span> spans;
    std::vector<S> positions;
};
struct VisualInput {
    S name;
    A parts;
    bool video = false;
    int target = 0;
    S follow, assistant;
    int prefix = 0, budget = 32;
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
    S headers;
    curl_easy_setopt(h, CURLOPT_HEADERFUNCTION, gather);
    curl_easy_setopt(h, CURLOPT_HEADERDATA, &headers);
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
    const std::regex release("execution_ms [^ ]+ request_id=" + request_header(headers) + "\n");
    for (int i = 0; i < 300; ++i) {
        auto log = read(logfile).substr(offset);
        if (std::regex_search(log, release)) {
            check(!log.contains("audit input ") && log.contains("audit token="), "cancellation after completion");
            fs::remove(root / "output.f32");
            std::cout << mode << " cancelled during generation" << std::endl;
            return;
        }
        usleep(50000);
    }
    throw Error("cancel did not release permit");
}
VisualRun run_visual(const VisualInput& item, const S& label, bool stream, bool chat, const S& expected, int width,
                     bool sample = false) {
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
        history.emplace_back(O{{"role", "assistant"}, {"content", item.assistant}});
        history.emplace_back(O{{"role", "user"}, {"content", item.follow}});
    }
    const int budget = sample ? 6 : item.budget;
    O body{{"model", "audit"},
           {"temperature", sample ? 0.7 : 0.0},
           {"stream", stream},
           {chat ? "max_tokens" : "max_output_tokens", budget},
           {chat ? "messages" : "input", history}};
    if (export_matrix) {
        body["instructions"] = "Reasoning effort is set to off.";
    }
    auto offset = fs::file_size(logfile);
    S request_id;
    auto response = post("http://" + host + endpoint, serialize(body), 200, stream, &request_id);
    auto log = read(logfile).substr(offset);
    VisualRun r;
    audit::VisualStream events(chat);
    if (stream) {
        events.feed(str(response));
        check(events.done, "missing stream terminator");
    } else {
        events.response = audit::visual_result(response.as_object(), chat);
    }
    if (stream) {
        for (int i = 0; i < 100 && !log.contains(" response_id="); ++i) {
            usleep(10000);
            log = read(logfile).substr(offset);
        }
    }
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
    check(expected.empty() || expected == "periodic" || source == expected,
          "unexpected " + source + " cache: " + item.name);
    const audit::VisualPlan plan(log);
    r.input = plan.input;
    const int delta = plan.delta;
    check(!item.target || item.target == r.input, "long input token count");
    if (expected == "ram" || expected == "ssd") {
        check(cached == r.input - 1, "snapshot cursor");
    }
    if (expected == "cold") {
        check(cached == 0, "cold cursor");
    }
    if (expected == "periodic") {
        check(cached == item.prefix && source == "ssd", "wrong periodic fallback");
    }
    if (!item.follow.empty() && expected.empty()) {
        check(cached == item.prefix && item.prefix > 0, "wrong longest reusable image prefix");
    }
    if (item.name == "start16k") {
        check(plan.spans.front().start == 16384, "16K start");
    }
    if (item.name == "end16k") {
        check(plan.spans.front().end == 16384, "16K end");
    }
    r.spans = plan.spans;
    if (item.name.ends_with("16k")) {
        if (item.name == "cut16k") {
            check(plan.safe(16384) < 16384, "missing visual crossing");
        }
        if (expected == "cold") {
            const auto target = plan.safe(16384);
            r.periodic = target;
            check(log.contains("prefix published tokens=" + std::to_string(target) + " ") &&
                      (target == 16384 || !log.contains("prefix published tokens=16384 ")),
                  "unsafe periodic snapshot");
        }
    }
    const std::regex row("fp32 ([0-9a-f]{64}) top1=([0-9]+)");
    for (std::sregex_iterator i(log.begin(), log.end(), row), end; i != end; ++i) {
        r.hashes.push_back((*i)[1].str());
        r.ids.push_back(std::stoi((*i)[2].str()));
    }
    audit::visual_accounting(
        events.response, chat, log, r.input, cached, int(r.ids.size()), budget, r.stop == "stop", request_id);
    check(
        log.contains("audit stopped=" + std::to_string(r.stop == "stop") + " budget=" + std::to_string(budget) + "\n"),
        "worker stop reason");
    const std::regex token("audit token=([0-9]+) cursor=([0-9]+) rope=([0-9]+)");
    size_t pos = 0;
    for (std::sregex_iterator it(log.begin(), log.end(), token), end; it != end; ++it, ++pos) {
        const auto& m = *it;
        const int cursor = r.input + int(pos);
        check(std::stoi(m[1]) < int(audit::vocabulary) && (sample || std::stoi(m[1]) == r.ids.at(pos)) &&
                  std::stoi(m[2]) == cursor && std::stoi(m[3]) == cursor + delta,
              "committed cursor or text M-RoPE");
        r.positions.push_back(m.str());
    }
    check(pos == r.ids.size(), "incomplete position trace");
    const std::regex boundary("audit cursor=([0-9]+) delta=(-?[0-9]+)");
    A prefill;
    int last = -1;
    for (std::sregex_iterator it(log.begin(), log.end(), boundary), end; it != end; ++it) {
        const int cursor = std::stoi((*it)[1]);
        check(last < 0 ? cursor == cached : cursor > last, "nonmonotone commit");
        check(std::stoi((*it)[2]) == plan.offset(last < 0 ? cursor : plan.safe(cursor)), "boundary delta");
        if (cursor > 0 && cursor < r.input) {
            prefill.emplace_back(cursor);
        }
        last = cursor;
    }
    check(last == r.input + int(pos) - 1, "final commit");
    auto& usage = events.response.accounting;
    auto details = usage.is_null() ? nullptr : &usage.at(chat ? "completion_tokens_details" : "output_tokens_details");
    // The anchor was already emitted. At the 128K edge there is
    // insufficient KV space even for a padded full-width tree.
    const int physical = item.name == "end128k" ? std::min(width, budget - 1) : width;
    auto summary = audit::visual_rounds(
        log, sample ? "sample" : mode, sample ? 0 : physical, r.ids.size(), r.stop == "stop", details);
    summary += audit::stage_timings(log);
    const std::regex config("audit config (mode=([a-z0-9]+) kv=(bf16|int8) rows=([0-9]+) prefill=[0-9]+ overlap=[01] "
                            "ram=[0-9]+ disk=[0-9]+ feature_ram=[0-9]+ feature_disk=[0-9]+)\n");
    check(std::regex_search(log, match, config) && match[2] == mode && match[3] == matrix_kv &&
              (mode != "dflash2" || std::stoi(match[4]) == width),
          "wrong visual configuration");
    summary += " " + match[1].str();
    int visual = 0;
    for (const auto& span : plan.spans) {
        visual += span.end - span.start;
    }
    int frames = 0;
    const std::regex video("audit video times=(\\[[^\n]+?\\]) slots=(\\[[^\n]+?\\]) overlap=([01])");
    A videos;
    for (std::sregex_iterator it(log.begin(), log.end(), video), end; it != end; ++it) {
        auto times = j::parse((*it)[1].str()).as_array();
        auto slots = j::parse((*it)[2].str()).as_array();
        check(times.size() == slots.size() && !times.empty(), "video sampling plan");
        int n = int(times.size());
        check((*it)[3] == "0" || n % 2 == 1, "unpaired overlap slots");
        frames += (*it)[3] == "1" ? (n + 1) / 2 : n;
        videos.emplace_back(O{{"times_us", times}, {"slots", slots}});
    }
    check((frames > 0) == item.video, "missing video sampling plan");
    summary += " sampled_frames=" + std::to_string(frames) + " visual_tokens=" + std::to_string(visual);
    source = audit::visual_source(source, log, label.ends_with("-isolated") || export_matrix);
    if (!stream && !chat && !sample) {
        A grids;
        for (const auto& span : plan.spans) {
            grids.emplace_back(A{span.start, span.height, span.width});
        }
        O manifest{{"run", label},
                   {"case", item.name},
                   {"source", source},
                   {"output", r.output},
                   {"stop", r.stop},
                   {"input", r.input},
                   {"frames", frames},
                   {"videos", videos},
                   {"visual_tokens", visual},
                   {"grid", grids},
                   {"config", match[1].str()}};
        if (export_matrix) {
            check(fs::file_size(root / "output.f32") == r.ids.size() * audit::vocabulary * sizeof(float),
                  "visual reference logits extent");
            check(fs::file_size(root / "prompt.u32") == size_t(r.input) * sizeof(uint32_t),
                  "visual reference prompt extent");
            A tokens;
            for (auto id : r.ids) {
                tokens.emplace_back(id);
            }
            check(!prefill.empty() && prefill.back() == r.input - 1, "missing prefill tail");
            manifest["prefill_ends"] = prefill;
            manifest["tokens"] = tokens;
            manifest["delta"] = plan.delta;
            manifest["weights"] = j::parse(read(root / "model-audit.json")).at("manifest").at("files");
            const auto destination = fs::path(std::getenv("KS_MATRIX_EXPORT")) / item.name;
            check(fs::create_directory(destination), "fresh export directory");
            auto copy = [&](const S& name) {
                fs::copy_file(root / name, destination / name);
                fs::remove(root / name);
            };
            copy("prompt.u32");
            for (size_t i = 0; i < plan.spans.size(); ++i) {
                copy(std::to_string(i) + ".bf16");
                copy(std::to_string(i) + ".f32");
            }
            fs::copy_file(root / "output.f32", destination / "output.f32");
            atomic(destination / "manifest.json", serialize(manifest));
        }
        std::cout << "manifest " << serialize(manifest) << std::endl;
    }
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
    if (item.name == "end128k" && width && budget == 2) {
        check(!log.contains("audit round=") && !log.contains("audit tree "), "tail must use scalar decode");
    }
    if (!sample && r.ids.size() >= 3 && width >= 4) {
        check(log.contains("audit tree physical=" + std::to_string(physical) + " "),
              "requested DFlash2 width was not exercised");
    } else if (!sample && r.ids.size() >= 3 && width == 2) {
        check(log.contains(" valid=2 parents=0,0, "), "missing MTP pair");
    }
    std::cout << label << " " << item.name << " " << source << " input=" << r.input << " restored=" << cached
              << " tokens=" << r.ids.size() << " " << summary
              << std::endl;
    return r;
}
void read_visual_row(std::ifstream& file, std::vector<float>& row, const VisualRun& run, size_t i) {
    check(bool(file.read(reinterpret_cast<char*>(row.data()), row.size() * sizeof(float))), "missing FP32 row");
    audit::check_row(row, run.ids.at(i), run.hashes.at(i));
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
    size_t matched = 0;
    std::ifstream left(a.logits, std::ios::binary), right(b.logits, std::ios::binary);
    std::vector<float> x(audit::vocabulary), y(audit::vocabulary);
    // Validate even the divergent suffix, but compare only rows with identical history.
    for (size_t i = 0; i < std::max(a.ids.size(), b.ids.size()); ++i) {
        if (i < a.ids.size()) {
            read_visual_row(left, x, a, i);
        }
        if (i < b.ids.size()) {
            read_visual_row(right, y, b, i);
        }
        if (i >= comparable) continue;
        matched += a.ids[i] == b.ids[i];
        identical &= std::memcmp(x.data(), y.data(), x.size() * sizeof(float)) == 0;
        for (size_t j = 0; j < x.size(); ++j) {
            const double d = std::abs(double(x[j]) - y[j]);
            peak = std::max(peak, d);
            sum += d * d;
        }
    }
    const bool tokens = a.ids == b.ids && a.output == b.output && a.stop == b.stop;
    const bool bits = identical && a.hashes == b.hashes;
    check(a.input == b.input && a.spans == b.spans, "visual plan differs: " + name);
    if (tokens) {
        check(a.positions == b.positions, "state positions differ: " + name);
    }
    std::cout << name << " tokens=" << tokens << " bits=" << bits << " first_fork=" << (a.ids == b.ids ? 0 : common + 1)
              << " top1_matches=" << matched << " same_history_rows=" << comparable << " max_abs=" << peak
              << " rmse=" << std::sqrt(sum / (comparable * x.size())) << std::endl;

    return audit::visual_equivalent(tokens, bits, exact);
}
void visual_matrix(const char* const* argv, bool full) {
    if (const char* kv = std::getenv("KS_MATRIX_KV")) {
        matrix_kv = kv;
        check(matrix_kv == "bf16" || matrix_kv == "int8", "invalid KS_MATRIX_KV");
    }
    auto image = [](const S& file) {
        return O{{"type", "input_image"}, {"image_url", "data:image/png;base64," + base64(read(file), false)}};
    };
    O a = image(argv[4]), b = image(argv[5]), c = image(argv[6]);
    if (export_matrix) {
        for (auto* image : {&a, &b, &c}) {
            (*image)["detail"] = "original";
        }
    }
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
    if (export_matrix) {
        const char* output = std::getenv("KS_MATRIX_EXPORT");
        check(output && *output && fs::create_directory(output), "set KS_MATRIX_EXPORT to a fresh output path");
        fs::permissions(output, fs::perms::owner_all);
        // Retain the byte vocabulary for independent offline answer decoding.
        const auto tokenizer = P(argv[2]) / "tiktoken.model";
        if (fs::is_regular_file(tokenizer)) {
            fs::copy_file(tokenizer, P(output) / "tiktoken.model");
        }
        mode = "native";
        Server server(0, 0);
        clip["temporal_mode"] = "paired";
        samples.push_back({"paired", {clip, question}, true});
        samples.push_back({"frames", {a, b, c, question}});
        samples.push_back({"duplicate", {a, a, question}});
        for (const auto& item : samples) {
            auto run = run_visual(item, "export", false, false, "cold", 0);
            std::ifstream file(run.logits, std::ios::binary);
            std::vector<float> row(audit::vocabulary);
            for (size_t i = 0; i < run.ids.size(); ++i) {
                read_visual_row(file, row, run, i);
            }
            fs::remove(run.logits);
        }
        const auto duplicate = P(output) / "duplicate";
        for (S ext : {".f32", ".bf16"}) {
            check(read(duplicate / ("0" + ext)) == read(duplicate / ("1" + ext)), "duplicate export mismatch");
        }
        return;
    }
    std::map<S, VisualRun> baseline;
    bool equal = true;
    const char* filter = std::getenv("KS_MATRIX_WIDTH");
    const S selected = filter ? filter : "all";
    check(selected == "all" || selected == "0" || selected == "2" || selected == "4" || selected == "8" ||
              selected == "16",
          "invalid KS_MATRIX_WIDTH");
    for (int configured : {0, 2, 4, 8, 16, -1}) {
        if (configured < 0 && (!full || long_matrix || selected != "all")) {
            continue;
        }
        // Keep the documented default independent of the implementation constant.
        const int width = configured < 0 ? 8 : configured;
        if (width && selected != "all" && selected != std::to_string(width)) {
            continue;
        }
        mode = width == 0 ? "native" : width == 2 ? "mtp" : "dflash2";
        const S label = mode + "-" + (configured < 0 ? "default" : std::to_string(width));
        // Do not let another width's snapshots evict this run's periodic
        // boundaries or collide with the fault injection by token count.
        if (fs::is_directory(root / "prefix-v1")) {
            for (const auto& file : fs::directory_iterator(root / "prefix-v1")) {
                if (file.path().extension() == ".ksp" || file.path().extension() == ".ksv") {
                    fs::remove(file.path());
                }
            }
        }
        std::map<S, VisualRun> cold;
        {
            Server server(long_matrix ? 4096 : full ? 2048 : 512, configured);
            if (long_matrix && !width) {
                auto calibration = run_visual(samples.front(), "calibrate", false, false, "cold", width);
                samples.clear();
                const auto span = calibration.spans.front();
                for (auto [name, target] :
                     std::vector<std::pair<S, int>>{{"start16k", 16384 + calibration.input - span.start},
                                                    {"cut16k", 16384 + calibration.input - (span.start + span.end) / 2},
                                                    {"end16k", 16384 + calibration.input - span.end},
                                                    {"end128k", 131072 - 3}}) {
                    if ((S(argv[3]) == "--matrix-16k" && name == "end128k") ||
                        (S(argv[3]) == "--matrix-128k" && name != "end128k")) continue;
                    S padding;
                    for (int j = 0; j < target - calibration.input; ++j) {
                        padding += name == "start16k" ? " z" : name == "end16k" ? " a" : target < 20000 ? " x" : " y";
                    }
                    A parts{O{{"type", "input_text"}, {"text", padding}}, a, question};
                    if (name.ends_with("16k")) {
                        // A periodic snapshot needs at least 2048 remaining tokens.
                        S tail;
                        for (int i = 0; i < 2048; ++i) {
                            tail += " b";
                        }
                        parts.emplace_back(O{{"type", "input_text"}, {"text", tail}});
                        target += 2048;
                    }
                    samples.push_back({name, parts, false, target});
                    if (name == "end128k") {
                        samples.back().budget = 3;
                    }
                }
            }
            for (auto& item : samples) {
                if (!item.follow.empty()) {
                    item.assistant = baseline.at("image").output;
                    check(!item.assistant.empty(), "missing generated image reply");
                    item.prefix = cold.at("image").input - 1;
                }
                auto run = run_visual(item, label, false, false, item.follow.empty() ? "cold" : "", width);
                if (!width) {
                    baseline[item.name] = run;
                } else {
                    equal &= compare_visual(baseline.at(item.name), run, label + "/" + item.name, false);
                }
                cold[item.name] = run;
                if (item.name == "end128k") {
                    check(run.ids.size() == 3, "need three tokens to exercise tail budget");
                    auto limited = item;
                    limited.budget = 2;
                    auto scalar = run_visual(limited, label + "-tail", false, false, "ram", width);
                    check(scalar.ids.size() == 2 &&
                              std::equal(scalar.hashes.begin(), scalar.hashes.end(), run.hashes.begin()),
                          "single-step tail differs");
                }
                auto replay = run_visual(item, label + "-ram", true, !item.video, "ram", width);
                compare_visual(run, replay, label + "/ram/" + item.name, true);
                fs::remove(replay.logits);
            }
            if (full && !long_matrix) {
                const auto& image = samples.front();
                auto streamed = run_visual(image, label + "-responses", true, false, "", width);
                compare_visual(cold.at(image.name), streamed, label + "/responses", true);
                auto sampled = run_visual(image, label + "-sample", false, true, "", width, true);
                // A sampled token need not be the argmax. Check the complete
                // finite row and logged argmax independently of the chosen ID.
                std::ifstream rows(sampled.logits, std::ios::binary);
                std::vector<float> row(audit::vocabulary);
                for (size_t i = 0; i < sampled.ids.size(); ++i) {
                    read_visual_row(rows, row, sampled, i);
                }
                cancel_visual(image);
                auto recovered = run_visual(image, label + "-cancel", false, false, "", width);
                compare_visual(cold.at(image.name), recovered, label + "/cancel", true);
            }
        }
        if (full && !long_matrix) {
            Server isolated(0, configured, 0, true);
            for (auto& item : samples) {
                if (item.name == "image" || item.name == "video") {
                    continue;
                }
                auto fresh = run_visual(item, label + "-isolated", false, false, "cold", width);
                compare_visual(cold.at(item.name), fresh, label + "/isolated/" + item.name, true);
                fs::remove(fresh.logits);
            }
        }
        if (full) {
            // Inspect the private directory between server lifetimes. Distinguish
            // missing publications from a failure to restore a retained image.
            std::map<int, std::vector<P>> snapshots;
            if (long_matrix) {
                for (const auto& file : fs::directory_iterator(root / "prefix-v1")) {
                    if (file.path().extension() != ".ksp") continue;
                    std::ifstream in(file.path(), std::ios::binary);
                    uint64_t size = 0;
                    check(bool(in.read(reinterpret_cast<char*>(&size), 8)) && size <= 1048576, "snapshot header");
                    in.seekg(72);
                    S header(size, ' ');
                    check(bool(in.read(header.data(), size)), "truncated header");
                    snapshots[j::parse(header).as_array()[2].to_number<int>()].push_back(file.path());
                }
                std::map<int, size_t> required;
                for (const auto& item : samples) {
                    const auto& first = cold.at(item.name);
                    ++required[first.input - 1];
                    if (item.name == "end128k") {
                        for (int i = 1; i <= 7; ++i) ++required[i * 16384];
                    } else {
                        ++required[first.periodic];
                    }
                }
                for (auto [cursor, count] : required) {
                    check(snapshots[cursor].size() == count, "missing or duplicate snapshot at " + std::to_string(cursor));
                }
            }
            Server server(0, configured);
            for (auto& item : samples) {
                auto replay = run_visual(item, label + "-ssd", false, !item.video, "ssd", width);
                compare_visual(cold.at(item.name), replay, label + "/ssd/" + item.name, true);
                fs::remove(replay.logits);
            }
            if (long_matrix) {
                // Keep the headers intact. A bad payload must fail during
                // load and trigger another search below that candidate.
                const auto damage = [&](int cursor) {
                    const auto& paths = snapshots.at(cursor);
                    check(paths.size() == 1, "ambiguous fault injection");
                    fs::resize_file(paths.front(), fs::file_size(paths.front()) - 1);
                };
                for (auto item : samples) {
                    const bool tail = item.name == "end128k";
                    const auto& first = cold.at(item.name);
                    damage(first.input - 1);
                    if (tail) damage(7 * 16384);
                    item.prefix = tail ? 6 * 16384 : first.periodic;
                    auto replay = run_visual(item, label + "-fallback", false, false, "periodic", width);
                    compare_visual(first, replay, label + "/fallback/" + item.name, true);
                    fs::remove(replay.logits);
                }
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
