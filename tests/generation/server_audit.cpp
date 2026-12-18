// Explicit local GPU acceptance. The service, registry and snapshots live under a private directory.
#include "model_lock.hpp"
#include <cmath>
#include <cstring>
#include <curl/curl.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/wait.h>
#include <thread>
#include "../../tools/server/native.hpp"
#include "qwen4_audit_checks.hpp"
#include "visual_contract.hpp"
#include "visual_rounds.hpp"
using namespace ks;
namespace {
S host, exe, mode;
P root, logfile;
int port;
bool images;
bool verification;
bool long_matrix = false;
bool tail_matrix = false;
bool export_matrix = false;
S matrix_kv = "bf16";
pid_t start(std::vector<S> args) {
    args.insert(args.begin(), exe);
    std::vector<char*> av;
    for (auto& x : args) {
        av.push_back(x.data());
    }
    av.push_back(nullptr);
    auto pid = fork();
    check(pid >= 0, "fork");
    if (!pid) {
        int log = open(logfile.c_str(), O_WRONLY | O_CREAT | O_APPEND, 0600);
        if (log < 0) {
            _exit(125);
        }
        dup2(log, 1);
        dup2(log, 2);
        close(log);
        execv(exe.c_str(), av.data());
        _exit(127);
    }
    return pid;
}
void cli(std::vector<S> args) {
    auto pid = start(args);
    int status;
    check(waitpid(pid, &status, 0) == pid && status == 0, "CLI command");
}
struct Server {
    pid_t pid;
    Server(int ram, int rows, int memory = 0, bool isolated = false) {
        std::vector<S> args{"serve",
                            "--video",
                            "--sessions",
                            "1",
                            "--cache-ram-mib",
                            std::to_string(ram),
                            "--cache-ssd-mib",
                            verification || export_matrix || isolated ? "0"
                            : long_matrix                             ? "24576"
                                                                      : "4096"};
        if (isolated || export_matrix) {
            args.insert(args.end(), {"--feature-ssd-mib", "0"});
        }
        if (matrix_kv == "int8") {
            args.insert(args.end(), {"--kv-format", matrix_kv});
        }
        if (long_matrix) {
            // All seven periodic images and P-1 must fit the per-request
            // write budget. The 16K fallback fixtures run separately.
            args.insert(args.end(), {"--cache-write-mib", "20480"});
        }
        if (memory) {
            args.insert(args.end(), {"--memory-mib", std::to_string(memory)});
        }
        if (!ram) args.insert(args.end(), {"--feature-ram-mib", "0"});
        if (mode != "native") {
            args.push_back("--" + mode);
        }
        if (mode == "dflash2" && rows > 0) {
            args.insert(args.end(), {"--verify-rows", std::to_string(rows)});
        }
        if (verification) {
            args.insert(args.end(), {"--capture-verification", (root / "samples").string(), "--capture-round", "3"});
        }
        pid = start(args);
        for (int i = 0; i < 200; i++) {
            check(waitpid(pid, nullptr, WNOHANG) == 0, "server startup");
            if (fs::is_socket(root / ("control-" + std::to_string(port) + ".sock"))) {
                return;
            }
            usleep(50000);
        }
        kill(pid, SIGKILL);
        waitpid(pid, nullptr, 0);
        throw Error("startup timeout");
    }
    ~Server() {
        kill(pid, SIGTERM);
        waitpid(pid, nullptr, 0);
    }
};
struct Record {
    S text;
    std::vector<S> rows;
    bool operator==(const Record&) const = default;
};
size_t gather(char* data, size_t a, size_t b, void* out) {
    static_cast<S*>(out)->append(data, a * b);
    return a * b;
}
S request_header(const S& headers) {
    std::smatch m;
    check(std::regex_search(headers, m, std::regex("\r\nX-Request-ID: (req_[0-9a-f]{32})\r\n")), "missing request ID");
    return m[1].str();
}
V post(const S& url, const S& body, long expected = 200, bool stream = false, S* request_id = nullptr) {
    S headers;
    S reply;
    std::unique_ptr<CURL, decltype(&curl_easy_cleanup)> handle(curl_easy_init(), curl_easy_cleanup);
    auto h = handle.get();
    check(h, "curl");
    curl_easy_setopt(h, CURLOPT_URL, url.c_str());
    curl_easy_setopt(h, CURLOPT_PROXY, "");
    curl_easy_setopt(h, CURLOPT_TIMEOUT, 600L);
    curl_easy_setopt(h, CURLOPT_POSTFIELDS, body.c_str());
    curl_easy_setopt(h, CURLOPT_WRITEFUNCTION, gather);
    curl_easy_setopt(h, CURLOPT_WRITEDATA, &reply);
    curl_easy_setopt(h, CURLOPT_HEADERFUNCTION, gather);
    curl_easy_setopt(h, CURLOPT_HEADERDATA, &headers);
    check(curl_easy_perform(h) == CURLE_OK, "request");
    long code = 0;
    check(curl_easy_getinfo(h, CURLINFO_RESPONSE_CODE, &code) == CURLE_OK && code == expected, "HTTP status " + reply);
    if (request_id) {
        *request_id = request_header(headers);
    }
    return stream ? V(reply) : j::parse(reply);
}
Record ask(S sample, S origin, S feature = {}) {
    const bool video = images && P(sample).extension() == ".mp4";
    S url = "http://" + host + (video ? "/kernstride" : "") + "/v1/responses";
    O req{{"model", "audit"}, {"max_output_tokens", images ? video ? 22 : 12 : 36}};
    if (images) {
        S data = (video ? "data:video/mp4;base64," : "data:image/png;base64,") + base64(read(sample), false);
        O media{{"type", video ? "input_video" : "input_image"}, {video ? "video_data" : "image_url", data}};
        O text{{"type", "input_text"},
               {"text",
                video ? "Read the three codes in the video in order. Return only the codes."
                      : "Read the code in this image. Reply only with the code."}};
        req["input"] = A{O{{"role", "user"}, {"content", A{media, text}}}};
    } else {
        req["input"] = sample;
    }
    const auto pos = fs::file_size(logfile);
    auto result = post(url, serialize(req));
    check(!result.as_object().contains("error") || result.at("error").is_null(), serialize(result));
    auto& usage = result.at("usage");
    auto cached = usage.at("input_tokens_details").at("cached_tokens").to_number<int>();
    check(cached == (origin == "cold" ? 0 : usage.at("input_tokens").to_number<int>() - 1), "prefix cursor");
    auto log = read(logfile).substr(pos);
    check(log.contains("prefix " + origin + " "), "restore source");
    if (!feature.empty()) {
        check(log.contains("vision " + feature + " rows="), "missing visual feature source: " + feature);
        if (feature == "ssd") {
            check(!log.contains("vision encoded") && !log.contains("vision hit"), "unexpected feature recompute");
        }
    }
    if (mode != "native") {
        check(std::regex_search(log, std::regex("decode=" + mode + " verified=[1-9][0-9]* rounds=[1-9]")),
              "verification not exercised");
    }
    Record r{str(result.at("output").at(0).at("content").at(0).at("text")), {}};
    std::regex row("fp32 [0-9a-f]{64} top1=[0-9]+");
    for (std::sregex_iterator i(log.begin(), log.end(), row), end; i != end; ++i) {
        r.rows.push_back(i->str());
    }
    check(!r.rows.empty() && r.rows.size() == usage.at("output_tokens").to_number<size_t>(), "missing full logits");
    std::cout << mode << " " << origin << " " << cached << " " << r.rows.size() << " " << r.text << std::endl;
    return r;
}
#include "visual_matrix.hpp"
} // namespace
int main(int argc, char** argv) {
    long_matrix = argc == 8 && (S(argv[3]) == "--matrix-long" || S(argv[3]) == "--matrix-16k" ||
                                      S(argv[3]) == "--matrix-128k");
    export_matrix = argc == 8 && S(argv[3]) == "--matrix-export";
    const bool matrix =
        argc == 8 && (S(argv[3]) == "--matrix" || S(argv[3]) == "--matrix-full" || long_matrix || export_matrix);
    verification = argc == 5 && S(argv[4]) == "--verification" && (S(argv[3]) == "mtp" || S(argv[3]) == "dflash2");
    if (!verification && argc != 4 && argc != 7 && argc != 8) {
        std::cerr << "ks_server_audit EXE MODEL_DIR native|mtp|dflash2 [a.png b.png clip.mp4 [ROWS] | --verification]\n"
                  << "ks_server_audit EXE MODEL_DIR --matrix|--matrix-full|--matrix-long|--matrix-16k|--matrix-128k|--matrix-export a.png b.png "
                     "c.png clip.mp4\n";
        return 2;
    }
    ks_test::ModelLock model_lock(ks_test::ModelLock::Lifetime::server_tree);
    Temp temp;
    try {
        root = temp.path;
        logfile = root / "audit.log";
        exe = fs::canonical(argv[1]);
        mode = argv[3];
        images = argc >= 7;
        port = 20000 + arc4random_uniform(25000);
        host = "127.0.0.1:" + std::to_string(port);
        setenv("KERNSTRIDE_HOST", host.c_str(), 1);
        setenv("KERNSTRIDE_HOME", root.c_str(), 1);
        audit::configure_visual_audit(verification);
        unsetenv("KS_VISION_EXPORT");
        if (export_matrix) {
            check(!setenv("KS_VISION_EXPORT", "1", 1), "enable visual export");
        }
        unsetenv("KERNSTRIDE_API_KEY");
        int rows = argc == 8 && !matrix ? std::stoi(argv[7]) : 8;
        auto spec = root / "Modelfile";
        atomic(spec,
               "FROM " + serialize(V(fs::canonical(argv[2]).string())) +
                   (verification || (matrix && !long_matrix) ? "\nPARAMETER num_ctx 8192\n" : "\nPARAMETER num_ctx 131072\n"));
        cli({"create", "audit", "-f", spec.string()});
        if (matrix) {
            // Keep periodic fallback fixtures independent of eviction by
            // the much larger 128K snapshots.
            if (S(argv[3]) != "--matrix-128k") {
                visual_matrix(argv, S(argv[3]) == "--matrix-full" || long_matrix);
            }
            if (long_matrix && S(argv[3]) != "--matrix-16k") {
                tail_matrix = true;
                visual_matrix(argv, true);
            }
            return 0;
        }
        S a =
            images
                ? argv[4]
                : "List the first 100 positive integer numbers, with one space between numbers. Do not add commentary.";
        S b = images ? argv[5] : "What are the names of the planets in the solar system? Please start with Mercury.";
        Record ref, clip;
        const auto url = "http://" + host + "/v1/responses";
        if (verification) {
            Server server(0, rows);
            const auto request =
                serialize(O{{"model", "audit"}, {"input", a}, {"max_output_tokens", 36}, {"temperature", 0}});
            const auto manifest = sha(serialize(j::parse(read(root / "model-audit.json")).at("manifest")));
            S reference, profile;
            size_t position = 0;
            for (int i = 0; i < 2; ++i) {
                auto offset = fs::file_size(logfile);
                S id;
                auto result = post(url, request, 200, false, &id);
                const auto log = read(logfile).substr(offset);
                std::smatch m;
                check(
                    std::regex_search(
                        log,
                        m,
                        std::regex("audit captured round=3 position=([0-9]+) profile=([^ ]+) request_id=" + id + "\n")),
                    "missing third round");
                if (!i) {
                    profile = m[2].str();
                    position = std::stoull(m[1]);
                    check(profile.ends_with("/" + manifest + "/" + sha("")), "wrong model or media identity");
                }
                check(profile == m[2].str() && position == std::stoull(m[1]), "capture position changed");
                check(result.at("usage").at("input_tokens_details").at("cached_tokens").to_number<int>() == 0,
                      "cold capture");
                auto output = serialize(result.at("output").at(0).at("content"));
                if (!i) {
                    reference = output;
                }
                check(output == reference, "generation mismatch");
            }
            std::vector<S> samples;
            for (auto& file : fs::directory_iterator(root / "samples")) {
                samples.push_back(audit::check_capture(file.path() / "fixture.json", mode, profile, position));
            }
            check(samples.size() == 2 && samples.front() == samples.back(), "verification samples differ");
            std::cout << mode << " round 3 passed all 83 checkpoints\n";
            return 0;
        }
        const auto probe = serialize(O{{"model", "audit"}, {"input", "Hello"}, {"max_output_tokens", 1}});
        {
            Server low(0, rows, 1);
            check(post(url, probe, 503).at("error").at("message") == "memory budget", "admission budget");
        }
        {
            Server server(512, rows);
            ref = ask(a, "cold");
            auto registry = root / "model-audit.json";
            auto original = read(registry);
            auto damaged = j::parse(original);
            damaged.at("manifest").at("files").at(0).at(2) = S(64, '0');
            atomic(registry, serialize(damaged));
            check(post(url, probe, 503).at("error").at("message") == "artifact identity", "changed manifest");
            atomic(registry, original);
            ask(b, "cold");
            check(ask(a, "ram") == ref, "RAM logits");
            if (images) {
                clip = ask(argv[6], "cold");
                check(ask(argv[6], "ram") == clip, "video RAM logits");
            }
        }
        auto dir = root / "prefix-v1";
        {
            Server server(0, rows);
            check(ask(a, "ssd") == ref, "SSD logits");
            if (images) {
                check(ask(argv[6], "ssd") == clip, "video SSD logits");
                // Prefix hits skip the tower entirely. Isolate the feature cache in
                // this private fixture and require a fresh prefill from its bytes.
                for (const auto& f : fs::directory_iterator(dir)) {
                    if (f.path().extension() == ".ksp") {
                        fs::remove(f.path());
                    }
                }
                check(ask(a, "cold", "ssd") == ref, "SSD feature logits");
                check(ask(argv[6], "cold", "ssd") == clip, "video SSD feature logits");
            }
        }
        for (auto& f : fs::directory_iterator(dir)) {
            if (f.path().extension() != ".ksp" && f.path().extension() != ".ksv") {
                continue;
            }
            std::fstream file(f.path(), std::ios::in | std::ios::out | std::ios::binary);
            file.seekg(-1, std::ios::end);
            char x;
            file.get(x);
            file.seekp(-1, std::ios::end);
            file.put(x ^ 1);
            check(bool(file), "corrupt fixture");
        }
        {
            Server server(0, rows);
            check(ask(a, "cold", images ? "encoded" : "") == ref, "corruption fallback");
            cli({"clear-cache"});
            for (auto& f : fs::directory_iterator(dir)) {
                check(f.path().extension() != ".ksp" && f.path().extension() != ".ksv", "clear");
            }
        }
        std::cout << "Full FP32 row hashes, RAM, SSD restart, corruption and clear passed\n";
    }
    catch (std::exception& e) {
        std::cerr << e.what() << "\n";
        if (fs::exists(logfile)) {
            auto log = read(logfile);
            std::cerr << log.substr(log.size() > 1400 ? log.size() - 1400 : 0);
        }
        return 1;
    }
}
