#include "../../src/runtime/verification_trace.hpp"
#include "../../tools/server/native.hpp"
#include "qwen4_audit_checks.hpp"
#include "visual_rounds.hpp"

using namespace engine::validation;
using namespace std::string_literals;

template <class F>
void reject(F test) {
    try {
        test();
    }
    catch (const std::exception&) {
        return;
    }
    throw std::runtime_error("Invalid Qwen4 audit input accepted");
}

void verification_checks() {
    engine::runtime::VerificationTrace trace;
    reject([&] { trace.validate(7, 2, {}); });
    trace.tokens = {7, 8};
    trace.parents = {0, 0};
    trace.accepted = {0};
    trace.logits.resize(2 * audit::vocabulary);
    trace.logits[8] = 1;
    const uint32_t stop[] = {8};
    trace.validate(7, 1, {});
    trace.validate(7, 2, stop);
    reject([&] { trace.validate(7, 2, {}); });
    trace.accepted.push_back(1);
    trace.validate(7, 2, {});
    reject([&] { trace.validate(7, 2, stop); });
    reject([&] { trace.validate(7, 1, {}); });
    trace.tokens.push_back(8);
    trace.parents.push_back(0);
    trace.logits.resize(3 * audit::vocabulary);
    reject([&] { trace.validate(7, 2, {}); });

    const std::string pair = R"(worker_first_token_ms 2.000
audit round=1 valid=2 parents=0,0, accepted=0, physical=2 depth=1
worker_decode_ms 1.000 tokens=1
audit verification_gpu_ns=0 unavailable=1 peak_bytes=300 matched_pair_end=1
proposed=1 accepted=1 tree_rows=2
verification max_physical_rows=2 max_valid_rows=2 max_depth=1
decode=mtp verified=1 rounds=1
)";
    auto end = audit::visual_rounds(pair, "mtp", 2, 2, true);
    ks::check(end.contains("hit_rate=1.000000") && end.contains("verification_gpu_ns=N/A"), "terminal pair");
    reject([&] { audit::visual_rounds(pair, "mtp", 2, 2, false); });

    const std::string log = R"(worker_first_token_ms 2.000
audit round=1 valid=3 parents=0,0,0, accepted=0,2, physical=4 depth=1
worker_decode_ms 1.000 tokens=2
audit verification_gpu_ns=200 unavailable=0 peak_bytes=300 matched_pair_end=0
proposed=2 accepted=1 tree_rows=4
verification max_physical_rows=4 max_valid_rows=3 max_depth=1
decode=dflash2 verified=2 rounds=1
)";
    auto summary = audit::visual_rounds(log, "dflash2", 4, 3, false);
    ks::check(summary.contains("acceptance=0.500000") && summary.contains("hit_rate=1.000000"), "visual ratios");
    for (auto [key, replacement] :
         std::initializer_list<std::pair<std::string, std::string>>{{"0,0,0,", "0,1,0,"},
                                                                    {"0,2,", "0,1,2,"},
                                                                    {"depth=1", "depth=2"},
                                                                    {"valid=3", "valid=2"},
                                                                    {"accepted=1", "accepted=0"},
                                                                    {"proposed=2", "proposed=3"},
                                                                    {"rounds=1", "rounds=2"},
                                                                    {"verified=2", "verified=3"},
                                                                    {"max_valid_rows=3", "max_valid_rows=4"},
                                                                    {"round=1", "round=0"},
                                                                    {"matched_pair_end=0", "matched_pair_end=1"},
                                                                    {"tokens=2", "tokens=3"}}) {
        auto copy = log;
        copy.replace(copy.find(key), key.size(), replacement);
        reject([&] { audit::visual_rounds(copy, "dflash2", 4, 3, false); });
    }
}
int main() try {
    verification_checks();
    for (auto value : {"0", "", "1"}) {
        for (bool verification : {false, true}) {
            setenv("KS_VISION_AUDIT_BY_SLOT", value, 1);
            setenv("KS_VISION_AUDIT_DIR", "/unused", 1);
            audit::configure_visual_audit(verification);
            ks::check(!getenv("KS_VISION_AUDIT_BY_SLOT") && !getenv("KS_VISION_AUDIT_DIR") &&
                          (getenv("KS_VISION_AUDIT") == nullptr) == verification,
                      "visual output isolation");
        }
    }
    auto parse = [](std::string text) {
        std::istringstream in(text);
        return audit::token_ids(in, 3);
    };
    ks::check(parse("0 248319\n") == std::vector<uint32_t>{0, 248319}, "valid IDs");
    for (auto tail : {"+", "-", "-4294967295", "4294967296", "248320", "3x", "3 4"}) {
        reject([&] { parse("1 2 "s + tail); });
    }

    std::vector<float> row(audit::vocabulary);
    auto digest = [&] { return content_sha256(std::as_bytes(std::span(row))).value(); };
    row[5] = row[6] = 4;
    auto hash = digest();
    audit::check_row(row, 5, hash);
    reject([&] { audit::check_row(row, 6, hash); });
    row[0] = 1;
    reject([&] { audit::check_row(row, 5, hash); });
    for (float v : {NAN, INFINITY, -INFINITY}) {
        row[10] = v;
        reject([&] { audit::check_row(row, 5, digest()); });
    }

    ks::Temp tmp;
    Checkpoint tensor;
    tensor.shape = {row.size()};
    tensor.source.path = tmp.path / "state.bin";
    tensor.source.bytes = row.size() * sizeof(float);
    auto write = [&] {
        tensor.source.sha256 = digest();
        std::ofstream(tensor.source.path, std::ios::binary)
            .write(reinterpret_cast<const char*>(row.data()), tensor.source.bytes);
    };
    write();
    reject([&] { audit::check_tensor(tensor); });
    row[10] = 0;
    write();
    audit::check_tensor(tensor);
    std::filesystem::resize_file(tensor.source.path, tensor.source.bytes - 1);
    reject([&] { audit::check_tensor(tensor); });

    Fixture fixture;
    fixture.capacity = 8192;
    fixture.execution_profile = "mtp/bf16/2/test";
    fixture.input_ids = {1, 2};
    auto add = [&](CheckKind kind, std::optional<uint32_t> layer = {}) {
        auto& point = fixture.checkpoints.emplace_back();
        point.kind = kind;
        point.layer = layer;
        point.position = 2;
        point.policy.threshold = Threshold{};
        if (kind == CheckKind::key || kind == CheckKind::value) {
            point.dtype = engine::DType::bf16;
        }
    };
    add(CheckKind::verification);
    fixture.checkpoints.front().metadata = engine::json::parse(R"({"accepted":[0]})").value();
    add(CheckKind::logits);
    add(CheckKind::ple, 1);
    for (uint32_t layer = 0; layer < 40; ++layer) {
        if (layer % 4 == 3) {
            add(CheckKind::key, layer);
            add(CheckKind::value, layer);
        } else {
            add(CheckKind::recurrent, layer);
            add(CheckKind::convolution, layer);
        }
    }
    auto check = [&] { audit::check_coverage(fixture, "mtp"); };
    check();
    auto& last = fixture.checkpoints.back();
    last.position = 1;
    reject(check);
    last.position = 2;
    last.dtype = engine::DType::f16;
    reject(check);
    last.dtype = engine::DType::bf16;
    last.kind = CheckKind::key;
    reject(check);
    last.kind = CheckKind::stage;
    reject(check);
    fixture.checkpoints.pop_back();
    reject(check);
    return 0;
}
catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
