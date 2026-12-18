#include "../../tools/server/native.hpp"
#include "qwen4_audit_checks.hpp"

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

int main() try {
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
