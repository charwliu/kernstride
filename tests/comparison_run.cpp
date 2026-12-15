/** @file
 * @brief 比较收集器的独立观察账本、首差保留、原生契约与文件故障测试；不执行模型/GPU。
 */
#include <array>
#include <bit>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <limits>
#include <print>
#include <unistd.h>

#include "comparison_run.hpp"
#include "fixtures/logprob_reference.hpp"
#include "generation_output.hpp"

namespace {
using namespace engine;
using namespace engine::validation;
using namespace engine::cli_compare;
using V = json::Value; ///< 私有测试样本。
namespace fs = std::filesystem;

/** @brief 检查契约。 @param value 条件。 @param message 失败原因。 */
void check(bool value, std::string_view message) {
    require(value, ErrorCode::numerical, message);
}

/** @brief 提取成功值。 @tparam T 成功类型。 @param value 下层结果。 @return 值。 */
template <class T>
T take(Result<T> value) {
    if (!value) {
        fail(value.error().code, value.error().message);
    }
    return std::move(*value);
}

/** @brief 返回可变对象字段。 @param value 对象。 @param key 键。 @return 字段。 */
V& at(V& value, std::string_view key) {
    return std::get<V::Object>(value.data).at(std::string(key));
}

/** @brief 返回首个私有检查点。 @param value 文档。 @return 检查点。 */
V& point(V& value) {
    return std::get<V::Array>(at(value, "checkpoints").data).front();
}

/** @brief 每组独占且自动清理的临时目录。 */
struct Temporary {
    fs::path root; ///< 本次目录。
    /** @brief 同进程重复调用也不复用路径。 */
    Temporary() {
        static uint64_t serial = 0;
        root = fs::temp_directory_path() / std::format("muser-comparison-run-{}-{}", ::getpid(), serial++);
        check(fs::create_directory(root), "Exclusive comparison test root");
    }
    /** @brief 无抛出清理本次目录。 */
    ~Temporary() {
        std::error_code ec;
        fs::remove_all(root, ec);
    }
};

/** @brief 独立原始有限值、负零和非正规数编码。 */
constexpr std::array<uint32_t, 3> original{0x3f800000, 0x80000000, 1};

/** @brief 从独立位模式生成测试实际值。 @param words 原始位。 @return F32。 */
std::vector<float> floats(std::span<const uint32_t> words) {
    std::vector<float> result;
    for (const auto value : words) {
        result.push_back(std::bit_cast<float>(value));
    }
    return result;
}

/** @brief 写测试拥有的文件，供受控源改写反例使用。
 * @param path 私有文件。 @param bytes 全部位。
 */
void write(const fs::path& path, std::span<const std::byte> bytes) {
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    file.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    file.close();
    check(static_cast<bool>(file), "Private file write");
}

/** @brief 样本元数据使用虚构模型身份，仅用于收集器，绝不访问该模型。
 * @param root 私有目录。 @return 可变私有JSON。
 */
V document(const fs::path& root) {
    write(root / "reference.f32", std::as_bytes(std::span(original)));
    return take(json::parse(R"({"schema":"engine-comparison-fixture-v1","architecture":"qwen4exp",
      "execution_profile":"qwen4-cpu-fixture-v1","coverage":"declared_checkpoints",
      "model_artifact":{"files":[{"filename":"never-open.gguf","bytes":1,"sha256":"0000000000000000000000000000000000000000000000000000000000000000"}]},
      "reference":{"kind":"backend_consistency","implementation":"unit-only","revision":{"kind":"git","value":"0000000000000000000000000000000000000000"},"execution":"teacher_forced_single_token","numerics":"unit-only"},
      "input_mode":"token_ids","capacity":2,"input_ids":[7],"required_checks":["first"],
      "checkpoints":[{"id":"first","position":1,"kind":"stage","layer":0,"stage":"test","dtype":"F32LE","shape":[3],"axes":["element"],"metadata":null,
        "source":{"file":"reference.f32","bytes":12,"sha256":"1281269205cf42a760c05d8180662ca83d128dddd212d2e13bed30b61054db70"},"threshold":{"mode":"bitwise"},"infinity":"reject"}]})"));
}

/** @brief 严格解析私有收集器样本。 @param value 文档。 @param root 样本目录。 @return 计划。 */
Fixture parse(const V& value, const fs::path& root) {
    return take(parse_fixture(value, root / "fixture.json"));
}

/** @brief 断言指定Failure，不接受任意其他异常代替。 @param code 错误类别。 @param fn 私有操作。 */
void rejects(ErrorCode code, const std::function<void()>& fn) {
    auto failed = false;
    try {
        fn();
    }
    catch (const Failure& error) {
        check(error.error.code == code, "Wrong comparison failure code");
        failed = true;
    }
    check(failed, "Comparison operation should have failed");
}

/** @brief 正向、差异、漏项、缺门限与原生形状错误。 */
void observations() {
    Temporary t;
    const auto doc = document(t.root);
    const auto values = floats(original);
    auto expected = parse(doc, t.root);
    auto observed = expected;
    check(compare_bundles(expected, observed).at("status").string() == "passed", "Independent sample replay");
    observed.checkpoints.front().stage = "different";
    check(compare_bundles(expected, observed).at("status").string() == "failed", "Capture boundary differs");
    observed.checkpoints.clear();
    check(compare_bundles(expected, observed).at("status").string() == "unverified", "Missing capture");
    observed.input_ids[0]++;
    rejects(ErrorCode::invalid_argument, [&] { (void)compare_bundles(expected, observed); });
    ComparisonRun equal(parse(doc, t.root), t.root / "equal");
    check(equal.references_ready() && equal.wants_stages(1) && !equal.wants_stages(2) && !equal.wants_state(1, 0),
          "Exact wanted observation schedule");
    check(equal.wants_stage(1, 0, "test") && !equal.wants_stage(1, -1, "test") && !equal.wants_stage(1, 0, "missing") &&
              !equal.wants_stage(2, 0, "test"),
          "Exact device-stage download schedule");
    rejects(ErrorCode::invalid_argument, [&] { (void)equal.wants_stage(1, -2, "test"); });
    equal.observe(1, 0, "test", values);
    equal.verify_reference_post();
    check(equal.status() == Status::passed && equal.summary().at("observed_checkpoints").u64() == 1 &&
              equal.summary().at("actual_captured_bytes").u64() == 12,
          "Complete exact event accepted");
    check(take(content_sha256(take(MappedFile::open(t.root / "equal/actual-0.f32"))->slice(0, 12))) ==
              "1281269205cf42a760c05d8180662ca83d128dddd212d2e13bed30b61054db70",
          "Actual raw data saved exactly");
    rejects(ErrorCode::invalid_argument, [&] { equal.observe(1, 0, "test", values); });
    auto global_doc = doc;
    at(point(global_doc), "layer") = V();
    ComparisonRun global(parse(global_doc, t.root), t.root / "global-stage");
    check(global.wants_stages(1) && global.wants_stage(1, -1, "test") && !global.wants_stage(1, 0, "test"),
          "Global-only device callback is requested with its native sentinel mapping");
    global.observe(1, -1, "test", values);
    check(global.status() == Status::passed, "Global-only observer passes its declared comparison");
    ComparisonRun missing(parse(doc, t.root), t.root / "missing-observation");
    missing.observe(1, 0, "unexpected-name", values);
    check(missing.status() == Status::unverified && missing.summary().at("observed_checkpoints").u64() == 0,
          "Unmatched event never satisfies required checkpoint");
    auto unknown_doc = doc;
    at(point(unknown_doc), "threshold") = V();
    ComparisonRun unknown(parse(unknown_doc, t.root), t.root / "missing-threshold");
    unknown.observe(1, 0, "test", values);
    check(unknown.status() == Status::unverified, "Observed equality without threshold is still unverified");
    auto changed = values;
    changed[2] = std::bit_cast<float>(uint32_t{2});
    ComparisonRun difference(parse(doc, t.root), t.root / "difference");
    difference.observe(1, 0, "test", changed);
    const auto result = difference.summary();
    check(difference.status() == Status::failed && result.at("first_observed_failure").string() == "first" &&
              result.at("checks").array()[0].at("metrics").at("first_failure").at("index").u64() == 2 &&
              fs::file_size(t.root / "difference/actual-0.f32") == 12,
          "First difference retains whole actual array");
    ComparisonRun shape(parse(doc, t.root), t.root / "shape");
    shape.observe(1, 0, "test", std::span(values).first(2));
    check(shape.status() == Status::failed && fs::file_size(t.root / "shape/actual-0.f32") == 8 &&
              shape.summary().at("checks").array()[0].at("reason").string() == "native_contract_differs",
          "Wrong actual shape saved before rejection");
}

/** @brief F16原生状态、相同16位载荷不同dtype以及严格元数据。 */
void native_storage() {
    Temporary t;
    auto doc = document(t.root);
    auto& p = point(doc);
    const std::vector<uint16_t> bits(512, uint16_t{0});
    write(t.root / "key.f16", std::as_bytes(std::span(bits)));
    at(p, "kind") = V(std::string("key"));
    at(p, "layer") = json::number(uint64_t{3});
    at(p, "stage") = V();
    at(p, "dtype") = V(std::string("F16LE"));
    at(p, "shape") = take(json::parse("[1,2,256]"));
    at(p, "axes") = take(json::parse(R"(["position","kv_head","head_dimension"])"));
    at(p, "metadata") =
        take(json::parse(R"({"next_position":1,"logical_start":0,"physical_start":0,"valid_tokens":1,"slots":2})"));
    at(at(p, "source"), "file") = V(std::string("key.f16"));
    at(at(p, "source"), "bytes") = json::number(uint64_t{1024});
    at(at(p, "source"), "sha256") = V(take(content_sha256(std::as_bytes(std::span(bits)))));
    const ActualTensor actual{DType::f16,
                              std::as_bytes(std::span(bits)),
                              {1, 2, 256},
                              {"position", "kv_head", "head_dimension"},
                              p.at("metadata")};
    ComparisonRun valid(parse(doc, t.root), t.root / "valid");
    valid.state(1, 3, CheckKind::key, actual);
    check(valid.status() == Status::passed && fs::file_size(t.root / "valid/actual-0.f16") == 1024,
          "Whole raw F16 state preserved");
    ComparisonRun wrong(parse(doc, t.root), t.root / "wrong-dtype");
    auto bf = actual;
    bf.dtype = DType::bf16;
    wrong.state(1, 3, CheckKind::key, bf);
    check(wrong.status() == Status::failed, "Identical sixteen-bit zeros cannot bypass native F16/BF16 identity");
    ComparisonRun metadata(parse(doc, t.root), t.root / "wrong-metadata");
    auto bad = actual;
    at(bad.metadata, "logical_start") = V(false);
    metadata.state(1, 3, CheckKind::key, bad);
    check(metadata.status() == Status::failed, "Bool zero is not native integer metadata");
    auto last = bits;
    last.back() = 1;
    auto different = actual;
    different.bytes = std::as_bytes(std::span(last));
    ComparisonRun tail(parse(doc, t.root), t.root / "tail");
    tail.state(1, 3, CheckKind::key, different);
    check(tail.status() == Status::failed &&
              tail.summary().at("checks").array()[0].at("metrics").at("first_failure").at("index").u64() == 511,
          "Complete F16 tail compared through exact carrier conversion");
    std::vector<int8_t> codes(512, -127);
    auto bytes = std::as_bytes(std::span(codes));
    write(t.root / "key.i8", bytes);
    at(p, "dtype") = V(std::string("I8"));
    at(at(p, "source"), "file") = V(std::string("key.i8"));
    at(at(p, "source"), "bytes") = json::number(uint64_t{512});
    at(at(p, "source"), "sha256") = V(take(content_sha256(bytes)));
    auto& meta = std::get<V::Object>(at(p, "metadata").data);
    meta.emplace("scales", take(json::parse("[1,0.5]")));
    meta.emplace("pages", take(json::parse("[0]")));
    auto fixture = parse(doc, t.root);
    auto loaded = take(load_reference(fixture.checkpoints.front()));
    check(loaded && loaded->front() == -127, "Signed INT8 carrier");
    ComparisonRun quant(fixture, t.root / "quant");
    quant.state(1, 3, CheckKind::key, {DType::u8, bytes, actual.shape, actual.axes, p.at("metadata")});
    check(quant.status() == Status::passed, "INT8 state comparison");
}

/** @brief 源改写、缺失、已有实际输出和首个失败观察顺序。 */
void files_and_order() {
    Temporary t;
    auto doc = document(t.root);
    const auto values = floats(original);
    ComparisonRun post(parse(doc, t.root), t.root / "post");
    constexpr std::array<uint32_t, 3> changed{0x3f800000, 0x80000000, 2};
    write(t.root / "reference.f32", std::as_bytes(std::span(changed)));
    post.observe(1, 0, "test", values);
    check(post.status() == Status::passed, "Comparison uses original copied reference");
    rejects(ErrorCode::invalid_format, [&] { post.verify_reference_post(); });
    rejects(ErrorCode::invalid_format, [&] { ComparisonRun bad(parse(doc, t.root), t.root / "bad-before"); });
    check(!fs::exists(t.root / "bad-before"), "Bad reference refuses output reservation");
    write(t.root / "reference.f32", std::as_bytes(std::span(original)));
    ComparisonRun collision(parse(doc, t.root), t.root / "collision");
    constexpr std::array sentinel{std::byte{0x55}};
    write(t.root / "collision/actual-0.f32", sentinel);
    rejects(ErrorCode::io, [&] { collision.observe(1, 0, "test", values); });
    check(fs::file_size(t.root / "collision/actual-0.f32") == 1, "Existing actual output never truncated");
    at(doc, "required_checks") = take(json::parse(R"(["first","second"])"));
    auto second = point(doc);
    at(second, "id") = V(std::string("second"));
    at(second, "stage") = V(std::string("other"));
    std::get<V::Array>(at(doc, "checkpoints").data).push_back(std::move(second));
    ComparisonRun order(parse(doc, t.root), t.root / "order");
    auto bad_values = values;
    bad_values[0] = 2;
    order.observe(1, 0, "other", bad_values);
    order.observe(1, 0, "test", bad_values);
    check(order.summary().at("first_observed_failure").string() == "second",
          "First failure follows native observation order, not fixture declaration order");
    fs::remove(t.root / "reference.f32");
    ComparisonRun absent(parse(doc, t.root), t.root / "absent");
    check(!absent.references_ready() && absent.status() == Status::unverified, "Missing reference never passes");
}

/** @brief 即使位置没有请求词表，原生返回契约失败也保留完整实际值。 */
void returned_contract() {
    Temporary t;
    const auto doc = document(t.root);
    const auto values = floats(original);
    ComparisonRun bad(parse(doc, t.root), t.root / "bad-id");
    rejects(ErrorCode::numerical, [&] { bad.verify_step(1, 1, 1, true, 2, 3, values); });
    check(fs::file_size(t.root / "bad-id/unexpected-logits-1.f32") == 12,
          "Incoherent argmax actual words retained before error");
    ComparisonRun position(parse(doc, t.root), t.root / "bad-position");
    rejects(ErrorCode::numerical, [&] { position.verify_step(1, 0, 1, true, 0, 3, values); });
    check(fs::file_size(t.root / "bad-position/unexpected-logits-1.f32") == 12,
          "Wrong actual position also preserves complete words");
    ComparisonRun good(parse(doc, t.root), t.root / "good-step");
    good.verify_step(1, 1, 1, true, 0, 3, values);
    good.verify_step(1, 1, 1, true, std::nullopt, 3, values);
    ComparisonRun absent_id(parse(doc, t.root), t.root / "no-native-id-wrong-position");
    rejects(ErrorCode::numerical, [&] { absent_id.verify_step(1, 0, 1, true, std::nullopt, 3, values); });
    check(fs::file_size(t.root / "no-native-id-wrong-position/unexpected-logits-1.f32") == 12,
          "No native ID does not bypass actual position checks");
    check(!fs::exists(t.root / "good-step/unexpected-logits-1.f32") && good.status() == Status::unverified,
          "Valid unrequested words cannot satisfy another missing required stage");
}

/** @brief 独立读取落盘证据，不借用收集器的内存报告。 @param path JSON文件。 @return 完整文档。 */
V read_json(const fs::path& path) {
    std::ifstream file(path, std::ios::binary);
    check(file.is_open(), "Persisted capture descriptor must exist");
    const std::string text{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
    check(!file.bad(), "Persisted capture descriptor read");
    return take(json::parse(text));
}

/** @brief 后续失败仍可定位已捕获的原生张量，且不覆盖冲突证据。 */
void capture_descriptors() {
    Temporary t;
    const auto doc = document(t.root);
    const auto values = floats(original);
    const auto root = t.root / "later-failure";
    {
        ComparisonRun run(parse(doc, t.root), root);
        // 实际形状有误；后续参考守卫再失败，收集器随作用域销毁且没有总报告。
        run.observe(1, 0, "test", std::span(values).first(2));
        fs::remove(t.root / "reference.f32");
        rejects(ErrorCode::io, [&] { run.verify_reference_post(); });
    }
    const auto saved = read_json(root / "actual-0.json");
    check(saved.at("schema").string() == "engine-comparison-capture-v1" && saved.at("capture_only").boolean() &&
              !saved.at("comparison_completed").boolean() && saved.at("id").string() == "first" &&
              saved.at("position").u64() == 1 && saved.at("kind").string() == "stage" && saved.at("layer").u64() == 0 &&
              saved.at("stage").string() == "test" && saved.at("actual_dtype").string() == "F32LE" &&
              saved.at("actual_shape").array()[0].u64() == 2 && saved.at("expected_shape").array()[0].u64() == 3 &&
              saved.at("actual_axes").array()[0].string() == "element" &&
              std::holds_alternative<std::nullptr_t>(saved.at("actual_metadata").data) &&
              !saved.at("native_contract_matches").boolean() && saved.at("actual_bytes").u64() == 8 &&
              saved.at("actual_sha256").string() == take(content_sha256(std::as_bytes(std::span(values).first(2)))) &&
              !fs::exists(root / "manifest.json"),
          "Captured bytes and original native boundary remain identifiable after later failure");
    check(saved.at("actual_file").string() == "actual-0.f32" && saved.at("reference_bytes").u64() == 12 &&
              saved.at("reference_sha256").string() ==
                  "1281269205cf42a760c05d8180662ca83d128dddd212d2e13bed30b61054db70",
          "Capture descriptor binds actual payload and intended complete reference");
    write(t.root / "reference.f32", std::as_bytes(std::span(original)));
    ComparisonRun collision(parse(doc, t.root), t.root / "descriptor-collision");
    constexpr std::array sentinel{std::byte{0x55}};
    write(t.root / "descriptor-collision/actual-0.json", sentinel);
    rejects(ErrorCode::io, [&] { collision.observe(1, 0, "test", values); });
    check(fs::file_size(t.root / "descriptor-collision/actual-0.json") == 1 &&
              fs::file_size(t.root / "descriptor-collision/actual-0.f32") == 12 &&
              collision.summary().at("observed_checkpoints").u64() == 0,
          "Descriptor collision never overwrites evidence or completes comparison");
    ComparisonRun unexpected(parse(doc, t.root), t.root / "unexpected");
    rejects(ErrorCode::numerical, [&] { unexpected.verify_step(1, 0, 1, false, 2, 3, values); });
    const auto contract = read_json(t.root / "unexpected/unexpected-logits-1.json");
    check(contract.at("schema").string() == "engine-comparison-native-contract-v1" &&
              contract.at("expected_position").u64() == 1 && contract.at("session_position").u64() == 0 &&
              contract.at("output_position").u64() == 1 && !contract.at("healthy").boolean() &&
              contract.at("returned_selection").u64() == 2 && contract.at("host_selection").u64() == 0 &&
              contract.at("expected_vocabulary").u64() == 3 && contract.at("actual_vocabulary").u64() == 3 &&
              contract.at("actual_sha256").string() ==
                  "1281269205cf42a760c05d8180662ca83d128dddd212d2e13bed30b61054db70",
          "Unrequested contract failure persists actual native positions, health and selection");
    ComparisonRun no_selection(parse(doc, t.root), t.root / "no-selection");
    rejects(ErrorCode::numerical, [&] { no_selection.verify_step(1, 0, 1, true, std::nullopt, 3, values); });
    const auto missing = read_json(t.root / "no-selection/unexpected-logits-1.json");
    check(std::holds_alternative<std::nullptr_t>(missing.at("returned_selection").data) &&
              missing.at("host_selection").u64() == 0,
          "Logits contract preserves absent native selection without fabricating a device ID");
}

/** @brief 完整词表报告必须记录真实数学身份，JSON往返保留微小负值及明确负无穷掩码。 */
void vocabulary_report() {
    Temporary t;
    auto doc = document(t.root);
    constexpr auto inf = std::numeric_limits<float>::infinity();
    std::vector<float> values(248320, -inf);
    values[0] = 0;
    values[1] = -40;
    write(t.root / "words.f32", std::as_bytes(std::span(values)));
    auto& p = point(doc);
    at(p, "kind") = V(std::string("logits"));
    at(p, "layer") = V();
    at(p, "stage") = V();
    at(p, "shape") = take(json::parse("[248320]"));
    at(p, "axes") = take(json::parse("[\"vocabulary\"]"));
    at(at(p, "source"), "file") = V(std::string("words.f32"));
    at(at(p, "source"), "bytes") = json::number(static_cast<uint64_t>(values.size()) * sizeof(float));
    at(at(p, "source"), "sha256") = V(take(content_sha256(std::as_bytes(std::span(values)))));
    at(p, "infinity") = V(std::string("matching_masks"));
    ComparisonRun run(parse(doc, t.root), t.root / "report");
    run.logits(1, values);
    run.verify_reference_post();
    const auto report = take(json::parse(json::dump(run.summary())));
    const auto& vocabulary = report.at("checks").array().front().at("vocabulary");
    check(vocabulary.at("profile").string() == log_softmax_math_profile,
          std::format("Vocabulary diagnostic profile: actual {}, expected {}",
                      vocabulary.at("profile").string(),
                      log_softmax_math_profile));
    check(log_softmax_math_profile == "cpu-f64-max-shift-neumaier-tail-log1p-v2" && run.status() == Status::passed &&
              vocabulary.at("maximum_logprob_difference").real() == 0 &&
              vocabulary.at("matched_negative_infinity_masks").u64() == values.size() - 2,
          "Current diagnostic identity and complete matching mask accounting");
    for (const auto name : {"actual_top", "reference_top"}) {
        const auto& top = vocabulary.at(name).array();
        const auto scalar = top.front().at("logprob").real();
        const auto bits = std::bit_cast<uint64_t>(scalar);
        constexpr auto expected = logprob_reference::case_0.front().expected;
        const auto distance = bits > expected ? bits - expected : expected - bits;
        check(top.size() == 5 && top.front().at("token").u64() == 0 && scalar < 0 && distance <= 8 &&
                  top[1].at("token").u64() == 1 && top[2].at("token").u64() == 2 &&
                  top[2].at("logprob").string() == "-inf" && top[4].at("token").u64() == 4,
              "Serialized candidates retain independent tiny negative logprob and typed masks");
    }
    check(fs::file_size(t.root / "report/actual-0.f32") == values.size() * sizeof(float),
          "Vocabulary report preserves complete raw F32 capture");
}
} // namespace
/** @brief 运行独立数据流和文件契约，不构造模型或GPU。 @return 全部通过0，否则1。 */
int main() {
    try {
        observations();
        native_storage();
        files_and_order();
        returned_contract();
        vocabulary_report();
        capture_descriptors();
        std::println("comparison run: complete observations, typed state, first-difference capture, file guards and "
                     "native-return checks passed; model/GPU not executed");
        return 0;
    }
    catch (const std::exception& error) {
        std::println(stderr, "{}", error.what());
        return 1;
    }
}
