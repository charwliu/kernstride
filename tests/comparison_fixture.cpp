/** @file
 * @brief 固定样本的类型/身份/完整性反例及真实小文件参考复制校验，不读取模型或创建GPU。
 */
#include <array>
#include <bit>
#include <filesystem>
#include <fstream>
#include <functional>
#include <print>
#include <unistd.h>

#include "kernstride/comparison_fixture.hpp"

namespace {
using namespace engine;
using namespace engine::validation;
using V = json::Value; ///< 可控的私有测试样本。
namespace fs = std::filesystem;
/** @brief 检查一项契约。 @param value 条件。 @param message 失败原因。 */
void check(bool value, std::string_view message) {
    require(value, ErrorCode::numerical, message);
}
/** @brief 提取成功值。 @tparam T 成功类型。 @param value 嵌套结果。 @return 值。 */
template <class T>
T take(Result<T> value) {
    if (!value) {
        fail(value.error().code, value.error().message);
    }
    return std::move(*value);
}
/** @brief 返回可变私有JSON字段。 @param value 对象。 @param key 字段。 @return 字段引用。 */
V& at(V& value, std::string_view key) {
    return std::get<V::Object>(value.data).at(std::string(key));
}
/** @brief 返回私有检查点。 @param value 样本。 @return 首个检查点。 */
V& point(V& value) {
    return std::get<V::Array>(at(value, "checkpoints").data).front();
}
/** @brief 返回私有模型文件身份。 @param value 样本。 @return 唯一文件声明。 */
V& model(V& value) {
    return std::get<V::Array>(at(at(value, "model_artifact"), "files").data).front();
}
/** @brief 解析严格JSON测试常量。 @param text 原文。 @return 自有值。 */
V json_value(std::string_view text) {
    return take(json::parse(text));
}
/** @brief 构造仅供元数据测试的有效样本；不声明虚构模型已通过实际身份核验。 @return 样本。 */
V baseline() {
    return json_value(R"({"schema":"engine-comparison-fixture-v1","architecture":"qwen4exp",
      "execution_profile":"explicit-profile-awaits-model-adapter","coverage":"declared_checkpoints",
      "model_artifact":{"files":[{"filename":"test.gguf","bytes":1,
        "sha256":"0000000000000000000000000000000000000000000000000000000000000000"}]},
      "reference":{"kind":"backend_consistency","implementation":"unit-fixture",
        "revision":{"kind":"git","value":"0000000000000000000000000000000000000000"},"execution":"teacher_forced_single_token","numerics":"synthetic-only"},
      "input_mode":"token_ids","capacity":2,"input_ids":[7],"required_checks":["stage-1"],
      "checkpoints":[{"id":"stage-1","position":1,"kind":"stage","layer":0,"stage":"test_stage",
        "dtype":"F32LE","shape":[3],"axes":["element"],"metadata":null,
        "source":{"file":"reference.f32","bytes":12,"sha256":"1281269205cf42a760c05d8180662ca83d128dddd212d2e13bed30b61054db70"},
        "threshold":null,"infinity":"reject"}]})");
}
/** @brief 在新私有JSON副本上断言指定类别，任何非零错误不能替代匹配。
 * @param name 案例名。 @param mutate 私有变动。 @param code 预期错误。 */
void negative(std::string_view name, const std::function<void(V&)>& mutate,
              ErrorCode code = ErrorCode::invalid_format) {
    auto sample = baseline();
    mutate(sample);
    const auto result = parse_fixture(sample, "unit-fixture.json");
    if (result || result.error().code != code) {
        fail(ErrorCode::numerical, std::string(name));
    }
}
/** @brief 严格JSON类型、路径、必需检查集合与固定原生布局的反例。 @return 反例数。 */
size_t malformed() {
    using Mutation = std::function<void(V&)>;
    const std::vector<std::pair<std::string, Mutation>> cases{
        {"extra root", [](V& v) { std::get<V::Object>(v.data).emplace("extra", V(false)); }},
        {"bool capacity", [](V& v) { at(v, "capacity") = V(true); }},
        {"capacity upper", [](V& v) { at(v, "capacity") = json::number(uint64_t{131073}); }},
        {"empty input", [](V& v) { at(v, "input_ids") = V(V::Array{}); }},
        {"out of vocabulary", [](V& v) { at(v, "input_ids") = json_value("[248320]"); }},
        {"bool input", [](V& v) { at(v, "input_ids") = json_value("[true]"); }},
        {"input capacity",
         [](V& v) {
             at(v, "capacity") = json::number(uint64_t{1});
             at(v, "input_ids") = json_value("[7,8]");
         }},
        {"model path", [](V& v) { at(model(v), "filename") = V(std::string("sub/test.gguf")); }},
        {"model short hash", [](V& v) { at(model(v), "sha256") = V(std::string(63, 'a')); }},
        {"model uppercase hash", [](V& v) { at(model(v), "sha256") = V(std::string(64, 'A')); }},
        {"model bool bytes", [](V& v) { at(model(v), "bytes") = V(true); }},
        {"model zero bytes", [](V& v) { at(model(v), "bytes") = json::number(uint64_t{0}); }},
        {"short reference revision", [](V& v) { at(at(v, "reference"), "revision") = V(std::string("release")); }},
        {"required missing", [](V& v) { at(v, "required_checks") = V(V::Array{}); }},
        {"required duplicate", [](V& v) { at(v, "required_checks") = json_value(R"(["stage-1","stage-1"])"); }},
        {"required wrong id", [](V& v) { at(v, "required_checks") = json_value("[\"other\"]"); }},
        {"checkpoint bool position", [](V& v) { at(point(v), "position") = V(true); }},
        {"checkpoint outside prefix", [](V& v) { at(point(v), "position") = json::number(uint64_t{2}); }},
        {"final position missing", [](V& v) { at(v, "input_ids") = json_value("[7,8]"); }},
        {"checkpoint bool layer", [](V& v) { at(point(v), "layer") = V(false); }},
        {"checkpoint layer bounds", [](V& v) { at(point(v), "layer") = json::number(uint64_t{40}); }},
        {"empty stage", [](V& v) { at(point(v), "stage") = V(std::string()); }},
        {"bool dimension", [](V& v) { at(point(v), "shape") = json_value("[true]"); }},
        {"zero dimension", [](V& v) { at(point(v), "shape") = json_value("[0]"); }},
        {"wrong public axes", [](V& v) { at(point(v), "axes") = json_value("[\"head\"]"); }},
        {"public rank",
         [](V& v) {
             at(point(v), "shape") = json_value("[1,3]");
             at(point(v), "axes") = json_value(R"(["a","b"])");
         }},
        {"non KV metadata", [](V& v) { at(point(v), "metadata") = json_value("{}"); }},
        {"reference length", [](V& v) { at(at(point(v), "source"), "bytes") = json::number(uint64_t{4}); }},
        {"reference bool length", [](V& v) { at(at(point(v), "source"), "bytes") = V(true); }},
        {"reference both paths",
         [](V& v) {
             std::get<V::Object>(at(point(v), "source").data).emplace("external_file", V(std::string("/tmp/ref")));
         }},
        {"reference absolute package path",
         [](V& v) { at(at(point(v), "source"), "file") = V(std::string("/tmp/ref")); }},
        {"reference parent path",
         [](V& v) { at(at(point(v), "source"), "file") = V(std::string("../reference.f32")); }},
        {"reference NUL path", [](V& v) { at(at(point(v), "source"), "file") = V(std::string("ref\0tail", 8)); }},
        {"reference empty hash", [](V& v) { at(at(point(v), "source"), "sha256") = V(std::string()); }},
        {"bool threshold", [](V& v) { at(point(v), "threshold") = V(true); }},
        {"bitwise ignored tolerance",
         [](V& v) { at(point(v), "threshold") = json_value(R"({"mode":"bitwise","atol":0})"); }},
        {"negative tolerance",
         [](V& v) {
             at(point(v), "threshold") = json_value(R"({"mode":"absolute_relative","atol":-1,"rtol":0})");
         }},
        {"bool tolerance",
         [](V& v) {
             at(point(v), "threshold") = json_value(R"({"mode":"absolute_relative","atol":false,"rtol":0})");
         }},
    };
    for (const auto& [name, mutate] : cases) {
        negative(name, mutate);
    }
    negative("schema", [](V& v) { at(v, "schema") = V(std::string("future-v2")); }, ErrorCode::unsupported);
    negative("multi-token chunk in single-token replay", [](V& v) {
        at(v, "input_ids") = json_value("[7,8]");
        at(point(v), "position") = json_value("2");
        std::get<V::Object>(v.data).emplace("chunk_ends", json_value("[2]"));
    });
    negative("architecture", [](V& v) { at(v, "architecture") = V(std::string("other")); }, ErrorCode::unsupported);
    negative("input mode", [](V& v) { at(v, "input_mode") = V(std::string("chat")); }, ErrorCode::unsupported);
    negative("coverage", [](V& v) { at(v, "coverage") = V(std::string("whole-model")); }, ErrorCode::unsupported);
    negative("kind", [](V& v) { at(point(v), "kind") = V(std::string("unknown")); }, ErrorCode::unsupported);
    negative("dtype", [](V& v) { at(point(v), "dtype") = V(std::string("I32LE")); }, ErrorCode::unsupported);
    negative("infinity", [](V& v) { at(point(v), "infinity") = V(std::string("allow_nan")); }, ErrorCode::unsupported);
    negative("invalid UTF8 profile", [](V& v) { at(v, "execution_profile") = V(std::string(1, '\xff')); });
    negative("duplicate native boundary", [](V& v) {
        at(v, "required_checks") = json_value(R"(["stage-1","other"])");
        auto other = point(v);
        at(other, "id") = V(std::string("other"));
        std::get<V::Array>(at(v, "checkpoints").data).push_back(std::move(other));
    });
    negative("duplicate checkpoint id", [](V& v) {
        at(v, "required_checks") = json_value(R"(["stage-1","other"])");
        const auto other = point(v);
        std::get<V::Array>(at(v, "checkpoints").data).push_back(other);
    });
    negative("short tagged revision",
             [](V& v) { at(at(at(v, "reference"), "revision"), "value") = V(std::string("abc")); });
    negative(
        "unsupported revision tag",
        [](V& v) { at(at(at(v, "reference"), "revision"), "kind") = V(std::string("release_tag")); },
        ErrorCode::unsupported);
    negative(
        "future schema without v1 fields",
        [](V& v) { v = json_value(R"({"schema":"future-v2"})"); },
        ErrorCode::unsupported);
    return cases.size() + 14;
}
/** @brief 独立核验三架构原生状态形状、滑窗回绕及声明元数据。
 * @return 正向/反向状态案例数。 */
size_t states() {
    auto sample = baseline();
    auto& p = point(sample);
    at(p, "kind") = V(std::string("key"));
    at(p, "stage") = V();
    at(p, "layer") = json::number(uint64_t{3});
    at(p, "dtype") = V(std::string("F16LE"));
    at(p, "shape") = json_value("[1,2,256]");
    at(p, "axes") = json_value(R"(["position","kv_head","head_dimension"])");
    at(p, "metadata") =
        json_value(R"({"next_position":1,"logical_start":0,"physical_start":0,"valid_tokens":1,"slots":2})");
    at(at(p, "source"), "bytes") = json::number(uint64_t{1024});
    check(static_cast<bool>(parse_fixture(sample, "sample.json")), "Qwen complete F16 logical KV");
    auto bad = sample;
    at(at(point(bad), "metadata"), "slots") = V(true);
    check(!parse_fixture(bad, "sample.json"), "Bool KV metadata rejected");
    bad = sample;
    at(point(bad), "dtype") = V(std::string("BF16LE"));
    check(static_cast<bool>(parse_fixture(bad, "sample.json")), "Qwen4 BF16 logical KV");
    at(point(bad), "dtype") = V(std::string("F32LE"));
    check(!parse_fixture(bad, "sample.json"), "Qwen4 logical KV storage mismatch");
    auto i8 = sample;
    auto& key = point(i8);
    at(key, "dtype") = V(std::string("I8"));
    at(at(key, "source"), "bytes") = json::number(uint64_t{512});
    auto& metadata = std::get<V::Object>(at(key, "metadata").data);
    metadata.emplace("scales", json_value("[0.5,0.25]"));
    metadata.emplace("pages", json_value("[0]"));
    check(bool(parse_fixture(i8, "sample.json")), "INT8 KV with two scales");
    metadata.at("pages") = json_value("[1]");
    check(!parse_fixture(i8, "sample.json"), "Physical KV page overflow");
    metadata.at("pages") = json_value("[0]");
    metadata.at("scales") = json_value("[0,-1]");
    check(!parse_fixture(i8, "sample.json"), "Invalid INT8 scales");
    auto ple = sample;
    auto& ring = point(ple);
    at(ring, "kind") = V(std::string("ple"));
    at(ring, "dtype") = V(std::string("F32LE"));
    at(ring, "shape") = json_value("[9,8192]");
    at(ring, "axes") = json_value(R"(["ring_slot","residual"])");
    at(ring, "metadata") = json_value(R"({"cursor":1,"previous_ids":[7]})");
    at(at(ring, "source"), "bytes") = json::number(uint64_t{9 * 8192 * 4});
    check(!parse_fixture(ple, "sample.json"), "PLE outside block 1");
    at(ring, "layer") = json::number(uint64_t{1});
    check(bool(parse_fixture(ple, "sample.json")), "PLE complete ring");
    at(at(ring, "metadata"), "previous_ids") = json_value("[8]");
    check(!parse_fixture(ple, "sample.json"), "Wrong PLE token");
    auto tree = sample;
    auto logit = point(tree);
    at(logit, "id") = V(std::string("logits"));
    at(logit, "kind") = V(std::string("logits"));
    at(logit, "layer") = V();
    at(logit, "metadata") = V();
    at(logit, "dtype") = V(std::string("F32LE"));
    at(logit, "shape") = json_value("[248320]");
    at(logit, "axes") = json_value(R"(["vocabulary"])");
    at(at(logit, "source"), "bytes") = json::number(uint64_t{248320 * 4});
    auto verify = logit;
    at(verify, "kind") = V(std::string("verification"));
    at(verify, "id") = V(std::string("tree"));
    at(verify, "shape") = json_value("[2,248320]");
    at(verify, "axes") = json_value(R"(["candidate","vocabulary"])");
    at(verify, "metadata") =
        json_value(R"({"anchor":7,"tokens":[7,8],"parents":[null,0],"valid_rows":2,"accepted":[0]})");
    at(at(verify, "source"), "bytes") = json::number(uint64_t{2 * 248320 * 4});
    auto& points = std::get<V::Array>(at(tree, "checkpoints").data);
    points.push_back(logit);
    points.push_back(verify);
    at(tree, "required_checks") = json_value(R"(["stage-1","logits","tree"])");
    std::get<V::Object>(tree.data).emplace("chunk_ends", json_value("[1]"));
    check(bool(parse_fixture(tree, "sample.json")), "Pre-commit tree and post-commit state");
    at(at(points.back(), "metadata"), "parents") = json_value("[null,1]");
    check(!parse_fixture(tree, "sample.json"), "Verification cycle rejected");
    negative("chunk underflow", [](V& v) { std::get<V::Object>(v.data).emplace("chunk_ends", json_value("[0]")); });
    auto sharded = sample;
    at(model(sharded), "filename") = V(std::string("part-a.safetensors"));
    auto second = model(sharded);
    at(second, "filename") = V(std::string("part-b.safetensors"));
    std::get<V::Array>(at(at(sharded, "model_artifact"), "files").data).push_back(second);
    check(static_cast<bool>(parse_fixture(sharded, "sample.json")), "Qwen4 multiple weight shards");
    at(model(sharded), "filename") = V(std::string("other.gguf"));
    check(!parse_fixture(sharded, "sample.json"), "Reject mixed weight formats");
    bad = sample;
    at(point(bad), "layer") = json::number(uint64_t{0});
    check(!parse_fixture(bad, "sample.json"), "No KV on recursive layer");
    auto recursive = baseline();
    auto& r = point(recursive);
    at(r, "kind") = V(std::string("convolution"));
    at(r, "stage") = V();
    at(r, "shape") = json_value("[8192,3]");
    at(r, "axes") = json_value(R"(["channel","history"])");
    at(at(r, "source"), "bytes") = json::number(uint64_t{8192 * 3 * 4});
    check(static_cast<bool>(parse_fixture(recursive, "sample.json")), "Native oldest-first convolution axes");
    at(r, "kind") = V(std::string("recurrent"));
    at(r, "shape") = json_value("[32,128,128]");
    at(r, "axes") = json_value(R"(["value_head","value_coordinate","key_coordinate"])");
    at(at(r, "source"), "bytes") = json::number(uint64_t{32 * 128 * 128 * 4});
    check(static_cast<bool>(parse_fixture(recursive, "sample.json")), "Native recurrent last axis key coordinate");
    for (const auto architecture : {"qwen35moe", "muse_glimmer", "deepseek_vl2_tiny_language"}) {
        at(sample, "architecture") = V(std::string(architecture));
        const auto result = parse_fixture(sample, "sample.json");
        check(!result && result.error().code == ErrorCode::unsupported, "Removed fixture architecture rejected");
    }
    return 17;
}
/** @brief 仅管理本进程独占创建的小型临时目录。 */
struct Temporary {
    fs::path root =
        fs::temp_directory_path() / ("muser-comparison-fixture-" + std::to_string(::getpid())); ///< 本次私有目录。
    /** @brief 独占创建，已有目录拒绝复用。 */
    Temporary() {
        check(fs::create_directory(root), "Exclusive reference test directory");
    }
    /** @brief 清除本次目录，不抛异常。 */
    ~Temporary() {
        std::error_code ec;
        fs::remove_all(root, ec);
    }
};
/** @brief 写私有测试文件；调用方只提供本次目录中的新/已有文件。
 * @tparam T 原始整数类型。 @tparam Extent 静态或动态元素数。 @param path 私有路径。 @param data 完整小端位。 */
template <class T, size_t Extent>
void write(const fs::path& path, std::span<const T, Extent> data) {
    static_assert(std::endian::native == std::endian::little);
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    file.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size_bytes()));
    file.close();
    check(static_cast<bool>(file), "Private reference write/close");
}
/** @brief 真实小文件SHA、完整副本、不匹配/缺失/链接及F16/BF16编码。 */
void reference_io() {
    Temporary temporary;
    auto fixture = take(parse_fixture(baseline(), temporary.root / "fixture.json"));
    auto& p = fixture.checkpoints.front();
    check(!take(load_reference(p)), "Missing reference remains unavailable");
    constexpr std::array<uint32_t, 3> words{0x3f800000, 0x80000000, 1};
    write(p.source.path, std::span(words));
    auto loaded = take(load_reference(p));
    check(loaded && loaded->size() == 3 && std::bit_cast<uint32_t>((*loaded)[0]) == words[0] &&
              std::bit_cast<uint32_t>((*loaded)[1]) == words[1] && std::bit_cast<uint32_t>((*loaded)[2]) == words[2],
          "Complete original F32 bits retained");
    constexpr std::array<uint32_t, 3> changed{0x3f800000, 0x80000000, 2};
    write(p.source.path, std::span(changed));
    const auto changed_result = load_reference(p);
    check(!changed_result && changed_result.error().code == ErrorCode::invalid_format &&
              std::bit_cast<uint32_t>((*loaded)[2]) == 1,
          "SHA mismatch and previously loaded immutable copy");
    const auto missing_budget = load_reference(p, 11);
    check(!missing_budget && missing_budget.error().code == ErrorCode::resource_limit, "Raw reference budget");
    const auto link = temporary.root / "linked.f32";
    fs::create_symlink(p.source.path, link);
    auto alias = p;
    alias.source.path = link;
    check(!load_reference(alias), "Final reference symlink rejected");
    alias.source.path = temporary.root;
    check(!load_reference(alias), "Directory is not missing reference");
    fs::create_symlink(temporary.root / "absent", temporary.root / "dangling.f32");
    alias.source.path = temporary.root / "dangling.f32";
    check(!load_reference(alias), "Dangling reference symlink is invalid, not unavailable");
    const auto package = temporary.root / "package", outside = temporary.root / "outside";
    fs::create_directory(package);
    fs::create_directory(outside);
    write(outside / "reference.f32", std::span(words));
    fs::create_directory_symlink(outside, package / "sub");
    auto escaped = baseline();
    at(at(point(escaped), "source"), "file") = V(std::string("sub/reference.f32"));
    const auto escaped_fixture = take(parse_fixture(escaped, package / "fixture.json"));
    const auto escaped_result = load_reference(escaped_fixture.checkpoints[0]);
    check(!escaped_result && escaped_result.error().code == ErrorCode::invalid_format,
          "Parent directory symlink cannot escape the declared package");
    auto external = baseline();
    auto& external_source = std::get<V::Object>(at(point(external), "source").data);
    external_source.erase("file");
    external_source.emplace("external_file", V((outside / "reference.f32").string()));
    const auto external_fixture = take(parse_fixture(external, package / "fixture.json"));
    check(static_cast<bool>(take(load_reference(external_fixture.checkpoints[0]))), "Explicit external reference is readable");
    write(package / "reference.f32", std::span(words));
    {
        const auto package_fixture = take(parse_fixture(baseline(), package / "fixture.json"));
        /** @brief 仅在本进程内恢复测试前工作目录。 */
        struct RestoreDirectory {
            fs::path original = fs::current_path(); ///< 修改前的目录。
            /** @brief 无抛出恢复。 */
            ~RestoreDirectory() {
                std::error_code ec;
                fs::current_path(original, ec);
            }
        } restore;
        fs::current_path(outside);
        check(static_cast<bool>(take(load_reference(package_fixture.checkpoints[0]))),
              "Parsed package reference is independent of later cwd");
    }
    for (const auto [dtype, hash] :
         std::array{std::pair{DType::f16, "a52804295297336ae2a86197b535122d659f8978fb11fa2e04a38d4ca6d3d255"},
                    std::pair{DType::bf16, "ec10283d6efc23266417569e3c6d26c95d6e651675f6a4d45a3a120e89147bfe"}}) {
        const std::array<uint16_t, 3> bits{dtype == DType::f16 ? uint16_t{0x3c00} : uint16_t{0x3f80}, 0x8000, 1};
        p.dtype = dtype;
        p.source.bytes = 6;
        p.source.sha256 = hash;
        write(p.source.path, std::span(bits));
        const auto half = take(load_reference(p));
        check(half && (*half)[0] == 1 && std::bit_cast<uint32_t>((*half)[1]) == 0x80000000 &&
                  std::bit_cast<uint32_t>((*half)[2]) == (dtype == DType::f16 ? 0x33800000u : 0x00010000u),
              "F16/BF16 finite subnormal and signed-zero expansion");
    }
}
} // namespace
/** @brief 执行不访问有效模型或GPU的样本元数据及真实小文件检查。 @return 全部通过0，否则1。 */
int main() {
    try {
        const auto fixture = take(parse_fixture(baseline(), "sample.json"));
        check(!fixture.checkpoints[0].policy.threshold && fixture.checkpoints[0].source.path.is_absolute(),
              "Missing threshold retained and package reference resolved once");
        auto long_context = baseline();
        at(long_context, "capacity") = json::number(uint64_t{131072});
        at(long_context, "input_ids") = V(V::Array(131072, json::number(uint64_t{7})));
        auto& final = point(long_context);
        at(final, "position") = json::number(uint64_t{131072});
        at(final, "kind") = V(std::string("logits"));
        at(final, "layer") = V();
        at(final, "stage") = V();
        at(final, "shape") = json_value("[248320]");
        at(final, "axes") = json_value(R"(["vocabulary"])");
        at(at(final, "source"), "bytes") = json::number(uint64_t{248320 * 4});
        check(take(parse_fixture(long_context, "sample.json")).checkpoints.front().position == 131072,
              "128K full-vocabulary checkpoint");
        auto manifest_sample = baseline();
        at(at(manifest_sample, "reference"), "revision") = json_value(
            R"({"kind":"manifest_sha256","value":"0000000000000000000000000000000000000000000000000000000000000000"})");
        check(static_cast<bool>(parse_fixture(manifest_sample, "sample.json")), "Explicit complete manifest SHA revision");
        const auto failures = malformed();
        const auto native = states();
        reference_io();
        std::println(
            "comparison fixture: {} exact-code malformed cases, {} native-state cases and real reference I/O passed",
            failures,
            native);
        return 0;
    }
    catch (const std::exception& error) {
        std::println(stderr, "{}", error.what());
        return 1;
    }
}
