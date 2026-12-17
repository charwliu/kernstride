/** @file
 * @brief 用已知 abc 哈希验证 Qwen MLX 文本模型和单文件 GGUF 的内容锁。
 * @details 合成Model明确声明架构和容器格式；abc不是有效模型，不调用inspect_model，
 * 不把这些夹具或model_manifest中的结构字段当作结构、权重格式或推理数值参考。
 * 测试临时根及可选ENGINE_ARTIFACT_IDENTITY_TEST_ROOT宏独立于Qwen数值工作树。 */
#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <print>
#include <string>
#include <unistd.h>
#include <vector>

#include "kernstride/identity.hpp"

namespace {
using namespace engine;
/** @brief 仅用于内容锁断言的JSON值。 */
using V = json::Value;
/** @brief 标准abc三字节测试向量的独立已知SHA256。 */
constexpr std::string_view abc_sha = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
/** @brief MLX 文本模型所需的外部文件。 */
constexpr std::array<std::string_view, 4> side_names{
    "config.json", "model.safetensors.index.json", "tiktoken.model", "tokenizer_config.json"};
/** @brief 运行统计。 */
struct Counts {
    uint64_t checks = 0;   ///< 实际断言数。
    uint64_t accepted = 0; ///< 实际成功调用数。
    uint64_t rejected = 0; ///< 实际拒绝调用数。
};
/** @brief 本次测试统计。 */
Counts counts;

/**
 * @brief 检查条件。
 * @param value 条件。
 * @param label 具体案例。
 */
void check(bool value, std::string_view label) {
    ++counts.checks;
    require(value, ErrorCode::numerical, label);
}

/**
 * @brief 提取成功。
 * @tparam T 结果类型。
 * @param result 调用结果。
 * @return 成功值。
 */
template <class T>
T take(Result<T> result) {
    if (!result) {
        fail(result.error().code, result.error().message);
    }
    return std::move(*result);
}

/**
 * @brief 要求结构化拒绝。
 * @tparam T 结果类型。
 * @param result 调用结果。
 * @param code 预期类别。
 * @param label 案例。
 * @param message 可选错误原因片段，防止被更早的无关拒绝掩盖。
 */
template <class T>
void rejected(Result<T> result, ErrorCode code, std::string_view label, std::string_view message = {}) {
    check(!result, label);
    check(result.error().code == code, std::string(label) + ": wrong rejection category");
    check(message.empty() || result.error().message.contains(message),
          std::string(label) + ": wrong rejection cause: " + result.error().message);
    ++counts.rejected;
}

/**
 * @brief 要求权重接口成功，不改变传入JSON。
 * @param computed 已计算清单。
 * @param expected 锁定清单。
 */
void old_accepts(const V& computed, const V& expected) {
    const auto a = json::dump(computed), b = json::dump(expected);
    const auto result = verify_weight_identity(computed, expected);
    check(static_cast<bool>(result), "Old weight-only contract unexpectedly rejected");
    check(a == json::dump(computed) && b == json::dump(expected), "Old API modified its inputs");
    check(!computed.at("artifact_identity_verified").boolean() &&
              !computed.at("weight_file_identity_verified").boolean(),
          "Old comparison falsely published identity status");
    ++counts.accepted;
}

/**
 * @brief 取得可变对象。
 * @param value JSON对象。
 * @return 对象引用。
 */
V::Object& object(V& value) {
    return std::get<V::Object>(value.data);
}

/**
 * @brief 取得可变文件清单。
 * @param value files文档。
 * @return 数组引用。
 */
V::Array& inventory(V& value) {
    return std::get<V::Array>(object(value).at("files").data);
}

/**
 * @brief 构造已知abc身份项。
 * @param name 单个基名。
 * @return 锁定项。
 */
V entry(std::string_view name) {
    return V(V::Object{
        {"path", V(std::string(name))}, {"bytes", json::number(uint64_t{3})}, {"sha256", V(std::string(abc_sha))}});
}

/**
 * @brief 独占创建小文件；仅在建立映射前使用。
 * @param path 新路径。
 * @param bytes 固定内容。
 */
void save(const std::filesystem::path& path, std::string_view bytes = "abc") {
    std::ofstream out(path, std::ios::out | std::ios::binary | std::ios::noreplace);
    require(out.is_open(), ErrorCode::io, "Cannot exclusively create synthetic identity fixture");
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    out.close();
}

/**
 * @brief 只替换尚未映射的私有夹具文件。
 * @param path 私有路径。
 * @param bytes 内容。
 */
void replace_unmapped(const std::filesystem::path& path, std::string_view bytes) {
    check(std::filesystem::remove(path), "Remove unmapped private fixture");
    save(path, bytes);
}

/**
 * @brief 独占临时根，清理仅限mkdtemp成功创建的目录。
 */
struct Scratch {
    std::filesystem::path path; ///< 本进程独占根。

    /** @brief 在身份测试独立根内分配随机子目录。 */
    Scratch() {
#ifdef ENGINE_ARTIFACT_IDENTITY_TEST_ROOT
        const std::filesystem::path base(ENGINE_ARTIFACT_IDENTITY_TEST_ROOT);
#else
        const auto base = std::filesystem::temp_directory_path();
#endif
        std::filesystem::create_directories(base);
        auto name = (base / "muser-artifact-identity-XXXXXX").string();
        const auto* made = ::mkdtemp(name.data());
        require(made != nullptr, ErrorCode::io, "Cannot create artifact identity scratch");
        path = made;
    }

    /** @brief 不抛出地清理本次私有夹具。 */
    ~Scratch() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

/** @brief Qwen MLX 合成内容夹具，不包含合法模型头或张量。 */
struct Fixture {
    std::filesystem::path path; ///< 各案例隔离的目录。
    /** @brief 建立两权重和四侧文件abc内容。 @param base 私有根。 @param name 案例目录。 */
    Fixture(const std::filesystem::path& base, std::string_view name) : path(base / name) {
        check(std::filesystem::create_directory(path), "Fixture directory must be new");
        save(path / "part-a.safetensors");
        save(path / "part-b.safetensors");
        for (const auto side : side_names) {
            save(path / side);
        }
    }

    /**
     * @brief 映射稳定内容后声明Qwen MLX 策略所需架构及格式。
     * @return 非结构参考Model。
     */
    [[nodiscard]]
    Model model() const {
        Model model;
        model.architecture = "qwen4exp";
        model.weights.format = "sharded-safetensors";
        for (const auto name : {"part-a.safetensors", "part-b.safetensors"}) {
            model.weights.files.push_back(take(MappedFile::open(path / name)));
        }
        model.qwen_text_views.emplace(
            "output.weight", Tensor{"output.weight", DType::bf16, {1, 1}, 0, 2, model.weights.files.front()});
        return model;
    }
    /**
     * @brief 独立构造两权重与四侧文件的已知锁。
     * @return files文档。
     */
    static V expected() {
        V::Array files{entry("part-a.safetensors"), entry("part-b.safetensors")};
        for (const auto name : side_names) {
            files.push_back(entry(name));
        }
        return V(V::Object{{"files", V(std::move(files))}});
    }
};

/**
 * @brief 检查 MLX 成功状态与所有侧文件逐项摘要。
 * @param model 合成模型。
 * @param expected 预期清单。
 */
void mlx_success(const Model& model, const V& expected) {
    const auto unchanged = json::dump(expected);
    auto report = take(verify_artifact_identity(model, expected));
    check(report.at("artifact_identity_verified").boolean() && report.at("weight_file_identity_verified").boolean(),
          "MLX complete/weight identity status");
    check(report.at("hashes_computed").boolean() && report.at("sidecar_hashes_computed").boolean() &&
              report.at("sidecar_file_identity_verified").boolean(),
          "MLX all content hashes/status");
    check(report.at("artifact_identity_scope").string() == "qwen4-safetensors-and-text-sidecars-v1" &&
              report.at("sidecar_identity_status").string() == "verified-text-sidecars" &&
              report.at("artifact_verified_file_count").u64() == 6 && report.at("sidecar_file_bytes").u64() == 12,
          "MLX scope and exact file/byte counts");
    const auto& sidecars = report.at("sidecar_files").array();
    check(sidecars.size() == side_names.size(), "All MLX sidecars reported");
    for (size_t i = 0; i < side_names.size(); ++i) {
        check(std::filesystem::path(sidecars[i].at("path").string()).filename() == side_names[i] &&
                  sidecars[i].at("bytes").u64() == 3 && sidecars[i].at("sha256").string() == abc_sha,
              "Each MLX sidecar uses actual abc hash");
    }
    check(json::dump(expected) == unchanged, "Complete API modified expected inventory");
    ++counts.accepted;
}
/**
 * @brief 逐一覆盖三个侧文件的清单缺少/重复、物理缺失、大小及同长内容错误。
 * @param root 私有测试根。
 */
void sidecar_cases(const std::filesystem::path& root) {
    {
        Fixture fixture(root, "compat");
        const auto model = fixture.model();
        std::filesystem::remove(fixture.path / "tiktoken.model");
        std::filesystem::create_directory(fixture.path / "tokenizer-compat");
        save(fixture.path / "tokenizer-compat/tokenizer.json");
        auto expected = Fixture::expected();
        auto& files = inventory(expected);
        files.erase(files.begin() + 4, files.end());
        files.push_back(entry("tokenizer-compat/tokenizer.json"));
        const auto report = take(verify_artifact_identity(model, expected));
        check(report.at("artifact_verified_file_count").u64() == 5, "Qwen4 tokenizer compatibility sidecar");
        const auto primary = fixture.path / "tiktoken.model";
        std::filesystem::create_directory(primary);
        rejected(verify_artifact_identity(model, expected), ErrorCode::io, "Directory masks compat tokenizer");
        std::filesystem::remove(primary);
        std::filesystem::create_symlink("missing", primary);
        rejected(verify_artifact_identity(model, expected), ErrorCode::io, "Dangling root tokenizer");
        std::filesystem::remove(primary);
        files.back() = entry("../tokenizer.json");
        rejected(verify_artifact_identity(model, expected), ErrorCode::invalid_format, "Unsafe tokenizer path");
    }
    for (size_t i = 0; i < side_names.size(); ++i) {
        Fixture fixture(root, std::format("side-{}", i));
        const auto model = fixture.model();
        const auto expected = Fixture::expected();
        auto changed = expected;
        inventory(changed).erase(inventory(changed).begin() + static_cast<std::ptrdiff_t>(i + 2));
        rejected(verify_artifact_identity(model, changed), ErrorCode::invalid_format, "Missing expected sidecar");
        changed = expected;
        inventory(changed).push_back(inventory(changed)[i + 2]);
        rejected(verify_artifact_identity(model, changed), ErrorCode::invalid_format, "Duplicate expected sidecar");
        changed = expected;
        object(inventory(changed)[i + 2])["bytes"] = json::number(uint64_t{4});
        rejected(verify_artifact_identity(model, changed),
                 ErrorCode::invalid_format,
                 "Wrong expected sidecar size",
                 "sidecar size");
        changed = expected;
        object(inventory(changed)[i + 2])["sha256"] = V(std::string(64, '0'));
        rejected(verify_artifact_identity(model, changed),
                 ErrorCode::invalid_format,
                 "Wrong expected sidecar hash",
                 "sidecar SHA256");
        old_accepts(model_manifest(model, true), changed);
        const auto side = fixture.path / side_names[i];
        check(std::filesystem::remove(side), "Remove actual sidecar");
        rejected(verify_artifact_identity(model, expected), ErrorCode::io, "Missing actual sidecar");
        old_accepts(model_manifest(model, true), expected);
        save(side, "abcd");
        rejected(verify_artifact_identity(model, expected),
                 ErrorCode::invalid_format,
                 "Actual sidecar size mismatch",
                 "sidecar size");
        replace_unmapped(side, "abd");
        rejected(verify_artifact_identity(model, expected),
                 ErrorCode::invalid_format,
                 "Same-length sidecar mutation",
                 "sidecar SHA256");
    }
}

/**
 * @brief 清单路径、摘要与权重内容/所有权拒绝。
 * @param root 私有根。
 */
void inventory_and_weight_cases(const std::filesystem::path& root) {
    Fixture fixture(root, "inventory");
    const auto model = fixture.model();
    const auto expected = Fixture::expected();
    mlx_success(model, expected);
    auto reordered = expected;
    std::ranges::reverse(inventory(reordered));
    mlx_success(model, reordered);
    auto changed = expected;
    inventory(changed).push_back(entry("extra.json"));
    rejected(verify_artifact_identity(model, changed), ErrorCode::invalid_format, "Extra expected artifact");
    changed = expected;
    object(inventory(changed)[2])["path"] = V(std::string("unknown-side.json"));
    rejected(verify_artifact_identity(model, changed), ErrorCode::invalid_format, "Unknown sidecar replaces required");
    changed = expected;
    inventory(changed).push_back(inventory(changed).front());
    rejected(verify_artifact_identity(model, changed), ErrorCode::invalid_format, "Duplicate expected weight");
    for (const auto name :
         {"", ".", "..", "../config.json", "sub/config.json", "/config.json", "config.json/", "sub/../config.json"}) {
        changed = expected;
        object(inventory(changed)[2])["path"] = V(std::string(name));
        rejected(verify_artifact_identity(model, changed),
                 ErrorCode::invalid_format,
                 "Unsafe expected basename",
                 "safe base");
    }
    for (const auto& hash : {std::string(63, '0'), std::string(64, 'g'), std::string(64, 'A')}) {
        changed = expected;
        object(inventory(changed)[2])["sha256"] = V(hash);
        rejected(verify_artifact_identity(model, changed), ErrorCode::invalid_format, "Malformed expected SHA256");
    }
    for (const auto& value : {V(json::number(uint64_t{0})), V(true), V(json::Number{"3.0"})}) {
        changed = expected;
        object(inventory(changed)[2])["bytes"] = value;
        rejected(verify_artifact_identity(model, changed), ErrorCode::invalid_format, "Invalid expected bytes");
    }
    for (const auto body : {"ab", "abd"}) {
        Fixture wrong(root, std::format("weight-{}", body));
        replace_unmapped(wrong.path / "part-a.safetensors", body);
        const auto bad = wrong.model();
        rejected(verify_artifact_identity(bad, expected),
                 ErrorCode::invalid_format,
                 "Actual weight identity mutation",
                 "Weight identity mismatch");
        rejected(verify_weight_identity(model_manifest(bad, true), expected),
                 ErrorCode::invalid_format,
                 "Old weight-only still rejects changed weight");
    }
    Fixture other(root, "other-root");
    auto bad = model;
    bad.weights.files[1] = take(MappedFile::open(other.path / "part-b.safetensors"));
    rejected(verify_artifact_identity(bad, expected),
             ErrorCode::invalid_argument,
             "Cross-root weight owners",
             "roots differ");
    bad = model;
    bad.weights.files[1] = take(MappedFile::open(fixture.path / "part-a.safetensors"));
    check(bad.weights.files[0].get() != bad.weights.files[1].get(), "Duplicate name uses independent mappings");
    rejected(verify_artifact_identity(bad, expected),
             ErrorCode::invalid_argument,
             "Duplicate weight owner basename",
             "weight filename");
    bad = model;
    bad.weights.files[0] = take(MappedFile::open(fixture.path / "config.json"));
    rejected(verify_artifact_identity(bad, expected),
             ErrorCode::invalid_argument,
             "Weight/sidecar name collision",
             "collides with sidecar");
    bad = model;
    bad.weights.files[0].reset();
    rejected(verify_artifact_identity(bad, expected), ErrorCode::invalid_argument, "Null mapped weight");
    bad = model;
    bad.weights.files.clear();
    rejected(verify_artifact_identity(bad, expected), ErrorCode::invalid_argument, "Empty mapped weight set");
    bad = model;
    bad.weights.format = "safetensors";
    rejected(verify_artifact_identity(bad, expected), ErrorCode::invalid_argument, "MLX weights must declare sharded format");
    const auto computed = model_manifest(model, true);
    changed = V(V::Object{{"files", V(V::Array{entry("part-a.safetensors"), entry("part-b.safetensors")})}});
    old_accepts(computed, changed);
    rejected(verify_artifact_identity(model, changed),
             ErrorCode::invalid_format,
             "Weight-only inventory cannot satisfy complete artifact");
    auto compare_only = computed;
    for (auto& item : inventory(compare_only)) {
        object(item)["path"] = V(std::string("/nonexistent-identity-fixture/") +
                                 std::filesystem::path(item.at("path").string()).filename().string());
    }
    old_accepts(compare_only, expected);
    auto unhashed = model_manifest(model, false);
    rejected(verify_weight_identity(unhashed, expected),
             ErrorCode::invalid_argument,
             "Old comparator requires hashes_computed");
}

/**
 * @brief 核验Qwen单GGUF嵌入状态，不读取任何外部侧文件，并拒绝无身份策略的架构。
 * @param root 私有根。
 */
void qwen_and_unknown(const std::filesystem::path& root) {
    for (const auto name : side_names) {
        check(!std::filesystem::exists(root / name), "Qwen fixture has no external sidecars");
    }
    const auto path = root / "synthetic-qwen.gguf";
    save(path);
    Model model;
    model.architecture = "qwen4exp";
    model.config = Qwen4MoeConfig{};
    model.weights.format = "gguf-v3";
    model.weights.files.push_back(take(MappedFile::open(path)));
    const V list(V::Object{{"files", V(V::Array{entry(path.filename().string())})}});
    const V nested(
        V::Object{{"primary_artifacts",
                   V(V::Object{{"qwen",
                                V(V::Object{{"filename", V(path.filename().string())},
                                            {"bytes", json::number(uint64_t{3})},
                                            {"expected_sha256_from_remote_lfs", V(std::string(abc_sha))}})}})}});
    for (const auto& expected : {list, nested}) {
        const auto report = take(verify_artifact_identity(model, expected));
        check(report.at("artifact_identity_verified").boolean() &&
                  report.at("weight_file_identity_verified").boolean() && report.at("hashes_computed").boolean(),
              "Qwen entire file verified");
        check(!report.at("sidecar_file_identity_verified").boolean() &&
                  !report.at("sidecar_hashes_computed").boolean() &&
                  report.at("sidecar_identity_status").string() == "embedded-in-gguf" &&
                  report.at("sidecar_files").array().empty() && report.at("sidecar_file_bytes").u64() == 0,
              "Qwen sidecar false means embedded, not omitted verification");
        check(report.at("artifact_verified_file_count").u64() == 1 &&
                  report.at("artifact_identity_scope").string() == "qwen4-complete-gguf-v1" &&
                  report.at("files").array()[0].at("sha256").string() == abc_sha,
              "Qwen single known content identity");
        ++counts.accepted;
        old_accepts(model_manifest(model, true), expected);
    }
    auto changed = list;
    inventory(changed).push_back(entry("tokenizer.json"));
    rejected(verify_artifact_identity(model, changed), ErrorCode::invalid_format, "Qwen external sidecar extra");
    changed = list;
    object(inventory(changed)[0])["sha256"] = V(std::string(64, '0'));
    rejected(verify_artifact_identity(model, changed), ErrorCode::invalid_format, "Qwen wrong complete digest");
    changed = list;
    object(inventory(changed)[0])["bytes"] = json::number(uint64_t{4});
    rejected(verify_artifact_identity(model, changed), ErrorCode::invalid_format, "Qwen wrong complete size");
    auto bad = model;
    bad.weights.format = "sharded-safetensors";
    rejected(verify_artifact_identity(bad, list), ErrorCode::invalid_argument, "Qwen requires gguf-v3");
    bad = model;
    bad.weights.files.push_back(model.weights.files.front());
    rejected(verify_artifact_identity(bad, list), ErrorCode::invalid_argument, "Qwen requires a single whole file");
    bad = model;
    for (const auto architecture : {"deepseek_vl_v2", "muse_glimmer", "unknown"}) {
        bad.architecture = architecture;
        rejected(verify_artifact_identity(bad, list), ErrorCode::unsupported, "Unsupported architecture identity");
    }
}

/**
 * @brief 回归OS路径截断和JSON两侧相同NUL基名的身份绕过。
 * @param root 私有abc夹具根。
 */
void nul_paths(const std::filesystem::path& root) {
    Fixture fixture(root, "embedded-nul");
    const auto prefix = (fixture.path / "part-a.safetensors").string();
    auto poisoned_path = prefix;
    poisoned_path.push_back('\0');
    poisoned_path += "different-file";
    const std::filesystem::path path(poisoned_path);
    check(path.native().size() == poisoned_path.size() && path.native().find('\0') == prefix.size(),
          "NUL path fixture must preserve the suffix in filesystem::path");
    rejected(MappedFile::open(path), ErrorCode::invalid_argument, "MappedFile must reject NUL before OS open", "NUL");

    const auto model = fixture.model();
    auto computed = model_manifest(model, true);
    auto expected = Fixture::expected();
    auto poisoned_name = std::string("part-a.safetensors");
    poisoned_name.push_back('\0');
    poisoned_name += "different-file";
    object(inventory(computed)[0])["path"] = V((fixture.path / poisoned_name).string());
    object(inventory(expected)[0])["path"] = V(poisoned_name);
    check(inventory(computed)[0].at("path").string().contains('\0') &&
              inventory(expected)[0].at("path").string().size() == poisoned_name.size(),
          "Both weight-only inventories must contain the actual embedded NUL");
    rejected(verify_weight_identity(computed, expected),
             ErrorCode::invalid_format,
             "Matching NUL computed/expected basenames must not verify",
             "Unsafe/duplicate");

    expected = Fixture::expected();
    auto poisoned_side = std::string(side_names[0]);
    poisoned_side.push_back('\0');
    poisoned_side += "different-file";
    object(inventory(expected)[2])["path"] = V(poisoned_side);
    rejected(verify_artifact_identity(model, expected),
             ErrorCode::invalid_format,
             "Complete inventory must reject NUL as unsafe rather than a later missing name",
             "safe base");
}
} // namespace

/**
 * @brief 执行内容锁单测，不访问真实模型。
 * @return 全部通过0，否则1。
 */
int main() {
    try {
        const Scratch scratch;
        sidecar_cases(scratch.path);
        inventory_and_weight_cases(scratch.path);
        qwen_and_unknown(scratch.path);
        nul_paths(scratch.path);
        std::println("PASS artifact identity synthetic content-lock only: accepted={} rejected={} checks={}; "
                     "structure_reference=false numerical_reference=false real_model_hash_repeated=false",
                     counts.accepted,
                     counts.rejected,
                     counts.checks);
        return 0;
    }
    catch (const std::exception& error) {
        std::println(stderr, "{}", error.what());
        return 1;
    }
}
