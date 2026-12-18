/** @file
 * @brief 固定样本元数据与完整参考副本校验；不创建模型会话、不访问GPU。
 */
#include "kernstride/comparison_fixture.hpp"
#include <CommonCrypto/CommonDigest.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <tuple>
#include "kernstride/quant.hpp"

namespace engine::validation {
namespace {
    using V = json::Value; ///< 严格类型化的原样本值。
    namespace fs = std::filesystem;

    /**
     * @brief 严格核对对象的完整键集合。
     * @param value 对象。
     * @param names 必需且仅允许的键。 */
    void fields(const V& value, std::initializer_list<std::string_view> names, std::string_view optional = {}) {
        const size_t extra = !optional.empty() && value.find(optional) ? 1 : 0;
        require(value.object().size() == names.size() + extra,
                ErrorCode::invalid_format,
                "Comparison fixture fields differ");
        for (const auto name : names) {
            (void)value.at(name);
        }
    }

    /**
     * @brief 拒绝空文本、NUL和控制字符。
     * @param value 文本。
     * @param limit 长度上限。
     * @return 原文本。 */
    std::string text(const V& value, size_t limit = 256) {
        const auto& s = value.string();
        require(!s.empty() && s.size() <= limit && json::valid_utf8(s) &&
                    std::ranges::none_of(s, [](unsigned char c) { return c < 32 || c == 127; }),
                ErrorCode::invalid_format,
                "Invalid comparison fixture text");
        return s;
    }

    /**
     * @brief 核对完整小写十六进制摘要或Git修订。
     * @param value 原值。
     * @param count 精确长度。
     * @return 文本。 */
    std::string hex(const V& value, size_t count) {
        auto s = text(value, count);
        require(s.size() == count &&
                    std::ranges::all_of(s, [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); }),
                ErrorCode::invalid_format,
                "Expected complete lowercase digest or revision");
        return s;
    }

    /**
     * @brief 判断严格JSON null。
     * @param value 值。
     * @return 是否为空。 */
    bool null(const V& value) {
        return std::holds_alternative<std::nullptr_t>(value.data);
    }

    /**
     * @brief 计算正形状的全部元素数。
     * @param shape 声明形状。
     * @return 精确总数。 */
    uint64_t elements(std::span<const uint64_t> shape) {
        uint64_t count = 1;
        for (const auto dimension : shape) {
            require(dimension > 0, ErrorCode::invalid_format, "Expected positive fixture dimension");
            count = checked_mul(count, dimension);
        }
        return count;
    }

    /**
     * @brief 明确支持的原始浮点位宽。
     * @param type 原始类型。
     * @return 元素字节数。 */
    uint64_t width(DType type) {
        if (type == DType::u8) {
            return 1;
        }
        require(type == DType::f32 || type == DType::f16 || type == DType::bf16,
                ErrorCode::unsupported,
                "Unsupported reference dtype");
        return type == DType::f32 ? 4 : 2;
    }

    /**
     * @brief 校验固定架构所需的模型文件身份列表，不读取模型。
     * @param artifact 原声明。 */
    void model_identity(const V& artifact) {
        fields(artifact, {"files"});
        const auto& files = artifact.at("files").array();
        require(!files.empty() && files.size() <= 1024,
                ErrorCode::resource_limit,
                "Comparison model file inventory budget");
        std::set<std::string> names;
        for (const auto& file : files) {
            fields(file, {"filename", "bytes", "sha256"});
            const auto name = text(file.at("filename"), 1024);
            const fs::path p(name);
            require(p == p.filename() && name != "." && name != ".." && name.find('\\') == std::string::npos &&
                        names.insert(name).second && file.at("bytes").u64() > 0,
                    ErrorCode::invalid_format,
                    "Invalid or duplicate model file identity");
            (void)hex(file.at("sha256"), 64);
        }
        const bool gguf = names.size() == 1 && names.begin()->ends_with(".gguf");
        const bool sharded = std::ranges::all_of(names, [](const auto& n) { return n.ends_with(".safetensors"); });
        require(gguf || sharded, ErrorCode::invalid_format, "Expected Qwen4 GGUF or Safetensors weight inventory");
    }

    /**
     * @brief 将原始kind映射到明确边界。
     * @param value 原文本。
     * @return 检查类型。 */
    CheckKind kind(const V& value) {
        const auto name = text(value);
        for (const auto [s, k] : std::array{std::pair{"logits", CheckKind::logits},
                                            std::pair{"stage", CheckKind::stage},
                                            std::pair{"ple", CheckKind::ple},
                                            std::pair{"verification", CheckKind::verification},
                                            std::pair{"key", CheckKind::key},
                                            std::pair{"value", CheckKind::value},
                                            std::pair{"convolution", CheckKind::convolution},
                                            std::pair{"recurrent", CheckKind::recurrent}}) {
            if (s == name) {
                return k;
            }
        }
        fail(ErrorCode::unsupported, "Unsupported checkpoint kind");
    }

    /**
     * @brief 样本门限为空时保留未验证，不填充默认零门限。
     * @param value 门限。
     * @return 显式可选门限。 */
    std::optional<Threshold> threshold(const V& value) {
        if (null(value)) {
            return {};
        }
        const auto mode = text(value.at("mode"));
        if (mode == "bitwise") {
            fields(value, {"mode"});
            return Threshold{};
        }
        require(mode == "absolute_relative", ErrorCode::unsupported, "Unsupported checkpoint threshold mode");
        fields(value, {"mode", "atol", "rtol"});
        const auto a = value.at("atol").real(), r = value.at("rtol").real();
        require(a >= 0 && r >= 0, ErrorCode::invalid_format, "Negative checkpoint tolerance");
        return Threshold{Mode::absolute_relative, a, r};
    }

    /**
     * @brief 绑定包内相对路径或明确外部绝对路径，不接受父目录穿越或路径控制字符。
     * @param value 文件声明。
     * @param base 样本绝对目录。
     * @return 完整内容身份。 */
    ReferenceFile source(const V& value, const fs::path& base) {
        const bool external = value.find("external_file") != nullptr;
        fields(value, {external ? "external_file" : "file", "bytes", "sha256"});
        const fs::path path(text(value.at(external ? "external_file" : "file"), 4096));
        require(path.is_absolute() == external && path.filename() != "." && path.filename() != ".." &&
                    !path.filename().empty(),
                ErrorCode::invalid_format,
                "Reference path must match explicit path kind");
        for (const auto& component : path) {
            require(
                component != ".." && component != ".", ErrorCode::invalid_format, "Reference path traversal or alias");
        }
        ReferenceFile result{
            external ? path : base / path, hex(value.at("sha256"), 64), value.at("bytes").u64(), external};
        if (!external) {
            result.package_root = base;
        }
        return result;
    }

    /**
     * @brief 核对一个检查点声明的完整原生形状、dtype、轴语义与KV元数据。
     * @param point 已解析检查点。
     * @param capacity 总容量。
     * @param vocab 词表大小。 */
    void native_shape(const Checkpoint& point, uint64_t capacity, uint64_t vocab,
                      const std::vector<uint32_t>& history) {
        std::vector<uint64_t> shape;
        std::vector<std::string> axes;
        auto dtype = DType::f32;
        const bool kv = point.kind == CheckKind::key || point.kind == CheckKind::value;
        const auto& meta = point.metadata;
        if (point.kind == CheckKind::ple) {
            fields(meta, {"previous_ids", "cursor"});
            const auto& ids = meta.at("previous_ids").array();
            require(point.layer == 1 && meta.at("cursor").u64() == point.position % 9 &&
                        ids.size() == std::min<uint64_t>(3, point.position),
                    ErrorCode::invalid_format,
                    "PLE ring cursor or history");
            for (size_t i = 0; i < ids.size(); ++i) {
                require(ids[i].u64() == history[point.position - ids.size() + i],
                        ErrorCode::invalid_format,
                        "PLE N-gram token");
            }
            shape = {9, 8192};
            axes = {"ring_slot", "residual"};
        } else if (point.kind == CheckKind::verification) {
            fields(meta, {"anchor", "tokens", "parents", "valid_rows", "accepted"});
            const auto& ids = meta.at("tokens").array();
            const auto& parents = meta.at("parents").array();
            const auto& path = meta.at("accepted").array();
            require(!point.layer && !ids.empty() && ids.size() <= 16 && parents.size() == ids.size() &&
                        meta.at("valid_rows").u64() == ids.size() && !path.empty() && path.size() <= ids.size() &&
                        meta.at("anchor").u64() == ids.front().u64() && path.front().u64() == 0 &&
                        point.position + path.size() - 1 <= history.size(),
                    ErrorCode::invalid_format,
                    "Verification tree extent");
            for (size_t i = 0; i < ids.size(); ++i) {
                require(ids[i].u64() < vocab && (i ? parents[i].u64() < i : null(parents[i])),
                        ErrorCode::invalid_format,
                        "Verification ancestor");
                for (size_t j = 1; j < i; ++j) {
                    require(parents[j].u64() != parents[i].u64() || ids[j].u64() != ids[i].u64(),
                            ErrorCode::invalid_format,
                            "Duplicate verification sibling");
                }
            }
            for (size_t i = 0; i < path.size(); ++i) {
                auto row = path[i].u64();
                require(row < ids.size() && (!i || parents[row].u64() == path[i - 1].u64()) &&
                            ids[row].u64() == history[point.position - 1 + i],
                        ErrorCode::invalid_format,
                        "Invalid accepted path");
            }
            shape = {ids.size(), vocab};
            axes = {"candidate", "vocabulary"};
        } else if (point.kind == CheckKind::logits) {
            require(!point.layer, ErrorCode::invalid_format, "Logits must be a global checkpoint");
            shape = {vocab};
            axes = {"vocabulary"};
        } else if (point.kind == CheckKind::stage) {
            require(point.shape.size() == 1, ErrorCode::invalid_format, "Public stage is a complete flat F32 view");
            shape = point.shape;
            axes = {"element"};
        } else {
            require(point.layer.has_value(), ErrorCode::invalid_format, "State checkpoint requires a layer");
            const auto layer = *point.layer;
            if (!kv) {
                require(layer % 4 != 3, ErrorCode::invalid_format, "Recursive checkpoint on non-GDN layer");
                if (point.kind == CheckKind::convolution) {
                    shape = {8192, 3};
                    axes = {"channel", "history"};
                } else {
                    shape = {32, 128, 128};
                    axes = {"value_head", "value_coordinate", "key_coordinate"};
                }
            } else {
                require(layer % 4 == 3, ErrorCode::invalid_format, "KV checkpoint on GDN layer");
                const auto valid = std::min(point.position, capacity), start = point.position - valid;
                if (point.dtype == DType::u8) {
                    fields(meta,
                           {"next_position",
                            "logical_start",
                            "physical_start",
                            "valid_tokens",
                            "slots",
                            "scales",
                            "pages"});
                    const auto& scales = meta.at("scales").array();
                    const auto& pages = meta.at("pages").array();
                    require(scales.size() == 2 * valid && pages.size() == (valid + 31) / 32,
                            ErrorCode::invalid_format,
                            "INT8 KV extent");
                    for (auto& x : scales) {
                        require(x.real() > 0 && x.real() <= std::numeric_limits<float>::max() && float(x.real()) > 0,
                                ErrorCode::invalid_format,
                                "Invalid INT8 KV scale");
                    }
                    std::set<uint64_t> used;
                    for (auto& x : pages) {
                        require(x.u64() < (capacity + 31) / 32 && used.insert(x.u64()).second,
                                ErrorCode::invalid_format,
                                "Invalid physical KV page");
                    }
                } else {
                    fields(point.metadata,
                           {"next_position", "logical_start", "physical_start", "valid_tokens", "slots"});
                }
                require(point.metadata.at("next_position").u64() == point.position &&
                            point.metadata.at("logical_start").u64() == start &&
                            point.metadata.at("physical_start").u64() == start % capacity &&
                            point.metadata.at("valid_tokens").u64() == valid &&
                            point.metadata.at("slots").u64() == capacity,
                        ErrorCode::invalid_format,
                        "Declared logical KV metadata differs from fixed architecture");
                shape = {valid, 2, 256};
                axes = {"position", "kv_head", "head_dimension"};
                require(point.dtype == DType::u8 || point.dtype == DType::f16 || point.dtype == DType::bf16,
                        ErrorCode::invalid_format,
                        "Qwen4 logical KV requires I8, F16 or BF16");
                dtype = point.dtype;
            }
        }
        require(kv || point.kind == CheckKind::ple || point.kind == CheckKind::verification || null(point.metadata),
                ErrorCode::invalid_format,
                "Unexpected non-KV metadata");
        require(point.shape == shape && point.axes == axes && point.dtype == dtype,
                ErrorCode::invalid_format,
                "Checkpoint native dtype, shape or axes differ");
    }

    /**
     * @brief 散列已完整复制的原始参考，避免散列与解码读取不同内容。
     * @param bytes 固定副本。
     * @return 小写SHA-256。 */
    std::string digest(std::span<const std::byte> bytes) {
        CC_SHA256_CTX context;
        require(CC_SHA256_Init(&context) == 1, ErrorCode::io, "Reference SHA init");
        while (!bytes.empty()) {
            const auto count = std::min(bytes.size(), size_t{16 * 1024 * 1024});
            require(CC_SHA256_Update(&context, bytes.data(), static_cast<CC_LONG>(count)) == 1,
                    ErrorCode::io,
                    "Reference SHA update");
            bytes = bytes.subspan(count);
        }
        std::array<unsigned char, CC_SHA256_DIGEST_LENGTH> hash{};
        require(CC_SHA256_Final(hash.data(), &context) == 1, ErrorCode::io, "Reference SHA final");
        std::string result;
        for (const auto byte : hash) {
            result += "0123456789abcdef"[byte >> 4];
            result += "0123456789abcdef"[byte & 15];
        }
        return result;
    }
} // namespace

Result<std::string> content_sha256(std::span<const std::byte> bytes) {
    return attempt([&] { return digest(bytes); });
}

Result<Fixture>
parse_fixture(const json::Value& document, const std::filesystem::path& fixture_path, const FixtureLimits& limits) {
    return attempt([&] {
        require(document.at("schema").string() == "engine-comparison-fixture-v1",
                ErrorCode::unsupported,
                "Unsupported comparison fixture schema");
        fields(document,
               {"schema",
                "architecture",
                "execution_profile",
                "model_artifact",
                "reference",
                "input_mode",
                "capacity",
                "input_ids",
                "required_checks",
                "checkpoints",
                "coverage"},
               "chunk_ends");
        require(document.at("input_mode").string() == "token_ids" &&
                    document.at("coverage").string() == "declared_checkpoints",
                ErrorCode::unsupported,
                "Unsupported fixture input or coverage mode");
        require(!fixture_path.empty() && fixture_path.string().find('\0') == std::string::npos,
                ErrorCode::invalid_argument,
                "Invalid fixture metadata path");
        std::error_code ec;
        const auto base = fs::absolute(fixture_path, ec).parent_path().lexically_normal();
        require(!ec, ErrorCode::io, "Cannot resolve fixture base directory");
        Fixture out;
        out.architecture = text(document.at("architecture"));
        require(out.architecture == "qwen4exp", ErrorCode::unsupported, "Unsupported fixture architecture");
        constexpr uint64_t layers = 40, vocab = 248320;
        out.execution_profile = text(document.at("execution_profile"), 1024);
        out.model_artifact = document.at("model_artifact");
        model_identity(out.model_artifact);
        out.reference = document.at("reference");
        fields(out.reference, {"kind", "implementation", "revision", "execution", "numerics"});
        const auto reference_kind = text(out.reference.at("kind")), execution = text(out.reference.at("execution"));
        require(reference_kind == "independent" || reference_kind == "backend_consistency",
                ErrorCode::unsupported,
                "Unsupported reference kind");
        require(execution == "teacher_forced_single_token" || execution == "chunked_prefill",
                ErrorCode::unsupported,
                "Unsupported reference execution");
        (void)text(out.reference.at("implementation"));
        const auto& revision = out.reference.at("revision");
        fields(revision, {"kind", "value"});
        const auto revision_kind = text(revision.at("kind"));
        require(revision_kind == "git" || revision_kind == "manifest_sha256",
                ErrorCode::unsupported,
                "Unsupported reference revision kind");
        (void)hex(revision.at("value"), revision_kind == "git" ? 40 : 64);
        (void)text(out.reference.at("numerics"), 4096);
        out.capacity = document.at("capacity").u64();
        require(out.capacity > 0 && out.capacity <= 131072,
                ErrorCode::invalid_format,
                "Fixture capacity must be 1..131072");
        const auto& inputs = document.at("input_ids").array();
        require(!inputs.empty() && inputs.size() <= out.capacity,
                ErrorCode::invalid_format,
                "Fixture full input prefix exceeds capacity");
        for (const auto& value : inputs) {
            const auto id = value.u64();
            require(id < vocab, ErrorCode::invalid_format, "Fixture input ID outside vocabulary");
            out.input_ids.push_back(static_cast<uint32_t>(id));
        }
        require(execution != "chunked_prefill" || document.find("chunk_ends"),
                ErrorCode::invalid_format,
                "Missing chunk boundaries");
        if (auto* ends = document.find("chunk_ends")) {
            for (auto& v : ends->array()) {
                auto n = v.u64();
                require(n && n <= inputs.size() && (out.chunks.empty() || n > out.chunks.back()),
                        ErrorCode::invalid_format,
                        "Invalid chunk end");
                out.chunks.push_back(n);
            }
            require(!out.chunks.empty() && out.chunks.back() == inputs.size(),
                    ErrorCode::invalid_format,
                    "Incomplete chunks");
            require(execution != "teacher_forced_single_token" || out.chunks.size() == inputs.size(),
                    ErrorCode::invalid_format,
                    "Single-token replay cannot contain multi-token chunks");
        } else {
            for (size_t i = 1; i <= inputs.size(); i++) {
                out.chunks.push_back(i);
            }
        }
        const auto& checkpoints = document.at("checkpoints").array();
        require(!checkpoints.empty() && checkpoints.size() <= limits.max_checkpoints,
                ErrorCode::resource_limit,
                "Fixture checkpoint budget");
        std::set<std::string> required, ids;
        for (const auto& value : document.at("required_checks").array()) {
            require(required.insert(text(value)).second, ErrorCode::invalid_format, "Duplicate required checkpoint");
        }
        require(
            required.size() == checkpoints.size(), ErrorCode::invalid_format, "Required checkpoint inventory differs");
        std::set<std::tuple<uint64_t, CheckKind, uint32_t, std::string>> boundaries;
        uint64_t bytes = 0, final_position = 0;
        for (const auto& value : checkpoints) {
            fields(value,
                   {"id",
                    "position",
                    "kind",
                    "layer",
                    "stage",
                    "dtype",
                    "shape",
                    "axes",
                    "metadata",
                    "source",
                    "threshold",
                    "infinity"});
            Checkpoint point;
            point.id = text(value.at("id"));
            require(ids.insert(point.id).second && required.contains(point.id),
                    ErrorCode::invalid_format,
                    "Duplicate or undeclared checkpoint ID");
            point.position = value.at("position").u64();
            require(point.position > 0 && point.position <= inputs.size(),
                    ErrorCode::invalid_format,
                    "Checkpoint outside teacher-forced prefix");
            final_position = std::max(final_position, point.position);
            point.kind = kind(value.at("kind"));
            if (!null(value.at("layer"))) {
                const auto layer = value.at("layer").u64();
                require(layer < layers, ErrorCode::invalid_format, "Checkpoint layer out of bounds");
                point.layer = static_cast<uint32_t>(layer);
            }
            if (point.kind == CheckKind::stage) {
                point.stage = text(value.at("stage"));
            } else {
                require(null(value.at("stage")),
                        ErrorCode::invalid_format,
                        "Only public stage checkpoints name an observer");
            }
            const auto dtype = text(value.at("dtype"));
            require(dtype == "I8" || dtype == "F32LE" || dtype == "F16LE" || dtype == "BF16LE",
                    ErrorCode::unsupported,
                    "Unsupported checkpoint storage");
            point.dtype = dtype == "I8"      ? DType::u8
                          : dtype == "F32LE" ? DType::f32
                          : dtype == "F16LE" ? DType::f16
                                             : DType::bf16;
            for (const auto& d : value.at("shape").array()) {
                point.shape.push_back(d.u64());
            }
            for (const auto& a : value.at("axes").array()) {
                point.axes.push_back(text(a));
            }
            require(!point.shape.empty() && point.shape.size() <= 8 && point.axes.size() == point.shape.size(),
                    ErrorCode::invalid_format,
                    "Fixture tensor rank/axes");
            const std::set<std::string> axes(point.axes.begin(), point.axes.end());
            require(axes.size() == point.axes.size(), ErrorCode::invalid_format, "Duplicate fixture tensor axis");
            point.metadata = value.at("metadata");
            native_shape(point, out.capacity, vocab, out.input_ids);
            point.source = source(value.at("source"), base);
            const auto expected = checked_mul(elements(point.shape), width(point.dtype));
            require(point.source.bytes == expected,
                    ErrorCode::invalid_format,
                    "Reference byte length differs from full native shape");
            bytes = checked_add(bytes, expected);
            require(expected <= limits.max_array_bytes && bytes <= limits.max_total_reference_bytes,
                    ErrorCode::resource_limit,
                    "Fixture raw reference budget");
            point.policy.threshold = threshold(value.at("threshold"));
            const auto infinity = text(value.at("infinity"));
            require(infinity == "reject" || infinity == "matching_masks",
                    ErrorCode::unsupported,
                    "Unsupported fixture infinity policy");
            point.policy.infinity = infinity == "reject" ? Infinity::reject : Infinity::matching_masks;
            require(
                boundaries.emplace(point.position, point.kind, point.layer.value_or(UINT32_MAX), point.stage).second,
                ErrorCode::invalid_format,
                "Duplicate native checkpoint boundary");
            out.checkpoints.push_back(std::move(point));
        }
        std::map<uint64_t, std::string> logits;
        std::set<uint64_t> states, consumed;
        for (const auto& p : out.checkpoints) {
            if (p.kind == CheckKind::logits) {
                logits.emplace(p.position, p.source.sha256);
            } else if (p.kind != CheckKind::verification && p.kind != CheckKind::stage) {
                states.insert(p.position);
            }
        }
        for (auto& p : out.checkpoints) {
            if (p.kind == CheckKind::verification) {
                const auto committed = p.position + p.metadata.at("accepted").array().size() - 1;
                require(logits.contains(committed) && states.contains(committed),
                        ErrorCode::invalid_format,
                        "Missing post-commit logits or state");
                p.committed_logits_sha256 = logits.at(committed);
                for (auto pos = p.position; pos <= committed; ++pos) {
                    require(consumed.insert(pos).second, ErrorCode::invalid_format, "Overlapping verification rounds");
                }
            }
        }
        require(final_position == inputs.size(),
                ErrorCode::invalid_format,
                "Final teacher-forced position lacks required checkpoint");
        return out;
    });
}

Result<std::optional<std::vector<float>>> load_reference(const Checkpoint& checkpoint, uint64_t max_bytes) {
    return attempt([&]() -> std::optional<std::vector<float>> {
        const auto bytes = checked_mul(elements(checkpoint.shape), width(checkpoint.dtype));
        require(
            bytes == checkpoint.source.bytes && bytes > 0, ErrorCode::invalid_format, "Reference source size differs");
        require(bytes <= max_bytes && bytes <= static_cast<uint64_t>(std::numeric_limits<std::streamsize>::max()),
                ErrorCode::resource_limit,
                "Reference copy budget");
        (void)hex(V(checkpoint.source.sha256), 64);
        require(!checkpoint.source.path.empty() && checkpoint.source.path.string().find('\0') == std::string::npos,
                ErrorCode::invalid_argument,
                "Invalid reference path");
        std::error_code ec;
        const auto status = fs::symlink_status(checkpoint.source.path, ec);
        if (ec == std::errc::no_such_file_or_directory || (!ec && status.type() == fs::file_type::not_found)) {
            return {};
        }
        require(!ec, ErrorCode::io, "Cannot stat comparison reference");
        require(status.type() == fs::file_type::regular,
                ErrorCode::invalid_format,
                "Reference must be a regular non-symlink file");
        if (checkpoint.source.package_root) {
            const auto base = fs::canonical(*checkpoint.source.package_root, ec);
            require(!ec, ErrorCode::io, "Cannot resolve reference package root");
            const auto path = fs::canonical(checkpoint.source.path, ec);
            require(!ec, ErrorCode::io, "Cannot resolve reference package path");
            const auto prefix = std::mismatch(base.begin(), base.end(), path.begin(), path.end());
            require(prefix.first == base.end(),
                    ErrorCode::invalid_format,
                    "Package reference escapes through parent symlink");
        }
        std::ifstream file(checkpoint.source.path, std::ios::binary | std::ios::ate);
        require(file && file.tellg() == static_cast<std::streamoff>(bytes),
                ErrorCode::invalid_format,
                "Complete reference file length differs");
        std::vector<std::byte> copy(bytes);
        file.seekg(0);
        file.read(reinterpret_cast<char*>(copy.data()), static_cast<std::streamsize>(bytes));
        require(static_cast<bool>(file), ErrorCode::io, "Complete reference copy read failed");
        require(
            digest(copy) == checkpoint.source.sha256, ErrorCode::invalid_format, "Complete reference SHA256 differs");
        std::vector<float> result(bytes / width(checkpoint.dtype));
        if (checkpoint.dtype == DType::u8) {
            for (size_t i = 0; i < bytes; ++i) {
                result[i] = float(std::to_integer<int8_t>(copy[i]));
            }
            return result;
        }
        auto decoded = cpu::decode(checkpoint.dtype, copy, result);
        if (!decoded) {
            fail_owned(std::move(decoded).error());
        }
        if (checkpoint.kind == CheckKind::verification) {
            // Only transitions inside the accepted path are greedy. The surrounding
            // teacher-forced history need not follow the model's predictions.
            constexpr size_t vocab = 248320;
            const auto& path = checkpoint.metadata.at("accepted").array();
            const auto& tokens = checkpoint.metadata.at("tokens").array();
            require(!path.empty() && result.size() == tokens.size() * vocab &&
                        std::ranges::all_of(result, [](float x) { return std::isfinite(x); }),
                    ErrorCode::invalid_format, "Invalid verification logits");
            for (size_t i = 0; i < path.size(); ++i) {
                const auto index = path[i].u64();
                require(index < tokens.size(), ErrorCode::invalid_format, "Invalid verification row");
                const auto row = std::span(result).subspan(index * vocab, vocab);
                if (i + 1 < path.size()) {
                    const auto choice = size_t(std::ranges::max_element(row) - row.begin());
                    require(choice == tokens.at(path[i + 1].u64()).u64(), ErrorCode::invalid_format,
                            "Accepted candidate differs from parent top-1");
                } else {
                    require(digest(std::as_bytes(row)) == checkpoint.committed_logits_sha256,
                            ErrorCode::invalid_format, "Last accepted logits differ from committed logits");
                }
            }
        }
        return result;
    });
}
} // namespace engine::validation
