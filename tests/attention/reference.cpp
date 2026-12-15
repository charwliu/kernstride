/**
 * @file reference.cpp
 * @brief 用固定真实 Qwen 输入做独立 F64 数学核查。
 * @note 没有外部注意力出口金标准，不将此测试报告为 llama.cpp/MLX 整算子兼容性通过。
 */
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <limits>
#include <print>
#include "kernstride/attention.hpp"
#include "kernstride/container.hpp"
#include "kernstride/quant.hpp"
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#include <CommonCrypto/CommonDigest.h>

using namespace engine;
using namespace engine::cpu;
namespace {
/** @brief 已执行的参考数据及数值断言数。 */
size_t checks = 0;
/** @brief 累计断言并在失败时抛出异常。 @param good 条件。 @param text 失败说明。 */
void check(bool good, std::string_view text) {
    ++checks;
    if (!good) {
        throw std::runtime_error(std::string(text));
    }
}
/** @brief 提取成功值，失败时抛出参考检查异常。
 * @tparam T 值类型。 @param r 待检查结果。 @return 移出的成功值。 */
template <class T>
T must(Result<T> r) {
    if (!r) {
        throw std::runtime_error(r.error().message);
    }
    return std::move(*r);
}
/** @brief 检查无返回值操作是否成功。 @param r 待检查结果。 */
void must(Result<void> r) {
    if (!r) {
        throw std::runtime_error(r.error().message);
    }
}
/** @brief 读取数据切片并独立验证记录的 SHA-256。
 * @param record 含路径、长度、可选偏移及摘要的记录。 @param base 相对文件的基线目录。
 * @return 校验通过的数据副本。 */
std::vector<std::byte> payload(const json::Value& record, const std::filesystem::path& base) {
    const auto* file = record.find("external_file");
    auto path = file ? std::filesystem::path(file->string()) : base / record.at("file").string();
    auto mapped = must(MappedFile::open(path));
    const auto* offset = record.find("byte_offset");
    auto bytes = mapped->slice(offset ? offset->u64() : 0, record.at("bytes").u64());
    CC_SHA256_CTX ctx;
    check(CC_SHA256_Init(&ctx) == 1, "SHA256 init");
    for (size_t i = 0; i < bytes.size();) {
        const auto n = std::min<size_t>(bytes.size() - i, 16 * 1024 * 1024);
        check(CC_SHA256_Update(&ctx, bytes.data() + i, static_cast<CC_LONG>(n)) == 1, "SHA256 update");
        i += n;
    }
    std::array<unsigned char, CC_SHA256_DIGEST_LENGTH> digest{};
    check(CC_SHA256_Final(digest.data(), &ctx) == 1, "SHA256 final");
    std::string hash;
    constexpr char hex[] = "0123456789abcdef";
    for (auto b : digest) {
        hash += hex[b >> 4];
        hash += hex[b & 15];
    }
    check(hash == record.at("sha256").string(), "Reference payload hash mismatch");
    return {bytes.begin(), bytes.end()};
}
/** @brief 按名称查找唯一参考张量，缺失或重复时拒绝。
 * @param array 张量记录列表。 @param name 张量名。 @return 原列表中对应记录的引用。 */
const json::Value& named(const json::Value::Array& array, const std::string& name) {
    const json::Value* result = nullptr;
    for (const auto& value : array) {
        if (value.at("name").string() == name) {
            check(result == nullptr, "Duplicate tensor name");
            result = &value;
        }
    }
    check(result != nullptr, "Reference tensor missing");
    return *result;
}
/** @brief 将已校验的带步幅Qcur张量整理为词元、头、通道连续布局。
 * @param record Qcur布局及数据记录。 @param base 基线目录。 @param[out] tokens 读取的词元数。
 * @return 连续F32查询向量。 */
std::vector<float> qcur(const json::Value& record, const std::filesystem::path& base, uint64_t& tokens) {
    auto bytes = payload(record, base);
    const auto& ne = record.at("ne").array();
    const auto& nb = record.at("nb").array();
    check(record.at("dtype").string() == "f32" && ne.size() == 4 && nb.size() == 4, "Qcur dtype/rank");
    check(ne[0].u64() == 256 && ne[1].u64() == 16 && ne[3].u64() == 1 && nb[0].u64() == 4, "Qcur layout");
    tokens = ne[2].u64();
    check(tokens >= 1 && tokens <= 13, "Qcur token count");
    std::vector<float> out(static_cast<size_t>(tokens * 4096));
    for (uint64_t t = 0; t < tokens; ++t) {
        for (uint64_t h = 0; h < 16; ++h) {
            for (uint64_t d = 0; d < 256; ++d) {
                const auto offset =
                    checked_add(checked_add(checked_mul(t, nb[2].u64()), checked_mul(h, nb[1].u64())), d * 4);
                check(offset <= bytes.size() && 4 <= bytes.size() - offset, "Qcur strided range");
                Cursor c(std::span(bytes).subspan(static_cast<size_t>(offset), 4));
                out[(t * 16 + h) * 256 + d] = std::bit_cast<float>(c.integer<uint32_t>());
            }
        }
    }
    return out;
}
/** @brief 比较 F32 输出与独立 F64 点积、指数、归约和聚合。
 * @param in 已固定布局和掩码的注意力输入。 @return 最大绝对误差；超出误差界时抛出异常。 */
double mathematical(const AttentionInput& in) {
    auto got = must(causal_gqa(in));
    double maximum_error = 0;
    constexpr double eps = std::numeric_limits<float>::epsilon();
    for (uint64_t t = 0; t < in.query_tokens; ++t) {
        for (uint64_t h = 0; h < in.query_heads; ++h) {
            const auto position = in.query_position + t, kv = h / (in.query_heads / in.kv_heads);
            std::vector<double> scores(static_cast<size_t>(in.key_tokens));
            double max_score = -INFINITY;
            for (uint64_t k = 0; k < in.key_tokens; ++k) {
                if (k > position) {
                    scores[k] = -INFINITY;
                    continue;
                }
                double dot = 0;
                for (uint64_t d = 0; d < in.head_dim; ++d) {
                    dot += double(in.queries[(t * in.query_heads + h) * in.head_dim + d]) *
                           in.keys[(k * in.kv_heads + kv) * in.head_dim + d];
                }
                scores[k] = dot * in.scale;
                max_score = std::max(max_score, scores[k]);
            }
            double sum = 0;
            for (auto& score : scores) {
                score = std::exp(score - max_score);
                sum += score;
            }
            for (uint64_t d = 0; d < in.head_dim; ++d) {
                double expected = 0;
                for (uint64_t k = 0; k < in.key_tokens; ++k) {
                    expected += scores[k] / sum * double(in.values[(k * in.kv_heads + kv) * in.head_dim + d]);
                }
                const auto delta = std::abs(double(got.values[(t * in.query_heads + h) * in.head_dim + d]) - expected);
                // 组件数学一致性界，不是目标引擎或整模型兼容门限。
                check(delta <= 64 * eps * (in.head_dim + in.key_tokens) * (1 + std::abs(expected)),
                      "Attention independent F64 mismatch");
                maximum_error = std::max(maximum_error, delta);
            }
        }
    }
    return maximum_error;
}
/** @brief 校验固定Qwen参考中各注意力层的数学输出。 @param base 基线目录。 */
void qwen(const std::filesystem::path& base) {
    const auto manifest = must(read_json_file(base / "qwen-whole-model-numerics.json"));
    check(manifest.at("sha256").string() == "3b46d1066bc91cc2d613e3bc22ce691dd77e6f0d33c9060690d24ce6de494375",
          "Qwen fixed model identity");
    size_t layers = 0, queries = 0;
    double largest = 0;
    for (const auto& c : manifest.at("cases").array()) {
        const auto count = c.at("input_ids").array().size();
        const auto& arrays = c.at("sequence_state").at("arrays").array();
        for (size_t layer = 3; layer < 40; layer += 4) {
            uint64_t tokens = 0;
            auto q = qcur(named(c.at("tensors").array(), "Qcur-" + std::to_string(layer)), base, tokens);
            const auto& kr = named(arrays, "kv-k-" + std::to_string(layer));
            const auto& vr = named(arrays, "kv-v-" + std::to_string(layer));
            check(kr.at("dtype").string() == "F16" && vr.at("dtype").string() == "F16", "Committed KV dtype");
            const auto& ks = kr.at("shape").array();
            const auto& vs = vr.at("shape").array();
            check(ks.size() == 3 && ks[0].u64() == count && ks[1].u64() == 2 && ks[2].u64() == 256,
                  "Committed K layout");
            check(vs.size() == 3 && vs[0].u64() == 2 && vs[1].u64() == 256 && vs[2].u64() == count,
                  "Committed V layout");
            auto kb = payload(kr, base), vb = payload(vr, base);
            std::vector<float> k(count * 512), v(count * 512), transposed(count * 512);
            must(decode(DType::f16, kb, k));
            must(decode(DType::f16, vb, transposed));
            for (size_t t = 0; t < count; ++t) {
                for (size_t h = 0; h < 2; ++h) {
                    for (size_t d = 0; d < 256; ++d) {
                        v[(t * 2 + h) * 256 + d] = transposed[(h * 256 + d) * count + t];
                    }
                }
            }
            check(tokens <= count, "Qcur position range");
            AttentionInput input{q, k, v, tokens, count, 16, 2, 256, count - tokens, 0, 0, .0625f, false};
            largest = std::max(largest, mathematical(input));
            ++layers;
            queries += tokens;
        }
    }
    check(layers == 80, "Expected 8 cases times 10 full-attention layers");
    std::println("PASS Qwen real-input F64 mathematical checks: {} layer cases, {} query tokens; max_abs={} (not "
                 "external attention-output compatibility)",
                 layers,
                 queries,
                 largest);
}
} // namespace
/** @brief 运行独立数学核查。
 * @param argc 参数个数。 @param argv 程序名及基线目录。 @return 成功为0，检查失败为1，用法错误为2。 */
int main(int argc, char** argv) {
    if (argc != 2) {
        std::println(stderr, "attention-reference BASELINE_DIR");
        return 2;
    }
    try {
        qwen(argv[1]);
        std::println("PASS {} checks; full-model acceptance UNVERIFIED", checks);
        return 0;
    }
    catch (const std::exception& e) {
        std::println(stderr, "FAIL {}", e.what());
        return 1;
    }
}
#pragma clang diagnostic pop
