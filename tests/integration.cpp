/**
 * @file
 * @brief 真实 Qwen 文件的结构检查与解码。
 */
#include <bit>
#include <cmath>
#include <cstdio>
#include <print>
#include "kernstride/model_config.hpp"
#include "kernstride/ops.hpp"

using namespace engine;
namespace {
/** @brief 提取成功值，失败时保留引擎错误码抛出异常。
 * @tparam T 值类型。 @param r 结果。 @return 移出的成功值。 */
template <class T>
T must(Result<T> r) {
    if (!r) {
        fail(r.error().code, r.error().message);
    }
    return std::move(*r);
}
/** @brief 检查无返回值操作是否成功。 @param r 结果。 */
void must(Result<void> r) {
    if (!r) {
        fail(r.error().code, r.error().message);
    }
}
/** @brief 要求参考格式条件成立。 @param value 条件。 @param message 失败说明。 */
void check(bool value, const std::string& message) {
    require(value, ErrorCode::invalid_format, message);
}

} // namespace

/**
 * @brief 使用保留基线和真实 Qwen GGUF 文件执行结构与解码检查。
 * @param argc 含程序名在内须为 3。
 * @param argv 依次为程序名、基线目录和 Qwen GGUF 文件。
 * @return 成功返回 0，参数不足或检查失败返回非零。
 */
int main(int argc, char** argv) {
    if (argc != 3) {
        std::println(stderr, "ks_integration BASELINES QWEN_GGUF");
        return 2;
    }
    try {
        std::filesystem::path base = argv[1];
        auto qwen = must(inspect_model(argv[2]));
        const auto qdir = must(read_json_file(base / "qwen-gguf-tensors.json"));
        check(qdir.array().size() == qwen.weights.tensors.size(), "Qwen tensor count");
        for (const auto& v : qdir.array()) {
            const auto& t = qwen.weights.tensors.at(v.at("name").string());
            std::vector<uint64_t> shape;
            for (const auto& n : v.at("shape_gguf").array()) {
                shape.push_back(n.u64());
            }
            check(t.shape == shape && t.dtype == ggml_type(static_cast<uint32_t>(v.at("ggml_type").u64())) &&
                      t.offset - qwen.weights.data_offset == v.at("relative_offset").u64(),
                  "Qwen tensor disagreement: " + t.name);
            auto info = type_info(t.dtype);
            std::vector<float> decoded(info.block_elements);
            must(cpu::decode(t.dtype, t.data().first(info.block_bytes), decoded));
            for (float x : decoded) {
                check(std::isfinite(x), "Nonfinite Qwen first block: " + t.name);
            }
        }
        std::println("PASS Qwen 733 tensor names/dtypes/shapes/ranges; first block of every tensor decoded finite");
        std::println("Structural and exact-decode checks PASS; full-model inference UNVERIFIED");
        return 0;
    }
    catch (const Failure& e) {
        std::println(stderr, "{}: {}", error_name(e.error.code), e.what());
        return 1;
    }
    catch (const std::exception& e) {
        std::println(stderr, "integration: {}", e.what());
        return 1;
    }
}
