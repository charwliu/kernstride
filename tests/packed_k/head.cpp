/** @file
 * @brief 用真实Qwen归一化隐状态验证完整Q6_K词表投影；计时仅作诊断。
 */
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <format>
#include <fstream>
#include <print>
#include "kernstride/activation_quant.hpp"

namespace {
using namespace engine;
/** @brief 提取成功结果。 @tparam T 结果类型。 @param value 结果。 @return 成功值。 */
template <class T>
T take(Result<T> value) {
    if (!value) {
        fail(value.error().code, value.error().message);
    }
    return std::move(*value);
}
/** @brief 读取指定数量的有限F32，拒绝缺失或多余字节。 @param path 文件。 @param count 数量。 @return 数据。 */
std::vector<float> read(const std::filesystem::path& path, size_t count) {
    require(std::filesystem::file_size(path) == count * sizeof(float), ErrorCode::invalid_format, "head input size");
    std::ifstream file(path, std::ios::binary);
    file.exceptions(std::ios::badbit | std::ios::failbit);
    std::vector<float> out(count);
    file.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(count * sizeof(float)));
    require(std::ranges::all_of(out, [](float x) { return std::isfinite(x); }),
            ErrorCode::numerical,
            "head nonfinite input");
    return out;
}
} // namespace

/** @brief 验证固定Qwen头部。 @param argc 数量。 @param argv MODEL INPUT EXPECTED NEW_OUTPUT。 @return 成功为零。 */
int main(int argc, char** argv) {
    try {
        static_assert(std::endian::native == std::endian::little);
        require(argc == 5, ErrorCode::invalid_argument, "Expected MODEL INPUT EXPECTED NEW_OUTPUT");
        const std::filesystem::path output = argv[4];
        require(!std::filesystem::exists(output), ErrorCode::invalid_argument, "head output already exists");
        const auto input = read(argv[2], 2048), expected = read(argv[3], 248320);
        const auto model = take(read_gguf(argv[1]));
        const auto& tensor = model.tensors.at("output.weight");
        require(tensor.dtype == DType::q6_k && tensor.shape == std::vector<uint64_t>{2048, 248320},
                ErrorCode::invalid_format,
                "head Q6_K dtype/shape");
        constexpr size_t rows = 248320, columns = 2048;
        std::array<double, 4> seconds{};
        std::vector<float> values;
        for (auto& elapsed : seconds) {
            const auto start = std::chrono::steady_clock::now();
            values = take(cpu::matvec_q8(DType::q6_k, tensor.data(), rows, columns, input, cpu::Q8Reduction::packed));
            elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            require(std::memcmp(values.data(), expected.data(), rows * sizeof(float)) == 0,
                    ErrorCode::numerical,
                    "head complete vocabulary differs");
        }
        require(std::filesystem::create_directory(output), ErrorCode::io, "head cannot create output");
        std::ofstream file(output / "logits.f32", std::ios::binary);
        file.exceptions(std::ios::badbit | std::ios::failbit);
        file.write(reinterpret_cast<const char*>(values.data()),
                   static_cast<std::streamsize>(values.size() * sizeof(float)));
        file.close();
        const auto report =
            std::format("{{\"rows\":248320,\"columns\":2048,\"dtype\":\"q6_k\",\"reduction\":\"packed\","
                        "\"weight_bytes\":{},\"complete_vocabulary_byte_exact\":true,\"iterations\":4,"
                        "\"seconds\":[{},{},{},{}],\"controlled_performance_measurement\":false,\"whole_model_"
                        "acceptance\":false}}\n",
                        tensor.bytes,
                        seconds[0],
                        seconds[1],
                        seconds[2],
                        seconds[3]);
        std::ofstream manifest(output / "manifest.pending");
        manifest.exceptions(std::ios::badbit | std::ios::failbit);
        manifest.write(report.data(), static_cast<std::streamsize>(report.size()));
        manifest.close();
        std::filesystem::rename(output / "manifest.pending", output / "manifest.json");
        std::print("{}", report);
        require(std::fflush(stdout) == 0, ErrorCode::io, "head diagnostic flush failed");
        return 0;
    }
    catch (const std::exception& error) {
        std::println(stderr, "{}", error.what());
        return 1;
    }
}
