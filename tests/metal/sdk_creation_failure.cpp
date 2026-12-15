/** @file
 * @brief 真实SDK拒绝库加载后保留结构化错误，并验证既有与新建执行器仍可使用。
 */
#include <array>
#include <bit>
#include <cstdio>
#include <filesystem>
#include <format>
#include <print>
#include "../runtime_provider.hpp"
#include "kernstride/metal_matvec.hpp"
#include "generation_output.hpp"

namespace {
using namespace engine;
namespace fs = std::filesystem;
constexpr uint64_t budget = 1ULL << 30; ///< 不加载模型的有界执行器预算。

/** @brief 解包实际公共接口；失败时保留原始错误。
 * @tparam T 成功类型。 @param result 实际返回值。 @return 成功对象。
 */
template <class T>
T take(Result<T> result) {
    if (!result) {
        fail_owned(std::move(result).error());
    }
    return std::move(*result);
}

/** @brief 检查已存在执行器在其他创建失败前后都能完成真实GPU运算。
 * @param device 同一健康执行器。
 */
void check_healthy(gpu::MetalMatvec& device) {
    constexpr std::array input{1.0f, -2.0f, 0.0f, -0.0f};
    auto vector = take(device.upload_vector(input));
    auto rounded = take(device.cast(vector, tensor::FloatCast::bf16_rounded_f32));
    const auto output = take(device.download(rounded));
    require(output.size() == input.size() && !device.failed(), ErrorCode::numerical, "Healthy executor size/state");
    for (size_t i = 0; i < input.size(); ++i) {
        require(std::bit_cast<uint32_t>(output[i]) == std::bit_cast<uint32_t>(input[i]),
                ErrorCode::numerical,
                "Healthy executor changed exact BF16 input");
    }
    std::println("PASS healthy GPU roundtrip words=4");
}

/** @brief 库错误必须由公共Result返回，不能抛出、终止或以unsupported吞掉。
 * @param path 非法库文件路径。 @param label 独立夹具名称。 @param expected_code 固定SDK错误码。
 */
void rejected_library(const fs::path& path, std::string_view label, int expected_code) {
    const auto result = gpu::MetalMatvec::create(path, budget);
    require(!result && result.error().code == ErrorCode::io, ErrorCode::numerical, "SDK library error classification");
    const auto& message = result.error().message;
    const auto prefix = std::format("Metal library load: domain=MTLLibraryErrorDomain code={}; ", expected_code);
    require(message.starts_with(prefix) && message.size() > prefix.size(),
            ErrorCode::numerical,
            "SDK library error lost operation/domain/code/description");
    std::println("PASS rejection={} code=io message={}", label, message);
}
} // namespace

/** @brief 显式运行，不进入默认CTest；输出目录必须不存在，库和模型输入均不修改。
 * @param argc 应为3。 @param argv 程序、正常MSL4库、新输出目录。
 * @return 所有真实SDK拒绝及GPU恢复检查通过为0，否则1。
 */
int main(int argc, char** argv) {
    try {
        require(argc == 3, ErrorCode::invalid_argument, "usage: SDK_CREATION_FAILURE LIB NEW_OUTPUT");
        test::verify_runtime_providers(KS_EXPECTED_LLVM_ROOT, stderr, "runtime ");
        const fs::path output(argv[2]);
        cli_output::reserve_directory(output);
        {
            auto file = cli_output::new_file(output / "invalid.metallib");
            file.write("not a metal library", 19);
            file.close();
        }
        {
            auto file = cli_output::new_file(output / "empty.metallib");
            file.close();
        }
        auto existing = take(gpu::MetalMatvec::create(argv[1], budget));
        check_healthy(existing);
        for (unsigned round = 0; round < 2; ++round) {
            rejected_library(output / "invalid.metallib", "invalid", 1);
            rejected_library(output / "empty.metallib", "empty", 1);
            rejected_library(output / "missing.metallib", "missing", 6);
            check_healthy(existing);
            auto rebuilt = take(gpu::MetalMatvec::create(argv[1], budget));
            check_healthy(rebuilt);
        }
        std::println("PASS SDK creation failures=6 existing_checks=3 new_checks=2");
        require(std::fflush(stdout) == 0 && std::fflush(stderr) == 0, ErrorCode::io, "Probe output flush");
        return 0;
    }
    catch (const std::exception& error) {
        std::println(stderr, "SDK creation failure test: {}", error.what());
        return 1;
    }
}
