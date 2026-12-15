/** @file
 * @brief 同一生产MXFP8核的实际GPU时间、主机提交时间及完整输出；不运行其他模型图。
 */
#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#include <array>
#include <bit>
#include <chrono>
#include <cstring>
#include <fstream>
#include <print>
#include "../../src/metal/sdk_command_completion.hpp"
#include "../../src/metal/sdk_diagnostics.hpp"
#include "../metal/runtime.hpp"
#include "kernstride/metal_matvec.hpp"
#include "kernstride/model_config.hpp"
#include "generation_output.hpp"
namespace {
using namespace engine;
/** @brief 提取原结果。 @tparam T 类型。 @param r 结果。 @return 移动成功值。 */
template <class T>
T take(Result<T> r) {
    if (!r) {
        fail_owned(std::move(r).error());
    }
    return std::move(*r);
}
/** @brief 与生产ABI逐项相同。 */
struct Params {
    uint32_t rows;          ///< 输出行数。
    uint32_t columns;       ///< 输入列数。
    uint32_t first_row;     ///< 首个权重行。
    uint32_t reserved[5]{}; ///< ABI保留零。
};
} // namespace
/** @brief 运行64次预热及32个样本，减少短核升频噪声。 @param argc 参数数。 @param argv MODEL LIB INPUT_F32 MATRIX_PREFIX
 * NEW_OUTPUT [KERNEL]。
 * @return 只有真实命令完成及原生产API输出逐位一致时0。 */
int main(int argc, char** argv) {
    try {
        require(argc == 6 || argc == 7,
                ErrorCode::invalid_argument,
                "Expected MODEL LIB INPUT_F32 MATRIX_PREFIX NEW_OUTPUT [KERNEL]");
        const std::filesystem::path out = argv[5];
        cli_output::reserve_directory(out);
        test::gpu_runtime_identity(KS_EXPECTED_LLVM_ROOT);
        auto model = take(inspect_model(argv[1]));
        const auto& packed = model.weights.tensors.at(std::string(argv[4]) + ".weight");
        const auto& scales = model.weights.tensors.at(std::string(argv[4]) + ".scales");
        const uint32_t rows = packed.shape[0], columns = packed.shape[1] * 4;
        std::vector<float> input(columns);
        require(std::filesystem::file_size(argv[3]) == input.size() * 4, ErrorCode::invalid_argument, "Input shape");
        std::ifstream in(argv[3], std::ios::binary);
        in.read(reinterpret_cast<char*>(input.data()), input.size() * 4);
        require(bool(in), ErrorCode::io, "Input read");
        auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        auto device = NS::TransferPtr(MTL::CreateSystemDefaultDevice());
        require(bool(device), ErrorCode::unsupported, "No GPU");
        NS::Error* error = nullptr;
        auto library = NS::TransferPtr(device->newLibrary(NS::String::string(argv[2], NS::UTF8StringEncoding), &error));
        require(bool(library), ErrorCode::io, gpu::detail::sdk_error_message(error));
        const char* kernel = argc == 7 ? argv[6] : "engine_mxfp8_simd32_separate_ieee_msl400_v1";
        const bool native = std::string_view(kernel) == "engine_mxfp8_simd32_native4_guarded_msl400_v1";
        auto fn = NS::TransferPtr(library->newFunction(NS::String::string(kernel, NS::UTF8StringEncoding)));
        auto pipeline = NS::TransferPtr(device->newComputePipelineState(fn.get(), &error));
        require(bool(pipeline), ErrorCode::io, gpu::detail::sdk_error_message(error));
        auto queue = NS::TransferPtr(device->newCommandQueue());
        constexpr auto options = MTL::ResourceStorageModeShared | MTL::ResourceHazardTrackingModeTracked;
        auto weights = NS::TransferPtr(device->newBuffer(packed.data().data(), packed.bytes, options));
        auto scale = NS::TransferPtr(device->newBuffer(scales.data().data(), scales.bytes, options));
        auto x = NS::TransferPtr(device->newBuffer(input.data(), input.size() * 4, options));
        auto y = NS::TransferPtr(device->newBuffer(uint64_t(rows) * 4, options));
        auto status = NS::TransferPtr(device->newBuffer(4, options));
        require(queue && weights && scale && x && y && status, ErrorCode::resource_limit, "Profile SDK allocation");
        const Params params{rows, columns, 0, {}};
        json::Value::Array samples;
        constexpr uint32_t warmup = 64, repetitions = 32;
        for (uint32_t i = 0; i < warmup + repetitions; ++i) {
            *static_cast<uint32_t*>(status->contents()) = 0;
            auto start = std::chrono::steady_clock::now();
            auto cmd = NS::RetainPtr(queue->commandBuffer());
            auto* encoder = cmd->computeCommandEncoder();
            require(encoder, ErrorCode::resource_limit, "Profile encoder");
            encoder->setComputePipelineState(pipeline.get());
            std::array buffers{weights.get(), scale.get(), x.get(), y.get(), status.get()};
            for (uint32_t b = 0; b < buffers.size(); ++b) {
                encoder->setBuffer(buffers[b], 0, b);
            }
            encoder->setBytes(&params, sizeof(params), 5);
            encoder->dispatchThreadgroups(MTL::Size(native ? (rows + 3) / 4 : rows, 1, 1), MTL::Size(32, 1, 1));
            encoder->endEncoding();
            cmd->commit();
            cmd->waitUntilCompleted();
            const auto wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            gpu::detail::require_sdk_completed_command(cmd.get(), "profile", gpu::detail::sdk_error_message);
            require(*static_cast<uint32_t*>(status->contents()) == 0, ErrorCode::numerical, "Profile status");
            const double gpu_time = cmd->GPUEndTime() - cmd->GPUStartTime();
            require(gpu_time > 0, ErrorCode::numerical, "No actual GPU timestamps");
            if (i >= warmup) {
                samples.emplace_back(
                    json::Value::Object{{"wall_seconds", json::number(wall)}, {"GPU_seconds", json::number(gpu_time)}});
            }
        }
        // 实际生产接口另外执行一次，完整比对，避免对照错误ABI或无用调度。
        auto executor = take(gpu::MetalMatvec::create(argv[2], uint64_t{4} << 30));
        auto matrix = take(executor.upload_mxfp8(packed.data(), scales.data(), rows, columns));
        auto value = take(executor.upload_vector(input));
        auto output = take(executor.matmul_mxfp8(matrix, value));
        const auto actual = take(executor.download(output));
        require(std::memcmp(actual.data(), y->contents(), actual.size() * 4) == 0,
                ErrorCode::numerical,
                "Production output differs");
        auto raw = cli_output::new_file(out / "output.f32");
        raw.write(reinterpret_cast<const char*>(actual.data()), actual.size() * 4);
        raw.close();
        {
            // 构造必须重放的subnormal；不能发布尝试核的零占位。
            auto control = take(gpu::MetalMatvec::create(argv[2], uint64_t{1} << 20));
            std::array<std::byte, 8 * 256> codes;
            codes.fill(std::byte{56});
            std::array<std::byte, 64> factors;
            factors.fill(std::byte{127});
            auto m = take(control.upload_mxfp8(codes, factors, 8, 256));
            std::array<float, 256> tiny;
            tiny.fill(std::bit_cast<float>(uint32_t{1}));
            auto x_tiny = take(control.upload_vector(tiny));
            auto y_tiny = take(control.matmul_mxfp8(m, x_tiny));
            const auto replayed = take(control.download(y_tiny));
            for (auto v : replayed) {
                require(std::bit_cast<uint32_t>(v) == 256, ErrorCode::numerical, "Subnormal exact replay differs");
            }
            require(!control.failed(), ErrorCode::numerical, "Exact replay isolated healthy context");
            tiny.fill(std::bit_cast<float>(uint32_t{0x7f7fffff}));
            auto x_overflow = take(control.upload_vector(tiny));
            const auto overflow = control.matmul_mxfp8(m, x_overflow);
            require(!overflow && overflow.error().code == ErrorCode::numerical && control.failed(),
                    ErrorCode::numerical,
                    "Overflow replay must preserve numerical failure/isolation");
        }
        json::Value result(json::Value::Object{{"kernel", json::Value(std::string(kernel))},
                                               {"rows", json::number(uint64_t(rows))},
                                               {"columns", json::number(uint64_t(columns))},
                                               {"samples", json::Value(std::move(samples))},
                                               {"warmup", json::number(uint64_t(warmup))},
                                               {"repetitions", json::number(uint64_t(repetitions))},
                                               {"production_API_bitwise_equal", json::Value(true)},
                                               {"subnormal_replay_and_overflow_isolation", json::Value(true)}});
        cli_output::publish_manifest(out, json::dump(result) + "\n");
        std::println("{}", json::dump(result));
        return 0;
    }
    catch (const std::exception& e) {
        std::println(stderr, "{}", e.what());
        return 1;
    }
}
