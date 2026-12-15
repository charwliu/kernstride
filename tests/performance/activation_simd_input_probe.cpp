/** @file
 * @brief SIMD量化在真实RMS输入投影分组调用点的完整输出回归，覆盖旧几何仅处理前两块的缺陷。
 */
#include <filesystem>
#include "../metal/qwen_moe_fixture.hpp"
#include "kernstride/json.hpp"
#include "generation_output.hpp"

namespace {
namespace fs = std::filesystem; ///< 只写新回归目录。
using V = json::Value;          ///< 组件成功清单。
/** @brief 排他保存完整F32。 @param path 新文件。 @param values 拥有型输出。 */
void save(const fs::path& path, std::span<const float> values) {
    auto file = cli_output::new_file(path);
    file.write(reinterpret_cast<const char*>(values.data()), std::streamsize(values.size_bytes()));
    file.close();
}
/** @brief 至少三个块且所有块参与归一化和投影，两个执行配置各自对完整CPU结果。
 * @param library 新库。 @param root 独占目录。 @param type Q8_0/Q4_K/Q5_K/Q6_K。
 * @param blocks 激活块数。 @param seed 可重复权重种子。 */
void run(const fs::path& library, const fs::path& root, DType type, uint32_t blocks, uint32_t& seed) {
    const uint32_t columns = blocks * (type == DType::q8_0 ? 32 : 256);
    const auto weight = raw(type, 7, columns, seed);
    std::vector<float> input(columns), gain(columns);
    for (uint32_t i = 0; i < columns; ++i) {
        input[i] = float(int((i * 29 + 7) % 37) - 18) / 64;
        gain[i] = 1 + float(i % 11) / 128;
    }
    const auto normalized = take(cpu::rms_norm(input, gain, 1e-6f, cpu::Gain::ordinary, cpu::RmsReduction::f64_sum));
    const auto expected =
        take(cpu::matvec_q8(type, weight.bytes, weight.rows, weight.columns, normalized, cpu::Q8Reduction::packed));
    const auto label = std::format("type{}-blocks{}", uint32_t(type), blocks);
    const auto dir = root / label;
    cli_output::reserve_directory(dir);
    auto raw_file = cli_output::new_file(dir / "weights.bin");
    raw_file.write(reinterpret_cast<const char*>(weight.bytes.data()), std::streamsize(weight.bytes.size()));
    raw_file.close();
    save(dir / "input.f32", input);
    save(dir / "gain.f32", gain);
    save(dir / "CPU-normalized.f32", normalized);
    save(dir / "CPU-projection.f32", expected);
    for (bool simd : {false, true}) {
        auto device = take(gpu::MetalMatvec::create(library, uint64_t{128} << 20));
        check(!device.activation_simd_enabled(), "Default activation mode unexpectedly enabled");
        if (simd) {
            auto enabled = device.enable_activation_simd();
            check(bool(enabled), enabled ? "" : enabled.error().message);
        }
        check(device.activation_simd_enabled() == simd, "Actual SIMD activation mode");
        auto x = take(device.upload_vector(input)), g = take(device.upload_vector(gain));
        auto matrix = take(device.upload(type, weight.bytes, weight.rows, weight.columns));
        const std::array<const gpu::MetalMatrix*, 1> matrices{&matrix};
        auto output = take(device.rms_project_packed_group_certified(x, g, matrices, 1e-6f));
        check(!device.failed() && output.projections.size() == 1, "Healthy complete input projection group");
        auto n = take(device.download(output.normalized)), y = take(device.download(output.projections.front()));
        exact(n, normalized, "Full grouped normalization equals original CPU");
        exact(y, expected, "All blocks participate in input projection");
        const auto mode = simd ? "simd" : "baseline";
        save(dir / std::format("{}-normalized.f32", mode), n);
        save(dir / std::format("{}-projection.f32", mode), y);
    }
}
} // namespace
/** @brief 无模型输入投影回归。 @param argc 参数数。 @param argv LIB NEW_ROOT或--help。
 * @return 全部真实API及完整比较通过时0。 */
int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--help") {
            std::println("LIB NEW_ROOT: full public input projection results for4 formats x3 block counts; no "
                         "model/performance acceptance");
            return 0;
        }
        check(argc == 3, "Expected LIB NEW_ROOT");
        test::gpu_runtime_identity(KS_EXPECTED_LLVM_ROOT);
        const fs::path root = fs::absolute(argv[2]);
        cli_output::reserve_directory(root);
        uint32_t seed = 0x51a734c9;
        for (auto type : {DType::q8_0, DType::q4_k, DType::q5_k, DType::q6_k}) {
            for (uint32_t blocks : {3u, 64u, 65u}) {
                run(argv[1], root, type, blocks, seed);
            }
        }
        const auto text = json::dump(V(V::Object{{"schema", V("activation-simd-input-integration-v1")},
                                                 {"cases", json::number(uint64_t(12))},
                                                 {"complete", V(true)},
                                                 {"full_CPU_bitwise_comparison", V(true)},
                                                 {"performance_acceptance", V(false)}})) +
                          "\n";
        auto file = cli_output::new_file(root / "manifest.json");
        file.write(text.data(), std::streamsize(text.size()));
        file.close();
        std::println("PASS12 input-projection integration cases; all complete words checked");
        return 0;
    }
    catch (const std::exception& error) {
        std::println(stderr, "Activation input integration: {}", error.what());
        return 1;
    }
}
