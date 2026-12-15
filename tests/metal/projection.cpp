/** @file
 * @brief Metal 投影与常驻缓存的身份和恢复。 */
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <dlfcn.h>
#include <format>
#include <fstream>
#include <limits>
#include <mach-o/dyld.h>
#include <print>
#include <system_error>
#include <unistd.h>
#include "../runtime_provider.hpp"
#include "kernstride/metal_projection.hpp"

namespace {
using namespace engine;
using gpu::MetalProjectionBackend;
/** @brief 测试断言。 @param ok 条件。 @param message 失败原因。 */
void check(bool ok, std::string_view message) {
    require(ok, ErrorCode::numerical, message);
}
/** @brief 提取成功值。 @tparam T 类型。 @param result 结果。 @return 值。 */
template <class T>
T take(Result<T> result) {
    if (!result) {
        fail(result.error().code, result.error().message);
    }
    return std::move(*result);
}
/** @brief 保存完整二进制数组。 @param path 文件。 @param values F32数组。 */
void save(const std::filesystem::path& path, std::span<const float> values) {
    std::ofstream file(path, std::ios::binary);
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file.write(reinterpret_cast<const char*>(values.data()), static_cast<std::streamsize>(values.size_bytes()));
    file.close();
}
/** @brief 严格比较F32位模式。 @param x 结果。 @param y 参考。 @param label 阶段标识。 */
void exact(std::span<const float> x, std::span<const float> y, std::string_view label) {
    check(x.size() == y.size(), "Metal projection comparison shape");
    for (size_t i = 0; i < x.size(); ++i) {
        if (std::bit_cast<uint32_t>(x[i]) != std::bit_cast<uint32_t>(y[i])) {
            fail(ErrorCode::numerical,
                 std::format("{} index{} {:08x}/{:08x}",
                             label,
                             i,
                             std::bit_cast<uint32_t>(x[i]),
                             std::bit_cast<uint32_t>(y[i])));
        }
    }
}
/** @brief 仅清理本进程创建的临时目录。 */
struct Scratch {
    std::filesystem::path path; ///< 独占临时目录。
    /** @brief 创建未占用的目录，拒绝同名路径。 */
    Scratch() : path(std::filesystem::temp_directory_path() / std::format("muser-metal-projection-{}", getpid())) {
        check(std::filesystem::create_directory(path), "temporary directory already exists");
    }
    /** @brief 尽力清理；不抛异常。 */
    ~Scratch() {
        std::error_code error;
        std::filesystem::remove_all(path, error);
    }
};
/** @brief 验证同名权重身份、健康缓存和真实GPU数值错误后恢复。 @param library 离线库。 */
void cache_contract(const std::filesystem::path& library) {
    Scratch scratch;
    const auto values = std::array{1.f, 2.f, 3.f, 4.f};
    save(scratch.path / "weights.f32", values);
    auto owner = take(MappedFile::open(scratch.path / "weights.f32"));
    Tensor tensor{"weight", DType::f32, {2, 2}, 0, sizeof(values), owner};
    const auto local_library = scratch.path / "projection.metallib";
    std::filesystem::copy_file(library, local_library);
    auto backend = take(MetalProjectionBackend::create(local_library, 4096));
    const std::array input{2.f, 1.f}, expected{4.f, 10.f};
    constexpr auto reduction = cpu::DotReduction::arm_matrix_fma64;
    auto quantized = tensor;
    quantized.dtype = DType::q4_k;
    const auto unsupported = backend->project(quantized, input, reduction);
    check(!unsupported && unsupported.error().code == ErrorCode::unsupported && backend->cached_matrices() == 0 &&
              backend->resident_bytes() == 0 && !backend->failed(),
          "floating-only adapter accepted or uploaded quantized weight");
    check(!backend->project(tensor, input, cpu::DotReduction::arm_fma16) && backend->cached_matrices() == 0,
          "unsupported reduction uploaded weights");
    exact(take(backend->project(tensor, input, reduction)), expected, "cached first projection");
    check(backend->resident_bytes() == 16 && backend->cached_matrices() == 1, "cache upload accounting");
    check(bool(backend->reset()) && backend->resident_bytes() == 16 && backend->cached_matrices() == 1,
          "healthy reset discarded immutable weights");
    auto other = tensor;
    other.owner = take(MappedFile::open(scratch.path / "weights.f32"));
    check(!backend->project(other, input, reduction), "same name with different map identity reused old weights");
    other = tensor;
    other.shape = {1, 4};
    check(!backend->project(other, std::array{1.f, 1.f, 1.f, 1.f}, reduction), "same name changed shape");
    other = tensor;
    other.offset = 4;
    check(!backend->project(other, input, reduction), "same name changed offset");
    other = tensor;
    other.dtype = DType::bf16;
    check(!backend->project(other, input, reduction), "same name changed format");
    other = tensor;
    other.bytes = 8;
    check(!backend->project(other, input, reduction), "same name changed byte count");
    check(!backend->failed() && backend->resident_bytes() == 16, "identity rejection damaged healthy cache");
    exact(take(backend->project(tensor, input, reduction)), expected, "cache preserved after rejects");
    const std::array overflow{std::numeric_limits<float>::max(), std::numeric_limits<float>::max()};
    check(!backend->project(tensor, overflow, reduction) && backend->failed(), "GPU overflow did not fail backend");
    check(!backend->project(tensor, input, reduction), "failed backend executed again");
    std::filesystem::remove(local_library);
    check(!backend->reset() && backend->failed() && backend->cached_matrices() == 1,
          "failed rebuild lost old failed context");
    std::filesystem::copy_file(library, local_library);
    check(bool(backend->reset()) && !backend->failed() && backend->resident_bytes() == 0 &&
              backend->cached_matrices() == 0,
          "rebuild did not clear failed weights");
    exact(take(backend->project(tensor, input, reduction)), expected, "GPU recovered projection");
    std::println(
        "PASS Metal projection cache identity / healthy reset / failed rebuild / actual GPU overflow recovery");
}
#ifdef ENGINE_METAL_RMS_PROJECTION_TEST
/** @brief 一维增益缓存、跨算子名称拒绝、数值隔离及联合恢复。 @param library 离线库。 */
void rms_cache_contract(const std::filesystem::path& library) {
    Scratch scratch;
    const std::array values{1.f, 2.f, 3.f, 4.f};
    save(scratch.path / "weights.f32", values);
    auto owner = take(MappedFile::open(scratch.path / "weights.f32"));
    Tensor tensor{"norm", DType::f32, {4}, 0, sizeof(values), owner};
    auto path = scratch.path / "rms.metallib";
    std::filesystem::copy_file(library, path);
    auto backend = take(MetalProjectionBackend::create(path, 4096));
    const std::array input{.5f, -1.f, 2.f, 3.f};
    for (auto reduction : {cpu::RmsReduction::f32, cpu::RmsReduction::arm_cascade_f32, cpu::RmsReduction::f64_sum}) {
        for (auto gain : {cpu::Gain::ordinary, cpu::Gain::centered}) {
            exact(take(backend->rms_norm(tensor, input, 1e-6f, gain, reduction)),
                  take(cpu::rms_norm(input, values, 1e-6f, gain, reduction)),
                  "cached RMS");
        }
    }
    check(backend->cached_norms() == 1 && backend->cached_matrices() == 0 && backend->resident_bytes() == 16 &&
              backend->rms_calls() == 6,
          "RMS cache/count/workspace accounting");
    auto other = tensor;
    other.owner = take(MappedFile::open(scratch.path / "weights.f32"));
    check(!backend->rms_norm(other, input, 1e-6f, cpu::Gain::ordinary, cpu::RmsReduction::f32), "RMS map identity");
    other = tensor;
    other.offset = 4;
    check(!backend->rms_norm(other, input, 1e-6f, cpu::Gain::ordinary, cpu::RmsReduction::f32), "RMS offset identity");
    other = tensor;
    other.dtype = DType::bf16;
    check(!backend->rms_norm(other, input, 1e-6f, cpu::Gain::ordinary, cpu::RmsReduction::f32), "RMS type identity");
    other = tensor;
    other.bytes = 8;
    check(!backend->rms_norm(other, input, 1e-6f, cpu::Gain::ordinary, cpu::RmsReduction::f32), "RMS byte identity");
    other = tensor;
    other.shape = {2, 2};
    check(!backend->rms_norm(other, input, 1e-6f, cpu::Gain::ordinary, cpu::RmsReduction::f32), "RMS shape identity");
    Tensor matrix{"projection", DType::f32, {2, 2}, 0, sizeof(values), owner};
    exact(take(backend->project(matrix, std::array{2.f, 1.f}, cpu::DotReduction::arm_matrix_fma64)),
          std::array{4.f, 10.f},
          "joint RMS/projection");
    matrix.name = "norm";
    check(!backend->project(matrix, std::array{2.f, 1.f}, cpu::DotReduction::arm_matrix_fma64),
          "matrix reused RMS name");
    other = tensor;
    other.name = "projection";
    check(!backend->rms_norm(other, input, 1e-6f, cpu::Gain::ordinary, cpu::RmsReduction::f32),
          "RMS reused matrix name");
    check(!backend->rms_norm(tensor, input, 0, cpu::Gain::ordinary, cpu::RmsReduction::f32) &&
              !backend->rms_norm(tensor, input, 1e-6f, cpu::Gain::none, cpu::RmsReduction::f32) &&
              !backend->rms_norm(tensor, input, 1e-6f, cpu::Gain::ordinary, static_cast<cpu::RmsReduction>(99)),
          "invalid RMS policy accepted");
    auto bf16 = tensor;
    bf16.name = "bf16_norm";
    bf16.dtype = DType::bf16;
    bf16.bytes = 8;
    const std::array bf16_weights{0.f, 1.f, 0.f, 2.f};
    exact(take(backend->rms_norm(bf16, input, 1e-6f, cpu::Gain::ordinary, cpu::RmsReduction::f32)),
          take(cpu::rms_norm(input, bf16_weights, 1e-6f, cpu::Gain::ordinary, cpu::RmsReduction::f32)),
          "BF16 RMS gain");
    check(bool(backend->reset()) && backend->cached_norms() == 2 && backend->cached_matrices() == 1 &&
              backend->resident_bytes() == 48 && backend->rms_calls() == 7 && !backend->failed(),
          "healthy joint reset lost cache/counts");
    const std::array overflow{std::numeric_limits<float>::max(), 0.f, 0.f, 0.f};
    auto result = backend->rms_norm(tensor, overflow, 1e-6f, cpu::Gain::ordinary, cpu::RmsReduction::f32);
    check(!result && result.error().code == ErrorCode::numerical && backend->failed() &&
              backend->resident_bytes() == 48 && backend->rms_calls() == 7 &&
              !backend->rms_norm(tensor, input, 1e-6f, cpu::Gain::ordinary, cpu::RmsReduction::f32),
          "submitted RMS failure/count/refund/isolation");
    std::filesystem::remove(path);
    check(!backend->reset() && backend->failed() && backend->cached_norms() == 2, "failed RMS rebuild lost cache");
    std::filesystem::copy_file(library, path);
    check(bool(backend->reset()) && !backend->failed() && backend->resident_bytes() == 0 &&
              backend->cached_norms() == 0 && backend->cached_matrices() == 0 && backend->rms_calls() == 0,
          "joint rebuild did not clear device caches/counts");
    exact(take(backend->rms_norm(tensor, input, 1e-6f, cpu::Gain::ordinary, cpu::RmsReduction::f32)),
          take(cpu::rms_norm(input, values, 1e-6f, cpu::Gain::ordinary, cpu::RmsReduction::f32)),
          "RMS rebuild recovered");
    std::println("PASS Metal RMS mapped cache identity / BF16 gains / joint reset / actual GPU overflow recovery");
}
/** @brief 旧库仅投影仍可用，RMS在模型访问前拒绝。 @param library 当前库。 @param legacy 旧库。 */
void rms_legacy_contract(const std::filesystem::path& library, const std::filesystem::path& legacy) {
    Scratch scratch;
    save(scratch.path / "gain", std::array{1.f});
    auto owner = take(MappedFile::open(scratch.path / "gain"));
    auto old = take(MetalProjectionBackend::create(legacy));
    check(!old->supports_rms(cpu::RmsReduction::arm_cascade_f32), "legacy unexpectedly supports RMS");
    Tensor matrix{"legacy_projection", DType::f32, {1, 1}, 0, 4, owner};
    exact(take(old->project(matrix, std::array{2.f}, cpu::DotReduction::arm_matrix_fma64)),
          std::array{2.f},
          "legacy floating projection remains usable");
    Tensor gain{"norm", DType::f32, {1}, 0, 4, owner};
    auto path = scratch.path / "current.metallib";
    std::filesystem::copy_file(library, path);
    auto backend = take(MetalProjectionBackend::create(path));
    check(
        !backend->rms_norm(
            gain, std::array{std::numeric_limits<float>::max()}, 1e-6f, cpu::Gain::ordinary, cpu::RmsReduction::f32) &&
            backend->failed(),
        "RMS overflow did not fail");
    std::filesystem::copy_file(legacy, path, std::filesystem::copy_options::overwrite_existing);
    check(!backend->reset() && backend->failed() && backend->cached_norms() == 1,
          "RMS recovery silently accepted missing ABI");
    std::filesystem::copy_file(library, path, std::filesystem::copy_options::overwrite_existing);
    check(bool(backend->reset()) && !backend->failed(), "RMS ABI recovery failed");
    std::println("PASS legacy projection library RMS preflight refusal and recovery capability guard");
}
#endif
#ifdef ENGINE_METAL_RESIDENT_GRAPH_TEST
/** @brief 真实设备句柄、缓存、正零、代际、错误隔离和库恢复。 @param library 离线库。 */
void resident_cache_contract(const std::filesystem::path& library) {
    Scratch scratch;
    const auto local = scratch.path / "resident.metallib";
    std::filesystem::copy_file(library, local);
    const std::array<float, 6> weights{2, 0, 0, 3, 1, 2};
    save(scratch.path / "resident.f32", weights);
    auto owner = take(MappedFile::open(scratch.path / "resident.f32"));
    Tensor matrix{"resident_matrix", DType::f32, {2, 2}, 0, 16, owner};
    Tensor norm{"resident_norm", DType::f32, {2}, 16, 8, owner};
    auto backend = take(MetalProjectionBackend::create(local, 4096));
    check(backend->supports_resident(), "resident capability missing");
    const std::array input{1.f, 2.f};
    auto x = take(backend->upload_resident(input));
#ifdef ENGINE_METAL_RESIDENT_ROPE_TEST
    check(backend->supports_rope(), "resident RoPE capability missing");
    auto phase_table = take(backend->upload_resident(std::array{1.f, 0.f}));
    auto rotated = take(backend->rope_resident(*x, *phase_table, 2, 2, 0));
    exact(take(backend->download_resident(*rotated)), input, "resident RoPE adapter bits");
#endif
    auto z = take(backend->zeros_resident(2));
    exact(take(backend->download_resident(*z)), std::array{0.f, 0.f}, "all positive-zero GPU initialization");
    check(!backend->zeros_resident(0) && !backend->zeros_resident(uint64_t{UINT32_MAX} + 1) && !backend->failed(),
          "invalid resident zero count changed context");
    auto p = take(backend->project_resident(matrix, *x, cpu::DotReduction::arm_matrix_fma64));
    auto n = take(backend->rms_resident(norm, *p, 1e-6f, cpu::Gain::ordinary, cpu::RmsReduction::arm_cascade_f32));
    auto sum = take(backend->binary_resident(*n, *x, ResidentBinaryOperation::add));
    auto scaled = take(backend->scale_resident(*sum, .25f));
    auto product = take(backend->binary_resident(*scaled, *x, ResidentBinaryOperation::multiply));
    auto expected = take(cpu::rms_norm(
        std::array{2.f, 6.f}, std::array{1.f, 2.f}, 1e-6f, cpu::Gain::ordinary, cpu::RmsReduction::arm_cascade_f32));
    for (size_t i = 0; i < 2; ++i) {
        expected[i] += input[i];
        expected[i] *= .25f;
        expected[i] *= input[i];
    }
    exact(take(backend->download_resident(*product)), expected, "resident adapter complete chain");
    auto foreign_backend = take(MetalProjectionBackend::create(library));
    auto foreign = take(foreign_backend->upload_resident(input));
    const auto counts = backend->resident_counters();
    const auto bytes = backend->resident_bytes();
    check(!backend->download_resident(*foreign) &&
              !backend->binary_resident(*x, *foreign, ResidentBinaryOperation::add) &&
              !backend->binary_resident(*x, *x, static_cast<ResidentBinaryOperation>(99)) &&
              !backend->scale_resident(*x, INFINITY) && !backend->failed() && backend->resident_counters() == counts &&
              backend->resident_bytes() == bytes,
          "resident preflight ownership/count/accounting changed");
#ifdef ENGINE_METAL_RESIDENT_ROPE_TEST
    check(!backend->rope_resident(*x, *foreign, 2, 2, 0) && !backend->failed() &&
              backend->resident_counters() == counts && backend->resident_bytes() == bytes,
          "resident RoPE foreign table changed counters/accounting");
#endif
    auto wrong = matrix;
    wrong.offset = 8;
    check(!backend->project_resident(wrong, *x, cpu::DotReduction::arm_matrix_fma64) && backend->cached_matrices() == 1,
          "resident same-name source identity mismatch accepted");
    auto collision = norm;
    collision.name = matrix.name;
    check(!backend->rms_resident(collision, *x, 1e-6f, cpu::Gain::ordinary, cpu::RmsReduction::arm_cascade_f32),
          "resident matrix/gain name collision accepted");
    check(bool(backend->reset()) && backend->cached_matrices() == 1 && backend->cached_norms() == 1 &&
              backend->resident_bytes() == bytes &&
              backend->resident_counters() == MetalProjectionBackend::ResidentCounters{} &&
              !backend->download_resident(*x) && !backend->failed(),
          "resident healthy reset generation/cache contract");
#ifdef ENGINE_METAL_RESIDENT_ROPE_TEST
    auto maximum = take(
        backend->upload_resident(std::array{std::numeric_limits<float>::max(), std::numeric_limits<float>::max()}));
    auto overflow_table = take(backend->upload_resident(std::array{1.f, 1.f}));
    check(!backend->rope_resident(*maximum, *phase_table, 2, 2, 0) && !backend->failed(),
          "resident RoPE accepted old-generation table");
    const auto before_failure = backend->resident_bytes();
    check(!backend->rope_resident(*maximum, *overflow_table, 2, 2, 0) && backend->failed() &&
              backend->resident_bytes() == before_failure && !backend->download_resident(*maximum),
          "resident RoPE submitted failure did not isolate or release output");
#else
    auto maximum = take(backend->upload_resident(std::array{std::numeric_limits<float>::max()}));
    const auto before_failure = backend->resident_bytes();
    check(!backend->scale_resident(*maximum, 2.f) && backend->failed() && backend->resident_bytes() == before_failure &&
              !backend->download_resident(*maximum),
          "resident submitted failure did not isolate or release output");
#endif
    {
        std::ofstream damaged(local, std::ios::binary | std::ios::trunc);
        damaged << 'x';
    }
    check(!backend->reset() && backend->failed() && backend->resident_bytes() == before_failure &&
              backend->cached_matrices() == 1 && backend->cached_norms() == 1,
          "resident library change lost failed state/cache");
    std::filesystem::copy_file(library, local, std::filesystem::copy_options::overwrite_existing);
    check(bool(backend->reset()) && !backend->failed() && backend->cached_matrices() == 0 &&
              backend->cached_norms() == 0 && backend->resident_bytes() == 0 && !backend->download_resident(*maximum),
          "resident recovery accepted stale context");
    auto fresh = take(backend->upload_resident(input));
    auto replay = take(backend->project_resident(matrix, *fresh, cpu::DotReduction::arm_matrix_fma64));
    exact(take(backend->download_resident(*replay)), std::array{2.f, 6.f}, "resident recovered project");
#ifdef ENGINE_METAL_RESIDENT_ROPE_TEST
    auto fresh_table = take(backend->upload_resident(std::array{1.f, 0.f}));
    auto fresh_rope = take(backend->rope_resident(*fresh, *fresh_table, 2, 2, 0));
    exact(take(backend->download_resident(*fresh_rope)), input, "resident recovered RoPE");
    std::println("PASS resident RoPE adapter /foreign table /reset epoch /actual overflow /content guard /recovery");
#endif
    std::println("PASS resident adapter source identity /positive zero /foreign /healthy reset epoch /GPU failure "
                 "/content guard /recovery");
}
/** @brief 实际旧库拒绝新图，拒绝发生在模型访问之前。 @param library 无pointwise的真实旧库。 */
void resident_legacy_contract(const std::filesystem::path& library) {
    auto backend = take(MetalProjectionBackend::create(library));
#ifdef ENGINE_METAL_RESIDENT_EMBEDDING_TEST
    check(backend->supports_rope() && !backend->supports_embedding() && !backend->failed(),
          "expected old RoPE library without embedding");
    std::println("PASS resident embedding legacy capability refused before model access");
#elif defined(ENGINE_METAL_RESIDENT_ROPE_TEST)
    check(backend->supports_resident() && !backend->supports_rope() && !backend->failed(),
          "expected old resident library without RoPE");
    std::println("PASS resident RoPE legacy capability refused before model access");
#else
    check(!backend->supports_resident() && !backend->upload_resident(std::array{1.f}) && !backend->failed(),
          "old library accepted resident graph or changed health");
    std::println("PASS resident graph legacy capability refused before model access");
#endif
}
#endif
#ifdef ENGINE_METAL_RESIDENT_EMBEDDING_TEST
/** @brief 嵌入与投影共用完整身份缓存，检查健康代际、拒绝和真实设备失败恢复。 @param library 新库。 */
void embedding_cache_contract(const std::filesystem::path& library) {
    Scratch scratch;
    const auto local = scratch.path / "embedding.metallib";
    std::filesystem::copy_file(library, local);
    const std::array<float, 4> weights{1, 2, 3, 4};
    save(scratch.path / "embedding.f32", weights);
    auto owner = take(MappedFile::open(scratch.path / "embedding.f32"));
    Tensor matrix{"embedding_shared_matrix", DType::f32, {2, 2}, 0, 16, owner};
    auto backend = take(MetalProjectionBackend::create(local));
    check(backend->supports_embedding(), "embedding adapter capability missing");
    auto first = take(backend->embedding_resident(matrix, 1));
    exact(take(backend->download_resident(*first)), std::array{3.f, 4.f}, "embedding adapter row");
    auto projected = take(backend->project_resident(matrix, *first, cpu::DotReduction::arm_matrix_fma64));
    exact(take(backend->download_resident(*projected)), std::array{11.f, 25.f}, "embedding/project shared cache");
    check(backend->cached_matrices() == 1 && backend->resident_bytes() == 32 &&
              backend->resident_counters().embeddings == 1,
          "embedding duplicated matrix or counters");
    const auto counts = backend->resident_counters();
    const auto bytes = backend->resident_bytes();
    auto wrong = matrix;
    wrong.shape = {4};
    check(!backend->embedding_resident(matrix, 2) && !backend->embedding_resident(matrix, UINT64_MAX) &&
              !backend->embedding_resident(wrong, 0),
          "embedding invalid shape/row accepted");
    wrong = matrix;
    wrong.offset = 4;
    check(!backend->embedding_resident(wrong, 0) && !backend->failed() && backend->resident_bytes() == bytes &&
              backend->resident_counters() == counts && backend->cached_matrices() == 1,
          "embedding same-name identity refusal changed cache/counts");
    check(bool(backend->reset()) && backend->resident_bytes() == bytes && backend->cached_matrices() == 1 &&
              backend->resident_counters() == MetalProjectionBackend::ResidentCounters{} &&
              !backend->download_resident(*first),
          "embedding healthy reset generation/cache");
    auto again = take(backend->embedding_resident(matrix, 0));
    exact(take(backend->download_resident(*again)), std::array{1.f, 2.f}, "embedding after reset");
    auto huge = take(backend->upload_resident(std::array{std::numeric_limits<float>::max()}));
    const auto before_failure = backend->resident_bytes();
    const auto before_counts = backend->resident_counters();
    check(!backend->scale_resident(*huge, 2) && backend->failed() && !backend->embedding_resident(matrix, 0) &&
              backend->resident_bytes() == before_failure && backend->resident_counters() == before_counts,
          "embedding executed in failed context or charged failed output");
    std::filesystem::copy_file(library, local, std::filesystem::copy_options::overwrite_existing);
    {
        std::ofstream altered(local, std::ios::binary | std::ios::app);
        altered.put('\0');
    }
    check(!backend->reset() && backend->failed() && backend->cached_matrices() == 1 &&
              backend->resident_bytes() == before_failure,
          "embedding recovery lost content guard/cache");
    std::filesystem::copy_file(library, local, std::filesystem::copy_options::overwrite_existing);
    check(bool(backend->reset()) && !backend->failed() && backend->cached_matrices() == 0 &&
              backend->resident_bytes() == 0 && !backend->download_resident(*again),
          "embedding recovery stale context");
    auto fresh = take(backend->embedding_resident(matrix, 1));
    exact(take(backend->download_resident(*fresh)), std::array{3.f, 4.f}, "embedding full recovery");
    std::println("PASS resident embedding adapter /shared projection cache /identity /epoch /GPU failure /content "
                 "guard /recovery");
}
#endif
/** @brief 记录验证进程使用的运行库及已加载映像。 */
void runtime_identity() {
    engine::test::verify_runtime_providers(KS_EXPECTED_LLVM_ROOT, stdout, "runtime ");
    for (uint32_t i = 0; i < _dyld_image_count(); ++i) {
        if (const char* path = _dyld_get_image_name(i)) {
            std::println("image={}", path);
        }
    }
}
} // namespace
/** @brief 执行常驻缓存合同。 @param argc 数量。 @param argv LIBRARY [--legacy LIBRARY | --resident-legacy LIBRARY]。 @return 成功零。 */
int main(int argc, char** argv) {
    try {
        check(argc == 2 || argc == 4, "Expected LIBRARY [--legacy LIBRARY | --resident-legacy LIBRARY]");
        cache_contract(argv[1]);
#ifdef ENGINE_METAL_RESIDENT_GRAPH_TEST
        resident_cache_contract(argv[1]);
#ifdef ENGINE_METAL_RESIDENT_EMBEDDING_TEST
        embedding_cache_contract(argv[1]);
#endif
        if (argc == 4 && std::string_view(argv[2]) == "--resident-legacy") {
            resident_legacy_contract(argv[3]);
            runtime_identity();
            return 0;
        }
#endif
#ifdef ENGINE_METAL_RMS_PROJECTION_TEST
        rms_cache_contract(argv[1]);
        if (argc == 4 && std::string_view(argv[2]) == "--legacy") {
            rms_legacy_contract(argv[1], argv[3]);
            runtime_identity();
            return 0;
        }
#endif

        check(argc == 2, "Unknown legacy projection test option");
        runtime_identity();
        return 0;
    }
    catch (const std::exception& error) {
        std::println(stderr, "{}", error.what());
        return 1;
    }
}
