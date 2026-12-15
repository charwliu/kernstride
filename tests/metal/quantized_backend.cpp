/** @file
 * @brief 量化权重切片缓存的身份/恢复回归。
 */
#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <format>
#include <fstream>
#include <limits>
#include <print>
#include <unistd.h>
#include <utility>
#include "../../src/metal/library_identity_internal.hpp"
#include "kernstride/metal_quantized_projection.hpp"
#include "runtime.hpp"

namespace {
using namespace engine;
using gpu::MetalQuantizedProjectionBackend;
#if defined(KS_TEST_GPU_ACTIVATION)
constexpr auto activation_source = gpu::MetalActivationSource::gpu_ieee_bits; ///< 显式GPU整模型配置。
#else
constexpr auto activation_source = gpu::MetalActivationSource::cpu_reference; ///< 原有CPU临时量化配置。
#endif
/** @brief 提取成功值。 @tparam T 类型。 @param value 结果。 @return 值。 */
template <class T>
T take(Result<T> value) {
    if (!value) {
        fail(value.error().code, value.error().message);
    }
    return std::move(*value);
}
/** @brief 私有测试目录，离开作用域仅删除本次创建的文件。 */
struct Scratch {
    std::filesystem::path path; ///< 唯一目录。
    /** @brief 原子创建私有目录。 */
    Scratch() :
        path(std::filesystem::temp_directory_path() /
             std::format("qwen-metal-cache-{}-{}", getpid(),
                         std::chrono::steady_clock::now().time_since_epoch().count())) {
        require(std::filesystem::create_directory(path), ErrorCode::io, "cache scratch create");
    }
    /** @brief 非抛出地删除私有目录。 */
    ~Scratch() {
        std::error_code error;
        std::filesystem::remove_all(path, error);
    }
};
/** @brief 写完整字节文件。 @param path 路径。 @param bytes 字节。 */
void save(const std::filesystem::path& path, std::span<const std::byte> bytes) {
    std::ofstream file(path, std::ios::binary);
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    file.close();
}
/** @brief 比较F32字节。 @param a 实际。 @param b 参考。 */
void exact(std::span<const float> a, std::span<const float> b) {
    require(a.size() == b.size() && std::ranges::equal(std::as_bytes(a), std::as_bytes(b)),
            ErrorCode::numerical,
            "Qwen GPU complete F32 bytes differ");
}
/** @brief 以Python独立摘要核验SDK全文件读取，覆盖1MiB边界与多块尾部。 */
void identity_contract() {
    Scratch scratch;
    constexpr std::array cases{
        std::pair<size_t, std::string_view>{1, "6e340b9cffb37a989ca544e6bb780a2c78901d3fb33738768511a30617afa01d"},
        std::pair<size_t, std::string_view>{1048575,
                                            "fb612bf23157f67eed97e1d0e0f0ee2dbe41f7423167c62b958b52c3534b28e7"},
        std::pair<size_t, std::string_view>{1048576,
                                            "16ec644ec0fa38b738e4dfc3bade7c04ea5fd5994e7bd68b8fdeec166ce1dd6f"},
        std::pair<size_t, std::string_view>{1048577,
                                            "2d64d81e0dcc1ac55152a1b3523bfa044cc48ddbdbfa8eb30269b8c72b60d7ba"},
        std::pair<size_t, std::string_view>{2097167,
                                            "848c2c1c1d577127fd879f6942a0d3a3f6ef3e50465eea95a2d1aefadd512d0f"}};
    for (const auto& [size, expected] : cases) {
        std::vector<std::byte> bytes(size);
        for (size_t i = 0; i < size; ++i) {
            bytes[i] = std::byte((i * 37 + (i >> 8) * 11) & 255);
        }
        const auto path = scratch.path / "identity";
        save(path, bytes);
        std::string actual;
        for (auto byte : gpu::detail::metal_library_identity(path)) {
            actual += std::format("{:02x}", byte);
        }
        require(actual == expected, ErrorCode::numerical, "SDK full-file SHA-256 differs from Python oracle");
    }
    auto missing = attempt([&] { return gpu::detail::metal_library_identity(scratch.path / "missing"); });
    require(!missing && missing.error().code == ErrorCode::io, ErrorCode::numerical, "SHA missing file accepted");
    save(scratch.path / "empty", {});
    auto empty = attempt([&] { return gpu::detail::metal_library_identity(scratch.path / "empty"); });
    require(!empty, ErrorCode::numerical, "empty shader identity accepted");
    std::println(
        "PASS SDK whole-file SHA256 Python oracle: 1/1048575/1048576/1048577/2097167 bytes; missing/empty refused");
}
/** @brief 验证源映射、库内容、预算和真实提交后恢复。 @param library 离线库。 @param replacement 可选不同有效库。 */
void cache_contract(const std::filesystem::path& library, const std::filesystem::path& replacement = {}) {
    identity_contract();
    Scratch scratch;
    const auto local = scratch.path / "packed.metallib";
    std::filesystem::copy_file(library, local);
    std::vector<std::byte> bytes(68);
    bytes[1] = std::byte{0x3c};
    bytes[2] = std::byte{1};
    bytes[35] = std::byte{0x3c};
    bytes[36] = std::byte{0xff};
    save(scratch.path / "weights", bytes);
    auto owner = take(MappedFile::open(scratch.path / "weights"));
    Tensor tensor{"weight", DType::q8_0, {2, 32}, 0, 68, owner};
    std::array<float, 32> input{};
    input[0] = 127;
    const auto expected = take(cpu::matvec_q8(tensor.dtype, tensor.data(), 2, 32, input, cpu::Q8Reduction::packed));
    const auto invalid =
        MetalQuantizedProjectionBackend::create("missing.metallib", 4096, static_cast<gpu::MetalActivationSource>(99));
    require(!invalid && invalid.error().code == ErrorCode::invalid_argument,
            ErrorCode::numerical,
            "invalid activation source reached library access");
    auto backend = take(MetalQuantizedProjectionBackend::create(local, 4096, activation_source));
    require(backend->activation_source() == activation_source, ErrorCode::numerical, "activation source differs");
    constexpr auto mode = cpu::Q8Reduction::packed;
    require(!backend->supports(DType::f32, mode) && !backend->supports(DType::q8_0, cpu::Q8Reduction::vector_dot),
            ErrorCode::numerical,
            "unsupported math advertised");
    exact(take(backend->project(tensor, input, mode)), expected);
    require(backend->resident_bytes() == 68 && backend->cached_matrices() == 1,
            ErrorCode::numerical,
            "initial cache accounting");
    const auto rejected = backend->project(tensor, std::vector<float>(32, std::numeric_limits<float>::max()), mode);
    require(!rejected && rejected.error().code == ErrorCode::numerical && !backend->failed() &&
                backend->cached_matrices() == 1 && backend->resident_bytes() == 68,
            ErrorCode::numerical,
            "Q8 scale rejection poisoned or changed cached weights");
    exact(take(backend->project(tensor, input, mode)), expected);
    auto other = tensor;
    other.owner = take(MappedFile::open(scratch.path / "weights"));
    require(!backend->project(other, input, mode), ErrorCode::numerical, "same-name foreign map identity accepted");
    other = tensor;
    other.offset = 1;
    require(!backend->project(other, input, mode), ErrorCode::numerical, "same-name offset change accepted");
    other = tensor;
    other.bytes = 34;
    require(!backend->project(other, input, mode), ErrorCode::numerical, "same-name byte count change accepted");
    other = tensor;
    other.dtype = DType::q4_k;
    require(!backend->project(other, input, mode), ErrorCode::numerical, "same-name dtype change accepted");
    other = tensor;
    other.shape = {1, 64};
    require(!backend->project(other, std::vector<float>(64), mode),
            ErrorCode::numerical,
            "same-name shape change accepted");
    other = tensor;
    other.name = "expert=1";
    other.offset = 34;
    other.bytes = 34;
    other.shape = {1, 32};
    exact(take(backend->project(other, input, mode)), std::span(expected).subspan(1));
    require(bool(backend->reset()) && backend->cached_matrices() == 2 && backend->resident_bytes() == 102 &&
                !backend->failed(),
            ErrorCode::numerical,
            "healthy reset discarded cached slices");
    std::vector<std::byte> overflow(210, std::byte{0xff});
    overflow[209] = std::byte{0x7b};
    save(scratch.path / "overflow", overflow);
    Tensor bad{"overflow", DType::q6_k, {1, 256}, 0, 210, take(MappedFile::open(scratch.path / "overflow"))};
    const auto tiny = backend->project(bad, std::vector<float>(256, std::numeric_limits<float>::denorm_min()), mode);
    require(!tiny && tiny.error().code == ErrorCode::numerical && !backend->failed(),
            ErrorCode::numerical,
            "K scale rejection poisoned backend");
    const std::vector<float> maximum(256, std::numeric_limits<float>::max());
    require(!backend->project(bad, maximum, mode) && backend->failed() && !backend->project(tensor, input, mode),
            ErrorCode::numerical,
            "submitted failure did not isolate backend");
    const auto count = backend->cached_matrices();
    const auto charge = backend->resident_bytes();
    const auto original_file = take(MappedFile::open(library));
    const auto original_span = original_file->slice(0, original_file->size());
    std::vector<std::byte> original(original_span.begin(), original_span.end()), changed = original;
    changed.back() ^= std::byte{1};
    save(local, changed);
    auto identity_refused = backend->reset();
    require(!identity_refused && identity_refused.error().code == ErrorCode::invalid_format && backend->failed() &&
                backend->cached_matrices() == count && backend->resident_bytes() == charge &&
                backend->activation_source() == activation_source,
            ErrorCode::numerical,
            "changed shader content lost failed context/cache/configuration");
    save(local, std::span(original).first(original.size() / 2));
    identity_refused = backend->reset();
    require(!identity_refused && identity_refused.error().code == ErrorCode::invalid_format && backend->failed() &&
                backend->cached_matrices() == count && backend->resident_bytes() == charge,
            ErrorCode::numerical,
            "truncated shader recovery lost failed context/cache");
    if (!replacement.empty()) {
        auto valid = take(gpu::MetalMatvec::create(replacement));
        std::println(
            "replacement packed={} gpu_activation={}", valid.has_packed_kernel(), valid.has_gpu_activation_kernel());
        std::filesystem::copy_file(replacement, local, std::filesystem::copy_options::overwrite_existing);
        identity_refused = backend->reset();
        require(!identity_refused && identity_refused.error().code == ErrorCode::invalid_format && backend->failed() &&
                    backend->cached_matrices() == count && backend->resident_bytes() == charge &&
                    backend->activation_source() == activation_source,
                ErrorCode::numerical,
                "different valid library accepted on recovery");
        std::println("PASS valid replacement library refused by content identity before cached Metal capability query");
    }
    std::filesystem::remove(local);
    require(!backend->reset() && backend->failed() && backend->cached_matrices() == count &&
                backend->resident_bytes() == charge,
            ErrorCode::numerical,
            "failed rebuild destroyed old context identity");
    std::filesystem::copy_file(library, local);
    require(bool(backend->reset()) && !backend->failed() && backend->cached_matrices() == 0 &&
                backend->resident_bytes() == 0 && backend->activation_source() == activation_source,
            ErrorCode::numerical,
            "successful rebuild retained stale slices");
    exact(take(backend->project(tensor, input, mode)), expected);
    std::println("PASS quantized library SHA256 mutation/truncation/deletion refusal; cache/config intact; original "
                 "restore exact");
    std::println(
        "PASS Metal quantized source identity / slices / healthy reset / failed rebuild / actual GPU recovery");
}
/** @brief 验证旧浮点库可用，但量化后端在创建时拒绝。 @param library 只有浮点入口的旧库。 */
void legacy(const std::filesystem::path& library) {
    auto executor = take(gpu::MetalMatvec::create(library));
    require(
        !executor.has_packed_kernel(), ErrorCode::numerical, "legacy fixture unexpectedly has quantized entrypoint");
    const auto backend = MetalQuantizedProjectionBackend::create(library);
    require(!backend && backend.error().code == ErrorCode::unsupported,
            ErrorCode::numerical,
            "quantized backend accepted legacy library");
    const std::array<float, 1> w{1}, x{2};
    auto matrix = take(executor.upload(DType::f32, std::as_bytes(std::span(w)), 1, 1));
    exact(take(executor.evaluate(matrix, x)), x);
    std::println("PASS legacy floating library retained; quantized ABI rejected before model access");
}
/** @brief 旧packed库仍支持原配置，新GPU激活配置在模型访问前拒绝。 @param library 只有packed入口的旧库。 */
void legacy_activation(const std::filesystem::path& library) {
    auto executor = take(gpu::MetalMatvec::create(library));
    require(executor.has_packed_kernel() && !executor.has_gpu_activation_kernel(),
            ErrorCode::numerical,
            "expected packed-only library fixture");
    auto old_backend = take(MetalQuantizedProjectionBackend::create(library));
    require(old_backend->activation_source() == gpu::MetalActivationSource::cpu_reference,
            ErrorCode::numerical,
            "historical default activation changed");
    const auto missing =
        MetalQuantizedProjectionBackend::create(library, uint64_t{32} << 30, gpu::MetalActivationSource::gpu_ieee_bits);
    require(!missing && missing.error().code == ErrorCode::unsupported,
            ErrorCode::numerical,
            "GPU activation backend accepted packed-only library");
    const std::array<float, 32> input{};
    const auto activation = executor.quantize_activation_gpu(input, DType::q8_0);
    require(!activation && activation.error().code == ErrorCode::unsupported && !executor.failed(),
            ErrorCode::numerical,
            "missing activation entry did not reject cleanly");
    std::println("PASS packed-only library retained; GPU activation ABI rejected before model access");
}
} // namespace
/** @brief 执行缓存或旧库检查。 @param argc 数量。 @param argv LIBRARY，或LIBRARY --legacy
 * OLD_LIBRARY。 @return 成功零。 */
int main(int argc, char** argv) {
    try {
        require(argc >= 2 && argc <= 4,
                ErrorCode::invalid_argument,
                "Expected LIBRARY or LIBRARY --legacy OLD_LIBRARY");
        if (argc == 4 && std::string_view(argv[2]) == "--legacy") {
            legacy(argv[3]);
        } else if (argc == 4 && std::string_view(argv[2]) == "--old-packed") {
            legacy_activation(argv[3]);
        } else if (argc == 4 && std::string_view(argv[2]) == "--replacement") {
            cache_contract(argv[1], argv[3]);
        } else {
            require(argc == 2, ErrorCode::invalid_argument, "Unexpected backend arguments");
            cache_contract(argv[1]);
        }
        test::gpu_runtime_identity(KS_EXPECTED_LLVM_ROOT);
        return 0;
    }
    catch (const std::exception& error) {
        std::println(stderr, "{}", error.what());
        return 1;
    }
}
