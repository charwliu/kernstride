/** @file
 * @brief 仅8x256权重的trap、执行器隔离与新上下文探针；独立日志模式不替代状态5合同。
 */
#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <cstdlib>
#include <optional>
#include <print>
#include "command_fault_contract.hpp"
#include "fault_evidence.hpp"
#include "kernstride/comparison_fixture.hpp"
#include "kernstride/mapped_file.hpp"
#include "kernstride/metal_matvec.hpp"
#include "runtime.hpp"

namespace {
using namespace engine;
namespace fs = std::filesystem;
namespace evidence = test::metal_evidence;
using V = json::Value;               ///< 实际取证对象。
using Gpu = gpu::MetalMatvec;        ///< 原生产执行器，不注入伪造命令或SDK返回值。
constexpr uint64_t budget = 1 << 20; ///< 每上下文1MiB逻辑缓冲预算。

#ifdef KS_VALIDATION_LOG_PROBE
/** @brief 只接受真实完成状态4、空原生错误和首条SDK校验日志，不代替状态5合同。
 * @param error 生产API实际返回的错误。 @return 是否精确匹配日志失败种类。 */
bool validation_log_error(const Error& error) {
    return error.code == ErrorCode::io &&
           error.message == "Metal MXFP8 embedding command: status=4; shader-validation type=0; command_error=none";
}
#endif

/** @brief 保留下层错误并提取成功值。 @tparam T 成功类型。
 * @param result 原始结果。 @return 移动成功值。 */
template <class T>
T take(Result<T> result) {
    if (!result) {
        fail(result.error().code, result.error().message);
    }
    return std::move(*result);
}
/** @brief 在GPU创建前完整散列小型离线库，后验证重新打开实际路径。
 * @param path 普通离线库路径。 @return 完整SHA；不认证发布者或代替外部预绑定。
 */
std::string library_digest(const fs::path& path) {
    const auto file = take(MappedFile::open(path));
    require(file->size() <= uint64_t{16} << 20, ErrorCode::resource_limit, "Expected small offline test library");
    return take(validation::content_sha256(file->slice(0, file->size())));
}
/** @brief 构造合法8行256列矩阵，码全正零、尺度127，不展开模型权重。
 * @param gpu 当前健康执行器。 @return 同上下文矩阵。 */
gpu::MetalMxfp8Matrix upload(Gpu& gpu) {
    const std::array<std::byte, 8 * 256> packed{};
    std::array<std::byte, 8 * 256 / 32> scales;
    scales.fill(std::byte{127});
    return take(gpu.upload_mxfp8(packed, scales, 8, 256));
}
/** @brief 独占保存实际完整F32数组，再检查256项正零。
 * @param path 新文件。 @param data 实际完整下载，不使用抽样或摘要代替。 */
void zero_row(const fs::path& path, std::span<const float> data) {
    static_assert(std::endian::native == std::endian::little);
    auto file = cli_output::new_file(path);
    file.write(reinterpret_cast<const char*>(data.data()), std::streamsize(data.size_bytes()));
    file.close();
    require(data.size() == 256 && std::ranges::all_of(data, [](float x) { return std::bit_cast<uint32_t>(x) == 0; }),
            ErrorCode::numerical,
            "Complete MXFP8 zero-row positive control differs; raw saved");
}
/** @brief 只接受实际API的特定错误，先保存原始结果再断言。
 * @tparam T 成功类型。 @param path 新诊断文件。 @param result 实际结果。 */
template <class T>
void rejected(const fs::path& path, const Result<T>& result) {
    evidence::save_json(path,
                        result
                            ? V(V::Object{{"unexpected_success", V(true)}})
                            : evidence::error_document(
                                  path.stem().string(), result.error().code, "returned_error", result.error().message));
    require(!result && result.error().code == ErrorCode::invalid_argument,
            ErrorCode::numerical,
            "Failed or cross-context handle did not get invalid_argument");
}
/** @brief 要求校验层明确启用且不终止客户端；trap不需要allow非法内存访问。
 * @return 实际环境配置。 */
V environment() {
    V::Object result;
    for (const auto& [name, expected] :
         std::array<std::pair<const char*, const char*>, 10>{{{"MTL_DEBUG_LAYER", "1"},
                                                              {"MTL_DEBUG_LAYER_ERROR_MODE", "assert"},
                                                              {"MTL_SHADER_VALIDATION", "1"},
                                                              {"MTL_SHADER_VALIDATION_DEFAULT_STATE", "all"},
                                                              {"MTL_SHADER_VALIDATION_GLOBAL_MEMORY", "1"},
                                                              {"MTL_SHADER_VALIDATION_FAIL_MODE", "zerofill"},
                                                              {"MTL_SHADER_VALIDATION_ENABLE_ERROR_REPORTING", "1"},
                                                              {"MTL_SHADER_VALIDATION_REPORT_TO_STDERR", "1"},
                                                              {"MTL_SHADER_VALIDATION_ABORT_ON_FAULT", "0"},
                                                              {"MTL_SHADER_VALIDATION_DISABLE_PIPELINES", ""}}}) {
        const char* actual = std::getenv(name);
        require(actual && std::string_view(actual) == expected,
                ErrorCode::invalid_argument,
                std::format("Manual trap probe requires {}={}", name, expected));
        result.emplace(name, V(std::string(actual)));
    }
    return V(std::move(result));
}
} // namespace

/** @brief 在实际模型前用小缓冲区筛选命令错误触发方式，不能代替完整模型重建验收。
 * @param argc 参数数量。 @param argv 正常库、trap测试库、新输出目录。
 * @return 仅本模式指定错误、失败拒绝、跨上下文拒绝和完整新行全部通过为0；其余1。
 */
int main(int argc, char** argv) {
#ifdef KS_VALIDATION_LOG_PROBE
    constexpr std::string_view usage = "ks_metal_validation_log_probe GOOD_LIB TEST_TRAP_LIB NEW_OUTPUT\n";
#else
    constexpr std::string_view usage = "ks_metal_command_trap_probe GOOD_LIB TEST_TRAP_LIB NEW_OUTPUT\n";
#endif
    fs::path output;
    bool reserved = false;
    std::string_view phase = "arguments";
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--help") {
            std::print("{}", usage);
            require(std::fflush(stdout) == 0, ErrorCode::io, "Help output failed");
            return 0;
        }
        require(argc == 4, ErrorCode::invalid_argument, usage);
        output = argv[3];
        cli_output::require_new_directory(output);
        phase = "validation_environment";
        const auto env = environment();
        require(std::fegetround() == FE_TONEAREST, ErrorCode::unsupported, "Nearest-even required");
        test::gpu_runtime_identity(KS_EXPECTED_LLVM_ROOT);
        phase = "library_identity";
        const auto good_sha = library_digest(argv[1]), trap_sha = library_digest(argv[2]);
        require(good_sha != trap_sha, ErrorCode::invalid_argument, "Distinct normal and trap libraries required");
        cli_output::reserve_directory(output);
        reserved = true;
        evidence::save_json(output / "environment.json", env);
        evidence::save_json(output / "library-identities.json",
                            V(V::Object{{"good_sha256", V(good_sha)}, {"trap_sha256", V(trap_sha)}}));
        {
            phase = "baseline_factory";
            auto gpu = take(Gpu::create(argv[1], budget));
            auto matrix = upload(gpu);
            phase = "baseline_row";
            auto row = take(gpu.embedding_mxfp8(matrix, 0));
            zero_row(output / "baseline.f32", take(gpu.download(row)));
            require(!gpu.failed(), ErrorCode::numerical, "Baseline context became failed");
        }
        // 故意让两个小句柄晚于失效执行器外壳释放，验证资源寿命和跨上下文拒绝。
        std::optional<gpu::MetalMxfp8Matrix> stale_matrix;
        std::optional<gpu::MetalVector> stale_vector;
        {
            phase = "trap_factory";
            auto gpu = take(Gpu::create(argv[2], budget));
            auto matrix = upload(gpu);
            phase = "trap_library_positive_control";
            auto row = take(gpu.embedding_mxfp8(matrix, 0));
            zero_row(output / "trap-library-control.f32", take(gpu.download(row)));
            require(!gpu.failed(), ErrorCode::numerical, "Trap library positive control became failed");
            const auto before = gpu.resident_bytes();
            phase = "actual_trap_command";
            const auto result = gpu.embedding_mxfp8(matrix, 7);
            evidence::save_json(output / "actual-command-result.json",
                                result ? V(V::Object{{"unexpected_success", V(true)}})
                                       : evidence::error_document(
                                             phase, result.error().code, "returned_error", result.error().message));
            evidence::save_json(output / "attempt-state.json",
                                V(V::Object{{"returned_success", V(bool(result))},
                                            {"failed", V(gpu.failed())},
                                            {"resident_before", json::number(before)},
                                            {"resident_after", json::number(gpu.resident_bytes())}}));
            if (result) {
                // 即使trap意外成功也保留实际返回数组；不把正常结果伪装成触发成功。
                const auto data = gpu.download(*result);
                if (data) {
                    auto file = cli_output::new_file(output / "unexpected-success.f32");
                    file.write(reinterpret_cast<const char*>(data->data()), std::streamsize(data->size() * 4));
                    file.close();
                } else {
                    evidence::save_json(
                        output / "unexpected-success-download-error.json",
                        evidence::error_document(
                            "unexpected_success_download", data.error().code, "returned_error", data.error().message));
                }
            }
#ifdef KS_VALIDATION_LOG_PROBE
            require(!result && validation_log_error(result.error()),
                    ErrorCode::numerical,
                    "No actual completed-command SDK validation-log error; original result retained");
#else
            require(!result && test::metal_command_fault::embedding_command_error(result.error()),
                    ErrorCode::numerical,
                    "No actual embedding command Error status; original result retained");
#endif
            require(gpu.failed() && gpu.resident_bytes() == before,
                    ErrorCode::numerical,
                    "Actual command error did not isolate context or return failed output budget");
            phase = "failed_context_rejections";
            rejected(output / "reject-old-embedding.json", gpu.embedding_mxfp8(matrix, 0));
            rejected(output / "reject-old-download.json", gpu.download(row));
            rejected(output / "reject-old-zeros.json", gpu.zeros(256));
            require(gpu.failed() && gpu.resident_bytes() == before,
                    ErrorCode::numerical,
                    "Failed-context refusals changed resident budget or health");
            stale_matrix.emplace(std::move(matrix));
            stale_vector.emplace(std::move(row));
        }
        {
            phase = "fresh_factory";
            auto gpu = take(Gpu::create(argv[1], budget));
            require(!gpu.failed() && gpu.resident_bytes() == 0, ErrorCode::numerical, "Fresh context is not empty");
            phase = "cross_context_rejections";
            rejected(output / "reject-cross-embedding.json", gpu.embedding_mxfp8(*stale_matrix, 0));
            rejected(output / "reject-cross-download.json", gpu.download(*stale_vector));
            require(!gpu.failed() && gpu.resident_bytes() == 0,
                    ErrorCode::numerical,
                    "Cross-context refusals changed fresh executor");
            stale_vector.reset();
            stale_matrix.reset();
            phase = "fresh_row";
            auto matrix = upload(gpu);
            auto row = take(gpu.embedding_mxfp8(matrix, 0));
            zero_row(output / "fresh.f32", take(gpu.download(row)));
            require(!gpu.failed(), ErrorCode::numerical, "Fresh context positive control became failed");
        }
        phase = "library_post_verification";
        require(library_digest(argv[1]) == good_sha && library_digest(argv[2]) == trap_sha,
                ErrorCode::io,
                "Normal or trap library changed during component probe");
        phase = "publish";
        const V report(V::Object{
#ifdef KS_VALIDATION_LOG_PROBE
            {"schema", V(std::string("metal-validation-log-component-v1"))},
            {"actual_shader_validation_log_error", V(true)},
            {"actual_embedding_command_error", V(false)},
            {"native_status_error_observed", V(false)},
#else
            {"schema", V(std::string("metal-controlled-trap-component-v1"))},
            {"actual_embedding_command_error", V(true)},
#endif
            {"rows", json::number(uint64_t{8})},
            {"columns", json::number(uint64_t{256})},
            {"per_context_budget", json::number(budget)},
            {"good_library_sha256", V(good_sha)},
            {"trap_library_sha256", V(trap_sha)},
            {"library_post_verified", V(true)},
            {"failed_context_isolated", V(true)},
            {"failed_and_cross_context_rejections", json::number(uint64_t{5})},
            {"explicit_fresh_context", V(true)},
            {"complete_positive_zero_rows", json::number(uint64_t{3})},
            {"model_execution", V(false)},
            {"full_session_rebuild", V(false)},
            {"natural_driver_fault_taxonomy_verified", V(false)}});
#ifdef KS_VALIDATION_LOG_PROBE
        std::println("actual SDK validation log, isolation and fresh context passed; native status5 not claimed");
#else
        std::println("actual component trap, isolation and fresh context passed; no model execution");
#endif
        require(std::fflush(stdout) == 0, ErrorCode::io, "Terminal output failed");
        cli_output::publish_manifest(output, json::dump(report) + "\n");
        return 0;
    }
    catch (const std::exception& error) {
        try {
            const auto doc = evidence::exception_document(phase, std::current_exception());
            if (reserved) {
                evidence::save_json(output / "error.json", doc);
            }
            std::println(stderr, "{}", json::dump(doc));
            std::fflush(stderr);
        }
        catch (...) {
        }
        return 1;
    }
}
