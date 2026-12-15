/** @file
 * @brief ARM16浮点投影的逐位、尾部顺序、常驻串接和错误隔离测试。 */
#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <print>
#include "kernstride/metal_matvec.hpp"
#include "kernstride/quant.hpp"
#include "runtime.hpp"

namespace {
using namespace engine;
/** @brief 提取成功值。 @tparam T 值类型。 @param value 结果。 @return 移出的值。 */
template <class T>
T take(Result<T> value) {
    if (!value) {
        fail(value.error().code, value.error().message);
    }
    return std::move(*value);
}
/** @brief 检查条件。 @param value 条件。 @param text 失败说明。 */
void check(bool value, std::string_view text) {
    require(value, ErrorCode::numerical, text);
}
/** @brief 检查分类拒绝。 @tparam T 值类型。 @param value 结果。 @param code 期望错误码。 */
template <class T>
void rejected(Result<T> value, ErrorCode code) {
    check(!value && value.error().code == code, "ARM16 rejection code");
}
/** @brief 比较包括零符号在内的全部F32位。 @param own 实际结果。 @param expected 参考结果。 */
void exact(std::span<const float> own, std::span<const float> expected) {
    check(own.size() == expected.size(), "ARM16 output length");
    for (size_t i = 0; i < own.size(); ++i) {
        require(std::bit_cast<uint32_t>(own[i]) == std::bit_cast<uint32_t>(expected[i]),
                ErrorCode::numerical,
                std::format("ARM16 bit mismatch {}: {:08x} != {:08x}",
                            i,
                            std::bit_cast<uint32_t>(own[i]),
                            std::bit_cast<uint32_t>(expected[i])));
    }
}
/** @brief 写入完整原始位并检查关闭。 @param path 文件。 @param values 数据。 */
void save(const std::filesystem::path& path, std::span<const float> values) {
    std::ofstream file(path, std::ios::binary);
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file.write(reinterpret_cast<const char*>(values.data()), values.size_bytes());
    file.close();
}
/** @brief 检查两种存储、尾部、归约树及Qwen路由形状，并可导出完整输入输出。
 * @param library 新离线库。 @param output 可空的新采集目录。 */
void arithmetic(const std::filesystem::path& library, const std::filesystem::path& output) {
    auto gpu = take(gpu::MetalMatvec::create(library));
    check(gpu.has_matvec16_kernel(), "ARM16 explicit capability");
    if (!output.empty()) {
        check(!std::filesystem::exists(output) && std::filesystem::create_directory(output), "ARM16 new capture");
    }
    json::Value::Array cases;
    size_t differences64 = 0;
    const auto run = [&](std::vector<float> weights, const std::vector<float>& input, size_t rows, DType type) {
        const auto columns = input.size();
        std::vector<std::byte> storage(weights.size() * (type == DType::f32 ? 4 : 2));
        for (size_t i = 0; i < weights.size(); ++i) {
            if (type == DType::bf16) {
                const uint16_t bits = cpu::f32_to_bf16(weights[i]);
                weights[i] = cpu::bf16_to_f32(bits);
                std::memcpy(storage.data() + i * 2, &bits, 2);
            } else {
                std::memcpy(storage.data() + i * 4, &weights[i], 4);
            }
        }
        auto matrix = take(gpu.upload(type, storage, rows, columns));
        auto x = take(gpu.upload_vector(input));
        std::vector<float> expected;
        for (size_t row = 0; row < rows; ++row) {
            const auto w = std::span(weights).subspan(row * columns, columns);
            expected.push_back(take(cpu::dot_f32(w, input, cpu::DotReduction::arm_fma16)));
            const auto old = take(cpu::dot_f32(w, input, cpu::DotReduction::arm_fma64_unblocked));
            differences64 += std::bit_cast<uint32_t>(old) != std::bit_cast<uint32_t>(expected.back());
        }
        const gpu::MetalMatvecRange range{0, rows, tensor::ProjectionOrder::arm_fma16};
        const auto host = take(gpu.evaluate(matrix, input, range));
        auto y = take(gpu.project(matrix, x, range));
        const auto resident = take(gpu.download(y));
        exact(host, expected);
        exact(resident, expected);
        const size_t first = rows > 1 ? 1 : 0, count = rows - first;
        const auto slice = take(gpu.evaluate(matrix, input, {first, 0, tensor::ProjectionOrder::arm_fma16}));
        exact(slice, std::span(expected).subspan(first, count));
        auto selected = take(gpu.project(matrix, x, {first, count, tensor::ProjectionOrder::arm_fma16}));
        const auto resident_slice = take(gpu.download(selected));
        exact(resident_slice, slice);
        exact(take(gpu.download(x)), input);
        const auto index = cases.size();
        if (!output.empty()) {
            const auto prefix = output / std::format("case-{}", index);
            save(prefix.string() + "-weights.f32", weights);
            save(prefix.string() + "-input.f32", input);
            save(prefix.string() + "-host.f32", host);
            save(prefix.string() + "-resident.f32", resident);
            save(prefix.string() + "-slice.f32", slice);
            save(prefix.string() + "-slice-resident.f32", resident_slice);
        }
        cases.emplace_back(json::Value::Object{{"index", json::number(static_cast<uint64_t>(index))},
                                               {"rows", json::number(static_cast<uint64_t>(rows))},
                                               {"columns", json::number(static_cast<uint64_t>(columns))},
                                               {"first_row", json::number(static_cast<uint64_t>(first))},
                                               {"slice_rows", json::number(static_cast<uint64_t>(count))},
                                               {"storage", json::Value(type == DType::f32 ? "F32" : "BF16")}});
        return expected;
    };
    uint32_t random = 0x10325476;
    const auto next = [&] {
        random = random * 1664525 + 1013904223;
        return std::bit_cast<float>((random & 0x807fffffu) | ((80 + (random >> 24) % 81) << 23));
    };
    for (auto type : {DType::f32, DType::bf16}) {
        for (size_t width : {1,  2,  3,  4,  5,  7,   8,   12,  15,  16,  17,  19,   20,   21,   31,
                             32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 2047, 2048, 2049, 4097}) {
            std::vector<float> input(width), weights(7 * width);
            for (auto& x : input) {
                x = next();
            }
            for (auto& x : weights) {
                x = next();
            }
            run(std::move(weights), input, 7, type);
        }
    }
    for (size_t rows : {size_t(1), size_t(256)}) {
        std::vector<float> input(2048), weights(rows * 2048);
        for (auto& x : input) {
            x = next();
        }
        for (auto& x : weights) {
            x = next();
        }
        run(std::move(weights), input, rows, DType::f32);
    }
    for (size_t width : {17, 20}) {
        std::vector<float> input(width, 0), weights(width, 0);
        input[0] = 1;
        weights[0] = -1;
        input[16] = std::bit_cast<float>(0x3f7ffffeu);
        weights[16] = std::bit_cast<float>(0x3f800001u);
        const auto result = run(std::move(weights), input, 1, DType::f32);
        check(std::bit_cast<uint32_t>(result[0]) == (width == 17 ? 0xa8800000u : 0u), "ARM16 FMA versus vector tail");
    }
    std::vector<float> domain;
    for (uint32_t bits : {0u,
                          0x80000000u,
                          1u,
                          0x80000001u,
                          0x007fffffu,
                          0x807fffffu,
                          0x00800000u,
                          0x80800000u,
                          0x3f800000u,
                          0xbf800000u,
                          0x7f7fffffu,
                          0xff7fffffu}) {
        domain.push_back(std::bit_cast<float>(bits));
    }
    for (size_t width : {1, 4, 16, 17, 20}) {
        std::vector<float> input(width, 0.5f), weights(domain.size() * width, 0);
        for (size_t row = 0; row < domain.size(); ++row) {
            weights[row * width + width - 1] = domain[row];
        }
        run(std::move(weights), input, domain.size(), DType::f32);
    }
    check(differences64 > 0, "ARM16 capture must distinguish64-lane profile");
    check(gpu.resident_bytes() == 0, "ARM16 no retained temporary buffers");
    if (!output.empty()) {
        std::ofstream file(output / "manifest.json");
        file.exceptions(std::ios::badbit | std::ios::failbit);
        file << json::dump(json::Value(
                    json::Value::Object{{"schema", json::Value("matvec16-ieee-v1")},
                                        {"cases", json::Value(cases)},
                                        {"different_from64", json::number(static_cast<uint64_t>(differences64))}}))
             << '\n';
        file.close();
    }
    std::println(
        "PASS ARM16 cases={} different_from64={} host/resident/slice/input-preserved", cases.size(), differences64);
}
/** @brief 检查提交前拒绝、预算无泄漏及提交后数值故障隔离。
 * @param library 新库。 @param old 可空的旧库路径，指定时检查能力拒绝和旧64路可用。 */
void contracts(const std::filesystem::path& library, const std::filesystem::path& old) {
    const std::array<float, 1> one{1};
    auto gpu = take(gpu::MetalMatvec::create(library));
    auto matrix = take(gpu.upload(DType::f32, std::as_bytes(std::span(one)), 1, 1));
    auto x = take(gpu.upload_vector(one));
    const gpu::MetalMatvecRange range{0, 1, tensor::ProjectionOrder::arm_fma16};
    rejected(gpu.evaluate(matrix, {}, range), ErrorCode::invalid_argument);
    rejected(gpu.project(matrix, x, {1, 0, range.order}), ErrorCode::invalid_argument);
    rejected(gpu.project(matrix, x, {0, 2, range.order}), ErrorCode::bounds);
    rejected(gpu.project(matrix, x, {0, 1, tensor::ProjectionOrder(99)}), ErrorCode::unsupported);
    check(std::fesetround(FE_UPWARD) == 0, "set rounding mode");
    auto a = gpu.evaluate(matrix, one, range);
    auto b = gpu.project(matrix, x, range);
    check(std::fesetround(FE_TONEAREST) == 0, "restore rounding mode");
    rejected(std::move(a), ErrorCode::unsupported);
    rejected(std::move(b), ErrorCode::unsupported);
    check(!gpu.failed(), "pre-submit rejects preserve context");
    exact(take(gpu.evaluate(matrix, one, range)), one);
    auto other = take(gpu::MetalMatvec::create(library));
    rejected(other.project(matrix, x, range), ErrorCode::invalid_argument);
    auto limited = take(gpu::MetalMatvec::create(library, 8));
    auto m = take(limited.upload(DType::f32, std::as_bytes(std::span(one)), 1, 1));
    auto v = take(limited.upload_vector(one));
    rejected(limited.project(m, v, range), ErrorCode::resource_limit);
    rejected(limited.evaluate(m, one, range), ErrorCode::resource_limit);
    check(!limited.failed() && limited.resident_bytes() == 8, "budget rejection preserves context and charges");
    for (bool resident : {false, true}) {
        auto failing = take(gpu::MetalMatvec::create(library));
        const std::array<float, 1> maximum{std::numeric_limits<float>::max()}, two{2};
        auto w = take(failing.upload(DType::f32, std::as_bytes(std::span(maximum)), 1, 1));
        auto input = take(failing.upload_vector(two));
        if (resident) {
            rejected(failing.project(w, input, range), ErrorCode::numerical);
        } else {
            rejected(failing.evaluate(w, two, range), ErrorCode::numerical);
        }
        check(failing.failed(), "submitted overflow isolates context");
    }
    if (!old.empty()) {
        auto legacy = take(gpu::MetalMatvec::create(old));
        check(!legacy.has_matvec16_kernel(), "legacy capability is false");
        auto w = take(legacy.upload(DType::f32, std::as_bytes(std::span(one)), 1, 1));
        auto input = take(legacy.upload_vector(one));
        rejected(legacy.evaluate(w, one, range), ErrorCode::unsupported);
        rejected(legacy.project(w, input, range), ErrorCode::unsupported);
        check(!legacy.failed(), "old library rejects before submit");
        exact(take(legacy.evaluate(w, one)), one);
    }
    std::println("PASS ARM16 rejection/budget/overflow/legacy contracts legacy_checked={}", !old.empty());
}
} // namespace
/** @brief 执行ARM16 GPU回归与可选完整采集。
 * @param argc 参数个数。 @param argv LIBRARY [NEW_CAPTURE [OLD_LIBRARY]]。 @return 成功0，异常1。 */
int main(int argc, char** argv) {
    try {
        check(argc >= 2 && argc <= 4, "Expected LIBRARY [NEW_CAPTURE [OLD_LIBRARY]]");
        arithmetic(argv[1], argc >= 3 ? std::filesystem::path(argv[2]) : std::filesystem::path{});
        contracts(argv[1], argc == 4 ? std::filesystem::path(argv[3]) : std::filesystem::path{});
        test::gpu_runtime_identity(KS_EXPECTED_LLVM_ROOT);
        return 0;
    }
    catch (const std::exception& error) {
        std::println(stderr, "{}", error.what());
        return 1;
    }
}
