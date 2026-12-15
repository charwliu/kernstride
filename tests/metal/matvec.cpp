/** @file
 * @brief 通用Metal投影的真实GPU归约、权重所有权、区间、预算、失败隔离及固定参考检查。 */
#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstring>
#include <dlfcn.h>
#include <format>
#include <fstream>
#include <limits>
#include <mach-o/dyld.h>
#include <print>
#include <system_error>
#include <type_traits>
#include "../runtime_provider.hpp"
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#include <CommonCrypto/CommonDigest.h>
#include "kernstride/metal_matvec.hpp"
#include "../../src/metal/tensor_dispatch_internal.hpp"
#include "../../src/metal/tensor_graph_builder.hpp"
#include "kernstride/model_config.hpp"

namespace {
using namespace engine;
/** @brief 按测试目标选择主机或常驻向量入口。 @param device 执行器。 @param matrix 权重。
 * @param input 输入。 @param range 行区间。 @return 完整F32结果。 */
Result<std::vector<float>> evaluate(gpu::MetalMatvec& device, const gpu::MetalMatrix& matrix,
                                    std::span<const float> input, gpu::MetalMatvecRange range = {}) {
#if defined(KS_TEST_RESIDENT_VECTORS)
    auto x = device.upload_vector(input);
    if (!x) {
        return std::unexpected(x.error());
    }
    auto y = device.project(matrix, *x, range);
    if (!y) {
        return std::unexpected(y.error());
    }
    return device.download(*y);
#else
    return device.evaluate(matrix, input, range);
#endif
}

using gpu::MetalMatrix;
using gpu::MetalMatvec;
/** @brief 在GPU执行及SDK装载后检查本程序使用的三套LLVM运行时绑定。 */
void runtime_identity() {
    engine::test::verify_runtime_providers(KS_EXPECTED_LLVM_ROOT, stdout, "runtime ");
}
/** @brief 验证断言。 @param ok 条件。 @param message 失败文本。 */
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
/** @brief 固定位相等。 @param a 结果。 @param b 参考。 @param message 失败文本。 */
void exact(std::span<const float> a, std::span<const float> b, std::string_view message) {
    check(a.size() == b.size(), "GPU output shape differs");
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::bit_cast<uint32_t>(a[i]) != std::bit_cast<uint32_t>(b[i])) {
            fail(ErrorCode::numerical,
                 std::format("{} row{} GPU={} CPU={} bits={:08x}/{:08x}",
                             message,
                             i,
                             a[i],
                             b[i],
                             std::bit_cast<uint32_t>(a[i]),
                             std::bit_cast<uint32_t>(b[i])));
        }
    }
}
/** @brief 构造未对齐的原始浮点权重。 @param values 输入。 @param type 格式。 @return 前导一字节的存储。 */
std::vector<std::byte> pack(std::span<const float> values, DType type) {
    const size_t width = type == DType::f32 ? 4 : 2;
    std::vector<std::byte> result(1 + width * values.size());
    for (size_t i = 0; i < values.size(); ++i) {
        if (type == DType::f32) {
            std::memcpy(result.data() + 1 + i * width, &values[i], width);
        } else {
            const uint16_t value = cpu::f32_to_bf16(values[i]);
            std::memcpy(result.data() + 1 + i * width, &value, width);
        }
    }
    return result;
}

/** @brief GPU 路由直接驱动同一张图内的 BF16 专家投影，复跑时不得沿用旧路由。 */
void routed_tensor_graph(MetalMatvec& device) {
    using Kind = graph::ResourceKind;
    constexpr uint32_t rows = 4, columns = 64, experts = 256, selected = 8;
    gpu::detail::MetalTensorGraphBuilder tensors;
    tensors.description.key = {"routed BF16 fixture", "arm-fma64", "tensor-test-direct-v1",
                               device.graph_device_generation(), 1, 1, graph::OutputMode::full_logits};
    const auto router = tensors.floats(experts, "Router logits", Kind::input);
    const auto x = tensors.floats(selected * columns, "Expert input", Kind::input);
    const auto ids = tensors.resource("Experts", selected * 4, Kind::output);
    const auto weights = tensors.floats(selected);
    const auto y = tensors.floats(selected * rows, "Projected experts", Kind::output);
    const auto status = tensors.resource("Status", 4, Kind::state);
    std::array<uint16_t, experts * rows * columns> data{};
    for (uint32_t e = 0; e < experts; ++e) {
        for (uint32_t r = 0; r < rows; ++r) {
            data[(e * rows + r) * columns] = cpu::f32_to_bf16(static_cast<float>(10 * e + r + 1));
        }
    }
    const auto bank = tensors.constant("BF16 expert bank", std::as_bytes(std::span(data)));
    tensors.zero(status);
    tensors.normalized_topk(router, ids, weights, experts, selected);
    tensors.bf16_matmul_id(bank, x, y, ids, tensors.update(status), {rows, columns, 1, selected, experts, true});
    tensors.description.statuses.push_back({status, 0, "Routed projection failed"});
    tensors.description.observables = {ids, y};
    auto graph = tensors.compile(device, std::move(tensors.description), 1 << 20);
    std::array<float, selected * columns> input{};
    for (uint32_t slot = 0; slot < selected; ++slot) {
        input[slot * columns] = static_cast<float>(slot + 1);
    }
    const std::array reads{gpu::MetalGraphRead{ids, 0, selected * 4}, gpu::MetalGraphRead{y, 0, selected * rows * 4}};
    for (const std::array<uint32_t, selected> expected :
         {std::array<uint32_t, selected>{255, 0, 1, 2, 3, 4, 5, 6}, {3, 0, 1, 2, 4, 5, 6, 7}}) {
        std::array<float, experts> scores{};
        scores[expected[0]] = 2;
        const std::array inputs{gpu::MetalGraphInput{router, 0, std::as_bytes(std::span(scores))},
                                gpu::MetalGraphInput{x, 0, std::as_bytes(std::span(input))}};
        const auto out = take(graph.execute(graph.plan().key(), inputs, reads));
        std::array<uint32_t, selected> actual{};
        std::array<float, selected * rows> actual_y{}, expected_y{};
        std::memcpy(actual.data(), out[0].data(), out[0].size());
        std::memcpy(actual_y.data(), out[1].data(), out[1].size());
        check(actual == expected, "Routed BF16 expert order and tie break");
        for (uint32_t slot = 0; slot < selected; ++slot) {
            for (uint32_t r = 0; r < rows; ++r) {
                expected_y[slot * rows + r] =
                    cpu::bf16_to_f32(data[(expected[slot] * rows + r) * columns]) * input[slot * columns];
            }
        }
        exact(actual_y, expected_y, "Routed BF16 selected expert projection");
    }
}

/** @brief 检查真实GPU的尾部、两种面板及阈值/专家行区间。 @param library 离线库。 */
void unit(const std::filesystem::path& library) {
    static_assert(!std::is_copy_constructible_v<MetalMatvec> && !std::is_copy_constructible_v<MetalMatrix>);
    static_assert(std::is_nothrow_move_constructible_v<MetalMatrix>);
    auto gpu = take(MetalMatvec::create(library));
    std::println("device={}", gpu.device_name());
    routed_tensor_graph(gpu);
    uint32_t random = 17930;
    const auto next = [&] {
        random = random * 1664525u + 1013904223u;
        return random;
    };
    for (uint64_t columns : {1u, 3u, 63u, 64u, 65u, 128u, 2048u, 2049u, 2113u, 4097u, 6849u}) {
        std::vector<float> input(columns), weights(3 * columns);
        for (auto& x : input) {
            x = std::bit_cast<float>(0x3f000000u | (next() & 0x7fffffu)) * ((next() & 1) ? 1.f : -1.f);
        }
        for (auto& x : weights) {
            x = float(int(next() % 1024) - 512) * 0.00390625f;
        }
        for (auto type : {DType::f32, DType::bf16}) {
            auto bytes = pack(weights, type);
            auto data = std::span(bytes).subspan(1);
            auto matrix = take(gpu.upload(type, data, 3, columns));
            check(matrix.valid() && matrix.rows() == 3 && matrix.columns() == columns && matrix.storage_type() == type,
                  "matrix metadata");
            for (auto mode : {cpu::DotReduction::arm_fma64,
                              cpu::DotReduction::arm_fma64_unblocked,
                              cpu::DotReduction::arm_matrix_fma64}) {
                const auto expected = take(cpu::matvec(type, data, 3, columns, input, mode));
                exact(take(evaluate(gpu, matrix, input, {0, 0, gpu::detail::dense_order(mode)})),
                      expected,
                      "tail/profile");
            }
            const auto expected = take(evaluate(gpu, matrix, input));
            std::ranges::fill(bytes, std::byte{0xff});
            exact(take(evaluate(gpu, matrix, input)), expected, "upload must own source copy");
        }
        check(gpu.resident_bytes() == 0, "weight budget not returned after destruction");
    }
    {
        constexpr size_t columns = 2048, rows = 8;
        std::vector<float> weights(rows * columns), inputs(4 * columns);
        for (auto& value : weights) {
            value = float(int(next() % 2048) - 1024) / 1024.f;
        }
        for (auto& value : inputs) {
            value = float(int(next() % 1024) - 512) / 512.f;
        }
        const auto encoded = pack(weights, DType::bf16);
        const auto matrix = take(gpu.upload(DType::bf16, std::span(encoded).subspan(1), rows, columns));
        std::vector<float> expected;
        for (size_t token = 0; token < 4; ++token) {
            const auto single = take(gpu.evaluate(matrix, std::span(inputs).subspan(token * columns, columns)));
            expected.insert(expected.end(), single.begin(), single.end());
            exact(take(gpu.evaluate_bf16_tile(matrix, std::span(inputs).first((token + 1) * columns))),
                  expected, "BF16 tile keeps independent per-token reductions");
        }
    }
    {
        constexpr size_t columns = 8192, rows = 257;
        std::vector<float> x(columns), weights(rows * columns);
        for (auto& value : x) {
            value = float(int(next() % 1024) - 512) / 1024.f;
        }
        for (auto& value : weights) {
            value = float(int(next() % 2048) - 1024) / 2048.f;
        }
        auto bytes = pack(weights, DType::f32);
        auto matrix = take(gpu.upload(DType::f32, std::span(bytes).subspan(1), rows, columns));
        for (uint64_t count : {255u, 256u}) {
            const auto expected = take(cpu::matvec(DType::f32,
                                                   std::span(bytes).subspan(1 + columns * 4, count * columns * 4),
                                                   count,
                                                   columns,
                                                   x,
                                                   cpu::DotReduction::arm_matrix_fma64));
            exact(take(evaluate(gpu, matrix, x, {1, count})), expected, "matrix threshold and row view");
        }
        check(!evaluate(gpu, matrix, x, {257, 0}) && !evaluate(gpu, matrix, x, {1, 257}) && !gpu.failed(),
              "invalid row view changed executor");
    }
    {
        std::array<float, 1> values{1}, input{2};
        auto matrix = take(gpu.upload(DType::f32, std::as_bytes(std::span(values)), 1, 1));
        auto other = take(MetalMatvec::create(library));
        check(!evaluate(other, matrix, input) && !other.failed(), "foreign matrix accepted or poisoned context");
        auto moved = std::move(gpu);
        check(gpu.failed() && gpu.resident_bytes() == 0 && gpu.device_name().empty(), "moved executor state");
        check(take(evaluate(moved, matrix, input))[0] == 2, "matrix lost original device through move");
        auto matrix2 = std::move(matrix);
        check(!matrix.valid() && matrix.rows() == 0 && !evaluate(moved, matrix, input), "moved matrix accepted");
        input[0] = std::numeric_limits<float>::quiet_NaN();
        check(!evaluate(moved, matrix2, input) && !moved.failed(), "invalid input poisoned executor");
        input[0] = 2;
        const auto old = std::fegetround();
        check(std::fesetround(FE_DOWNWARD) == 0, "host rounding setup");
        const auto result = evaluate(moved, matrix2, input);
        std::fesetround(old);
        check(take(result)[0] == 2, "GPU changed with host rounding");
        gpu = std::move(moved);
    }
    check(gpu.resident_bytes() == 0, "moved matrix destruction budget");
    {
        MetalMatrix orphan;
        {
            auto temporary = take(MetalMatvec::create(library));
            const std::array<float, 1> weight{1};
            orphan = take(temporary.upload(DType::f32, std::as_bytes(std::span(weight)), 1, 1));
        }
        check(orphan.valid() && orphan.rows() == 1 && orphan.columns() == 1,
              "matrix did not retain context after executor destruction");
        orphan = {};
    }
    const std::array<float, 1> one{1};
    const auto bytes = std::as_bytes(std::span(one));
    check(!gpu.upload(DType::q4_k, bytes, 1, 1) && !gpu.upload(DType::f32, bytes, 0, 1) &&
              !gpu.upload(DType::f32, bytes, 1, 2) && !gpu.upload(DType::f32, bytes, uint64_t(UINT32_MAX) + 1, 1),
          "invalid matrix accepted");
    {
        const std::array<float, 1> inf{std::numeric_limits<float>::infinity()};
        const std::array<uint16_t, 1> nan{0x7fc1};
        check(!gpu.upload(DType::f32, std::as_bytes(std::span(inf)), 1, 1) &&
                  !gpu.upload(DType::bf16, std::as_bytes(std::span(nan)), 1, 1) && !gpu.failed(),
              "nonfinite upload");
    }
    {
        auto small = take(MetalMatvec::create(library, 32));
        std::array<float, 4> w{1, 2, 3, 4};
        auto m = take(small.upload(DType::f32, std::as_bytes(std::span(w)), 2, 2));
        const std::array<float, 2> x{1, 1};
        check(!evaluate(small, m, x) && !small.failed() && small.resident_bytes() == 16,
              "workspace budget must reject before submission");
        auto second = take(small.upload(DType::f32, std::as_bytes(std::span(w)), 2, 2));
        check(small.resident_bytes() == 32 && !small.upload(DType::f32, bytes, 1, 1), "resident budget");
        second = {};
        m = {};
        check(small.resident_bytes() == 0, "budget after move assignment");
        auto last = take(small.upload(DType::f32, bytes, 1, 1));
        check(take(evaluate(small, last, one))[0] == 1, "executor unusable after budget refusal");
    }
    {
        auto broken = take(MetalMatvec::create(library));
        const std::array<float, 1> max{std::numeric_limits<float>::max()}, x{2};
        auto m = take(broken.upload(DType::f32, std::as_bytes(std::span(max)), 1, 1));
        auto bad = evaluate(broken, m, x);
        check(!bad && bad.error().code == ErrorCode::numerical && broken.failed() && !evaluate(broken, m, one) &&
                  !broken.upload(DType::f32, bytes, 1, 1),
              "submitted numerical failure not isolated");
    }
    {
        const std::array<float, 1> sub{std::numeric_limits<float>::denorm_min()};
        auto m = take(gpu.upload(DType::f32, std::as_bytes(std::span(sub)), 1, 1));
        const float value = take(evaluate(gpu, m, one))[0];
        std::println("subnormal characterization input={:08x} output={:08x}; CPU parity not assumed for this domain",
                     std::bit_cast<uint32_t>(sub[0]),
                     std::bit_cast<uint32_t>(value));
    }
    check(!MetalMatvec::create(library, 0) && !MetalMatvec::create(library.string() + ".missing"), "create rejection");
    std::println("PASS Metal real dispatch, F32/BF16 tails, threshold/row views, source ownership, "
                 "budget/move/rejection and submitted numerical isolation");
}
/** @brief 精确读取二进制元素。 @tparam T 元素类型。 @param file 流。 @param n 数量。 @return 数组。 */
template <class T>
std::vector<T> read(std::ifstream& file, size_t n) {
    std::vector<T> out(n);
    file.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size() * sizeof(T)));
    check(bool(file), "truncated projection fixture");
    return out;
}
/** @brief SDK SHA256。 @param data 原始数据。 @return 十六进制摘要。 */
std::string hash(std::span<const std::byte> data) {
    std::array<unsigned char, CC_SHA256_DIGEST_LENGTH> result{};
    check(data.size() <= UINT32_MAX && CC_SHA256(data.data(), static_cast<CC_LONG>(data.size()), result.data()),
          "hash failure");
    std::string out;
    for (auto b : result) {
        out += std::format("{:02x}", b);
    }
    return out;
}
/** @brief 写入完整F32输出。 @param path 文件。 @param values 数据。 */
void save(const std::filesystem::path& path, std::span<const float> values);
/** @brief 比较全部固定投影，并可导出完整选中行。 @param library 离线库。 @param path 夹具。 @param output 新目录。 */
void reference(const std::filesystem::path& library, const std::filesystem::path& path,
               const std::filesystem::path& output = {}) {
    std::ifstream file(path, std::ios::binary);
    check(bool(file), "missing projection fixture");
    const std::vector<char> data((std::istreambuf_iterator<char>(file)), {});
    check(hash(std::as_bytes(std::span(data))) == "917e234e9c9710bebd2e7d8b80e2b70b55d9dd8d33e407a34327ad7393dd51f1",
          "fixture identity");
    std::ifstream context_file(path.parent_path() / "manifest.json", std::ios::binary);
    const std::vector<char> context_bytes((std::istreambuf_iterator<char>(context_file)), {});
    check(hash(std::as_bytes(std::span(context_bytes))) ==
              "2c00a9ace194e4ea5f99f1e8b2547d41c6aa1dfe4c2b2790e150cae9dd3ef901",
          "projection context identity");
    const auto manifest = take(read_json_file(path.parent_path() / "manifest.json"));
    check(manifest.at("cases").array().size() == 209, "projection context count");
    file.clear();
    file.seekg(0);
    const auto magic = read<char>(file, 8);
    check(std::string(magic.begin(), magic.end()) == "PRJFMA64" && read<uint32_t>(file, 1)[0] == 209,
          "projection header");
    auto gpu = take(MetalMatvec::create(library));
    size_t values = 0;
    std::array<std::vector<float>, 2> saved;
    for (size_t c = 0; c < 209; ++c) {
        const auto dims = read<uint32_t>(file, 3);
        const size_t rows = dims[0], columns = dims[1], original = dims[2];
        check(rows > 0 && rows <= 64 && columns > 0 && columns <= 8256 && original >= rows && original <= 6848,
              "fixture dimensions");
        const auto& context = manifest.at("cases").array()[c];
        check(context.at("original_rows").u64() == original && context.at("columns").u64() == columns &&
                  context.at("row_indices").array().size() == rows,
              "matrix context");
        const auto input = read<float>(file, columns), selected_weights = read<float>(file, rows * columns),
                   expected = read<float>(file, rows);
        std::vector<float> weights(original * columns);
        std::vector<size_t> indices;
        std::vector<bool> present(original);
        for (size_t r = 0; r < rows; ++r) {
            size_t index = context.at("row_indices").array()[r].u64();
            check(index < original && !present[index], "duplicate row index");
            present[index] = true;
            indices.push_back(index);
            std::ranges::copy(std::span(selected_weights).subspan(r * columns, columns),
                              weights.begin() + static_cast<ptrdiff_t>(index * columns));
        }
        for (auto type : {DType::f32, DType::bf16}) {
            auto packed = pack(weights, type);
            auto matrix = take(gpu.upload(type, std::span(packed).subspan(1), original, columns));
            const auto out = take(evaluate(gpu, matrix, input));
            std::vector<float> actual;
            for (size_t r = 0; r < original; ++r) {
                if (!present[r]) {
                    check(out[r] == 0, "zero reference row changed");
                }
            }
            for (auto index : indices) {
                actual.push_back(out[index]);
            }
            exact(actual, expected, std::format("external projection case{}", c));
            if (!output.empty()) {
                auto& rows_out = saved[type == DType::bf16];
                rows_out.insert(rows_out.end(), actual.begin(), actual.end());
            }
        }
        values += rows;
    }
    check(file.peek() == std::char_traits<char>::eof() && values == 12420 && gpu.resident_bytes() == 0,
          "projection coverage/ownership");
    std::println("PASS Metal209 projection cases /12420 selected rows bit exact in full-context F32/BF16 matrices");
    if (!output.empty()) {
        check(!std::filesystem::exists(output) && std::filesystem::create_directory(output),
              "reference output must be new");
        save(output / "f32-selected.f32", saved[0]);
        save(output / "bf16-selected.f32", saved[1]);
#if defined(KS_TEST_RESIDENT_VECTORS)
        constexpr bool resident = true;
#else
        constexpr bool resident = false;
#endif
        std::ofstream meta(output / "manifest.json");
        meta.exceptions(std::ios::badbit | std::ios::failbit);
        meta << std::format("{{\"cases\":209,\"rows_per_storage\":12420,\"resident_input_output\":{},\"whole_model_"
                            "acceptance\":false}}\n",
                            resident);
        meta.close();
    }
}
// 参数文档统一放在前置声明，避免Doxygen合并声明与定义时重复记录。
void save(const std::filesystem::path& path, std::span<const float> values) {
    std::ofstream file(path, std::ios::binary);
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file.write(reinterpret_cast<const char*>(values.data()), static_cast<std::streamsize>(values.size_bytes()));
    file.close();
}
} // namespace
/** @brief 执行真实GPU单元及可选独立参考。 @param argc 数量。 @param argv LIBRARY [FIXTURE]，或 LIBRARY --reference FIXTURE NEW_OUTPUT。 @return 成功零。 */
int main(int argc, char** argv) {
    try {
        if (argc == 5 && std::string_view(argv[2]) == "--reference") {
            reference(argv[1], argv[3], argv[4]);
        } else {
            check(argc == 2 || argc == 3,
                  "Expected metallib [fixture], or metallib --reference FIXTURE NEW_OUTPUT");
            unit(argv[1]);
            if (argc == 3) {
                reference(argv[1], argv[2]);
            }
        }
        runtime_identity();
        const uint32_t images = _dyld_image_count();
        for (uint32_t i = 0; i < images; ++i) {
            if (const char* path = _dyld_get_image_name(i)) {
                std::println("image={}", path);
            }
        }
        return 0;
    }
    catch (const std::exception& error) {
        std::println(stderr, "{}", error.what());
        return 1;
    }
}
#pragma clang diagnostic pop
