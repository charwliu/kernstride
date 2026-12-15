/** @file
 * @brief packed量化Metal核的真实GPU、固定外部夹具、完整词表及共享故障状态测试。
 */
#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <csignal>
#include <cstring>
#include <dlfcn.h>
#include <format>
#include <fstream>
#include <limits>
#include <mach-o/dyld.h>
#include <print>
#include <system_error>
#include "../runtime_provider.hpp"
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#include <CommonCrypto/CommonDigest.h>
#include "kernstride/activation_quant.hpp"
#include "kernstride/metal_matvec.hpp"

namespace {
using namespace engine;
#ifdef KS_TEST_GPU_ACTIVATION
/** @brief 使用GPU逐位IEEE激活量化路径。 */
[[maybe_unused]]
constexpr auto activation_source = gpu::MetalActivationSource::gpu_ieee_bits;
/** @brief 此目标不使用CPU激活量化参考。 */
constexpr bool cpu_activation = false;
#else
/** @brief 使用CPU激活量化参考路径。 */
[[maybe_unused]]
constexpr auto activation_source = gpu::MetalActivationSource::cpu_reference;
/** @brief 此目标使用CPU激活量化参考。 */
constexpr bool cpu_activation = true;
#endif
#if defined(KS_TEST_RESIDENT_VECTORS)
/** @brief 标记输入输出为常驻设备向量的采集元数据。 */
constexpr std::string_view resident_metadata = ",\"resident_input_output\":true";
#else
/** @brief 主机输入输出模式不添加常驻向量元数据。 */
constexpr std::string_view resident_metadata = "";
#endif
/** @brief 按测试目标选择激活来源。 @param device 执行器。 @param matrix 权重。 @param input 输入。
 * @param range 行区间。 @return 投影结果。 */
Result<std::vector<float>> packed(gpu::MetalMatvec& device, const gpu::MetalMatrix& matrix,
                                  std::span<const float> input, gpu::MetalQuantizedRange range = {}) {
#if defined(KS_TEST_RESIDENT_VECTORS)
    auto x = device.upload_vector(input);
    if (!x) {
        return std::unexpected(x.error());
    }
    auto y = device.project_packed_gpu(matrix, *x, range);
    if (!y) {
        return std::unexpected(y.error());
    }
    return device.download(*y);
#else
    return device.evaluate_packed(matrix, input, range, activation_source);
#endif
}
/** @brief 提取成功结果。 @tparam T 类型。 @param value 结果。 @return 成功值。 */
template <class T>
T take(Result<T> value) {
    if (!value) {
        fail(value.error().code, value.error().message);
    }
    return std::move(*value);
}
/** @brief 逐位比较完整F32数组。 @param a 实际。 @param b 参考。 @param label 场景。 */
void exact(std::span<const float> a, std::span<const float> b, std::string_view label) {
    require(a.size() == b.size(), ErrorCode::bounds, "quantized output shape");
    for (size_t i = 0; i < a.size(); ++i) {
        require(std::bit_cast<uint32_t>(a[i]) == std::bit_cast<uint32_t>(b[i]),
                ErrorCode::numerical,
                std::format("{} row{} GPU={} reference={} bits={:08x}/{:08x}",
                            label,
                            i,
                            a[i],
                            b[i],
                            std::bit_cast<uint32_t>(a[i]),
                            std::bit_cast<uint32_t>(b[i])));
    }
}
/** @brief 计算小型数组SHA-256。 @param bytes 字节。 @return 十六进制摘要。 */
std::string digest(std::span<const std::byte> bytes) {
    std::array<unsigned char, CC_SHA256_DIGEST_LENGTH> result{};
    require(bytes.size() <= UINT32_MAX && CC_SHA256(bytes.data(), static_cast<CC_LONG>(bytes.size()), result.data()),
            ErrorCode::io,
            "quantized fixture hash");
    std::string text;
    for (auto byte : result) {
        text += std::format("{:02x}", byte);
    }
    return text;
}
/** @brief 读取精确数量元素。 @tparam T 类型。 @param file 输入流。 @param n 数量。 @return 数组。 */
template <class T>
std::vector<T> read(std::ifstream& file, size_t n) {
    std::vector<T> result(n);
    file.read(reinterpret_cast<char*>(result.data()), static_cast<std::streamsize>(n * sizeof(T)));
    require(bool(file), ErrorCode::io, "truncated quantized fixture");
    return result;
}
/** @brief 写完整F32数组并关闭文件。 @param path 输出。 @param values 数据。 */
void save(const std::filesystem::path& path, std::span<const float> values) {
    std::ofstream file(path, std::ios::binary);
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file.write(reinterpret_cast<const char*>(values.data()), static_cast<std::streamsize>(values.size_bytes()));
    file.close();
}
/** @brief 核对GPU实际进程的LLVM23运行库和客户端映像。 */
void runtime_identity() {
    std::error_code error;
    engine::test::verify_runtime_providers(KS_EXPECTED_LLVM_ROOT, stdout, "runtime ");
    for (uint32_t i = 0; i < _dyld_image_count(); ++i) {
        if (const auto* path = _dyld_get_image_name(i)) {
            std::println("image={}", path);
        }
    }
}
/** @brief 验证量化块、区间、所有权、预算及提交前/后失败语义。 @param library 固定离线库。 */
void unit(const std::filesystem::path& library) {
    auto gpu = take(gpu::MetalMatvec::create(library));
    std::println("device={}", gpu.device_name());
    uint32_t random = 498173;
    const auto next = [&] {
        random = random * 1664525u + 1013904223u;
        return random;
    };
    for (const auto type : {DType::q8_0, DType::q4_k, DType::q5_k, DType::q6_k}) {
        const auto info = type_info(type);
        for (size_t blocks : {1, 2, 3, 7}) {
            const size_t columns = info.block_elements * blocks, stride = info.block_bytes * blocks;
            std::vector<float> input(columns);
            for (auto& x : input) {
                x = float(int(next() % 4096) - 2048) / 256.f;
            }
            std::vector<std::byte> bytes(1 + 4 * stride);
            for (auto& b : bytes) {
                b = std::byte(next() >> 24);
            }
            for (size_t block = 0; block < 4 * blocks; ++block) {
                const size_t offset = 1 + block * info.block_bytes;
                const auto scale = [&](size_t at) {
                    bytes[offset + at] = std::byte{0};
                    bytes[offset + at + 1] = std::byte(block % 2 ? 0xbc : 0x3c);
                };
                scale(type == DType::q6_k ? 208 : 0);
                if (type == DType::q4_k || type == DType::q5_k) {
                    scale(2);
                }
            }
            const auto raw = std::span(bytes).subspan(1);
            const auto expected = take(cpu::matvec_q8(type, raw, 4, columns, input, cpu::Q8Reduction::packed));
            auto matrix = take(gpu.upload(type, raw, 4, columns));
            exact(take(packed(gpu, matrix, input)), expected, "synthetic packed");
            exact(take(packed(gpu, matrix, input, {1, 2})), std::span(expected).subspan(1, 2), "row interval");
            require(!gpu.evaluate(matrix, input) && !packed(gpu, matrix, input, {4, 0}) &&
                        !packed(gpu, matrix, input, {1, 4}) && !gpu.failed(),
                    ErrorCode::numerical,
                    "invalid packed operation poisoned state");
            auto nonfinite = input;
            nonfinite[0] = INFINITY;
            require(!packed(gpu, matrix, nonfinite) && !gpu.failed(), ErrorCode::numerical, "nonfinite input poison");
            auto other = take(gpu::MetalMatvec::create(library));
            require(!packed(other, matrix, input) && !other.failed(), ErrorCode::numerical, "foreign packed matrix");
            require(std::fesetround(FE_DOWNWARD) == 0, ErrorCode::numerical, "set host rounding");
            const auto wrong_rounding = packed(gpu, matrix, input);
            require(std::fesetround(FE_TONEAREST) == 0, ErrorCode::numerical, "restore host rounding");
            require(!wrong_rounding && !gpu.failed(), ErrorCode::numerical, "packed host rounding rejection");
            std::ranges::fill(bytes, std::byte{0xff});
            exact(take(packed(gpu, matrix, input)), expected, "packed upload copy ownership");
        }
        require(gpu.resident_bytes() == 0, ErrorCode::numerical, "quantized resident charge not returned");
        std::vector<std::byte> zero(info.block_bytes);
        require(
            !gpu.upload(type, zero, 1, info.block_elements - 1) && !gpu.failed(), ErrorCode::numerical, "block shape");
        const auto scale_offset = type == DType::q6_k ? 208 : 0;
        zero[scale_offset + 1] = std::byte{0x7c};
        require(!gpu.upload(type, zero, 1, info.block_elements) && gpu.resident_bytes() == 0 && !gpu.failed(),
                ErrorCode::numerical,
                "nonfinite scale or failed upload charge");
        if (type == DType::q4_k || type == DType::q5_k) {
            zero.assign(info.block_bytes, std::byte{0});
            zero[3] = std::byte{0x7e};
            require(!gpu.upload(type, zero, 1, info.block_elements) && gpu.resident_bytes() == 0 && !gpu.failed(),
                    ErrorCode::numerical,
                    "nonfinite secondary quantized scale");
        }
        zero.assign(info.block_bytes, std::byte{0});
        const uint64_t activation_bytes = type == DType::q8_0 ? 34 : 292;
        auto small = take(gpu::MetalMatvec::create(library, info.block_bytes + activation_bytes + 7));
        auto matrix = take(small.upload(type, zero, 1, info.block_elements));
        const std::vector<float> input(info.block_elements);
        require(!packed(small, matrix, input) && !small.failed(), ErrorCode::numerical, "packed workspace budget");
    }
    {
        const std::array<float, 1> w{1}, x{1};
        auto matrix = take(gpu.upload(DType::f32, std::as_bytes(std::span(w)), 1, 1));
        require(!packed(gpu, matrix, x) && !gpu.failed(), ErrorCode::numerical, "floating matrix packed acceptance");
    }
    {
        std::vector<std::byte> w(210, std::byte{0xff});
        w[208] = std::byte{0xff};
        w[209] = std::byte{0x7b};
        auto broken = take(gpu::MetalMatvec::create(library));
        auto matrix = take(broken.upload(DType::q6_k, w, 1, 256));
        const std::array<float, 1> one{1};
        auto floating = take(broken.upload(DType::f32, std::as_bytes(std::span(one)), 1, 1));
        const std::vector<float> input(256, std::numeric_limits<float>::max());
        require(!packed(broken, matrix, input) && broken.failed(),
                ErrorCode::numerical,
                "submitted packed numerical failure");
        require(!broken.upload(DType::q6_k, w, 1, 256), ErrorCode::numerical, "poisoned upload accepted");
        require(!broken.evaluate(floating, one), ErrorCode::numerical, "packed failure did not isolate floating path");
    }
    std::println("PASS packed GPU shape/range/ownership/budget/input and submitted-failure contracts");
}
/** @brief 穷尽全部有限F16尺度，包含正负非正规数和有符号零。 @param library 离线库。 @return 全部实际输出。 */
std::vector<float> half_scales(const std::filesystem::path& library) {
    constexpr size_t rows = 63488;
    std::vector<std::byte> weights(rows * 34);
    size_t row = 0;
    for (uint32_t bits = 0; bits <= 0xffffu; ++bits) {
        if ((bits & 0x7c00u) == 0x7c00u) {
            continue;
        }
        weights[row * 34] = std::byte(bits & 255);
        weights[row * 34 + 1] = std::byte(bits >> 8);
        weights[row * 34 + 2] = std::byte{1};
        ++row;
    }
    require(row == rows, ErrorCode::numerical, "finite half scale count");
    std::array<float, 32> input{};
    input[0] = 127;
    auto gpu = take(gpu::MetalMatvec::create(library));
    auto matrix = take(gpu.upload(DType::q8_0, weights, rows, 32));
    const auto expected = take(cpu::matvec_q8(DType::q8_0, weights, rows, 32, input, cpu::Q8Reduction::packed));
    auto actual = take(packed(gpu, matrix, input));
    exact(actual, expected, "all finite F16 scales");
    std::println("PASS packed GPU all63488 finite F16 scales including subnormals byte exact");
    return actual;
}
/** @brief 比较外部CPU_REPACK全部192例输出与GPU结果。 @param library 离线库。 @param path 夹具。
 * @param ktypes 是否K型夹具。 @return 按案例顺序连接的完整实际输出。 */
std::vector<float> reference(const std::filesystem::path& library, const std::filesystem::path& path, bool ktypes) {
    std::ifstream file(path, std::ios::binary);
    require(bool(file), ErrorCode::io, "quantized fixture missing");
    const std::vector<char> raw((std::istreambuf_iterator<char>(file)), {});
    const auto expected_sha = ktypes ? "0e7545a6197cd4ee49e0538cbe28b0e8d4cfcdadafc3550d22490d5d7023048d"
                                     : "3904fe7ef70db2a1ace859076bd5810f08a92df9ff832897195a074d41b7caad";
    require(
        digest(std::as_bytes(std::span(raw))) == expected_sha, ErrorCode::invalid_format, "quantized fixture identity");
    file.clear();
    file.seekg(0);
    const auto magic = read<char>(file, 8);
    require(std::string(magic.begin(), magic.end()) == (ktypes ? "KPACK001" : "Q8PK0001"),
            ErrorCode::invalid_format,
            "quantized fixture magic");
    const auto count = read<uint32_t>(file, 1)[0];
    require(count == (ktypes ? 120u : 72u), ErrorCode::invalid_format, "quantized fixture case count");
    auto gpu = take(gpu::MetalMatvec::create(library));
    size_t values = 0;
    std::vector<float> full;
    for (size_t i = 0; i < count; ++i) {
        const auto h = read<uint32_t>(file, ktypes ? 3 : 2);
        const auto type = ktypes ? std::array{DType::q4_k, DType::q5_k, DType::q6_k}.at(h[0]) : DType::q8_0;
        const size_t columns = h[ktypes ? 1 : 0], rows = h[ktypes ? 2 : 1];
        const auto info = type_info(type);
        require(columns > 0 && columns <= 8192 && columns % info.block_elements == 0 && rows == (ktypes ? 16 : 12),
                ErrorCode::invalid_format,
                "quantized fixture shape");
        const auto input = read<float>(file, columns);
        const auto weights = read<std::byte>(file, rows * (columns / info.block_elements) * info.block_bytes);
        const auto expected = read<float>(file, rows);
        auto matrix = take(gpu.upload(type, weights, rows, columns));
        const auto actual = take(packed(gpu, matrix, input));
        exact(actual, expected, std::format("fixture{} type{}", i, type_info(type).name));
        full.insert(full.end(), actual.begin(), actual.end());
        for (uint64_t n : {1, 3}) {
            exact(take(packed(gpu, matrix, input, {1, n})), std::span(expected).subspan(1, n), "fixture subset");
        }
        values += rows;
    }
    require(file.peek() == std::char_traits<char>::eof() && gpu.resident_bytes() == 0,
            ErrorCode::invalid_format,
            "quantized fixture trailing data or leaked charge");
    std::println(
        "PASS packed GPU external {} cases={} complete_values={} byte exact", ktypes ? "K" : "Q8_0", count, values);
    return full;
}
/** @brief 读取固定长度有限F32原始文件。 @param path 路径。 @param count 长度。 @return 数组。 */
std::vector<float> finite_file(const std::filesystem::path& path, size_t count) {
    require(
        std::filesystem::file_size(path) == count * sizeof(float), ErrorCode::invalid_format, "head input byte count");
    std::ifstream file(path, std::ios::binary);
    const auto values = read<float>(file, count);
    require(std::ranges::all_of(values, [](float x) { return std::isfinite(x); }),
            ErrorCode::numerical,
            "head input nonfinite");
    return values;
}
/** @brief 验证真实Qwen完整Q6_K词表投影。 @param library 离线库。 @param model GGUF。
 * @param input_path 2048维归一化输入。 @param expected_path 完整248320维参考。
 * @param output 新目录。 */
void head(const std::filesystem::path& library, const std::filesystem::path& model,
          const std::filesystem::path& input_path, const std::filesystem::path& expected_path,
          const std::filesystem::path& output) {
    require(!std::filesystem::exists(output), ErrorCode::invalid_argument, "head output already exists");
    const auto input = finite_file(input_path, 2048), expected = finite_file(expected_path, 248320);
    const auto container = take(read_gguf(model));
    const auto& weight = container.tensors.at("output.weight");
    require(weight.dtype == DType::q6_k && weight.shape == std::vector<uint64_t>{2048, 248320},
            ErrorCode::invalid_format,
            "head Q6_K physical shape");
    auto gpu = take(gpu::MetalMatvec::create(library));
    auto matrix = take(gpu.upload(weight.dtype, weight.data(), 248320, 2048));
    require(std::filesystem::create_directory(output), ErrorCode::io, "head output create");
    std::vector<float> values;
    for (size_t repeat = 0; repeat < 4; ++repeat) {
        values = take(packed(gpu, matrix, input));
        exact(values, expected, "real complete Q6_K head");
        save(output / std::format("logits-repeat-{}.f32", repeat), values);
    }
    save(output / "logits.f32", values);
    const auto text = std::format(
        "{{\"rows\":248320,\"columns\":2048,\"dtype\":\"q6_k\",\"iterations\":4,\"weight_bytes\":{},"
        "\"input_sha256\":\"{}\",\"reference_logits_sha256\":\"{}\",\"gpu_logits_sha256\":\"{}\","
        "\"all_rows_byte_exact\":true,\"cpu_activation_quantization\":{}{},\"whole_model_acceptance\":false}}\n",
        weight.bytes,
        digest(std::as_bytes(std::span(input))),
        digest(std::as_bytes(std::span(expected))),
        digest(std::as_bytes(std::span(values))),
        cpu_activation,
        resident_metadata);
    std::ofstream manifest(output / "manifest.pending");
    manifest.exceptions(std::ios::badbit | std::ios::failbit);
    manifest.write(text.data(), static_cast<std::streamsize>(text.size()));
    manifest.close();
    std::filesystem::rename(output / "manifest.pending", output / "manifest.json");
    std::println("PASS packed GPU real Q6_K head full248320 rows byte exact repeats=4");
}
/** @brief 保存全部外部夹具和有限F16尺度的GPU结果。 @param library 离线库。 @param k K型夹具。
 * @param q8 Q8_0夹具。 @param output 新目录。 */
void capture(const std::filesystem::path& library, const std::filesystem::path& k, const std::filesystem::path& q8,
             const std::filesystem::path& output) {
    require(!std::filesystem::exists(output), ErrorCode::invalid_argument, "quantized capture exists");
    require(std::filesystem::create_directory(output), ErrorCode::io, "quantized capture directory");
    unit(library);
    save(output / "finite-half-scales.f32", half_scales(library));
    save(output / "k-gpu.f32", reference(library, k, true));
    save(output / "q8-gpu.f32", reference(library, q8, false));
    std::ofstream manifest(output / "manifest.pending");
    manifest.exceptions(std::ios::badbit | std::ios::failbit);
    const auto text = std::format(
        "{{\"k_cases\":120,\"q8_cases\":72,\"k_values\":1920,\"q8_values\":864,"
        "\"finite_half_scales\":63488,\"cpu_activation_quantization\":{}{},\"all_compared_byte_exact\":true,"
        "\"whole_model_acceptance\":false}}\n",
        cpu_activation,
        resident_metadata);
    manifest.write(text.data(), static_cast<std::streamsize>(text.size()));
    manifest.close();
    std::filesystem::rename(output / "manifest.pending", output / "manifest.json");
}
} // namespace
/** @brief 执行真实GPU与外部比较。 @param argc 数量。 @param argv LIBRARY [K_FIXTURE Q8_FIXTURE]，或
 * LIBRARY --head MODEL INPUT EXPECTED NEW_OUTPUT，或LIBRARY --reference K Q8 NEW_OUTPUT。 @return 成功零。 */
int main(int argc, char** argv) {
    try {
        static_assert(std::endian::native == std::endian::little);
        require(std::signal(SIGPIPE, SIG_IGN) != SIG_ERR, ErrorCode::io, "quantized signal setup");
        if (argc == 7 && std::string_view(argv[2]) == "--head") {
            head(argv[1], argv[3], argv[4], argv[5], argv[6]);
        } else if (argc == 6 && std::string_view(argv[2]) == "--reference") {
            capture(argv[1], argv[3], argv[4], argv[5]);
        } else {
            require(argc == 2 || argc == 4,
                    ErrorCode::invalid_argument,
                    "Expected LIBRARY [K_FIXTURE Q8_FIXTURE], or LIBRARY --head MODEL INPUT EXPECTED NEW_OUTPUT");
            unit(argv[1]);
            half_scales(argv[1]);
            if (argc == 4) {
                reference(argv[1], argv[2], true);
                reference(argv[1], argv[3], false);
            }
        }
        runtime_identity();
        return 0;
    }
    catch (const std::exception& error) {
        std::println(stderr, "{}", error.what());
        return 1;
    }
}
#pragma clang diagnostic pop
