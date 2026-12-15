/** @file
 * @brief 嵌入行读取的完整BF16有限域、F32边界、常驻串接和所有权/预算检查。
 */
#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <cstring>
#include <format>
#include <fstream>
#include <limits>
#include <print>
#include "kernstride/metal_matvec.hpp"
#include "runtime.hpp"

namespace {
using namespace engine;
/** @brief 提取成功结果。 @tparam T 值类型。 @param value 结果。 @return 所有权转移后的值。 */
template <class T>
T take(Result<T> value) {
    if (!value) {
        fail(value.error().code, value.error().message);
    }
    return std::move(*value);
}
/** @brief 不经过浮点比较地检查全部原始位。 @param own 实际值。 @param expected 期望位模式。 */
void exact(std::span<const float> own, std::span<const uint32_t> expected) {
    require(own.size() == expected.size(), ErrorCode::numerical, "embedding full row size differs");
    for (size_t i = 0; i < own.size(); ++i) {
        require(std::bit_cast<uint32_t>(own[i]) == expected[i],
                ErrorCode::numerical,
                std::format("embedding bit mismatch {} actual {:08x} expected {:08x}",
                            i,
                            std::bit_cast<uint32_t>(own[i]),
                            expected[i]));
    }
}
/** @brief 完整BF16有限位域按多行读取，覆盖两种零、次正规数、符号和最大有限值。
 * @param library 离线库。
 * @param capture 可空的结果采集目录；为空时不写文件。
 */
void bf16_domain(const std::filesystem::path& library, const std::filesystem::path& capture) {
    std::ofstream output_file;
    if (!capture.empty()) {
        output_file.open(capture / "bf16.f32", std::ios::binary);
    }
    auto device = take(gpu::MetalMatvec::create(library));
    require(device.has_embedding_kernel(), ErrorCode::unsupported, "new embedding kernel required");
    std::vector<uint16_t> bits;
    std::vector<uint32_t> expected;
    for (uint32_t b = 0; b <= UINT16_MAX; ++b) {
        if ((b & 0x7f80) != 0x7f80) {
            bits.push_back(uint16_t(b));
            expected.push_back(b << 16);
        }
    }
    require(bits.size() == 65280, ErrorCode::numerical, "BF16 finite domain inventory");
    {
        // 故意使用未对齐的主机字节视图，上传后覆盖源内存，证明设备权重不借用源数据。
        std::vector<std::byte> unaligned(bits.size() * 2 + 1);
        std::memcpy(unaligned.data() + 1, bits.data(), bits.size() * 2);
        auto matrix = take(device.upload(DType::bf16, std::span(unaligned).subspan(1), 3, 21760));
        std::ranges::fill(unaligned, std::byte{});
        for (uint64_t row : {2, 0, 1}) {
            auto output = take(device.embedding(matrix, row));
            const auto downloaded = take(device.download(output));
            exact(downloaded, std::span(expected).subspan(row * 21760, 21760));
            if (!capture.empty()) {
                output_file.write(reinterpret_cast<const char*>(downloaded.data()), downloaded.size() * sizeof(float));
                require(bool(output_file), ErrorCode::io, "embedding BF16 capture write");
            }
        }
        require(device.resident_bytes() == bits.size() * 2, ErrorCode::numerical, "embedding BF16 output leak");
    }
    require(device.resident_bytes() == 0, ErrorCode::numerical, "embedding BF16 matrix leak");
    if (!capture.empty()) {
        output_file.close();
        require(bool(output_file), ErrorCode::io, "embedding BF16 capture close");
    }
    std::println("PASS embedding complete finite BF16 domain values=65280 /unaligned upload/source copy/all rows");
}
/** @brief 测试F32边界、尾线程、首中末行、重复读取及输出独立性。 @param library 离线库。
 * @param capture 可空的结果采集目录；为空时不写文件。 */
void f32_domain(const std::filesystem::path& library, const std::filesystem::path& capture) {
    std::ofstream output_file;
    if (!capture.empty()) {
        output_file.open(capture / "f32.f32", std::ios::binary);
    }
    auto device = take(gpu::MetalMatvec::create(library));
    constexpr std::array<uint32_t, 18> edges{0,
                                             0x80000000,
                                             1,
                                             0x80000001,
                                             0x007fffff,
                                             0x807fffff,
                                             0x00800000,
                                             0x80800000,
                                             0x3f800000,
                                             0xbf800000,
                                             0x3f7fffff,
                                             0xbf7fffff,
                                             0x3f800001,
                                             0xbf800001,
                                             0x7f7fffff,
                                             0xff7fffff,
                                             0x33800000,
                                             0xb3800000};
    size_t cases = 0, values = 0;
    for (size_t columns : {1, 3, 31, 63, 64, 65, 128, 2560, 4097}) {
        std::vector<uint32_t> bits(columns * 7);
        for (size_t i = 0; i < bits.size(); ++i) {
            bits[i] = edges[(i + i / columns) % edges.size()];
        }
        auto matrix = take(device.upload(DType::f32, std::as_bytes(std::span(bits)), 7, columns));
        auto first = take(device.embedding(matrix, 0));
        for (uint64_t row : {6, 3, 0, 6}) {
            auto output = take(device.embedding(matrix, row));
            const auto downloaded = take(device.download(output));
            exact(downloaded, std::span(bits).subspan(row * columns, columns));
            if (!capture.empty()) {
                output_file.write(reinterpret_cast<const char*>(downloaded.data()), downloaded.size() * sizeof(float));
                require(bool(output_file), ErrorCode::io, "embedding F32 capture write");
            }
            ++cases;
            values += columns;
        }
        exact(take(device.download(first)), std::span(bits).first(columns));
    }
    require(device.resident_bytes() == 0 && !device.failed(), ErrorCode::numerical, "embedding F32 charge leak");
    if (!capture.empty()) {
        output_file.close();
        require(bool(output_file), ErrorCode::io, "embedding F32 capture close");
    }
    std::println(
        "PASS embedding F32 complete bits cases={} values={} /tail widths/first middle last/independent outputs",
        cases,
        values);
}
/** @brief 嵌入直接连接RMS及投影，只下载最终F32。 @param library 离线库。 */
void chain(const std::filesystem::path& library) {
    auto device = take(gpu::MetalMatvec::create(library));
    {
        std::array<float, 3 * 64> embeddings{};
        std::array<float, 64 * 64> projection{};
        for (size_t i = 0; i < embeddings.size(); ++i) {
            embeddings[i] = float(int(i % 17) - 8) / 8;
        }
        for (size_t i = 0; i < 64; ++i) {
            projection[i * 64 + i] = 1;
        }
        auto table = take(device.upload(DType::f32, std::as_bytes(std::span(embeddings)), 3, 64));
        auto matrix = take(device.upload(DType::f32, std::as_bytes(std::span(projection)), 64, 64));
        auto row = take(device.embedding(table, 2));
        auto norm = take(device.rms_norm(row, nullptr, {1e-6f, tensor::RmsMath::sequential_f32}));
        auto out = take(device.project(matrix, norm));
        const auto expected =
            take(cpu::rms_norm(std::span(embeddings).subspan(128), {}, 1e-6f, cpu::Gain::none, cpu::RmsReduction::f32));
        std::vector<uint32_t> bits;
        for (float x : expected) {
            bits.push_back(std::bit_cast<uint32_t>(x));
        }
        exact(take(device.download(out)), bits);
    }
    require(device.resident_bytes() == 0, ErrorCode::numerical, "embedding resident chain leak");
    std::println("PASS embedding->RMS->projection /only final F32 download/all charges returned");
}
/** @brief 检查范围/格式/移动/所有权、精确预算和舍入无关性。 @param library 新库。 @param old 可选旧库。 */
void contracts(const std::filesystem::path& library, const std::filesystem::path& old) {
    const std::array<uint32_t, 3> input{1, 0x80000000, 0x7f7fffff};
    auto device = take(gpu::MetalMatvec::create(library));
    auto matrix = take(device.upload(DType::f32, std::as_bytes(std::span(input)), 1, 3));
    auto other = take(gpu::MetalMatvec::create(library));
    auto foreign = take(other.upload(DType::f32, std::as_bytes(std::span(input)), 1, 3));
    require(!device.embedding(matrix, 1) && !device.embedding(matrix, UINT64_MAX) && !device.embedding({}, 0) &&
                !device.embedding(foreign, 0) && !device.failed() && device.resident_bytes() == 12,
            ErrorCode::numerical,
            "embedding preflight damaged ownership/budget");
    std::array<std::byte, 34> packed{};
    auto quantized = take(device.upload(DType::q8_0, packed, 1, 32));
    const auto denied = device.embedding(quantized, 0);
    require(!denied && denied.error().code == ErrorCode::unsupported && !device.failed(),
            ErrorCode::numerical,
            "embedding packed format refusal");
    const int rounding = std::fegetround();
    require(std::fesetround(FE_UPWARD) == 0, ErrorCode::unsupported, "embedding set rounding");
    auto rounding_output = device.embedding(matrix, 0);
    require(std::fesetround(rounding) == 0, ErrorCode::unsupported, "embedding restore rounding");
    exact(take(device.download(take(std::move(rounding_output)))), input);
    auto moved = std::move(device);
    require(!device.embedding(matrix, 0) && !device.has_embedding_kernel(),
            ErrorCode::numerical,
            "embedding moved executor");
    auto moved_weight = std::move(matrix);
    require(!moved.embedding(matrix, 0), ErrorCode::numerical, "embedding moved matrix");
    exact(take(moved.download(take(moved.embedding(moved_weight, 0)))), input);
    for (uint64_t budget : {27, 28}) {
        auto small = take(gpu::MetalMatvec::create(library, budget));
        auto weight = take(small.upload(DType::f32, std::as_bytes(std::span(input)), 1, 3));
        auto output = small.embedding(weight, 0);
        if (budget == 27) {
            require(!output && output.error().code == ErrorCode::resource_limit && !small.failed() &&
                        small.resident_bytes() == 12,
                    ErrorCode::numerical,
                    "embedding status-inclusive budget refusal");
        } else {
            exact(take(small.download(take(std::move(output)))), input);
            require(small.resident_bytes() == 12, ErrorCode::numerical, "embedding exact budget output leak");
        }
    }
    gpu::MetalVector survivor;
    {
        auto temporary = take(gpu::MetalMatvec::create(library));
        auto weight = take(temporary.upload(DType::f32, std::as_bytes(std::span(input)), 1, 3));
        survivor = take(temporary.embedding(weight, 0));
    }
    require(survivor.valid() && survivor.size() == 3 && !moved.download(survivor),
            ErrorCode::numerical,
            "embedding output context lifetime");
    if (!old.empty()) {
        auto legacy = take(gpu::MetalMatvec::create(old));
        require(!legacy.has_embedding_kernel(), ErrorCode::invalid_argument, "expected library without embedding");
        auto weight = take(legacy.upload(DType::f32, std::as_bytes(std::span(input)), 1, 3));
        const auto rejected = legacy.embedding(weight, 0);
        require(!rejected && rejected.error().code == ErrorCode::unsupported && !legacy.failed() &&
                    legacy.resident_bytes() == 12,
                ErrorCode::numerical,
                "embedding old library refusal");
    }
    std::println(
        "PASS embedding ownership/move/lifetime/packed refusal/exact budget/status bytes/rounding/old library");
}
} // namespace
/** @brief 执行真实GPU嵌入检查。 @param argc 参数数。
 * @param argv LIBRARY [LEGACY_LIBRARY [NEW_CAPTURE_DIRECTORY]]。 @return 成功零。 */
int main(int argc, char** argv) {
    try {
        require(
            argc >= 2 && argc <= 4, ErrorCode::invalid_argument, "LIBRARY [LEGACY_LIBRARY [NEW_CAPTURE_DIRECTORY]]");
        const auto capture = argc == 4 ? std::filesystem::path(argv[3]) : std::filesystem::path{};
        if (!capture.empty()) {
            require(
                std::filesystem::create_directory(capture), ErrorCode::io, "embedding capture must be a new directory");
        }
        bf16_domain(argv[1], capture);
        f32_domain(argv[1], capture);
        chain(argv[1]);
        contracts(argv[1], argc >= 3 ? std::filesystem::path(argv[2]) : std::filesystem::path{});
        test::gpu_runtime_identity(KS_EXPECTED_LLVM_ROOT);
        return 0;
    }
    catch (const std::exception& error) {
        std::println(stderr, "{}", error.what());
        return 1;
    }
}
