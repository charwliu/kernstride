/** @file
 * @brief Q8_0设备嵌入全有限F16尺度/I8域、契约及真实GGUF首中末行验证。 */
#include <array>
#include <bit>
#include <cfenv>
#include <cstring>
#include <fstream>
#include <print>
#include "kernstride/metal_matvec.hpp"
#include "kernstride/quant.hpp"
#include "runtime.hpp"
namespace {
using namespace engine;
/** @brief 提取成功。 @tparam T 类型。 @param r 结果。 @return 成功值。 */
template <class T>
T take(Result<T> r) {
    if (!r) {
        fail(r.error().code, r.error().message);
    }
    return std::move(*r);
}
/** @brief 检查无值结果。 @param r 结果。 */
void take(Result<void> r) {
    if (!r) {
        fail(r.error().code, r.error().message);
    }
}
/** @brief 检查。 @param c 条件。 @param m 描述。 */
void check(bool c, std::string_view m) {
    require(c, ErrorCode::numerical, m);
}
/** @brief 检查拒绝分类。 @tparam T 类型。 @param r 结果。 @param code 分类。 */
template <class T>
void rejected(Result<T> r, ErrorCode code) {
    check(!r && r.error().code == code, "Q8 embedding rejection code");
}
/** @brief 精确原始位。 @param a 实际。 @param b CPU。 */
void exact(std::span<const float> a, std::span<const float> b) {
    check(a.size() == b.size(), "Q8 embedding shape");
    for (size_t i = 0; i < a.size(); ++i) {
        require(std::bit_cast<uint32_t>(a[i]) == std::bit_cast<uint32_t>(b[i]),
                ErrorCode::numerical,
                std::format("Q8 embedding word={} gpu={:08x} cpu={:08x}",
                            i,
                            std::bit_cast<uint32_t>(a[i]),
                            std::bit_cast<uint32_t>(b[i])));
    }
}
/** @brief 写完整数组。 @param path 文件。 @param data 字节。 */
void save(const std::filesystem::path& path, std::span<const std::byte> data) {
    std::ofstream f(path, std::ios::binary);
    f.exceptions(std::ios::badbit | std::ios::failbit);
    f.write(reinterpret_cast<const char*>(data.data()), data.size());
    f.close();
}
/** @brief 全63488有限F16编码各配全部256个I8码，单行完整覆盖。 @param library 库。 @param out 新采集。 @param old 旧库。
 * @param model 可空真实GGUF。 */
void run(const std::filesystem::path& library, const std::filesystem::path& out, const std::filesystem::path& old,
         const std::filesystem::path& model) {
    check(!std::filesystem::exists(out) && std::filesystem::create_directory(out), "Q8 capture must be new");
    auto gpu = take(gpu::MetalMatvec::create(library));
    check(gpu.has_q8_embedding_kernel(), "Q8 embedding capability");
    constexpr uint64_t scales = 63488, columns = scales * 256;
    std::vector<std::byte> raw;
    raw.reserve(scales * 8 * 34);
    for (uint32_t half = 0; half < 65536; ++half) {
        if ((half & 0x7c00) == 0x7c00) {
            continue;
        }
        for (uint32_t block = 0; block < 8; ++block) {
            raw.push_back(std::byte(half & 255));
            raw.push_back(std::byte(half >> 8));
            for (uint32_t j = 0; j < 32; ++j) {
                raw.push_back(std::byte(block * 32 + j));
            }
        }
    }
    check(raw.size() == scales * 8 * 34, "Q8 full Cartesian domain plan");
    {
        auto matrix = take(gpu.upload(DType::q8_0, raw, 1, columns));
        auto result = take(gpu.embedding_q8_0(matrix, 0));
        auto actual = take(gpu.download(result));
        std::vector<float> expected(columns);
        take(cpu::decode(DType::q8_0, raw, expected));
        exact(actual, expected);
        save(out / "full-domain.q8_0", raw);
        save(out / "full-domain.f32", std::as_bytes(std::span(actual)));
        rejected(gpu.embedding(matrix, 0), ErrorCode::unsupported);
        rejected(gpu.embedding_q8_0(matrix, 1), ErrorCode::bounds);
        rejected(gpu.embedding_q8_0(matrix, UINT64_MAX), ErrorCode::bounds);
        auto foreign = take(gpu::MetalMatvec::create(library));
        rejected(foreign.embedding_q8_0(matrix, 0), ErrorCode::invalid_argument);
        for (int mode : {FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO}) {
            check(std::fesetround(mode) == 0, "Q8 set FE");
            auto r = gpu.embedding_q8_0(matrix, 0);
            check(std::fesetround(FE_TONEAREST) == 0, "Q8 restore FE");
            rejected(std::move(r), ErrorCode::unsupported);
        }
        check(!gpu.failed(), "Q8 preflight health");
    }
    check(gpu.resident_bytes() == 0, "Q8 full-domain temporary release");
    const std::array<float, 1> one{1};
    auto f32 = take(gpu.upload(DType::f32, std::as_bytes(std::span(one)), 1, 1));
    rejected(gpu.embedding_q8_0(f32, 0), ErrorCode::unsupported);
    for (uint64_t budget : {165u, 166u}) {
        auto tight = take(gpu::MetalMatvec::create(library, budget));
        const std::vector<std::byte> zero(34);
        auto m = take(tight.upload(DType::q8_0, zero, 1, 32));
        {
            auto r = tight.embedding_q8_0(m, 0);
            if (budget == 165) {
                rejected(std::move(r), ErrorCode::resource_limit);
            } else {
                check(bool(r) && tight.resident_bytes() == 162, "Q8 exact workspace success");
            }
        }
        check(!tight.failed() && tight.resident_bytes() == 34, "Q8 exact budget release");
    }
    for (uint16_t half : {uint16_t(0x7c00), uint16_t(0xfc00), uint16_t(0x7e00)}) {
        std::array<std::byte, 34> b{};
        std::memcpy(b.data(), &half, 2);
        rejected(gpu.upload(DType::q8_0, b, 1, 32), ErrorCode::numerical);
    }
    if (!old.empty()) {
        auto legacy = take(gpu::MetalMatvec::create(old));
        std::vector<std::byte> zero(34);
        auto m = take(legacy.upload(DType::q8_0, zero, 1, 32));
        check(!legacy.has_q8_embedding_kernel(), "Q8 old kernel absent");
        rejected(legacy.embedding_q8_0(m, 0), ErrorCode::unsupported);
        check(!legacy.failed() && legacy.resident_bytes() == 34, "Q8 old refusal state");
    }
    json::Value::Array rows;
    if (!model.empty()) {
        auto c = take(read_gguf(model));
        const auto& t = c.tensors.at("token_embd.weight");
        check(t.dtype == DType::q8_0 && t.shape == std::vector<uint64_t>{2048, 248320},
              "Qwen original embedding identity");
        auto m = take(gpu.upload(t.dtype, t.data(), 248320, 2048));
        const uint64_t stride = 2048 / 32 * 34;
        for (uint64_t row : {0u, 124160u, 248319u, 248045u}) {
            auto actual = take(gpu.download(take(gpu.embedding_q8_0(m, row))));
            std::vector<float> expected(2048);
            auto bytes = t.data().subspan(row * stride, stride);
            take(cpu::decode(t.dtype, bytes, expected));
            exact(actual, expected);
            save(out / std::format("model-row-{}.q8_0", row), bytes);
            save(out / std::format("model-row-{}.f32", row), std::as_bytes(std::span(actual)));
            rows.emplace_back(json::Value::Object{{"row", json::number(row)},
                                                  {"file_offset", json::number(t.offset + row * stride)}});
        }
    }
    std::ofstream manifest(out / "manifest.json");
    manifest.exceptions(std::ios::badbit | std::ios::failbit);
    manifest << json::dump(json::Value(json::Value::Object{{"schema", json::Value("embedding-q8-full-domain-v1")},
                                                           {"finite_half_scales", json::number(scales)},
                                                           {"i8_codes", json::number(uint64_t(256))},
                                                           {"output_values", json::number(columns)},
                                                           {"model_rows", json::Value(rows)},
                                                           {"gpu_nonfinite_status_injection", json::Value(false)},
                                                           {"whole_model_acceptance", json::Value(false)}}))
             << '\n';
    manifest.close();
    std::println(
        "PASS Q8 embedding full-domain={} real_rows={} FE/ownership/type/row/budget/legacy", columns, rows.size());
}
} // namespace
/** @brief 运行独立组件。 @param argc 参数数。 @param argv LIB NEW_CAPTURE OLD_LIB [MODEL]。 @return 成功0。 */
int main(int argc, char** argv) {
    try {
        check(argc == 4 || argc == 5, "Expected LIB NEW_CAPTURE OLD_LIB [MODEL]");
        run(argv[1], argv[2], argv[3], argc == 5 ? std::filesystem::path(argv[4]) : std::filesystem::path{});
        test::gpu_runtime_identity(KS_EXPECTED_LLVM_ROOT);
        return 0;
    }
    catch (const std::exception& e) {
        std::println(stderr, "{}", e.what());
        return 1;
    }
}
