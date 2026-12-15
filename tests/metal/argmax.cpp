/** @file
 * @brief 设备argmax的分块边界、并列、IEEE非正规/零、预算/归属及缺任一入口拒绝验证。 */
#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <fstream>
#include <print>
#include "kernstride/metal_matvec.hpp"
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
/** @brief 检查。 @param c 条件。 @param m 描述。 */
void check(bool c, std::string_view m) {
    require(c, ErrorCode::numerical, m);
}
/** @brief 分类拒绝。 @tparam T 类型。 @param r 结果。 @param code 分类。 */
template <class T>
void rejected(Result<T> r, ErrorCode code) {
    check(!r && r.error().code == code, "Argmax rejection code");
}
/** @brief 输入计划。 @return 全部原始位。 */
std::vector<std::vector<float>> plan() {
    std::vector<std::vector<float>> out;
    uint32_t state = 0x67193f25;
    for (uint32_t n : {1u,   2u,   3u,   31u,  32u,  63u,   64u,   65u,   127u,    128u,    129u,   255u,
                       256u, 257u, 511u, 512u, 513u, 1023u, 1024u, 1025u, 248319u, 248320u, 248321u}) {
        for (uint32_t pattern = 0; pattern < 7; ++pattern) {
            std::vector<float> x(n);
            for (uint32_t i = 0; i < n; ++i) {
                switch (pattern) {
                case 0:
                    x[i] = float(int((i * 137 + n * 29) % 521) - 260) / 16;
                    break;
                case 1:
                    x[i] = std::bit_cast<float>(i % 2 ? 0x80000000u : 0u);
                    break;
                case 2:
                    x[i] = std::bit_cast<float>(0x80000001u + i % 127);
                    break;
                case 3:
                    do {
                        state = state * 1664525u + 1013904223u;
                    }
                    while ((state & 0x7f800000u) == 0x7f800000u);
                    x[i] = std::bit_cast<float>(state);
                    break;
                case 4:
                    x[i] = -1;
                    break;
                case 5:
                    x[i] = std::bit_cast<float>(i % 2 ? 0x80800000u : 0x80000001u);
                    break;
                default:
                    x[i] = 1;
                    break;
                }
            }
            if (pattern == 4) {
                x[0] = x[n / 2] = x[n - 1] = std::bit_cast<float>(0x007fffffu);
            }
            if (pattern == 5) {
                x[n - 1] = std::bit_cast<float>(1u);
            }
            out.push_back(std::move(x));
        }
    }
    return out;
}
/** @brief 写完整原始字节。 @param p 文件。 @param b 数组。 */
void save(const std::filesystem::path& p, std::span<const std::byte> b) {
    std::ofstream f(p, std::ios::binary);
    f.exceptions(std::ios::badbit | std::ios::failbit);
    f.write(reinterpret_cast<const char*>(b.data()), b.size());
    f.close();
}
/** @brief 数值及契约。 @param lib 库。 @param dir 新采集。 @param old 缺入口库列表。 */
void run(const std::filesystem::path& lib, const std::filesystem::path& dir,
         const std::vector<std::filesystem::path>& old) {
    check(!std::filesystem::exists(dir) && std::filesystem::create_directory(dir), "Argmax capture must be new");
    auto gpu = take(gpu::MetalMatvec::create(lib));
    check(gpu.has_argmax_kernel(), "Argmax capability");
    auto cases = plan();
    json::Value::Array result;
    for (size_t c = 0; c < cases.size(); ++c) {
        const auto& x = cases[c];
        uint32_t expected = static_cast<uint32_t>(std::max_element(x.begin(), x.end()) - x.begin());
        auto input = take(gpu.upload_vector(x));
        const auto base = gpu.resident_bytes();
        auto id = take(gpu.argmax(input));
        check(id == expected && !gpu.failed() && gpu.resident_bytes() == base,
              std::format("Argmax case={} id={} cpu={}", c, id, expected));
        auto preserved = take(gpu.download(input));
        check(std::ranges::equal(std::as_bytes(std::span(preserved)), std::as_bytes(std::span(x))),
              "Argmax input preserved");
        save(dir / std::format("case-{}.f32", c), std::as_bytes(std::span(x)));
        result.emplace_back(json::Value::Object{{"index", json::number(uint64_t(c))},
                                                {"size", json::number(uint64_t(x.size()))},
                                                {"id", json::number(uint64_t(id))}});
    }
    gpu::MetalVector empty;
    rejected(gpu.argmax(empty), ErrorCode::invalid_argument);
    auto other = take(gpu::MetalMatvec::create(lib));
    const std::array<float, 4> domain{-0x1p-149f, -0.f, 0.f, 0x1p-149f};
    auto input = take(gpu.upload_vector(domain));
    rejected(other.argmax(input), ErrorCode::invalid_argument);
    for (int mode : {FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO}) {
        check(std::fesetround(mode) == 0, "Argmax set FE");
        auto r = gpu.argmax(input);
        check(std::fesetround(FE_TONEAREST) == 0, "Argmax restore FE");
        check(take(std::move(r)) == 3, "Argmax independent of host FE");
    }
    for (uint64_t n : {1u, 257u}) {
        for (bool enough : {false, true}) {
            const uint64_t base = n * 4, workspace = ((n - 1) / 256 + 1) * 8 + 8;
            auto tight = take(gpu::MetalMatvec::create(lib, base + workspace - (enough ? 0 : 1)));
            auto x = take(tight.upload_vector(std::vector<float>(n, 1)));
            auto r = tight.argmax(x);
            if (enough) {
                check(take(std::move(r)) == 0, "Argmax exact budget success");
            } else {
                rejected(std::move(r), ErrorCode::resource_limit);
            }
            check(!tight.failed() && tight.resident_bytes() == base, "Argmax workspace lifetime");
        }
    }
    for (const auto& library : old) {
        auto legacy = take(gpu::MetalMatvec::create(library));
        auto x = take(legacy.upload_vector(domain));
        check(!legacy.has_argmax_kernel(), "Argmax missing entry capability");
        rejected(legacy.argmax(x), ErrorCode::unsupported);
        check(!legacy.failed() && legacy.resident_bytes() == 16, "Argmax old entry preflight");
    }
    std::ofstream manifest(dir / "manifest.json");
    manifest.exceptions(std::ios::badbit | std::ios::failbit);
    manifest << json::dump(
                    json::Value(json::Value::Object{{"schema", json::Value("argmax-f32-bits-v1")},
                                                    {"cases", json::Value(result)},
                                                    {"missing_entry_libraries", json::number(uint64_t(old.size()))},
                                                    {"nonfinite_gpu_status_injection", json::Value(false)},
                                                    {"whole_model_acceptance", json::Value(false)}}))
             << '\n';
    manifest.close();
    std::println(
        "PASS argmax cases={} IEEE/tie/FE/input-preserved/workspace/missing-entry={}", cases.size(), old.size());
}
} // namespace
/** @brief 执行组件。 @param argc 参数数。 @param argv LIB NEW_CAPTURE OLD_LIB [NO_TILES_LIB NO_FINAL_LIB]。 @return
 * 成功0。 */
int main(int argc, char** argv) {
    try {
        check(argc == 4 || argc == 6, "Expected LIB NEW_CAPTURE OLD_LIB [NO_TILES_LIB NO_FINAL_LIB]");
        std::vector<std::filesystem::path> old;
        for (int i = 3; i < argc; ++i) {
            old.emplace_back(argv[i]);
        }
        run(argv[1], argv[2], old);
        test::gpu_runtime_identity(KS_EXPECTED_LLVM_ROOT);
        return 0;
    }
    catch (const std::exception& e) {
        std::println(stderr, "{}", e.what());
        return 1;
    }
}
