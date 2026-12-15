/** @file
 * @brief 独立128位整数oracle验证两库F16单次舍入wrapper；仅显式运行设备，不读取模型。
 */
#include <array>
#include <bit>
#include <boost/ut.hpp>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <print>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include "kernstride/metal_matvec.hpp"

#pragma STDC FENV_ACCESS ON
namespace {
using namespace engine;
using namespace boost::ut;
namespace g = graph;
namespace fs = std::filesystem;
__extension__ typedef __int128 I128;          ///< 有符号精确乘加格点，绝不左移负值。
__extension__ typedef unsigned __int128 U128; ///< 非负舍入商余数。
using Triple = std::array<uint16_t, 3>;       ///< 原F16三元组，保存时无结构体padding。
constexpr uint32_t canary = 0xa5a5a5a5u;      ///< 不属于kernel绑定范围的尾哨兵。
static_assert(sizeof(Triple) == 6 && std::endian::native == std::endian::little);
/** @brief 保留公开API原错误。 @tparam T 类型。 @param r 原结果。 @return 拥有值。 */
template <class T>
T take(Result<T> r) {
    if (!r) {
        fail_owned(std::move(r).error());
    }
    return std::move(*r);
}
/** @brief 完整U32字节副本。 @param v 原字。 @return 拥有字节。 */
std::vector<std::byte> bytes(std::span<const uint32_t> v) {
    const auto b = std::as_bytes(v);
    return {b.begin(), b.end()};
}
/** @brief 不覆盖原件。 @param path 新路径。 @param data 完整字节。 */
void save(const fs::path& path, std::span<const std::byte> data) {
    std::ofstream f(path, std::ios::binary | std::ios::out | std::ios::noreplace);
    f.exceptions(std::ios::failbit | std::ios::badbit);
    f.write(reinterpret_cast<const char*>(data.data()), std::streamsize(data.size()));
    f.close();
}
/** @brief 有限F16按2^-24格点精确解码。 @param h 原位。 @return 带符号整数。 */
int64_t units(uint16_t h) {
    const uint32_t exponent = (h >> 10) & 31u, fraction = h & 1023u;
    const int64_t magnitude = exponent ? int64_t(1024 + fraction) << (exponent - 1) : fraction;
    return h & 0x8000u ? -magnitude : magnitude;
}
/** @brief 展开有限F16为精确F32，零符号单独保留。 @param h 原位。 @return F32位。 */
uint32_t expand(uint16_t h) {
    return (h & 0x7fffu) ? std::bit_cast<uint32_t>(std::ldexp(float(units(h)), -24)) : uint32_t(h) << 16;
}
/** @brief 非负宽整数的右移RNE。 @param n 原值。 @param shift 丢弃位数。 @return 舍入整数。 */
U128 rne(U128 n, unsigned shift) {
    if (!shift) {
        return n;
    }
    const U128 q = n >> shift, tail = n & ((U128(1) << shift) - 1), midpoint = U128(1) << (shift - 1);
    return q + U128(tail > midpoint || (tail == midpoint && (q & 1)));
}
/** @brief 精确N*2^-48直接一次舍入F16；不调用生产CPU浮点转换。
 * @param n 精确带符号格点。 @param negative_zero 精确零时的IEEE符号。 @return F16位，溢出为无穷。
 */
uint16_t rounded(I128 n, bool negative_zero) {
    if (!n) {
        return negative_zero ? 0x8000u : 0;
    }
    const uint32_t sign = n < 0 ? 0x8000u : 0;
    const U128 magnitude = U128(n < 0 ? -n : n);
    if (magnitude < (U128(1) << 34)) {
        return uint16_t(sign | uint32_t(rne(magnitude, 24)));
    }
    unsigned high = 0;
    for (U128 x = magnitude; x > 1; x >>= 1) {
        ++high;
    }
    int exponent = int(high) - 48;
    uint32_t significand = uint32_t(rne(magnitude, high - 10));
    if (significand == 2048) {
        significand >>= 1;
        ++exponent;
    }
    return exponent > 15 ? uint16_t(sign | 0x7c00u)
                         : uint16_t(sign | (uint32_t(exponent + 15) << 10) | (significand - 1024));
}
/** @brief 独立整数融合oracle；C乘2^24而非左移负数。
 * @param t 三个有限F16。 @return 单舍入F16，保留正确零符号。
 */
uint16_t oracle(Triple t) {
    const I128 a = units(t[0]), b = units(t[1]), c = units(t[2]);
    const I128 n = a * b + c * I128(U128(1) << 24);
    const bool product_zero = !(t[0] & 0x7fffu) || !(t[1] & 0x7fffu);
    const bool negative_zero = product_zero && !(t[2] & 0x7fffu) && ((t[0] ^ t[1]) & t[2] & 0x8000u);
    return rounded(n, negative_zero);
}
/** @brief 故意先F32舍入的错误对照，volatile禁止乘加合并。
 * @param t 有限F16三元组。 @return 二次舍入F16位。
 */
uint16_t naive(Triple t) {
    volatile float product = std::bit_cast<float>(expand(t[0])) * std::bit_cast<float>(expand(t[1]));
    volatile float sum = product + std::bit_cast<float>(expand(t[2]));
    const uint32_t bits = std::bit_cast<uint32_t>(float(sum)), magnitude = bits & 0x7fffffffu;
    if (!magnitude) {
        return rounded(0, bits >> 31);
    }
    const int shift = int((bits >> 23) & 255u) - 102;
    const U128 mantissa = (bits & 0x7fffffu) | 0x800000u;
    const I128 grid = I128(shift >= 0 ? mantissa << unsigned(shift) : mantissa >> unsigned(-shift));
    return rounded(bits >> 31 ? -grid : grid, false);
}
/** @brief 固定有限输入集合，不做模型或CPU性能基准。 @return 原F16三元组。 */
std::vector<Triple> fixtures() {
    std::vector<Triple> out;
    out.reserve(290000);
    for (uint32_t h = 0; h < 65536; ++h) {
        if ((h & 0x7c00u) == 0x7c00u) {
            continue;
        }
        out.push_back({uint16_t(h), 0x3c00u, uint16_t(h ^ 0x8000u)});
        out.push_back({uint16_t(h), 0x3c01u, 0x0001u});
        out.push_back({uint16_t(h), 0x7bffu, 0xfbffu});
    }
    uint32_t seed = 104729;
    const auto next = [&] {
        seed = seed * 1664525u + 1013904223u;
        uint16_t h = uint16_t(seed >> 16);
        if ((h & 0x7c00u) == 0x7c00u) {
            h ^= 0x0400u;
        }
        return h;
    };
    for (uint32_t i = 0; i < 98304; ++i) {
        const uint16_t a = next(), b = next(), c = next();
        out.push_back({a, b, c});
    }
    for (uint16_t a : {uint16_t(0), uint16_t(0x8000)}) {
        for (uint16_t b : {uint16_t(0), uint16_t(0x8000)}) {
            for (uint16_t c : {uint16_t(0), uint16_t(0x8000)}) {
                out.push_back({a, b, c});
            }
        }
    }
    constexpr std::array directed{Triple{0x0c32, 0x65d7, 0x4e4f},
                                  Triple{0x3e00, 0x3c01, 0x8001},
                                  Triple{0xbe00, 0x3c01, 0x0001},
                                  Triple{0x0001, 0x3800, 0},
                                  Triple{0x8001, 0x3800, 0},
                                  Triple{0x0003, 0x3800, 0},
                                  Triple{0x0001, 0x3c00, 0x03ff},
                                  Triple{0x7bff, 0x3c00, 0x4c00},
                                  Triple{0x7bff, 0x3c00, 0x4bff},
                                  Triple{0xfbff, 0x3c00, 0xcc00},
                                  Triple{0x7bff, 0x7bff, 0xfbff},
                                  Triple{0xfbff, 0x7bff, 0x7bff}};
    out.insert(out.end(), directed.begin(), directed.end());
    return out;
}
/** @brief 同一公开kernel在指定库运行一次，statuses为空以读回预期溢出标志。
 * @param library 旧或新离线库。 @param input 三组完整F32载体。 @return 完整输出及状态字节。
 */
std::vector<std::vector<std::byte>> run(const fs::path& library, const std::array<std::vector<uint32_t>, 3>& input) {
    auto gpu = take(gpu::MetalMatvec::create(library, 16ull << 20));
    const uint32_t count = uint32_t(input[0].size());
    g::Description d;
    d.key = {"synthetic-half-fma",
             "independent-int128-grid-2^-48",
             "original-wrapper",
             gpu.graph_device_generation(),
             1,
             count,
             g::OutputMode::full_logits};
    for (std::string name : {"a", "b", "c"}) {
        d.resources.push_back({name, count * 4, 4, g::ResourceKind::input});
    }
    d.resources.push_back({"output-and-tail", (count + 4) * 4, 4, g::ResourceKind::output});
    d.resources.push_back({"numeric-status", 4, 4, g::ResourceKind::output});
    std::vector<gpu::MetalGraphBinding> bindings;
    for (g::ResourceId id = 0; id < d.resources.size(); ++id) {
        bindings.push_back({id, take(gpu.create_graph_buffer(d.resources[id].kind, d.resources[id].bytes))});
    }
    d.nodes.push_back({"output-canary", g::Fill{3, 0, d.resources[3].bytes, 0xa5}, {}});
    d.nodes.push_back({"status-zero", g::Fill{4, 0, 4, 0}, {}});
    g::Kernel k;
    k.function = "engine_fma_f16_single_round_msl400_v1";
    k.bindings = {{0, 0, 0, count * 4, g::Access::read},
                  {1, 1, 0, count * 4, g::Access::read},
                  {2, 2, 0, count * 4, g::Access::read},
                  {3, 3, 0, count * 4, g::Access::write},
                  {4, 4, 0, 4, g::Access::read_write}};
    k.constants = {{5, bytes(std::array<uint32_t, 8>{count, 0, 0, 0, 0, 0, 0, 0})}};
    k.threads = {64, 1, 1};
    k.groups = {(count + 63) / 64, 1, 1};
    d.nodes.push_back({"half-fma-wrapper", std::move(k), {}});
    d.observables = {3, 4};
    auto graph = take(gpu.compile_graph(take(g::compile(std::move(d), 0)), bindings));
    const std::array updates{gpu::MetalGraphInput{0, 0, std::as_bytes(std::span(input[0]))},
                             gpu::MetalGraphInput{1, 0, std::as_bytes(std::span(input[1]))},
                             gpu::MetalGraphInput{2, 0, std::as_bytes(std::span(input[2]))}};
    const std::array reads{gpu::MetalGraphRead{3, 0, (count + 4) * 4}, gpu::MetalGraphRead{4, 0, 4}};
    return take(graph.execute(graph.plan().key(), updates, reads));
}
} // namespace
/** @brief 默认不创建设备；显式两库比较。 @param argc 参数数。 @param argv 参数。 @return UT结果。 */
int main(int argc, char** argv) {
    if (argc == 1 || (argc == 2 && std::string_view(argv[1]) == "--help")) {
        std::println("--run OLD_LIBRARY NEW_LIBRARY NEW_ROOT");
        return 0;
    }
    try {
        require(
            argc == 5 && std::string_view(argv[1]) == "--run", ErrorCode::invalid_argument, "Half native arguments");
        "int128-finite-half-fma-wrapper"_test = [&] {
            expect(std::fesetround(FE_TONEAREST) == 0) << fatal;
            expect(oracle({0x0c32, 0x65d7, 0x4e4f}) == uint16_t(0x4e67)) << fatal;
            expect(naive({0x0c32, 0x65d7, 0x4e4f}) == uint16_t(0x4e68)) << fatal;
            expect(oracle({0x3e00, 0x3c01, 0x8001}) == uint16_t(0x3e01)) << fatal;
            expect(naive({0x3e00, 0x3c01, 0x8001}) == uint16_t(0x3e02)) << fatal;
            const auto triples = fixtures();
            expect(triples.size() == size_t(288788)) << fatal;
            std::array<std::vector<uint32_t>, 3> input;
            for (auto& x : input) {
                x.reserve(triples.size());
            }
            std::vector<uint32_t> expected;
            expected.reserve(triples.size() + 4);
            uint64_t mismatches = 0, overflows = 0;
            for (const auto& t : triples) {
                const uint16_t h = oracle(t);
                mismatches += uint64_t(h != naive(t));
                const bool overflow = (h & 0x7c00u) == 0x7c00u;
                overflows += uint64_t(overflow);
                expected.push_back(overflow ? 0 : expand(h));
                for (size_t i = 0; i < 3; ++i) {
                    input[i].push_back(expand(t[i]));
                }
            }
            expect(mismatches > 0 && overflows > 0) << fatal;
            expected.insert(expected.end(), 4, canary);
            const std::array<uint32_t, 1> status{uint32_t(overflows != 0)};
            const fs::path root(argv[4]);
            require(!fs::exists(root) && fs::create_directory(root), ErrorCode::io, "Fresh half native root");
            save(root / "triples.u16", std::as_bytes(std::span(triples)));
            save(root / "expected.u32", bytes(expected));
            save(root / "expected-status.u32", bytes(status));
            std::vector<std::byte> previous;
            for (size_t role = 0; role < 2; ++role) {
                const auto actual = run(argv[role + 2], input);
                expect(actual.size() == 2u) << fatal;
                const std::string name = role ? "new" : "old";
                save(root / (name + ".u32"), actual[0]);
                save(root / (name + "-status.u32"), actual[1]);
                expect(actual[0] == bytes(expected)) << name << " complete int128 oracle / signed zero / tail";
                expect(actual[1] == bytes(status)) << name << " original overflow output0/status1";
                if (role) {
                    expect(actual[0] == previous) << "Complete old/new GPU bits";
                } else {
                    previous = actual[0];
                }
            }
            const auto contract = std::format(
                "{{\"schema\":\"half-native-int128-component-v1\",\"triples\":{},"
                "\"finite_half_codes\":63488,\"partners_per_code\":3,\"random_triples\":98304,"
                "\"directed_triples\":20,\"naive_mismatches\":{},\"overflow_results\":{},"
                "\"oracle_quantum_exponent\":-48,\"wrapper_overflow_output\":0,\"graphs\":2,\"executions\":2,"
                "\"half_dot_repeated\":false,\"model_read\":false}}\n",
                triples.size(),
                mismatches,
                overflows);
            save(root / "contract.json", std::as_bytes(std::span(contract.data(), contract.size())));
            std::println("Compared {} full triples; naive mismatches={} overflow results={}",
                         triples.size(),
                         mismatches,
                         overflows);
        };
        return boost::ut::cfg<>.run() ? 1 : 0;
    }
    catch (const std::exception& error) {
        std::println(stderr, "{}", error.what());
        return 1;
    }
}
