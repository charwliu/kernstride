/** @file
 * @brief ARM16原生/精确回退的独立SDK逐位、域标志、归约树与尾部合同探针。
 * @details --help和--cpu-self-test不创建设备。显式NEW_LIB OLD_LIB NEW_OUT才运行GPU；
 * native单独终态后新command执行fallback，另用新资源验证同command两个encoder的tracked依赖。
 * 完整原始输入、32字节ABI、逐行域、结果和前后保护区全部保存，不声称模型或性能验收。
 */
#define NS_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#include <Metal/Metal.hpp>
#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <print>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#include "../runtime_provider.hpp"
#include "kernstride/ops.hpp"

namespace {
namespace fs = std::filesystem;         ///< 独占新capture，不读模型。
using Bytes = std::vector<std::byte>;   ///< 原始小端F32/BF16存储。
constexpr uint32_t poison = 0x5b1ea5ed; ///< 未写输出哨兵。
constexpr uint32_t unset = 0xdeadbeef;  ///< native必须初始化每行domain。
constexpr size_t pad = 64;              ///< 每个有效payload两侧的完整guard。
constexpr auto options = MTL::ResourceStorageModeShared | MTL::ResourceHazardTrackingModeTracked;
constexpr std::array<const char*, 2> names{"engine_matvec16_native32_msl400_v1",
                                           "engine_matvec16_exact_fallback32_msl400_v1"};
/** @brief 冻结32字节参数；普通和图内入口使用同一ABI。 */
struct MatvecParams {
    uint32_t rows = 3, columns = 1, first_row = 2, blocked = 0, storage = 0; ///< 原顺序和F32/BF16选择。
    std::array<uint32_t, 3> reserved{};                                      ///< 固定零。
};
static_assert(sizeof(MatvecParams) == 32 && alignof(MatvecParams) == 4);
static_assert(offsetof(MatvecParams, first_row) == 8 && offsetof(MatvecParams, storage) == 16 &&
              offsetof(MatvecParams, reserved) == 20 && std::endian::native == std::endian::little);
/** @brief Release也执行的断言。 @param ok 条件。 @param why 诊断。 */
void check(bool ok, std::string_view why) {
    if (!ok) {
        throw std::runtime_error(std::string(why));
    }
}
/** @brief 提取CPU公共参考结果。 @tparam T 成功类型。 @param r 返回值。 @return 成功值。 */
template <class T>
T take(engine::Result<T> r) {
    if (!r) {
        throw std::runtime_error(r.error().message);
    }
    return std::move(*r);
}
/** @brief 写任意平凡位模式，不使用未对齐成员调用。 @tparam T 位类型。 @param b 目标。 @param at 偏移。 @param x 值。 */
template <class T>
void put(Bytes& b, size_t at, T x) {
    check(at <= b.size() && sizeof(T) <= b.size() - at, "CPU write bounds");
    std::memcpy(b.data() + at, &x, sizeof(x));
}
/** @brief 读取平凡位模式。 @tparam T 类型。 @param b 数据。 @param at 偏移。 @return 原始值。 */
template <class T>
T get(std::span<const std::byte> b, size_t at) {
    check(at <= b.size() && sizeof(T) <= b.size() - at, "CPU read bounds");
    T x;
    std::memcpy(&x, b.data() + at, sizeof(x));
    return x;
}

/** @brief 固定输入与独立CPU原始位预期。 */
struct Case {
    std::string name;                                         ///< 稳定ASCII名字。
    MatvecParams p;                                           ///< 完整固定32字节ABI。
    uint32_t rows = 3, grid_extra = 1, threads = 32;          ///< payload行数、额外guard组和线程几何。
    uint32_t status = 0, native_status = 0, final_status = 0; ///< 原数值状态位，独立于domain。
    bool only_fallback = false;                               ///< 单独域字拒绝/skip控制。
    Bytes weights, input;                                     ///< 全部原始输入，不依赖F32别名转换。
    std::vector<uint32_t> domain, expected, initial_domain;   ///< 独立逐行域、完整输出和明确初始域。
};
/** @brief 读取展开后的原始权重位。 @param c 用例。 @param index 物理元素号。 @return F32原始位。 */
uint32_t weight(const Case& c, size_t index) {
    return c.p.storage == 0 ? get<uint32_t>(c.weights, index * 4) : uint32_t(get<uint16_t>(c.weights, index * 2)) << 16;
}
/** @brief 写所有物理行某列的固定原始权重；BF16直接存高16位，不隐式重新量化。
 * @param c 用例。 @param column 列号。 @param bits 完整F32位。 */
void weight_column(Case& c, size_t column, uint32_t bits) {
    const auto bytes = c.p.storage == 0 ? 4u : 2u;
    const size_t stored_rows = c.weights.size() / bytes / c.p.columns;
    for (size_t row = 0; row < stored_rows; ++row) {
        if (c.p.storage == 0) {
            put(c.weights, (row * c.p.columns + column) * 4, bits);
        } else {
            put(c.weights, (row * c.p.columns + column) * 2, uint16_t(bits >> 16));
        }
    }
}
/** @brief 独立的充分域合同，仅按位分类，不调用shader函数。 @param bits F32原始位。 @return 是否在native域。 */
bool in_domain(uint32_t bits) {
    const auto exponent = bits >> 23 & 255;
    return (bits & 0x7fffffff) == 0 || (exponent >= 87 && exponent <= 177);
}
/** @brief 标量ARM16树及尾部；非有限原值按原软件checked合同归零并累计numeric1。
 * @param w 展开权重。 @param x 输入。 @param valid 原始值及运算有限性出口。
 * @return 完整F32位；有限输入另与公共CPU DotReduction::arm_fma16交叉检查。
 */
uint32_t scalar(std::span<const float> w, std::span<const float> x, bool& valid) {
    const auto checked = [&](float v) {
        if (!std::isfinite(v)) {
            valid = false;
            return 0.0f;
        }
        return v;
    };
    const auto fma = [&](float a, float b, float c) { return checked(std::fma(checked(a), checked(b), c)); };
    const auto add = [&](float a, float b) { return checked(a + b); };
    std::array<float, 16> lanes{};
    const size_t full = x.size() / 16 * 16, tail = x.size() / 4 * 4;
    for (size_t i = 0; i < full; ++i) {
        lanes[i % 16] = fma(w[i], x[i], lanes[i % 16]);
    }
    std::array<float, 4> channels;
    for (size_t i = 0; i < 4; ++i) {
        channels[i] = add(add(lanes[i], lanes[i + 8]), add(lanes[i + 4], lanes[i + 12]));
    }
    float result = add(add(channels[0], channels[1]), add(channels[2], channels[3]));
    for (size_t i = full; i < tail; ++i) {
        const float product = checked(checked(w[i]) * checked(x[i]));
        result = add(result, product);
    }
    for (size_t i = tail; i < x.size(); ++i) {
        result = fma(w[i], x[i], result);
    }
    return std::bit_cast<uint32_t>(result);
}
/** @brief 重算完整逐行CPU结果、原错误位及充分域；不读取任何GPU输出。
 * @param c 有效32字节参数用例。 */
void expect(Case& c) {
    std::vector<float> x(c.p.columns), w(c.p.columns);
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = get<float>(c.input, i * 4);
    }
    c.domain.assign(c.rows, 0);
    c.expected.clear();
    c.native_status = c.final_status = 0;
    for (size_t row = 0; row < c.rows; ++row) {
        bool safe = c.p.columns <= 4096, valid = true, finite = true;
        for (size_t i = 0; i < x.size(); ++i) {
            const auto bits = weight(c, (size_t(c.p.first_row) + row) * c.p.columns + i);
            w[i] = std::bit_cast<float>(bits);
            safe = safe && in_domain(bits) && in_domain(std::bit_cast<uint32_t>(x[i]));
            finite = finite && std::isfinite(w[i]) && std::isfinite(x[i]);
        }
        const auto bits = scalar(w, x, valid);
        const auto public_result = engine::cpu::dot_f32(w, x, engine::cpu::DotReduction::arm_fma16);
        if (finite && valid) {
            check(bool(public_result) && std::bit_cast<uint32_t>(*public_result) == bits,
                  "Independent/public ARM16 CPU references differ");
        } else {
            check(!public_result && public_result.error().code == engine::ErrorCode::numerical,
                  "Public CPU rejects nonfinite source/result");
        }
        c.domain[row] = safe ? 0 : 1;
        c.expected.push_back(bits);
        if (!valid) {
            c.final_status |= 1;
        }
    }
}
/** @brief 构造确定性有限夹具，所有物理行不同且first_row非零。
 * @param storage 0F32/1BF16。 @param columns 完整列数。 @param rows 输出行数。 @return 原始夹具。
 */
Case make(uint32_t storage, uint32_t columns, uint32_t rows = 3) {
    Case c;
    c.rows = c.p.rows = rows;
    c.p.columns = columns;
    c.p.storage = storage;
    c.name = std::format("{}-n{}-r{}-first2", storage ? "BF16" : "F32", columns, rows);
    c.weights.resize(size_t(rows + c.p.first_row + 1) * columns * (storage ? 2 : 4));
    c.input.resize(size_t(columns) * 4);
    uint32_t random = 0x7314972d;
    const auto next = [&] {
        random = random * 1664525u + 1013904223u;
        return (random & 0x807fffffu) | ((115u + (random >> 24) % 25) << 23);
    };
    for (size_t i = 0; i < columns; ++i) {
        put(c.input, i * 4, next());
    }
    for (size_t i = 0; i < c.weights.size() / (storage ? 2 : 4); ++i) {
        const auto bits = next();
        if (storage == 0) {
            put(c.weights, i * 4, bits);
        } else {
            put(c.weights, i * 2, uint16_t(bits >> 16));
        }
    }
    expect(c);
    return c;
}
/** @brief 清零原始向量/矩阵，便于固定可手算反例。 @param c 用例。 */
void zeros(Case& c) {
    std::ranges::fill(c.weights, std::byte{0});
    std::ranges::fill(c.input, std::byte{0});
}
/** @brief 固定native最小正常残差及相邻域外次正规残差。
 * @param outside 是否仅将两个weight指数降低1。 @return N17固定原始位。
 */
Case minimum_residual(bool outside) {
    auto c = make(0, 17);
    c.name += outside ? "-residual-fallback-2p-127" : "-residual-native-2p-126";
    zeros(c);
    weight_column(c, 0, outside ? 0xab000000 : 0xab800000);
    weight_column(c, 16, outside ? 0x2b000001 : 0x2b800001);
    put(c.input, 0, uint32_t(0x2b800002));
    put(c.input, 16 * 4, uint32_t(0x2b800001));
    expect(c);
    check(c.expected == std::vector<uint32_t>(3, outside ? 0x00400000 : 0x00800000), "Fixed minimal residual bits");
    check(c.domain == std::vector<uint32_t>(3, outside ? 1 : 0), "Fixed minimal residual domain");
    return c;
}
/** @brief 充分域、分组边界、同lane取消、尾部及明确错误控制的固定全集。 @return 有界用例。
 */
std::vector<Case> cases() {
    std::vector<Case> suite;
    for (uint32_t storage : {0u, 1u}) {
        for (uint32_t n = 1; n <= 35; ++n) {
            suite.push_back(make(storage, n));
        }
        for (uint32_t n : {63u, 64u, 65u, 2047u, 2048u, 4095u, 4096u, 4097u}) {
            suite.push_back(make(storage, n));
        }
        for (uint32_t rows : {1u, 257u}) {
            for (uint32_t n : {1u, 35u, 4096u, 4097u}) {
                suite.push_back(make(storage, n, rows));
            }
        }
        for (uint32_t n : {1u, 4u, 16u, 17u, 20u, 35u}) {
            for (uint32_t field : {0u, 1u}) {
                const std::array<uint32_t, 10> values{0u,
                                                      0x80000000u,
                                                      0x2b000000u,
                                                      0x2b800000u,
                                                      0x58800000u,
                                                      0x59000000u,
                                                      1u,
                                                      0x80000001u,
                                                      0x7f7fffffu,
                                                      0xff7fffffu};
                for (uint32_t value : values) {
                    const auto effective =
                        field == 0 && storage
                            ? ((value & 0x7fffffff) == 1 ? ((value & 0x80000000) | 0x00010000u) : value & 0xffff0000u)
                            : value;
                    auto c = make(storage, n);
                    c.name += std::format("-field{}-bits{:08x}", field, effective);
                    zeros(c);
                    if (field == 0) {
                        weight_column(c, n - 1, effective);
                        put(c.input, (n - 1) * 4, uint32_t(0x3f000000));
                    } else {
                        weight_column(c, n - 1, 0x3f000000);
                        put(c.input, (n - 1) * 4, effective);
                    }
                    expect(c);
                    const bool safe =
                        (effective & 0x7fffffff) == 0 || effective == 0x2b800000u || effective == 0x58800000u;
                    check(c.domain == std::vector<uint32_t>(3, safe ? 0 : 1), "Fixed exponent/zero boundary domain");
                    suite.push_back(std::move(c));
                }
                for (uint32_t value : {0x7f800000u, 0xff800000u, 0x7fc10000u, 0x7f810000u}) {
                    auto c = make(storage, n);
                    c.name += std::format("-nonfinite-field{}-bits{:08x}", field, value);
                    zeros(c);
                    if (field == 0) {
                        weight_column(c, n - 1, value);
                        put(c.input, (n - 1) * 4, uint32_t(0x3f800000));
                    } else {
                        weight_column(c, n - 1, 0x3f800000);
                        put(c.input, (n - 1) * 4, value);
                    }
                    expect(c);
                    check(c.expected == std::vector<uint32_t>(3, 0) && c.final_status == 1 && c.native_status == 0,
                          "Original checked software result is zero plus numerical1, not poison");
                    suite.push_back(std::move(c));
                }
            }
        }
        for (uint32_t sign : {0u, 0x80000000u}) {
            for (uint32_t n : {2u, 4u}) {
                auto c = make(storage, n);
                c.name += std::format("-tail-3-product-sign{:08x}", sign);
                zeros(c);
                weight_column(c, 0, 0xc0400000u ^ sign);
                weight_column(c, 1, 0x40400000u ^ sign);
                put(c.input, 0, uint32_t(0x3f800000));
                put(c.input, 4, uint32_t(0x3f800001));
                expect(c);
                const auto bits = (n == 2 ? 0x34c00000u : 0x35000000u) ^ sign;
                check(c.expected == std::vector<uint32_t>(3, bits), "N2 FMA/N4 separated tail exact discriminator");
                suite.push_back(std::move(c));
            }
        }
        {
            auto c = make(storage, 16);
            c.name += "-tree-first-four-products";
            zeros(c);
            for (size_t i = 0; i < 4; ++i) {
                weight_column(c, i, 0x3f800000);
            }
            for (size_t i = 0; i < 4; ++i) {
                put(c.input, i * 4, std::array<uint32_t, 4>{0x4b800000, 0x3f800000, 0xcb800000, 0x3f800000}[i]);
            }
            expect(c);
            check(c.expected == std::vector<uint32_t>(3, 0x3f800000), "ARM16 pair tree must be1, crossed tree is2");
            suite.push_back(std::move(c));
        }
        for (uint32_t n : {17u, 20u}) {
            auto c = make(storage, n);
            c.name += "-full-tail-sign-cancellation";
            zeros(c);
            weight_column(c, 0, 0xbf800000);
            put(c.input, 0, uint32_t(0x3f800000));
            weight_column(c, 16, storage ? 0x3f810000 : 0x3f800001);
            put(c.input, 16 * 4, storage ? uint32_t(0x3f7e03f8) : uint32_t(0x3f7ffffe));
            expect(c);
            check(n == 17 ? c.expected[0] != 0 : c.expected[0] == 0, "Full four tail must separate multiply and add");
            if (storage == 0) {
                check(c.expected[0] == (n == 17 ? 0xa8800000u : 0u), "F32 fixed cancellation residual");
            }
            suite.push_back(std::move(c));
        }
        {
            auto c = make(storage, 35);
            c.name += "-mixed-native-finite-unsafe-native";
            const size_t index = (size_t(c.p.first_row) + 1) * c.p.columns + 34;
            if (storage == 0) {
                put(c.weights, index * 4, uint32_t(0x2b000000));
            } else {
                put(c.weights, index * 2, uint16_t(0x2b00));
            }
            expect(c);
            check(c.domain == std::vector<uint32_t>{0, 1, 0}, "Per-row mixed native/valid-fallback/native");
            suite.push_back(std::move(c));
        }
        {
            auto c = make(storage, 17);
            c.name += "-mixed-native-nonfinite-native";
            zeros(c);
            for (size_t i = 0; i < 17; ++i) {
                weight_column(c, i, 0x3f800000);
                put(c.input, i * 4, uint32_t(0x3f800000));
            }
            const size_t index = (size_t(c.p.first_row) + 1) * 17 + 16;
            if (storage == 0) {
                put(c.weights, index * 4, uint32_t(0x7fc10000));
            } else {
                put(c.weights, index * 2, uint16_t(0x7fc1));
            }
            expect(c);
            check(c.domain == std::vector<uint32_t>{0, 1, 0} &&
                      c.expected == std::vector<uint32_t>{0x41880000, 0x41800000, 0x41880000},
                  "Mixed invalid software row writes16 while native rows write17");
            suite.push_back(std::move(c));
        }
        for (uint32_t n : {4095u, 4096u}) {
            auto c = make(storage, n);
            c.name += "-last-column-unsafe";
            put(c.input, (n - 1) * 4, uint32_t(0x2b000000));
            expect(c);
            check(c.domain == std::vector<uint32_t>(3, 1), "All32 scanning lanes cover final unsafe column");
            suite.push_back(std::move(c));
        }
        {
            auto c = make(storage, 4096);
            c.name += "-maximum-native-products";
            for (size_t i = 0; i < 4096; ++i) {
                weight_column(c, i, storage ? 0x58ff0000 : 0x58ffffff);
                put(c.input, i * 4, uint32_t(0x58ffffff));
            }
            expect(c);
            check(c.domain == std::vector<uint32_t>(3, 0) && c.final_status == 0,
                  "4096 extreme products stay native and finite");
            suite.push_back(std::move(c));
        }
        for (uint32_t status : {1u, 2u, 4u, 0x80000000u, 0xffffffffu}) {
            auto c = make(storage, 35);
            c.name += std::format("-prior-status-{:08x}", status);
            c.status = c.native_status = c.final_status = status;
            c.expected.assign(3, poison);
            c.domain.assign(3, 0);
            c.weights.resize(1);
            c.input.resize(1);
            suite.push_back(std::move(c));
        }
        for (uint32_t threads : {16u, 64u}) {
            auto c = make(storage, 3);
            c.name += std::format("-bad-geometry{}", threads);
            c.threads = threads;
            c.native_status = c.final_status = 1;
            c.expected.assign(3, poison);
            c.domain.assign(3, 0);
            c.weights.resize(1);
            c.input.resize(1);
            suite.push_back(std::move(c));
        }
        for (uint32_t invalid : {0u, 1u}) {
            auto c = make(storage, 3);
            c.name += std::format("-bad-params{}", invalid);
            if (invalid == 0) {
                c.p.columns = 0;
            } else {
                c.p.storage = 2;
            }
            c.native_status = c.final_status = 1;
            c.expected.assign(3, poison);
            c.domain.assign(3, 0);
            c.weights.resize(1);
            c.input.resize(1);
            suite.push_back(std::move(c));
        }
        for (uint32_t domain : {0u, 1u, 9u, 0xffffffffu}) {
            auto c = make(storage, 35);
            c.name += std::format("-fallback-only-{:08x}", domain);
            c.only_fallback = true;
            c.initial_domain = c.domain = std::vector<uint32_t>(3, domain);
            if (domain != 1) {
                c.expected.assign(3, poison);
                c.final_status = domain ? 1 : 0;
                c.weights.resize(1);
                c.input.resize(1);
            }
            suite.push_back(std::move(c));
        }
        {
            auto c = make(storage, 35);
            c.name += "-fallback-only-mixed-domain";
            c.only_fallback = true;
            c.initial_domain = c.domain = {0, 1, 0};
            c.expected[0] = c.expected[2] = poison;
            suite.push_back(std::move(c));
        }
    }
    suite.push_back(minimum_residual(false));
    suite.push_back(minimum_residual(true));
    return suite;
}
/** @brief CPU完整生成、公共参考交叉验证和固定数学反例；不访问Metal设备。 @return 用例数。 */
size_t cpu_self_test() {
    check(std::fegetround() == FE_TONEAREST, "CPU nearest-even required");
    const auto suite = cases();
    std::vector<std::string> unique;
    for (const auto& c : suite) {
        check(c.domain.size() == c.rows && c.expected.size() == c.rows, "Complete CPU expectations");
        check(std::ranges::find(unique, c.name) == unique.end(), "Unique cases");
        unique.push_back(c.name);
    }
    return suite.size();
}
/** @brief 安全JSON字符串；保留SDK说明内嵌控制字节。 @param s 原字节。 @return JSON值。 */
std::string json(std::string_view s) {
    std::string out = "\"";
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') {
            out += '\\';
            out += char(c);
        } else if (c < 32) {
            out += std::format("\\u{:04x}", c);
        } else {
            out += char(c);
        }
    }
    return out + '"';
}
/** @brief 保存完整字节。 @param path 新路径。 @param bytes 数据。 */
void save(const fs::path& path, std::span<const std::byte> bytes) {
    std::ofstream f(path, std::ios::binary);
    f.exceptions(std::ios::failbit | std::ios::badbit);
    f.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
    f.close();
}
/** @brief 保存SDK原始NSError内容。 @param e SDK对象或nil。 @return 严格JSON。 */
std::string sdk_error(NS::Error* e) {
    if (!e) {
        return "null";
    }
    return std::format("{{\"domain\":{},\"code\":{},\"description\":{}}}",
                       json(e->domain() ? e->domain()->utf8String() : ""),
                       int64_t(e->code()),
                       json(e->localizedDescription() ? e->localizedDescription()->utf8String() : ""));
}
/** @brief 带完整前后guard的真实共享tracked资源。 */
struct Buffer {
    NS::SharedPtr<MTL::Buffer> value; ///< 原SDK对象保持到真实终态之后。
    Bytes initial;                    ///< 完整初始字节，不以指针别名保存。
    size_t size;                      ///< 有效数据字节。
    /** @brief 分配并完整初始化。 @param d SDK设备。 @param bytes 有效输入。 */
    Buffer(MTL::Device* d, std::span<const std::byte> bytes) : initial(bytes.size() + 2 * pad), size(bytes.size()) {
        check(!bytes.empty(), "Empty SDK payload is forbidden");
        for (size_t i = 0; i < initial.size(); ++i) {
            initial[i] = std::byte((i * 37 + 19) & 255);
        }
        std::memcpy(initial.data() + pad, bytes.data(), bytes.size());
        value = NS::TransferPtr(d->newBuffer(initial.data(), initial.size(), options));
        check(bool(value), "Real SDK buffer creation nil");
        check(value->storageMode() == MTL::StorageModeShared &&
                  value->hazardTrackingMode() == MTL::HazardTrackingModeTracked,
              "Actual shared/tracked storage required");
    }
    /** @brief 当前完整资源字节。 @return 借用视图。 */
    std::span<const std::byte> raw() const {
        return {static_cast<const std::byte*>(value->contents()), initial.size()};
    }
    /** @brief 检查输入完整不变或仅保护区不变。 @param input 是否只读输入。 */
    void guard(bool input) const {
        const auto r = raw();
        check(std::equal(r.begin(), r.begin() + pad, initial.begin()) &&
                  std::equal(r.end() - pad, r.end(), initial.end() - pad),
              "Complete SDK buffer redzones changed");
        if (input) {
            check(std::equal(r.begin(), r.end(), initial.begin()), "Read-only input bytes changed");
        }
    }
    /** @brief 取有效区U32字。 @param i 下标。 @return 当前字。 */
    uint32_t word(size_t i) const {
        check(i * 4 < size, "Output word bound");
        return get<uint32_t>(raw(), pad + i * 4);
    }
};
/** @brief 构造一组重复U32初始字节。 @param n 数量。 @param x 原始位。 @return 字节。 */
Bytes words(size_t n, uint32_t x) {
    Bytes b(n * 4);
    for (size_t i = 0; i < n; ++i) {
        put(b, i * 4, x);
    }
    return b;
}

/** @brief 每次同command路径均分配全新真实资源，不利用前一次计算结果。 */
struct Resources {
    Buffer weights, input, output, status, domain; ///< 保持到真正命令终态之后。
    /** @brief 完整初始化。 @param d 设备。 @param c 固定用例。 */
    Resources(MTL::Device* d, const Case& c) :
        weights(d, c.weights), input(d, c.input), output(d, words(c.rows, poison)), status(d, words(1, c.status)),
        domain(d, c.only_fallback ? std::as_bytes(std::span(c.initial_domain))
                                  : std::span<const std::byte>(words(c.rows, unset))) {
    }
    /** @brief 输入完整不变和所有资源前后guard。 */
    void guards() const {
        weights.guard(true);
        input.guard(true);
        output.guard(false);
        status.guard(false);
        domain.guard(false);
    }
};
/** @brief 真正创建SDK函数和管线，不合成对象或状态。 @param d 设备。 @param l 新库。 @param name 冻结名称。 @return
 * SDK管线。 */
NS::SharedPtr<MTL::ComputePipelineState> pipeline(MTL::Device* d, MTL::Library* l, const char* name) {
    auto f = NS::TransferPtr(l->newFunction(NS::String::string(name, NS::UTF8StringEncoding)));
    check(bool(f), std::string("Missing actual function ") + name);
    NS::Error* e = nullptr;
    auto p = NS::TransferPtr(d->newComputePipelineState(f.get(), &e));
    check(bool(p) && !e, std::string("Actual pipeline creation: ") + sdk_error(e));
    check(p->threadExecutionWidth() == 32 && p->maxTotalThreadsPerThreadgroup() >= 64, "Actual SIMD width/capacity");
    return p;
}
/** @brief 在同一个真实command添加一个encoder；仅靠tracked资源依赖。
 * @param command SDK命令。 @param pipeline 管线。 @param r 所有资源。 @param c 固定参数。
 */
void encode(MTL::CommandBuffer* command, MTL::ComputePipelineState* pipeline, Resources& r, const Case& c) {
    auto* e = command->computeCommandEncoder();
    check(e != nullptr, "Actual compute encoder nil");
    e->setComputePipelineState(pipeline);
    e->setBuffer(r.weights.value.get(), pad, 0);
    e->setBuffer(r.input.value.get(), pad, 1);
    e->setBuffer(r.output.value.get(), pad, 2);
    e->setBuffer(r.status.value.get(), pad, 3);
    e->setBytes(&c.p, sizeof(MatvecParams), 4);
    e->setBuffer(r.domain.value.get(), pad, 5);
    e->dispatchThreadgroups(MTL::Size(c.rows + c.grid_extra, 1, 1), MTL::Size(c.threads, 1, 1));
    e->endEncoding();
}
/** @brief 保存实际终态和所有输出字节，随后按独立固定预期检查。
 * @param command 已提交命令。 @param r 资源。 @param c 用例。 @param phase native/fallback/together。
 * @param dir 用例目录。 @param native_only 是否为原生单独终态。
 */
void terminal(MTL::CommandBuffer* command, const Resources& r, const Case& c, std::string_view phase,
              const fs::path& dir, bool native_only) {
    command->waitUntilCompleted();
    const auto actual = command->status();
    const auto error = sdk_error(command->error());
    const auto prefix = std::string(phase);
    save(dir / (prefix + "-output-guard.u32"), r.output.raw());
    save(dir / (prefix + "-domain-guard.u32"), r.domain.raw());
    save(dir / (prefix + "-status-guard.u32"), r.status.raw());
    std::ofstream f(dir / (prefix + "-terminal.json"));
    f << std::format("{{\"actual_SDK_status\":{},\"error\":{},\"retained_references\":{},\"encoders\":{},\"commits\":1,"
                     "\"CPU_waits\":1}}\n",
                     uint64_t(actual),
                     error,
                     command->retainedReferences() ? "true" : "false",
                     phase == "together" ? 2 : 1);
    f.close();
    check(bool(f), "Save actual terminal");
    check(actual == MTL::CommandBufferStatusCompleted && !command->error(),
          "SDK command failed; inspect saved actual error");
    r.guards();
    check(r.status.word(0) == (native_only ? c.native_status : c.final_status),
          std::format("{} {} complete status bits", c.name, phase));
    for (size_t row = 0; row < c.rows; ++row) {
        check(r.domain.word(row) == c.domain[row],
              std::format(
                  "{} {} row{} domain actual={} expected={}", c.name, phase, row, r.domain.word(row), c.domain[row]));
        const auto expected = native_only && c.domain[row] == 1 ? poison : c.expected[row];
        check(r.output.word(row) == expected,
              std::format(
                  "{} {} row{} bits actual={:08x} expected={:08x}", c.name, phase, row, r.output.word(row), expected));
    }
}

/** @brief 保存完整原始输入、独立CPU预期及ABI。 @param dir 独占目录。 @param c 固定用例。 */
void inputs(const fs::path& dir, const Case& c) {
    check(fs::create_directory(dir), "New case capture");
    save(dir / "weights.bin", c.weights);
    save(dir / "input.f32", c.input);
    save(dir / "params.bin", std::as_bytes(std::span(&c.p, 1)));
    save(dir / "expected-output.u32", std::as_bytes(std::span(c.expected)));
    save(dir / "expected-domain.u32", std::as_bytes(std::span(c.domain)));
    save(dir / "initial-domain.u32",
         c.only_fallback ? std::as_bytes(std::span(c.initial_domain))
                         : std::span<const std::byte>(words(c.rows, unset)));
    std::ofstream f(dir / "case.json");
    f << std::format("{{\"name\":{},\"rows\":{},\"columns\":{},\"first_row\":{},\"storage\":{},\"blocked\":{},"
                     "\"fallback_only\":{},\"threads\":{},\"grid\":{},\"initial_status\":{},\"native_status\":{},"
                     "\"final_status\":{},\"payload_offset\":64,\"guard_bytes_each_side\":64}}\n",
                     json(c.name),
                     c.rows,
                     c.p.columns,
                     c.p.first_row,
                     c.p.storage,
                     c.p.blocked,
                     c.only_fallback ? "true" : "false",
                     c.threads,
                     c.rows + c.grid_extra,
                     c.status,
                     c.native_status,
                     c.final_status);
    f.close();
    check(bool(f), "Save case metadata");
}
/** @brief 串行真实SDK测试。 @param new_library 新ARM16两入口库。 @param old_library 真实旧缺入口库。 @param out
 * 新capture。
 */
void gpu(const fs::path& new_library, const fs::path& old_library, const fs::path& out) {
    check(fs::is_regular_file(new_library) && fs::is_regular_file(old_library) &&
              !fs::equivalent(new_library, old_library),
          "Two distinct library files required");
    check(fs::create_directory(out), "Capture must be new");
    engine::test::verify_runtime_providers(KS_EXPECTED_LLVM_ROOT, stderr, "runtime ");
    check(std::fegetround() == FE_TONEAREST, "CPU nearest-even required");
    const auto suite = cases();
    auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
    check(bool(pool), "SDK autorelease pool nil");
    auto device = NS::TransferPtr(MTL::CreateSystemDefaultDevice());
    check(bool(device), "SDK device nil");
    auto queue = NS::TransferPtr(device->newCommandQueue());
    check(bool(queue), "SDK queue nil");
    NS::Error* e = nullptr;
    auto old = NS::TransferPtr(device->newLibrary(NS::String::string(old_library.c_str(), NS::UTF8StringEncoding), &e));
    check(bool(old) && !e, std::string("Old SDK library creation: ") + sdk_error(e));
    for (const auto* name : names) {
        auto f = NS::TransferPtr(old->newFunction(NS::String::string(name, NS::UTF8StringEncoding)));
        check(!f, std::string("Old library unexpectedly supplies native entry ") + name);
    }
    auto old_function = NS::TransferPtr(
        old->newFunction(NS::String::string("engine_quantized_packed_simd32_ieee_msl400_v1", NS::UTF8StringEncoding)));
    check(bool(old_function), "Old library must be real packed SIMD baseline");
    auto lib = NS::TransferPtr(device->newLibrary(NS::String::string(new_library.c_str(), NS::UTF8StringEncoding), &e));
    check(bool(lib) && !e, std::string("New SDK library creation: ") + sdk_error(e));
    std::array<NS::SharedPtr<MTL::ComputePipelineState>, 2> pipelines;
    for (size_t i = 0; i < names.size(); ++i) {
        pipelines[i] = pipeline(device.get(), lib.get(), names[i]);
    }
    size_t commands = 0, encoders = 0, completed = 0;
    for (const auto& c : suite) {
        auto dir = out / c.name;
        inputs(dir, c);
        Resources separate(device.get(), c);
        constexpr size_t base = 0;
        if (!c.only_fallback) {
            auto command = NS::RetainPtr(queue->commandBuffer());
            check(bool(command), "SDK command nil");
            encode(command.get(), pipelines[base].get(), separate, c);
            command->commit();
            ++commands;
            ++encoders;
            terminal(command.get(), separate, c, "native", dir, true);
        }
        {
            auto command = NS::RetainPtr(queue->commandBuffer());
            check(bool(command), "SDK command nil");
            encode(command.get(), pipelines[base + 1].get(), separate, c);
            command->commit();
            ++commands;
            ++encoders;
            terminal(command.get(), separate, c, "fallback", dir, false);
        }
        if (!c.only_fallback) {
            Resources together(device.get(), c);
            auto command = NS::RetainPtr(queue->commandBuffer());
            check(bool(command), "SDK command nil");
            encode(command.get(), pipelines[base].get(), together, c);
            encode(command.get(), pipelines[base + 1].get(), together, c);
            command->commit();
            ++commands;
            encoders += 2;
            terminal(command.get(), together, c, "together", dir, false);
        }
        ++completed;
        std::println("case={} passed={}/{}", c.name, completed, suite.size());
    }
    std::ofstream f(out / "manifest.json");
    f << std::format("{{\"schema\":\"arm16-native-sdk-v1\",\"cases\":{},\"actual_commands\":{},\"encoders\":{},"
                     "\"actual_new_pipelines\":2,\"old_missing_entries\":2,\"device\":{},\"new_library\":{},\"old_"
                     "library\":{},\"CPU_reference_build\":{},\"LLVM_profile\":{},\"host_policy\":\"nil-messaging-v1\","
                     "\"model_read\":false,\"performance_acceptance\":false,\"all_passed\":true}}\n",
                     suite.size(),
                     commands,
                     encoders,
                     json(device->name()->utf8String()),
                     json(fs::canonical(new_library).string()),
                     json(fs::canonical(old_library).string()),
                     json(KS_REFERENCE_BUILD),
                     json(KS_EXPECTED_LLVM_PROFILE));
    f.close();
    check(bool(f), "Save final manifest");
    std::println("all_passed cases={} actual_commands={} encoders={}", suite.size(), commands, encoders);
}
} // namespace

/** @brief CPU入口不创建设备；GPU参数必须显式完整。 @param argc 参数数。 @param argv 参数。 @return
 * 成功0、参数错误2、测试失败1。 */
int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::println("Usage: {} --cpu-self-test | NEW_LIB OLD_LIB NEW_OUT\nNo GPU is used by --help/--cpu-self-test.",
                     argv[0]);
        return 0;
    }
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--cpu-self-test") {
            std::println(
                "CPU passed cases={} ARM16_tree=1 N2=34c00000 N4=35000000 residual_native=00800000 fallback=00400000",
                cpu_self_test());
            return 0;
        }
        if (argc != 4 || std::string_view(argv[1]).starts_with("--") || std::string_view(argv[2]).starts_with("--") ||
            std::string_view(argv[3]).starts_with("--")) {
            std::println(stderr, "Expected NEW_LIB OLD_LIB NEW_OUT or --help/--cpu-self-test");
            return 2;
        }
        if (!fs::is_regular_file(argv[1]) || !fs::is_regular_file(argv[2]) || fs::exists(argv[3]) ||
            !fs::is_directory(fs::path(argv[3]).parent_path())) {
            std::println(stderr, "Libraries must exist; NEW_OUT must be fresh with existing parent");
            return 2;
        }
        gpu(argv[1], argv[2], argv[3]);
        return 0;
    }
    catch (const std::exception& e) {
        std::println(stderr, "arm16-native-test failed: {}", e.what());
        return 1;
    }
}
