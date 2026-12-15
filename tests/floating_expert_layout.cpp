/** @file
 * @brief 浮点专家布局的独立纯CPU边界测试；所有span均来自真实小数组。
 * @note 不创建设备，不读取权重，不声称覆盖设备缓存或预算。
 */
#include "metal/floating_expert_layout.hpp"
#include <array>
#include <cstddef>
#include <limits>
#include <print>

namespace {
using namespace engine;
using gpu::detail::floating_expert_layout;
using Bytes = std::span<const std::byte>;
using Parts = std::span<const Bytes>;
size_t checks = 0; ///< 实际执行的断言数。
/** @brief 验证条件。 @param ok 条件。 @param label 失败定位。 */
void check(bool ok, std::string_view label) {
    require(ok, ErrorCode::numerical, label);
    ++checks;
}
/** @brief 检查真实视图的拒绝类别；不伪造与底层对象不匹配的span。
 * @param type 格式。 @param parts 小视图。 @param rows 单专家行。 @param cols 列。
 * @param code 预期错误。 @param label 边界说明。 */
void reject(DType type, Parts parts, uint64_t rows, uint64_t cols, ErrorCode code, std::string_view label) {
    const auto result = attempt([&] { return floating_expert_layout(type, parts, rows, cols); });
    check(!result && result.error().code == code, label);
}
/** @brief 检查所有返回字段及源span元数据保持原样。
 * @param type 格式。 @param parts 真实分片。 @param rows 单专家行。 @param cols 列。 */
void accept(DType type, Parts parts, uint64_t rows, uint64_t cols) {
    const auto first = parts.front();
    const auto layout = floating_expert_layout(type, parts, rows, cols);
    const uint64_t bytes = rows * cols * (type == DType::f32 ? 4 : 2);
    check(layout.rows == rows * parts.size() && layout.columns == cols && layout.part_bytes == bytes &&
              layout.total_bytes == bytes * parts.size(),
          "all returned dimensions and byte counts");
    check(parts.front().data() == first.data() && parts.front().size() == first.size(), "span metadata preserved");
}
/** @brief 有限小存储上的专家数、未对齐、精确长度和只验元数据契约。 */
void small_storage() {
    alignas(8) std::array<std::byte, 49> storage;
    storage.fill(std::byte{0xff}); // 若解释为F32/BF16均含NaN；helper不应做有限性扫描。
    const auto before = storage;
    for (auto type : {DType::f32, DType::bf16}) {
        const size_t width = type == DType::f32 ? 4 : 2;
        const Bytes unaligned = Bytes(storage).subspan(1, 6 * width);
        check(reinterpret_cast<uintptr_t>(unaligned.data()) % width != 0, "genuinely unaligned real storage");
        const std::array one{unaligned};
        accept(type, one, 2, 3);
        std::array<Bytes, 256> maximum;
        maximum.fill(unaligned); // 合法重叠视图；既不展开也不借用内容。
        accept(type, maximum, 2, 3);
        std::array<Bytes, 257> excessive;
        excessive.fill(unaligned);
        reject(type, {}, 2, 3, ErrorCode::invalid_argument, "zero experts");
        reject(type, excessive, 2, 3, ErrorCode::invalid_argument, "257 experts");
        reject(type, one, 0, 3, ErrorCode::invalid_argument, "zero rows");
        reject(type, one, 2, 0, ErrorCode::invalid_argument, "zero columns");
        reject(type, one, 0, 0, ErrorCode::invalid_argument, "both dimensions zero");
        const std::array minimal{Bytes(storage).subspan(1, width)};
        accept(type, minimal, 1, 1);
        const std::array empty_part{Bytes{}};
        reject(type, empty_part, 1, 1, ErrorCode::bounds, "empty part");
        const std::array short_part{unaligned.first(unaligned.size() - 1)};
        const std::array long_part{Bytes(storage).subspan(1, unaligned.size() + 1)};
        reject(type, short_part, 2, 3, ErrorCode::bounds, "one byte short");
        reject(type, long_part, 2, 3, ErrorCode::bounds, "one byte long");
        for (size_t i : {size_t{0}, size_t{127}, size_t{255}}) {
            auto mixed = maximum;
            mixed[i] = short_part.front();
            reject(type, mixed, 2, 3, ErrorCode::bounds, "unequal part first/middle/last");
        }
    }
    for (auto type : {DType::f16,
                      DType::u32,
                      DType::u8,
                      DType::q8_0,
                      DType::q4_k,
                      DType::q5_k,
                      DType::q6_k,
                      static_cast<DType>(999)}) {
        const std::array one{Bytes(storage).first(4)};
        reject(type, one, 1, 1, ErrorCode::unsupported, "unsupported or invalid dtype");
    }
    check(storage == before, "all original bytes preserved; NaN payloads never decoded");
}
/** @brief 用合法空分片验证大整数边界的检查顺序，绝不构造虚假的大span。
 * @note U32恰上界仍因真实存储不足返回bounds；这不是超大布局成功验收。 */
void arithmetic_boundaries() {
    constexpr uint64_t u32 = std::numeric_limits<uint32_t>::max();
    const std::array one{Bytes{}};
    const std::array two{Bytes{}, Bytes{}};
    for (auto type : {DType::f32, DType::bf16}) {
        reject(type, one, u32, 1, ErrorCode::bounds, "U32 maximum rows reaches size validation");
        reject(type, one, 1, u32, ErrorCode::bounds, "U32 maximum columns reaches size validation");
        reject(type, one, u32 + 1, 1, ErrorCode::unsupported, "rows exceed U32");
        reject(type, one, 1, u32 + 1, ErrorCode::unsupported, "columns exceed U32");
        reject(type, one, UINT64_MAX, 1, ErrorCode::unsupported, "U64 maximum rows");
        reject(type, one, 1, UINT64_MAX, ErrorCode::unsupported, "U64 maximum columns");
        reject(type, two, u32 / 2, 1, ErrorCode::bounds, "total rows U32-1 reaches size validation");
        reject(type, two, u32 / 2 + 1, 1, ErrorCode::unsupported, "total rows U32+1");
        reject(type, one, u32, u32, ErrorCode::overflow, "single part byte product overflows U64");
        const uint64_t last_safe_columns = type == DType::f32 ? uint64_t{1} << 30 : uint64_t{1} << 31;
        reject(type, one, u32, last_safe_columns, ErrorCode::bounds, "last safe column at U64 byte boundary");
        reject(type, one, u32, last_safe_columns + 1, ErrorCode::overflow, "next column overflows U64 bytes");
        // 先验证安全总字节；再令每part仍在U64内而总字节溢出，总行保持U32内。
        const uint64_t rows = type == DType::f32 ? uint64_t{1} << 29 : uint64_t{1} << 30;
        reject(type, two, rows, uint64_t{1} << 31, ErrorCode::bounds, "safe combined byte count");
        const uint64_t overflow_rows = type == DType::f32 ? uint64_t{1} << 30 : u32 / 2;
        const uint64_t overflow_cols = type == DType::f32 ? uint64_t{1} << 31 : u32;
        reject(
            type, two, overflow_rows, overflow_cols, ErrorCode::overflow, "aggregate bytes overflow after safe part");
    }
    // 3*(UINT32_MAX/3)恰为U32上界，下一行则越界；无需分配相应权重。
    const std::array three{Bytes{}, Bytes{}, Bytes{}};
    reject(DType::f32, three, u32 / 3, 1, ErrorCode::bounds, "exact U32 total rows reaches byte check");
    reject(DType::f32, three, u32 / 3 + 1, 1, ErrorCode::unsupported, "next aggregate row exceeds U32");
}
} // namespace
/** @brief 执行纯CPU测试。 @return 全部断言成功为0，否则1。 */
int main() {
    try {
        small_storage();
        arithmetic_boundaries();
        std::println("PASS floating expert CPU layout: {} assertions; no device or budget checks", checks);
        return 0;
    }
    catch (const std::exception& e) {
        std::println(stderr, "FAIL floating expert CPU layout: {}", e.what());
        return 1;
    }
}
