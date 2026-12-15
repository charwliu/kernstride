/** @file
 * @brief 浮点专家分片上传的纯CPU尺寸验证，不创建SDK资源或读取权重内容。
 */
#pragma once
#include <cstddef>
#include <cstdint>
#include <span>
#include "kernstride/container.hpp"

namespace engine::gpu::detail {
/** @brief 拼接后行主序矩阵的精确存储尺寸。 */
struct FloatingExpertLayout {
    uint64_t rows;        ///< 全部专家的总行数。
    uint64_t columns;     ///< 各专家共同列数。
    uint64_t part_bytes;  ///< 单个专家的字节数。
    uint64_t total_bytes; ///< 全部专家的字节数。
};
/** @brief 验证有限个F32/BF16字节分片的形状、U32索引和U64字节运算。
 * @param type F32或BF16存储。 @param parts 按专家编号排列的1至256份字节视图。
 * @param rows_per_expert 各专家正行数。 @param columns 共同正列数。
 * @return 精确尺寸；不读取或借用分片内容，实际上传另行验证全部权重有限性。
 */
inline FloatingExpertLayout floating_expert_layout(DType type, std::span<const std::span<const std::byte>> parts,
                                                   uint64_t rows_per_expert, uint64_t columns) {
    require(
        type == DType::f32 || type == DType::bf16, ErrorCode::unsupported, "Floating expert upload requires F32/BF16");
    require(!parts.empty() && parts.size() <= 256 && rows_per_expert && columns,
            ErrorCode::invalid_argument,
            "Floating expert upload requires 1..256 experts and positive dimensions");
    require(rows_per_expert <= UINT32_MAX && columns <= UINT32_MAX,
            ErrorCode::unsupported,
            "Floating expert matrix index range");
    const auto rows = checked_mul(rows_per_expert, parts.size());
    require(rows <= UINT32_MAX, ErrorCode::unsupported, "Floating expert total row index range");
    const auto part_bytes = checked_mul(checked_mul(rows_per_expert, columns), type == DType::bf16 ? 2u : 4u);
    const auto total_bytes = checked_mul(part_bytes, parts.size());
    for (const auto part : parts) {
        require(part.size() == part_bytes, ErrorCode::bounds, "Floating expert part storage size mismatch");
    }
    return {rows, columns, part_bytes, total_bytes};
}
} // namespace engine::gpu::detail
