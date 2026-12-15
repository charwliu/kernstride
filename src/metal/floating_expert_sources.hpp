/** @file
 * @brief 浮点专家缓存的完整有序映射身份与布局验证；不访问SDK或读取权重内容。
 */
#pragma once
#include <span>
#include "floating_expert_layout.hpp"

namespace engine::gpu::detail {
/** @brief 验证按专家编号排列的映射张量，禁止名称重复、类型或形状混用。
 * @param weights 非空的1至256个非空张量指针；调用期间元数据及映射保持不变。
 * @param columns 当前设备输入的正列数。
 * @return 拼接布局；验证每份真实映射范围，但不解码、复制或检查权重数值。
 * @note 数值有限性及设备预算继续由upload_experts检查；返回后不借用张量指针。
 */
inline FloatingExpertLayout floating_expert_sources(std::span<const Tensor* const> weights, uint64_t columns) {
    require(!weights.empty() && weights.size() <= 256 && columns,
            ErrorCode::invalid_argument,
            "Floating expert cache requires 1..256 sources and positive input width");
    require(weights.front(), ErrorCode::invalid_argument, "Floating expert cache null source");
    const auto& first = *weights.front();
    require(first.dtype == DType::f32 || first.dtype == DType::bf16,
            ErrorCode::unsupported,
            "Floating expert cache requires F32/BF16");
    require(first.shape.size() == 2 && first.shape[0] && first.shape[1] == columns,
            ErrorCode::invalid_argument,
            "Floating expert cache requires matching rank-2 positive shape");
    require(first.shape[0] <= UINT32_MAX && columns <= UINT32_MAX,
            ErrorCode::unsupported,
            "Floating expert cache matrix index range");
    const auto rows = checked_mul(first.shape[0], weights.size());
    require(rows <= UINT32_MAX, ErrorCode::unsupported, "Floating expert cache total row range");
    const auto part_bytes = checked_mul(checked_mul(first.shape[0], columns), first.dtype == DType::bf16 ? 2u : 4u);
    const auto total_bytes = checked_mul(part_bytes, weights.size());
    for (size_t i = 0; i < weights.size(); ++i) {
        require(weights[i], ErrorCode::invalid_argument, "Floating expert cache null source");
        const auto& weight = *weights[i];
        require(!weight.name.empty() && weight.owner && weight.dtype == first.dtype && weight.shape == first.shape,
                ErrorCode::invalid_argument,
                "Floating expert cache named mapped sources must share type and shape");
        require(weight.bytes == part_bytes, ErrorCode::bounds, "Floating expert cache source byte count");
        for (size_t j = 0; j < i; ++j) {
            require(weights[j]->name != weight.name,
                    ErrorCode::invalid_argument,
                    "Floating expert cache duplicate source name");
        }
        static_cast<void>(weight.data());
    }
    return {rows, columns, part_bytes, total_bytes};
}
/** @brief 比较缓存快照与请求的全部有序身份，不读取映射或分配内存。
 * @param stored 缓存拥有的张量元数据和映射引用。
 * @param requested 已通过floating_expert_sources验证的当前请求。
 * @return 数量、名称、所有者、偏移、长度、形状及格式全部逐项相同。
 */
inline bool same_floating_expert_sources(std::span<const Tensor> stored, std::span<const Tensor* const> requested) {
    if (stored.size() != requested.size()) {
        return false;
    }
    for (size_t i = 0; i < stored.size(); ++i) {
        const auto* current = requested[i];
        const auto& old = stored[i];
        if (!current || old.name != current->name || old.owner != current->owner || old.offset != current->offset ||
            old.bytes != current->bytes || old.dtype != current->dtype || old.shape != current->shape) {
            return false;
        }
    }
    return true;
}
} // namespace engine::gpu::detail
