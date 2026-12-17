/** @file @brief Shared lowering for contiguous BF16 projections with the FMA64 reduction order. */
#pragma once

#include <format>
#include <optional>
#include "kernstride/graph.hpp"
#include "tensor_dispatch_internal.hpp"

namespace engine::gpu::detail {

struct Bf16ProjectionShape {
    uint32_t rows, columns, tokens, slots, experts;
    bool per_slot_input;
};

inline bool supports_bf16_matmul_id(Bf16ProjectionShape shape, tensor::ProjectionOrder order) {
    return dense_arm64(order) && shape.rows && shape.columns && shape.columns % 64 == 0 && shape.tokens &&
           shape.tokens <= UINT16_MAX && shape.slots && shape.slots <= UINT16_MAX;
}

inline bool supports_bf16_paired_matmul(Bf16ProjectionShape shape, tensor::ProjectionOrder order) {
    return dense_arm64(order) && shape.tokens == 1 && shape.rows >= 256 &&
           (shape.columns == 512 || shape.columns == 2048 || shape.columns == 4096);
}

inline graph::Kernel bf16_matmul_kernel(Bf16ProjectionShape shape, tensor::ProjectionOrder order, graph::Binding weight,
                                        graph::Binding input, graph::Binding output, graph::Binding status,
                                        std::optional<graph::Binding> ids, bool aligned_weight, bool aligned_input) {
    auto single = shape;
    if (!ids) {
        single.tokens = 1;
    }
    const bool paired = aligned_input && supports_bf16_paired_matmul(single, order);
    require(supports_bf16_matmul_id(shape, order) && shape.experts &&
                (ids || (paired && shape.experts == 1 && shape.slots == 1)),
            ErrorCode::unsupported,
            "Metal tensor BF16 tiled projection shape or order");
    const auto input_rows = uint64_t{shape.tokens} * (shape.per_slot_input ? shape.slots : 1);
    const auto output_rows = uint64_t{shape.tokens} * shape.slots;
    require(weight.bytes == checked_mul(uint64_t{shape.rows} * shape.columns, 2ull * shape.experts) &&
                input.bytes == checked_mul(input_rows, uint64_t{shape.columns} * sizeof(float)) &&
                output.bytes == checked_mul(output_rows, uint64_t{shape.rows} * sizeof(float)) &&
                status.bytes == sizeof(uint32_t) && (!ids || ids->bytes == output_rows * sizeof(uint32_t)),
            ErrorCode::invalid_argument,
            "Metal tensor BF16 tiled projection binding size");
    const std::array words{shape.rows,
                           shape.columns,
                           shape.slots,
                           shape.experts,
                           uint32_t(shape.per_slot_input),
                           uint32_t(dense_blocked(order, shape.rows, shape.columns)),
                           uint32_t(aligned_weight),
                           0u};
    const auto params = std::as_bytes(std::span(words));
    weight.index = 0;
    input.index = 1;
    output.index = 2;
    status.index = 3;
    std::vector bindings{weight, input, output, status};
    if (ids) {
        ids->index = 5;
        bindings.push_back(*ids);
    }
    std::string function;
    if (paired) {
        function = std::format("tensor_bf16_{}_pair_fma64_k{}_msl400_v1", ids ? "matmul_id" : "matmul", shape.columns);
    } else {
        function = shape.columns == 512    ? "tensor_bf16_matmul_id_fma64_k512_msl400_v1"
                   : shape.columns == 2048 ? "tensor_bf16_matmul_id_fma64_k2048_msl400_v1"
                                           : "tensor_bf16_matmul_id_fma64_msl400_v1";
    }
    const uint32_t rows_per_group = paired ? 8 : 4;
    return graph::Kernel{std::move(function),
                         std::move(bindings),
                         {{4, {params.begin(), params.end()}}},
                         {(shape.rows - 1) / rows_per_group + 1, shape.slots, shape.tokens},
                         {128, 1, 1},
                         {}};
}

} // namespace engine::gpu::detail
