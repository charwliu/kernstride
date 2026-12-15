/**
 * @file
 * @brief 张量矩阵投影和常驻投影共用的 K 轴及权重行窗口。
 */
#pragma once
#include <cstdint>
#include <optional>
#include <string_view>

#include "kernstride/container.hpp"

namespace engine::tensor::detail {

constexpr std::optional<DType> packed_activation_type(DType weight) noexcept {
    switch (weight) {
    case DType::q8_0:
        return DType::q8_0;
    case DType::q4_k:
    case DType::q5_k:
    case DType::q6_k:
        return DType::q8_k;
    default:
        return std::nullopt;
    }
}

struct ProjectionWindow {
    uint64_t first_row;
    uint64_t rows;
    uint64_t columns;
};

/** @brief 在权重的 N 轴取连续行。零行数表示从首行到末尾。 */
inline ProjectionWindow
projection_window(uint64_t input_columns, uint64_t weight_rows, uint64_t weight_columns, uint64_t first_row,
                  uint64_t row_count, std::string_view shape_error, std::string_view range_error) {
    require(input_columns == weight_columns && first_row < weight_rows, ErrorCode::invalid_argument, shape_error);
    const auto remaining = weight_rows - first_row;
    const auto rows = row_count ? row_count : remaining;
    require(rows <= remaining, ErrorCode::bounds, range_error);
    return {first_row, rows, weight_columns};
}

} // namespace engine::tensor::detail
