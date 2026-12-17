/** @file @brief Shared SIMD matrix fragments for dense and routed batch projections. */
#pragma once

#include <metal_simdgroup_matrix>

namespace tensor_simd_mma {

// One SIMD lane owns two adjacent columns in its 8×8 result fragment.
inline uint2 result_coordinates(uint lane) {
    return uint2(((lane / 4) & 2) * 2 + (lane % 2) * 2, ((lane / 4) & 4) + ((lane / 2) % 4));
}

struct F32Fragment {
    simdgroup_float8x8 matrix;

    void clear() thread {
        matrix = make_filled_simdgroup_matrix<float, 8>(0.f);
    }

    template <typename Left, typename Right>
    void add(const thread Left& left, const thread Right& right) thread {
        simdgroup_multiply_accumulate(matrix, left, right, matrix);
    }

    float2 result() const thread {
        return float2(matrix.thread_elements()[0], matrix.thread_elements()[1]);
    }
};

// Quantized expert tiles fold a new K8 result with the original compensation.
struct CompensatedK8Fragment {
    F32Fragment partial;
    float2 total;
    float2 correction;

    void clear() thread {
        partial.clear();
        total = 0.f;
        correction = 0.f;
    }

    template <typename Left, typename Right>
    void add(const thread Left& left, const thread Right& right) thread {
        partial.add(left, right);
        {
#pragma clang fp reassociate(off) contract(off)
            const float2 adjusted = partial.result() - correction;
            const float2 next = total + adjusted;
            correction = (next - total) - adjusted;
            total = next;
        }
        partial.clear();
    }

    float2 result() const thread {
        return total;
    }
};

template <bool Paired = false, typename Sum, uint Rows, uint Columns>
inline void clear(thread Sum (&sum)[Rows][Columns], thread Sum (*paired)[Columns] = nullptr) {
#pragma unroll
    for (uint row = 0; row < Rows; ++row) {
#pragma unroll
        for (uint column = 0; column < Columns; ++column) {
            sum[row][column].clear();
            if constexpr (Paired) {
                paired[row][column].clear();
            }
        }
    }
}

template <bool Paired = false, typename Sum, uint Rows, uint Columns, typename Left, typename Right>
inline void add(thread Sum (&sum)[Rows][Columns], const thread Left (&left)[Rows], const thread Right (&right)[Columns],
                thread Sum (*paired)[Columns] = nullptr, const thread Right* second = nullptr) {
#pragma unroll
    for (uint row = 0; row < Rows; ++row) {
#pragma unroll
        for (uint column = 0; column < Columns; ++column) {
            sum[row][column].add(left[row], right[column]);
            if constexpr (Paired) {
                paired[row][column].add(left[row], second[column]);
            }
        }
    }
}

} // namespace tensor_simd_mma
