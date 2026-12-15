/** @file @brief 现有张量算子的公共 Metal 参数和派发。 */
#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstddef>

#include "../runtime/tensor_projection_internal.hpp"
#include "../runtime/tensor_routing_internal.hpp"
#include "kernstride/ops.hpp"
#include "kernstride/qwen_gdn_math_profile.hpp"
#include "kernstride/tensor.hpp"

namespace engine::gpu::detail {

constexpr std::array<uint32_t, 8> routing_parameters(uint32_t experts, tensor::Routing routing) {
    return {experts, routing.top_k, tensor::detail::routing_policy_word(routing)};
}

constexpr tensor::Routing qwen_arm_routing(uint32_t top_k) {
    return {top_k, moe::WeightPolicy::normalized_selected, tensor::RoutingProfile::qwen_arm_vector};
}

constexpr std::array<uint32_t, 8> split_halves_parameters(uint32_t count, uint32_t width) {
    return {count, width};
}

constexpr tensor::GdnGateMath gdn_gate_math(MetalGdnMath math) {
    return math == MetalGdnMath::stable ? tensor::GdnGateMath::stable : tensor::GdnGateMath::arm_reference;
}

constexpr tensor::ProjectionOrder dense_order(cpu::DotReduction reduction) noexcept {
    switch (reduction) {
    case cpu::DotReduction::arm_fma16:
        return tensor::ProjectionOrder::arm_fma16;
    case cpu::DotReduction::arm_fma64:
        return tensor::ProjectionOrder::arm_fma64_blocked;
    case cpu::DotReduction::arm_fma64_unblocked:
        return tensor::ProjectionOrder::arm_fma64_unblocked;
    case cpu::DotReduction::arm_matrix_fma64:
        return tensor::ProjectionOrder::arm_matrix_fma64;
    default:
        return tensor::ProjectionOrder::backend_default;
    }
}

constexpr bool dense_arm64(tensor::ProjectionOrder order) noexcept {
    using enum tensor::ProjectionOrder;
    return order == arm_fma64_blocked || order == arm_fma64_unblocked || order == arm_matrix_fma64;
}

inline bool dense_blocked(tensor::ProjectionOrder order, uint64_t rows, uint64_t columns) {
    return order == tensor::ProjectionOrder::arm_fma64_blocked ||
           (order == tensor::ProjectionOrder::arm_matrix_fma64 && checked_mul(rows, columns) >= (uint64_t{1} << 21));
}

struct DenseProjectionParameters {
    uint32_t rows, columns, first_row, blocked, storage;
    std::array<uint32_t, 3> reserved{};
};
static_assert(sizeof(DenseProjectionParameters) == 32 && offsetof(DenseProjectionParameters, storage) == 16);

inline DenseProjectionParameters
dense_projection_parameters(DType storage, tensor::detail::ProjectionWindow window, tensor::ProjectionOrder order) {
    require(storage == DType::f32 || storage == DType::bf16 || storage == DType::f16,
            ErrorCode::unsupported,
            "Dense projection storage");
    const uint32_t storage_code = storage == DType::f32 ? 0u : storage == DType::bf16 ? 1u : 2u;
    return {static_cast<uint32_t>(window.rows),
            static_cast<uint32_t>(window.columns),
            static_cast<uint32_t>(window.first_row),
            uint32_t(dense_blocked(order, window.rows, window.columns)),
            storage_code};
}

struct PackedProjectionParameters {
    uint32_t rows, blocks, first_row, type;
    std::array<uint32_t, 4> reserved{};
};
static_assert(sizeof(PackedProjectionParameters) == 32 && offsetof(PackedProjectionParameters, type) == 12);

template <class Projection>
struct IndexedProjectionParameters {
    Projection projection;
    uint32_t selected, count, experts;
    uint32_t reserved = 0;
};
using DenseExpertProjectionParameters = IndexedProjectionParameters<DenseProjectionParameters>;
using PackedExpertProjectionParameters = IndexedProjectionParameters<PackedProjectionParameters>;
static_assert(sizeof(DenseExpertProjectionParameters) == 48 &&
              offsetof(DenseExpertProjectionParameters, selected) == 32);
static_assert(sizeof(PackedExpertProjectionParameters) == 48 &&
              offsetof(PackedExpertProjectionParameters, selected) == 32);

struct F32Dispatch {
    std::array<uint32_t, 8> parameters;
    uint32_t groups;
    uint32_t threads;
};

inline bool bf16_eager_rotary(tensor::RotaryMath math) {
    require(math == tensor::RotaryMath::native_bf16 || math == tensor::RotaryMath::eager_bf16,
            ErrorCode::unsupported,
            "BF16 RoPE arithmetic profile");
    return math == tensor::RotaryMath::eager_bf16;
}

inline std::array<uint32_t, 8> bf16_rotary_parameters(uint32_t heads, bool consecutive) {
    return {heads, 0u, std::bit_cast<uint32_t>(std::log2(500000.f)), uint32_t(consecutive)};
}

constexpr uint32_t bf16_attention_blocks(uint32_t tokens) {
    return tokens < 1024 ? 32u : tokens == 1024 ? 64u : 128u;
}

constexpr uint32_t qwen_f16_attention_padded(uint32_t count) {
    return (count + 255) / 256 * 256;
}

constexpr std::array<uint32_t, 8> qwen_f16_attention_parameters(uint32_t heads, uint32_t kv_heads, uint32_t position) {
    return {heads, kv_heads, position, qwen_f16_attention_padded(position + 1)};
}

enum class Mxfp8Kernel {
    exact,
    native_host_replay,
    native_device_replay,
};

constexpr const char* mxfp8_function(Mxfp8Kernel kernel) {
    switch (kernel) {
    case Mxfp8Kernel::exact:
        return "engine_mxfp8_simd32_separate_ieee_msl400_v1";
    case Mxfp8Kernel::native_host_replay:
        return "engine_mxfp8_simd32_native4_guarded_msl400_v1";
    case Mxfp8Kernel::native_device_replay:
        return "engine_mxfp8_simd32_native4_device_fallback_msl400_v1";
    }
    fail(ErrorCode::invalid_argument, "Unknown Metal MXFP8 kernel");
}

inline F32Dispatch mxfp8_dispatch(tensor::detail::ProjectionWindow window, Mxfp8Kernel kernel) {
    const auto rows = static_cast<uint32_t>(window.rows);
    const auto columns = static_cast<uint32_t>(window.columns);
    const auto offset = static_cast<uint32_t>(window.first_row);
    const auto groups = kernel == Mxfp8Kernel::exact ? rows : (rows - 1) / 4 + 1;
    return {{rows, columns, offset, 0, 0, 0, 0, 0}, groups, 32};
}

inline F32Dispatch elementwise_dispatch(uint32_t count, uint32_t threads) {
    return {{count, 0, 0, 0, 0, 0, 0, 0}, (count - 1) / threads + 1, threads};
}

constexpr uint32_t rms_gain_code(bool weighted, tensor::RmsGain gain) noexcept {
    return weighted ? (gain == tensor::RmsGain::centered ? 2u : 1u) : 0u;
}

inline tensor::RmsMath rms_math(cpu::RmsReduction reduction) {
    switch (reduction) {
    case cpu::RmsReduction::f32:
        return tensor::RmsMath::sequential_f32;
    case cpu::RmsReduction::arm_cascade_f32:
        return tensor::RmsMath::arm_cascade_f32;
    case cpu::RmsReduction::f64_sum:
        return tensor::RmsMath::f64_sum;
    }
    fail(ErrorCode::invalid_argument, "Metal RMS unknown reduction");
}

constexpr tensor::RmsGain rms_gain(cpu::Gain gain) noexcept {
    return gain == cpu::Gain::centered ? tensor::RmsGain::centered : tensor::RmsGain::ordinary;
}

constexpr bool ieee_rms_math(tensor::RmsMath math) noexcept {
    using enum tensor::RmsMath;
    return math == sequential_f32 || math == arm_cascade_f32 || math == f64_sum;
}

inline std::array<uint32_t, 8> ieee_rms_parameters(uint32_t width, uint32_t gain, tensor::RmsOptions options) {
    const uint32_t code = [&] {
        switch (options.math) {
        case tensor::RmsMath::sequential_f32:
            return 0u;
        case tensor::RmsMath::arm_cascade_f32:
            return 1u;
        case tensor::RmsMath::f64_sum:
            return 2u;
        default:
            fail(ErrorCode::unsupported, "Metal IEEE RMS arithmetic");
        }
    }();
    return {width, gain, code, std::bit_cast<uint32_t>(options.epsilon), 0, 0, 0, 0};
}

inline uint32_t bf16_compiled_scalar_bits(float value) {
    std::array<char, 64> text{};
    const auto formatted = std::to_chars(text.data(), text.data() + text.size(), value, std::chars_format::general, 7);
    require(formatted.ec == std::errc{}, ErrorCode::numerical, "BF16 RMS constant formatting");
    float result = 0;
    const auto parsed = std::from_chars(text.data(), formatted.ptr, result, std::chars_format::general);
    require(parsed.ec == std::errc{} && parsed.ptr == formatted.ptr, ErrorCode::numerical, "BF16 RMS constant parsing");
    return std::bit_cast<uint32_t>(result);
}

inline F32Dispatch bf16_rms_dispatch(uint32_t rows, uint32_t width, bool weighted, tensor::RmsOptions options) {
    const auto gain = rms_gain_code(weighted, options.gain);
    const uint32_t threads = width > 4096 ? 1024u : ((width + 3) / 4 + 31) / 32 * 32;
    const auto eps = gain == 2 ? bf16_compiled_scalar_bits(options.epsilon) : std::bit_cast<uint32_t>(options.epsilon);
    const auto reciprocal = gain == 2 ? bf16_compiled_scalar_bits(1.0f / float(width)) : 0u;
    return {{rows, width, threads, gain, eps, reciprocal, 0, 0}, rows, threads};
}

inline F32Dispatch gdn_gate_dispatch(uint32_t tokens, uint32_t heads, tensor::DecayStorage storage) {
    require(tokens && tokens <= 4096 && heads, ErrorCode::invalid_argument, "Metal GDN gates shape");
    const auto count = uint64_t(tokens) * heads;
    const bool paired = storage == tensor::DecayStorage::compensated_f32;
    require(count <= UINT32_MAX / (paired ? 2u : 1u), ErrorCode::bounds, "Metal GDN gates element index range");
    return {{tokens, heads, uint32_t(paired), 0, 0, 0, 0, 0}, uint32_t((count - 1) / 64 + 1), 64};
}

inline const char* gdn_gate_function(tensor::GdnGateMath math) {
    switch (math) {
    case tensor::GdnGateMath::stable:
        return "engine_gdn_gates_range_exp_atanh19_msl400_v1";
    case tensor::GdnGateMath::arm_reference:
        return "engine_gdn_gates_arm_table_f64_msl400_v1";
    case tensor::GdnGateMath::qwen_reference:
        return "engine_gdn_reference_gates_msl400_v1";
    }
    fail(ErrorCode::invalid_argument, "GDN math profile");
}

constexpr std::array<uint32_t, 8> head_rms_parameters(uint32_t tokens, uint32_t heads, tensor::RmsOptions options) {
    return {tokens,
            heads,
            std::bit_cast<uint32_t>(options.epsilon),
            uint32_t(options.math == tensor::RmsMath::f64_sum),
            0,
            0,
            0,
            0};
}

inline F32Dispatch gdn_norm_dispatch(uint32_t tokens, tensor::GdnNormOptions options) {
    const auto [kh, vh, epsilon, math] = options;
    require(tokens && tokens <= 4096 && kh && vh && vh % kh == 0, ErrorCode::invalid_argument, "Metal GDN norm shape");
    const auto heads = uint64_t(kh) * 2 + vh;
    const auto rows = uint64_t(tokens) * heads;
    require(rows <= UINT32_MAX / 128, ErrorCode::bounds, "Metal GDN norm element index range");
    const bool qwen = math == tensor::GdnNormMath::qwen_reference;
    return {{tokens,
             kh,
             vh,
             std::bit_cast<uint32_t>(epsilon),
             math == tensor::GdnNormMath::sequential_f32 ? 0u : 1u,
             0,
             0,
             0},
            static_cast<uint32_t>(qwen ? heads : (rows - 1) / 64 + 1),
            qwen ? 32u : 64u};
}

inline const char* delta_function(tensor::GatedDeltaMath math) {
    switch (math) {
    case tensor::GatedDeltaMath::fma16:
        return "engine_delta128_fma16_msl400_v1";
    case tensor::GatedDeltaMath::qwen_reference:
        return "engine_delta128_reference32_msl400_v1";
    case tensor::GatedDeltaMath::qwen_reference_vector:
        return "engine_delta128_reference32_vector_msl400_v1";
    }
    fail(ErrorCode::invalid_argument, "Metal gated delta arithmetic");
}

inline F32Dispatch gated_delta_dispatch(uint32_t tokens, uint32_t key_heads, uint32_t value_heads,
                                        tensor::DecayStorage storage, tensor::GatedDeltaMath math) {
    std::array<uint32_t, 8> words{
        tokens, key_heads, value_heads, uint32_t(storage == tensor::DecayStorage::compensated_f32)};
    switch (math) {
    case tensor::GatedDeltaMath::fma16:
        return {words, value_heads * 2, 64};
    case tensor::GatedDeltaMath::qwen_reference:
        return {words, value_heads * 32, 128};
    case tensor::GatedDeltaMath::qwen_reference_vector:
        return {words, value_heads * 64, 64};
    }
    fail(ErrorCode::invalid_argument, "Metal gated delta arithmetic");
}

inline F32Dispatch activation_quant_dispatch(DType format, uint32_t blocks) {
    require(blocks && (format == DType::q8_0 || format == DType::q8_k),
            ErrorCode::invalid_argument,
            "Metal activation quantization blocks or format");
    return {{0, blocks, 0, format == DType::q8_0 ? 0u : 1u, 0, 0, 0, 0}, (blocks - 1) / 2 + 1, 64};
}

inline F32Dispatch causal_conv4_dispatch(uint32_t tokens, uint32_t channels, uint32_t threads) {
    require(tokens && tokens <= 4096 && channels, ErrorCode::invalid_argument, "Metal conv4 shape");
    require(uint64_t(tokens) * channels <= UINT32_MAX && uint64_t(channels) * 4 <= UINT32_MAX,
            ErrorCode::bounds,
            "Metal conv4 element index range");
    return {{tokens, channels, 0, 0, 0, 0, 0, 0}, (channels - 1) / threads + 1, threads};
}

constexpr const char* causal_conv4_function(tensor::CausalConvMath math) noexcept {
    return math == tensor::CausalConvMath::qwen_silu ? "engine_qwen_reference_conv4_silu_msl400_v1"
                                                     : "engine_conv4_separate_msl400_v1";
}

inline uint32_t packed_weight_code(DType dtype) {
    switch (dtype) {
    case DType::q8_0:
        return 0;
    case DType::q4_k:
        return 1;
    case DType::q5_k:
        return 2;
    case DType::q6_k:
        return 3;
    default:
        fail(ErrorCode::unsupported, "Packed projection weight type");
    }
}

inline PackedProjectionParameters packed_projection_parameters(DType dtype, tensor::detail::ProjectionWindow window) {
    const auto packing = packed_weight_code(dtype);
    const uint32_t block = type_info(dtype).block_elements;
    require(window.rows && window.columns && window.columns % block == 0,
            ErrorCode::invalid_argument,
            "Packed projection shape");
    return {static_cast<uint32_t>(window.rows),
            static_cast<uint32_t>(window.columns / block),
            static_cast<uint32_t>(window.first_row),
            packing};
}

inline F32Dispatch packed_f32_dispatch(DType dtype, uint32_t rows, uint32_t columns) {
    const auto params = packed_projection_parameters(dtype, {0, rows, columns});
    const uint32_t tile = params.type == 0 || params.type == 2 ? 2 : 4;
    return {std::bit_cast<std::array<uint32_t, 8>>(params), (rows - 1) / tile + 1, params.type == 0 ? 128u : 64u};
}

constexpr uint32_t binary_f32_code(tensor::BinaryOp operation) noexcept {
    switch (operation) {
    case tensor::BinaryOp::add:
        return 0;
    case tensor::BinaryOp::multiply:
        return 1;
    }
    return 3; // 2 是逐项缩放，3 是原逐项内核的非法操作码。
}

inline F32Dispatch binary_f32_dispatch(uint32_t count, tensor::BinaryOp operation) {
    require(count, ErrorCode::invalid_argument, "Empty Metal binary operation");
    return {{count, binary_f32_code(operation), 0, 0, 0, 0, 0, 0}, (count - 1) / 64 + 1, 64};
}

} // namespace engine::gpu::detail
