/** @file @brief F32 到物理 F16、物理 BF16 和 BF16 舍入 F32 的离线特化。 */

enum class TensorCast : uint {
    f16,
    bf16,
    bf16_in_f32
};

template <TensorCast Conversion, typename Output>
kernel void tensor_float_cast(const device uint* input [[buffer(0)]], device Output* output [[buffer(1)]],
                                     device atomic_uint* status [[buffer(2)]], constant Bf16Params& p [[buffer(3)]],
                                     uint index [[thread_position_in_grid]]) {
    if (index >= p.count) {
        return;
    }
    bool valid = true;
    if constexpr (Conversion == TensorCast::f16) {
        static_assert(sizeof(Output) == 2, "F16 storage size");
        output[index] = Output(half_dot_input(input[index], valid));
    } else {
        const uint rounded = bf16_stage_bits(input[index], valid);
        if constexpr (Conversion == TensorCast::bf16) {
            static_assert(sizeof(Output) == 2, "BF16 storage size");
            output[index] = Output(rounded >> 16);
        } else {
            static_assert(Conversion == TensorCast::bf16_in_f32 && sizeof(Output) == 4, "BF16 carrier size");
            output[index] = Output(rounded);
        }
    }
    if (!valid) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
    }
}

template [[host_name("tensor_cast_f16_msl400_v1")]]
kernel void tensor_float_cast<TensorCast::f16, ushort>(const device uint*, device ushort*, device atomic_uint*,
                                                              constant Bf16Params&, uint);
template [[host_name("tensor_cast_bf16_msl400_v1")]]
kernel void tensor_float_cast<TensorCast::bf16, ushort>(const device uint*, device ushort*, device atomic_uint*,
                                                               constant Bf16Params&, uint);
template [[host_name("engine_bf16_round_rne_f32_msl400_v1")]]
kernel void tensor_float_cast<TensorCast::bf16_in_f32, uint>(const device uint*, device uint*,
                                                                    device atomic_uint*, constant Bf16Params&, uint);
