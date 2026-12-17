/** @file @brief Q8_0／Q8_K 激活投影，按权重格式和专家路由离线特化。 */
#include "tensor_packed_params.metal"

template <uint Packing, bool Routed>
kernel void
tensor_integer_projection(const device uchar* weights [[buffer(0)]], const device uchar* input [[buffer(1)]],
                          device uint* output [[buffer(2)]], device atomic_uint* status [[buffer(3)]],
                          constant TensorPackedParams& p [[buffer(4)]], const device uint* ids [[buffer(6)]],
                          uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]],
                          uint3 size [[threads_per_threadgroup]], uint width [[threads_per_simdgroup]]) {
    if (p.projection.type != Packing || width != 32 || size.x != 32 || size.y != 1 || size.z != 1 ||
        group.z >= p.tokens || group.y >= p.slots) {
        if (!lane) {
            atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
        }
        return;
    }
    uint first = 0;
    if constexpr (Routed) {
        const uint id = ids[ulong(group.z) * p.slots + group.y];
        const ulong row = ulong(id) * p.projection.rows;
        if (id >= p.experts || row + p.projection.rows > 0xfffffffful) {
            if (!lane) {
                atomic_fetch_or_explicit(status, 4u, memory_order_relaxed);
            }
            return;
        }
        first = uint(row);
    }
    constexpr uint block_bytes = Packing == 0 ? sizeof(Activation8) : sizeof(ActivationK);
    const ulong activation_row = ulong(group.z) * p.activation_slots + (p.activation_slots == 1 ? 0 : group.y);
    const ulong output_row = ulong(group.z) * p.slots + group.y;
    packed_simd32_ieee_row<Packing>(weights,
                                    input + activation_row * p.projection.blocks * block_bytes,
                                    output + output_row * p.projection.rows,
                                    status,
                                    p.projection,
                                    group.x,
                                    lane,
                                    first);
}

#define KS_TENSOR_INTEGER_ENTRY(Name, Packing, Routed)                                                                 \
    template [[host_name(Name)]]                                                                                       \
    kernel void tensor_integer_projection<Packing, Routed>(const device uchar*,                                        \
                                                           const device uchar*,                                        \
                                                           device uint*,                                               \
                                                           device atomic_uint*,                                        \
                                                           constant TensorPackedParams&,                               \
                                                           const device uint*,                                         \
                                                           uint3,                                                      \
                                                           uint,                                                       \
                                                           uint3,                                                      \
                                                           uint)

KS_TENSOR_INTEGER_ENTRY("tensor_q8_q8_0_msl400_v1", 0, false);
KS_TENSOR_INTEGER_ENTRY("tensor_q4_q8_k_msl400_v1", 1, false);
KS_TENSOR_INTEGER_ENTRY("tensor_q5_q8_k_msl400_v1", 2, false);
KS_TENSOR_INTEGER_ENTRY("tensor_q6_q8_k_msl400_v1", 3, false);
KS_TENSOR_INTEGER_ENTRY("tensor_q8_id_q8_0_msl400_v1", 0, true);
KS_TENSOR_INTEGER_ENTRY("tensor_q4_id_q8_k_msl400_v1", 1, true);
KS_TENSOR_INTEGER_ENTRY("tensor_q5_id_q8_k_msl400_v1", 2, true);
KS_TENSOR_INTEGER_ENTRY("tensor_q6_id_q8_k_msl400_v1", 3, true);

#undef KS_TENSOR_INTEGER_ENTRY
