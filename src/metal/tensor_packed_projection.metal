/** @file @brief 按量化格式和专家路由特化的张量投影入口。 */
#include "tensor_packed_params.metal"

template <uint Packing, bool Routed>
kernel void
tensor_packed_projection(const device uchar* weights [[buffer(0)]], const device float* input [[buffer(1)]],
                         device float* output [[buffer(2)]], device atomic_uint* status [[buffer(3)]],
                         constant TensorPackedParams& p [[buffer(4)]], const device uint* ids [[buffer(6)]],
                         uint3 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                         uint3 size [[threads_per_threadgroup]], uint width [[threads_per_simdgroup]]) {
    threadgroup float shared[64];
    if (p.projection.type != Packing || width != 32 || size.x != (Packing == 0 ? 128 : 64) || size.y != 1 ||
        size.z != 1 || group.z >= p.tokens || group.y >= p.slots) {
        if (tid == 0) {
            atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
        }
        return;
    }

    uint first = 0;
    if constexpr (Routed) {
        const uint id = ids[ulong(group.z) * p.slots + group.y];
        const ulong row = ulong(id) * p.projection.rows;
        if (id >= p.experts || row + p.projection.rows > 0xfffffffful) {
            if (tid == 0) {
                atomic_fetch_or_explicit(status, 4u, memory_order_relaxed);
            }
            return;
        }
        first = uint(row);
    }
    const ulong columns = ulong(p.projection.blocks) * (Packing == 0 ? 32u : 256u);
    const ulong x = ulong(group.z) * p.activation_slots + (p.activation_slots == 1 ? 0 : group.y);
    const ulong y = ulong(group.z) * p.slots + group.y;
    tensor_reference_packed_rows<Packing>(weights,
                                          input + x * columns,
                                          output + y * p.projection.rows,
                                          status,
                                          p.projection,
                                          first,
                                          group.x,
                                          tid,
                                          shared);
}

#define KS_TENSOR_PACKED_ENTRY(Name, Packing, Routed)                                                                  \
    template [[host_name(Name)]]                                                                                       \
    kernel void tensor_packed_projection<Packing, Routed>(const device uchar*,                                         \
                                                          const device float*,                                         \
                                                          device float*,                                               \
                                                          device atomic_uint*,                                         \
                                                          constant TensorPackedParams&,                                \
                                                          const device uint*,                                          \
                                                          uint3,                                                       \
                                                          uint,                                                        \
                                                          uint3,                                                       \
                                                          uint)

KS_TENSOR_PACKED_ENTRY("tensor_q8_f32_msl400_v1", 0, false);
KS_TENSOR_PACKED_ENTRY("tensor_q4_f32_msl400_v1", 1, false);
KS_TENSOR_PACKED_ENTRY("tensor_q5_f32_msl400_v1", 2, false);
KS_TENSOR_PACKED_ENTRY("tensor_q6_f32_msl400_v1", 3, false);
KS_TENSOR_PACKED_ENTRY("tensor_q8_id_f32_msl400_v1", 0, true);
KS_TENSOR_PACKED_ENTRY("tensor_q4_id_f32_msl400_v1", 1, true);
KS_TENSOR_PACKED_ENTRY("tensor_q5_id_f32_msl400_v1", 2, true);
KS_TENSOR_PACKED_ENTRY("tensor_q6_id_f32_msl400_v1", 3, true);

#undef KS_TENSOR_PACKED_ENTRY
