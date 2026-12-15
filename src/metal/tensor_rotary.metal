/** @file @brief 使用显式相位表的 RoPE，按配对及乘加模式离线特化。 */

template <bool Interleaved, bool Fused>
kernel void tensor_rope_table(const device uint* input [[buffer(0)]], const device uint* positions [[buffer(1)]],
                                     const device uint* phases [[buffer(2)]], device uint* output [[buffer(3)]],
                                     device atomic_uint* status [[buffer(4)]], constant uint* p [[buffer(5)]],
                                     uint2 i [[thread_position_in_grid]]) {
    const uint head_width = p[0], rotary_width = p[1], row_width = p[2];
    if (i.x >= row_width || i.y >= p[3]) {
        return;
    }
    const ulong position = p[5] ? ulong(positions[0]) + i.y : positions[i.y];
    if (position >= p[4]) {
        if (i.x == 0) {
            atomic_fetch_or_explicit(status, 2u, memory_order_relaxed);
        }
        return;
    }
    const uint channel = i.x % head_width;
    const ulong index = ulong(i.y) * row_width + i.x;
    uint result = input[index];
    bool valid = rms_finite(result);
    if (channel < rotary_width) {
        const uint half_width = rotary_width / 2;
        const uint pair = Interleaved ? channel / 2 : channel % half_width;
        const bool second = Interleaved ? (channel & 1u) != 0 : channel >= half_width;
        const ulong left = index - channel + (Interleaved ? 2 * pair : pair);
        const uint a = input[left], b = input[left + (Interleaved ? 1 : half_width)];
        const ulong phase = position * rotary_width + pair;
        const uint c = phases[phase], s = phases[phase + half_width];
        if constexpr (Fused) {
            valid = valid && rms_finite(a) && rms_finite(s) && rms_finite(c);
            const uint product = rms_multiply(b, second ? c : s, valid);
            if (valid) {
                result = fused_f32_bits(a, second ? s : c, second ? product : product ^ 0x80000000u);
                valid = rms_finite(result);
            }
        } else {
            const uint first = rms_multiply(second ? b : a, c, valid);
            const uint other = rms_multiply(second ? a : b ^ 0x80000000u, s, valid);
            result = rms_add(first, other, valid);
        }
    }
    if (!valid) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
        return;
    }
    output[index] = result;
}

#define KS_TENSOR_ROPE_ENTRY(Name, Interleaved, Fused)                                                              \
    template [[host_name(Name)]]                                                                                       \
    kernel void tensor_rope_table<Interleaved, Fused>(const device uint*,                                       \
                                                             const device uint*,                                       \
                                                             const device uint*,                                       \
                                                             device uint*,                                             \
                                                             device atomic_uint*,                                      \
                                                             constant uint*,                                           \
                                                             uint2)

KS_TENSOR_ROPE_ENTRY("tensor_rope_split_msl400_v1", false, false);
KS_TENSOR_ROPE_ENTRY("tensor_rope_split_fma_msl400_v1", false, true);
KS_TENSOR_ROPE_ENTRY("tensor_rope_interleaved_msl400_v1", true, false);
KS_TENSOR_ROPE_ENTRY("tensor_rope_interleaved_fma_msl400_v1", true, true);

#undef KS_TENSOR_ROPE_ENTRY
