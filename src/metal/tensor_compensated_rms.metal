/** @file @brief 张量补偿卷积、RMS 和旋转相位。 */
inline float tensor_compensated_conv4(float4 input, float4 weight) {
    const auto first = tensor_compensated_pair_add(tensor_compensated_pair_prod(input.x, weight.x),
                                                   tensor_compensated_pair_prod(input.y, weight.y));
    const auto last = tensor_compensated_pair_add(tensor_compensated_pair_prod(input.z, weight.z),
                                                  tensor_compensated_pair_prod(input.w, weight.w));
    return tensor_compensated_pair_add(first, last).x;
}

constant float2 tensor_compensated_rope_frequencies[32] = {float2(0x1.0000000000000p+0f, 0x0.0p+0f),
                                                           float2(0x1.3566560000000p-1f, 0x1.129e3f0000000p-28f),
                                                           float2(0x1.75f0340000000p-2f, 0x1.af3d2ca000000p-27f),
                                                           float2(0x1.c3f06c0000000p-3f, -0x1.63b3464000000p-28f),
                                                           float2(0x1.111aee0000000p-3f, -0x1.411958c000000p-29f),
                                                           float2(0x1.4a12ae0000000p-4f, -0x1.f218520000000p-30f),
                                                           float2(0x1.8eec7e0000000p-5f, -0x1.0a2a940000000p-33f),
                                                           float2(0x1.e222ec0000000p-6f, 0x1.d425388000000p-32f),
                                                           float2(0x1.235a720000000p-6f, -0x1.d08d1a0000000p-33f),
                                                           float2(0x1.6020a40000000p-7f, -0x1.369daf8000000p-32f),
                                                           float2(0x1.a994280000000p-8f, 0x1.67a4d66000000p-33f),
                                                           float2(0x1.012cfa0000000p-8f, 0x1.5a1b426000000p-33f),
                                                           float2(0x1.36d21a0000000p-9f, -0x1.f34a7e8000000p-34f),
                                                           float2(0x1.77a7d80000000p-10f, 0x1.fb986c0000000p-36f),
                                                           float2(0x1.c603c40000000p-11f, -0x1.a73eee8000000p-37f),
                                                           float2(0x1.125c040000000p-11f, 0x1.565ae3e000000p-36f),
                                                           float2(0x1.4b96be0000000p-12f, 0x1.385b458000000p-37f),
                                                           float2(0x1.90c1820000000p-13f, -0x1.31c0778000000p-39f),
                                                           float2(0x1.e459c60000000p-14f, -0x1.03aeb72000000p-39f),
                                                           float2(0x1.24b0fe0000000p-14f, -0x1.e2ede58000000p-39f),
                                                           float2(0x1.61bea20000000p-15f, 0x1.c84e17c000000p-41f),
                                                           float2(0x1.ab88840000000p-16f, -0x1.e436a56000000p-41f),
                                                           float2(0x1.025b580000000p-16f, -0x1.92d35ea000000p-41f),
                                                           float2(0x1.383f880000000p-17f, -0x1.a42355c000000p-43f),
                                                           float2(0x1.7961820000000p-18f, -0x1.ef16ac2000000p-43f),
                                                           float2(0x1.c8198c0000000p-19f, 0x1.23f3f98000000p-44f),
                                                           float2(0x1.139e960000000p-19f, -0x1.b00d364000000p-44f),
                                                           float2(0x1.4d1c980000000p-20f, -0x1.62d5a20000000p-49f),
                                                           float2(0x1.9298ac0000000p-21f, 0x1.c6de25c000000p-46f),
                                                           float2(0x1.e693380000000p-22f, 0x1.f15b9a6000000p-47f),
                                                           float2(0x1.26091c0000000p-22f, -0x1.dc6f336000000p-47f),
                                                           float2(0x1.635e880000000p-23f, 0x1.dde40b0000000p-50f)};

inline float2 tensor_compensated_phase(uint position, uint pair) {
    const float2 angle = tensor_compensated_pair_scale(tensor_compensated_rope_frequencies[pair], float(position));
    const float c = precise::cos(angle.x);
    const float s = precise::sin(angle.x);
    return float2(fma(-s, angle.y, c), fma(c, angle.y, s));
}

/** @brief 保留双分量平方和，并以原顺序修正倒平方根。 */
template <uint Width>
inline float2 tensor_compensated_inverse_rms(float2 sum, float epsilon) {
#pragma clang fp reassociate(off) contract(off)
    const float2 target =
        tensor_compensated_pair_add(tensor_compensated_pair_scale(sum, 1.f / float(Width)), float2(epsilon, 0.f));
    const float scale = 1.f / precise::sqrt(target.x);
    const float2 error = tensor_compensated_pair_add(
        float2(1.f, 0.f), -tensor_compensated_pair_mul(target, tensor_compensated_pair_prod(scale, scale)));
    return tensor_compensated_pair_add(float2(scale, 0.f), tensor_compensated_pair_scale(error, scale * 0.5f));
}

/** @brief 按原序合并输入 RMS 的 16 份 SIMD 平方和。 */
inline float2 tensor_compensated_input_scale(const threadgroup float* shared, float epsilon, uint lane) {
#pragma clang fp reassociate(off) contract(off)
    float2 sum = lane < 16 ? float2(shared[2 * lane], shared[2 * lane + 1]) : float2(0.f);
    for (uint offset = 8; offset != 0; offset /= 2) {
        sum =
            tensor_compensated_pair_add(sum, float2(simd_shuffle_xor(sum.x, offset), simd_shuffle_xor(sum.y, offset)));
    }
    sum = float2(simd_broadcast(sum.x, 0), simd_broadcast(sum.y, 0));
    return tensor_compensated_inverse_rms<2048>(sum, epsilon);
}

/** @brief 输入与 Q/K 逐头 RMS 共用平方、SIMD 归约和写回。 */
template <uint Width>
inline void
tensor_compensated_compensated_rms(const device float* input, const device float* gain, device float* output,
                                   device atomic_uint* status, float epsilon, uint tid, threadgroup float* shared) {
#pragma clang fp reassociate(off) contract(off)
    static_assert(Width == 256 || Width == 2048, "Qwen compensated RMS widths");
    const float4 x = reinterpret_cast<const device float4*>(input)[tid];
    float2 sum(0.f);
    for (uint i = 0; i < 4; ++i) {
        sum = tensor_compensated_pair_add(sum, tensor_compensated_pair_prod(x[i], x[i]));
    }
    for (uint offset = 16; offset != 0; offset /= 2) {
        sum =
            tensor_compensated_pair_add(sum, float2(simd_shuffle_xor(sum.x, offset), simd_shuffle_xor(sum.y, offset)));
    }
    if (tid % 32 == 0) {
        shared[2 * (tid / 32)] = sum.x;
        shared[2 * (tid / 32) + 1] = sum.y;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float2 refined;
    if constexpr (Width == 256) {
        sum = tensor_compensated_pair_add(float2(shared[0], shared[1]), float2(shared[2], shared[3]));
        refined = tensor_compensated_inverse_rms<Width>(sum, epsilon);
    } else {
        if (tid < 32) {
            const float2 local_scale = tensor_compensated_input_scale(shared, epsilon, tid % 32);
            if (tid == 0) {
                // The scale uses two slots beyond the sixteen partial pairs.
                shared[32] = local_scale.x;
                shared[33] = local_scale.y;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        refined = float2(shared[32], shared[33]);
    }
    for (uint j = 0; j < 4; ++j) {
        const uint i = tid * 4 + j;
        const float result = tensor_compensated_pair_scale(tensor_compensated_pair_scale(refined, x[j]), gain[i]).x;
        output[i] = result;
        if (!tensor_reference_finite(result)) {
            atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
        }
    }
}
