/** @file @brief GDN双分量衰减与SIMD归约。 */
// Error-free transforms use explicit FMA for residuals and prohibit reassociation
// and implicit contraction inside the compensated arithmetic only.
inline float2 tensor_compensated_pair_sum(float a, float b) {
#pragma clang fp reassociate(off) contract(off)
    const float high = a + b;
    const float z = high - a;
    return float2(high, (a - (high - z)) + (b - z));
}

inline float2 tensor_compensated_pair_add(float2 a, float2 b) {
#pragma clang fp reassociate(off) contract(off)
    const float2 high = tensor_compensated_pair_sum(a.x, b.x);
    const float2 low = tensor_compensated_pair_sum(a.y, b.y);
    const float2 combined = tensor_compensated_pair_sum(high.x, high.y + low.x);
    return tensor_compensated_pair_sum(combined.x, combined.y + low.y);
}

inline float2 tensor_compensated_pair_prod(float a, float b) {
#pragma clang fp reassociate(off) contract(off)
    const float high = a * b;
    return float2(high, fma(a, b, -high));
}

inline float2 tensor_compensated_pair_scale(float2 a, float b) {
#pragma clang fp reassociate(off) contract(off)
    const float2 high = tensor_compensated_pair_prod(a.x, b);
    return tensor_compensated_pair_sum(high.x, fma(a.y, b, high.y));
}

inline float2 tensor_compensated_pair_mul(float2 a, float2 b) {
#pragma clang fp reassociate(off) contract(off)
    const float2 high = tensor_compensated_pair_prod(a.x, b.x);
    return tensor_compensated_pair_sum(high.x, fma(a.x, b.y, fma(a.y, b.x, high.y)));
}

inline float2 tensor_compensated_exp(float g) {
#pragma clang fp reassociate(off) contract(off)
    if (g < -87.f) {
        return float2(precise::exp(g), 0.f);
    }
    // The reduced argument is in [-log(2)/2, log(2)/2].
    const float scale = rint(g * 1.4426950408889634f);
    const float2 a = tensor_compensated_pair_add(
        float2(g, 0.f), -tensor_compensated_pair_scale(float2(0x1.62e4300000000p-1f, -0x1.05c6100000000p-29f), scale));
    float2 p = float2(0x1.6124620000000p-33f, -0x1.8af25e0000000p-58f);
    p = tensor_compensated_pair_add(tensor_compensated_pair_mul(p, a),
                                    float2(0x1.1eed8e0000000p-29f, 0x1.ff1b140000000p-54f));
    p = tensor_compensated_pair_add(tensor_compensated_pair_mul(p, a),
                                    float2(0x1.ae64560000000p-26f, 0x1.fd51380000000p-52f));
    p = tensor_compensated_pair_add(tensor_compensated_pair_mul(p, a),
                                    float2(0x1.27e4fc0000000p-22f, -0x1.10ec140000000p-47f));
    p = tensor_compensated_pair_add(tensor_compensated_pair_mul(p, a),
                                    float2(0x1.71de3a0000000p-19f, 0x1.55b1cc0000000p-45f));
    p = tensor_compensated_pair_add(tensor_compensated_pair_mul(p, a),
                                    float2(0x1.a01a020000000p-16f, -0x1.7f97fa0000000p-42f));
    p = tensor_compensated_pair_add(tensor_compensated_pair_mul(p, a),
                                    float2(0x1.a01a020000000p-13f, -0x1.7f97fa0000000p-39f));
    p = tensor_compensated_pair_add(tensor_compensated_pair_mul(p, a),
                                    float2(0x1.6c16c20000000p-10f, -0x1.27d27e0000000p-35f));
    p = tensor_compensated_pair_add(tensor_compensated_pair_mul(p, a),
                                    float2(0x1.1111120000000p-7f, -0x1.ddddde0000000p-32f));
    p = tensor_compensated_pair_add(tensor_compensated_pair_mul(p, a),
                                    float2(0x1.5555560000000p-5f, -0x1.5555560000000p-30f));
    p = tensor_compensated_pair_add(tensor_compensated_pair_mul(p, a),
                                    float2(0x1.5555560000000p-3f, -0x1.5555560000000p-28f));
    p = tensor_compensated_pair_add(tensor_compensated_pair_mul(p, a), float2(0x1.0000000000000p-1f, 0x0.0p+0f));
    p = tensor_compensated_pair_add(tensor_compensated_pair_mul(p, a), float2(0x1.0000000000000p+0f, 0x0.0p+0f));
    p = tensor_compensated_pair_add(tensor_compensated_pair_mul(p, a), float2(0x1.0000000000000p+0f, 0x0.0p+0f));
    return float2(ldexp(p.x, int(scale)), ldexp(p.y, int(scale)));
}


inline float2 tensor_compensated_pair_reduce(float2 x) {
    for (uint offset = 16; offset; offset /= 2) {
        x = tensor_compensated_pair_add(x, float2(simd_shuffle_xor(x.x, offset), simd_shuffle_xor(x.y, offset)));
    }
    return x;
}

/** @brief Renormalize one level of the ordered GDN butterfly. */
inline float2 tensor_compensated_gdn_pair_merge(float2 x, float2 y) {
#pragma clang fp reassociate(off) contract(off)
    const float2 sum = tensor_compensated_pair_sum(x.x, y.x);
    return tensor_compensated_pair_sum(sum.x, (x.y + y.y) + sum.y);
}

inline float2 tensor_compensated_gdn_pair_reduce(float2 x) {
#pragma unroll
    for (uint offset = 16; offset; offset /= 2) {
        x = tensor_compensated_gdn_pair_merge(x, float2(simd_shuffle_xor(x.x, offset), simd_shuffle_xor(x.y, offset)));
    }
    return x;
}
