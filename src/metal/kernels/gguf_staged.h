#pragma once
#include "quant_formats.h"

// The GGUF tiles' dequantization (kernels/shared/gguf_linear.metal and kernels/shared/moe_gguf.metal, through
// kernels/common/gguf_staged_tile.h and kernels/common/gguf_column_tile.h), shared with the dequantization test.
// Includers set `#pragma clang fp reassociate(off)` first, so the source order of float operations holds here.
// One thread decodes one column's group of 32 (kernels/common/quant_formats.h) to half, each value rounded once, and
// hands it to sink(c, lo, hi) by chunk: lo holds chunk c's pairs 0, 1 (elements 4c..4c+3), hi its pairs 2, 3
// (elements 16+4c..16+4c+3). The staged tiles store the group into their stage (dequant32), the column tile keeps it
// in registers.
template <class F>
inline half2 staged_linear(uint pair, float s, float m) {
    // 0x6400 is half 1024, whose ulp is 1: or-ing a code into its mantissa makes 1024 + code, exactly.
    const float2 code = float2(as_type<half2>(pair | 0x64006400u) - half2(half(1024 + F::Zero)));
    if constexpr (F::Zero) {
        return half2(code * s);
    } else {
        return half2(fma(code, float2(s), float2(m)));
    }
}
// One chunk of a group, its coefficients `k` (F::coef of the group's meta and, where its scale is in every chunk, of
// any of its chunks): lo its pairs 0, 1 (elements 4c..4c+3 of a chunk c), hi its pairs 2, 3 (elements 16+4c..16+4c+3),
// each value rounded once to half. The matrix tile decodes the chunk a lane's fragment elements hold alone.
template <class F, bool WideDirect = false>
inline void dequant_chunk(typename F::Chunk q, QuantCoef k, [[maybe_unused]] threadgroup half2* tl, thread half4& lo,
                          thread half4& hi) {
    if constexpr (F::Kind == QuantLinear) {
        if constexpr (WideDirect && QuantWideCodes<F>::value) {
            // 8-bit unsigned affine codes convert directly from uchar4 to float4,
            // matching staged_linear's 1024 + code - 1024 bit for bit without pair unpacking.
            lo = half4(fma(float4(as_type<uchar4>(q.x)), float4(k.s.x), float4(k.m.x)));
            hi = half4(fma(float4(as_type<uchar4>(q.y)), float4(k.s.y), float4(k.m.y)));
        } else {
            const uint4 p = F::codes(q);
            lo = half4(staged_linear<F>(p.x, k.s.x, k.m.x), staged_linear<F>(p.y, k.s.x, k.m.x));
            hi = half4(staged_linear<F>(p.z, k.s.y, k.m.y), staged_linear<F>(p.w, k.s.y, k.m.y));
        }
    }
}
template <class F, bool WideDirect = false, class Sink>
inline void dequant32_chunks(typename F::Payload w, typename F::Meta meta, ushort j, threadgroup half2* tl, Sink sink) {
    QuantCoef k;
    if constexpr (F::ScaleInChunk) {
        k = F::coef(meta, F::chunk(w, 0));
    } else {
        k = F::coef(meta, j);
    }
#pragma unroll
    for (ushort c = 0; c < 4; ++c) {
        half4 lo, hi;
        dequant_chunk<F, WideDirect>(F::chunk(w, c), k, tl, lo, hi);
        sink(c, lo, hi);
    }
}
// The group into a stage column: chunk c's pairs 0, 1 at dst + 4c, pairs 2, 3 at dst + 16 + 4c.
template <class F, bool WideDirect = false>
inline void
dequant32(typename F::Payload w, typename F::Meta meta, ushort j, threadgroup half2* tl, threadgroup half* dst) {
    dequant32_chunks<F, WideDirect>(w, meta, j, tl, [&](ushort c, half4 lo, half4 hi) __attribute__((always_inline)) {
        *((threadgroup half4*)(dst + 4 * c)) = lo;
        *((threadgroup half4*)(dst + 16 + 4 * c)) = hi;
    });
}
