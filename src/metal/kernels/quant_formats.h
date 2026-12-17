#pragma once
#include <metal_stdlib>
#include "QuantFormat.h"
using namespace metal;

// Splash MLX affine format helpers, restricted to the two expert formats.
enum QuantKind : ushort {
    QuantLinear,
    QuantCodebook,
    QuantInt8,
    QuantGrid,
    QuantFloat8,
    QuantFloat16
};

struct QuantCoef {
    float2 s;
    float2 m = float2(0.0f);
};

// The id, sizes and traits of format F of kind K with code offset Z, whose
// coefficients cover G elements (32 * MetaGroups where the groups of a meta
// unit share one) and, with InChunk, whose scales are in every chunk of a
// group.
#define QUANT_FORMAT(F, K, Z, G, InChunk)                                                                              \
    enum : uint {                                                                                                      \
        Id = F,                                                                                                        \
        P0 = kQuantFormats[F].plane0_bytes,                                                                            \
        P1 = kQuantFormats[F].plane1_bytes,                                                                            \
        MetaBytes = kQuantFormats[F].meta_bytes                                                                        \
    };                                                                                                                 \
    enum : ushort {                                                                                                    \
        MetaGroups = kQuantFormats[F].meta_groups,                                                                     \
        Zero = Z,                                                                                                      \
        Group = G                                                                                                      \
    };                                                                                                                 \
    static constexpr constant QuantKind Kind = K;                                                                      \
    static constexpr constant bool ScaleInChunk = InChunk

// Entries of a codebook format's pair table: one per index byte.
constant constexpr uint kQuantPairTableEntries = 256;
// Fills the threadgroup table of format F's value pairs, as half2 (staged tiles) or bfloat2 (register tiles), entry
// b = (F::value(b & 15), F::value(b >> 4)) for the index byte b of a pair, when F is a codebook format; called by all
// threads of the threadgroup. quant_pair_entries writes the entries alone and returns whether F has a table, for a
// threadgroup that fills several tables before one barrier.
template <class F, class T>
inline bool quant_pair_entries(threadgroup T* table, uint thread_index, uint threads) {
    if constexpr (F::Kind == QuantCodebook) {
        for (uint i = thread_index; i < kQuantPairTableEntries; i += threads) {
            table[i] = T(float2(F::value(i & 15), F::value(i >> 4)));
        }
    }
    return F::Kind == QuantCodebook;
}
template <class F, class T>
inline void quant_pair_table(threadgroup T* table, uint thread_index, uint threads) {
    if constexpr (F::Kind == QuantCodebook) {
        quant_pair_entries<F>(table, thread_index, threads);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// The pair words of a word of 4-bit codes: pair p's e0 at bits 4p, e1 at 16 + 4p.
inline uint4 quant_nibble_pairs(uint word) {
    return (uint4(word) >> uint4(0, 4, 8, 12)) & 0x000F000Fu;
}
inline uint2 quant_byte_pairs(uint v) {
    return uint2((v & 0xFFu) | (v & 0xFF00u) << 8, ((v >> 16) & 0xFFu) | ((v >> 8) & 0xFF0000u));
}
template <uint Bits>
struct AffineExpertPayload;
template <>
struct AffineExpertPayload<4> {
    struct Payload {
        uint4 a;
    };
    using Chunk = uint;
    static Payload load(device uchar* p, device uchar*) {
        return {*reinterpret_cast<device uint4*>(p)};
    }
    static Chunk chunk(Payload w, ushort c) {
        return w.a[c];
    }
    static Chunk loadChunk(device uchar* p, device uchar*, ushort c) {
        return reinterpret_cast<device uint*>(p)[c];
    }
    static uint4 codes(Chunk q) {
        return quant_nibble_pairs(q);
    }
};
template <>
struct AffineExpertPayload<6> {
    struct Payload {
        uint4 low;
        uint2 high;
    };
    using Chunk = uint2;
    static Payload load(device uchar* p0, device uchar* p1) {
        return {*reinterpret_cast<device uint4*>(p0), *reinterpret_cast<device uint2*>(p1)};
    }
    static Chunk chunk(Payload w, ushort c) {
        return {w.low[c], w.high[c / 2] >> (16 * (c % 2))};
    }
    static Chunk loadChunk(device uchar* p0, device uchar* p1, ushort c) {
        return {reinterpret_cast<device uint*>(p0)[c], reinterpret_cast<device ushort*>(p1)[c]};
    }
    static uint4 codes(Chunk q) {
        const uint pairs = (q.y & 0x3333u) | ((q.y & 0xccccu) << 14);
        return quant_nibble_pairs(q.x) | (((uint4(pairs) >> uint4(0, 4, 8, 12)) & 0x00030003u) << 4);
    }
};
template <>
struct AffineExpertPayload<8> {
    struct Payload {
        uint4 a, b;
    };
    using Chunk = uint2;
    static Payload load(device uchar* p, device uchar*) {
        const auto w = reinterpret_cast<device uint4*>(p);
        return {w[0], w[1]};
    }
    static Chunk chunk(Payload w, ushort c) {
        const uint4 h = c < 2 ? w.a : w.b;
        return (c & 1) ? h.zw : h.xy;
    }
    static Chunk loadChunk(device uchar* p, device uchar*, ushort c) {
        return reinterpret_cast<device uint2*>(p)[c];
    }
    static uint4 codes(Chunk q) {
        return uint4(quant_byte_pairs(q.x), quant_byte_pairs(q.y));
    }
};

template <uint Bits, uint Groups>
struct FmtAffine {
    using Planes = AffineExpertPayload<Bits>;
    using Payload = typename Planes::Payload;
    using Chunk = typename Planes::Chunk;
    static Payload load(device uchar* p0, device uchar* p1) {
        return Planes::load(p0, p1);
    }
    static Chunk chunk(Payload w, ushort c) {
        return Planes::chunk(w, c);
    }
    static Chunk loadChunk(device uchar* p0, device uchar* p1, ushort c) {
        return Planes::loadChunk(p0, p1, c);
    }
    static uint4 codes(Chunk q) {
        return Planes::codes(q);
    }
    QUANT_FORMAT(quant_affine_format_of(Bits, 32 * Groups), QuantLinear, 0, 32 * MetaGroups, false);
    using Meta = uint;
    static Meta loadMeta(device uchar* m) {
        return *reinterpret_cast<device uint*>(m);
    }
    static QuantCoef coef(Meta m, ushort) {
        return {float2(float(as_type<bfloat>(ushort(m)))), float2(float(as_type<bfloat>(ushort(m >> 16))))};
    }
};
#undef QUANT_FORMAT
using FmtAF4G64 = FmtAffine<4, 2>;
using FmtAF6G64 = FmtAffine<6, 2>;
using FmtAF8G64 = FmtAffine<8, 2>;
using FmtAF8G128 = FmtAffine<8, 4>;
template <class F>
struct QuantWideCodes {
    static constexpr constant bool value = false;
};
template <uint Groups>
struct QuantWideCodes<FmtAffine<8, Groups>> {
    static constexpr constant bool value = true;
};
struct ShortAffineExpertFormats {
    template <class Body>
    void operator()(uint format, Body body) const {
        if (format == GGUF_FMT_AF8G128) {
            body(FmtAF8G128());
        } else if (format == GGUF_FMT_AF8G64) {
            body(FmtAF8G64());
        } else {
            body(FmtAF4G64());
        }
    }
};
