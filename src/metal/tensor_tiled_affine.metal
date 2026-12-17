// Adapted from Splash runtime/metal/kernels/decode/linear_gguf_sgmatrix.metal.
// GGUF decode on Apple9's register simdgroup_matrix path. The 8x8x8 MMA runs
// on the FP32 pipe there, so the kernel keeps every other FP32 operation to
// the minimum a group scale needs, and does the rest on the integer pipe:
// - weights enter the MMA as exact bf16: 128 + code for linear codes with a
//   min, 160 + code - zero for seeded linear codes (one add), the code itself
//   (converted) for 8-bit linear codes, or the codebook, int8 or grid value;
// - one MMA chain per 32 inputs (per 16 for 16-input scales), closed by the
//   fp32 epilogue s * chain; a format with a min adds b * sum once per
//   coefficient group, the F::Group inputs one scale and min cover (16, 32,
//   or 64 to 256 where the groups of a meta unit share them, as MLX affine's
//   groups of 64 and 128 do), but at least once per 64-input span of the
//   table, with the last chain of either (b = m - 128 s, or b = m for 8-bit
//   codes; sum those inputs, from the span's sums of 32), so that it reads
//   the current span alone; with a zero point, that chain starts from
//   -160 * sum instead (the operand being 160 + code - zero), the table's
//   seed of 16 inputs for 16-input scales, and Q2_K's min per 16 inputs adds
//   b * seed with b = m / -160;
// - coefficients decoded once per simdgroup and coefficient group into
//   threadgroup memory;
// - L request lanes per threadgroup share the weight operands and coefficients;
//   each lane's chains and epilogue run as with L = 1, so its result does not
//   depend on the batch width.
// Weights: the GGUF image (QuantFormat.h), read by chunk: lane c of
// a fragment reads chunk c of each group. Activations: the Table16 table and
// row sums (kernels/common/gguf_sgmatrix.h).
#pragma clang fp reassociate(off)
#include "kernels/Gguf.h"
#include "kernels/gguf_column_tile.h"
#include "kernels/gguf_sgmatrix.h"
#include "kernels/gguf_tile.h"
#include "kernels/quant_formats.h"
#include "kernels/sgmatrix.h"
#include "kernels/split_reduce.h"

namespace gguf_sg {

template <class F>
struct Shape {
    enum : uint {
        Linear = F::Kind == QuantLinear,
        HasMin = Linear && F::Zero == 0, // Q4_K, Q5_K, Q4_1, Q5_1, Q2_K, MLX affine: s code + m
        // Linear codes past 127 (MLX affine 8-bit), which enter the MMA as the code itself: no bf16 128 + code holds
        // them
        Wide = QuantWideCodes<F>::value,
        // Linear codes whose chains start from -160 times the sum of their inputs, so that 160 + code - zero enters the
        // MMA: s (code - zero) with a zero point, once per coefficient group and span from the table's sums of 32 where
        // a scale covers 32 inputs or more (Q4_0, Q5_0, IQ1_S, PQ2_0, Q2_0) and per 16-input chain from the table's
        // seeds (Q6_K, Q3_K, IQ1_M); and Q2_K's min per 16 inputs
        Seeded = Linear && (!HasMin || F::Group == 16),
        // bf16 bits of the operand of code 0: 128, or 160 - zero when seeded
        Operand = 0x4300 + (Seeded ? kZeroPointOffset - 128 - F::Zero : 0),
        CG = F::Group == 16 ? 2 : 1,             // MMA chains per 32 inputs
        CPG = CG * F::Group / 32,                // chains per coefficient group
        MinChains = CPG < 2 * CG ? CPG : 2 * CG, // chains per term: the group's, at most a span's
        // Spans decoded per coefficient unit: every span of eight groups (one meta unit of eight, or two of four), or
        // half of them where a span's coefficients take twice Q4_K's storage (Q2_K's (s, b) per 16 inputs)
        UnitSpans = F::MetaGroups == 1 ? 1 : CG * (HasMin ? 2 : 1) <= 2 ? 4 : 2,
        J = 2 * UnitSpans * CG / CPG, // coefficients per column and unit
    };
    // Each coefficient reads its own group's meta unit (coefficient_source), so a unit of two or four groups (MLX
    // affine's 64 or 128 elements, PQ2_0's 128, Q2_0's 64) splits a coefficient unit of four spans: such a format takes
    // rows of whole 256 inputs here (quant_register_tensor).
    static_assert(F::MetaGroups == 8 || F::MetaGroups == 4 || F::MetaGroups == 2 || F::MetaGroups == 1,
                  "a meta unit is one, two, four or eight groups");
    static_assert(UnitSpans * GGUF_TABLE16_SPAN_INPUTS == quant_register_unit(F::Id),
                  "the host splits K in the coefficient units of quant_register_unit");
    static_assert(!Wide || (HasMin && !Seeded), "wide codes have a min per group");
    static_assert(F::Group == 16 || (F::Group % 32 == 0 && F::Group <= 32 * F::MetaGroups),
                  "a coefficient covers 16 inputs, or whole groups of one meta unit");
    static_assert(CPG >= 1 && 2 * UnitSpans * CG % CPG == 0, "a coefficient unit holds whole coefficient groups");
    // decode adds a min term with its last chain, or starts that chain from a zero point's, from the span's 32-input
    // sums of the term's chains: a chain covers one 32-input group, and a term's chains lie in one span, so it reads
    // no sum before the span.
    static_assert(!(HasMin && !Seeded) || CG == 1, "a min term's chains are 32-input groups");
    static_assert(2 * CG % MinChains == 0, "a min term's chains lie in one span");
};
template <class F>
using Coef = metal::conditional_t<Shape<F>::HasMin != 0, float2, float>;
// The coefficients of a threadgroup's simdgroups for one unit; the run-time-format kernels hold every format's in
// storage of the largest size.
template <class F>
constant constexpr uint kCoefs = GGUF_TILE_COLUMNS * Shape<F>::J;
static_assert(GGUF_REGISTER_COLUMNS == 2 * 8, "a simdgroup's columns are its two 8-column MMA fragments");

// The exact bf16 operand of pair f of a chunk.
template <class F>
inline bfloat2 operand(typename F::Chunk ch, uint f, threadgroup const bfloat2* lut) {
    typedef Shape<F> S;
    if constexpr (F::Kind == QuantLinear && S::Wide) {
        const uint pair = F::codes(ch)[f];
        return bfloat2(float2(pair & 0xFFFFu, pair >> 16)); // exact: bf16 holds every integer to 256
    } else if constexpr (F::Kind == QuantLinear) {
        return as_type<bfloat2>(F::codes(ch)[f] + S::Operand * 0x00010001u); // Operand in both halves
    } else if constexpr (F::Kind == QuantCodebook) {
        return lut[(F::indices(ch) >> (8 * f)) & 0xFFu];
    } else if constexpr (F::Kind == QuantInt8) {
        const uint2 v = F::values(ch);
        return bfloat2(float2(as_type<char2>(ushort((f < 2 ? v.x : v.y) >> (16 * (f & 1))))));
    } else if constexpr (F::Kind == QuantFloat16) { // the bf16 values themselves (quant_register_format)
        static_assert(is_same_v<typename F::Value, bfloat>, "the register tile takes bf16 values only");
        return as_type<bfloat2>(F::values(ch)[f]);
    } else {
        const uint2 g = F::grid(ch);
        const uchar4 m = as_type<uchar4>(f < 2 ? g.x : g.y);
        const uint s = F::signs(ch) >> (2 * f);
        const float2 v = float2(m[2 * (f & 1)], m[2 * (f & 1) + 1]);
        return bfloat2(select(v, -v, bool2(s & 1u, s & 2u)));
    }
}

// What coefficient j of a column in coefficient unit u is decoded from: its
// meta unit and, with ScaleInChunk, chunk 0 of its first group (which holds
// the scale).
template <class F>
struct CoefSource {
    typename F::Meta meta;
    typename F::Chunk chunk;
};
template <class F>
inline CoefSource<F> coefficient_source(device uchar* w0, device uchar* w1, device uchar* meta, uint plane_tile,
                                        uint groups, uint column, uint u, uint j) {
    typedef Shape<F> S;
    const uint g = u * 2 * S::UnitSpans + j * S::CPG / S::CG; // its first chain's 32-input group
    const uint units = groups / F::MetaGroups;
    CoefSource<F> src;
    src.meta =
        F::loadMeta(meta + ((ulong(plane_tile) * units + g / F::MetaGroups) * QUANT_TILE_ROWS + column) * F::MetaBytes);
    if constexpr (F::ScaleInChunk) {
        const ulong at = (ulong(plane_tile) * groups + g) * QUANT_TILE_ROWS + column;
        src.chunk = F::loadChunk(w0 + at * F::P0, w1 + at * F::P1, 0);
    }
    return src;
}
// Coefficient j of a column in coefficient unit u, that of its first chain c =
// j CPG: 32-input group c / CG of the unit, and of 16-input coefficients half
// h = c % CG. Formats with a min return (s, m - 128 s), (s, m) with wide
// codes, or with a seeded min (s, m / -160), whose product with the seed is m
// times the sum of the inputs.
template <class F>
inline Coef<F> coefficient(CoefSource<F> src, uint u, uint j) {
    typedef Shape<F> S;
    const uint g = u * 2 * S::UnitSpans + j * S::CPG / S::CG, h = j * S::CPG % S::CG;
    QuantCoef k;
    if constexpr (F::ScaleInChunk) {
        k = F::coef(src.meta, src.chunk);
    } else {
        k = F::coef(src.meta, ushort(g % F::MetaGroups));
    }
    const float s = h ? k.s.y : k.s.x, m = h ? k.m.y : k.m.x;
    if constexpr (S::HasMin && S::Seeded) {
        return float2(s, m * (-1.0f / kZeroPointOffset));
    } else if constexpr (S::HasMin && S::Wide) {
        return float2(s, m);
    } else if constexpr (S::HasMin) {
        return float2(s, fma(-128.0f, s, m));
    } else {
        return s;
    }
}

// One threadgroup: 4 simdgroups x GGUF_REGISTER_COLUMNS = GGUF_TILE_COLUMNS columns of one segment,
// L request lanes of eight rows, one K partition (tg.y) of `splits`, into a destination of type Out.
template <class F, uint L, GgufEpilogue Ep, class Out>
inline void
decode(device const bfloat* table, device const float* sums, device uchar* w0, device uchar* w1, device uchar* meta,
       device Out* out, device coherent(device) float* partials, device atomic_uint* counters, device const bfloat* aux,
       const GgufDecodeParams p, uint2 tg, uint tid, uint sg, uint lane, threadgroup const bfloat2* lut,
       threadgroup Coef<F>* coefs, threadgroup uint* arrival) {
    typedef Shape<F> S;
    typedef Coef<F> C;
    constexpr uint FG = 4 / S::CG; // fragments per chain
    const uint K = p.input_size, spans = K / GGUF_TABLE16_SPAN_INPUTS, groups = K / 32, splits = p.splits;
    const ulong tileSums = table16_sums_per_tile(K);
    const uint units = spans / S::UnitSpans;
    const uint u0 = tg.y * units / splits, u1 = (tg.y + 1) * units / splits;
    const sgmatrix::Lane l = sgmatrix::lane_map(lane);
    const uint fm = l.fm, fn = l.fn, c = fn / 2;
    const uint base = tg.x * GGUF_TILE_COLUMNS + sg * GGUF_REGISTER_COLUMNS, plane_tile = base / QUANT_TILE_ROWS,
               plane_row = base % QUANT_TILE_ROWS;
    constexpr uint NC = GGUF_REGISTER_COLUMNS;
    threadgroup C* cu = coefs + sg * NC * S::J;

    // Weight streams: lane c reads chunk c of each group; a span's two groups
    // of one column are a plane tile of payloads apart.
    const uint first = u0 * S::UnitSpans;
    device uchar *p0[2], *p1[2];
#pragma unroll
    for (uint nf = 0; nf < 2; ++nf) {
        const ulong at = (ulong(plane_tile) * groups + 2 * first) * QUANT_TILE_ROWS + plane_row + nf * 8 + fm;
        p0[nf] = w0 + at * F::P0;
        p1[nf] = w1 + at * F::P1;
    }
    typename F::Chunk cur[2][2], nxt[2][2];
    const auto load = [&](thread typename F::Chunk(&ch)[2][2]) __attribute__((always_inline)) {
#pragma unroll
        for (uint nf = 0; nf < 2; ++nf) {
            ch[nf][0] = F::loadChunk(p0[nf], p1[nf], c);
            ch[nf][1] = F::loadChunk(p0[nf] + QUANT_TILE_ROWS * F::P0, p1[nf] + QUANT_TILE_ROWS * F::P1, c);
        }
    };
    device const vec<bfloat, 8>* xt =
        reinterpret_cast<device const vec<bfloat, 8>*>(table + ulong(first) * GGUF_TABLE16_SPAN_VALUES);
    device const float* seeds = sums + ulong(first) * GGUF_TABLE16_SPAN_SEEDS;
    device const float* s32 = sums + table16_sums32_offset(K) + ulong(first) * GGUF_TABLE16_SPAN_SUMS;

    float2 acc[L][2];
#pragma unroll
    for (uint r = 0; r < L; ++r) {
        acc[r][0] = acc[r][1] = float2(0);
    }
    load(cur);
    for (uint u = u0; u < u1; ++u) {
        // This unit's coefficients for the simdgroup's NC columns, each decoded
        // once. Every source load is issued before the first decode waits for one,
        // which takes up to 8% off the zero-point formats of 16-input scales (16
        // coefficients per column and unit).
        constexpr uint I = (NC * S::J + 31) / 32;
        CoefSource<F> src[I];
#pragma unroll
        for (uint i = 0; i < I; ++i) {
            const uint e = lane + 32 * i;
            if (e < NC * S::J) {
                src[i] = coefficient_source<F>(w0, w1, meta, plane_tile, groups, plane_row + e % NC, u, e / NC);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
        for (uint i = 0; i < I; ++i) {
            const uint e = lane + 32 * i;
            if (e < NC * S::J) {
                cu[e] = coefficient<F>(src[i], u, e / NC);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
        for (uint us = 0; us < S::UnitSpans; ++us) {
            const bool more = us + 1 < S::UnitSpans || u + 1 < u1;
#pragma unroll
            for (uint nf = 0; nf < 2; ++nf) {
                p0[nf] += 2 * QUANT_TILE_ROWS * F::P0;
                p1[nf] += 2 * QUANT_TILE_ROWS * F::P1;
            }
            if (more) {
                load(nxt);
            }
#pragma unroll
            for (uint q = 0; q < 2; ++q) {
                bfloat2 a[2][4];
                C cs[S::CG][2];
#pragma unroll
                for (uint nf = 0; nf < 2; ++nf) {
#pragma unroll
                    for (uint f = 0; f < 4; ++f) {
                        a[nf][f] = operand<F>(cur[nf][q], f, lut);
                    }
#pragma unroll
                    for (uint h = 0; h < S::CG; ++h) {
                        cs[h][nf] = cu[((us * 2 + q) * S::CG + h) / S::CPG * NC + nf * 8 + fm];
                    }
                }
                // Whether this 32-input group of the table closes a term's inputs, a coefficient group or its span.
                const bool closes = ((us * 2 + q) * S::CG + S::CG) % S::MinChains == 0;
#pragma unroll
                for (uint r = 0; r < L; ++r) {
                    const vec<bfloat, 8> bq = xt[ulong(r) * K + (8 * q + fm) * 4 + c];
                    float2 sum = float2(0), seed[S::CG];
                    if ((S::HasMin || S::Seeded) && S::CG == 1 && closes) {
                        // The sum of the term's inputs: this 32-input sum and, closing a term of 64 inputs, the span's
                        // other.
                        sum = *(device const float2*)(s32 + ulong(r) * tileSums + q * 8 + fn);
#pragma unroll
                        for (uint t = 1; t < S::MinChains; ++t) {
                            const int earlier = int(q) - int(t); // an earlier 32-input group of the span
                            sum += *(device const float2*)(s32 + ulong(r) * tileSums + fn + earlier * 8);
                        }
                    }
#pragma unroll
                    for (uint h = 0; h < S::CG;
                         ++h) { // a 16-input chain's seed from the table, a term's once from its sum
                        seed[h] = !S::Seeded ? float2(0)
                                  : S::CG == 2
                                      ? *(device const float2*)(seeds + ulong(r) * tileSums + (2 * q + h) * 8 + fn)
                                      : -float(kZeroPointOffset) * sum;
                    }
#pragma unroll
                    for (uint h = 0; h < S::CG; ++h) {
#pragma unroll
                        for (uint nf = 0; nf < 2; ++nf) {
                            float2 dot = seed[h];
#pragma unroll
                            for (uint f = h * FG; f < (h + 1) * FG; ++f) {
                                sgmatrix::mma_acc<bfloat>(
                                    dot, a[nf][f], reinterpret_cast<thread const bfloat2*>(&bq)[f]);
                            }
                            if constexpr (S::HasMin) {
                                acc[r][nf] = fma(dot, cs[h][nf].x, acc[r][nf]);
                                if (S::Seeded || closes) {
                                    acc[r][nf] = fma(S::Seeded ? seed[h] : sum, cs[h][nf].y, acc[r][nf]);
                                }
                            } else {
                                acc[r][nf] = fma(dot, float(cs[h][nf]), acc[r][nf]);
                            }
                        }
                    }
                }
            }
            xt += GGUF_TABLE16_SPAN_VALUES / 8;
            seeds += GGUF_TABLE16_SPAN_SEEDS;
            s32 += GGUF_TABLE16_SPAN_SUMS;
            if (more) {
#pragma unroll
                for (uint nf = 0; nf < 2; ++nf) {
                    cur[nf][0] = nxt[nf][0], cur[nf][1] = nxt[nf][1];
                }
            }
        }
    }
    if (splits > 1) {
        // Partials [lane][split][8 rows][destination columns], one counter per
        // tile of destination columns: the segments of a projection never share them.
        const uint stride = p.out_stride;
        device atomic_uint* counter = counters + (p.out_offset + base) / GGUF_TILE_COLUMNS;
#pragma unroll
        for (uint r = 0; r < L; ++r)
#pragma unroll
            for (uint nf = 0; nf < 2; ++nf) {
                device coherent(device) float* slot =
                    partials + ((ulong(r) * splits + tg.y) * 8 + fn) * stride + p.out_offset + base + nf * 8 + fm;
                slot[0] = acc[r][nf].x;
                slot[stride] = acc[r][nf].y;
            }
        if (!split_arrive_last(counter, splits, tid, arrival)) {
            return;
        }
#pragma unroll
        for (uint r = 0; r < L; ++r)
#pragma unroll
            for (uint nf = 0; nf < 2; ++nf) {
                acc[r][nf] = split_sum(acc[r][nf], tg.y, splits, [&](uint s) {
                    device coherent(device) float* slot =
                        partials + ((ulong(r) * splits + s) * 8 + fn) * stride + p.out_offset + base + nf * 8 + fm;
                    return float2(slot[0], slot[stride]);
                });
            }
        split_release(counter, tid);
    }
#pragma unroll
    for (uint r = 0; r < L; ++r)
#pragma unroll
        for (uint nf = 0; nf < 2; ++nf) {
            const uint column = p.out_offset + base + nf * 8 + fm;
#pragma unroll
            for (uint i = 0; i < 2; ++i) {
                const ulong at = ulong(r * 8 + fn + i) * p.out_stride + column;
                out[at] = gguf_epilogue<Ep, Out>(acc[r][nf][i], aux, at);
            }
        }
}

} // namespace gguf_sg


// One Table16 tile. Padding rows are initialized even when the verification window is narrower.
kernel void
tensor_tiled_q8_table16(device const bfloat* input [[buffer(0)]], device bfloat* table [[buffer(1)]],
                        device float* sums [[buffer(2)]], constant uint2& p [[buffer(3)]],
                        uint2 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    const uint span = (group.x * 4 + sg) / 8, row = (group.x * 4 + sg) % 8;
    const uint k = span * 64 + 2 * lane;
    input += ulong(group.y) * 8 * p.x;
    table += ulong(group.y) * 8 * p.x;
    sums += ulong(group.y) * (ulong(p.x) / 16 * 8 + ulong(p.x) / 32 * 8);
    const bfloat2 pair = group.y * 8 + row < p.y ? bfloat2(input[row * p.x + k], input[row * p.x + k + 1]) : bfloat2(0);
    gguf_sg::Table16::write(table, sums, p.x, span, row, lane, pair.x, pair.y);
}

kernel void
tensor_tiled_table16_f32(device const float* input [[buffer(0)]], device bfloat* table [[buffer(1)]],
                         device float* sums [[buffer(2)]], constant uint2& p [[buffer(3)]],
                         uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    const uint span = (group * 4 + sg) / 8, row = (group * 4 + sg) % 8;
    const uint k = span * 64 + 2 * lane;
    const bfloat2 pair = row < p.y ? bfloat2(float2(input[row * p.x + k], input[row * p.x + k + 1])) : bfloat2(0);
    gguf_sg::Table16::write(table, sums, p.x, span, row, lane, pair.x, pair.y);
}

template <uint L>
kernel void
tensor_tiled_q8_register(device const bfloat* table [[buffer(0)]], device const float* sums [[buffer(1)]],
                         device uchar* codes [[buffer(2)]], device uchar* meta [[buffer(3)]],
                         device bfloat* output [[buffer(4)]], device coherent(device) float* partials [[buffer(5)]],
                         device atomic_uint* counters [[buffer(6)]], constant GgufDecodeParams& p [[buffer(7)]],
                         uint2 grid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup bfloat2 lut[1];
    threadgroup float2 coefs[gguf_sg::kCoefs<FmtAF8G64>];
    threadgroup uint arrival;
    gguf_sg::decode<FmtAF8G64, L, EpNone>(table,
                                          sums,
                                          codes,
                                          codes,
                                          meta,
                                          output,
                                          partials,
                                          counters,
                                          output,
                                          p,
                                          grid,
                                          tid,
                                          sg,
                                          lane,
                                          lut,
                                          coefs,
                                          &arrival);
}
#define TILED_Q8_REGISTER_SIGNATURE                                                                                    \
    (device const bfloat*,                                                                                             \
     device const float*,                                                                                              \
     device uchar*,                                                                                                    \
     device uchar*,                                                                                                    \
     device bfloat*,                                                                                                   \
     device coherent(device) float*,                                                                                   \
     device atomic_uint*,                                                                                              \
     constant GgufDecodeParams&,                                                                                       \
     uint2,                                                                                                            \
     uint,                                                                                                             \
     uint,                                                                                                             \
     uint)
template [[host_name("tensor_tiled_q8_register")]]
kernel void tensor_tiled_q8_register<1>
    TILED_Q8_REGISTER_SIGNATURE;
template [[host_name("tensor_tiled_q8_register_l2")]]
kernel void tensor_tiled_q8_register<2>
    TILED_Q8_REGISTER_SIGNATURE;
template [[host_name("tensor_tiled_q8_register_l3")]]
kernel void tensor_tiled_q8_register<3>
    TILED_Q8_REGISTER_SIGNATURE;
template [[host_name("tensor_tiled_q8_register_l4")]]
kernel void tensor_tiled_q8_register<4>
    TILED_Q8_REGISTER_SIGNATURE;
#undef TILED_Q8_REGISTER_SIGNATURE

#define TILED_Q4_REGISTER(NAME, EPILOGUE)                                                                              \
    kernel void NAME(device const bfloat* table [[buffer(0)]],                                                         \
                     device const float* sums [[buffer(1)]],                                                           \
                     device uchar* codes [[buffer(2)]],                                                                \
                     device uchar* meta [[buffer(3)]],                                                                 \
                     device bfloat* output [[buffer(4)]],                                                              \
                     device coherent(device) float* partials [[buffer(5)]],                                            \
                     device atomic_uint* counters [[buffer(6)]],                                                       \
                     device const bfloat* aux [[buffer(7)]],                                                           \
                     constant GgufDecodeParams& p [[buffer(8)]],                                                       \
                     uint2 grid [[threadgroup_position_in_grid]],                                                      \
                     uint tid [[thread_index_in_threadgroup]],                                                         \
                     uint sg [[simdgroup_index_in_threadgroup]],                                                       \
                     uint lane [[thread_index_in_simdgroup]]) {                                                        \
        threadgroup bfloat2 lut[1];                                                                                    \
        threadgroup float2 coefs[gguf_sg::kCoefs<FmtAF4G64>];                                                          \
        threadgroup uint arrival;                                                                                      \
        gguf_sg::decode<FmtAF4G64, 1, EPILOGUE>(table,                                                                 \
                                                sums,                                                                  \
                                                codes,                                                                 \
                                                codes,                                                                 \
                                                meta,                                                                  \
                                                output,                                                                \
                                                partials,                                                              \
                                                counters,                                                              \
                                                aux,                                                                   \
                                                p,                                                                     \
                                                grid,                                                                  \
                                                tid,                                                                   \
                                                sg,                                                                    \
                                                lane,                                                                  \
                                                lut,                                                                   \
                                                coefs,                                                                 \
                                                &arrival);                                                             \
    }
TILED_Q4_REGISTER(tensor_tiled_q4_register, EpNone)
TILED_Q4_REGISTER(tensor_tiled_q4_register_up, EpUpWithGate)
#undef TILED_Q4_REGISTER

// Splash column projection with one split-K counter per output tile and row panel.
template <class F, class Out, GgufEpilogue Ep, ushort Panel>
inline void tiled_column_project(device const bfloat* input, device uchar* codes, device uchar* high,
                                 device uchar* meta, device Out* output, device coherent(device) float* partials,
                                 device atomic_uint* counters, uint4 shape, uint output_stride, uint column_offset,
                                 uint3 group, uint sg, uint lane, threadgroup half2* table,
                                 threadgroup float (&parts)[GGUF_COLUMN_SPLITS][Panel][GGUF_COLUMN_COLUMNS]) {
    const uint columns = shape.y, stride = shape.z, splits = shape.w;
    const uint row_start = group.z * Panel;
    const uint rows = Panel == 3 ? 3u : min(uint(Panel), shape.x - row_start);
    const uint groups = columns / 32, column = group.x * GGUF_COLUMN_COLUMNS + lane;
    const uint begin = group.y * groups / splits, end = (group.y + 1) * groups / splits;
    const uint first = begin + sg * (end - begin) / GGUF_COLUMN_SPLITS;
    const uint last = begin + (sg + 1) * (end - begin) / GGUF_COLUMN_SPLITS;
    float sums[Panel];
    // Keep native FP16 weight rounding and the 32-term FP32 chain.
    // Full three- and eight-row panels decode each weight chunk once.
    // Pair independent rows for both fused and standalone projections. This
    // bounds live activations without changing the FP32 chain within a row.
    constexpr bool pair_rows = Panel == 8 && Ep == EpNone;
    column_dot_rows<F, Panel, Panel == 8 || Panel == 3, pair_rows>(
        [&](uint r) { return input + ulong(row_start + r) * columns; },
        Panel == 8 ? 8u : rows,
        columns,
        codes,
        high,
        meta,
        column,
        first,
        last,
        table,
        sums);
    if constexpr ((Panel == 8 || Panel == 3) && Ep == EpNone) {
        static_assert(Panel <= GGUF_COLUMN_SPLITS);
        // One SIMD group per output row, in the same order as the scalar reduction.
        if (splits == 1) {
            for (uint r = 0; r < Panel; ++r) {
                parts[sg][r][lane] = sums[r];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg >= Panel) {
                return;
            }
            float total = 0.f;
            for (uint s = 0; s < GGUF_COLUMN_SPLITS; ++s) {
                total += parts[s][sg][lane];
            }
            output[ulong(row_start + sg) * output_stride + column_offset + column] = Out(total);
            return;
        }
    }
    for (uint row = 0; row < rows; ++row) {
        parts[sg][row][lane] = sums[row];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg) {
        return;
    }
    const auto at = [&](uint split, uint row) {
        return (ulong(split) * shape.x + row_start + row) * stride + column_offset + column;
    };
    for (uint row = 0; row < rows; ++row) {
        float total = 0.f;
        for (uint s = 0; s < GGUF_COLUMN_SPLITS; ++s) {
            total += parts[s][row][lane];
        }
        sums[row] = total;
    }
    if (splits > 1) {
        for (uint row = 0; row < rows; ++row) {
            partials[at(group.y, row)] = sums[row];
        }
        device atomic_uint* tile_counter = counters + ulong(group.z) * (stride / GGUF_COLUMN_COLUMNS) +
                                           (column_offset / GGUF_COLUMN_COLUMNS) + group.x;
        if (!split_arrive_last_simdgroup(tile_counter, splits, lane)) {
            return;
        }
        for (uint row = 0; row < rows; ++row) {
            sums[row] = split_sum(sums[row], group.y, splits, [&](uint split) { return partials[at(split, row)]; });
        }
        split_release(tile_counter, lane);
    }
    for (uint row = 0; row < rows; ++row) {
        float value = sums[row];
        if constexpr (Ep == EpHyperLow) {
            value = tiled_silu(float(bfloat(value)) * 0.25f);
        }
        if constexpr (Ep != EpNone || is_same_v<Out, bfloat>) {
            value = float(bfloat(value));
        }
        output[ulong(row_start + row) * output_stride + column_offset + column] = Out(value);
    }
}


template <class F, class Out, GgufEpilogue Ep, ushort Panel>
kernel void tiled_column(device const bfloat* input [[buffer(0)]], device uchar* codes [[buffer(1)]],
                         device uchar* high [[buffer(2)]], device uchar* meta [[buffer(3)]],
                         device Out* output [[buffer(4)]], device coherent(device) float* partials [[buffer(5)]],
                         device atomic_uint* counters [[buffer(6)]], constant uint4& shape [[buffer(7)]],
                         constant uint& output_stride [[buffer(8)]], uint3 group [[threadgroup_position_in_grid]],
                         uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half2 table[1];
    threadgroup float parts[GGUF_COLUMN_SPLITS][Panel][GGUF_COLUMN_COLUMNS];
    tiled_column_project<F, Out, Ep, Panel>(
        input, codes, high, meta, output, partials, counters, shape, output_stride, 0, group, sg, lane, table, parts);
}

template <ushort Panel>
kernel void
tiled_column_fused(device const bfloat* input [[buffer(0)]], device uchar* c0 [[buffer(1)]],
                   device uchar* m0 [[buffer(2)]], device uchar* c1 [[buffer(3)]], device uchar* m1 [[buffer(4)]],
                   device uchar* c2 [[buffer(5)]], device uchar* m2 [[buffer(6)]], device bfloat* output [[buffer(7)]],
                   device coherent(device) float* partials [[buffer(8)]], device atomic_uint* counters [[buffer(9)]],
                   constant GgufColumnFusedParams& p [[buffer(10)]], uint3 group [[threadgroup_position_in_grid]],
                   uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half2 table[1];
    threadgroup float parts[GGUF_COLUMN_SPLITS][Panel][GGUF_COLUMN_COLUMNS];
    const uint first = p.cols[0] / GGUF_COLUMN_COLUMNS;
    const uint second = first + p.cols[1] / GGUF_COLUMN_COLUMNS;
    const uint segment = group.x < first ? 0 : group.x < second ? 1 : 2;
    device uchar* codes = segment == 0 ? c0 : segment == 1 ? c1 : c2;
    device uchar* meta = segment == 0 ? m0 : segment == 1 ? m1 : m2;
    group.x -= segment == 0 ? 0 : segment == 1 ? first : second;
    tiled_column_project<FmtAF8G64, bfloat, EpNone, Panel>(input,
                                                           codes,
                                                           codes,
                                                           meta,
                                                           output,
                                                           partials,
                                                           counters,
                                                           uint4(p.rows, p.input_size, p.out_stride, p.splits),
                                                           p.out_stride,
                                                           p.offset[segment],
                                                           group,
                                                           sg,
                                                           lane,
                                                           table,
                                                           parts);
}

#define FUSED_COLUMN(Name, Panel)                                                                                      \
    template [[host_name(#Name)]]                                                                                      \
    kernel void tiled_column_fused<Panel>(device const bfloat*,                                                        \
                                          device uchar*,                                                               \
                                          device uchar*,                                                               \
                                          device uchar*,                                                               \
                                          device uchar*,                                                               \
                                          device uchar*,                                                               \
                                          device uchar*,                                                               \
                                          device bfloat*,                                                              \
                                          device coherent(device) float*,                                              \
                                          device atomic_uint*,                                                         \
                                          constant GgufColumnFusedParams&,                                             \
                                          uint3,                                                                       \
                                          uint,                                                                        \
                                          uint);
FUSED_COLUMN(tensor_tiled_q8_column_fused, GGUF_COLUMN_ROWS)
FUSED_COLUMN(tensor_tiled_q8_column_fused_wide, GGUF_WIDE_COLUMN_ROWS)
FUSED_COLUMN(tensor_tiled_q8_column_fused_r8, 8)
#undef FUSED_COLUMN

#define TILED_COLUMN(Name, F, Out, Ep, Panel)                                                                          \
    template [[host_name(#Name)]]                                                                                      \
    kernel void tiled_column<F, Out, Ep, Panel>(device const bfloat*,                                                  \
                                                device uchar*,                                                         \
                                                device uchar*,                                                         \
                                                device uchar*,                                                         \
                                                device Out*,                                                           \
                                                device coherent(device) float*,                                        \
                                                device atomic_uint*,                                                   \
                                                constant uint4&,                                                       \
                                                constant uint&,                                                        \
                                                uint3,                                                                 \
                                                uint,                                                                  \
                                                uint);
TILED_COLUMN(tensor_tiled_q8_column_bf16, FmtAF8G64, bfloat, EpNone, GGUF_COLUMN_ROWS)
TILED_COLUMN(tensor_tiled_q8_column_low, FmtAF8G64, bfloat, EpHyperLow, GGUF_COLUMN_ROWS)
TILED_COLUMN(tensor_tiled_q8_column_logits, FmtAF8G64, float, EpNone, GGUF_COLUMN_ROWS)
TILED_COLUMN(tensor_tiled_q6_column_logits, FmtAF6G64, float, EpNone, GGUF_COLUMN_ROWS)
TILED_COLUMN(tensor_tiled_q8_column_bf16_wide, FmtAF8G64, bfloat, EpNone, GGUF_WIDE_COLUMN_ROWS)
TILED_COLUMN(tensor_tiled_q8_column_low_wide, FmtAF8G64, bfloat, EpHyperLow, GGUF_WIDE_COLUMN_ROWS)
TILED_COLUMN(tensor_tiled_q8_column_logits_wide, FmtAF8G64, float, EpNone, GGUF_WIDE_COLUMN_ROWS)
TILED_COLUMN(tensor_tiled_q6_column_logits_wide, FmtAF6G64, float, EpNone, GGUF_WIDE_COLUMN_ROWS)
TILED_COLUMN(tensor_tiled_q8_column_bf16_r8, FmtAF8G64, bfloat, EpNone, 8)
TILED_COLUMN(tensor_tiled_q8_column_bf16_r3, FmtAF8G64, bfloat, EpNone, 3)
TILED_COLUMN(tensor_tiled_q8_column_low_r8, FmtAF8G64, bfloat, EpHyperLow, 8)
TILED_COLUMN(tensor_tiled_q8_column_low_r3, FmtAF8G64, bfloat, EpHyperLow, 3)
TILED_COLUMN(tensor_tiled_q8_column_logits_r8, FmtAF8G64, float, EpNone, 8)
TILED_COLUMN(tensor_tiled_q8_column_logits_r3, FmtAF8G64, float, EpNone, 3)
TILED_COLUMN(tensor_tiled_q6_column_logits_r8, FmtAF6G64, float, EpNone, 8)
TILED_COLUMN(tensor_tiled_q6_column_logits_r3, FmtAF6G64, float, EpNone, 3)
#undef TILED_COLUMN

// HyperMix column epilogue. Keep each stream's gate in the threadgroup.
template <class Out, ushort Panel, uint Width>
kernel void tiled_column_hc_mix(device const bfloat* input [[buffer(0)]], device uchar* codes [[buffer(1)]],
                                device uchar* meta [[buffer(2)]], device const bfloat* normalized [[buffer(3)]],
                                device Out* output [[buffer(4)]], constant uint3& p [[buffer(5)]],
                                uint2 tile [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    const uint first = tile.y * Panel;
    // Rank-256 batches of three or eight use one or two complete panels.
    // Each SIMD group owns a single 32-element dot across the panel.
    constexpr bool full = Panel == 4 || Panel == 3;
    // Specialize the rank as well as the split range so weight-plane
    // strides and activation row offsets are constants in the full panel.
    const uint k = full ? 32u * GGUF_COLUMN_SPLITS : p.x;
    const uint width = Width ? Width : p.y, rows = full ? uint(Panel) : min(p.z - first, uint(Panel));
    const uint groups = k / 32;
    input += ulong(first) * k;
    normalized += ulong(first) * width * 4;
    output += ulong(first) * width;
    const uint out_col = tile.x * GGUF_COLUMN_COLUMNS + lane;
    const uint begin = full ? sg : sg * groups / GGUF_COLUMN_SPLITS;
    const uint end = full ? sg + 1 : (sg + 1) * groups / GGUF_COLUMN_SPLITS;
    threadgroup half2 table[1];
    // Give each stream its own partials so all four projections need only
    // one barrier. Keep split and stream accumulation in ascending order.
    threadgroup float partial[4][GGUF_COLUMN_SPLITS][Panel][GGUF_COLUMN_COLUMNS];
    for (uint stream = 0; stream < 4; ++stream) {
        const uint column = stream * width + out_col;
        float sums[Panel];
        column_dot<FmtAF8G64, Panel>(input, rows, k, codes, codes, meta, column, begin, end, table, sums);
        for (uint r = 0; r < rows; ++r) {
            partial[stream][sg][r][lane] = sums[r];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg >= rows) {
        return;
    }
    float mixed = 0.f;
    for (uint stream = 0; stream < 4; ++stream) {
        float total = 0.f;
        for (uint split = 0; split < GGUF_COLUMN_SPLITS; ++split) {
            total += partial[stream][split][sg][lane];
        }
        const ulong at = (ulong(sg) * 4 + stream) * width + out_col;
        mixed = hyper_mix_accum(mixed, float(normalized[at]), float(bfloat(total)));
    }
    output[ulong(sg) * width + out_col] = Out(bfloat(mixed * 0.25f));
}

#define TILED_COLUMN_HC(Name, Out, Rows, Width)                                                                        \
    template [[host_name(#Name)]]                                                                                      \
    kernel void tiled_column_hc_mix<Out, Rows, Width>(device const bfloat*,                                            \
                                                      device uchar*,                                                   \
                                                      device uchar*,                                                   \
                                                      device const bfloat*,                                            \
                                                      device Out*,                                                     \
                                                      constant uint3&,                                                 \
                                                      uint2,                                                           \
                                                      uint,                                                            \
                                                      uint);
TILED_COLUMN_HC(tensor_tiled_hc_column_mix, float, GGUF_COLUMN_ROWS, 0)
TILED_COLUMN_HC(tensor_tiled_hc_column_mix_bf16, bfloat, GGUF_COLUMN_ROWS, 0)
TILED_COLUMN_HC(tensor_tiled_hc_column_mix_r8, float, 4, 0)
TILED_COLUMN_HC(tensor_tiled_hc_column_mix_bf16_r8, bfloat, 4, 0)
TILED_COLUMN_HC(tensor_tiled_hc_column_mix_r8_w2048, float, 4, 2048)
TILED_COLUMN_HC(tensor_tiled_hc_column_mix_r3_w2048, float, 3, 2048)
TILED_COLUMN_HC(tensor_tiled_hc_column_mix_bf16_r8_w2048, bfloat, 4, 2048)
TILED_COLUMN_HC(tensor_tiled_hc_column_mix_bf16_r3_w2048, bfloat, 3, 2048)
#undef TILED_COLUMN_HC

template <class F>
kernel void tiled_register_logits(device const bfloat* table [[buffer(0)]], device const float* sums [[buffer(1)]],
                                  device uchar* low [[buffer(2)]], device uchar* high [[buffer(3)]],
                                  device uchar* meta [[buffer(4)]], device float* output [[buffer(5)]],
                                  constant GgufDecodeParams& p [[buffer(6)]],
                                  uint2 grid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup bfloat2 lut[1];
    threadgroup float2 coefs[gguf_sg::kCoefs<F>];
    threadgroup uint arrival;
    gguf_sg::decode<F, 1, EpNone>(
        table, sums, low, high, meta, output, nullptr, nullptr, table, p, grid, tid, sg, lane, lut, coefs, &arrival);
}
// Both vocabulary formats write the same FP32 logits layout.
#define TILED_REGISTER_LOGITS_SIGNATURE                                                                                \
    (device const bfloat*,                                                                                             \
     device const float*,                                                                                              \
     device uchar*,                                                                                                    \
     device uchar*,                                                                                                    \
     device uchar*,                                                                                                    \
     device float*,                                                                                                    \
     constant GgufDecodeParams&,                                                                                       \
     uint2,                                                                                                            \
     uint,                                                                                                             \
     uint,                                                                                                             \
     uint)
template [[host_name("tensor_tiled_q6_register_logits")]]
kernel void tiled_register_logits<FmtAF6G64>
    TILED_REGISTER_LOGITS_SIGNATURE;
template [[host_name("tensor_tiled_q8_register_logits")]]
kernel void tiled_register_logits<FmtAF8G64>
    TILED_REGISTER_LOGITS_SIGNATURE;
#undef TILED_REGISTER_LOGITS_SIGNATURE

kernel void tensor_tiled_repack_q6(device const uchar* codes [[buffer(0)]], device const uchar* scales [[buffer(1)]],
                                   device const uchar* biases [[buffer(2)]], device uint* low [[buffer(3)]],
                                   device ushort* high [[buffer(4)]], device uint* metadata [[buffer(5)]],
                                   constant uint2& p [[buffer(6)]], uint i [[thread_position_in_grid]]) {
    const uint groups = p.y / 32;
    const uint row = i / groups, group = i % groups;
    if (row >= p.x) {
        return;
    }
    const ulong at = quant_tile_index(row, group, groups) * 4;
    const auto source = codes + ulong(i) * 24;
    uint lows[4] = {}, highs[4] = {};
    for (uint e = 0; e < 32; ++e) {
        const uint bit = e * 6, shift = bit % 8;
        const uint word = uint(source[bit / 8]) | (shift > 2 ? uint(source[bit / 8 + 1]) << 8 : 0u);
        const uint code = (word >> shift) & 63u, slot = quant_slot(e);
        lows[slot / 8] |= (code & 15u) << ((slot % 8 / 2 + 4 * (slot % 2)) * 4);
        highs[slot / 8] |= (code >> 4) << ((slot % 8) * 2);
    }
    for (uint c = 0; c < 4; ++c) {
        low[at + c] = lows[c];
        high[at + c] = ushort(highs[c]);
    }
    if (group % 2 == 0) {
        const ulong j = ulong(i);
        metadata[quant_tile_index(row, group / 2, groups / 2)] =
            uint(scales[j]) | (uint(scales[j + 1]) << 8) | (uint(biases[j]) << 16) | (uint(biases[j + 1]) << 24);
    }
}

// One native tile grid over three Q8 G64 matrices. The projections share input table, split-K geometry and destination.
template <uint L>
kernel void
tensor_tiled_q8_register_fused(device const bfloat* table [[buffer(0)]], device const float* sums [[buffer(1)]],
                               device uchar* q0 [[buffer(2)]], device uchar* m0 [[buffer(3)]],
                               device uchar* q1 [[buffer(4)]], device uchar* m1 [[buffer(5)]],
                               device uchar* q2 [[buffer(6)]], device uchar* m2 [[buffer(7)]],
                               device bfloat* output [[buffer(8)]],
                               device coherent(device) float* partials [[buffer(9)]],
                               device atomic_uint* counters [[buffer(10)]],
                               constant GgufDecodeFusedParams& p [[buffer(11)]],
                               uint2 grid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup bfloat2 lut[1];
    threadgroup float2 coefs[gguf_sg::kCoefs<FmtAF8G64>];
    threadgroup uint arrival;
    const uint t0 = p.cols[0] / GGUF_TILE_COLUMNS, t1 = t0 + p.cols[1] / GGUF_TILE_COLUMNS;
    const uint s = grid.x < t0 ? 0 : grid.x < t1 ? 1 : 2;
    device uchar* codes = s == 0 ? q0 : s == 1 ? q1 : q2;
    device uchar* meta = s == 0 ? m0 : s == 1 ? m1 : m2;
    const GgufDecodeParams q{p.input_size, p.splits, p.out_stride, p.offset[s], 0};
    const uint2 local(grid.x - (s == 0 ? 0 : s == 1 ? t0 : t1), grid.y);
    gguf_sg::decode<FmtAF8G64, L, EpNone>(table,
                                          sums,
                                          codes,
                                          codes,
                                          meta,
                                          output,
                                          partials,
                                          counters,
                                          output,
                                          q,
                                          local,
                                          tid,
                                          sg,
                                          lane,
                                          lut,
                                          coefs,
                                          &arrival);
}
#define TILED_Q8_FUSED_SIGNATURE                                                                                       \
    (device const bfloat*,                                                                                             \
     device const float*,                                                                                              \
     device uchar*,                                                                                                    \
     device uchar*,                                                                                                    \
     device uchar*,                                                                                                    \
     device uchar*,                                                                                                    \
     device uchar*,                                                                                                    \
     device uchar*,                                                                                                    \
     device bfloat*,                                                                                                   \
     device coherent(device) float*,                                                                                   \
     device atomic_uint*,                                                                                              \
     constant GgufDecodeFusedParams&,                                                                                  \
     uint2,                                                                                                            \
     uint,                                                                                                             \
     uint,                                                                                                             \
     uint)
template [[host_name("tensor_tiled_q8_register_fused")]]
kernel void tensor_tiled_q8_register_fused<1>
    TILED_Q8_FUSED_SIGNATURE;
template [[host_name("tensor_tiled_q8_register_fused_l2")]]
kernel void tensor_tiled_q8_register_fused<2>
    TILED_Q8_FUSED_SIGNATURE;
template [[host_name("tensor_tiled_q8_register_fused_l3")]]
kernel void tensor_tiled_q8_register_fused<3>
    TILED_Q8_FUSED_SIGNATURE;
template [[host_name("tensor_tiled_q8_register_fused_l4")]]
kernel void tensor_tiled_q8_register_fused<4>
    TILED_Q8_FUSED_SIGNATURE;
#undef TILED_Q8_FUSED_SIGNATURE

kernel void tensor_tiled_q8_unpack_gdn(device const bfloat* input [[buffer(0)]], device float* qkv [[buffer(1)]],
                                       device float* z [[buffer(2)]], device float* alpha [[buffer(3)]],
                                       device float* beta [[buffer(4)]], constant uint4& p [[buffer(5)]],
                                       uint2 gid [[thread_position_in_grid]]) {
    const uint col = gid.x;
    const uint row = gid.y;
    const uint first_beta = p.x + p.y, first_alpha = first_beta + p.z;
    if (col >= first_alpha + p.z) {
        return;
    }
    const float value = float(input[ulong(row) * p.w + col]);
    if (col < p.x) {
        qkv[ulong(row) * p.x + col] = value;
    } else if (col < first_beta) {
        z[ulong(row) * p.y + col - p.x] = value;
    } else if (col < first_alpha) {
        beta[ulong(row) * p.z + col - first_beta] = value;
    } else {
        alpha[ulong(row) * p.z + col - first_alpha] = value;
    }
}

// The HC epilogues below preserve Splash's default fast-math addition and contraction.
#pragma clang fp reassociate(on)
constant constexpr uint kRowThreads = 256;
constant constexpr uint kSimdgroups = kRowThreads / 32;

inline void hyper_table16_write(device bfloat* table, device float* sums, uint width, uint span, uint row, uint lane,
                                bfloat a, bfloat b) {
    table += ulong(row / 8) * width * 8;
    sums += ulong(row / 8) * (ulong(width) / 16 * 8 + ulong(width) / 32 * 8);
    gguf_sg::Table16::write(table, sums, width, span, row % 8, lane, a, b);
}

kernel void
tensor_tiled_hc_low_table16(device const bfloat* low [[buffer(0)]], device bfloat* table [[buffer(1)]],
                            device float* sums [[buffer(2)]], constant HyperConnectionParams& p [[buffer(3)]],
                            uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]]) {
    const bool live = row < p.rows;
    device const bfloat* x = low + ulong(row) * p.rank;
    for (uint g = sg; g < p.rank / 64; g += kSimdgroups) {
        const uint k = g * 64 + 2 * lane;
        hyper_table16_write(table,
                            sums,
                            p.rank,
                            g,
                            row,
                            lane,
                            live ? bfloat(tiled_silu(float(x[k]) / p.streams)) : bfloat(0),
                            live ? bfloat(tiled_silu(float(x[k + 1]) / p.streams)) : bfloat(0));
    }
}

kernel void tensor_tiled_hc_low_plain(device bfloat* low [[buffer(0)]], constant uint& count [[buffer(1)]],
                                      uint index [[thread_position_in_grid]]) {
    if (index < count) {
        low[index] = bfloat(tiled_silu(float(low[index]) / 4.f));
    }
}

// The block's input: the mean over the streams of the normalized streams
// gated by sigmoid of the mix's up projection.
template <class Out>
kernel void
tensor_tiled_hc_mix(device const bfloat* normalized [[buffer(0)]], device const bfloat* gate [[buffer(1)]],
                    device Out* mixed [[buffer(2)]], constant HyperConnectionParams& p [[buffer(3)]],
                    uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint row = group.x, d = group.y * kRowThreads + tid;
    if (row >= p.rows || d >= p.hidden) {
        return;
    }
    const ulong base = ulong(row) * p.streams * p.hidden + d;
    float sum = 0.0f;
    for (uint s = 0; s < p.streams; ++s) {
        sum += float(normalized[base + s * p.hidden]) * tiled_sigmoid(float(gate[base + s * p.hidden]));
    }
    mixed[ulong(row) * p.hidden + d] = Out(bfloat(sum / p.streams));
}

#define TILED_HC_MIX_SIGNATURE(Out)                                                                                    \
    (device const bfloat*, device const bfloat*, device Out*, constant HyperConnectionParams&, uint2, uint)
template [[host_name("tensor_tiled_hc_mix")]]
kernel void tensor_tiled_hc_mix<float> TILED_HC_MIX_SIGNATURE(float);
template [[host_name("tensor_tiled_hc_mix_bf16")]]
kernel void tensor_tiled_hc_mix<bfloat>
    TILED_HC_MIX_SIGNATURE(bfloat);
#undef TILED_HC_MIX_SIGNATURE

// The mix with the next projection's table (a decode step's rows, hidden a
// multiple of the threadgroup): the threadgroup's 256 values are four
// 64-value spans, which its first four simdgroups write.
kernel void
tensor_tiled_hc_mix_table16(device const bfloat* normalized [[buffer(0)]], device const bfloat* gate [[buffer(1)]],
                            device float* mixed [[buffer(2)]], device bfloat* table [[buffer(3)]],
                            device float* sums [[buffer(4)]], constant HyperConnectionParams& p [[buffer(5)]],
                            uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup bfloat values[kRowThreads];
    const uint row = group.x, d = group.y * kRowThreads + tid;
    const bool live = row < p.rows;
    const ulong base = ulong(row) * p.streams * p.hidden + d;
    float sum = 0.0f;
    if (live) {
        for (uint s = 0; s < p.streams; ++s) {
            sum += float(normalized[base + s * p.hidden]) * tiled_sigmoid(float(gate[base + s * p.hidden]));
        }
    }
    const bfloat value = bfloat(sum / p.streams);
    if (live) {
        mixed[ulong(row) * p.hidden + d] = float(value);
    }
    values[tid] = value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg >= kRowThreads / 64) {
        return;
    }
    const uint k = sg * 64 + 2 * lane;
    hyper_table16_write(table, sums, p.hidden, group.y * (kRowThreads / 64) + sg, row, lane, values[k], values[k + 1]);
}

// Repack the original Q8/G64 codes and BF16 coefficients into Splash's 64-output planes.
kernel void
tensor_repack_tiled_q8_planes(device const uchar* codes [[buffer(0)]], device const uchar* scales [[buffer(1)]],
                              device const uchar* biases [[buffer(2)]], device uchar* packed [[buffer(3)]],
                              constant uint2& p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    const uint groups = p.y / 32;
    if (i >= p.x * groups) {
        return;
    }
    const uint row = i / groups, g = i % groups;
    auto dst = packed + quant_tile_index(row, g, groups) * 32;
    for (uint k = 0; k < 32; ++k) {
        dst[quant_slot(k)] = codes[ulong(i) * 32 + k];
    }
    if ((g & 1u) == 0) {
        const uint blocks = groups / 2, block = g / 2;
        const ulong j = 2 * (ulong(row) * blocks + block);
        const uint meta =
            uint(scales[j]) | (uint(scales[j + 1]) << 8) | (uint(biases[j]) << 16) | (uint(biases[j + 1]) << 24);
        auto destination = reinterpret_cast<device uint*>(packed + ulong(p.x) * p.y);
        destination[quant_tile_index(row, block, blocks)] = meta;
    }
}

// The AF8 G64 specialization of Splash's shared/gguf_float.metal.
// Each native 68-byte block holds BF16 scale/bias and 64 unchanged Q8 codes.
namespace tiled_float_q8 {
constant constexpr uint Fragments = 4, Rows = 8 * Fragments, Splits = 8, Step = 64;

struct Run {
    uint2 codes;
    uint coefficients;
    float operator[](uint i) const {
        const float code = float((codes[i / 4] >> (8 * (i % 4))) & 255u);
        return fma(
            code, float(as_type<bfloat>(ushort(coefficients))), float(as_type<bfloat>(ushort(coefficients >> 16))));
    }
};

inline Run load(device const uint* weights, uint step, uint lane) {
    const auto block = weights + ulong(step) * 17;
    return {uint2(block[1 + lane * 2], block[2 + lane * 2]), block[0]};
}

struct Activations {
    uint4 pairs;
    float operator[](uint i) const {
        return float(as_type<bfloat2>(pairs[i / 2])[i % 2]);
    }
};
} // namespace tiled_float_q8

kernel void
tensor_tiled_float_af8g64_f32(device const bfloat* input [[buffer(0)]], device const uint* weights0 [[buffer(1)]],
                              device float* output0 [[buffer(2)]], device const uint* weights1 [[buffer(3)]],
                              device float* output1 [[buffer(4)]], constant GgufFloatParams& p [[buffer(5)]],
                              uint2 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    using namespace tiled_float_q8;
    const auto l = sgmatrix::lane_map(lane);
    const uint left = p.output_size[0] / 8, segment = uint(group.x >= left);
    const uint column = (segment ? group.x - left : group.x) * 8 + l.fn;
    const uint row0 = group.y * Rows, live = min(Rows, p.rows - row0);
    const uint steps = p.input_size / Step, first = sg * steps / Splits, last = (sg + 1) * steps / Splits;
    const ulong row_words = ulong(steps) * 17;
    const auto w0 = (segment ? weights1 : weights0) + ulong(column) * row_words;
    const auto w1 = w0 + row_words;
    threadgroup float2 parts[Splits * Fragments * 32];
    float2 acc[Fragments][2];
#pragma unroll
    for (uint f = 0; f < Fragments; ++f) {
        acc[f][0] = acc[f][1] = float2(0.f);
    }
    Run next[2] = {load(w0, first, l.fm), load(w1, first, l.fm)};
    for (uint step = first; step < last; ++step) {
        const auto x0 = next[0], x1 = next[1];
        const float b0[8] = {x0[0], x0[1], x0[2], x0[3], x0[4], x0[5], x0[6], x0[7]};
        const float b1[8] = {x1[0], x1[1], x1[2], x1[3], x1[4], x1[5], x1[6], x1[7]};
        if (step + 1 < last) {
            next[0] = load(w0, step + 1, l.fm);
            next[1] = load(w1, step + 1, l.fm);
        }
#pragma unroll
        for (uint f = 0; f < Fragments; ++f) {
            if (f * 8 >= live) {
                continue;
            }
            const uint row = f * 8 + l.fm;
            const auto x =
                reinterpret_cast<device const uint4*>(input + ulong(row0 + row) * p.input_size) + step * 8 + l.fn;
            const Activations a0{row < live ? x[0] : uint4(0)}, a1{row < live ? x[1] : uint4(0)};
#pragma unroll
            for (uint j = 0; j < 8; ++j) {
                sgmatrix::mma_acc<float>(acc[f][j % 2], float2(a0[j], a1[j]), float2(b0[j], b1[j]));
            }
        }
    }
#pragma unroll
    for (uint f = 0; f < Fragments; ++f) {
        parts[(sg * Fragments + f) * 32 + lane] = acc[f][0] + acc[f][1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint row = sg * 8 + l.fm;
    if (sg >= Fragments || row >= live) {
        return;
    }
    float2 total = float2(0.f);
    for (uint s = 0; s < Splits; ++s) {
        total += parts[(s * Fragments + sg) * 32 + lane];
    }
    auto out =
        (segment ? output1 : output0) + ulong(row0 + row) * p.out_stride[segment] + p.out_offset[segment] + column;
    out[0] = total.x;
    out[1] = total.y;
}

// The Qwen4 short BF16 attention path adapts the sparse paged tile and
// Table16 epilogue from Splash. The graph binds a logical page map and a
// separate speculative tail; only the accepted prefix reaches the live KV.
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#include "kernels/draft_attention.h"

// Splash block_indexer.metal score geometry, with contiguous keys and one
// sequence. The final tile scores the blocks completed by any branch.
template <bool Prefill>
kernel void tiled_index_scores(const device bfloat* queries [[buffer(0)]], const device bfloat* index [[buffer(1)]],
                               const device uint& first [[buffer(2)]], const device uint4* tree [[buffer(3)]],
                               const device bfloat* branch_keys [[buffer(4)]], device float* scores [[buffer(5)]],
                               constant uint3& p [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    constexpr ushort Rows = 8, Heads = 4, Blocks = 32, Dim = 128, M = Rows * Heads;
    constexpr uint Chunks = Dim * sizeof(bfloat) / sizeof(uint4);
    const bool branched = p.z != 0;
    const uint row0 = group.y * Rows;
    const uint rows = min(uint(Rows), p.y - row0);
    const uint count = (first + (Prefill ? row0 + rows : branched ? p.y : 1u)) / 4;
    if (count <= 512) {
        return;
    }
    const uint block0 = group.x * Blocks, history = branched ? first / 4 : count;
    const bool own = branched && group.x == (p.x + Blocks - 1) / Blocks;
    if (!own && block0 >= history) {
        return;
    }

    alignas(16) threadgroup bfloat query[M * Dim];
    union Tile {
        alignas(16) bfloat keys[Blocks * Dim];
        alignas(16) float products[M * Blocks];
    };
    threadgroup Tile tile;
    for (uint chunk = tid; chunk < M * Chunks; chunk += 256) {
        reinterpret_cast<threadgroup uint4*>(query)[chunk] =
            chunk < rows * Heads * Chunks
                ? reinterpret_cast<const device uint4*>(queries)[row0 * Heads * Chunks + chunk]
                : uint4(0);
    }
    for (uint chunk = tid; chunk < Blocks * Chunks; chunk += 256) {
        const uint col = chunk / Chunks;
        auto source = index;
        uint block = block0 + col;
        bool live = block < history;
        if (own) {
            source = branch_keys;
            block = col;
            live = col < p.y && (first + tree[col].z) % 4 == 3;
        }
        reinterpret_cast<threadgroup uint4*>(tile.keys)[chunk] =
            live ? reinterpret_cast<const device uint4*>(source)[block * Chunks + chunk % Chunks] : uint4(0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto qt = tensor(query, dextents<int, 2>{Dim, M}, array<int, 2>{1, Dim});
    auto kt = tensor(tile.keys, dextents<int, 2>{Dim, Blocks}, array<int, 2>{1, Dim});
    auto pt = tensor(tile.products, dextents<int, 2>{Blocks, M}, array<int, 2>{1, Blocks});
    auto q = qt.template slice<Dim, M>(0, 0);
    auto k = kt.template slice<Dim, Blocks>(0, 0);
    constexpr auto descriptor =
        matmul2d_descriptor(M, Blocks, Dim, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<descriptor, execution_simdgroups<8>> product;
    auto dots = product.get_destination_cooperative_tensor<decltype(q), decltype(k), float>();
    product.run(q, k, dots);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    dots.store(pt.template slice<Blocks, M>(0, 0));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const auto score = [&](uint row, uint column) {
        float value = 0.f;
        for (uint h = 0; h < Heads; ++h) {
            value += max(tile.products[(row * Heads + h) * Blocks + column], 0.f);
        }
        return value / sqrt(float(Dim));
    };
    if (own) {
        if (tid >= rows) {
            return;
        }
        for (uint ancestors = tree[row0 + tid].x; ancestors; ancestors &= ancestors - 1) {
            const uint slot = ctz(ancestors), pos = first + tree[slot].z;
            if (pos % 4 == 3) {
                scores[ulong(row0 + tid) * p.x + pos / 4] = score(tid, slot);
            }
        }
    } else {
        const uint row = tid / Blocks, col = tid % Blocks;
        const uint complete = Prefill ? (first + row0 + row + 1) / 4 : history;
        if (row < rows && block0 + col < complete) {
            scores[ulong(row0 + row) * p.x + block0 + col] = score(row, col);
        }
    }
}

#define TILED_INDEX_SCORES_SIGNATURE                                                                                   \
    (const device bfloat*,                                                                                             \
     const device bfloat*,                                                                                             \
     const device uint&,                                                                                               \
     const device uint4*,                                                                                              \
     const device bfloat*,                                                                                             \
     device float*,                                                                                                    \
     constant uint3&,                                                                                                  \
     uint2,                                                                                                            \
     uint)
template [[host_name("tensor_tiled_index_scores")]]
kernel void tiled_index_scores<false>
    TILED_INDEX_SCORES_SIGNATURE;
template [[host_name("tensor_tiled_index_prefill_scores")]]
kernel void tiled_index_scores<true>
    TILED_INDEX_SCORES_SIGNATURE;
#undef TILED_INDEX_SCORES_SIGNATURE

namespace tiled_qsa {
constant constexpr uint Width = 256, Heads = 16, KvHeads = 2, HeadGroup = Heads / KvHeads;
constant constexpr uint Packed = (2 * Heads + 2 * KvHeads) * Width;
constant constexpr uint Output = Heads * Width, KvWidth = KvHeads * Width;
constant constexpr uint Rows = 8, TileRows = Rows * HeadGroup;
constant constexpr uint PageTokens = 4, PhysicalPageTokens = 32, Splits = 128, MinimumSplits = 32;

// PagedAttention's sparse plan (selectedBlocks=512). Multiple query tiles
// share 32 splits; one tile is capped by its visible selected-block budget.
inline uint planned_splits(uint position, uint rows, uint capacity) {
    const uint tiles = (rows + Rows - 1) / Rows;
    if (tiles > 1) {
        return max(1u, MinimumSplits / tiles);
    }
    const uint visible = min(capacity, position + rows);
    const uint pages = (visible + PhysicalPageTokens - 1) / PhysicalPageTokens;
    const uint base = clamp((pages + 15u) / 16u, MinimumSplits, Splits);
    const uint blocks = min((visible + PageTokens - 1) / PageTokens, rows * 513u);
    const uint units = (blocks + 7u) / 8u;
    const uint want = max((blocks + 47u) / 48u, min(MinimumSplits, units));
    return min(base, clamp(want, 1u, Splits));
}

inline uint blocks_per_split(uint blocks, uint limit = Splits) {
    const uint units = (blocks + 7) / 8;
    const uint used = clamp(max((blocks + 47) / 48, min(MinimumSplits, units)), 1u, limit);
    return ((blocks + used - 1) / used + 7) / 8 * 8;
}

// A partition computes every query head. Its outputs can serve another
// path only when the ordered K/V blocks are identical and fully committed.
// Never share the speculative tail, even across equal-depth siblings.
inline bool share_history_split(device const uint* lists, uint stride, uint partition, uint position, uint split,
                                uint per, uint blocks, uint splits, uint root_depth) {
    // Each eight-query MMA tile shares only its own first partition.
    const uint root = partition / Rows * Rows;
    if (partition == root || !per) {
        return false;
    }
    lists += ulong(root) * stride;
    partition -= root;
    const uint begin = split * per, end = begin + per;
    const uint root_blocks = stride ? lists[0] : (position + root_depth) / PageTokens + 1;
    if (end > min(blocks, root_blocks) || blocks_per_split(root_blocks, splits) != per) {
        return false;
    }
    if (!stride) {
        return end <= position / PageTokens;
    }
    if ((lists[end] >> 8) >= position / PageTokens) {
        return false;
    }
    for (uint i = begin + 1; i <= end; ++i) {
        if (lists[i] != lists[partition * stride + i]) {
            return false;
        }
    }
    return true;
}

inline float inverse_rms(float x, threadgroup float* reduction, uint tid, uint lane, uint simd) {
#pragma clang fp reassociate(off)
    const float sum = simd_sum(x * x);
    if (lane == 0) {
        reduction[simd] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float total = 0.f;
        for (uint i = 0; i < 8; ++i) {
            total += reduction[i];
        }
        reduction[0] = rsqrt(total / Width + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return reduction[0];
}
} // namespace tiled_qsa

// Merge eight sorted row masks into the same block-order list consumed by
// Splash's paged attention. The low eight bits retain the per-row mask.
kernel void
tensor_tiled_qsa_prefill_lists(device const uint* masks [[buffer(0)]], device const uint& position [[buffer(1)]],
                               device uint* lists [[buffer(2)]], constant uint3& p [[buffer(3)]],
                               uint tile [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    using namespace tiled_qsa;
    const bool separate = (p.x >> 31) != 0;
    const uint first = separate ? tile : tile * Rows, rows = separate ? 1u : min(Rows, p.x - first);
    const uint blocks = (position + first + rows + PageTokens - 1) / PageTokens;
    const uint words = (blocks + 31) / 32;
    const uint per = (words + 255) / 256;
    const uint begin = min(tid * per, words), end = min(begin + per, words);
    threadgroup uint counts[8];
    const auto mask = [&](uint row, uint word) { return row < rows ? masks[ulong(first + row) * p.y + word] : 0u; };
    const auto bits = [&](uint word) {
        uint any = 0;
        for (uint r = 0; r < Rows; ++r) {
            any |= mask(r, word);
        }
        const uint remain = blocks - word * 32;
        return any & (remain >= 32 ? ~0u : (1u << remain) - 1);
    };
    uint count = 0;
    for (uint word = begin; word < end; ++word) {
        count += popcount(bits(word));
    }
    const uint inclusive = simd_prefix_inclusive_sum(count);
    if (lane == 31) {
        counts[sg] = inclusive;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint out = inclusive - count;
    for (uint s = 0; s < sg; ++s) {
        out += counts[s];
    }
    auto list = lists + ulong(tile) * p.z;
    for (uint word = begin; word < end; ++word) {
        for (uint any = bits(word); any; any &= any - 1) {
            const uint b = ctz(any);
            uint entry = ((word * 32 + b) << 8);
            for (uint r = 0; r < Rows; ++r) {
                entry |= ((mask(r, word) >> b) & 1u) << r;
            }
            list[1 + out++] = entry;
        }
    }
    if (tid == 255) {
        list[0] = out;
    }
}

template <bool Prefill, bool LinearKv = false>
kernel void
tiled_qsa_prepare_tile(device const bfloat* packed [[buffer(0)]], device const uchar* q_gain [[buffer(1)]],
                       device const uchar* k_gain [[buffer(2)]], device const float* frequencies [[buffer(3)]],
                       constant uint& frequency_bytes [[buffer(11)]], device const uint& position [[buffer(4)]],
                       device bfloat* queries [[buffer(5)]], device bfloat* tail_keys [[buffer(6)]],
                       device bfloat* tail_values [[buffer(7)]], device const uchar* metadata [[buffer(8)]],
                       constant uint4& p [[buffer(9)]], device uint4* dispatch [[buffer(10)]],
                       uint2 group [[threadgroup_position_in_grid]], uint d [[thread_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    using namespace tiled_qsa;
    const auto tree = reinterpret_cast<device const uint4*>(metadata);
    if (all(group == uint2(0)) && !d) {
        // The grid is shared, but each path reduces its own visible blocks.
        // A child may need another split even when the root ends on a page
        // boundary. Size the grid for the deepest path, not the sibling count.
        const bool branched = !Prefill && p.z;
        uint depth = 0;
        if (branched) {
            for (uint i = 1; i < p.x; ++i) {
                depth = max(depth, tree[i].z);
            }
        }
        const uint splits = planned_splits(position + depth, branched ? 1u : p.x, p.y);
        dispatch[0] = uint4(splits * KvHeads, branched ? p.x : (p.x + Rows - 1) / Rows, 1u, splits);
        if (branched && p.x == Rows) {
            const uint blocks = (position + depth) / PageTokens + 1;
            const uint per = blocks_per_split(blocks, splits);
            const uint used = (blocks + per - 1) / per;
            // Compact only when every path uses the same partition boundaries.
            // Otherwise the per-path sharing test below remains authoritative.
            uint common = position / PageTokens / per;
            for (uint i = 0; i < Rows; ++i) {
                const uint count = (position + tree[i].z) / PageTokens + 1;
                if (blocks_per_split(count, splits) != per) {
                    common = 0;
                }
            }
            const uint tiles = 2 * common + Rows * (used - common);
            dispatch[1] = common ? uint4(tiles * KvHeads, 1u, 1u, common) : uint4(2 * splits * KvHeads, Rows, 1u, 0u);
        }
    }
    const uint row = group.y;
    const uint tile = row / Rows, local = row % Rows;
    const bool query = group.x < Heads;
    const uint head = query ? group.x : group.x - Heads;
    const uint column = query ? 2 * head * Width : 2 * Output + head * Width;
    const bool live = row < p.x && position < p.y && row < p.y - position;
    const ulong idx = ulong(row) * Packed + column + d;
    const float x = live ? float(packed[idx]) : 0.f;
    auto gain = query ? q_gain : k_gain;
    const ushort bits = ushort(gain[2 * d]) | ushort(ushort(gain[2 * d + 1]) << 8);
    threadgroup float reduction[8];
    threadgroup bfloat normalized[Width];
    // Round x * inverse before applying the unit-offset gain. Reassociation
    // can move a normalized channel across a BF16 midpoint.
    const float inverse = inverse_rms(x, reduction, d, lane, sg);
    {
#pragma clang fp reassociate(off)
        normalized[d] = bfloat(x * inverse * (1.f + float(as_type<bfloat>(bits))));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bfloat value = normalized[d];
    if (live && d < 64) {
        const uint pair = d % 32;
        const uint pos = position + (!Prefill && p.z ? tree[row].z : row);
        const float theta = frequency_bytes >= (35ul + 3ul * pos) * 4 && frequencies[0] < 0
                                ? frequencies[32 + 3 * pos + pair % 3] * abs(frequencies[pair])
                                : float(pos) * frequencies[pair];
        const float2 phase(cos(theta), sin(theta));
        const float a = float(normalized[pair]), b = float(normalized[pair + 32]);
        // The high half rounds b*cos before adding a*sin.
        value = d < 32 ? bfloat(a * phase.x - b * phase.y) : bfloat(fma(a, phase.y, b * phase.x));
    }
    if (query) {
        queries[((((tile * KvHeads + head / HeadGroup) * Rows + local) * HeadGroup + head % HeadGroup)) * Width + d] =
            value;
    } else if (live) {
        const uint logical = position + row;
        const auto pages = reinterpret_cast<device const uint*>(metadata);
        const uint physical =
            LinearKv  ? row
            : Prefill ? pages[logical / PhysicalPageTokens] * PhysicalPageTokens + logical % PhysicalPageTokens
            : p.w     ? logical
                      : row;
        if (physical >= p.y) {
            return;
        }
        const ulong at = ulong(physical) * KvWidth + head * Width + d;
        tail_keys[at] = value;
        tail_values[at] = packed[idx + KvWidth];
    }
}

#define QSA_PREPARE_SIGNATURE                                                                                          \
    (device const bfloat*,                                                                                             \
     device const uchar*,                                                                                              \
     device const uchar*,                                                                                              \
     device const float*,                                                                                              \
     constant uint&,                                                                                                   \
     device const uint&,                                                                                               \
     device bfloat*,                                                                                                   \
     device bfloat*,                                                                                                   \
     device bfloat*,                                                                                                   \
     device const uchar*,                                                                                              \
     constant uint4&,                                                                                                  \
     device uint4*,                                                                                                    \
     uint2,                                                                                                            \
     uint,                                                                                                             \
     uint,                                                                                                             \
     uint)
template [[host_name("tensor_tiled_qsa_prepare")]]
kernel void tiled_qsa_prepare_tile<false>
    QSA_PREPARE_SIGNATURE;
template [[host_name("tensor_tiled_qsa_prefill_prepare")]]
kernel void tiled_qsa_prepare_tile<true>
    QSA_PREPARE_SIGNATURE;
template [[host_name("tensor_tiled_qsa_prefill_prepare_linear_kv")]]
kernel void tiled_qsa_prepare_tile<true, true>
    QSA_PREPARE_SIGNATURE;
#undef QSA_PREPARE_SIGNATURE

// Compact a tree's accepted physical rows into depth order. One lane
// stages the whole path for its column before it writes any source slot.
inline void tiled_qsa_compact_slots(device bfloat* keys, device bfloat* values, uint first, uint committed,
                                    device const uint* path, uint3 p, uint col) {
    if (col >= p.x || first >= p.y) {
        return;
    }
    const uint rows = min(min(committed, p.z), p.y - first);
    bfloat key[16], value[16];
    for (uint row = 0; row < rows; ++row) {
        if (path[row] >= min(p.z, p.y - first)) {
            return;
        }
        const ulong src = ulong(first + path[row]) * p.x + col;
        key[row] = keys[src];
        value[row] = values[src];
    }
    for (uint row = 0; row < rows; ++row) {
        const ulong dst = ulong(first + row) * p.x + col;
        keys[dst] = key[row];
        values[dst] = value[row];
    }
}

kernel void
tensor_tiled_qsa_commit_slots(device bfloat* keys [[buffer(0)]], device bfloat* values [[buffer(1)]],
                              device const uint& first [[buffer(2)]], device const uint& committed [[buffer(3)]],
                              device const uint* path [[buffer(4)]], constant uint3& p [[buffer(5)]],
                              uint col [[thread_position_in_grid]]) {
    tiled_qsa_compact_slots(keys, values, first, committed, path, p, col);
}

// The final group publishes the index independently of in-place KV compaction.
// Completed blocks already have a pooled key at the accepted physical slot.
kernel void
tensor_tiled_qsa_commit_indexed_slots(device bfloat* keys [[buffer(0)]], device bfloat* values [[buffer(1)]],
                                      device const uint& first [[buffer(2)]],
                                      device const uint& committed [[buffer(3)]], device const uint* path [[buffer(4)]],
                                      device const float* projected [[buffer(5)]],
                                      device const bfloat* pooled [[buffer(6)]], device bfloat* pending [[buffer(7)]],
                                      device bfloat* blocks [[buffer(8)]], constant uint3& p [[buffer(9)]],
                                      uint col [[thread_position_in_grid]], uint group [[threadgroup_position_in_grid]],
                                      uint d [[thread_index_in_threadgroup]]) {
    if (group < (p.x + 127) / 128) {
        tiled_qsa_compact_slots(keys, values, first, committed, path, p, col);
        return;
    }
    if (first >= p.y) {
        return;
    }
    const uint available = min(p.z, p.y - first);
    for (uint row = 0; row < min(committed, available); ++row) {
        const uint slot = path[row], pos = first + row;
        if (slot >= available) {
            return;
        }
        pending[pos * 128 + d] = bfloat(projected[slot * 128 + d]);
        if (pos % 4 == 3) {
            blocks[(pos / 4) * 128 + d] = pooled[slot * 128 + d];
        }
    }
}

template <bool Prefill, typename Cache = bfloat, bool SinglePath = false, uint Parts = 1>
kernel void
tiled_qsa_attention_tile(device bfloat* queries [[buffer(0)]], device const Cache* keys [[buffer(1)]],
                         device const Cache* values [[buffer(2)]], device const uint* pages [[buffer(3)]],
                         device const bfloat* tail_keys [[buffer(4)]], device const bfloat* tail_values [[buffer(5)]],
                         device const uint& position [[buffer(6)]], device float* partials [[buffer(7)]],
                         device float2* statistics [[buffer(8)]], device const uint* selection [[buffer(9)]],
                         device const uint4* tree [[buffer(10)]], device const uint* tail_mask [[buffer(11)]],
                         constant uint4& p [[buffer(14)]], uint2 gid [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]], device const float* key_scales [[buffer(12)]],
                         device const float* value_scales [[buffer(13)]], device const uint4* dispatch [[buffer(15)]]) {
    using namespace tiled_qsa;
    // Sparse tree rows have independent block lists. Only the eight query
    // heads belonging to this path consume its partials.
    static_assert(Parts == 1 || (Parts == 2 && !Prefill && !SinglePath && sizeof(Cache) == 2));
    constexpr uint M = SinglePath ? HeadGroup : TileRows / Parts;
    constexpr uint Simds = SinglePath ? 2 : 8;
    constexpr uint TileTokens = sizeof(Cache) == 1 ? 32 : 16;
    constexpr uint LanesPerRow = TileTokens / 8;
    using Stage = metal::conditional_t<sizeof(Cache) == 1, signed char, Cache>;
    if constexpr (Parts == 2) {
        const uint common = dispatch[1].w, tile = gid.x / KvHeads;
        // Shared splits use two four-row tiles. Map the remaining flat
        // grid to one half per path, preserving the original partial slots.
        if (common && tile >= 2 * common) {
            const uint tail = tile - 2 * common;
            gid.y = tail % Rows;
            gid.x = ((common + tail / Rows) * 2 + gid.y / (Rows / 2)) * KvHeads + gid.x % KvHeads;
        }
    }
    const uint group = gid.x, start_row = Prefill ? gid.y * Rows : 0;
    const uint head = group % KvHeads, split = group / KvHeads / Parts;
    const uint first_head = (group / KvHeads % Parts) * M;
    // Only the root supplies shared history to both halves. A private
    // partition contributes just the query row belonging to its path.
    if constexpr (Parts == 2) {
        if (gid.y && gid.y * HeadGroup / M != first_head / M) {
            return;
        }
    }
    if (position >= p.y || start_row >= p.y - position || start_row >= p.x) {
        return;
    }
    const bool separate = Parts == 2 || (!Prefill && (p.w & 1u) && dispatch[0].y > 1);
    const uint path = separate ? tree[gid.y].x : 0u;
    const auto list = selection + ((Prefill || separate) && p.z ? gid.y * p.z : 0);
    const bool sparse = Parts != 2 && p.z != 0;
    const uint rows = min(Prefill ? Rows : p.x, min(p.x - start_row, p.y - position - start_row));
    const uint visible = position + start_row + (separate ? tree[gid.y].z + 1 : rows);
    const uint block_count = sparse ? list[0] : (visible + PageTokens - 1) / PageTokens;
    const uint splits = dispatch[0].w;
    const uint per = blocks_per_split(block_count, splits);
    const uint begin = split * per, end = min(begin + per, block_count);
    if (begin >= end) {
        return;
    }
    if (!SinglePath && separate &&
        share_history_split(selection,
                            sparse ? p.z : 0,
                            gid.y,
                            position,
                            split,
                            per,
                            block_count,
                            splits,
                            tree[gid.y / Rows * Rows].z)) {
        return;
    }
    alignas(16) threadgroup Stage stage[TileTokens * Width];
    alignas(16) threadgroup bfloat probabilities[M * TileTokens];
    threadgroup float key_scale[TileTokens], value_scale[TileTokens];
    alignas(16) threadgroup float scores[M * TileTokens];
    threadgroup float row_max[M], row_sum[M], previous_scale[M];
    threadgroup uint entries[TileTokens / PageTokens];
    threadgroup atomic_uint rescale;
    if (tid < M) {
        row_max[tid] = -INFINITY;
        row_sum[tid] = 0.f;
    }
    auto st = tensor(scores, dextents<int, 2>{TileTokens, M}, array<int, 2>{1, TileTokens});
    auto pt = tensor(probabilities, dextents<int, 2>{TileTokens, M}, array<int, 2>{1, TileTokens});
    tensor<threadgroup Stage, dextents<int, 2>, tensor_inline> stage_tile(
        stage, dextents<int, 2>{Width, TileTokens}, array<int, 2>{1, Width});
    auto p0 = pt.template slice<TileTokens, M>(0, 0);
    auto stage0 = stage_tile.template slice<Width, TileTokens>(0, 0);
    constexpr auto qk_desc =
        matmul2d_descriptor(M, TileTokens, Width, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto pv_desc =
        matmul2d_descriptor(M, Width, TileTokens, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroups<Simds>> qk;
    matmul2d<pv_desc, execution_simdgroups<Simds>> pv;
    const auto query_product = [&](device bfloat* query) {
        auto qt = tensor(query, dextents<int, 2>{Width, M}, array<int, 2>{1, Width});
        auto q0 = qt.template slice<Width, M>(0, 0);
        auto score = qk.template get_destination_cooperative_tensor<decltype(q0), decltype(stage0), float>();
        qk.run(q0, stage0, score);
        score.store(st.template slice<TileTokens, M>(0, 0));
    };
    auto running = pv.template get_destination_cooperative_tensor<decltype(p0), decltype(stage0), float>();
    for (ushort j = 0; j < running.get_capacity(); ++j) {
        running[j] = 0.f;
    }
    const auto physical_token = [&](uint logical) {
        if (!separate || logical < position || logical >= visible) {
            return logical;
        }
        uint remaining = path;
        for (uint i = position; i < logical; ++i) {
            remaining &= remaining - 1;
        }
        return position + ctz(remaining);
    };
    const auto gather = [&](device const Cache* cache, device const bfloat* tail, uint mapped) {
        constexpr uint Chunks = Width * sizeof(Cache) / 16;
        auto out = reinterpret_cast<threadgroup uint4*>(stage);
        if constexpr (SinglePath || Parts == 2) {
            // One SIMD group moves a full BF16 head, 16 bytes per lane.
            static_assert(Chunks == 32 && TileTokens <= 32 && TileTokens % Simds == 0);
            const uint lane = tid % 32;
#pragma unroll
            for (uint i = 0; i < TileTokens / Simds; ++i) {
                const uint token = i * Simds + tid / 32;
                const uint row = simd_shuffle(mapped, ushort(token));
                const ulong offset = ulong(row) * KvWidth + head * Width;
                out[token * Chunks + lane] =
                    row == UINT_MAX ? uint4(0) : reinterpret_cast<device const uint4*>(cache + offset)[lane];
            }
            return;
        }
        for (uint chunk = tid; chunk < TileTokens * Chunks; chunk += Simds * 32) {
            uint4 bits = 0;
            const uint token = chunk / Chunks;
            const uint entry = entries[token / PageTokens];
            const uint logical = (entry >> 8) * PageTokens + token % PageTokens;
            if (entry != UINT_MAX && logical < visible) {
                const bool pending = !Prefill && !(p.w & 2u) && logical >= position;
                const uint source = physical_token(logical);
                const uint physical =
                    pending ? (source - position)
                            : pages[source / PhysicalPageTokens] * PhysicalPageTokens + source % PhysicalPageTokens;
                if (pending || physical < p.y) {
                    const auto offset = ulong(physical) * KvWidth + head * Width;
                    if (pending) {
                        static_assert(sizeof(Cache) == sizeof(bfloat) || sizeof(Cache) == 1);
                        // INT8 windows publish their tentative slots before attention.
                        bits = reinterpret_cast<device const uint4*>(tail + offset)[chunk % Chunks];
                    } else if constexpr (sizeof(Cache) == 1) {
                        bits = reinterpret_cast<device const uint4*>(cache + offset)[chunk % Chunks];
                    } else {
                        bits = reinterpret_cast<device const uint4*>(cache + offset)[chunk % Chunks];
                    }
                }
            }
            out[chunk] = bits;
        }
    };
    for (uint block = begin; block < end; block += TileTokens / PageTokens) {
        if constexpr (Parts == 1) {
            if (tid < TileTokens / PageTokens) {
                const uint i = block + tid;
                entries[tid] = i >= end ? UINT_MAX : sparse ? list[i + 1] : (i << 8) | 0xff;
            }
            if (tid == 0) {
                atomic_store_explicit(&rescale, 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if constexpr (sizeof(Cache) == 1) {
            if (tid < TileTokens) {
                const auto entry = entries[tid / PageTokens];
                const uint logical = (entry >> 8) * PageTokens + tid % PageTokens;
                const bool live = entry != UINT_MAX && logical < visible;
                const uint source = physical_token(logical);
                const uint physical =
                    live ? pages[source / PhysicalPageTokens] * PhysicalPageTokens + source % PhysicalPageTokens : 0;
                key_scale[tid] = live ? key_scales[ulong(physical) * KvHeads + head] : 0.f;
                value_scale[tid] = live ? value_scales[ulong(physical) * KvHeads + head] : 0.f;
            }
        }
        // The BF16 path stores provisional tree rows in the paged cache.
        // Resolve each token once per SIMD group and reuse its row for K and V.
        uint mapped = UINT_MAX;
        if constexpr (SinglePath || Parts == 2) {
            const uint token = tid % 32;
            const uint entry = Parts == 2           ? (block + token / PageTokens) << 8
                               : token < TileTokens ? entries[token / PageTokens]
                                                    : UINT_MAX;
            const uint logical = (entry >> 8) * PageTokens + token % PageTokens;
            if (token < TileTokens && entry != UINT_MAX && logical < visible) {
                const uint source = physical_token(logical);
                const uint physical =
                    pages[source / PhysicalPageTokens] * PhysicalPageTokens + source % PhysicalPageTokens;
                if (physical < p.y) {
                    mapped = physical;
                }
            }
        }
        gather(keys, tail_keys, mapped);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint query_tile = Prefill ? gid.y : gid.y / Rows;
        const uint query_offset = SinglePath ? (gid.y % Rows) * HeadGroup : first_head;
        query_product(queries + ((query_tile * KvHeads + head) * TileRows + query_offset) * Width);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        gather(values, tail_values, mapped);
        if (tid < M * LanesPerRow) {
            const uint fused = tid / LanesPerRow, column = (tid % LanesPerRow) * 8;
            const uint row = SinglePath ? gid.y : min((first_head + fused) / HeadGroup, rows - 1);
            const uint causal = position + start_row + row + 1;
            const uint ancestors = !Prefill && (p.w & 1u) ? tree[row].x & (sparse ? tail_mask[row] : ~0u) : 0u;
            float x[8], maximum = -INFINITY;
            uint allowed = 0;
#pragma unroll
            for (uint i = 0; i < 8; ++i) {
                const uint token = column + i;
                const uint entry = Parts == 2 ? (block + token / PageTokens) << 8 : entries[token / PageTokens];
                const uint logical = (entry >> 8) * PageTokens + token % PageTokens;
                const bool pending = !Prefill && logical >= position;
                const bool listed = (entry >> row) & 1u;
                const bool visible_to_row = Parts == 2 ? logical < visible
                                            : separate ? (logical < visible && (entry & 1u))
                                            : !Prefill && (p.w & 1u)
                                                ? (pending ? (ancestors >> min(logical - position, 31u)) & 1u : listed)
                                                : logical < causal && listed;
                if (entry != UINT_MAX && visible_to_row) {
                    allowed |= 1u << i;
                }
                float score = scores[fused * TileTokens + token];
                if constexpr (sizeof(Cache) == 1) {
                    score *= key_scale[token];
                }
                x[i] = ((allowed >> i) & 1u) ? score * (1.f / 16) : -INFINITY;
                maximum = max(maximum, x[i]);
            }
            maximum = max(maximum, simd_shuffle_xor(maximum, 1));
            if constexpr (LanesPerRow == 4) {
                maximum = max(maximum, simd_shuffle_xor(maximum, 2));
            }
            const float old = row_max[fused], next = max(old, maximum);
            float sum = 0.f;
#pragma unroll
            for (uint i = 0; i < 8; ++i) {
                const float weight = ((allowed >> i) & 1u) ? fast::exp(x[i] - next) : 0.f;
                probabilities[fused * TileTokens + column + i] =
                    bfloat(weight * (sizeof(Cache) == 1 ? value_scale[column + i] : 1.f));
                sum += weight;
            }
            sum += simd_shuffle_xor(sum, 1);
            if constexpr (LanesPerRow == 4) {
                sum += simd_shuffle_xor(sum, 2);
            }
            if (column == 0) {
                const float keep = next == old ? 1.f : fast::exp(old - next);
                previous_scale[fused] = keep;
                row_sum[fused] = row_sum[fused] * keep + sum;
                row_max[fused] = next;
                if (Parts == 1 && keep != 1.f) {
                    atomic_store_explicit(&rescale, 1u, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (Parts == 2 || atomic_load_explicit(&rescale, memory_order_relaxed)) {
            for (ushort j = 0; j < running.get_capacity(); ++j) {
                running[j] *= previous_scale[running.get_multidimensional_index(j)[1]];
            }
        }
        pv.run(p0, stage0, running);
        if (block + TileTokens / PageTokens < end) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    const ulong slot = ((ulong(gid.y) * splits + split) * KvHeads + head) * (M * Parts) + first_head;
    auto output = tensor(partials + slot * Width, dextents<int, 2>{Width, M}, array<int, 2>{1, Width});
    running.store(output.template slice<Width, M>(0, 0));
    if (tid < M) {
        statistics[slot + tid] = float2(row_max[tid], row_sum[tid]);
    }
}

#define QSA_ATTENTION_SIGNATURE(Cache)                                                                                 \
    (device bfloat*,                                                                                                   \
     device const Cache*,                                                                                              \
     device const Cache*,                                                                                              \
     device const uint*,                                                                                               \
     device const bfloat*,                                                                                             \
     device const bfloat*,                                                                                             \
     device const uint&,                                                                                               \
     device float*,                                                                                                    \
     device float2*,                                                                                                   \
     device const uint*,                                                                                               \
     device const uint4*,                                                                                              \
     device const uint*,                                                                                               \
     constant uint4&,                                                                                                  \
     uint2,                                                                                                            \
     uint,                                                                                                             \
     device const float*,                                                                                              \
     device const float*,                                                                                              \
     device const uint4*)
template [[host_name("tensor_tiled_qsa_attention")]]
kernel void tiled_qsa_attention_tile<false>
    QSA_ATTENTION_SIGNATURE(bfloat);
template [[host_name("tensor_tiled_qsa_half_attention")]]
kernel void tiled_qsa_attention_tile<false, bfloat, false, 2>
    QSA_ATTENTION_SIGNATURE(bfloat);
template [[host_name("tensor_tiled_qsa_path_attention")]]
kernel void tiled_qsa_attention_tile<false, bfloat, true>
    QSA_ATTENTION_SIGNATURE(bfloat);
template [[host_name("tensor_tiled_qsa_prefill_attention")]]
kernel void tiled_qsa_attention_tile<true>
    QSA_ATTENTION_SIGNATURE(bfloat);
template [[host_name("tensor_tiled_qsa_attention_int8")]]
kernel void tiled_qsa_attention_tile<false, char> QSA_ATTENTION_SIGNATURE(char);
template [[host_name("tensor_tiled_qsa_prefill_attention_int8")]]
kernel void tiled_qsa_attention_tile<true, char> QSA_ATTENTION_SIGNATURE(char);
#undef QSA_ATTENTION_SIGNATURE

template <bool PlainOutput, bool SinglePath = false>
kernel void
tiled_qsa_reduce_tile(device const float* partials [[buffer(0)]], device const float2* statistics [[buffer(1)]],
                      device const bfloat* packed [[buffer(2)]], device const uint& position [[buffer(3)]],
                      device bfloat* table [[buffer(4)]], device float* sums [[buffer(5)]],
                      device const uint* selection [[buffer(6)]], constant uint3& p [[buffer(7)]],
                      device const uint4* dispatch [[buffer(8)]], device const uint4* tree [[buffer(9)]],
                      uint2 group [[threadgroup_position_in_grid]], uint d [[thread_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
#pragma clang fp reassociate(off)
    using namespace tiled_qsa;
    const uint rows = position < p.y ? min(p.x, p.y - position) : 0;
    const uint fused = group.y, row = fused / HeadGroup;
    const uint head = group.x * HeadGroup + fused % HeadGroup;
    const uint partition = dispatch[0].y > 1 && row < rows ? row : 0;
    // A sibling can cross a page or split boundary that the current path never visits.
    const uint visible = dispatch[0].y > 1 ? tree[partition].z + 1 : rows;
    const uint blocks = p.z ? selection[partition * p.z] : (position + visible + PageTokens - 1) / PageTokens;
    const uint splits = dispatch[0].w;
    const uint per = blocks_per_split(blocks, splits);
    const uint count = row < rows && per ? min(splits, (blocks + per - 1) / per) : 0;
    threadgroup float weights[Splits], max_by_simd[8];
    threadgroup bfloat gated[Width];
    threadgroup uint slots[Splits];
    float maximum = -INFINITY;
    if (d < count) {
        const bool shared = !SinglePath && share_history_split(selection,
                                                               p.z,
                                                               partition,
                                                               position,
                                                               d,
                                                               per,
                                                               blocks,
                                                               splits,
                                                               partition ? tree[partition / Rows * Rows].z : 0u);
        const uint source = shared ? partition / Rows * Rows : partition;
        constexpr uint M = SinglePath ? HeadGroup : TileRows;
        const uint slot = ((source * splits + d) * KvHeads + group.x) * M + fused % M;
        slots[d] = slot;
        maximum = statistics[slot].x;
    }
    const float group_max = simd_max(maximum);
    if (lane == 0) {
        max_by_simd[sg] = group_max;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float max_value = simd_max(lane < 8 ? max_by_simd[lane] : -INFINITY);
    if (d < count) {
        weights[d] = maximum == -INFINITY ? 0.f : fast::exp(maximum - max_value);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float numerator = 0.f, denominator = 0.f;
    for (uint s = 0; s < count; ++s) {
        numerator += weights[s] * partials[slots[s] * Width + d];
        denominator += weights[s] * statistics[slots[s]].y;
    }
    const bfloat value = denominator > 0.f ? bfloat(numerator / denominator) : bfloat(0.f);
    gated[d] =
        row < rows
            ? bfloat(float(value) * tiled_sigmoid(float(packed[ulong(row) * Packed + (2 * head + 1) * Width + d])))
            : bfloat(0);
    if constexpr (PlainOutput) {
        if (row < rows) {
            table[ulong(row) * Output + head * Width + d] = gated[d];
        }
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (d < Width / 2) {
            const uint span = (head * Width + 2 * d) / 64;
            gguf_sg::Table16::write(table, sums, Output, span, row, lane, gated[2 * d], gated[2 * d + 1]);
        }
    }
}

#define QSA_REDUCE_SIGNATURE                                                                                           \
    (device const float*,                                                                                              \
     device const float2*,                                                                                             \
     device const bfloat*,                                                                                             \
     device const uint&,                                                                                               \
     device bfloat*,                                                                                                   \
     device float*,                                                                                                    \
     device const uint*,                                                                                               \
     constant uint3&,                                                                                                  \
     device const uint4*,                                                                                              \
     device const uint4*,                                                                                              \
     uint2,                                                                                                            \
     uint,                                                                                                             \
     uint,                                                                                                             \
     uint)
template [[host_name("tensor_tiled_qsa_reduce")]]
kernel void tiled_qsa_reduce_tile<false>
    QSA_REDUCE_SIGNATURE;
template [[host_name("tensor_tiled_qsa_reduce_bf16")]]
kernel void tiled_qsa_reduce_tile<true>
    QSA_REDUCE_SIGNATURE;
template [[host_name("tensor_tiled_qsa_path_reduce_bf16")]]
kernel void tiled_qsa_reduce_tile<true, true>
    QSA_REDUCE_SIGNATURE;
#undef QSA_REDUCE_SIGNATURE

kernel void
tensor_tiled_qsa_prefill_reduce(device const float* partials [[buffer(0)]],
                                device const float2* statistics [[buffer(1)]],
                                device const bfloat* packed [[buffer(2)]], device const uint& position [[buffer(3)]],
                                device bfloat* output [[buffer(4)]], device const uint* selection [[buffer(5)]],
                                constant uint4& p [[buffer(6)]], device const uint4* dispatch [[buffer(7)]],
                                uint3 group [[threadgroup_position_in_grid]], uint d [[thread_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
#pragma clang fp reassociate(off)
    using namespace tiled_qsa;
    const uint first = group.z * Rows, row = first + group.y / HeadGroup;
    if (row >= p.x || position >= p.y || row >= p.y - position) {
        return;
    }
    const uint head = group.x * HeadGroup + group.y % HeadGroup;
    const uint visible = position + first + min(Rows, min(p.x, p.y - position) - first);
    const uint blocks = p.z ? selection[ulong(group.z) * p.z] : (visible + PageTokens - 1) / PageTokens;
    const uint splits = dispatch[0].w;
    const uint per = blocks_per_split(blocks, splits);
    const uint count = per ? (blocks + per - 1) / per : 0;
    threadgroup float weights[Splits], max_by_simd[8];
    const auto slot = [&](uint split) {
        return ((ulong(group.z) * splits + split) * KvHeads + group.x) * TileRows + group.y;
    };
    const float maximum = d < count ? statistics[slot(d)].x : -INFINITY;
    const float group_max = simd_max(maximum);
    if (lane == 0) {
        max_by_simd[sg] = group_max;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float max_value = simd_max(lane < 8 ? max_by_simd[lane] : -INFINITY);
    if (d < count) {
        weights[d] = maximum == -INFINITY ? 0.f : fast::exp(maximum - max_value);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float numerator = 0.f, denominator = 0.f;
    for (uint split = 0; split < count; ++split) {
        numerator += weights[split] * partials[slot(split) * Width + d];
        denominator += weights[split] * statistics[slot(split)].y;
    }
    const bfloat value = denominator > 0.f ? bfloat(numerator / denominator) : bfloat(0.f);
    output[ulong(row) * Output + head * Width + d] =
        bfloat(float(value) * tiled_sigmoid(float(packed[ulong(row) * Packed + (2 * head + 1) * Width + d])));
}

kernel void tensor_tiled_qsa_widen(device const bfloat* input [[buffer(0)]], device float* output [[buffer(1)]],
                                   constant uint& count [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < count) {
        output[i] = float(input[i]);
    }
}


// The M128 staged affine prefill tile and fused HyperMix derive from Splash
// runtime/metal/kernels/shared/gguf_linear.metal.
#include "kernels/gguf_staged_tile.h"

// Native staged decode: each SIMD group stages 32 columns, accumulates its
// partition in FP32, and the last arriving partition reduces in split order.
#pragma clang fp reassociate(off)
template <ushort Rows>
kernel void
tensor_tiled_q8_staged(device bfloat* input [[buffer(0)]], device uchar* q0 [[buffer(1)]],
                       device uchar* m0 [[buffer(2)]], device uchar* q1 [[buffer(3)]], device uchar* m1 [[buffer(4)]],
                       device uchar* q2 [[buffer(5)]], device uchar* m2 [[buffer(6)]],
                       device bfloat* output [[buffer(7)]], device coherent(device) float* partials [[buffer(8)]],
                       device atomic_uint* counters [[buffer(9)]], constant GgufDecodeFusedParams& p [[buffer(10)]],
                       uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half stage[kStagedStages];
    threadgroup half2 lut[1];
    threadgroup uint arrival;
    const uint t0 = p.cols[0] / 64, t1 = t0 + p.cols[1] / 64;
    const uint segment = group.x < t0 ? 0 : group.x < t1 ? 1 : 2;
    const uint tile = group.x - (segment == 0 ? 0 : segment == 1 ? t0 : t1);
    device uchar* codes = segment == 0 ? q0 : segment == 1 ? q1 : q2;
    device uchar* meta = segment == 0 ? m0 : segment == 1 ? m1 : m2;
    if (group.z) {
        input += ulong(group.z) * Rows * p.input_size;
        output += ulong(group.z) * Rows * p.out_stride;
        partials += ulong(group.z) * Rows * p.splits * p.out_stride;
        counters += group.z * (p.out_stride / 64);
    }
    const uint per = p.input_size / GGUF_STAGED_STEP / p.splits;
    const uint first = group.y * per, last = first + per;
    const uint origin = tile * 64 + sg * 32, column0 = p.offset[segment] + origin;
    threadgroup half* my = stage + sg * kStagedSimdgroupStage;
    auto acc = staged_accumulator<Rows, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(input, p.input_size, my);
    gguf_zero(acc);
    staged_accumulate<FmtAF8G64, Rows, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(
        input,
        codes,
        codes,
        meta,
        p.input_size,
        origin,
        my,
        lut,
        lane,
        first,
        last,
        staged_first_step(tile, first, last, p.spread),
        acc);
    const auto at = [&](uint split, uint row, uint column) {
        return (ulong(split) * Rows + row) * p.out_stride + column0 + column;
    };
    const auto store = [&](uint row, uint column, float value) {
        output[ulong(row) * p.out_stride + column0 + column] = bfloat(value);
    };
    if (p.splits == 1) {
        gguf_elements(acc, store);
        return;
    }
    gguf_elements(acc, [&](uint row, uint column, float value) { partials[at(group.y, row, column)] = value; });
    device atomic_uint* counter = counters + p.offset[segment] / 64 + tile;
    if (!split_arrive_last(counter, p.splits, sg * 32 + lane, &arrival)) {
        return;
    }
    gguf_elements(acc, [&](uint row, uint column, float value) {
        store(row, column, split_sum(value, group.y, p.splits, [&](uint split) {
                  return partials[at(split, row, column)];
              }));
    });
    split_release(counter, sg * 32 + lane);
}
#define TILED_Q8_STAGED_SIGNATURE                                                                                      \
    (device bfloat*,                                                                                                   \
     device uchar*,                                                                                                    \
     device uchar*,                                                                                                    \
     device uchar*,                                                                                                    \
     device uchar*,                                                                                                    \
     device uchar*,                                                                                                    \
     device uchar*,                                                                                                    \
     device bfloat*,                                                                                                   \
     device coherent(device) float*,                                                                                   \
     device atomic_uint*,                                                                                              \
     constant GgufDecodeFusedParams&,                                                                                  \
     uint3,                                                                                                            \
     uint,                                                                                                             \
     uint)
#define TILED_Q8_STAGED(R)                                                                                             \
    template [[host_name("tensor_tiled_q8_staged_m" #R)]]                                                              \
    kernel void tensor_tiled_q8_staged<R>                                                                              \
        TILED_Q8_STAGED_SIGNATURE;
TILED_Q8_STAGED(8)
TILED_Q8_STAGED(16)
TILED_Q8_STAGED(32)
TILED_Q8_STAGED(48)
TILED_Q8_STAGED(64)
#undef TILED_Q8_STAGED
#undef TILED_Q8_STAGED_SIGNATURE

template <class F, ushort RowsPerSG, ushort Simdgroups, ushort TileN, ushort KS, class Store>
inline void gguf_prefill_sums(device bfloat* input, device uchar* w0, device uchar* w1, device uchar* meta,
                              uint input_size, uint output_origin, uint rows, threadgroup half* stage,
                              threadgroup half2* tl, uint simd_lane, uint simd_group, Store store) {
    const bool owns_rows = simd_group * RowsPerSG < rows; // uniform per simdgroup
    device bfloat* rows_input = input + ulong(simd_group) * RowsPerSG * input_size;
    auto acc = staged_accumulator<RowsPerSG, TileN, KS>(rows_input, input_size, stage);
    gguf_zero(acc);
    gguf_staged_steps<F, RowsPerSG, TileN, KS, Simdgroups * 32>(rows_input,
                                                                w0,
                                                                w1,
                                                                meta,
                                                                input_size,
                                                                output_origin,
                                                                stage,
                                                                tl,
                                                                simd_group * 32 + simd_lane,
                                                                0,
                                                                input_size / KS,
                                                                0,
                                                                owns_rows,
                                                                acc);
    if (!owns_rows) {
        return;
    }
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) {
            continue;
        }
        auto index = acc.get_multidimensional_index(i);
        store(simd_group * RowsPerSG + index[1], output_origin + index[0], acc[i]);
    }
}
constant constexpr ushort kMixColumns = GGUF_TILE_COLUMNS / 4;
template <class F>
inline void gguf_prefill_hyper_mix(device bfloat* input, device uchar* w0, device uchar* w1, device uchar* meta,
                                   device const bfloat* normalized, device float* output, device bfloat* packed,
                                   bool pack, uint input_size, uint width, uint column0, uint rows,
                                   threadgroup half* stage, threadgroup half2* tl, uint simd_lane, uint simd_group) {
    constexpr ushort RowsPerSG = GGUF_PREFILL_SIMDGROUP_ROWS, TileN = GGUF_TILE_COLUMNS, KS = GGUF_PREFILL_STEP;
    constexpr uint Threads = GGUF_PREFILL_THREADS, TileRows = GGUF_PREFILL_ROWS;
    static_assert(TileRows * TileN <= 2 * TileN * KS, "a tile's gates fit in its stages");
    const uint hidden = width / 4, thread_index = simd_group * 32 + simd_lane;
    const bool owns_rows = simd_group * RowsPerSG < rows; // uniform per simdgroup
    device bfloat* rows_input = input + ulong(simd_group) * RowsPerSG * input_size;
    auto acc = staged_accumulator<RowsPerSG, TileN, KS>(rows_input, input_size, stage);
    gguf_zero(acc);
    gguf_staged_group_steps<F, RowsPerSG, TileN, KS, Threads, kMixColumns>(rows_input,
                                                                           w0,
                                                                           w1,
                                                                           meta,
                                                                           input_size,
                                                                           column0,
                                                                           stage,
                                                                           tl,
                                                                           thread_index,
                                                                           0,
                                                                           input_size / KS,
                                                                           0,
                                                                           owns_rows,
                                                                           acc,
                                                                           hidden);
    threadgroup bfloat* gates = reinterpret_cast<threadgroup bfloat*>(stage);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (owns_rows) {
        gguf_elements(acc, [&](uint row, uint column, float v) {
            gates[(simd_group * RowsPerSG + row) * TileN + column] = bfloat(v);
        });
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = thread_index; i < min(rows, TileRows) * kMixColumns; i += Threads) {
        const uint row = i / kMixColumns, column = i % kMixColumns;
        device const bfloat* streams = normalized + ulong(row) * width + column0 + column;
        float sum = 0.0f;
        for (uint s = 0; s < 4; ++s) {
            sum =
                hyper_mix_accum(sum, float(streams[s * hidden]), float(gates[row * TileN + s * kMixColumns + column]));
        }
        const auto value = hyper_mix_finish(sum);
        const ulong at = ulong(row) * hidden + column0 + column;
        output[at] = float(value);
        if (pack) {
            packed[at] = value;
        }
    }
}


template <class Out, bool Low, ushort N, ushort K>
inline void tiled_prefill_q8(device bfloat* input, device uchar* w0, device uchar* m0, device uchar* w1,
                             device uchar* m1, device uchar* w2, device uchar* m2, device Out* output,
                             device atomic_uint* status, constant GgufPrefillSegmentsParams& p, uint2 group, uint lane,
                             uint sg, threadgroup half* stage, threadgroup half2* lut) {
    constexpr ushort M = GGUF_PREFILL_SIMDGROUP_ROWS, S = GGUF_PREFILL_SIMDGROUPS;
    const uint c0 = p.cols[0] / N, c1 = c0 + p.cols[1] / N;
    const uint segment = group.y < c0 ? 0 : group.y < c1 ? 1 : 2;
    const uint column = (group.y - (segment == 0 ? 0 : segment == 1 ? c0 : c1)) * N;
    auto codes = segment == 0 ? w0 : segment == 1 ? w1 : w2;
    auto metadata = segment == 0 ? m0 : segment == 1 ? m1 : m2;
    const uint first = group.x * GGUF_PREFILL_ROWS;
    gguf_prefill_sums<FmtAF8G64, M, S, N, K>(input + ulong(first) * p.input_size,
                                             codes,
                                             codes,
                                             metadata,
                                             p.input_size,
                                             column,
                                             p.rows - first,
                                             stage,
                                             lut,
                                             lane,
                                             sg,
                                             [&](uint row, uint col, float sum) {
                                                 if (first + row >= p.rows) {
                                                     return;
                                                 }
                                                 bfloat value = bfloat(sum);
                                                 if constexpr (Low) {
                                                     value = bfloat(tiled_silu(float(value) * 0.25f));
                                                 }
                                                 output[ulong(first + row) * p.out_stride + p.offset[segment] + col] =
                                                     Out(value);
                                                 if (!isfinite(float(value))) {
                                                     atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
                                                 }
                                             });
}

#define TILED_PREFILL_Q8(Name, Out, Low, N, K)                                                                         \
    kernel void Name(device bfloat* x [[buffer(0)]],                                                                   \
                     device uchar* w0 [[buffer(1)]],                                                                   \
                     device uchar* m0 [[buffer(2)]],                                                                   \
                     device uchar* w1 [[buffer(3)]],                                                                   \
                     device uchar* m1 [[buffer(4)]],                                                                   \
                     device uchar* w2 [[buffer(5)]],                                                                   \
                     device uchar* m2 [[buffer(6)]],                                                                   \
                     device Out* out [[buffer(7)]],                                                                    \
                     device atomic_uint* status [[buffer(8)]],                                                         \
                     constant GgufPrefillSegmentsParams& p [[buffer(9)]],                                              \
                     uint2 group [[threadgroup_position_in_grid]],                                                     \
                     uint lane [[thread_index_in_simdgroup]],                                                          \
                     uint sg [[simdgroup_index_in_threadgroup]]) {                                                     \
        threadgroup half stage[2 * N * K];                                                                             \
        threadgroup half2 lut[1];                                                                                      \
        tiled_prefill_q8<Out, Low, N, K>(x, w0, m0, w1, m1, w2, m2, out, status, p, group, lane, sg, stage, lut);      \
    }
TILED_PREFILL_Q8(tensor_tiled_prefill_q8, float, false, 64, 64)
TILED_PREFILL_Q8(tensor_tiled_prefill_q8_bf16, bfloat, false, 64, 64)
TILED_PREFILL_Q8(tensor_tiled_prefill_q8_bf16_n32, bfloat, false, 32, 128)
TILED_PREFILL_Q8(tensor_tiled_prefill_q8_n32, float, false, 32, 128)
TILED_PREFILL_Q8(tensor_tiled_prefill_q8_low, bfloat, true, 64, 64)
TILED_PREFILL_Q8(tensor_tiled_prefill_q8_low_n32, bfloat, true, 32, 128)
#undef TILED_PREFILL_Q8

kernel void
tensor_tiled_pack_padded_bf16(device const float4* input [[buffer(0)]], device bfloat4* output [[buffer(1)]],
                              constant uint2& counts [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < counts.y) {
        output[i] = i < counts.x ? bfloat4(input[i]) : bfloat4(0);
    }
}

kernel void
tensor_tiled_prefill_q4(device bfloat* input [[buffer(0)]], device uchar* codes [[buffer(1)]],
                        device uchar* meta [[buffer(2)]], device float* output [[buffer(3)]],
                        device atomic_uint* status [[buffer(4)]], constant uint4& p [[buffer(5)]],
                        uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr ushort M = GGUF_PREFILL_SIMDGROUP_ROWS, S = GGUF_PREFILL_SIMDGROUPS;
    constexpr ushort N = GGUF_TILE_COLUMNS, K = GGUF_PREFILL_STEP;
    threadgroup half stage[2 * N * K];
    threadgroup half2 lut[1];
    const uint first = group.x * GGUF_PREFILL_ROWS;
    gguf_prefill_sums<FmtAF4G64, M, S, N, K>(input + ulong(first) * p.x,
                                             codes,
                                             codes,
                                             meta,
                                             p.x,
                                             group.y * N,
                                             p.y - first,
                                             stage,
                                             lut,
                                             lane,
                                             sg,
                                             [&](uint row, uint col, float sum) {
                                                 if (first + row >= p.y) {
                                                     return;
                                                 }
                                                 const float value = float(bfloat(sum));
                                                 output[ulong(first + row) * p.z + col] = value;
                                                 if (!isfinite(value)) {
                                                     atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
                                                 }
                                             });
}

kernel void
tensor_tiled_prefill_hyper_mix(device bfloat* x [[buffer(0)]], device uchar* codes [[buffer(1)]],
                               device uchar* meta [[buffer(2)]], const device bfloat* normalized [[buffer(3)]],
                               device float* out [[buffer(4)]], device bfloat* packed [[buffer(5)]],
                               constant uint4& p [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half stage[2 * GGUF_TILE_COLUMNS * GGUF_PREFILL_STEP];
    threadgroup half2 lut[1];
    const uint first = group.x * GGUF_PREFILL_ROWS;
    const ulong out_row = ulong(first) * p.z / 4;
    gguf_prefill_hyper_mix<FmtAF8G64>(x + ulong(first) * p.x,
                                      codes,
                                      codes,
                                      meta,
                                      normalized + ulong(first) * p.z,
                                      out + out_row,
                                      packed + out_row,
                                      bool(p.w),
                                      p.x,
                                      p.z,
                                      group.y * kMixColumns,
                                      p.y - first,
                                      stage,
                                      lut,
                                      lane,
                                      sg);
}

// One SIMD group per K partition. Round each decoded weight to half before
// multiplying by BF16 activations, as in the single-row column kernel.
kernel void
tensor_q8_mpp_r8(device bfloat* input [[buffer(0)]], device const uchar* c0 [[buffer(1)]],
                 device const bfloat2* m0 [[buffer(2)]], device const uchar* c1 [[buffer(3)]],
                 device const bfloat2* m1 [[buffer(4)]], device const uchar* c2 [[buffer(5)]],
                 device const bfloat2* m2 [[buffer(6)]], device bfloat* output [[buffer(7)]],
                 constant GgufColumnFusedParams& p [[buffer(8)]], uint tile [[threadgroup_position_in_grid]],
                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
#pragma clang fp reassociate(off)
    constexpr int M = 8, N = 16, K = 32;
    const uint col = tile * N;
    const uint segment = col < p.cols[0] ? 0 : col < p.cols[0] + p.cols[1] ? 1 : 2;
    auto codes = segment == 0 ? c0 : segment == 1 ? c1 : c2;
    auto meta = segment == 0 ? m0 : segment == 1 ? m1 : m2;
    const uint groups = p.input_size / K, row = col - p.offset[segment] + lane / 2;
    threadgroup half weights[GGUF_COLUMN_SPLITS][N * K];
    threadgroup float parts[GGUF_COLUMN_SPLITS][M * N];
    auto a = tensor(input, dextents<int, 2>{int(p.input_size), M}, array<int, 2>{1, int(p.input_size)});
    tensor<threadgroup half, extents<int, K, N>, tensor_inline> b(weights[sg], extents<int, K, N>{});
    constexpr auto desc = matmul2d_descriptor(M, N, K, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<1>> op;
    auto lhs = a.slice<K, M>(0, 0);
    auto dot = op.template get_destination_cooperative_tensor<decltype(lhs), decltype(b), float>();
    float acc[M * N / 32] = {};
    for (uint i = sg * groups / GGUF_COLUMN_SPLITS; i < (sg + 1) * groups / GGUF_COLUMN_SPLITS; ++i) {
        const uint index = quant_tile_index(row, i, groups);
        const float2 sb = float2(meta[quant_tile_index(row, i / 2, groups / 2)]);
        auto src = reinterpret_cast<device const uchar4*>(codes + index * K);
        auto dst = reinterpret_cast<threadgroup half4*>(weights[sg]);
        for (uint j = 0; j < 4; ++j) {
            const uint k = (lane % 2) * 4 + j;
            dst[(lane / 2) * 8 + k] = half4(fma(float4(src[quant_slot(k * 4) / 4]), float4(sb.x), float4(sb.y)));
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        auto left = a.slice<K, M>(i * K, 0);
        op.run(left, b, dot);
        for (uint j = 0; j < dot.get_capacity(); ++j) {
            acc[j] += dot[j];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint j = 0; j < dot.get_capacity(); ++j) {
        auto xy = dot.get_multidimensional_index(j);
        parts[sg][xy[1] * N + xy[0]] = acc[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < N) {
        float sum = 0.f;
        for (uint i = 0; i < GGUF_COLUMN_SPLITS; ++i) {
            sum += parts[i][sg * N + lane];
        }
        output[sg * p.out_stride + col + lane] = bfloat(sum);
    }
}

// Eight BF16 rows times 32 Q6/G64 or Q8/G64 columns. Each lane stages one column
// from the existing low/high planes. Keep the scalar head's FP16 weight
// rounding, 32-product groups and eight ordered FP32 partial sums.
template <class F>
kernel void tensor_mpp_logits_r8(device bfloat* input [[buffer(0)]], device uchar* low [[buffer(1)]],
                                 device uchar* high [[buffer(2)]], device const uint* meta [[buffer(3)]],
                                 device float* output [[buffer(4)]], constant uint2& shape [[buffer(5)]],
                                 uint tile [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
#pragma clang fp reassociate(off)
    constexpr int M = 8, N = 32, K = 32;
    static_assert(M == GGUF_COLUMN_SPLITS);
    const uint col = tile * N;
    const uint groups = shape.x / K, row = col + lane;
    threadgroup half weights[GGUF_COLUMN_SPLITS][N * K];
    threadgroup float parts[GGUF_COLUMN_SPLITS][M * N];
    auto a = tensor(input, dextents<int, 2>{int(shape.x), M}, array<int, 2>{1, int(shape.x)});
    tensor<threadgroup half, extents<int, K, N>, tensor_inline> b(weights[sg], extents<int, K, N>{});
    constexpr auto desc = matmul2d_descriptor(M, N, K, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<1>> op;
    auto lhs = a.slice<K, M>(0, 0);
    auto dot = op.template get_destination_cooperative_tensor<decltype(lhs), decltype(b), float>();
    float acc[M * N / 32] = {};
    for (uint i = sg * groups / GGUF_COLUMN_SPLITS; i < (sg + 1) * groups / GGUF_COLUMN_SPLITS; ++i) {
        const uint index = quant_tile_index(row, i, groups);
        const auto coef = F::coef(meta[quant_tile_index(row, i / 2, groups / 2)], 0);
        auto dst = reinterpret_cast<threadgroup half4*>(weights[sg]) + (row - col) * 8;
        for (uint chunk = 0; chunk < 4; ++chunk) {
            auto q = F::loadChunk(low + index * F::P0, high + index * F::P1, chunk);
            half4 lo, hi;
            dequant_chunk<F, true>(q, coef, nullptr, lo, hi);
            dst[chunk] = lo;
            dst[chunk + 4] = hi;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        auto left = a.slice<K, M>(i * K, 0);
        op.run(left, b, dot);
        for (uint j = 0; j < dot.get_capacity(); ++j) {
            acc[j] += dot[j];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint j = 0; j < dot.get_capacity(); ++j) {
        auto xy = dot.get_multidimensional_index(j);
        parts[sg][xy[1] * N + xy[0]] = acc[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0.f;
    for (uint i = 0; i < GGUF_COLUMN_SPLITS; ++i) {
        sum += parts[i][sg * N + lane];
    }
    output[sg * shape.y + col + lane] = sum;
}

template [[host_name("tensor_q6_mpp_logits_r8")]]
kernel void tensor_mpp_logits_r8<FmtAF6G64>(device bfloat*, device uchar*, device uchar*, device const uint*,
                                            device float*, constant uint2&, uint, uint, uint);

template [[host_name("tensor_q8_mpp_logits_r8")]]
kernel void tensor_mpp_logits_r8<FmtAF8G64>(device bfloat*, device uchar*, device uchar*, device const uint*,
                                            device float*, constant uint2&, uint, uint, uint);
