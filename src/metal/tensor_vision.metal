#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
#include <metal_tensor>
using namespace metal;
inline float rounded(float x) {
    return float(bfloat(x));
}

// Integer counts keep the result independent of reduction order.
inline int luma8(texture2d<float, access::read> image, uint2 xy) {
    int3 c = int3(round(image.read(xy).rgb * 255.f));
    return (77 * c.x + 150 * c.y + 29 * c.z + 128) >> 8;
}
kernel void image_statistics(texture2d<float, access::read> image [[texture(0)]],
                             device atomic_uint* counts [[buffer(0)]], constant uint4& p [[buffer(7)]],
                             uint i [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint2 xy = uint2(i % p.x, i / p.x);
    uint2 last = p.xy - 1;
    int c = luma8(image, xy);
    int l = luma8(image, uint2(max(xy.x, 1u) - 1, xy.y));
    int r = luma8(image, uint2(min(xy.x + 1, last.x), xy.y));
    int t = luma8(image, uint2(xy.x, max(xy.y, 1u) - 1));
    int b = luma8(image, uint2(xy.x, min(xy.y + 1, last.y)));
    int spread = max(c, max(max(l, r), max(t, b))) - min(c, min(min(l, r), min(t, b)));
    uint4 n =
        simd_sum(uint4(spread >= 48, max(abs(r - l), abs(b - t)) >= 80, abs(4 * c - l - r - t - b) >= 96, spread <= 6));
    if (!lane) {
        for (uint k = 0; k < 4; k++) {
            atomic_fetch_add_explicit(counts + k, n[k], memory_order_relaxed);
        }
    }
}

// Parameters are element counts. Each raster is a separate attention segment.
kernel void
normalize(device const bfloat* x [[buffer(0)]], device const bfloat* g [[buffer(1)]],
          device const bfloat* b [[buffer(2)]], device bfloat* out [[buffer(3)]], constant uint4& p [[buffer(7)]],
          uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint offset = row * p.x;
    float sum = 0, var = 0;
    for (uint i = lane; i < p.x; i += 32) {
        sum += x[offset + i];
    }
    float mean = simd_sum(sum) / p.x;
    for (uint i = lane; i < p.x; i += 32) {
        float a = x[offset + i] - mean;
        var += a * a;
    }
    float inv = rsqrt(simd_sum(var) / p.x + 1e-6f);
    for (uint i = lane; i < p.x; i += 32) {
        out[offset + i] = bfloat((x[offset + i] - mean) * inv * g[i] + b[i]);
    }
}
inline float activate(float a, uint mode) {
    if (mode == 1) {
        a = .5f * a * (1 + precise::tanh(clamp(.79788456f * (a + .044715f * a * a * a), -10.f, 10.f)));
    }
    if (mode == 2) {
        // erf approximation (maximum absolute error < 2e-7).
        float z = abs(a) * .707106781f, t = 1 / (1 + .3275911f * z);
        float e = 1 - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - .284496736f) * t + .254829592f) *
                          t * exp(-z * z);
        a = .5f * a * (1 + copysign(e, a));
    }
    return a;
}
// A[M,K] * W[N,K]^T. Each SIMD group owns 16 x 16 outputs.
// Lane order matches the 8 x 8 fragments in tensor_bf16_batch_mma.
inline void dense_fragment(device const bfloat* input, device const bfloat* weights, device const bfloat* bias,
                           device const bfloat* residual, device bfloat* output, uint4 p, uint tile, uint lane) {
    uint M = p.x, K = p.y, N = p.z;
    uint y = ((lane / 4) & 4) + ((lane / 2) % 4), x = ((lane / 4) & 2) * 2 + (lane % 2) * 2;
    uint r = (tile / (N / 16)) * 16 + y, c = (tile % (N / 16)) * 16 + x;
    simdgroup_float8x8 acc[2][2];
    for (uint i = 0; i < 2; i++) {
        for (uint j = 0; j < 2; j++) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8>(0.f);
        }
    }
    for (uint k = 0; k < K; k += 8) {
        simdgroup_matrix<bfloat, 8, 8> a[2], b[2];
        for (uint i = 0; i < 2; i++) {
            uint row = r + 8 * i;
            bfloat2 v = row < M ? *reinterpret_cast<device const bfloat2*>(input + row * K + k + x) : bfloat2(0);
            a[i].thread_elements()[0] = v.x;
            a[i].thread_elements()[1] = v.y;
            uint addr = (c + 8 * i) * K + k + y;
            b[i].thread_elements()[0] = weights[addr];
            b[i].thread_elements()[1] = weights[addr + K];
        }
        for (uint i = 0; i < 2; i++) {
            for (uint j = 0; j < 2; j++) {
                simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
            }
        }
    }
    for (uint i = 0; i < 2; i++) {
        if (r + i * 8 < M) {
            for (uint j = 0; j < 2; j++) {
                for (uint q = 0; q < 2; q++) {
                    uint col = c + 8 * j + q, index = (r + i * 8) * N + col;
                    float a = rounded(acc[i][j].thread_elements()[q] + float(bias[col]));
                    output[index] = bfloat(activate(a, p.w & 3) + ((p.w & 4) ? float(residual[index]) : 0.f));
                }
            }
        }
    }
}


#define DENSE_ARGS                                                                                                     \
    device bfloat *input [[buffer(0)]], device bfloat *weights [[buffer(1)]], device const bfloat *bias [[buffer(2)]], \
        device const bfloat *residual [[buffer(3)]], device bfloat *output [[buffer(4)]],                              \
        constant uint4 &p [[buffer(7)]], uint tile [[threadgroup_position_in_grid]]                                    \
                                         ,                                                                             \
        uint lane [[thread_index_in_simdgroup]]
kernel void dense_bf16(DENSE_ARGS) {
    dense_fragment(input, weights, bias, residual, output, p, tile, lane);
}
template <int K, int M, int N>
kernel void dense_mpp(DENSE_ARGS, uint sg [[simdgroup_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;
    uint cols = (p.z + N - 1) / N, r = tile / cols * M, c = tile % cols * N;
    // All four SIMD groups take the same branch before cooperative loads.
    // Cover a partial tile with disjoint 16x16 fragments, retaining K order.
    if (r + M > p.x || c + N > p.z) {
        constexpr uint blocks = N / 16;
        for (uint f = sg; f < blocks * (M / 16); f += 4) {
            uint row = r + f / blocks * 16, col = c + f % blocks * 16;
            if (row < p.x && col < p.z) {
                dense_fragment(input, weights, bias, residual, output, p, row / 16 * (p.z / 16) + col / 16, lane);
            }
        }
        return;
    }
    constexpr auto desc = matmul2d_descriptor(M, N, K, false, true, false);
    using A = tensor<device bfloat, extents<int, K, M>, tensor_inline>;
    using B = tensor<device bfloat, extents<int, K, N>, tensor_inline>;
    A a(input + r * K, extents<int, K, M>{});
    B b(weights + c * K, extents<int, K, N>{});
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.template get_destination_cooperative_tensor<A, B, float>();
    op.run(a, b, acc);
    for (uint i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto xy = acc.get_multidimensional_index(i);
            uint col = c + xy[0], index = (r + xy[1]) * p.z + col;
            float v = rounded(acc[i] + float(bias[col]));
            output[index] = bfloat(activate(v, p.w & 3) + ((p.w & 4) ? float(residual[index]) : 0.f));
        }
    }
}
#define PROJECT(K, M, N, S)                                                                                            \
    template[[host_name("dense_mpp_" #K S)]] kernel void dense_mpp<K, M, N>(                                           \
        DENSE_ARGS, uint sg [[simdgroup_index_in_threadgroup]]);
PROJECT(1152, 32, 32, "")
PROJECT(1536, 32, 32, "")
PROJECT(4304, 32, 32, "")
PROJECT(4608, 32, 32, "")
PROJECT(4096, 64, 64, "")
PROJECT(12288, 64, 64, "")
PROJECT(4096, 64, 128, "_64x128")
PROJECT(4096, 128, 64, "_128x64")
PROJECT(12288, 64, 128, "_64x128")
PROJECT(12288, 128, 64, "_128x64")
PROJECT(4096, 32, 64, "_32x64")
PROJECT(4096, 64, 32, "_64x32")
PROJECT(12288, 32, 64, "_32x64")
PROJECT(12288, 64, 32, "_64x32")
#undef PROJECT
#undef DENSE_ARGS

inline uint2 spatial(uint i, uint w) {
    return uint2((i / 4) % (w / 2) * 2 + i % 2, (i / 4) / (w / 2) * 2 + (i / 2) % 2);
}
kernel void grid_position(device const bfloat* table [[buffer(0)]], device bfloat* x [[buffer(1)]],
                          constant uint4& p [[buffer(7)]], uint i [[thread_position_in_grid]]) {
    uint2 xy = spatial(i / p.z, p.x);
    float2 q = float2(xy) * float(p.w - 1) / float2(p.x - 1, p.y - 1);
    uint2 a = uint2(q), b = min(a + 1, p.w - 1);
    float2 f = q - float2(a);
    table += i % p.z;
    float top = mix(float(table[(a.y * p.w + a.x) * p.z]), float(table[(a.y * p.w + b.x) * p.z]), f.x);
    float bot = mix(float(table[(b.y * p.w + a.x) * p.z]), float(table[(b.y * p.w + b.x) * p.z]), f.x);
    x[i] = bfloat(x[i] + rounded(mix(top, bot, f.y)));
}
kernel void spatial_rotary(device bfloat* qkv [[buffer(0)]], device const uint4* segments [[buffer(1)]],
                           constant uint4& p [[buffer(7)]], uint i [[thread_position_in_grid]]) {
    uint r = i / p.z, j = i % (p.w / 2), head = (i % p.z) / (p.w / 2);
    uint2 xy = spatial(r - segments[r].x, segments[r].z);
    float angle = float(j < p.w / 4 ? xy.y : xy.x) * pow(10000.f, -float(j % (p.w / 4)) / float(p.w / 4));
    device bfloat* x = qkv + 3 * p.z * r + p.w * head + j;
    float a = x[0], b = x[p.w / 2];
    x[0] = bfloat(a * cos(angle) - b * sin(angle));
    x[p.w / 2] = bfloat(b * cos(angle) + a * sin(angle));
}
// One SIMD group per query and head. Reduce scores in registers and store only one row.
kernel void full_attention(device const bfloat* qkv [[buffer(0)]], device bfloat* out [[buffer(1)]],
                           device const uint4* segments [[buffer(2)]], constant uint4& p [[buffer(7)]],
                           threadgroup float* scores [[threadgroup(0)]], uint group [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    uint row = group / p.y, head = group % p.y, stride = 3 * p.z;
    uint4 seg = segments[row];
    row -= seg.x;
    device const bfloat* base = qkv + seg.x * stride + head * p.w;
    float peak = -INFINITY;
    for (uint j = lane; j < seg.y; j += 32) {
        float4 sum = 0;
        for (uint d = 0; d < p.w; d += 4) {
            sum += float4(*reinterpret_cast<device const bfloat4*>(base + row * stride + d)) *
                   float4(*reinterpret_cast<device const bfloat4*>(base + j * stride + p.z + d));
        }
        scores[j] = dot(sum, float4(1)) * rsqrt(float(p.w));
        peak = max(peak, scores[j]);
    }
    peak = simd_max(peak);
    float den = 0;
    for (uint j = lane; j < seg.y; j += 32) {
        scores[j] = exp(scores[j] - peak);
        den += scores[j];
    }
    den = simd_sum(den);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint d = lane; d < p.w; d += 32) {
        float val = 0;
        for (uint j = 0; j < seg.y; j++) {
            val += rounded(scores[j] / den) * base[j * stride + 2 * p.z + d];
        }
        out[group * p.w + d] = bfloat(val);
    }
}
inline float cubic(float z) {
    z = abs(z);
    return z < 1 ? ((1.5f * z - 2.5f) * z * z + 1) : (z < 2 ? ((-.5f * z + 2.5f) * z - 4) * z + 2 : 0);
}
// Interleaved BGRA frame pair -> [patch, time, y, x, channel].
kernel void
patches(texture2d<float, access::read> first [[texture(0)]], texture2d<float, access::read> second [[texture(1)]],
        device bfloat* out [[buffer(0)]], constant uint4& p [[buffer(7)]], uint i [[thread_position_in_grid]]) {
    uint2 xy = spatial(i / 512, p.z / 16) * 16 + uint2(i % 16, (i / 16) % 16);
    float2 ratio = float2(p.xy) / float2(p.zw), scale = max(float2(1), ratio);
    float2 at = (float2(xy) + .5f) * ratio - .5f;
    bool later = (i / 256) % 2;
    float3 rgb = 0;
    float weight = 0;
    for (int y = max(0, int(at.y - 2 * scale.y)); y < min(int(p.y), int(at.y + 2 * scale.y) + 1); y++) {
        for (int x = max(0, int(at.x - 2 * scale.x)); x < min(int(p.x), int(at.x + 2 * scale.x) + 1); x++) {
            float k = cubic((x - at.x) / scale.x) * cubic((y - at.y) / scale.y);
            uint2 pos = uint2(x, y);
            float3 pixel = later ? second.read(pos).rgb : first.read(pos).rgb;
            rgb += round(pixel * 255.f) * k;
            weight += k;
        }
    }
    rgb = clamp(round(rgb / weight), 0.f, 255.f) / 127.5f - 1.f;
    for (uint c = 0; c < 3; c++) {
        out[i * 3 + c] = bfloat(rgb[c]);
    }
}
#include "tensor_audio.metal"
#include "tensor_image.metal"
