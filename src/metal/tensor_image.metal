// Keep the product rounding observable even with Metal contraction enabled.
inline float rotary_bf16(float value) {
    uint bits = as_type<uint>(value);
    return as_type<float>((bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u);
}
// MLX affine Q4, low nibble first. One uint holds eight adjacent K values.
inline bfloat4 image_q4_unpack(uint word, float scale, float bias) {
    uint4 q = (uint4(word) >> uint4(0, 4, 8, 12)) & 15u;
    return bfloat4(fma(float4(q), float4(scale), float4(bias)));
}

kernel void tensor_image_q4_gather(device const uint* ids [[buffer(0)]], device const uint* codes [[buffer(1)]],
                                   device const bfloat* scales [[buffer(2)]], device const bfloat* biases [[buffer(3)]],
                                   device bfloat4* out [[buffer(4)]], constant uint4& p [[buffer(7)]],
                                   uint i [[thread_position_in_grid]]) {
    uint row = p.z ? ids[i / p.x] : i / p.x;
    uint j = row * p.x + i % p.x;
    out[i] = image_q4_unpack(codes[j / 2] >> ((j & 1) * 16), scales[j / 16], biases[j / 16]);
}

// Full DiT tiles only. Keep each dequantized panel local across all query rows.
#define IMAGE_Q4_ARGS                                                                                                  \
    device bfloat *input [[buffer(0)]], device const uint *codes [[buffer(1)]],                                        \
        device const bfloat *scales [[buffer(2)]], device const bfloat *biases [[buffer(3)]],                          \
        device bfloat *out [[buffer(4)]], device const bfloat *gate [[buffer(5)]], constant uint4 &p [[buffer(7)]],    \
        uint tile [[threadgroup_position_in_grid]]                                                                     \
        ,                                                                                                              \
        uint tid [[thread_index_in_threadgroup]]
template <int Post, bool Packed = false, int M = 128>
kernel void image_q4_tile(IMAGE_Q4_ARGS) {
    using namespace mpp::tensor_ops;
    // Each panel spans two independent 64-value quantization groups.
    // One row tile offers no parallelism along M. Halve the column
    // tile and SIMD group count together to keep 16 accumulators per lane.
    constexpr int N = M == 64 ? 16 : 32, K = 128, S = M == 64 ? 2 : 4;
    threadgroup bfloat panels[(Packed ? 2 : 1) * N * K];
    const uint k = p.y, n = p.z, cols = n / N;
    // Reuse each weight panel across eight row tiles on the full-size DiT MLP.
    const uint stripe = M == 64 ? 1 : p.x == 4096 && n == 12288 && k == 4096 ? 8 : 4;
    const uint r = (tile / (cols * stripe) * stripe + tile % stripe) * M, c = tile / stripe % cols * N;
    auto input_rows = tensor(input + r * k, dextents<int, 2>{int(k), M}, array<int, 2>{1, int(k)});
    using B = tensor<threadgroup bfloat, extents<int, K, N>, tensor_inline>;
    constexpr auto desc =
        matmul2d_descriptor(M, N, K, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<S>> op;
    auto a = input_rows.template slice<K, M>(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a), B, float>();
    for (uint i = 0; i < acc.get_capacity(); ++i) {
        acc[i] = 0.f;
    }
    for (uint base = 0; base < k; base += K) {
        // Alternate storage so the next iteration cannot overwrite an in-flight panel.
        threadgroup bfloat* panel = panels + (Packed ? (base / K % 2) * N * K : 0);
#pragma unroll
        for (uint t = tid; t < N * K / 8; t += S * 32) {
            uint word;
            float s, bias;
            if constexpr (Packed) {
                uint group = (c / N * (k / K) + base / K) * 64 + t / 8;
                word = codes[group * 9 + t % 8];
                bfloat2 sb = as_type<bfloat2>(codes[group * 9 + 8]);
                s = sb.x;
                bias = sb.y;
            } else {
                uint group = (c + t / (K / 8)) * (k / 64) + base / 64 + (t / 8) % (K / 64);
                word = codes[group * 8 + t % 8];
                s = scales[group];
                bias = biases[group];
            }
            auto dst = reinterpret_cast<threadgroup bfloat4*>(panel + t * 8);
            dst[0] = image_q4_unpack(word, s, bias);
            dst[1] = image_q4_unpack(word >> 16, s, bias);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto left = input_rows.template slice<K, M>(base, 0);
        B b(panel, extents<int, K, N>{});
        op.run(left, b, acc);
        if constexpr (!Packed) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    for (uint i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto xy = acc.get_multidimensional_index(i);
            uint col = c + xy[0], idx = (r + xy[1]) * n + col;
            float v = rounded(acc[i] + 0.f);
            if constexpr (Post == 1) {
                float g = rotary_bf16(tanh(float(gate[p.w + col])));
                out[idx] = bfloat(float(out[idx]) + rotary_bf16(g * v));
            } else if constexpr (Post == 2) {
                // The previous projection left the BF16 gate in this output tile.
                float g = out[idx];
                out[idx] = bfloat(rounded(g / (1 + exp(-g))) * v);
            } else {
                out[idx] = bfloat(v);
            }
        }
    }
}
template [[host_name("image_q4_project64")]]
kernel void image_q4_tile<0, false, 64>(IMAGE_Q4_ARGS);
template [[host_name("image_q4_project")]]
kernel void image_q4_tile<0>(IMAGE_Q4_ARGS);
template [[host_name("image_q4_gated")]]
kernel void image_q4_tile<1>(IMAGE_Q4_ARGS);
template [[host_name("image_q4_swiglu")]]
kernel void image_q4_tile<2>(IMAGE_Q4_ARGS);
template [[host_name("image_panel_q4")]]
kernel void image_q4_tile<0, true>(IMAGE_Q4_ARGS);
template [[host_name("image_panel_q4_swiglu")]]
kernel void image_q4_tile<2, true>(IMAGE_Q4_ARGS);
#undef IMAGE_Q4_ARGS

#define IMAGE_PANEL_ARGS                                                                                               \
    device bfloat *x [[buffer(0)]], device bfloat *w [[buffer(1)]], device bfloat *y [[buffer(2)]],                    \
        device bfloat *gate [[buffer(3)]], constant uint4 &p [[buffer(7)]]                                             \
                                           ,                                                                           \
        uint tile [[threadgroup_position_in_grid]]
inline void image_panel_store(device bfloat* y, device const bfloat* gate, uint4 p, uint row, uint col, float value) {
    uint index = row * p.y + col;
    float v = rounded(value + 0.f);
    if (p.z == 0) {
        y[index] = bfloat(v);
    } else if (p.z == 1) {
        float g = y[index];
        y[index] = bfloat(rounded(g / (1 + exp(-g))) * v);
    } else {
        y[index] = bfloat(float(y[index]) + rounded(rounded(tanh(float(gate[12288 + col]))) * v));
    }
}
template <int K>
kernel void image_panel(IMAGE_PANEL_ARGS) {
    using namespace mpp::tensor_ops;
    constexpr int M = 64, N = 32;
    uint cols = p.y / N, r = (tile / (cols * 4) * 4 + tile % 4) * M, c = tile / 4 % cols * N;
    constexpr auto desc = matmul2d_descriptor(M, N, K, false, false, false);
    using A = tensor<device bfloat, extents<int, K, M>, tensor_inline>;
    using B = tensor<device bfloat, extents<int, N, K>, tensor_inline>;
    A a(x + r * K, extents<int, K, M>{});
    B b(w + c * K, extents<int, N, K>{});
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.template get_destination_cooperative_tensor<A, B, float>();
    op.run(a, b, acc);
    for (uint i = 0; i < acc.get_capacity(); i++) {
        if (acc.is_valid_element(i)) {
            auto xy = acc.get_multidimensional_index(i);
            image_panel_store(y, gate, p, r + xy[1], c + xy[0], acc[i]);
        }
    }
}
template [[host_name("image_panel4096")]]
kernel void image_panel<4096>(IMAGE_PANEL_ARGS);
template [[host_name("image_panel12288")]]
kernel void image_panel<12288>(IMAGE_PANEL_ARGS);
#undef IMAGE_PANEL_ARGS

// G64 gate and up share the input tile. Only the final BF16 product leaves the group.
kernel void tensor_q4_swiglu(device bfloat* input [[buffer(0)]], device const uint* gate [[buffer(1)]],
                             device const bfloat* gs [[buffer(2)]], device const bfloat* gb [[buffer(3)]],
                             device const uint* up [[buffer(4)]], device const bfloat* us [[buffer(5)]],
                             device const bfloat* ub [[buffer(6)]], device bfloat* out [[buffer(7)]],
                             constant uint4& p [[buffer(8)]], uint tile [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;
    constexpr int M = 128, N = 16, K = 256, S = 4;
    threadgroup bfloat gp[2 * N * K];
    const uint k = p.y, n = p.z, cols = n / N;
    const uint r = (tile / (cols * 4) * 4 + tile % 4) * M, c = tile / 4 % cols * N;
    auto rows = tensor(input + r * k, dextents<int, 2>{int(k), M}, array<int, 2>{1, int(k)});
    using Panel = tensor<threadgroup bfloat, extents<int, K, 2 * N>, tensor_inline>;
    Panel g(gp, extents<int, K, 2 * N>{});
    constexpr auto desc =
        matmul2d_descriptor(M, 2 * N, K, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<S>> op;
    using Left = decltype(rows.template slice<K, M>(0, 0));
    auto ga = op.template get_destination_cooperative_tensor<Left, Panel, float>();
    for (uint i = 0; i < ga.get_capacity(); ++i) {
        ga[i] = 0.f;
    }
    up += p.w;
    for (uint base = 0; base < k; base += K) {
#pragma unroll
        for (uint t = tid; t < N * K / 8; t += S * 32) {
            uint group = (c + t / (K / 8)) * (k / 64) + base / 64 + (t / 8) % (K / 64);
            uint idx = group * 8 + t % 8;
            uint gw = gate[idx], uw = up[idx];
            auto gd = reinterpret_cast<threadgroup bfloat4*>(gp + t * 8);
            auto ud = reinterpret_cast<threadgroup bfloat4*>(gp + N * K + t * 8);
            gd[0] = image_q4_unpack(gw, gs[group], gb[group]);
            gd[1] = image_q4_unpack(gw >> 16, gs[group], gb[group]);
            ud[0] = image_q4_unpack(uw, us[group], ub[group]);
            ud[1] = image_q4_unpack(uw >> 16, us[group], ub[group]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto left = rows.template slice<K, M>(base, 0);
        op.run(left, g, ga);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // Reuse the dead weight panel to pair columns independently of MPP lane layout.
    threadgroup bfloat* values = gp;
    for (uint i = 0; i < ga.get_capacity(); ++i) {
        if (ga.is_valid_element(i)) {
            auto xy = ga.get_multidimensional_index(i);
            if (xy[0] < N) {
                values[xy[1] * N + xy[0]] = bfloat(ga[i] + 0.f);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < ga.get_capacity(); ++i) {
        if (ga.is_valid_element(i)) {
            auto xy = ga.get_multidimensional_index(i);
            if (xy[0] >= N) {
                float v = values[xy[1] * N + xy[0] - N];
                out[(r + xy[1]) * n + c + xy[0] - N] = bfloat(rounded(v / (1 + exp(-v))) * rounded(ga[i] + 0.f));
            }
        }
    }
}

// Four SIMD groups share a 32 x 64 weight panel, never a dense device matrix.
// Each group accumulates 16 x 32 outputs in FP32, including partial row tiles.
kernel void tensor_image_q4(device const bfloat* input [[buffer(0)]], device const uint* codes [[buffer(1)]],
                            device const bfloat* scales [[buffer(2)]], device const bfloat* biases [[buffer(3)]],
                            device const bfloat* bias [[buffer(4)]], device const bfloat* skip [[buffer(5)]],
                            device bfloat* out [[buffer(6)]], constant uint4& p [[buffer(7)]],
                            uint tile [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint stride = 72;
    threadgroup bfloat panel[32 * stride];
    uint m = p.x, k = p.y, n = p.z, cols = (n + 31) / 32;
    uint r = tile / cols * 64 + sg * 16, c = tile % cols * 32;
    uint y = ((lane / 4) & 4) + ((lane / 2) % 4), x = ((lane / 4) & 2) * 2 + (lane % 2) * 2;
    using BF = simdgroup_matrix<bfloat, 8, 8>;
    simdgroup_float8x8 acc[2][4];
    for (uint i = 0; i < 2; ++i) {
        for (uint j = 0; j < 4; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8>(0.f);
        }
    }
    for (uint base = 0; base < k; base += 64) {
        for (uint t = tid; t < 256; t += 128) {
            // Prefix and non-tile-aligned rows read the same offline panels.
            if (p.w & 16) {
                auto w = reinterpret_cast<device const bfloat*>(codes);
                for (uint j = 0; j < 8; ++j) {
                    panel[t / 8 * stride + t % 8 * 8 + j] = w[c * k + (base + t % 8 * 8 + j) * 32 + t / 8];
                }
                continue;
            }
            uint word;
            float s, b;
            if (p.w & 32) {
                uint group = (c / 32 * (k / 128) + base / 128) * 64 + t / 8 * 2 + base / 64 % 2;
                word = codes[group * 9 + t % 8];
                bfloat2 sb = as_type<bfloat2>(codes[group * 9 + 8]);
                s = sb.x;
                b = sb.y;
            } else {
                uint group = min(c + t / 8, n - 1) * (k / 64) + base / 64;
                word = codes[group * 8 + t % 8];
                s = scales[group];
                b = biases[group];
            }
            auto dst = reinterpret_cast<threadgroup bfloat4*>(panel + t / 8 * stride + t % 8 * 8);
            dst[0] = image_q4_unpack(word, s, b);
            dst[1] = image_q4_unpack(word >> 16, s, b);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
        for (uint d = 0; d < 64; d += 8) {
            BF a[2];
            for (uint i = 0; i < 2; ++i) {
                uint row = min(r + y + i * 8, m - 1);
                bfloat2 v = *reinterpret_cast<device const bfloat2*>(input + row * k + base + d + x);
                a[i].thread_elements()[0] = v.x;
                a[i].thread_elements()[1] = v.y;
            }
            for (uint j = 0; j < 4; ++j) {
                BF b;
                simdgroup_load(b, panel + j * 8 * stride + d, stride, ulong2(0), true);
                for (uint i = 0; i < 2; ++i) {
                    simdgroup_multiply_accumulate(acc[i][j], a[i], b, acc[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0; i < 2; ++i) {
        for (uint j = 0; j < 4; ++j) {
            for (uint z = 0; z < 2; ++z) {
                uint row = r + y + i * 8, col = c + x + j * 8 + z;
                if (row < m && col < n) {
                    uint idx = row * n + col;
                    float v = rounded(acc[i][j].thread_elements()[z] + ((p.w & 8) ? float(bias[col]) : 0.f));
                    out[idx] = bfloat(activate(v, p.w & 3) + ((p.w & 4) ? float(skip[idx]) : 0.f));
                }
            }
        }
    }
}

// DiT attention and MLP outputs. Each tile owns its residual elements in place.
#define GATED_ARGS                                                                                                     \
    device bfloat *input [[buffer(0)]], device bfloat *weights [[buffer(1)]], device const bfloat *gate [[buffer(2)]], \
        device bfloat *x [[buffer(3)]], constant uint4 &p [[buffer(7)]]                                                \
                                        ,                                                                              \
        uint tile [[threadgroup_position_in_grid]]
template <int K, int N>
kernel void tensor_gated_mpp(GATED_ARGS) {
    using namespace mpp::tensor_ops;
    constexpr int M = 64, cols = 4096 / N;
    const uint r = (tile / (cols * 4) * 4 + tile % 4) * M, c = tile / 4 % cols * N;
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
            uint col = c + xy[0], index = (r + xy[1]) * 4096 + col;
            // Preserve the projection store, gate and product rounding boundaries.
            float g = rounded(tanh(float(gate[p.x + col])));
            x[index] = bfloat(float(x[index]) + rounded(g * rounded(acc[i] + 0.f)));
        }
    }
}
template [[host_name("tensor_gated_mpp4096")]]
kernel void tensor_gated_mpp<4096, 64>(GATED_ARGS);
template [[host_name("tensor_gated_mpp12288")]]
kernel void tensor_gated_mpp<12288, 32>(GATED_ARGS);
#undef GATED_ARGS

// Bias-free BF16 SwiGLU. Keep both projection results local to the tile.
kernel void tensor_swiglu_mpp4096(device bfloat* input [[buffer(0)]], device bfloat* gate [[buffer(1)]],
                                  device bfloat* up [[buffer(2)]], device bfloat* output [[buffer(3)]],
                                  constant uint4& p [[buffer(7)]], uint tile [[threadgroup_position_in_grid]]) {
    using namespace mpp::tensor_ops;
    constexpr int K = 4096, M = 64, N = 32;
    // Neighboring groups reuse the same pair of weight panels for four row tiles.
    const uint cols = p.x / N, r = (tile / (cols * 4) * 4 + tile % 4) * M, c = tile / 4 % cols * N;
    constexpr auto desc = matmul2d_descriptor(M, N, K, false, true, false);
    using A = tensor<device bfloat, extents<int, K, M>, tensor_inline>;
    using B = tensor<device bfloat, extents<int, K, N>, tensor_inline>;
    A a(input + r * K, extents<int, K, M>{});
    B g(gate + c * K, extents<int, K, N>{});
    B u(up + p.y + c * K, extents<int, K, N>{});
    matmul2d<desc, execution_simdgroups<4>> op;
    auto lhs = op.template get_destination_cooperative_tensor<A, B, float>();
    auto rhs = op.template get_destination_cooperative_tensor<A, B, float>();
    op.run(a, g, lhs);
    op.run(a, u, rhs);
    for (uint i = 0; i < rhs.get_capacity(); ++i) {
        if (rhs.is_valid_element(i)) {
            auto xy = rhs.get_multidimensional_index(i);
            // Preserve both projection stores and the SiLU rounding before multiplication.
            float v = rounded(lhs[i] + 0.f);
            output[(r + xy[1]) * p.x + c + xy[0]] = bfloat(rounded(v / (1 + exp(-v))) * rounded(rhs[i] + 0.f));
        }
    }
}

inline float ordered_inverse_root(float mean) {
#pragma clang fp reassociate(off) contract(off)
    // Match FP32 sqrt followed by reciprocal, including the intermediate
    // rounding. Correct the Metal estimates using their FMA residuals.
    float root = precise::sqrt(mean);
    float inv = 1.f / root;
    root = fma(fma(-root, root, mean), 0.5f * inv, root);
    inv = 1.f / root;
    return fma(fma(-root, inv, 1.f), inv, inv);
}

// BF16 LayerNorm, following ATen CPU RowwiseMoments (moments_utils.h).
// Each group of 8 lanes handles 16 vectors. Merge four half-vectors
// sequentially per pair of chunks, then fold equal-size pairs as a tree.
kernel void
tensor_layer_mod_ordered(device const bfloat* x [[buffer(0)]], device const bfloat* gain [[buffer(1)]],
                         device bfloat* y [[buffer(2)]], constant uint4& p [[buffer(7)]],
                         uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
#pragma clang fp reassociate(off) contract(off)
    x += row * 4096;
    y += row * 4096;
    threadgroup float2 moments[256];
    float2 acc = 0;
    for (uint i = 0; i < 16; ++i) {
        float a = float(x[(tid / 8) * 128 + tid % 8 + i * 8]);
        float delta = a - acc.x;
        float n = float(i + 1);
        float inv = 1.f / n;
        inv = fma(fma(-n, inv, 1.f), inv, inv);
        acc.x = fma(delta, inv, acc.x);
        acc.y = fma(delta, a - acc.x, acc.y);
    }
    moments[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid % 16 < 4) {
        for (uint j = 1; j < 4; ++j) {
            float2 rhs = moments[tid + 4 * j];
            float d = rhs.x - acc.x;
            float step = d * (j == 1 ? 0.5f : j == 2 ? 0x1.555556p-2f : 0.25f);
            acc.x += step;
            acc.y = fma(d * float(16 * j), step, acc.y + rhs.y);
        }
        moments[tid] = acc;
    }
    for (uint stride = 16; stride < 256; stride *= 2) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid % (stride * 2) < 4) {
            float2 rhs = moments[tid + stride];
            float d = rhs.x - acc.x;
            acc.x += d * 0.5f;
            acc.y = fma(d * float(4 * stride), d * 0.5f, acc.y + rhs.y);
            moments[tid] = acc;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    acc = moments[0];
    for (uint j = 1; j < 4; ++j) {
        float2 rhs = moments[j];
        float c = j == 1 ? 0.5f : j == 2 ? 0x1.555556p-2f : 0.25f;
        float d = rhs.x - acc.x;
        acc.x = fma(d, c, acc.x);
        acc.y += fma(d * d * c, float(1024 * j), rhs.y);
    }
    float scale = ordered_inverse_root(acc.y / 4096.f + 1e-6f);
    for (uint i = tid; i < 4096; i += 256) {
        // Round both FP32 products before subtraction, including near cancellation.
        float z = rounded(float(x[i]) * scale - acc.x * scale);
        y[i] = bfloat(z * rounded(1.f + float(gain[p.x + i])));
    }
}

// Interleave 16 partial sums. The 4096-wide path first reduces 16
// independent 256-element blocks, then adds them in sequence.
kernel void tensor_rms_ordered(device const bfloat* x [[buffer(0)]], device const bfloat* gain [[buffer(1)]],
                               device bfloat* y [[buffer(2)]], constant uint4& p [[buffer(7)]],
                               uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                               uint tid [[thread_index_in_threadgroup]]) {
#pragma clang fp reassociate(off) contract(off)
    uint width = p.x;
    x += row * width;
    y += row * width;
    float sum = 0;
    threadgroup float blocks[256];
    if (width == 4096) {
        uint start = (tid / 16) * 256 + tid % 16;
        for (uint i = 0; i < 16; ++i) {
            float a = float(x[start + i * 16]);
            sum += a * a;
        }
        blocks[tid] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sum = 0;
        for (uint i = 0; i < 16; ++i) {
            sum += blocks[i * 16 + lane % 16];
        }
    } else {
        for (uint i = lane % 16; i < 128; i += 16) {
            float a = float(x[i]);
            sum += a * a;
        }
    }
    float partial = sum;
    for (ushort i = 4; i < 16; i += 4) {
        partial += simd_shuffle_xor(sum, i);
    }
    float total = simd_broadcast(partial, 0);
    for (ushort i = 1; i < 4; ++i) {
        total += simd_broadcast(partial, i);
    }
    float scale = ordered_inverse_root(total / float(width) + 1e-6f);
    for (uint i = tid; i < width; i += p.y) {
        y[i] = bfloat(rounded(float(x[i]) * scale) * float(gain[i]));
    }
}

// Contiguous BF16 rows. The modulation vector is shared by all rows in a block.
kernel void tensor_row_scale(device const bfloat* x [[buffer(0)]], device const bfloat* gain [[buffer(1)]],
                             device bfloat* y [[buffer(2)]], constant uint4& p [[buffer(7)]],
                             uint r [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    x += r * p.x;
    y += r * p.x;
    gain += p.y;
    float a = 0, v = 0;
    if (p.z) {
        for (uint i = l; i < p.x; i += 32) {
            a += float(x[i]);
        }
    }
    float mean = simd_sum(a) / p.x;
    for (uint i = l; i < p.x; i += 32) {
        float z = float(x[i]) - mean;
        v += z * z;
    }
    float s = rsqrt(simd_sum(v) / p.x + 1e-6f);
    for (uint i = l; i < p.x; i += 32) {
        float z = (float(x[i]) - mean) * s, g = float(gain[i]);
        y[i] = bfloat(p.z ? rounded(z) * rounded(1 + g) : p.w ? z * (1 + g) : rounded(z) * g);
    }
}
// Keep tensor_row_scale's strided FP32 sum and both BF16 rounding points.
// Adjacent rotary partners occupy neighboring lanes of the same SIMD group.
kernel void tensor_rms_rope128(device const bfloat* x [[buffer(0)]], device const bfloat* gain [[buffer(1)]],
                               device const float2* phase [[buffer(2)]], device bfloat* y [[buffer(3)]],
                               constant uint4& p [[buffer(7)]], uint r [[threadgroup_position_in_grid]],
                               uint l [[thread_index_in_simdgroup]]) {
    x += r * 128;
    y += r * 128;
    phase += (r / p.x) * 64;
    float z[4], v = 0;
#pragma unroll
    for (uint i = 0; i < 4; ++i) {
        z[i] = float(x[l + i * 32]);
        v += z[i] * z[i];
    }
    float s = rsqrt(simd_sum(v) / 128.f + 1e-6f);
#pragma unroll
    for (uint i = 0; i < 4; ++i) {
        uint j = l + i * 32;
        float u = rounded(rounded(z[i] * s) * float(gain[j]));
        float partner = simd_shuffle_xor(u, 1);
        float2 cs = phase[j / 2];
        y[j] = bfloat((l & 1) ? u * cs.x + partner * cs.y : u * cs.x - partner * cs.y);
    }
}
// One SIMD group owns eight query rows. Four groups reuse a 32-row KV tile.
// Keep the prefix and image on separate tile boundaries for online softmax.
kernel void
tensor_prefix_sdpa128_mma(device bfloat* q [[buffer(0)]], device bfloat* k [[buffer(1)]],
                          device bfloat* v [[buffer(2)]], device bfloat* pk [[buffer(3)]],
                          device bfloat* pv [[buffer(4)]], device bfloat* out [[buffer(5)]],
                          constant uint4& p [[buffer(7)]], uint tile [[threadgroup_position_in_grid]],
                          uint sg [[simdgroup_index_in_threadgroup]], uint tid [[thread_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;
    constexpr int M = 8, N = 32, H = 128, groups = 4;
    const uint tiles = p.w / (M * groups), head = tile / tiles;
    const uint first = (tile % tiles * groups + sg) * M;
    const uint qs = p.x * H, ks = p.y * H, off = head / (p.x / p.y) * H;
    alignas(16) threadgroup bfloat key[N * H], value[N * H];
    constexpr auto qkDesc = matmul2d_descriptor(M, N, H, false, true, false);
    constexpr auto pvDesc =
        matmul2d_descriptor(M, H, N, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qkDesc, execution_simdgroups<1>> qk;
    matmul2d<pvDesc, execution_simdgroups<1>> pvOp;
    auto query = qk.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    for (uint j = 0; j < query.get_capacity(); ++j) {
        auto xy = query.get_multidimensional_index(j);
        query[j] = q[(first + xy[1]) * qs + head * H + xy[0]];
    }
    auto keys = tensor(key, extents<int, H, N>{}, array<int, 2>{1, H});
    auto vals = tensor(value, extents<int, H, N>{}, array<int, 2>{1, H});
    auto scores = qk.get_destination_cooperative_tensor<decltype(query), decltype(keys), float>();
    auto prob = pvOp.get_left_input_cooperative_tensor<float, bfloat, float>();
    auto acc = pvOp.get_destination_cooperative_tensor<decltype(prob), decltype(vals), float>();
    for (uint j = 0; j < acc.get_capacity(); ++j) {
        acc[j] = 0.f;
    }
    float peak = -INFINITY, mass = 0;
    const uint padded = (p.z + N - 1) / N * N;
    for (uint base = 0; base < padded + p.w; base += N) {
        const bool prefix = base < padded;
        const uint count = prefix ? p.z : p.w, start = prefix ? base : base - padded;
        // Image tiles are complete. Only a partial conditioning tile needs
        // staging so that MPP never loads beyond the prefix allocation.
        const bool tail = start + N > count;
        device bfloat* kb = (prefix ? pk : k) + start * ks + off;
        device bfloat* vb = (prefix ? pv : v) + start * ks + off;
        if (tail) {
            for (uint j = tid; j < N * H / 8; j += 32 * groups) {
                uint src = min(j / 16, count - start - 1) * ks + (j % 16) * 8;
                reinterpret_cast<threadgroup uint4*>(key)[j] = *reinterpret_cast<device uint4*>(kb + src);
                reinterpret_cast<threadgroup uint4*>(value)[j] = *reinterpret_cast<device uint4*>(vb + src);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            qk.run(query, keys, scores);
        } else {
            auto kd = tensor(kb, extents<int, H, N>{}, array<int, 2>{1, int(ks)});
            qk.run(query, kd, scores);
        }
        float next = peak;
        for (uint j = 0; j < scores.get_capacity(); ++j) {
            const uint row = start + scores.get_multidimensional_index(j)[0];
            scores[j] = row < count ? scores[j] * rsqrt(128.f) : -INFINITY;
            next = max(next, scores[j]);
        }
        // For M=8, four lanes (xor 1 and 8) share a row of the 8x8 fragments.
        next = max(next, simd_shuffle_xor(next, 1));
        next = max(next, simd_shuffle_xor(next, 8));
        float scale = exp(peak - next), sum = 0;
        for (uint j = 0; j < scores.get_capacity(); ++j) {
            scores[j] = exp(scores[j] - next);
            if (j % 2 == 1) {
                sum += scores[j - 1] + scores[j];
            }
        }
        sum += simd_shuffle_xor(sum, 1);
        sum += simd_shuffle_xor(sum, 8);
        mass = mass * scale + sum;
        peak = next;
        if (simd_any(scale != 1.f)) {
            for (uint j = 0; j < acc.get_capacity(); ++j) {
                acc[j] *= scale;
            }
        }
        prob = pvOp.get_left_input_cooperative_tensor<float, bfloat, float>(scores);
        if (tail) {
            pvOp.run(prob, vals, acc);
        } else {
            auto vd = tensor(vb, extents<int, H, N>{}, array<int, 2>{1, int(ks)});
            pvOp.run(prob, vd, acc);
        }
    }
    for (uint j = 0; j < acc.get_capacity(); ++j) {
        auto xy = acc.get_multidimensional_index(j);
        out[(first + xy[1]) * qs + head * H + xy[0]] = bfloat(acc[j] / mass);
    }
}
kernel void tensor_gate_rows(device bfloat* x [[buffer(0)]], device const bfloat* v [[buffer(1)]],
                             device const bfloat* gate [[buffer(2)]], constant uint4& p [[buffer(7)]],
                             uint i [[thread_position_in_grid]]) {
    float a = x[i];
    if (p.x == 6) {
        x[i] = gate[as_type<ushort>(x[i])];
    } else if (p.x == 4) {
        ushort code = as_type<ushort>(x[i]);
        x[i] = bfloat(float(gate[code]) * float(v[i]));
    } else if (p.x == 0 || p.x == 1) {
        x[i] = bfloat(rounded(a / (1 + exp(-a))) * (p.x ? float(v[i]) : 1.f));
    } else if (p.x == 5) {
        // Preserve the BF16 product before adding the residual, even under contraction.
        float g = rotary_bf16(tanh(float(gate[p.y + i % p.z])));
        x[i] = bfloat(a + rotary_bf16(g * float(v[i])));
    } else if (p.x == 2) {
        x[i] = bfloat(a + rounded(rounded(tanh(float(gate[p.y + i % p.z]))) * float(v[i])));
    } else {
        x[i + p.y] = bfloat(float(x[i + p.y]) + float(v[i]));
    }
}
kernel void tensor_axis_rotate(device bfloat* x [[buffer(0)]], device const float2* phase [[buffer(1)]],
                               constant uint4& p [[buffer(7)]], uint i [[thread_position_in_grid]]) {
    uint j = i % p.x, a = (i - j) * 2 + (p.z ? j : 2 * j), b = a + (p.z ? p.x : 1);
    float2 cs = phase[i / (p.x * p.y) * p.x + j];
    float u = x[a], v = x[b];
    if (p.w == 2) {
#pragma clang fp contract(off)
        // ARM complex multiplication rounds the imaginary component's
        // product first, then accumulates the real component using FMA.
        x[a] = bfloat(fma(u, cs.x, -(v * cs.y)));
        x[b] = bfloat(fma(u, cs.y, v * cs.x));
        return;
    }
    if (p.w) {
        // Match BF16 rotary embeddings and the two products before the sum.
        float c = rotary_bf16(cs.x), s = rotary_bf16(cs.y);
        x[a] = bfloat(rotary_bf16(u * c) - rotary_bf16(v * s));
        x[b] = bfloat(rotary_bf16(v * c) + rotary_bf16(u * s));
        return;
    }
    x[a] = bfloat(u * cs.x - v * cs.y);
    x[b] = bfloat(v * cs.x + u * cs.y);
}
// Keep the interleaved FP32 dot products and horizontal order of ARM BF16 GEMM.
inline void
store_dot32(float4 acc, device const bfloat* residual, device bfloat* output, uint4 p, uint row, uint col, uint lane) {
    acc += simd_shuffle_xor(acc, 16);
    acc += simd_shuffle_xor(acc, 8);
    acc += simd_shuffle_xor(acc, 4);
    acc += simd_shuffle_xor(acc, 1);
    acc += simd_shuffle_xor(acc, 2);
    if (lane == 0) {
        for (uint j = 0; j < 4 && row + j < p.x; ++j) {
            uint index = (row + j) * p.z + col;
            // Match separate BF16 projection and residual stores in one dispatch.
            output[index] = p.w ? bfloat(rounded(acc[j]) + float(residual[index])) : bfloat(acc[j]);
        }
    }
}

kernel void tensor_bf16_dot32(device const bfloat* input [[buffer(0)]], device const bfloat* weight [[buffer(1)]],
                              device const bfloat* residual [[buffer(3)]], device bfloat* output [[buffer(2)]],
                              constant uint4& p [[buffer(7)]], uint group [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
    uint row = group / p.z * 4, col = group % p.z;
    float4 acc = 0;
    for (uint k = lane; k < p.y; k += 32) {
        uint idx = col * p.y + k;
        float w = float(weight[idx]);
        for (uint j = 0; j < 4; ++j) {
            acc[j] = fma(float(input[min(row + j, p.x - 1) * p.y + k]), w, acc[j]);
        }
    }
    store_dot32(acc, residual, output, p, row, col, lane);
}

// Interleave four rows so each lane reads four adjacent BF16 values per K.
kernel void tensor_pack_rows4(device const bfloat* x [[buffer(0)]], device bfloat4* y [[buffer(1)]],
                              constant uint4& p [[buffer(7)]], uint i [[thread_position_in_grid]]) {
    uint k = p.y, start = (i / k) * 4 * k + i % k;
    y[i] = bfloat4(x[start], x[start + k], x[start + 2 * k], x[start + 3 * k]);
}

// Each G64 supplies two consecutive K iterations for each tile.
// Round each decoded weight to BF16 before the two ordered FP32 FMAs.
#define Q4_DOT32_ARGS                                                                                                  \
    device const bfloat *input [[buffer(0)]], device const uint *weight [[buffer(1)]],                                 \
        device const bfloat *scales [[buffer(4)]], device const bfloat *biases [[buffer(5)]],                          \
        device const bfloat *residual [[buffer(3)]], device bfloat *output [[buffer(2)]],                              \
        constant uint4 &p [[buffer(7)]], uint group [[threadgroup_position_in_grid]]                                   \
                                         ,                                                                             \
        uint lane [[thread_index_in_simdgroup]]
template <uint cols, bool packed = false, uint rows = 8>
kernel void image_q4_dot32(Q4_DOT32_ARGS) {
    // Packed rows favor adjacent column pairs. The ordinary paired
    // layout instead reuses the same weights across neighboring groups.
    constexpr bool reuse_weights = cols == 2 && !packed;
    const uint tiles = (p.z + cols - 1) / cols;
    uint row = reuse_weights ? group % (p.x / rows) * rows : group / tiles * rows;
    uint col = reuse_weights ? group / (p.x / rows) * cols : group % tiles * cols;
    float4 acc[cols][rows / 4] = {};
    uint shift = (lane % 8) * 4;
    for (uint base = 0; base < p.y; base += 64) {
        float2 w[cols];
#pragma unroll
        for (uint c = 0; c < cols; ++c) {
            // Keep the last incomplete triple in bounds. Only valid columns are stored.
            uint column = cols == 3 ? min(col + c, p.z - 1) : col + c;
            uint g = (column * p.y + base) / 64;
            device const uint* codes = weight + g * 8 + lane / 8;
            float scale = float(scales[g]), bias = float(biases[g]);
            w[c].x = rounded(fma(float((codes[0] >> shift) & 15), scale, bias));
            w[c].y = rounded(fma(float((codes[4] >> shift) & 15), scale, bias));
        }
        if constexpr (packed && rows == 16) {
            // Reuse the decoded columns across four vectors of rows.
            // Keep both FMAs in K order and the same lane reduction as the 8-row kernel.
#pragma unroll
            for (uint j = 0; j < rows / 4; ++j) {
                auto v = reinterpret_cast<device const bfloat4*>(input) + (row / 4 + j) * p.y + base + lane;
                float4 x = float4(v[0]), y = float4(v[32]);
#pragma unroll
                for (uint c = 0; c < cols; ++c) {
                    acc[c][j] = fma(y, float4(w[c].y), fma(x, float4(w[c].x), acc[c][j]));
                }
            }
        } else {
#pragma unroll
            for (uint j = 0; j < rows; ++j) {
                uint r = cols == 2 ? row + j : min(row + j, p.x - 1);
                uint i = (packed ? r / 4 : r) * p.y + base + lane;
                auto vectors = reinterpret_cast<device const bfloat4*>(input);
                float x = packed ? float(vectors[i][j % 4]) : float(input[i]);
                float y = packed ? float(vectors[i + 32][j % 4]) : float(input[i + 32]);
#pragma unroll
                for (uint c = 0; c < cols; ++c) {
                    float v = fma(x, w[c].x, acc[c][j / 4][j % 4]);
                    acc[c][j / 4][j % 4] = fma(y, w[c].y, v);
                }
            }
        }
    }
#pragma unroll
    for (uint c = 0; c < cols; ++c)
#pragma unroll
        for (uint j = 0; j < rows / 4; ++j) {
            if (cols != 3 || col + c < p.z) {
                store_dot32(acc[c][j], residual, output, p, row + j * 4, col + c, lane);
            }
        }
}
template [[host_name("tensor_q4_dot32")]]
kernel void image_q4_dot32<1>(Q4_DOT32_ARGS);
template [[host_name("tensor_q4_dot32_x2")]]
kernel void image_q4_dot32<2>(Q4_DOT32_ARGS);
template [[host_name("tensor_q4_dot32_rows4")]]
kernel void image_q4_dot32<2, true>(Q4_DOT32_ARGS);
template [[host_name("tensor_q4_dot32_m16")]]
kernel void image_q4_dot32<3, true, 16>(Q4_DOT32_ARGS);
#undef Q4_DOT32_ARGS

// In each 256-wide stripe, chain i visits i, i+32, ..., i+224.
// Lay out the 8x8 fragments in MMA order, transposing only the weights.
kernel void tensor_dot32_pack_a(device const bfloat* x [[buffer(0)]], device bfloat* out [[buffer(1)]],
                                constant uint4& p [[buffer(7)]], uint i [[thread_position_in_grid]]) {
    uint row = i / p.y, chain = i % 32, step = i / 32 % 8;
    uint tile = row / 8 * p.y * 8 + (i % p.y / 256) * 2048;
    out[tile + chain * 64 + row % 8 * 8 + step] = row < p.x ? x[i] : bfloat(0.f);
}

inline uint dot32_weight_index(uint i, uint k) {
    uint col = i / k, chain = i % 32, step = i / 32 % 8;
    uint tile = col / 8 * k * 8 + (i % k / 256) * 2048;
    return tile + chain * 64 + step * 8 + col % 8;
}

kernel void tensor_bf16_dot32_pack_b(device const ushort* w [[buffer(0)]], device ushort* out [[buffer(1)]],
                                     constant uint4& p [[buffer(7)]], uint i [[thread_position_in_grid]]) {
    out[dot32_weight_index(i, p.y)] = w[i];
}

kernel void tensor_q4_dot32_pack_b(device const uint* w [[buffer(0)]], device const bfloat* scales [[buffer(1)]],
                                   device const bfloat* biases [[buffer(2)]], device bfloat* out [[buffer(3)]],
                                   constant uint4& p [[buffer(7)]], uint i [[thread_position_in_grid]]) {
    float q = float((w[i / 8] >> (i % 8 * 4)) & 15u);
    out[dot32_weight_index(i, p.y)] = bfloat(fma(q, float(scales[i / 64]), float(biases[i / 64])));
}

// For long inputs each SIMD owns four of the 32 independent dot chains.
// Fold XOR 16 and 8 in registers, then XOR 4, 1, 2 across SIMD groups.
template <uint Groups, bool RowPair, uint Columns, bool SwiGLU>
inline void dot32_mma_tile(device const bfloat2* a, device const bfloat2* b, device bfloat2* out, constant uint4& p,
                           uint tile, uint l, uint sg, device const bfloat2* gate, device const bfloat* table,
                           threadgroup float2 (*parts)[RowPair ? 2 * Columns : Columns][32]) {
#pragma clang fp reassociate(off) contract(off)
    using BF = simdgroup_matrix<bfloat, 8, 8>;
    uint y = ((l / 4) & 4) + ((l / 2) % 4), u = ((l / 4) & 2) * 2 + (l % 2) * 2;
    // The square tile reuses each weight fragment for two sets of eight rows.
    // Keep the two left fragments in registers and stream the right fragments.
    constexpr uint fragments = RowPair ? 2 * Columns : Columns;
    static_assert(!RowPair || Groups == 8);
    static_assert(Columns == 2 || (RowPair && Columns == 3));
    uint col = tile / (p.x / 8) * 16, row = tile % (p.x / 8) * 8;
    if constexpr (Columns == 3) {
        // Wide gate/up matrices reuse three columns of fragments per row pair.
        col = tile / (p.x / 16) * 24;
        row = tile % (p.x / 16) * 16;
    } else if constexpr (RowPair) {
        col = tile / 8 % (p.z / 16) * 16;
        row = tile / (p.z / 2) * 128 + tile % 8 * 16;
    } else if (Groups == 8 && p.x == 4096) {
        // Reuse a 128-row activation stripe across output columns.
        col = (tile / 16 % (p.z / 16)) * 16;
        row = tile / p.z * 128 + tile % 16 * 8;
    }
    simdgroup_float8x8 sums[32 / Groups][fragments];
    for (uint i = 0; i < 32 / Groups; ++i) {
        for (uint c = 0; c < fragments; ++c) {
            sums[i][c] = make_filled_simdgroup_matrix<float, 8>(0.f);
        }
    }
    constexpr uint unroll_count = RowPair ? 1 : 4;
#pragma unroll unroll_count
    for (uint base = 0; base < p.y; base += 256) {
#pragma unroll
        for (uint i = 0; i < 32 / Groups; ++i) {
            uint offset = base * 4 + (sg + i * Groups) * 32 + y * 4 + u / 2;
            BF left, lower;
            auto x = a[row * p.y / 2 + offset];
            left.thread_elements()[0] = x.x;
            left.thread_elements()[1] = x.y;
            if constexpr (RowPair) {
                auto z = a[(row + 8) * p.y / 2 + offset];
                lower.thread_elements()[0] = z.x;
                lower.thread_elements()[1] = z.y;
            }
#pragma unroll
            for (uint c = 0; c < Columns; ++c) {
                BF right;
                auto w = b[(col + 8 * c) * p.y / 2 + offset];
                right.thread_elements()[0] = w.x;
                right.thread_elements()[1] = w.y;
                simdgroup_multiply_accumulate(sums[i][c], left, right, sums[i][c]);
                if constexpr (RowPair) {
                    simdgroup_multiply_accumulate(sums[i][c + Columns], lower, right, sums[i][c + Columns]);
                }
            }
        }
    }
#pragma unroll
    for (uint c = 0; c < fragments; ++c) {
        float2 v[32 / Groups];
#pragma unroll
        for (uint i = 0; i < 32 / Groups; ++i) {
            auto e = sums[i][c].thread_elements();
            v[i] = float2(e[0], e[1]);
        }
        if constexpr (Groups == 8) {
            parts[sg][c][l] = (v[0] + v[2]) + (v[1] + v[3]);
        } else {
            parts[sg][c][l] = v[0] + v[1];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if constexpr (Groups == 16) {
        if (sg < 8) {
            uint c = sg % 2, i = sg / 2;
            parts[i][c][l] = (parts[i][c][l] + parts[i + 8][c][l]) + (parts[i + 4][c][l] + parts[i + 12][c][l]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (sg < fragments && row + y + sg / Columns * 8 < p.w) {
        float2 v[4];
#pragma unroll
        for (uint i = 0; i < 4; ++i) {
            v[i] = parts[i][sg][l];
            if constexpr (Groups == 8) {
                v[i] += parts[i + 4][sg][l];
            }
        }
        float2 total = (v[0] + v[1]) + (v[2] + v[3]);
        uint r = row + y + sg / Columns * 8, c = col + sg % Columns * 8 + u;
        uint idx = (r * p.z + c) / 2;
        if constexpr (SwiGLU) {
            // Round up and SiLU separately, then write the rounded product
            // in the down projection's dot32 activation layout.
            ushort2 codes = as_type<ushort2>(gate[idx]);
            float2 act = float2(table[codes.x], table[codes.y]);
            bfloat2 value = bfloat2(act * float2(bfloat2(total)));
            uint pos = r / 8 * p.z * 8 + c / 256 * 2048 + c % 32 * 64 + r % 8 * 8 + c / 32 % 8;
            auto dst = reinterpret_cast<device bfloat*>(out);
            dst[pos] = value.x;
            dst[pos + 64] = value.y;
        } else {
            out[idx] = bfloat2(total);
        }
    }
}
template <uint Groups, bool RowPair = false, uint Columns = 2>
kernel void tensor_dot32_mma_impl(device const bfloat2* a [[buffer(0)]], device const bfloat2* b [[buffer(1)]],
                                  device bfloat2* out [[buffer(2)]], constant uint4& p [[buffer(7)]],
                                  uint tile [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float2 parts[Groups][RowPair ? 2 * Columns : Columns][32];
    dot32_mma_tile<Groups, RowPair, Columns, false>(a, b, out, p, tile, l, sg, nullptr, nullptr, parts);
}
kernel void
tensor_dot32_mma_swiglu_pack(device const bfloat2* a [[buffer(0)]], device const bfloat2* b [[buffer(1)]],
                             device bfloat2* out [[buffer(2)]], device const bfloat2* gate [[buffer(3)]],
                             device const bfloat* table [[buffer(4)]], constant uint4& p [[buffer(7)]],
                             uint tile [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float2 parts[8][6][32];
    dot32_mma_tile<8, true, 3, true>(a, b, out, p, tile, l, sg, gate, table, parts);
}
#define DOT32_ARGS device const bfloat2*, device const bfloat2*, device bfloat2*, constant uint4&, uint, uint, uint
template [[host_name("tensor_dot32_mma")]]
kernel void tensor_dot32_mma_impl<16>(DOT32_ARGS);
template [[host_name("tensor_dot32_mma_8sg")]]
kernel void tensor_dot32_mma_impl<8>(DOT32_ARGS);
template [[host_name("tensor_dot32_mma_16x16")]]
kernel void tensor_dot32_mma_impl<8, true>(DOT32_ARGS);
template [[host_name("tensor_dot32_mma_16x24")]]
kernel void tensor_dot32_mma_impl<8, true, 3>(DOT32_ARGS);
#undef DOT32_ARGS

// Same range reduction and Horner order as image21_vae_audit.hpp.
inline float image_activation_exp(float x) {
#pragma clang fp reassociate(off) contract(off)
    if (abs(x) > 87.f) {
        return precise::exp(x);
    }
    float n = rint(x * as_type<float>(0x3fb8aa3bu));
    float r = fma(n, as_type<float>(0xb5bfbe8eu), fma(n, as_type<float>(0xbf317200u), x));
    float a = as_type<float>(0x39502bdau);
    a = fma(a, r, as_type<float>(0x3ab696c9u));
    a = fma(a, r, as_type<float>(0x3c0888a6u));
    a = fma(a, r, as_type<float>(0x3d2aaa7au));
    a = fma(a, r, as_type<float>(0x3e2aaaabu));
    a = fma(a, r, as_type<float>(0x3f000000u));
    return ldexp(1.f + fma(a, r * r, r), int(n));
}

// Range reduction and cubic coefficients follow PyTorch ATen's ARM
// Vectorized<float>::fexp_u20 (vec128_float_neon.h). Inputs are <= 0,
// including -inf in masked lanes. Keep the denominator in FP32.
inline float2 short_sdpa_exp(float2 x) {
    float2 n = round(max(x, -88.f) * 0x1.715476p+0f);
    float2 r = fma(n, -0x1.62e43p-1f, max(x, -88.f));
    float2 poly = fma(r * r, fma(r, 0x1.5592ecp-3f, 0x1.017d34p-1f), 1.f + r);
    return select(poly * exp2(n), float2(0.f), x < -0x1.5ebb82p+6f);
}
// Short ARM-compatible SDPA. A lane owns one key per 32-key panel.
// The scalar exponential tail depends on the physical width, not the causal end.
kernel void tensor_sdpa128_ordered(device const bfloat4* q [[buffer(0)]], device const bfloat4* k [[buffer(1)]],
                                   device const bfloat4* v [[buffer(2)]], device const uint* ends [[buffer(3)]],
                                   device bfloat4* out [[buffer(4)]], device const bfloat4* pk [[buffer(5)]],
                                   device const bfloat4* pv_cache [[buffer(6)]], constant uint4& p [[buffer(7)]],
                                   uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
#pragma clang fp reassociate(off) contract(off)
    uint cached = p.w >> 1;
    uint count = cached + ends[row / p.x], kv = row % p.x / (p.x / p.y);
    float4 scores = -INFINITY;
    for (uint j = lane; j < count; j += 32) {
        device const bfloat4* keys = j < cached ? pk : k;
        uint base = ((j < cached ? j : j - cached) * p.y + kv) * 32;
        float4 dot4 = 0;
        for (uint t = 0; t < 32; ++t) {
            dot4 += float4(q[row * 32 + t]) * float4(keys[base + t]);
        }
        scores[j / 32] = (dot4.x + dot4.y + dot4.z + dot4.w) * 0.08838834764831845f;
    }
    float4 delta = scores - simd_max(max(max(scores.x, scores.y), max(scores.z, scores.w)));
    float4 w = float4(short_sdpa_exp(delta.xy), short_sdpa_exp(delta.zw));
    // Two FP32 vectors accumulate independently. Merge an extra complete
    // four-score vector into the low half before folding the two vectors.
    uint pairs = p.z / 8 * 8;
    uint tail = p.w ? p.z / 4 * 4 : pairs;
    // A one-ULP error in a scalar tail weight can cross a BF16 midpoint
    // before PV. Use the same ordered exponential as the FP32 decoder.
    for (uint j = tail; j < count; ++j) {
        if (lane == j % 32) {
            w[j / 32] = image_activation_exp(delta[j / 32]);
        }
    }
    float sum = 0;
    for (uint j = 0; j < pairs; j += 8) {
        sum += simd_shuffle(w[j / 32], ushort(j % 32 + lane % 8));
    }
    if (tail > pairs) {
        float extra = simd_shuffle(w[pairs / 32], ushort(pairs % 32 + lane % 4));
        if ((lane & 4) == 0) {
            sum += extra;
        }
    }
    sum += simd_shuffle_xor(sum, 4);
    sum += simd_shuffle_xor(sum, 2);
    sum += simd_shuffle_xor(sum, 1);
    for (uint j = tail; j < count; ++j) {
        sum += simd_broadcast(w[j / 32], j % 32);
    }

    for (uint i = 0; i < 4; ++i) {
        w[i] = rotary_bf16(w[i]);
    }
    float4 pv[4] = {};
    // ATen's four-way dot adds the scalar remainder to accumulator zero.
    // Masked keys still occupy columns in the physical GEMM reduction.
    const uint pv_end = p.z / 4 * 4;
    for (uint j = 0; j < count; ++j) {
        device const bfloat4* values = j < cached ? pv_cache : v;
        uint base = ((j < cached ? j : j - cached) * p.y + kv) * 32;
        pv[j < pv_end ? j % 4 : 0] += simd_broadcast(w[j / 32], j % 32) * float4(values[base + lane]);
    }
    float4 acc = pv[0] + pv[1] + pv[2] + pv[3];
    float inv = 1.f / sum;
    inv = fma(fma(-sum, inv, 1.f), inv, inv);
    out[row * 32 + lane] = bfloat4(acc * inv);
}

// Match the ARM scalar expf approximation used for panel rescaling
// and the last 0–3 keys. Split 2^(i/128) so the final FP32 rounding
// includes the low bits of the table entry.
constant float2 sdpa_exp_table[128] = {
    float2(1.000000000e+00f, 0.000000000e+00f),  float2(1.005429864e+00f, 3.718305419e-08f),
    float2(1.010889292e+00f, -5.711605189e-09f), float2(1.016378284e+00f, 3.141028171e-08f),
    float2(1.021897197e+00f, -4.811559773e-08f), float2(1.027445912e+00f, 3.675761873e-08f),
    float2(1.033024907e+00f, -2.809089317e-08f), float2(1.038634062e+00f, 4.014802424e-08f),
    float2(1.044273734e+00f, 4.833470135e-08f),  float2(1.049944043e+00f, 4.264120235e-08f),
    float2(1.055645227e+00f, -4.907169382e-08f), float2(1.061377168e+00f, 5.958754090e-08f),
    float2(1.067140460e+00f, -5.933751956e-08f), float2(1.072934866e+00f, 1.574437469e-09f),
    float2(1.078760743e+00f, 5.461594554e-08f),  float2(1.084618330e+00f, 3.221147815e-08f),
    float2(1.090507746e+00f, -1.307754016e-08f), float2(1.096429110e+00f, -2.775698738e-08f),
    float2(1.102382541e+00f, 4.260502107e-08f),  float2(1.108368397e+00f, 1.496464552e-08f),
    float2(1.114386797e+00f, -5.435540151e-08f), float2(1.120437741e+00f, 1.113000470e-08f),
    float2(1.126521587e+00f, 3.123641568e-08f),  float2(1.132638574e+00f, -5.404782621e-08f),
    float2(1.138788581e+00f, 5.386222135e-08f),  float2(1.144972086e+00f, 5.847904538e-08f),
    float2(1.151189208e+00f, 2.192228199e-08f),  float2(1.157440066e+00f, 7.296165672e-09f),
    float2(1.163724899e+00f, -4.051441471e-08f), float2(1.170043826e+00f, -5.641996026e-08f),
    float2(1.176396966e+00f, 2.566975144e-08f),  float2(1.182784677e+00f, 3.443252217e-08f),
    float2(1.189207077e+00f, 3.797635384e-08f),  float2(1.195664406e+00f, -1.378292658e-08f),
    float2(1.202156782e+00f, -5.069756548e-08f), float2(1.208684325e+00f, -1.591619059e-09f),
    float2(1.215247393e+00f, -3.267394999e-08f), float2(1.221845984e+00f, 4.851383428e-08f),
    float2(1.228480577e+00f, -4.136200205e-08f), float2(1.235151052e+00f, 1.146195783e-08f),
    float2(1.241857767e+00f, 4.496838146e-08f),  float2(1.248600960e+00f, 1.741137279e-08f),
    float2(1.255380750e+00f, 7.322237483e-09f),  float2(1.262197375e+00f, -2.490329565e-08f),
    float2(1.269050956e+00f, 1.419333318e-09f),  float2(1.275941730e+00f, 4.885079874e-08f),
    float2(1.282870054e+00f, -3.816621685e-08f), float2(1.289835930e+00f, -5.646393975e-08f),
    float2(1.296839595e+00f, -4.018999378e-08f), float2(1.303881288e+00f, -2.238283225e-08f),
    float2(1.310961246e+00f, -3.496571410e-08f), float2(1.318079591e+00f, 1.046863973e-08f),
    float2(1.325236678e+00f, -3.496373280e-08f), float2(1.332432508e+00f, 3.861453357e-08f),
    float2(1.339667559e+00f, -3.461674103e-08f), float2(1.346941829e+00f, -4.249477636e-08f),
    float2(1.354255557e+00f, -1.012334905e-08f), float2(1.361608982e+00f, 3.855204311e-08f),
    float2(1.369002461e+00f, -3.845882013e-08f), float2(1.376435995e+00f, -2.434739854e-08f),
    float2(1.383909941e+00f, -5.875577247e-08f), float2(1.391424417e+00f, -4.172380130e-08f),
    float2(1.398979664e+00f, 8.689434283e-09f),  float2(1.406576037e+00f, -4.358790595e-08f),
    float2(1.414213538e+00f, 2.420323431e-08f),  float2(1.421892643e+00f, -4.080568794e-08f),
    float2(1.429613352e+00f, -1.342992939e-08f), float2(1.437376022e+00f, -2.488988482e-08f),
    float2(1.445180774e+00f, 3.324200026e-08f),  float2(1.453027964e+00f, 3.221074696e-08f),
    float2(1.460917830e+00f, -3.628657708e-08f), float2(1.468850374e+00f, 5.911518008e-08f),
    float2(1.476826191e+00f, -4.500898698e-08f), float2(1.484845161e+00f, 4.434764111e-09f),
    float2(1.492907763e+00f, -3.423620099e-08f), float2(1.501014113e+00f, -4.379978291e-08f),
    float2(1.509164453e+00f, -2.495937257e-08f), float2(1.517359018e+00f, 2.287240908e-08f),
    float2(1.525598168e+00f, -1.762856949e-08f), float2(1.533882022e+00f, -2.406303579e-08f),
    float2(1.542210817e+00f, 8.070904611e-09f),  float2(1.550584912e+00f, -3.461510989e-08f),
    float2(1.559004426e+00f, -2.576466551e-08f), float2(1.567469597e+00f, 4.310276003e-08f),
    float2(1.575980902e+00f, -5.661025315e-08f), float2(1.584538221e+00f, 4.389324082e-08f),
    float2(1.593142152e+00f, -4.903135675e-10f), float2(1.601792812e+00f, -5.666471870e-08f),
    float2(1.610490322e+00f, 9.836217174e-09f),  float2(1.619235158e+00f, -2.277175004e-08f),
    float2(1.628027439e+00f, -1.726008381e-08f), float2(1.636867404e+00f, 4.578289459e-08f),
    float2(1.645755529e+00f, -5.124972158e-08f), float2(1.654691815e+00f, -4.772008744e-08f),
    float2(1.663676620e+00f, -3.920298774e-08f), float2(1.672710180e+00f, -6.409961451e-10f),
    float2(1.681792855e+00f, -2.475532734e-08f), float2(1.690924764e+00f, 3.558980088e-08f),
    float2(1.700106382e+00f, -2.865147164e-08f), float2(1.709337711e+00f, 5.176623441e-08f),
    float2(1.718619347e+00f, -4.849617441e-08f), float2(1.727951288e+00f, -5.726142893e-08f),
    float2(1.737333894e+00f, -5.850223372e-08f), float2(1.746767402e+00f, -1.549608242e-08f),
    float2(1.756252170e+00f, -9.235770371e-09f), float2(1.765788436e+00f, -2.701394664e-12f),
    float2(1.775376439e+00f, 5.343197773e-08f),  float2(1.785016656e+00f, -4.460300107e-08f),
    float2(1.794709086e+00f, -1.141504469e-08f), float2(1.804454207e+00f, -3.961372519e-08f),
    float2(1.814252138e+00f, 3.736258147e-08f),  float2(1.824103355e+00f, 2.999933857e-08f),
    float2(1.834008098e+00f, -1.123927817e-08f), float2(1.843966603e+00f, -3.432048779e-08f),
    float2(1.853979111e+00f, 1.436561203e-08f),  float2(1.864046097e+00f, -4.840396883e-08f),
    float2(1.874167681e+00f, -4.663005648e-08f), float2(1.884344220e+00f, -4.112910346e-08f),
    float2(1.894575953e+00f, 2.810338406e-08f),  float2(1.904863358e+00f, -1.572627117e-08f),
    float2(1.915206552e+00f, 9.845328552e-09f),  float2(1.925605893e+00f, 5.050105423e-08f),
    float2(1.936061740e+00f, 5.357072452e-08f),  float2(1.946574450e+00f, -3.195995135e-08f),
    float2(1.957144141e+00f, -1.702180441e-08f), float2(1.967771173e+00f, 5.070967735e-08f),
    float2(1.978456020e+00f, 6.032726318e-09f),  float2(1.989198804e+00f, 4.306559398e-08f)};
inline float sdpa_rescale(float x) {
#pragma clang fp reassociate(off) contract(off)
    if (x == 0.f) {
        return 1.f;
    }
    if (x < -87.f) {
        return precise::exp(x);
    }
    constexpr float2 factor = float2(1.846649628e+02f, 2.465232626e-06f);
    float product = x * factor.x;
    float error = fma(x, factor.y, fma(x, factor.x, -product));
    float n = rint(product);
    float a = product - n;
    if (abs(a) == 0.5f && a * error > 0.f) {
        n += 2.f * a;
        a = -a;
    }
    float r = a + error;
    float low = (a - r) + error;
    float2 t = sdpa_exp_table[uint(int(n)) & 127u];
    constexpr float c = 0.005415217308896754f;
    float y = r * c;
    float correction = fma(r, c, -y) + low * c + r * -1.7638209122e-10f;
    correction = fma(r * r, 1.4662262378543872e-05f, correction);
    float result = fma(t.x, y, t.x);
    float residual = fma(t.x, y, t.x - result);
    return ldexp(result + (residual + fma(t.x, correction, fma(t.y, y, t.y))), int(n) >> 7);
}

// Both masked and dense variants must fold the denominator in the same
// order. The scalar exponential tail follows physical panel width.
inline float ordered_panel_softmax(threadgroup float* weights, uint size, uint visible, uint tail, uint lane,
                                   uint start, float peak, thread float& maximum, thread float& denominator) {
#pragma clang fp reassociate(off) contract(off)
    peak = max(maximum, simd_max(peak));
    float scale = start ? sdpa_rescale(maximum - peak) : 0.f;
    maximum = peak;
    uint pairs = size / 8 * 8;
    for (uint j = lane; j < size; j += 32) {
        float x = weights[j] - peak;
        weights[j] = j < tail ? short_sdpa_exp(float2(x)).x : sdpa_rescale(x);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0;
    for (uint j = 0; j < pairs; j += 8) {
        sum += weights[j + lane % 8];
    }
    if (tail > pairs && (lane & 4) == 0) {
        sum += weights[pairs + lane % 4];
    }
    sum += simd_shuffle_xor(sum, 4);
    sum += simd_shuffle_xor(sum, 2);
    sum += simd_shuffle_xor(sum, 1);
    for (uint j = tail; j < visible; ++j) {
        sum += weights[j];
    }
    denominator = fma(scale, denominator, sum);

    return scale;
}

// Long DiT SDPA follows the CPU 512-key streaming order. Each SIMD
// keeps only its current panel, even when it straddles the cached prefix.
kernel void
tensor_sdpa128_ordered_long(device const bfloat4* q [[buffer(0)]], device const bfloat4* k [[buffer(1)]],
                            device const bfloat4* v [[buffer(2)]], device const uint* ends [[buffer(3)]],
                            device bfloat4* out [[buffer(4)]], device const bfloat4* pk [[buffer(5)]],
                            device const bfloat4* pv_cache [[buffer(6)]], constant uint4& p [[buffer(7)]],
                            uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
#pragma clang fp reassociate(off) contract(off)
    threadgroup float weights[512];
    uint cached = p.w >> 1, count = cached + ends[row / p.x];
    uint kv = row % p.x / (p.x / p.y);
    float maximum = -INFINITY, denominator = 0;
    float4 acc = 0;
    for (uint start = 0; start < count; start += 512) {
        uint size = min(512u, p.z - start);
        uint visible = min(size, count - start);
        float peak = -INFINITY;
        for (uint j = lane; j < size; j += 32) {
            float score = -INFINITY;
            if (j < visible) {
                uint key = start + j;
                device const bfloat4* keys = key < cached ? pk : k;
                uint base = ((key < cached ? key : key - cached) * p.y + kv) * 32;
                float4 dot4 = 0;
                for (uint t = 0; t < 32; ++t) {
                    dot4 += float4(q[row * 32 + t]) * float4(keys[base + t]);
                }
                score = (dot4.x + dot4.y + dot4.z + dot4.w) * 0.08838834764831845f;
            }
            weights[j] = score;
            peak = max(peak, score);
        }
        uint tail = size / 4 * 4;
        float scale = ordered_panel_softmax(weights, size, visible, tail, lane, start, peak, maximum, denominator);
        float4 pv[4] = {};
        for (uint j = 0; j < visible; ++j) {
            uint key = start + j;
            device const bfloat4* values = key < cached ? pv_cache : v;
            uint base = ((key < cached ? key : key - cached) * p.y + kv) * 32;
            pv[j < tail ? j % 4 : 0] += rotary_bf16(weights[j]) * float4(values[base + lane]);
        }
        acc = acc * scale + (pv[0] + pv[1] + pv[2] + pv[3]);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv = 1.f / denominator;
    inv = fma(fma(-denominator, inv, 1.f), inv, inv);
    out[row * 32 + lane] = bfloat4(acc * inv);
}

// Join prefix and target once. Transpose K for coalesced key reads
// and keep the channels of V contiguous within each head.
kernel void tensor_sdpa128_pack_kv(device const bfloat4* k [[buffer(0)]], device const bfloat4* v [[buffer(1)]],
                                   device const bfloat4* pk [[buffer(2)]], device const bfloat4* pv [[buffer(3)]],
                                   device bfloat4* keys [[buffer(4)]], device bfloat4* values [[buffer(5)]],
                                   constant uint4& p [[buffer(7)]], uint i [[thread_position_in_grid]]) {
    uint row = i / (32 * p.y), h = i / 32 % p.y, t = i % 32;
    uint src = row < p.x ? i : i - p.x * p.y * 32;
    keys[(h * 32 + t) * p.z + row] = row < p.x ? pk[src] : k[src];
    values[(h * p.z + row) * 32 + t] = row < p.x ? pv[src] : v[src];
}

// Dense rows share the same visible span. Preserve the ordered long
// kernel's 512-key streaming softmax and four independent PV sums.
template <uint Rows>
kernel void
tensor_sdpa128_ordered_dense_impl(device const bfloat4* q [[buffer(0)]], device const bfloat4* k [[buffer(1)]],
                                  device const bfloat4* v [[buffer(2)]], device bfloat4* out [[buffer(3)]],
                                  constant uint4& p [[buffer(7)]], uint tile [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]]) {
#pragma clang fp reassociate(off) contract(off)
    // Adjacent queries of one head share K and V loads, never softmax state.
    alignas(16) threadgroup float weights[Rows][512];
    uint head = tile * Rows / p.w, row = tile * Rows % p.w * p.x + head, count = p.z;
    uint kv = head / (p.x / p.y);
    k += kv * 32 * count;
    v += kv * 32 * count;
    float maximum[Rows], denominator[Rows] = {};
    float4 acc[Rows] = {};
#pragma unroll
    for (uint r = 0; r < Rows; ++r) {
        maximum[r] = -INFINITY;
    }
    for (uint start = 0; start < count; start += 512) {
        uint size = min(512u, count - start);
        float peak[Rows], scale[Rows];
#pragma unroll
        for (uint r = 0; r < Rows; ++r) {
            peak[r] = -INFINITY;
        }
        for (uint j = lane; j < size; j += 32) {
            float4 dots[Rows] = {};
#pragma unroll
            for (uint t = 0; t < 32; ++t) {
                float4 key = float4(k[start + t * count + j]);
#pragma unroll
                for (uint r = 0; r < Rows; ++r) {
                    dots[r] += float4(q[(row + r * p.x) * 32 + t]) * key;
                }
            }
#pragma unroll
            for (uint r = 0; r < Rows; ++r) {
                float4 d = dots[r];
                float score = (d.x + d.y + d.z + d.w) * 0.08838834764831845f;
                weights[r][j] = score;
                peak[r] = max(peak[r], score);
            }
        }
        uint tail = size / 4 * 4;
#pragma unroll
        for (uint r = 0; r < Rows; ++r) {
            scale[r] =
                ordered_panel_softmax(weights[r], size, size, tail, lane, start, peak[r], maximum[r], denominator[r]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
        for (uint r = 0; r < Rows; ++r) {
            auto batches = reinterpret_cast<threadgroup float4*>(weights[r]);
            for (uint i = lane; i < tail / 4; i += 32) {
                batches[i] = float4(bfloat4(batches[i]));
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float4 pv[Rows][4] = {};
        for (uint j = 0; j < tail; j += 4) {
#pragma unroll
            for (uint i = 0; i < 4; ++i) {
                float4 value = float4(v[(start + j + i) * 32 + lane]);
#pragma unroll
                for (uint r = 0; r < Rows; ++r) {
                    pv[r][i] += weights[r][j + i] * value;
                }
            }
        }
#pragma unroll
        for (uint r = 0; r < Rows; ++r) {
            for (uint j = tail; j < size; ++j) {
                pv[r][0] += rotary_bf16(weights[r][j]) * float4(v[(start + j) * 32 + lane]);
            }
            acc[r] = acc[r] * scale[r] + (pv[r][0] + pv[r][1] + pv[r][2] + pv[r][3]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
#pragma unroll
    for (uint r = 0; r < Rows; ++r) {
        float inv = 1.f / denominator[r];
        inv = fma(fma(-denominator[r], inv, 1.f), inv, inv);
        out[(row + r * p.x) * 32 + lane] = bfloat4(acc[r] * inv);
    }
}
#define DENSE_ARGS                                                                                                     \
    device const bfloat4*, device const bfloat4*, device const bfloat4*, device bfloat4*, constant uint4&, uint, uint
template [[host_name("tensor_sdpa128_ordered_dense")]]
kernel void tensor_sdpa128_ordered_dense_impl<1>(DENSE_ARGS);
template [[host_name("tensor_sdpa128_ordered_pair")]]
kernel void tensor_sdpa128_ordered_dense_impl<2>(DENSE_ARGS);
#undef DENSE_ARGS

// One SIMD per query/head. Stream the prefix and the current block without
// concatenation, padding, or constructing a quadratic attention mask.
kernel void tensor_prefix_sdpa128(device const bfloat4* q [[buffer(0)]], device const bfloat4* k [[buffer(1)]],
                                  device const bfloat4* v [[buffer(2)]], device const bfloat4* pk [[buffer(3)]],
                                  device const bfloat4* pv [[buffer(4)]], device const uint* ends [[buffer(5)]],
                                  device bfloat4* out [[buffer(6)]], constant uint4& p [[buffer(7)]],
                                  uint row [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    uint at = row * 32 + l, kv = (row % p.x) / (p.x / p.y) * 32 + l;
    float4 query = float4(q[at]), acc = 0;
    float m = -INFINITY, d = 0;
    if (p.w) {
        // Short uncached rows fit two scores per lane. Normalize the FP32
        // denominator separately from the BF16 numerator weights used by PV.
        uint count = ends[row / p.x];
        float2 scores = -INFINITY;
        for (uint j = 0; j < count; ++j) {
            float s = simd_sum(dot(query, float4(k[j * p.y * 32 + kv]))) * rsqrt(128.f);
            if (l == (j & 31)) {
                scores[j >> 5] = s;
            }
        }
        m = simd_max(max(scores.x, scores.y));
        float2 w = short_sdpa_exp(scores - m);
        d = simd_sum(w.x + w.y);
        w = float2(rotary_bf16(w.x), rotary_bf16(w.y));
        for (uint j = 0; j < count; ++j) {
            acc += simd_broadcast(w[j >> 5], j & 31) * float4(v[j * p.y * 32 + kv]);
        }
        out[at] = bfloat4(acc / d);
        return;
    }
    for (uint j = 0; j < p.z + ends[row / p.x]; ++j) {
        uint u = (j < p.z ? j : j - p.z) * p.y * 32 + kv;
        float s = simd_sum(dot(query, float4((j < p.z ? pk : k)[u]))) * rsqrt(128.f);
        float nm = max(m, s), a = exp(m - nm), b = exp(s - nm);
        d = d * a + b;
        acc = acc * a + b * float4((j < p.z ? pv : v)[u]);
        m = nm;
    }
    out[at] = bfloat4(acc / d);
}
// All queries in a dense block see the same prefix and block. Reuse
// each K/V vector across four queries without changing the online recurrence.
kernel void tensor_prefix_sdpa128_dense4(device const bfloat4* q [[buffer(0)]], device const bfloat4* k [[buffer(1)]],
                                         device const bfloat4* v [[buffer(2)]], device const bfloat4* pk [[buffer(3)]],
                                         device const bfloat4* pv [[buffer(4)]], device bfloat4* out [[buffer(5)]],
                                         constant uint4& p [[buffer(7)]], uint tile [[threadgroup_position_in_grid]],
                                         uint l [[thread_index_in_simdgroup]]) {
    // Adjacent groups stream the same head's K/V rows through the cache.
    const uint tiles = p.w / 4;
    const uint head = tile / tiles, base = (tile % tiles * 4 * p.x + head) * 32 + l;
    const uint kv = head / (p.x / p.y) * 32 + l;
    // Store the original BF16 query lanes. Products, online softmax and PV stay in FP32.
    bfloat4 query[4];
    float4 acc[4];
    float m[4], d[4];
    for (uint i = 0; i < 4; i++) {
        query[i] = q[base + i * p.x * 32];
        acc[i] = 0;
        m[i] = -INFINITY;
        d[i] = 0;
    }
#pragma unroll
    for (uint stage = 0; stage < 2; ++stage) {
        const uint rows = stage ? p.w : p.z;
        device const bfloat4 *keys = stage ? k : pk, *values = stage ? v : pv;
        // Consume an odd prefix's final row on its own. Image rows are
        // always a multiple of four on this path.
#pragma unroll 2
        for (uint j = 0; j < rows; j += 2) {
            const uint u = j * p.y * 32 + kv;
            const bool pair = stage || j + 1 < rows;
            const uint next = pair ? u + p.y * 32 : u;
            float4 k0 = float4(keys[u]), v0 = float4(values[u]);
            float4 k1 = float4(keys[next]), v1 = float4(values[next]);
            float s0[4], s1[4];
            bool rescale = !pair;
#pragma unroll
            for (uint i = 0; i < 4; ++i) {
                s0[i] = simd_sum(dot(float4(query[i]), k0)) * rsqrt(128.f);
                s1[i] = simd_sum(dot(float4(query[i]), k1)) * rsqrt(128.f);
                rescale = rescale || max(s0[i], s1[i]) > m[i];
            }
            // Both scale factors are exactly one when all four maxima
            // stay fixed. Preserve the original order of both FP32 updates.
            if (!rescale) {
#pragma unroll
                for (uint i = 0; i < 4; ++i) {
                    float w0 = exp(s0[i] - m[i]), w1 = exp(s1[i] - m[i]);
                    d[i] += w0;
                    d[i] += w1;
                    acc[i] = fma(float4(w0), v0, acc[i]);
                    acc[i] = fma(float4(w1), v1, acc[i]);
                }
                continue;
            }
#pragma unroll
            for (uint i = 0; i < 4; ++i) {
#pragma unroll
                for (uint t = 0; t < 2; ++t) {
                    if (t && !pair) {
                        break;
                    }
                    float s = t ? s1[i] : s0[i];
                    float nm = max(m[i], s), w = exp(-abs(m[i] - s));
                    float a = s > m[i] ? w : 1.f, b = s > m[i] ? 1.f : w;
                    d[i] = d[i] * a + b;
                    acc[i] = fma(float4(b), t ? v1 : v0, acc[i] * a);
                    m[i] = nm;
                }
            }
        }
    }
    for (uint i = 0; i < 4; i++) {
        out[base + i * p.x * 32] = bfloat4(acc[i] / d[i]);
    }
}
kernel void tensor_copy_range(device const bfloat* x [[buffer(0)]], device bfloat* y [[buffer(1)]],
                              constant uint4& p [[buffer(7)]], uint i [[thread_position_in_grid]]) {
    y[p.y + i] = x[p.x + i];
}
kernel void tensor_euler_cfg(device bfloat* x [[buffer(0)]], device const bfloat* pos [[buffer(1)]],
                             device const bfloat* neg [[buffer(2)]], constant uint4& p [[buffer(7)]],
                             uint i [[thread_position_in_grid]]) {
    float v = pos[i];
    if (p.z) {
        v = rounded(float(neg[i]) + rounded(as_type<float>(p.y) * rounded(v - float(neg[i]))));
    }
    // A scalar scheduler step inherits the BF16 prediction dtype before
    // multiplication. Only the addition to the sample uses FP32.
    float dt = as_type<float>(p.x);
    x[i] = bfloat(float(x[i]) + (p.w ? rotary_bf16(rotary_bf16(dt) * v) : dt * v));
}
// Each thread emits one channel's nine taps in OIHW order. Address the
// original raster even when this slab starts in the middle of a scanline.
kernel void tensor_conv_lower3_f32(device const float* x [[buffer(0)]], device float* rows [[buffer(1)]],
                                   constant uint4& p [[buffer(7)]], uint i [[thread_position_in_grid]]) {
    uint r = p.w + i / p.z, c = i % p.z;
    uint x0 = r % p.x, y0 = r / p.x;
#pragma unroll
    for (uint t = 0; t < 9; ++t) {
        uint u = x0 + t % 3 - 1, v = y0 + t / 3 - 1;
        uint offset = (v * p.x + u) * p.z + c;
        rows[i * 9 + t] = u < p.x && v < p.y ? x[offset] : 0.f;
    }
}

// Adjacent output pixels share two columns. Even raster widths and aligned
// slab starts keep each pair on the same scanline.
kernel void tensor_conv_lower3_pair_f32(device const float* x [[buffer(0)]], device float* rows [[buffer(1)]],
                                        constant uint4& p [[buffer(7)]], uint i [[thread_position_in_grid]]) {
    uint pair = i / p.z, c = i % p.z, r = p.w + 2 * pair;
    uint x0 = r % p.x, y0 = r / p.x;
    uint base = (2 * pair * p.z + c) * 9;
#pragma unroll
    for (uint t = 0; t < 3; ++t) {
        uint v = y0 + t - 1;
        float a[4];
#pragma unroll
        for (uint j = 0; j < 4; ++j) {
            uint u = x0 + j - 1;
            a[j] = u < p.x && v < p.y ? x[(v * p.x + u) * p.z + c] : 0.f;
        }
#pragma unroll
        for (uint j = 0; j < 3; ++j) {
            rows[base + t * 3 + j] = a[j];
            rows[base + p.z * 9 + t * 3 + j] = a[j + 1];
        }
    }
}

// SIMD groups share a lowered panel of M adjacent pixels and K/9 channels.
// The ordinary 1152-channel specializations cover one full scanline of an M x M raster.
template <int Channels, int N, int Simds, int K, int M = 16, bool Up = false>
kernel void
tensor_conv3_ordered_impl(device const float* x [[buffer(0)]], device float* weight [[buffer(1)]],
                          device const float* bias [[buffer(2)]], device float* out [[buffer(3)]],
                          constant uint4& p [[buffer(7)]], uint tile [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;
    constexpr int groups = Channels / (Simds * N);
    static_assert(Channels % (Simds * N) == 0 && K % 9 == 0 && Channels * 9 % K == 0);
    threadgroup float panel[M * K];
    constexpr bool square = Channels == 1152 && !Up;
    const uint width = square ? M : p.x;
    const uint height = square ? M : p.y;
    const uint inputs = Channels == 1152 ? Channels : p.z;
    uint r = tile / groups * M, c = (tile % groups * Simds + sg) * N, depth = inputs * 9;
    auto a = tensor(panel, extents<int, K, M>{}, array<int, 2>{1, K});
    auto b = tensor(weight + c * depth, dextents<int, 2>{int(depth), N}, array<int, 2>{1, int(depth)});
    constexpr auto desc =
        matmul2d_descriptor(M, N, K, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<1>> op;
    using B = decltype(b.slice<K, N>(0, 0));
    auto acc = op.template get_destination_cooperative_tensor<decltype(a), B, float>();
    for (uint i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            acc[i] = bias[c + acc.get_multidimensional_index(i)[0]];
        }
    }
    uint ox = r % width, oy = r / width;
    for (uint t = 0; t < depth; t += K) {
        // All SIMD groups must finish reading before the next overwrite.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < M / 2 * (K / 9); idx += Simds * 32) {
            uint row = 2 * (idx / (K / 9)), ch = idx % (K / 9);
            if constexpr (Up) {
                // Two adjacent outputs use a 2x3 source patch. Duplicate taps
                // in the panel, not in the weights, to preserve FP32 order.
                uint x0 = (ox + row) / 2 - 1, y0 = (oy + 1) / 2 - 1;
                float patch[2][3];
#pragma unroll
                for (uint j = 0; j < 2; ++j) {
#pragma unroll
                    for (uint l = 0; l < 3; ++l) {
                        uint u = x0 + l, v = y0 + j;
                        patch[j][l] =
                            u < width / 2 && v < height / 2 ? x[(v * (width / 2) + u) * inputs + t / 9 + ch] : 0.f;
                    }
                }
#pragma unroll
                for (uint j = 0; j < 3; ++j) {
                    uint v = j == 0 ? 0 : j == 2 ? 1 : 1 - (oy & 1);
                    uint off = row * K + ch * 9 + j * 3;
                    panel[off] = patch[v][0];
                    panel[off + 1] = panel[off + 2] = patch[v][1];
                    panel[off + K] = panel[off + K + 1] = patch[v][1];
                    panel[off + K + 2] = patch[v][2];
                }
            } else {
#pragma unroll
                for (uint j = 0; j < 3; ++j) {
                    uint v = oy + j - 1;
                    float q[4];
#pragma unroll
                    for (uint l = 0; l < 4; ++l) {
                        uint u = ox + row + l - 1;
                        q[l] = u < width && v < height ? x[(v * width + u) * inputs + t / 9 + ch] : 0.f;
                    }
#pragma unroll
                    for (uint l = 0; l < 3; ++l) {
                        panel[row * K + ch * 9 + j * 3 + l] = q[l];
                        panel[(row + 1) * K + ch * 9 + j * 3 + l] = q[l + 1];
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto right = b.slice<K, N>(t, 0);
        op.run(a, right, acc);
    }
    for (uint i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto xy = acc.get_multidimensional_index(i);
            out[(r + xy[1]) * Channels + c + xy[0]] = acc[i];
        }
    }
}

template [[host_name("tensor_conv3_144_ordered_f32")]]
kernel void tensor_conv3_ordered_impl<144, 48, 3, 144>(device const float*, device float*, device const float*,
                                                       device float*, constant uint4&, uint, uint, uint);

template [[host_name("tensor_conv3_288_ordered_f32")]]
kernel void tensor_conv3_ordered_impl<288, 48, 3, 288>(device const float*, device float*, device const float*,
                                                       device float*, constant uint4&, uint, uint, uint);

template [[host_name("tensor_conv3_576_ordered_f32")]]
kernel void tensor_conv3_ordered_impl<576, 24, 8, 288>(device const float*, device float*, device const float*,
                                                       device float*, constant uint4&, uint, uint, uint);

template [[host_name("tensor_conv3_1152_8_ordered_f32")]]
kernel void tensor_conv3_ordered_impl<1152, 16, 4, 576, 8>(device const float*, device float*, device const float*,
                                                           device float*, constant uint4&, uint, uint, uint);

template [[host_name("tensor_conv3_1152_16_ordered_f32")]]
kernel void tensor_conv3_ordered_impl<1152, 32, 4, 288>(device const float*, device float*, device const float*,
                                                        device float*, constant uint4&, uint, uint, uint);

template [[host_name("tensor_conv3_up_1152_small_ordered_f32")]]
kernel void
tensor_conv3_ordered_impl<1152, 32, 4, 288, 16, true>(device const float*, device float*, device const float*,
                                                      device float*, constant uint4&, uint, uint, uint);

template [[host_name("tensor_conv3_up_1152_ordered_f32")]]
kernel void
tensor_conv3_ordered_impl<1152, 48, 4, 288, 16, true>(device const float*, device float*, device const float*,
                                                      device float*, constant uint4&, uint, uint, uint);

template [[host_name("tensor_conv3_up_576_ordered_f32")]]
kernel void
tensor_conv3_ordered_impl<576, 48, 6, 288, 16, true>(device const float*, device float*, device const float*,
                                                     device float*, constant uint4&, uint, uint, uint);

template [[host_name("tensor_conv3_up_288_ordered_f32")]]
kernel void
tensor_conv3_ordered_impl<288, 48, 6, 288, 16, true>(device const float*, device float*, device const float*,
                                                     device float*, constant uint4&, uint, uint, uint);

// Each OIHW row is already in the reduction order used by the lowered input.
// Accumulate contiguous K panels into a bias-initialized FP32 tile.
template <int K, int Tail = 0>
kernel void tensor_conv_ordered_oihw_impl(device float* rows [[buffer(0)]], device float* weights [[buffer(1)]],
                                          device const float* bias [[buffer(2)]], device float* out [[buffer(3)]],
                                          constant uint4& p [[buffer(7)]], uint tile [[threadgroup_position_in_grid]]) {
    using namespace mpp::tensor_ops;
    constexpr int M = 32, N = 16;
    uint depth = p.x, n = p.y, r = tile / (n / N) * M, c = tile % (n / N) * N;
    auto a = tensor(rows + r * depth, dextents<int, 2>{int(depth), M}, array<int, 2>{1, int(depth)});
    auto b = tensor(weights + c * depth, dextents<int, 2>{int(depth), N}, array<int, 2>{1, int(depth)});
    constexpr auto desc =
        matmul2d_descriptor(M, N, K, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<2>> op;
    using A = decltype(a.slice<K, M>(0, 0));
    using B = decltype(b.slice<K, N>(0, 0));
    auto acc = op.template get_destination_cooperative_tensor<A, B, float>();
    for (uint i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            acc[i] = bias[c + acc.get_multidimensional_index(i)[0]];
        }
    }
    for (uint t = 0; t < depth - Tail; t += K) {
        auto left = a.slice<K, M>(t, 0);
        auto right = b.slice<K, N>(t, 0);
        op.run(left, right, acc);
    }
    if constexpr (Tail != 0) {
        constexpr auto last =
            matmul2d_descriptor(M, N, Tail, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<last, execution_simdgroups<2>> end;
        auto left = a.slice<Tail, M>(depth - Tail, 0);
        auto right = b.slice<Tail, N>(depth - Tail, 0);
        end.run(left, right, acc);
    }
    for (uint i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto xy = acc.get_multidimensional_index(i);
            out[(r + xy[1]) * n + c + xy[0]] = acc[i];
        }
    }
}

template [[host_name("tensor_conv_ordered_oihw_f32")]]
kernel void tensor_conv_ordered_oihw_impl<144>(device float*, device float*, device const float*, device float*,
                                               constant uint4&, uint);

template [[host_name("tensor_conv_ordered_oihw_k96_f32")]]
kernel void tensor_conv_ordered_oihw_impl<96>(device float*, device float*, device const float*, device float*,
                                              constant uint4&, uint);

// 144 input channels x 9 taps = 5 full panels and a final 16 products.
template [[host_name("tensor_conv_ordered_oihw_k1296_f32")]]
kernel void tensor_conv_ordered_oihw_impl<256, 16>(device float*, device float*, device const float*, device float*,
                                                   constant uint4&, uint);

// Nearest-neighbor expansion maps the nine taps to four source pixels.
// Keep all nine products in the original order, including padded zeros.
kernel void tensor_conv_lower3_up_f32(device const float* x [[buffer(0)]], device float* rows [[buffer(1)]],
                                      constant uint4& p [[buffer(7)]], uint i [[thread_position_in_grid]]) {
    uint r = p.w + i / p.z, c = i % p.z;
    uint x0 = r % p.x, y0 = r / p.x;
    uint u = (x0 + 1) / 2 - 1, v = (y0 + 1) / 2 - 1;
    float a[2][2];
#pragma unroll
    for (uint j = 0; j < 2; ++j) {
#pragma unroll
        for (uint k = 0; k < 2; ++k) {
            uint offset = ((v + j) * (p.x / 2) + u + k) * p.z + c;
            a[j][k] = u + k < p.x / 2 && v + j < p.y / 2 ? x[offset] : 0.f;
        }
    }
#pragma unroll
    for (uint t = 0; t < 9; ++t) {
        uint j = t / 3, k = t % 3;
        float left = j == 0 ? a[0][0] : j == 2 ? a[1][0] : (y0 & 1) ? a[0][0] : a[1][0];
        float right = j == 0 ? a[0][1] : j == 2 ? a[1][1] : (y0 & 1) ? a[0][1] : a[1][1];
        rows[i * 9 + t] = k == 0 ? left : k == 2 ? right : (x0 & 1) ? left : right;
    }
}

// NHWC x OIHW. Implicit lowering avoids a 9x workspace for full-resolution
// images. Modes 1 and 2 fuse asymmetric stride-two and nearest upsampling.
template <bool Packed, bool BiasFirst = false>
kernel void tensor_conv2d_impl(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],
                               device const float* bias [[buffer(2)]], device float* out [[buffer(3)]],
                               constant uint4& p [[buffer(7)]], uint tile [[threadgroup_position_in_grid]],
                               uint l [[thread_index_in_simdgroup]]) {
    uint W = p.x, H = p.y, C = p.z, N = p.w & 65535, K = (p.w >> 16) & 15, mode = (p.w >> 20) & 3;
    uint ow = mode == 1 ? W / 2 : mode == 2 ? W * 2 : W, oh = mode == 1 ? H / 2 : mode == 2 ? H * 2 : H;
    uint y = ((l / 4) & 4) + ((l / 2) % 4), u = ((l / 4) & 2) * 2 + (l % 2) * 2;
    uint r = tile / ((N + 15) / 16) * 16 + y, c = (tile % ((N + 15) / 16)) * 16 + u;
    simdgroup_float8x8 acc[2][2];
    for (uint i = 0; i < 2; i++) {
        for (uint j = 0; j < 2; j++) {
            if constexpr (BiasFirst) {
                // The ordered path dispatches only complete 16-channel tiles.
                acc[i][j].thread_elements()[0] = bias[c + 8 * j];
                acc[i][j].thread_elements()[1] = bias[c + 8 * j + 1];
            } else {
                acc[i][j] = make_filled_simdgroup_matrix<float, 8>(0.f);
            }
        }
    }
    for (uint t = 0; t < K * K; t++) {
        uint addr[2];
        for (uint i = 0; i < 2; i++) {
            uint row = r + 8 * i, dx = row % ow * (mode == 1 ? 2 : 1) + t % K - (mode == 1 ? 0 : K / 2);
            uint dy = row / ow * (mode == 1 ? 2 : 1) + t / K - (mode == 1 ? 0 : K / 2);
            if (mode == 2) {
                dx /= 2;
                dy /= 2;
            }
            addr[i] = (dx < W && dy < H) ? (dy * W + dx) * C : 0xffffffff;
        }
        for (uint k = 0; k < C; k += 8) {
            simdgroup_float8x8 a[2], b[2];
            for (uint i = 0; i < 2; i++) {
                if constexpr (Packed) {
                    float2 va = addr[i] != 0xffffffff ? *reinterpret_cast<device const float2*>(x + addr[i] + k + u)
                                                      : float2(0);
                    uint col = c + 8 * i;
                    float2 vb =
                        col < N ? *reinterpret_cast<device const float2*>(w + (t * C + k + y) * N + col) : float2(0);
                    a[i].thread_elements()[0] = va.x;
                    a[i].thread_elements()[1] = va.y;
                    b[i].thread_elements()[0] = vb.x;
                    b[i].thread_elements()[1] = vb.y;
                } else {
                    for (uint z = 0; z < 2; z++) {
                        a[i].thread_elements()[z] =
                            addr[i] != 0xffffffff && k + u + z < C ? x[addr[i] + k + u + z] : 0.f;
                        uint col = c + 8 * i + z;
                        uint wi = (p.w & (1u << 24)) ? (col * K * K + t) * C + k + y : (col * C + k + y) * K * K + t;
                        b[i].thread_elements()[z] = col < N && k + y < C ? w[wi] : 0.f;
                    }
                }
            }
            for (uint i = 0; i < 2; i++) {
                for (uint j = 0; j < 2; j++) {
                    simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
                }
            }
        }
    }
    for (uint i = 0; i < 2; i++) {
        if (r + 8 * i < ow * oh) {
            for (uint j = 0; j < 2; j++) {
                for (uint z = 0; z < 2; z++) {
                    uint col = c + j * 8 + z;
                    if (col < N) {
                        float value = acc[i][j].thread_elements()[z];
                        out[(r + 8 * i) * N + col] = BiasFirst ? value : value + bias[col];
                    }
                }
            }
        }
    }
}
kernel void tensor_channel_norm_f32(device const float* x [[buffer(0)]], device const float* g [[buffer(1)]],
                                    device float* out [[buffer(2)]], constant uint4& p [[buffer(7)]],
                                    uint r [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    x += r * p.x;
    out += r * p.x;
    float s = 0;
    for (uint j = l; j < p.x; j += 32) {
        s += x[j] * x[j];
    }
    float inv = sqrt(float(p.x)) / max(sqrt(simd_sum(s)), 1e-12f);
    for (uint j = l; j < p.x; j += 32) {
        float z = x[j] * inv * g[j];
        out[j] = p.y ? z / (1 + exp(-z)) : z;
    }
}
// Add an identity, depth-to-space duplicate, or space-to-depth average.
// For a single frame the temporal left padding contributes zero to averages.
kernel void tensor_resample_add_f32(device float* out [[buffer(0)]], device const float* x [[buffer(1)]],
                                    constant uint4& p [[buffer(7)]], uint i [[thread_position_in_grid]]) {
    uint W = p.x, C = p.y, N = p.z, r = i / N, c = i % N;
    if (p.w == 0) {
        out[i] += x[i];
        return;
    }
    if (p.w == 1 || p.w == 4) {
        uint frames = p.w == 4 ? 2 : 1;
        uint offset = ((frames - 1) * 2 + (r / W) % 2) * 2 + r % 2;
        uint source = (c * frames * 4 + offset) / (N * frames * 4 / C);
        out[i] += x[((r / (2 * W)) * (W / 2) + r % W / 2) * C + source];
        return;
    }
    uint frames = p.w == 3 ? 2 : 1, group = C * 4 * frames / N;
    float a = 0;
    for (uint j = 0; j < group; j++) {
        uint u = c * group + j;
        if (u / 4 % frames == frames - 1) {
            a += x[((r / W * 2 + u / 2 % 2) * W * 2 + (r % W) * 2 + u % 2) * C + u / (4 * frames)];
        }
    }
    out[i] += a / float(group);
}
kernel void tensor_channel_scale_bf16(device const float* x [[buffer(0)]], device const float* stats [[buffer(1)]],
                                      device bfloat* v [[buffer(2)]], constant uint4& p [[buffer(7)]],
                                      uint i [[thread_position_in_grid]]) {
    uint c = i % p.x;
    v[i] = bfloat((x[i / p.x * p.y + c] - stats[c]) / stats[c + p.x]);
}
kernel void tensor_spatial_sdpa_f32(device const float* x [[buffer(0)]], device float* out [[buffer(1)]],
                                    constant uint4& p [[buffer(7)]], threadgroup float* scores [[threadgroup(0)]],
                                    uint r [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    uint n = p.x, d = p.y;
    float m = -INFINITY;
    for (uint i = l; i < n; i += 32) {
        float a = 0;
        for (uint j = 0; j < d; j++) {
            a += x[r * 3 * d + j] * x[(i * 3 + 1) * d + j];
        }
        scores[i] = a * rsqrt(float(d));
        m = max(m, scores[i]);
    }
    m = simd_max(m);
    float s = 0;
    for (uint i = l; i < n; i += 32) {
        scores[i] = exp(scores[i] - m);
        s += scores[i];
    }
    s = simd_sum(s);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = l; j < d; j += 32) {
        float a = 0;
        for (uint i = 0; i < n; i++) {
            a += scores[i] * x[(i * 3 + 2) * d + j];
        }
        out[r * d + j] = a / s;
    }
}

// Transpose OIHW to HWIO so adjacent lanes read adjacent output channels.
// The convolution still accumulates taps first, then channel groups of eight.
kernel void tensor_pack_hwio_f32(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]],
                                 constant uint4& p [[buffer(7)]], uint i [[thread_position_in_grid]]) {
    uint tap = i / (p.x * p.y), c = i / p.y % p.x, n = i % p.y;
    dst[i] = src[p.w ? (n * p.z + tap) * p.x + c : (n * p.x + c) * p.z + tap];
}

template [[host_name("tensor_conv2d_f32")]]
kernel void tensor_conv2d_impl<false>(device const float*, device const float*, device const float*, device float*,
                                      constant uint4&, uint, uint);
template [[host_name("tensor_conv2d_hwio_f32")]]
kernel void tensor_conv2d_impl<true>(device const float*, device const float*, device const float*, device float*,
                                     constant uint4&, uint, uint);

template [[host_name("tensor_conv2d_ordered_mma_f32")]]
kernel void tensor_conv2d_impl<true, true>(device const float*, device const float*, device const float*, device float*,
                                           constant uint4&, uint, uint);

// Optional calibration for the offline image quantizer. One writer per channel.
kernel void tensor_image_moments(device const bfloat* x [[buffer(0)]], device float* sums [[buffer(1)]],
                                 constant uint4& p [[buffer(7)]], uint col [[thread_position_in_grid]]) {
    float sum = 0;
    for (uint i = 0; i < p.x; ++i) {
        float v = x[i * p.y + col];
        sum += v * v;
    }
    sums[col] += sum;
}

// Convert OHWI 3x3 weights to the same [input channel, tap, output channel]
// layout as the transpose of flattened OIHW weights.
kernel void tensor_pack_ohwi_ordered_f32(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]],
                                         constant uint4& p [[buffer(7)]], uint i [[thread_position_in_grid]]) {
    uint j = i / p.y, n = i % p.y;
    dst[i] = src[n * p.x + (j % 9) * (p.x / 9) + j / 9];
}

// Ordered FP32 kernels for comparison with the ARM CPU decoder.
// Each lane accumulates four output channels in OIHW reduction order.
kernel void tensor_conv2d_ordered_f32(device const float* x [[buffer(0)]], device const float4* w [[buffer(1)]],
                                      device const float4* bias [[buffer(2)]], device float4* y [[buffer(3)]],
                                      constant uint4& p [[buffer(7)]], uint i [[thread_position_in_grid]]) {
#pragma clang fp reassociate(off) contract(off)
    uint width = p.x, channels = p.y, cols = p.z / 4, k = p.w & 15;
    uint up = (p.w >> 4) & 1, ow = width << up, oh = (p.w >> 16) << up;
    uint col = i % cols, row = i / cols;
    int xx = int(row % ow) - int(k / 2), yy = int(row / ow) - int(k / 2);
    float4 acc = bias[col];
    if (k == 1) {
        uint base = ((uint(yy) >> up) * width + (uint(xx) >> up)) * channels;
        for (uint c = 0; c < channels; ++c) {
            acc = fma(w[c * cols + col], float4(x[base + c]), acc);
        }
    } else {
        // Keep all nine addresses in registers. Tap order is observable in FP32.
        uint offset[9];
#pragma unroll
        for (uint j = 0; j < 9; ++j) {
            uint u = uint(xx + int(j % 3)), v = uint(yy + int(j / 3));
            offset[j] = u < ow && v < oh ? ((v >> up) * width + (u >> up)) * channels : 0xffffffffu;
        }
        for (uint c = 0; c < channels; ++c) {
#pragma unroll
            for (uint j = 0; j < 9; ++j) {
                float a = offset[j] == 0xffffffffu ? 0.f : x[offset[j] + c];
                acc = fma(w[(c * 9 + j) * cols + col], float4(a), acc);
            }
        }
    }
    y[i] = acc;
}

// Sliding 3x3 window. Consecutive pixels share two columns, and nearest
// upsampling duplicates input coordinates without materializing a raster.
template <bool Up, uint Pixels>
kernel void tensor_conv_window(device const float* x [[buffer(0)]], device const float4* w [[buffer(1)]],
                               device const float4* bias [[buffer(2)]], device float4* y [[buffer(3)]],
                               constant uint4& p [[buffer(7)]], uint i [[thread_position_in_grid]]) {
#pragma clang fp reassociate(off) contract(off)
    uint width = p.x, channels = p.y, cols = p.z / 4, height = p.w >> 16;
    uint col = i % cols, row = (i / cols) * Pixels;
    uint ow = width << Up;
    uint x0 = (row % ow) >> Up, y0 = row / ow;
    constexpr uint Count = (Pixels >> Up) + 2;
    constexpr uint Rows = Up ? 2 : 3;
    uint base[Rows][Count];
#pragma unroll
    for (uint r = 0; r < Rows; ++r) {
        uint v = (Up ? (y0 + 1) / 2 : y0) + r - 1;
#pragma unroll
        for (uint j = 0; j < Count; ++j) {
            uint u = x0 + j - 1;
            base[r][j] = (v < height && u < width) ? (v * width + u) * channels : 0xffffffffu;
        }
    }
    float4 acc[Pixels];
#pragma unroll
    for (uint j = 0; j < Pixels; ++j) {
        acc[j] = bias[col];
    }
    for (uint c = 0; c < channels; ++c) {
        float a[Rows][Count];
#pragma unroll
        for (uint r = 0; r < Rows; ++r) {
#pragma unroll
            for (uint j = 0; j < Count; ++j) {
                a[r][j] = base[r][j] == 0xffffffffu ? 0.f : x[base[r][j] + c];
            }
        }
#pragma unroll
        for (uint t = 0; t < 9; ++t) {
            float4 weight = w[(c * 9 + t) * cols + col];
#pragma unroll
            for (uint j = 0; j < Pixels; ++j) {
                uint u = Up ? (j + t % 3 + 1) / 2 : j + t % 3;
                // Even output rows sample [previous, current, current];
                // odd rows sample [current, current, next].
                float v;
                if constexpr (Up) {
                    v = t < 3 ? a[0][u] : t >= 6 ? a[1][u] : ((y0 & 1) ? a[0][u] : a[1][u]);
                } else {
                    v = a[t / 3][u];
                }
                acc[j] = fma(weight, float4(v), acc[j]);
            }
        }
    }
#pragma unroll
    for (uint j = 0; j < Pixels; ++j) {
        y[(row + j) * cols + col] = acc[j];
    }
}
template [[host_name("tensor_conv_window_f32")]]
kernel void tensor_conv_window<false, 4>(device const float*, device const float4*, device const float4*,
                                         device float4*, constant uint4&, uint);
template [[host_name("tensor_conv_window_up_f32")]]
kernel void tensor_conv_window<true, 8>(device const float*, device const float4*, device const float4*, device float4*,
                                        constant uint4&, uint);

// Correct the hardware reciprocal using the exact remainder.
inline float image_div(float a, float b) {
#pragma clang fp reassociate(off) contract(off)
    float inv = 1.f / b;
    float q = a * inv;
    q = fma(fma(-q, b, a), inv, q);
    return fma(fma(-q, b, a), inv, q);
}

kernel void tensor_channel_norm_ordered_f32(device const float* x [[buffer(0)]], device const float* gain [[buffer(1)]],
                                            device float* y [[buffer(2)]], constant uint4& p [[buffer(7)]],
                                            uint i [[thread_position_in_grid]]) {
#pragma clang fp reassociate(off) contract(off)
    uint base = i * p.x;
    float sum = 0;
    for (uint j = 0; j < p.x; ++j) {
        float a = x[base + j];
        sum = fma(a, a, sum);
    }
    float root = precise::sqrt(sum);
    if (root > 0.f) {
        root = fma(fma(-root, root, sum), 0.5f / root, root);
    }
    for (uint j = 0; j < p.x; ++j) {
        y[base + j] = image_div(x[base + j], max(root, 1e-12f)) * as_type<float>(p.y) * gain[j];
    }
}

// A SIMD group loads one row cooperatively. Broadcast in channel order
// so the squared norm follows the scalar FMA chain without a tree reduction.
kernel void
tensor_channel_norm_ordered_simd_f32(device const float* x [[buffer(0)]], device const float* gain [[buffer(1)]],
                                     device float* y [[buffer(2)]], constant uint4& p [[buffer(7)]],
                                     uint row [[threadgroup_position_in_grid]],
                                     uint lane [[thread_index_in_simdgroup]]) {
#pragma clang fp reassociate(off) contract(off)
    uint base = row * p.x;
    float sum = 0;
    for (uint j = 0; j < p.x; j += 32) {
        float v = x[base + j + lane];
#pragma unroll
        for (uint k = 0; k < 32; ++k) {
            float a = simd_shuffle(v, k);
            sum = fma(a, a, sum);
        }
    }
    float root = precise::sqrt(sum);
    if (root > 0.f) {
        root = fma(fma(-root, root, sum), 0.5f / root, root);
    }
    for (uint j = lane; j < p.x; j += 32) {
        y[base + j] = image_div(x[base + j], max(root, 1e-12f)) * as_type<float>(p.y) * gain[j];
    }
}

kernel void tensor_silu_ordered_f32(device float* x [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    float a = x[i];
    x[i] = image_div(a, 1.f + image_activation_exp(-a));
}

inline float image_score_exp(float x) {
#pragma clang fp reassociate(off) contract(off)
    if (abs(x) > 0x1.5d5e2ap+6f) {
        return image_activation_exp(x);
    }
    float n = round(x * 0x1.715476p+0f);
    float r = fma(-n, 0x1.7f7d1cp-20f, fma(-n, 0x1.62e4p-1f, x));
    float p = fma(r, 0x1.0e4020p-7f, 0x1.573e2ep-5f);
    float q = fma(r, 0x1.555e66p-3f, 0x1.fffdb6p-2f);
    q = fma(p, r * r, q);
    return ldexp(1.f + fma(q, r * r, 0x1.ffffecp-1f * r), int(n));
}

template <typename Scores>
inline void
spatial_ordered(device const float* x, device float* y, uint4 p, Scores scores, mem_flags flags, uint r, uint l) {
#pragma clang fp reassociate(off) contract(off)
    uint n = p.x, d = p.y;
    // Stream 512 keys per panel. Scale the previous PV before continuing the FMA chain.
    float peak = -INFINITY, sum = 0;
    for (uint start = 0; start < n; start += 512) {
        uint end = min(start + 512u, n);
        float previous = peak;
        for (uint i = start + l; i < end; i += 32) {
            float dot = 0;
            for (uint j = 0; j < d; ++j) {
                dot = fma(x[r * 3 * d + j], x[(i * 3 + 1) * d + j], dot);
            }
            scores[i] = dot * as_type<float>(p.z);
            peak = max(peak, scores[i]);
        }
        peak = simd_max(peak);
        for (uint i = start + l; i < end; i += 32) {
            scores[i] = image_score_exp(scores[i] - peak);
        }
        simdgroup_barrier(flags);
        float panel = 0;
        for (uint i = start + l % 4; i < end; i += 4) {
            panel += scores[i];
        }
        panel += simd_shuffle_xor(panel, 2);
        panel += simd_shuffle_xor(panel, 1);
        float scale = start ? sdpa_rescale(previous - peak) : 0.f;
        sum = fma(scale, sum, panel);
        for (uint j = l; j < d; j += 32) {
            float a = start ? y[r * d + j] * scale : 0.f;
            for (uint i = start; i < end; ++i) {
                a = fma(scores[i], x[(i * 3 + 2) * d + j], a);
            }
            y[r * d + j] = end == n ? a * image_div(1.f, sum) : a;
        }
    }
}
kernel void tensor_spatial_ordered_f32(device const float* x [[buffer(0)]], device float* y [[buffer(1)]],
                                       constant uint4& p [[buffer(7)]], threadgroup float* scores [[threadgroup(0)]],
                                       uint r [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    spatial_ordered(x, y, p, scores, mem_flags::mem_threadgroup, r, l);
}
kernel void tensor_spatial_slab_f32(device const float* x [[buffer(0)]], device float* y [[buffer(1)]],
                                    device float* scores [[buffer(2)]], constant uint4& p [[buffer(7)]],
                                    uint r [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    spatial_ordered(x, y, p, scores + r * p.x, mem_flags::mem_device, p.w + r, l);
}

kernel void tensor_copy_rect_u32(device const uint* src [[buffer(0)]], device uint* dst [[buffer(1)]],
                                 constant uint4& p [[buffer(7)]], uint i [[thread_position_in_grid]]) {
    uint row = i / p.x, col = i % p.x;
    dst[row * p.z + col] = src[row * p.y + col];
}
kernel void tensor_unscale_ordered_f32(device const bfloat* z [[buffer(0)]], device const float* stats [[buffer(1)]],
                                       device float* y [[buffer(2)]], constant uint4& p [[buffer(7)]],
                                       uint i [[thread_position_in_grid]]) {
#pragma clang fp contract(off)
    uint c = i % p.x;
    y[i] = float(z[i]) * stats[c + p.x] + stats[c];
}
