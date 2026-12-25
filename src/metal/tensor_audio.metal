// Time-major FP32 activations. BF16 row weights are converted in registers.
#define AP                                                                                                             \
    constant uint4 &p [[buffer(7)]]                                                                                    \
    ,                                                                                                                  \
        uint i [[thread_position_in_grid]]
#define AL AP, uint l [[thread_index_in_simdgroup]]
kernel void audio_dense(device const float* x, device const bfloat* w, device float* y, AL) {
    uint r = i / 32, c = r % p.y;
    float4 s = 0;
    for (uint k = l * 4; k < p.x; k += 128) {
        s += float4(*(device const bfloat4*)(w + c * p.x + k)) * (*(device const float4*)(x + (r / p.y) * p.x + k));
    }
    float a = simd_sum(s.x + s.y + s.z + s.w);
    if (!l) {
        y[r] = a;
    }
}
inline uint audio_panel_index(uint c, uint o, uint tap, uint inputs, uint taps) {
    uint panel = ((o / 16) * taps + tap) * inputs * 16 + (c / 8) * 128;
    return panel + (o % 16) / 8 * 64 + c % 8 * 8 + o % 8;
}
// [out,in,kernel], or [in,out,kernel] for transposed convolution.
// p.w packs stride, dilation, transpose, centered padding, depthwise, and bias.
kernel void audio_conv(device const float* x, device const float* w, device const float* b, device float* y, AL) {
    uint r = i / 32, c = r % p.y, t = r / p.y, s = p.w & 255, d = (p.w >> 8) & 255;
    bool tr = p.w & 65536, centered = p.w & 131072, dw = p.w & 262144;
    uint n = (p.w >> 20) | ((p.z >> 16) << 12), kernelSize = p.z & 255;
    float sum = 0;
    for (uint j = l; j < (dw ? 1 : p.x) * kernelSize; j += 32) {
        uint k = j % kernelSize, h = dw ? c : j / kernelSize;
        int a = tr ? int(t) - int(k)
                   : int(t * s + k * d) - int(centered ? kernelSize / 2 * d : (kernelSize - 1) * d + 1 - s);

        if (p.z & 256) {
            a = clamp(a, 0, int(n) - 1);
        }
        if (a < 0 || (tr && a % int(s))) {
            continue;
        }
        if (tr) {
            a /= int(s);
        }
        if (uint(a) < n) {
            uint index = tr ? (h * p.y + c) * kernelSize + k : dw ? c * kernelSize + k : c * p.x * kernelSize + j;
            if (p.z & 512) {
                index = audio_panel_index(h, c, k, p.x, kernelSize);
            }
            sum += x[uint(a) * p.x + h] * w[index];
        }
    }
    sum = simd_sum(sum);
    if (!l) {
        y[r] = sum + ((p.w & 524288) ? b[c] : 0.f);
    }
}
kernel void audio_norm(device const float* x, device const float* w, device const float* b, device float* y, AL) {
    uint a = i / 32 * p.x;
    float m = 0, v = 0;
    if (p.y) {
        for (uint j = l; j < p.x; j += 32) {
            m += x[a + j];
        }
        m = simd_sum(m) / p.x;
    }
    for (uint j = l; j < p.x; j += 32) {
        float u = x[a + j] - m;
        v += u * u;
    }
    v = rsqrt(simd_sum(v) / p.x + as_type<float>(p.z));
    for (uint j = l; j < p.x; j += 32) {
        y[a + j] = (x[a + j] - m) * v * w[j] + (p.y ? b[j] : 0.f);
    }
}
// Produce both the residual stream and the RMS-normalized projection input.
kernel void audio_predictor_add_rms(device const float* x [[buffer(0)]],
                                    device const float* delta [[buffer(1)]],
                                    device const float* weight [[buffer(2)]],
                                    device float* residual [[buffer(3)]],
                                    device float* normalized [[buffer(4)]],
                                    constant uint4& p [[buffer(7)]],
                                    uint l [[thread_index_in_simdgroup]]) {
    constexpr uint width = 1024, lanes = 32;
    float sums[width / lanes];
    float sumSquares = 0;
#pragma unroll
    for (uint block = 0; block < width / lanes; ++block) {
        const uint j = block * lanes + l;
        const float value = x[j] + delta[j];
        sums[block] = value;
        sumSquares += value * value;
    }
    const float inverseRms = rsqrt(simd_sum(sumSquares) / width + as_type<float>(p.x));
#pragma unroll
    for (uint block = 0; block < width / lanes; ++block) {
        const uint j = block * lanes + l;
        const float value = sums[block];
        residual[j] = value;
        normalized[j] = value * inverseRms * weight[j];
    }
}
kernel void audio_point(device const float* x, device const float* b, device const float* g, device float* y, AP) {
    float a = x[i];
    uint c = i % p.x;
    switch (p.y) {
    case 0:
        a += b[i];
        break;
    case 1:
        a += b[i] * g[c];
        break;
    case 2:
        a = a / (1 + exp(-a));
        break;
    case 3:
        a = a / (1 + exp(-a)) * b[i];
        break;
    case 4:
    {
        // Gaussian CDF via the Abramowitz-Stegun 7.1.26 erf approximation.
        float u = abs(a) * 0.70710678118f, t = 1.f / (1.f + 0.3275911f * u);
        float tail =
            (((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t) *
            exp(-u * u);
        a *= a < 0 ? 0.5f * tail : 1.f - 0.5f * tail;
        break;
    }
    case 5:
        a = max(a, 0.f);
        break;
    case 6:
        a = a < 0 ? exp(a) - 1 : a;
        break;
    case 7:
    {
        float z = sin(exp(b[c]) * a);
        a += z * z / (exp(g[c]) + 1e-9f);
        break;
    }
    case 8:
        a += b[c];
        break;
    case 9:
        a /= 1 + exp(-b[c]);
        break;
    case 10:
        a = tanh(clamp(a, -10.f, 10.f));
        break;
    }
    y[i] = a;
}
template<typename Store>
inline void audio_rotate(device const float* x, device Store* y, uint4 p, uint i, uint outputRow) {
    uint h = p.x / 2, j = i % h, a = i / h * p.x;
    float angle = float(p.z + i / h / p.y) * pow(float(p.w & 0x7fffffff), -float(j) / h);
    float c = cos(angle), s = sin(angle);
    const uint output = outputRow * p.x * p.y + a + j;
    y[output] = Store(c * x[a + j] - s * x[a + j + h]);
    y[output + h] = Store(s * x[a + j] + c * x[a + j + h]);
}
kernel void audio_rope(device const float* x, device float* y, AP) {
    audio_rotate(x, y, p, i, p.w >> 31 ? 0 : p.z);
}
kernel void audio_rope_store_half(device const float* x, device half* y, AP) {
    audio_rotate(x, y, p, i, p.z);
}
kernel void audio_rope_store_half_suffix(device const float* x, device half* y, AP) {
    audio_rotate(x, y, uint4(p.x, p.y, p.z & 65535, p.w), i, p.z >> 16);
}
kernel void audio_store(device const float* x, device float* y, AP) {
    y[p.x + i] = x[i];
}
kernel void audio_store_half(device const float* x, device half* y, AP) {
    y[p.x + i] = half(x[i]);
}
kernel void audio_copy_half(device const half* x, device half* y, AP) {
    y[p.x + i] = x[i];
}
// A SIMD group normalizes and rotates one Q/K head, or copies a V head.
kernel void audio_predictor_norm_rope_store(device const float* q [[buffer(0)]],
                                            device const float* k [[buffer(1)]],
                                            device const float* v [[buffer(2)]],
                                            device const float* qNorm [[buffer(3)]],
                                            device const float* kNorm [[buffer(4)]],
                                            device float* query [[buffer(5)]],
                                            device float* keys [[buffer(6)]],
                                            device float* values [[buffer(7)]],
                                            constant uint4& p [[buffer(8)]],
                                            uint i [[thread_position_in_grid]],
                                            uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint dim = 128, halfDim = dim / 2;
    const uint head = i / 32;
    if (head >= p.x + p.y) {
        const uint source = (head - p.x - p.y) * dim;
        const uint target = p.z * p.y * dim + source;
        for (uint j = lane; j < dim; j += 32) {
            values[target + j] = v[source + j];
        }
        return;
    }

    const bool isQuery = head < p.x;
    device const float* input = isQuery ? q + head * dim : k + (head - p.x) * dim;
    device const float* weight = isQuery ? qNorm : kNorm;
    device float* output = isQuery ? query + head * dim : keys + (p.z * p.y + head - p.x) * dim;
    float sumSquares = 0;
    for (uint j = lane; j < dim; j += 32) {
        const float value = input[j];
        sumSquares += value * value;
    }
    const float inverseRms = rsqrt(simd_sum(sumSquares) / dim + 1e-6f);
    for (uint j = lane; j < halfDim; j += 32) {
        const float lo = input[j] * inverseRms * weight[j];
        const float hi = input[j + halfDim] * inverseRms * weight[j + halfDim];
        const float angle = float(p.z) * pow(float(p.w), -float(j) / halfDim);
        const float c = cos(angle), s = sin(angle);
        output[j] = c * lo - s * hi;
        output[j + halfDim] = s * lo + c * hi;
    }
}
// One SIMD group per causal query head. Each lane holds 2 or 4 dimensions.
kernel void audio_causal(device const float* q, device const float* k, device const float* v, device float* y, AL) {
    uint h = i / 32, t = h / p.y + p.w, kv = (h % p.y) / (p.y / p.z), dim = p.x & 255, window = p.x >> 8;
    uint start = t + 1 > window ? t + 1 - window : 0;
    float4 a = 0, b = 0;
    for (uint j = 0; j < dim / 32; j++) {
        a[j] = q[h * dim + l + 32 * j] * rsqrt(float(dim));
    }
    float m = -INFINITY, z = 0;
    for (uint r = start; r <= t; r++) {
        uint o = (r * p.z + kv) * dim + l;
        float u = 0;
        for (uint j = 0; j < dim / 32; j++) {
            u += a[j] * k[o + 32 * j];
        }
        u = simd_sum(u);
        float mx = max(m, u), f = exp(m - mx), g = exp(u - mx);
        z = z * f + g;
        m = mx;
        for (uint j = 0; j < dim / 32; j++) {
            b[j] = b[j] * f + g * v[o + 32 * j];
        }
    }
    for (uint j = 0; j < dim / 32; j++) {
        y[h * dim + l + 32 * j] = b[j] / z;
    }
}
// For a long Talker prefix, process disjoint KV tiles in parallel. The two
// query heads sharing each KV head reuse the same key and value loads.
template<typename Store, bool Split = false>
inline void audio_causal_tile(device const float* q, device const Store* k, device const Store* v,
                              device float* partial, uint4 p, uint i, uint l,
                              device const Store* prefixK = nullptr, device const Store* prefixV = nullptr) {
    constexpr uint dim = 128, tileSize = 128, stride = dim + 2;
    const uint group = i / 32, tiles = p.x & 255, tile = group % tiles;
    const uint history = Split ? 0 : p.x >> 8;
    const uint prefix = Split ? p.x >> 8 : 0;
    const uint pair = group / tiles, keyHead = pair % p.z;
    const uint causalEnd = p.w + pair / p.z + 1;
    const uint start = (causalEnd > p.y ? causalEnd - p.y : 0) + tile * tileSize;
    const uint end = min(start + tileSize, causalEnd);
    device float* first = partial + ((2 * pair) * tiles + tile) * stride;
    device float* second = first + tiles * stride;
    if (start >= end) {
        if (!l) first[dim + 1] = second[dim + 1] = 0;
        return;
    }
    float4 a, b, sumA = 0, sumB = 0;
    const uint qBase = 2 * pair * dim + l;
#pragma unroll
    for (uint j = 0; j < 4; ++j) {
        a[j] = q[qBase + 32 * j] * rsqrt(float(dim));
        b[j] = q[qBase + dim + 32 * j] * rsqrt(float(dim));
    }
    float2 maximum = -INFINITY, denominator = 0;
    for (uint row = start; row < end; ++row) {
        const bool usePrefix = Split && row < prefix;
        const uint localRow = usePrefix ? row : row - prefix;
        const uint offset = (localRow * p.z + keyHead) * dim + l;
        device const Store* keys = usePrefix ? prefixK : k;
        device const Store* values = usePrefix ? prefixV : v;
        float2 score = 0;
#pragma unroll
        for (uint j = 0; j < 4; ++j) {
            const float key = keys[offset + 32 * j];
            score += float2(a[j], b[j]) * key;
        }
        score = float2(simd_sum(score.x), simd_sum(score.y));
        // Earlier paragraphs are conditioning, not competing text or EOS.
        // Leave them visible at low weight even when the cache is nearly full.
        if (row < history) score -= 18.0f;
        const float2 nextMax = max(maximum, score);
        const bool2 newMax = score > maximum;
        const float2 scale = exp(select(score - nextMax, maximum - nextMax, newMax));
        const float2 keep = select(float2(1), scale, newMax), add = select(scale, float2(1), newMax);
        denominator = denominator * keep + add;
        maximum = nextMax;
#pragma unroll
        for (uint j = 0; j < 4; ++j) {
            const float value = values[offset + 32 * j];
            sumA[j] = sumA[j] * keep.x + add.x * value;
            sumB[j] = sumB[j] * keep.y + add.y * value;
        }
    }
#pragma unroll
    for (uint j = 0; j < 4; ++j) {
        first[l + 32 * j] = sumA[j];
        second[l + 32 * j] = sumB[j];
    }
    if (!l) {
        first[dim] = maximum.x;
        second[dim] = maximum.y;
        first[dim + 1] = denominator.x;
        second[dim + 1] = denominator.y;
    }
}

kernel void audio_causal_tiles(device const float* q, device const float* k, device const float* v,
                               device float* partial, AL) {
    audio_causal_tile(q, k, v, partial, p, i, l);
}

kernel void audio_causal_tiles_half(device const float* q, device const half* k, device const half* v,
                                    device float* partial, AL) {
    audio_causal_tile(q, k, v, partial, p, i, l);
}

kernel void audio_causal_tiles_half_prefix(device const float* q, device const half* k, device const half* v,
                                           device float* partial, device const half* prefixK,
                                           device const half* prefixV, AL) {
    audio_causal_tile<half, true>(q, k, v, partial, p, i, l, prefixK, prefixV);
}

kernel void audio_causal_merge(device const float* partial, device float* output, AL) {
    constexpr uint dim = 128, stride = dim + 2;
    const uint head = i / 32;
    device const float* tile = partial + head * p.x * stride;
    float4 sum = 0;
    float maximum = -INFINITY, denominator = 0;
    for (uint index = 0; index < p.x; ++index, tile += stride) {
        const float count = tile[dim + 1];
        if (!count) continue;
        const float nextMax = max(maximum, tile[dim]);
        const float keep = exp(maximum - nextMax), add = exp(tile[dim] - nextMax);
        denominator = denominator * keep + count * add;
        maximum = nextMax;
#pragma unroll
        for (uint j = 0; j < 4; ++j) {
            sum[j] = sum[j] * keep + tile[l + 32 * j] * add;
        }
    }
#pragma unroll
    for (uint j = 0; j < 4; ++j) {
        output[head * dim + l + 32 * j] = sum[j] / denominator;
    }
}

// The single-row Predictor has 128-wide heads and attends to its entire
// short KV prefix. One of the online softmax multipliers is always one.
kernel void audio_predictor_causal(device const float* q, device const float* k,
                                    device const float* v, device float* y, AL) {
    constexpr uint dim = 128;
    const uint head = i / 32, kvHead = head / (p.y / p.z);
    float4 a, b = 0;
#pragma unroll
    for (uint j = 0; j < dim / 32; ++j) {
        a[j] = q[head * dim + l + 32 * j] * rsqrt(float(dim));
    }
    float m = -INFINITY, z = 0;
    for (uint r = 0; r <= p.w; ++r) {
        const uint offset = (r * p.z + kvHead) * dim + l;
        float u = 0;
#pragma unroll
        for (uint j = 0; j < dim / 32; ++j) {
            u += a[j] * k[offset + 32 * j];
        }
        u = simd_sum(u);
        const float mx = max(m, u);
        const bool newMax = u > m;
        const float scale = exp(newMax ? m - mx : u - mx);
        const float f = newMax ? scale : 1.f, g = newMax ? 1.f : scale;
        z = z * f + g;
        m = mx;
#pragma unroll
        for (uint j = 0; j < dim / 32; ++j) {
            b[j] = b[j] * f + g * v[offset + 32 * j];
        }
    }
#pragma unroll
    for (uint j = 0; j < dim / 32; ++j) {
        y[head * dim + l + 32 * j] = b[j] / z;
    }
}
// Two neighboring query heads share one KV head. Keep the two online
// softmax states independent and reuse the K/V loads within each lane.
kernel void audio_predictor_causal_pair(device const float* q, device const float* k,
                                        device const float* v, device float* y, AL) {
    constexpr uint dim = 128;
    const uint kvHead = i / 32, qBase = 2 * kvHead * dim + l;
    float4 q0, q1, v0 = 0, v1 = 0;
#pragma unroll
    for (uint j = 0; j < dim / 32; ++j) {
        const uint offset = qBase + 32 * j;
        q0[j] = q[offset] * rsqrt(float(dim));
        q1[j] = q[offset + dim] * rsqrt(float(dim));
    }
    float2 maximum = -INFINITY, denominator = 0;
    for (uint r = 0; r <= p.w; ++r) {
        const uint offset = (r * p.z + kvHead) * dim + l;
        float2 score = 0;
#pragma unroll
        for (uint j = 0; j < dim / 32; ++j) {
            const float key = k[offset + 32 * j];
            score.x += q0[j] * key;
            score.y += q1[j] * key;
        }
        score = float2(simd_sum(score.x), simd_sum(score.y));
        const float2 nextMax = max(maximum, score);
        const bool2 newMax = score > maximum;
        const float2 scale = exp(select(score - nextMax, maximum - nextMax, newMax));
        const float2 f = select(float2(1), scale, newMax);
        const float2 g = select(scale, float2(1), newMax);
        denominator = denominator * f + g;
        maximum = nextMax;
#pragma unroll
        for (uint j = 0; j < dim / 32; ++j) {
            const float value = v[offset + 32 * j];
            v0[j] = v0[j] * f.x + g.x * value;
            v1[j] = v1[j] * f.y + g.y * value;
        }
    }
#pragma unroll
    for (uint j = 0; j < dim / 32; ++j) {
        const uint offset = qBase + 32 * j;
        y[offset] = v0[j] / denominator.x;
        y[offset + dim] = v1[j] / denominator.y;
    }
}
#undef AP
#undef AL
#define AP                                                                                                             \
    constant uint4 &p [[buffer(7)]]                                                                                    \
    ,                                                                                                                  \
        uint i [[thread_position_in_grid]]
#define AL AP, uint l [[thread_index_in_simdgroup]]
// Reflect-padded Hann STFT and triangular mel filters.
kernel void audio_spectrum(device const float* x, device const float2* basis, device float* y, AL) {
    uint f = (i / 32) % 513, frame = (i / 32 / 513) * 4;
    float2 a[4] = {};
    for (uint k = l; k < 1024; k += 32) {
        float2 coeff = basis[f * 1024 + k];
#pragma unroll
        for (uint h = 0; h < 4; h++) {
            int j = abs(int((frame + h) * 256 + k) - 512);
            if (j >= int(p.x)) {
                j = 2 * int(p.x) - 2 - j;
            }
            a[h] += coeff * x[max(j, 0)];
        }
    }
#pragma unroll
    for (uint h = 0; h < 4; h++) {
        float2 v = simd_sum(a[h]);
        if (!l && frame + h < p.y) {
            y[(frame + h) * 513 + f] = length(v);
        }
    }
}
kernel void audio_logmel(device const float* x, device const float* bank, device float* y, AL) {
    uint r = i / 32;
    float s = 0;
    for (uint j = l; j < 513; j += 32) {
        s += x[r / p.x * 513 + j] * bank[r % p.x * 513 + j];
    }
    s = simd_sum(s);
    if (!l) {
        y[r] = log(max(1e-5f, s));
    }
}
kernel void audio_slice(device const float* x, device float* y, AP) {
    y[(i / p.x) * p.z + i % p.x + (p.w >> 16)] = x[(i / p.x) * p.y + i % p.x + (p.w & 65535)];
}
kernel void audio_stats(device const float* x, device const float* a, device float* y, AL) {
    uint c = i / 32;
    float m = -INFINITY;
    if (p.z) {
        for (uint j = l; j < p.x; j += 32) {
            m = max(m, a[j * p.y + c]);
        }
        m = simd_max(m);
    }
    float z = 0, s = 0, v = 0;
    for (uint j = l; j < p.x; j += 32) {
        uint k = j * p.y + c;
        float w = p.z ? exp(a[k] - m) : 1.f;
        s += w * x[k];
        z += w;
    }
    z = simd_sum(z);
    s = simd_sum(s) / z;
    for (uint j = l; j < p.x; j += 32) {
        uint k = j * p.y + c;
        float d = x[k] - s;
        v += (p.z ? exp(a[k] - m) : 1.f) * d * d;
    }
    v = sqrt(max(simd_sum(v) / z, 1e-12f));
    if (p.w) {
        for (uint j = l; j < p.x; j += 32) {
            y[j * 3 * p.y + c] = x[j * p.y + c];
            y[j * 3 * p.y + p.y + c] = s;
            y[j * 3 * p.y + 2 * p.y + c] = v;
        }
    } else if (!l) {
        y[c] = s;
        if (p.z) {
            y[p.y + c] = v;
        }
    }
}
// Residual vector quantization. Scores are squared Euclidean distances.
kernel void
audio_distance(device const float* x, device const float* book, device const float* count, device float* score, AL) {
    uint c = (i / 32) % p.y, frame = (i / 32 / p.y) * 4;
    float4 d = 0;
    float u = max(1e-5f, count[c]);
    for (uint j = l; j < p.x; j += 32) {
        float value = book[c * p.x + j] / u;
#pragma unroll
        for (uint h = 0; h < 4; h++) {
            float a = x[min(frame + h, p.z - 1) * p.x + j] - value;
            d[h] += a * a;
        }
    }
    d = simd_sum(d);
    if (!l) {
        for (uint h = 0; h < 4 && frame + h < p.z; h++) {
            score[(frame + h) * p.y + c] = d[h];
        }
    }
}
kernel void audio_quantize(device float* x, device const float* book, device const float* count,
                           device const float* score, device uint* ids, AL) {
    uint r = i / 32, c = 0;
    float m = INFINITY;
    for (uint j = l; j < p.y; j += 32) {
        float s = score[r * p.y + j];
        if (s < m) {
            c = j;
            m = s;
        }
    }
    float best = simd_min(m);
    c = simd_min(best == m ? c : p.y);
    if (!l) {
        ids[r * p.z + p.w] = c;
    }
    for (uint j = l; j < p.x; j += 32) {
        x[r * p.x + j] -= book[c * p.x + j] / max(1e-5f, count[c]);
    }
}
#undef AP
#undef AL

// Gather one codebook and accumulate it into a time-major decoder input.
kernel void audio_dequantize(device const uint* ids, device const float* book, device const float* count,
                             device float* y, constant uint4& p [[buffer(7)]], uint i [[thread_position_in_grid]]) {
    uint id = ids[i / p.x * p.y + p.z];
    float a = book[id * p.x + i % p.x] / max(1e-5f, count[id]);
    y[i] = p.w ? a + y[i] : a;
}

// Pack one 8x16 MMA panel per input-channel group. Taps are kept in
// checkpoint order so both directions use the original FP32 reduction.
kernel void audio_pack_conv(device const float* w, device float* out, constant uint4& p [[buffer(7)]],
                            uint id [[thread_position_in_grid]]) {
    uint tap = id % p.z, pair = id / p.z;
    uint c = p.w ? pair / p.y : pair % p.x, o = p.w ? pair % p.y : pair / p.x;
    out[audio_panel_index(c, o, tap, p.x, p.z)] = w[id];
}
kernel void audio_conv_panel(device const float* x, device const float* w, device const float* bias, device float* out,
                             constant uint4& p [[buffer(7)]], uint id [[thread_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]]) {
    uint C = p.x, N = p.y, K = p.z & 255, S = p.w & 255, D = (p.w >> 8) & 255;
    uint n = (p.w >> 20) | ((p.z >> 16) << 12);
    bool tr = p.w & 65536, centered = p.w & 131072;
    uint row = ((lane / 4) & 4) + ((lane / 2) % 4), col = ((lane / 4) & 2) * 2 + (lane % 2) * 2;
    uint tile = id / 32, block = tile / (N / 16), phase = tr ? block % S : 0;
    uint r = (tr ? block / S : block) * 16 + row, c = tile % (N / 16) * 16 + col;
    uint rows = tr ? n : (n + S - 1) / S;
    simdgroup_float8x8 acc[2][2];

#pragma unroll
    for (uint i = 0; i < 2; i++)
#pragma unroll
        for (uint j = 0; j < 2; j++) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8>(0.f);
        }
    for (uint tap = phase; tap < K; tap += tr ? S : 1) {
        int start = tr ? int(r) - int(tap / S) : int(r * S + tap * D) - int(centered ? K / 2 * D : (K - 1) * D + 1 - S);
        uint addr[2];

#pragma unroll
        for (uint i = 0; i < 2; i++) {
            int t = start + int(i * 8 * (tr ? 1 : S));
            if (p.z & 256) {
                t = clamp(t, 0, int(n) - 1);
            }
            addr[i] = uint(t) < n ? uint(t) * C + col : 0xffffffff;
        }
        uint base = ((c / 16) * K + tap) * C * 16 + row * 8 + col;
        for (uint k = 0; k < C; k += 8) {
            simdgroup_float8x8 a[2], b[2];

#pragma unroll
            for (uint i = 0; i < 2; i++) {
                float2 v = addr[i] != 0xffffffff ? *reinterpret_cast<device const float2*>(x + addr[i] + k) : float2(0);
                a[i].thread_elements()[0] = v.x;
                a[i].thread_elements()[1] = v.y;
            }

#pragma unroll
            for (uint i = 0; i < 2; i++) {
                float2 u = *reinterpret_cast<device const float2*>(w + base + 16 * k + i * 64);
                b[i].thread_elements()[0] = u.x;
                b[i].thread_elements()[1] = u.y;
            }

#pragma unroll
            for (uint i = 0; i < 2; i++)
#pragma unroll
                for (uint j = 0; j < 2; j++) {
                    simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
                }
        }
    }

#pragma unroll
    for (uint i = 0; i < 2; i++) {
        if (r + i * 8 < rows) {
            uint t = tr ? (r + i * 8) * S + phase : r + i * 8;

#pragma unroll
            for (uint j = 0; j < 2; j++)
#pragma unroll
                for (uint z = 0; z < 2; z++) {
                    uint o = c + j * 8 + z;
                    out[t * N + o] = acc[i][j].thread_elements()[z] + ((p.w & 524288) ? bias[o] : 0.f);
                }
        }
    }
}


// A mono causal filter can broadcast the same set of samples across
// consecutive channels. Pad the remaining SIMD lanes with zero.
kernel void audio_conv_mono(device const float* x, device const float* w, device const float* b, device float* out,
                            constant uint4& p [[buffer(7)]], uint id [[thread_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
    uint offset = (id / 32) * 8, t = offset / p.y, c = offset % p.y, k = p.z;
    int pos = int(t + lane + 1) - int(k);
    float4 a = 0, beta = 0;
    if (lane < k && pos >= 0) {
        float sample = x[pos];
        for (uint j = 0; j < 4; j++) {
            a[j] = sample * w[(c + j) * k + lane];
            beta[j] = sample * w[(c + 4 + j) * k + lane];
        }
    }
    a = simd_sum(a);
    beta = simd_sum(beta);
    if (!lane) {
        *reinterpret_cast<device float4*>(out + offset) = a + *reinterpret_cast<device const float4*>(b + c);
        *reinterpret_cast<device float4*>(out + offset + 4) = beta + *reinterpret_cast<device const float4*>(b + c + 4);
    }
}

// Propose with FP32 arithmetic. The host verifies each proposal against its
// original top-k distribution and only consumes logits from verified prefixes.
kernel void audio_predictor_propose(device const float* logits, device const float* draws,
                                    device uint* proposals, device uint* ranked, constant uint4& p [[buffer(7)]],
                                    uint i [[thread_index_in_threadgroup]]) {
    constexpr uint count = 2048, top = 50, threads = 256;
    threadgroup float scores[count];
    threadgroup ushort ids[count];
    threadgroup float weights[top];
    for (uint j = i; j < count; j += threads) {
        float v = logits[p.x + j];
        scores[j] = isfinite(v) ? v : -INFINITY;
        ids[j] = ushort(j);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Keep 64 candidates per block so every merge can discard its lower
    // half. The final block contains the full top 50 in their original order.
    constexpr uint kept = 64;
    for (uint width = 2; width <= kept; width *= 2) {
        for (uint halfWidth = width / 2; halfWidth; halfWidth /= 2) {
            for (uint pair = i; pair < count / 2; pair += threads) {
                uint left = (pair / halfWidth) * (2 * halfWidth) + pair % halfWidth;
                uint right = left + halfWidth;
                float a = scores[left], b = scores[right];
                ushort ai = ids[left], bi = ids[right];
                bool below = a < b || (a == b && ai > bi);
                if (below == (width == kept || (left & width) == 0)) {
                    scores[left] = b;
                    scores[right] = a;
                    ids[left] = bi;
                    ids[right] = ai;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    for (uint span = 2 * kept; span <= count; span *= 2) {
        for (uint j = i; j < count / span * kept; j += threads) {
            const uint base = j / kept * span, rank = j % kept;
            const uint left = base + rank, right = base + span / 2 + kept - 1 - rank;
            const float a = scores[left], b = scores[right];
            const ushort ai = ids[left], bi = ids[right];
            if (a < b || (a == b && ai > bi)) {
                scores[left] = b;
                ids[left] = bi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Comparing a descending block with a reversed one leaves a bitonic
        // sequence of winners. Merge only those winners in descending order.
        for (uint halfWidth = kept / 2; halfWidth; halfWidth /= 2) {
            for (uint j = i; j < count / span * (kept / 2); j += threads) {
                const uint base = j / (kept / 2) * span, pair = j % (kept / 2);
                const uint left = base + pair / halfWidth * (2 * halfWidth) + pair % halfWidth;
                const uint right = left + halfWidth;
                const float a = scores[left], b = scores[right];
                const ushort ai = ids[left], bi = ids[right];
                if (a < b || (a == b && ai > bi)) {
                    scores[left] = b;
                    scores[right] = a;
                    ids[left] = bi;
                    ids[right] = ai;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (i < top) {
        weights[i] = exp((scores[i] - scores[0]) / 0.9f);
        if (p.z) ranked[(p.y - 1) * top + i] = ids[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i == 0) {
        float total = 0;
        for (uint j = 0; j < top; ++j) {
            total += weights[j];
        }
        float threshold = draws[p.y - 1] * total;
        float cumulative = 0;
        uint selected = top - 1;
        for (uint j = 0; j < top; ++j) {
            cumulative += weights[j];
            if (cumulative > threshold) {
                selected = j;
                break;
            }
        }
        proposals[p.y] = ids[selected];
    }
}

kernel void audio_predictor_embed(device const uint* proposals, device const ushort* weights,
                                  device uint* output, constant uint4& p [[buffer(7)]],
                                  uint i [[thread_position_in_grid]]) {
    // Match the host's BF16 expansion bit for bit.
    output[i] = uint(weights[proposals[p.x] * p.y + i]) << 16;
}

// Each SIMD group computes one dot product. All lanes use the same block scale.
kernel void audio_dense_int8(device const float4* x [[buffer(0)]], device const char4* w [[buffer(1)]],
                             device float* y [[buffer(2)]], device const float* scales [[buffer(3)]],
                             constant uint4& p [[buffer(7)]], uint i [[thread_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]]) {
    uint row = i / 32, c = row % p.y, width = p.x / 4;
    float sum = 0;
    for (uint j = lane; j < width; j += 32) {
        uint index = c * width + j;
        sum += dot(x[(row / p.y) * width + j], float4(w[p.z + index])) * scales[p.w + index / 32];
    }
    float value = simd_sum(sum);
    if (!lane) y[row] = value;
}

template <uint Width>
inline float audio_int8_decode_dot(device const float4* x, device const char4* weights,
                                   device const float* scales, uint lane) {
    float sum = 0;
#pragma unroll 4
    for (uint block = 0; block < Width / 32; ++block) {
        const uint j = block * 32 + lane;
        sum += dot(x[j], float4(weights[j])) * scales[block];
    }
    return simd_sum(sum);
}

// Single-row projections use fixed widths so the compiler can unroll the
// loads. Keep one accumulator per lane and the original SIMD reduction.
kernel void audio_dense_int8_decode(device const float4* x [[buffer(0)]], device const char4* w [[buffer(1)]],
                                    device float* y [[buffer(2)]], device const float* scales [[buffer(3)]],
                                    constant uint4& p [[buffer(7)]], uint i [[thread_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    const uint row = i / 32, width = p.x / 4;
    w += p.z + row * width;
    scales += p.w + row * (width / 32);
    float value;
    switch (p.x) {
    case 1024: value = audio_int8_decode_dot<256>(x, w, scales, lane); break;
    case 2048: value = audio_int8_decode_dot<512>(x, w, scales, lane); break;
    case 3072: value = audio_int8_decode_dot<768>(x, w, scales, lane); break;
    default: value = audio_int8_decode_dot<1536>(x, w, scales, lane); break;
    }
    if (!lane) y[row] = value;
}

// Each SIMD group produces two Q channels and one K and V channel,
// loading each activation lane once for all four dot products.
template <uint Width>
inline void audio_int8_qkv(device const float4* x,
                           device const char4* q,
                           device const float* qScales,
                           device const char4* k,
                           device const float* kScales,
                           device const char4* v,
                           device const float* vScales,
                           device float* qOut,
                           device float* kOut,
                           device float* vOut,
                           constant uint4& p,
                           uint i,
                           uint lane) {
    constexpr uint blocks = Width / 32;
    const uint row = i / 32;
    q += (p.x & 0xffff) + 2 * row * Width;
    k += (p.y & 0xffff) + row * Width;
    v += (p.z & 0xffff) + row * Width;
    qScales += (p.x >> 16) + 2 * row * blocks;
    kScales += (p.y >> 16) + row * blocks;
    vScales += (p.z >> 16) + row * blocks;
    float q0Sum = 0, q1Sum = 0, kSum = 0, vSum = 0;
#pragma unroll 4
    for (uint block = 0; block < blocks; ++block) {
        const uint j = block * 32 + lane;
        const float4 input = x[j];
        q0Sum += dot(input, float4(q[j])) * qScales[block];
        q1Sum += dot(input, float4(q[Width + j])) * qScales[blocks + block];
        kSum += dot(input, float4(k[j])) * kScales[block];
        vSum += dot(input, float4(v[j])) * vScales[block];
    }
    const float q0 = simd_sum(q0Sum), q1 = simd_sum(q1Sum);
    const float key = simd_sum(kSum), value = simd_sum(vSum);
    if (!lane) {
        qOut[2 * row] = q0;
        qOut[2 * row + 1] = q1;
        kOut[row] = key;
        vOut[row] = value;
    }
}

kernel void audio_predictor_int8_qkv(device const float4* x [[buffer(0)]],
                                     device const char4* q [[buffer(1)]],
                                     device const float* qScales [[buffer(2)]],
                                     device const char4* k [[buffer(3)]],
                                     device const float* kScales [[buffer(4)]],
                                     device const char4* v [[buffer(5)]],
                                     device const float* vScales [[buffer(6)]],
                                     device float* qOut [[buffer(7)]],
                                     device float* kOut [[buffer(8)]],
                                     device float* vOut [[buffer(9)]],
                                     constant uint4& p [[buffer(10)]],
                                     uint i [[thread_position_in_grid]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    audio_int8_qkv<256>(x, q, qScales, k, kScales, v, vScales, qOut, kOut, vOut, p, i, lane);
}

kernel void audio_talker_int8_qkv(device const float4* x [[buffer(0)]],
                                  device const char4* q [[buffer(1)]],
                                  device const float* qScales [[buffer(2)]],
                                  device const char4* k [[buffer(3)]],
                                  device const float* kScales [[buffer(4)]],
                                  device const char4* v [[buffer(5)]],
                                  device const float* vScales [[buffer(6)]],
                                  device float* qOut [[buffer(7)]],
                                  device float* kOut [[buffer(8)]],
                                  device float* vOut [[buffer(9)]],
                                  constant uint4& p [[buffer(10)]],
                                  uint i [[thread_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    audio_int8_qkv<512>(x, q, qScales, k, kScales, v, vScales, qOut, kOut, vOut, p, i, lane);
}

// The MLP projects the activation into gate and up. Each lane keeps
// the original accumulator and scale order.
template <uint Width>
inline void audio_int8_swiglu(device const float4* x,
                              device const char4* gate,
                              device const float* gateScales,
                              device const char4* up,
                              device const float* upScales,
                              device float* y,
                              constant uint4& p,
                              uint i,
                              uint lane) {
    constexpr uint blocks = Width / 32;
    const uint row = i / 32;
    gate += p.x + row * Width;
    gateScales += p.y + row * blocks;
    up += p.z + row * Width;
    upScales += p.w + row * blocks;
    float gateSum = 0, upSum = 0;
#pragma unroll 4
    for (uint block = 0; block < blocks; ++block) {
        const uint j = block * 32 + lane;
        const float4 input = x[j];
        gateSum += dot(input, float4(gate[j])) * gateScales[block];
        upSum += dot(input, float4(up[j])) * upScales[block];
    }
    const float g = simd_sum(gateSum), u = simd_sum(upSum);
    if (!lane) y[row] = g / (1 + exp(-g)) * u;
}

kernel void audio_predictor_int8_swiglu(device const float4* x [[buffer(0)]],
                                        device const char4* gate [[buffer(1)]],
                                        device const float* gateScales [[buffer(2)]],
                                        device const char4* up [[buffer(3)]],
                                        device const float* upScales [[buffer(4)]],
                                        device float* y [[buffer(5)]],
                                        constant uint4& p [[buffer(7)]],
                                        uint i [[thread_position_in_grid]],
                                        uint lane [[thread_index_in_simdgroup]]) {
    audio_int8_swiglu<256>(x, gate, gateScales, up, upScales, y, p, i, lane);
}

kernel void audio_talker_int8_swiglu(device const float4* x [[buffer(0)]],
                                     device const char4* gate [[buffer(1)]],
                                     device const float* gateScales [[buffer(2)]],
                                     device const char4* up [[buffer(3)]],
                                     device const float* upScales [[buffer(4)]],
                                     device float* y [[buffer(5)]],
                                     constant uint4& p [[buffer(7)]],
                                     uint i [[thread_position_in_grid]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    audio_int8_swiglu<512>(x, gate, gateScales, up, upScales, y, p, i, lane);
}

kernel void audio_dense_mapped(device const float4* x [[buffer(0)]], device const bfloat4* w [[buffer(1)]],
                               device float* y [[buffer(2)]], constant uint4& p [[buffer(7)]],
                               uint i [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint row = i / 32, c = row % p.y, width = p.x / 4;
    float4 sum = 0;
    for (uint j = lane; j < width; j += 32)
        sum += float4(w[p.z + c * width + j]) * x[(row / p.y) * width + j];
    float value = simd_sum(sum.x + sum.y + sum.z + sum.w);
    if (!lane) y[row] = value;
}

// Reuse a weight vector for four prefill rows. Each row keeps the same
// per-lane multiply-accumulate and SIMD reduction as audio_dense_mapped.
kernel void audio_dense_mapped_rows4(device const float4* x [[buffer(0)]], device const bfloat4* w [[buffer(1)]],
                                     device float* y [[buffer(2)]], constant uint4& p [[buffer(7)]],
                                     uint i [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint rowsPerGroup = 4;
    const uint group = i / 32;
    const uint channel = group % p.y;
    const uint first = (group / p.y) * rowsPerGroup;
    const uint width = p.x / 4;
    uint offsets[rowsPerGroup];
    float4 sums[rowsPerGroup];
    #pragma unroll
    for (uint r = 0; r < rowsPerGroup; ++r) {
        offsets[r] = min(first + r, p.w - 1) * width;
        sums[r] = 0;
    }
    for (uint j = lane; j < width; j += 32) {
        const float4 weight = float4(w[p.z + channel * width + j]);
        #pragma unroll
        for (uint r = 0; r < rowsPerGroup; ++r) {
            sums[r] += weight * x[offsets[r] + j];
        }
    }
    #pragma unroll
    for (uint r = 0; r < rowsPerGroup; ++r) {
        const float4 sum = sums[r];
        const float value = simd_sum(sum.x + sum.y + sum.z + sum.w);
        if (!lane && first + r < p.w) y[(first + r) * p.y + channel] = value;
    }
}
