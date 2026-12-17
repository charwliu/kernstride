// The BF16 block index uses four projected query heads and pools four key rows per block.
// Pooling and RMS/RoPE rounding follow Splash's block_indexer.metal.
inline void
tensor_index_normalize_bf16(float value, const device uchar* gain, const device float* frequencies, uint bytes,
                            uint position, threadgroup float* sums, threadgroup float* normalized, device bfloat* out,
                            uint d, uint lane, uint simd) {
    const float square = simd_sum(value * value);
    if (lane == 0) {
        sums[simd] = square;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.f;
    for (uint i = 0; i < 4; ++i) {
        total += sums[i];
    }
    const float inverse = fast::rsqrt(total / 128.f + 1e-6f);
    normalized[d] = value * inverse * (1.f + tensor_graph_bf16(gain, d));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float result = normalized[d];
    if (d < 64) {
        const uint pair = d % 32;
        const float angle = bytes >= (35ul + 3ul * position) * 4 && frequencies[0] < 0
                                ? frequencies[32 + 3 * position + pair % 3] * abs(frequencies[pair])
                                : float(position) * frequencies[pair];
        const float cosine = fast::cos(angle), sine = fast::sin(angle);
        result = d < 32 ? result * cosine - normalized[d + 32] * sine : result * cosine + normalized[d - 32] * sine;
    }
    out[d] = bfloat(result);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

kernel void
tensor_index_queries_bf16(const device float* input [[buffer(0)]], const device uchar* gain [[buffer(1)]],
                          const device float* frequencies [[buffer(2)]], constant uint& bytes [[buffer(7)]],
                          const device uint& first [[buffer(3)]], const device uint4* tree [[buffer(4)]],
                          device bfloat* output [[buffer(5)]], constant uint& branched [[buffer(6)]],
                          uint2 group [[threadgroup_position_in_grid]], uint d [[thread_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
    const uint pos = first + (branched ? tree[group.y].z : group.y);
    const ulong offset = (ulong(group.y) * 4 + group.x) * 128;
    threadgroup float sums[4], normalized[128];
    tensor_index_normalize_bf16(
        input[offset + d], gain, frequencies, bytes, pos, sums, normalized, output + offset, d, lane, simd);
}

kernel void
tensor_index_pool_tree_bf16(const device float* input [[buffer(0)]], const device bfloat* pending [[buffer(1)]],
                            const device uchar* gain [[buffer(2)]], const device float* frequencies [[buffer(3)]],
                            constant uint& bytes [[buffer(7)]], const device uint& first [[buffer(4)]],
                            const device uint4* tree [[buffer(5)]], device bfloat* output [[buffer(6)]],
                            uint row [[threadgroup_position_in_grid]], uint d [[thread_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
    const uint last = first + tree[row].z;
    if (last % 4 != 3) {
        return;
    }
    const uint pos = last - 3;
    uint path[4];
    uint node = row;
    for (uint t = 4; t-- > 0 && pos + t >= first;) {
        path[t] = node;
        node = tree[node].y;
    }
    float sum = 0.f;
    for (uint t = 0; t < 4; ++t) {
        sum +=
            pos + t < first ? float(pending[ulong(pos + t) * 128 + d]) : float(bfloat(input[ulong(path[t]) * 128 + d]));
    }
    threadgroup float sums[4], normalized[128];
    tensor_index_normalize_bf16(
        sum * 0.25f, gain, frequencies, bytes, pos, sums, normalized, output + row * 128, d, lane, simd);
}

kernel void
tensor_index_append_batch_bf16(const device float* input [[buffer(0)]], const device uchar* gain [[buffer(1)]],
                               const device float* frequencies [[buffer(2)]], constant uint& bytes [[buffer(7)]],
                               const device uint& first [[buffer(3)]], device bfloat* pending [[buffer(4)]],
                               device bfloat* blocks [[buffer(5)]], constant uint& rows [[buffer(6)]],
                               uint block [[threadgroup_position_in_grid]], uint d [[thread_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
    const uint pos = first / 4 * 4 + block * 4, end = first + rows;
    if (pos >= end) {
        return;
    }
    const uint count = min(4u, end - pos);
    float sum = 0.f;
    for (uint t = 0; t < count; ++t) {
        const auto key =
            pos + t < first ? pending[ulong(pos + t) * 128 + d] : bfloat(input[ulong(pos + t - first) * 128 + d]);
        if (pos + t >= first) {
            pending[ulong(pos + t) * 128 + d] = key;
        }
        sum += float(key);
    }
    if (count < 4) {
        return;
    }
    threadgroup float sums[4], normalized[128];
    tensor_index_normalize_bf16(
        sum * 0.25f, gain, frequencies, bytes, pos, sums, normalized, blocks + (pos / 4) * 128, d, lane, simd);
}

kernel void
tensor_index_commit_bf16(const device float* input [[buffer(0)]], const device uchar* gain [[buffer(1)]],
                         const device float* frequencies [[buffer(2)]], constant uint& bytes [[buffer(10)]],
                         const device uint& first [[buffer(3)]], device bfloat* pending [[buffer(4)]],
                         device bfloat* blocks [[buffer(5)]], const device uint& committed [[buffer(6)]],
                         const device uint* path [[buffer(7)]], const device bfloat* pooled [[buffer(8)]],
                         constant uint2& mode [[buffer(9)]], uint d [[thread_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sums[4], normalized[128];
    for (uint row = 0; row < committed; ++row) {
        const uint pos = first + row;
        const uint slot = pos % 4;
        const uint source = mode.x ? path[row] : row;
        const auto key = bfloat(input[ulong(source) * 128 + d]);
        pending[ulong(pos) * 128 + d] = key;
        if (slot != 3) {
            continue;
        }
        if (mode.y) {
            blocks[ulong(pos / 4) * 128 + d] = pooled[ulong(source) * 128 + d];
        } else {
            float sum = 0.f;
            for (uint t = 0; t < 3; ++t) {
                sum += float(pending[ulong(pos - 3 + t) * 128 + d]);
            }
            sum += float(key);
            tensor_index_normalize_bf16(sum * 0.25f,
                                        gain,
                                        frequencies,
                                        bytes,
                                        pos - 3,
                                        sums,
                                        normalized,
                                        blocks + (pos / 4) * 128,
                                        d,
                                        lane,
                                        simd);
        }
    }
}
