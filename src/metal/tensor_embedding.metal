/** @file @brief 按存储格式离线特化嵌入查表，保留各格式的位级解码。 */

enum class TensorEmbedding : uint {
    f32,
    bf16,
    f16,
    q8_0,
    mxfp8
};

template <TensorEmbedding Format>
kernel void tensor_embedding(const device uchar* weights [[buffer(0)]], const device uint* indices [[buffer(1)]],
                                    const device uchar* scales [[buffer(2)]], device uint* output [[buffer(3)]],
                                    device atomic_uint* status [[buffer(4)]], constant uint4& p [[buffer(5)]],
                                    uint2 i [[thread_position_in_grid]]) {
    if (i.x >= p.x || i.y >= p.z) {
        return;
    }
    const uint row = indices[i.y];
    if (row >= p.y) {
        if (i.x == 0) {
            atomic_fetch_or_explicit(status, 2u, memory_order_relaxed);
        }
        return;
    }
    const ulong offset = ulong(row) * p.x + i.x;
    bool valid = true;
    uint bits = 0;
    if constexpr (Format == TensorEmbedding::q8_0) {
        bits = embedding_q8_bits(weights, p.x, row, i.x, valid);
    } else if constexpr (Format == TensorEmbedding::mxfp8) {
        bits = embedding_mxfp8_bits(weights, scales, offset, valid);
    } else {
        constexpr auto storage = Format == TensorEmbedding::f32    ? DenseWeightStorage::f32
                                 : Format == TensorEmbedding::bf16 ? DenseWeightStorage::bf16
                                                                   : DenseWeightStorage::f16;
        bits = dense_weight_bits<storage>(weights, offset, 0);
        valid = rms_finite(bits);
    }
    output[ulong(i.y) * p.x + i.x] = bits;
    if (!valid) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
    }
}

#define KS_TENSOR_EMBEDDING_ENTRY(Name, Format)                                                                     \
    template [[host_name(Name)]]                                                                                       \
    kernel void tensor_embedding<TensorEmbedding::Format>(const device uchar*,                                  \
                                                                 const device uint*,                                   \
                                                                 const device uchar*,                                  \
                                                                 device uint*,                                         \
                                                                 device atomic_uint*,                                  \
                                                                 constant uint4&,                                      \
                                                                 uint2)

KS_TENSOR_EMBEDDING_ENTRY("tensor_embed_f32_msl400_v1", f32);
KS_TENSOR_EMBEDDING_ENTRY("tensor_embed_bf16_msl400_v1", bf16);
KS_TENSOR_EMBEDDING_ENTRY("tensor_embed_f16_msl400_v1", f16);
KS_TENSOR_EMBEDDING_ENTRY("tensor_embed_q8_msl400_v1", q8_0);
KS_TENSOR_EMBEDDING_ENTRY("tensor_embed_mxfp8_msl400_v1", mxfp8);

#undef KS_TENSOR_EMBEDDING_ENTRY
