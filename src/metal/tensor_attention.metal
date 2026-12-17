/** @file @brief 按存储精度特化的只读 KV 注意力，同一 F32 归约处理历史与未提交行。 */

struct TensorAttentionParams {
    uint heads, kv_heads, capacity, max_rows, window, scale, offset_only, layout;
};
static_assert(sizeof(TensorAttentionParams) == 32, "Tensor attention parameter ABI");

struct TensorAttentionRange {
    uint start, begin, count;
};

inline TensorAttentionRange tensor_attention_range(const device uint* positions, uint token,
                                                   constant TensorAttentionParams& p, device atomic_uint* flags) {
    const uint start = positions[0];
    const ulong last = ulong(start) + token;
    const bool ring = (p.layout & 1u) != 0;
    const bool fixed_capacity = (p.layout & 2u) != 0;
    if (last >= 0xfffffffful || (!p.offset_only && positions[token] != uint(last)) || (!ring && start > p.capacity) ||
        (fixed_capacity && last >= p.capacity)) {
        atomic_fetch_or_explicit(flags, 1u, memory_order_relaxed);
        return {start, 0, 0};
    }
    const uint end = uint(last) + 1u;
    const uint count = p.window ? min(p.window, end) : end;
    return {start, end - count, count};
}

template <typename Storage>
struct TensorAttentionRows {
    const device typename Storage::Word* history;
    const device typename Storage::Word* pending;
    TensorAttentionRange range;
    uint capacity, kv_heads, head;
    bool ring;

    const device typename Storage::Word* data(uint row) const {
        const uint absolute = range.begin + row;
        if (absolute >= range.start) {
            return pending + (ulong(absolute - range.start) * kv_heads + head) * 128;
        }
        const uint slot = ring ? absolute % capacity : absolute;
        return history + (ulong(slot) * kv_heads + head) * 128;
    }

    uint operator()(uint row, uint d) const {
        return Storage::bits(data(row)[d]);
    }
};

template <typename Query, typename Key, bool Divide = false>
kernel void
tensor_attention_qk(const device typename Query::Word* query [[buffer(0)]],
                    const device typename Key::Word* history [[buffer(1)]],
                    const device typename Key::Word* pending [[buffer(2)]], const device uint* positions [[buffer(3)]],
                    device uint* scores [[buffer(4)]], device atomic_uint* flags [[buffer(5)]],
                    constant TensorAttentionParams& p [[buffer(6)]], uint2 index [[thread_position_in_grid]]) {
    const auto range = tensor_attention_range(positions, index.y, p, flags);
    if (!range.count || index.x >= p.heads * range.count) {
        return;
    }
    const uint head = index.x / range.count, row = index.x % range.count;
    const uint kv = head / (p.heads / p.kv_heads);
    const TensorAttentionRows<Key> keys{history, pending, range, p.capacity, p.kv_heads, kv, bool(p.layout & 1u)};
    const device typename Query::Word* q = query + (ulong(index.y) * p.heads + head) * 128;
    bool valid = true;
    const uint dot = attention_qk_ordered<Query, Key>(q, keys.data(row), range.count, row, valid);
    uint scaled;
    if constexpr (Divide) {
        scaled = sdk128_attention_scale_bits(dot);
    } else {
        scaled = activation_multiply(dot, p.scale);
    }
    scores[(ulong(index.y) * p.heads + head) * p.max_rows + row] = attention_checked(scaled, valid);
    if (!valid) {
        atomic_fetch_or_explicit(flags, 1u, memory_order_relaxed);
    }
}

kernel void
tensor_attention_softmax_msl400_v1(device uint* scores [[buffer(0)]], const device uint* positions [[buffer(1)]],
                                   device atomic_uint* flags [[buffer(2)]],
                                   constant TensorAttentionParams& p [[buffer(3)]],
                                   uint2 index [[thread_position_in_grid]]) {
    if (index.x >= p.heads) {
        return;
    }
    const auto range = tensor_attention_range(positions, index.y, p, flags);
    if (!range.count) {
        return;
    }
    device uint* head = scores + (ulong(index.y) * p.heads + index.x) * p.max_rows;
    bool valid = true;
    attention_softmax_ordered(head, head, 0, range.count, valid);
    if (!valid) {
        atomic_fetch_or_explicit(flags, 1u, memory_order_relaxed);
    }
}

template <typename Value>
kernel void
tensor_attention_pv(const device uint* probabilities [[buffer(0)]],
                    const device typename Value::Word* history [[buffer(1)]],
                    const device typename Value::Word* pending [[buffer(2)]],
                    const device uint* positions [[buffer(3)]], device uint* output [[buffer(4)]],
                    device atomic_uint* flags [[buffer(5)]], constant TensorAttentionParams& p [[buffer(6)]],
                    uint2 index [[thread_position_in_grid]]) {
    if (index.x >= p.heads * 128) {
        return;
    }
    const auto range = tensor_attention_range(positions, index.y, p, flags);
    if (!range.count) {
        return;
    }
    const uint head = index.x / 128, d = index.x % 128;
    const uint kv = head / (p.heads / p.kv_heads);
    const TensorAttentionRows<Value> values{history, pending, range, p.capacity, p.kv_heads, kv, bool(p.layout & 1u)};
    const device uint* scores = probabilities + (ulong(index.y) * p.heads + head) * p.max_rows;
    bool valid = true;
    output[ulong(index.y) * p.heads * 128 + index.x] = attention_pv_ordered(scores, range.count, values, d, valid);
    if (!valid) {
        atomic_fetch_or_explicit(flags, 1u, memory_order_relaxed);
    }
}

#define ENGINE_ATTENTION_QK(Suffix, Query, Key)                                                                        \
    template [[host_name("tensor_attention_qk_" #Suffix "_msl400_v1")]]                                                \
    kernel void tensor_attention_qk<Query, Key>(const device Query::Word*,                                             \
                                                const device Key::Word*,                                               \
                                                const device Key::Word*,                                               \
                                                const device uint*,                                                    \
                                                device uint*,                                                          \
                                                device atomic_uint*,                                                   \
                                                constant TensorAttentionParams&,                                       \
                                                uint2)
ENGINE_ATTENTION_QK(f32_f32, TensorF32, TensorF32);
ENGINE_ATTENTION_QK(f32_f16, TensorF32, TensorF16);
ENGINE_ATTENTION_QK(f32_bf16, TensorF32, TensorBF16);
ENGINE_ATTENTION_QK(f16_f32, TensorF16, TensorF32);
ENGINE_ATTENTION_QK(f16_f16, TensorF16, TensorF16);
ENGINE_ATTENTION_QK(f16_bf16, TensorF16, TensorBF16);
ENGINE_ATTENTION_QK(bf16_f32, TensorBF16, TensorF32);
ENGINE_ATTENTION_QK(bf16_f16, TensorBF16, TensorF16);
ENGINE_ATTENTION_QK(bf16_bf16, TensorBF16, TensorBF16);
#undef ENGINE_ATTENTION_QK

template [[host_name("tensor_attention_qk_sdk128_f32_msl400_v1")]]
kernel void tensor_attention_qk<TensorF32, TensorF32, true>(const device uint*, const device uint*, const device uint*,
                                                            const device uint*, device uint*, device atomic_uint*,
                                                            constant TensorAttentionParams&, uint2);

#define ENGINE_ATTENTION_PV(Suffix, Value)                                                                             \
    template [[host_name("tensor_attention_pv_" #Suffix "_msl400_v1")]]                                                \
    kernel void tensor_attention_pv<Value>(const device uint*,                                                         \
                                           const device Value::Word*,                                                  \
                                           const device Value::Word*,                                                  \
                                           const device uint*,                                                         \
                                           device uint*,                                                               \
                                           device atomic_uint*,                                                        \
                                           constant TensorAttentionParams&,                                            \
                                           uint2)
ENGINE_ATTENTION_PV(f32, TensorF32);
ENGINE_ATTENTION_PV(f16, TensorF16);
ENGINE_ATTENTION_PV(bf16, TensorBF16);
#undef ENGINE_ATTENTION_PV
