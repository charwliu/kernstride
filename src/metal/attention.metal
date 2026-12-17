/** @file
 * @brief 固定128维完整历史GQA；QK/PV整数FMA、GPU指数和四路概率归约。
 * @details 在fma.metal后包含；缓存只读，持久KV提交由主机在计算成功后单独编码。
 */
/** @brief 固定32字节注意力参数。 */
struct AttentionParams {
    uint query_heads; ///< 查询头数。
    uint kv_heads;    ///< KV头数。
    uint position;    ///< 尚未提交的当前零基位置。
    uint reserved[5]; ///< 固定零。
};
/** @brief 传播有限性检查，阻止后续软件算术接收无穷。
 * @param bits 算术结果。 @param valid 累计状态。 @return 有限结果或安全正零。
 */
uint attention_checked(uint bits, thread bool& valid) {
    valid = valid && rms_finite(bits);
    return rms_finite(bits) ? bits : 0;
}
/** @brief 带有限性守卫的加法。 @param a 左位。 @param b 右位。 @param valid 状态。 @return F32位。 */
uint attention_add(uint a, uint b, thread bool& valid) {
    return rms_add(a, b, valid);
}
/** @brief 带有限性守卫的融合乘加。
 * @param a 乘数位。 @param b 被乘数位。 @param c 加数位。 @param valid 状态。 @return F32位。
 */
uint attention_fma(uint a, uint b, uint c, thread bool& valid) {
    a = attention_checked(a, valid);
    b = attention_checked(b, valid);
    return attention_checked(fused_f32_bits(a, b, c), valid);
}
template <typename Query, typename Key>
inline uint attention_qk_ordered(const device typename Query::Word* q, const device typename Key::Word* k, uint count,
                                 uint row, thread bool& valid) {
    uint lanes[64] = {};
    uint sum = 0;
    if (count < 4) {
        for (uint d = 0; d < 128; ++d) {
            sum = attention_fma(Query::bits(q[d]), Key::bits(k[d]), sum, valid);
        }
    } else if (count < 32) {
        for (uint d = 0; d < 124; ++d) {
            lanes[d % 4] = attention_fma(Query::bits(q[d]), Key::bits(k[d]), lanes[d % 4], valid);
        }
        for (uint d = 124; d < 128; ++d) {
            const uint a = attention_checked(Query::bits(q[d]), valid), b = attention_checked(Key::bits(k[d]), valid);
            const uint product = attention_checked(activation_multiply(a, b), valid);
            lanes[d % 4] = attention_add(lanes[d % 4], product, valid);
        }
        const bool paired = row < count / 2 * 2;
        sum = attention_add(attention_add(lanes[0], lanes[paired ? 1 : 2], valid),
                            attention_add(lanes[paired ? 2 : 1], lanes[3], valid),
                            valid);
    } else {
        for (uint d = 0; d < 128; ++d) {
            lanes[d % 64] = attention_fma(Query::bits(q[d]), Key::bits(k[d]), lanes[d % 64], valid);
        }
        for (uint stride = 32; stride >= 4; stride /= 2) {
            for (uint d = 0; d < stride; ++d) {
                lanes[d] = attention_add(lanes[d], lanes[d + stride], valid);
            }
        }
        sum = attention_add(attention_add(attention_add(lanes[0], lanes[1], valid), lanes[2], valid), lanes[3], valid);
        sum = attention_add(0, sum, valid); // SDK单面板仍从正零累加部分和。
    }
    return sum;
}

inline uint sdk128_attention_scale_bits(uint dot) {
    return activation_divide(dot, 0x413504f3u);
}

/** @brief 固定SDK128归约，单线程产生一个缩放QK分数。
 * @param query 当前查询。 @param keys 已提交KV。 @param current 当前键。
 * @param scores 输出分数。 @param status 错误标志。 @param p 参数。 @param index 分数索引。
 */
kernel void
engine_attention_qk128_msl400_v1(const device uint* query [[buffer(0)]], const device uint* keys [[buffer(1)]],
                                 const device uint* current [[buffer(2)]], device uint* scores [[buffer(3)]],
                                 device atomic_uint* status [[buffer(4)]], constant AttentionParams& p [[buffer(5)]],
                                 uint index [[thread_position_in_grid]]) {
    const uint count = p.position + 1;
    if (index >= p.query_heads * count) {
        return;
    }
    const uint head = index / count, row = index % count;
    const uint kv = head / (p.query_heads / p.kv_heads);
    const device uint* q = query + head * 128;
    const device uint* k = row == p.position ? current + kv * 128 : keys + (row * p.kv_heads + kv) * 128;
    bool valid = true;
    const uint sum = attention_qk_ordered<TensorF32, TensorF32>(q, k, count, row, valid);
    scores[index] = attention_checked(sdk128_attention_scale_bits(sum), valid);
    if (!valid) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
    }
}
/** @brief 有限F32比较，保留次正规数次序且让两种零相等。
 * @param a 左位。 @param b 右位。 @return 左值严格小于右值。
 */
bool attention_less(uint a, uint b) {
    if (!(a & 0x7fffffffu) && !(b & 0x7fffffffu)) {
        return false;
    }
    const uint x = a >> 31 ? ~a : a | 0x80000000u;
    const uint y = b >> 31 ? ~b : b | 0x80000000u;
    return x < y;
}
/** @brief 非正差值的GPU范围归约指数；通过整数缩放保留次正规结果。
 * @param bits F32差值，可为负无穷。 @return 非负有限指数位。
 * @details GPU exp只处理[-ln2/2,ln2/2]；两次显式FMA减去拆分ln2，再按2的幂缩放。
 * 此函数具有独立数值身份，不是SDK expf逐位替代品。
 */
uint attention_exp(uint bits) {
    if ((bits & 0x7fffffffu) >= 0x42d00000u) {
        return 0; // x<=-104。
    }
    if ((bits & 0x7fffffffu) < 0x33000000u) {
        return 0x3f800000u;
    }
    const float x = as_type<float>(bits);
    const int k = int(rint(x * 0x1.715476p+0f));
    const uint minus_k = as_type<uint>(float(-k));
    uint residual = fused_f32_bits(minus_k, as_type<uint>(0x1.62e400p-1f), bits);
    residual = fused_f32_bits(minus_k, as_type<uint>(0x1.7f7d1cp-20f), residual);
    const uint normal = as_type<uint>(exp(as_type<float>(residual)));
    const int exponent = int((normal >> 23) & 255u) - 127 + k;
    const uint significand = (normal & 0x7fffffu) | 0x800000u;
    return exponent < -126 ? uint(activation_round_shift(significand, uint(-126 - exponent)))
                           : activation_pack(0, significand, exponent);
}
inline void attention_softmax_ordered(const device uint* scores, device uint* probabilities, uint base, uint count,
                                      thread bool& valid) {
    uint maximum = attention_checked(scores[base], valid);
    for (uint t = 1; t < count; ++t) {
        const uint next = attention_checked(scores[base + t], valid);
        if (attention_less(maximum, next)) {
            maximum = next;
        }
    }
    uint lanes[4] = {};
    for (uint t = 0; t < count; ++t) {
        const uint delta = rms_add_bits(attention_checked(scores[base + t], valid), maximum ^ 0x80000000u);
        const uint value = attention_exp(delta);
        probabilities[base + t] = value;
        const uint lane = count < 4 ? 0 : t % 4;
        lanes[lane] = attention_add(lanes[lane], value, valid);
    }
    const uint sum =
        count < 4
            ? lanes[0]
            : attention_add(attention_add(lanes[0], lanes[2], valid), attention_add(lanes[1], lanes[3], valid), valid);
    const uint inverse = activation_divide(0x3f800000u, sum);
    for (uint t = 0; t < count; ++t) {
        probabilities[base + t] = attention_checked(activation_multiply(probabilities[base + t], inverse), valid);
    }
}

/** @brief 每查询头顺序生成指数，四路求和后归一化。
 * @param scores QK。 @param probabilities 输出概率。 @param status 状态。 @param p 参数。 @param head 头号。
 */
kernel void
engine_attention_softmax128_msl400_v1(const device uint* scores [[buffer(0)]], device uint* probabilities [[buffer(1)]],
                                      device atomic_uint* status [[buffer(2)]],
                                      constant AttentionParams& p [[buffer(3)]],
                                      uint head [[thread_position_in_grid]]) {
    if (head >= p.query_heads) {
        return;
    }
    const uint count = p.position + 1, base = head * count;
    bool valid = true;
    attention_softmax_ordered(scores, probabilities, base, count, valid);
    if (!valid) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
    }
}
struct AttentionSingleValue {
    const device uint* history;
    const device uint* pending;
    uint position, kv_heads, head;

    uint operator()(uint row, uint d) const {
        return row == position ? pending[head * 128 + d] : history[(row * kv_heads + head) * 128 + d];
    }
};

template <typename ValueReader>
inline uint
attention_pv_ordered(const device uint* probabilities, uint count, ValueReader load, uint d, thread bool& valid) {
    uint lanes[4] = {};
    for (uint t = 0; t < count; ++t) {
        const uint v = load(t, d);
        const uint lane = count < 32 ? 0 : t % 4;
        lanes[lane] = attention_fma(probabilities[t], v, lanes[lane], valid);
    }
    return count < 32 ? lanes[0]
                      : attention_add(
                            attention_add(lanes[0], lanes[2], valid), attention_add(lanes[1], lanes[3], valid), valid);
}

/** @brief 单线程计算一个PV输出维度，完整历史与当前V均保持设备只读。
 * @param probabilities 概率。 @param values 历史V。 @param current 当前V。 @param output 输出。
 * @param status 状态。 @param p 参数。 @param index 输出维度索引。
 */
kernel void
engine_attention_pv128_msl400_v1(const device uint* probabilities [[buffer(0)]],
                                 const device uint* values [[buffer(1)]], const device uint* current [[buffer(2)]],
                                 device uint* output [[buffer(3)]], device atomic_uint* status [[buffer(4)]],
                                 constant AttentionParams& p [[buffer(5)]], uint index [[thread_position_in_grid]]) {
    if (index >= p.query_heads * 128) {
        return;
    }
    const uint count = p.position + 1, head = index / 128, d = index % 128;
    const uint kv = head / (p.query_heads / p.kv_heads);
    bool valid = true;
    output[index] = attention_pv_ordered(probabilities + head * count,
                                         count,
                                         AttentionSingleValue{values, current, p.position, p.kv_heads, kv},
                                         d,
                                         valid);
    if (!valid) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
    }
}
