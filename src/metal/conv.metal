/** @file
 * @brief 四抽头因果卷积，整数IEEE F32分步乘加及设备历史续接。
 * @details 在attention.metal之后包含；输入与旧历史只读，不使用FP64或融合乘加。 */
/** @brief 主机与着色器共享的32字节参数。 */
struct ConvParams {
    uint tokens;      ///< 词元数。
    uint channels;    ///< 通道数。
    uint reserved[6]; ///< 固定零。
};
// Four independent rounded products followed by ordered additions. Keep the
// bit-level arithmetic here so both scalar and batched paths retain subnormals.
inline uint conv4_dot(thread const uint* h, thread const uint* w, uint x, thread bool& valid) {
    uint sum = 0;
    for (uint i = 0; i < 3; ++i) {
        sum = attention_add(sum, attention_checked(activation_multiply(h[i], w[i]), valid), valid);
    }
    return attention_add(sum, attention_checked(activation_multiply(x, w[3]), valid), valid);
}
/** @brief 一线程维护一个通道的三项历史，依序处理全部词元。
 * @param input [词元,通道]输入。 @param weights [通道,4]抽头，最旧到当前。
 * @param initial [通道,3]只读旧历史。 @param raw 原始卷积输出。
 * @param history 独立最终历史。 @param status 非有限或溢出标志。
 * @param p 已验证形状。 @param channel 通道索引。 */
template <bool Bf16>
kernel void engine_conv4_separate(const device uint* input [[buffer(0)]], const device uchar* weights [[buffer(1)]],
                                  const device uint* initial [[buffer(2)]], device uint* raw [[buffer(3)]],
                                  device uint* history [[buffer(4)]], device atomic_uint* status [[buffer(5)]],
                                  constant ConvParams& p [[buffer(6)]], uint channel [[thread_position_in_grid]]) {
    if (channel >= p.channels) {
        return;
    }
    bool valid = true;
    uint h[3], w[4];
    for (uint i = 0; i < 3; ++i) {
        h[i] = attention_checked(initial[channel * 3 + i], valid);
    }
    for (uint i = 0; i < 4; ++i) {
        const uint idx = channel * 4 + i;
        const uint bits = Bf16 ? ((uint(weights[2 * idx]) << 16) | (uint(weights[2 * idx + 1]) << 24))
                               : reinterpret_cast<const device uint*>(weights)[idx];
        w[i] = attention_checked(bits, valid);
    }
    for (uint token = 0; token < p.tokens; ++token) {
        const uint offset = token * p.channels + channel;
        const uint x = attention_checked(input[offset], valid);
        raw[offset] = conv4_dot(h, w, x, valid);
        h[0] = h[1];
        h[1] = h[2];
        h[2] = x;
    }
    for (uint i = 0; i < 3; ++i) {
        history[channel * 3 + i] = h[i];
    }
    if (!valid) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
    }
}

template [[host_name("engine_conv4_separate_msl400_v1")]]
kernel void engine_conv4_separate<false>(const device uint*, const device uchar*, const device uint*, device uint*,
                                         device uint*, device atomic_uint*, constant ConvParams&, uint);

template [[host_name("engine_conv4_bf16_separate_msl400_v1")]]
kernel void engine_conv4_separate<true>(const device uint*, const device uchar*, const device uint*, device uint*,
                                        device uint*, device atomic_uint*, constant ConvParams&, uint);
