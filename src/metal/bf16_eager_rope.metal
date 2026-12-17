/** @file
 * @brief EagerRoPE；64项F32频率冻结，三角、两个乘积及相加分别回写BF16。
 * @details 频率来自已绑定MLX-vlm0.7.2 EagerRoPE缓存，base500000、dim128，
 * SHA256(F32-le)为
 * 741257f93acd350550bbbc6bc8a986192081d9a252a7e22307ac7b23cbc94bf2。它们是模型数学常量，不是采样输出表。
 */
/** @brief 与 native RoPE 共用 32 字节参数布局。 */
struct Bf16EagerRoPEParams {
    uint heads;
    uint reserved_position;
    float log2_base; ///< 仅 native 路径使用。
    uint consecutive_positions;
    uint reserved[4];
};
/** @brief BF16原语乘法，显式保留Metal原语F32非正规数清零与最近偶数回写。
 * @param a 左BF16载体。 @param b 右BF16载体。 @param valid 首错状态。 @return BF16载体。
 */
uint bf16_eager_multiply(uint a, uint b, thread bool& valid) {
    a = bf16_primitive_bits(a, valid);
    b = bf16_primitive_bits(b, valid);
    return bf16_primitive_bits(mxfp8_multiply(a, b, valid), valid);
}
/** @brief 两个BF16乘积相加并回写，不允许消除中间舍入。
 * @param a 左值。 @param b 右值。 @param valid 首错状态。 @return BF16载体。
 */
uint bf16_eager_add(uint a, uint b, thread bool& valid) {
    a = bf16_primitive_bits(a, valid);
    b = bf16_primitive_bits(b, valid);
    return bf16_primitive_bits(mxfp8_add(a, b, valid), valid);
}
/** @brief 一线程旋转一个半区坐标；计算只在同一GPU上下文。
 * @param input BF16阶段输入载体。 @param output 独立输出。 @param status 非有限及溢出状态。
 * @param p 固定形状。 @param index 半区维度和头号。
 */
void bf16_eager_rope_body(const device uint* input, device uint* output, device atomic_uint* status,
                          constant Bf16EagerRoPEParams& p, uint2 index, uint position, constant uint* frequencies) {
    if (index.x >= 64 || index.y >= p.heads) {
        return;
    }
    const uint first = index.y * 128 + index.x, second = first + 64;
    bool valid = true;
    const uint a = bf16_stage_bits(input[first], valid), b = bf16_stage_bits(input[second], valid);
    const float phase = float(position) * as_type<float>(frequencies[index.x]);
    const uint cosine = bf16_stage_bits(as_type<uint>(metal::cos(phase)), valid);
    const uint sine = bf16_stage_bits(as_type<uint>(metal::sin(phase)), valid);
    const uint ac = bf16_eager_multiply(a, cosine, valid);
    const uint negative_bs = bf16_eager_multiply(b ^ 0x80000000u, sine, valid);
    const uint bc = bf16_eager_multiply(b, cosine, valid);
    const uint as = bf16_eager_multiply(a, sine, valid);
    const uint left = bf16_eager_add(ac, negative_bs, valid);
    const uint right = bf16_eager_add(bc, as, valid);
    valid = valid && isfinite(phase);
    output[first] = left;
    output[second] = right;
    if (!valid) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
    }
}
struct TensorBf16EagerRoPEParams {
    Bf16EagerRoPEParams geometry;
    uint frequencies[64];
};
static_assert(sizeof(TensorBf16EagerRoPEParams) == 288, "Tensor BF16 EagerRoPE parameters");

/** @brief 图输入直接提供逐行位置或连续序列的首位置。 */
kernel void
tensor_bf16_rope_eager_msl400_v1(const device uint* input [[buffer(0)]], const device uint* positions [[buffer(1)]],
                                 device uint* output [[buffer(2)]], device atomic_uint* status [[buffer(3)]],
                                 constant TensorBf16EagerRoPEParams& parameters [[buffer(4)]],
                                 uint3 index [[thread_position_in_grid]]) {
    constant auto& p = parameters.geometry;
    const ulong position = p.consecutive_positions ? ulong(positions[0]) + index.z : ulong(positions[index.z]);
    if (position >= 131072) {
        if (index.x == 0 && index.y == 0) {
            atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
        }
        return;
    }
    const ulong base = ulong(index.z) * p.heads * 128;
    bf16_eager_rope_body(input + base, output + base, status, p, index.xy, uint(position), parameters.frequencies);
}
