/** @file
 * @brief 在同一设备上下文实现 M4 快速三角位置旋转及两端BF16回写。
 */
#include <metal_stdlib>
using namespace metal;
#if __METAL_VERSION__ != 400
#error Requires MSL4.0
#endif
/** @brief 独立编译单元的有限BF16阶段回写，不引入通用shader的收缩pragma。
 * @param bits F32原始位。 @param valid 有限性状态。 @return 回写后的有限F32位或零。
 */
uint bf16_rope_stage_bits(uint bits, thread bool& valid) {
    const uint rounded = (bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u;
    valid = valid && (bits & 0x7f800000u) != 0x7f800000u && (rounded & 0x7f800000u) != 0x7f800000u;
    return valid ? rounded : 0;
}
/** @brief 与主机固定32字节布局共享的RoPE参数。 */
struct Bf16RoPEParams {
    uint heads;
    uint reserved_position;
    float log2_base; ///< 仅 native 路径使用。
    uint consecutive_positions;
    uint reserved[4];
};
/** @brief 一线程旋转一个半区坐标，保留原native浮点表达式而非套用ARM FMA旋转。
 * @param input BF16阶段回写前的F32位输入。 @param output 独立BF16数值F32输出位。
 * @param status 非有限输入、中间值或阶段溢出标记。 @param p 已验证参数。
 * @param index 半区坐标、头号。
 */
void bf16_native_rope_body(const device uint* input, device uint* output,
                                                   device atomic_uint* status, constant Bf16RoPEParams& p,
                                                   uint2 index, uint position) {
    if (index.x >= 64 || index.y >= p.heads) {
        return;
    }
    const uint first = index.y * 128 + index.x, second = first + 64;
    bool valid = true;
    const float a = as_type<float>(bf16_rope_stage_bits(input[first], valid));
    const float b = as_type<float>(bf16_rope_stage_bits(input[second], valid));
    const float fraction = float(index.x) / 64.0f;
    const float inverse = metal::exp2(-fraction * p.log2_base);
    const float phase = float(position) * inverse;
    const float cosine = metal::fast::cos(phase), sine = metal::fast::sin(phase);
    const float left = a * cosine - b * sine;
    const float right = a * sine + b * cosine;
    valid = valid && isfinite(inverse) && isfinite(phase) && isfinite(cosine) && isfinite(sine);
    output[first] = bf16_rope_stage_bits(as_type<uint>(left), valid);
    output[second] = bf16_rope_stage_bits(as_type<uint>(right), valid);
    if (!valid) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
    }
}
/** @brief 图输入直接提供逐行位置或连续序列的首位置。 */
kernel void tensor_bf16_rope_native_msl400_v1(
    const device uint* input [[buffer(0)]], const device uint* positions [[buffer(1)]],
    device uint* output [[buffer(2)]], device atomic_uint* status [[buffer(3)]],
    constant Bf16RoPEParams& p [[buffer(4)]], uint3 index [[thread_position_in_grid]]) {
    const ulong position = p.consecutive_positions ? ulong(positions[0]) + index.z : ulong(positions[index.z]);
    if (position >= 131072) {
        if (index.x == 0 && index.y == 0) {
            atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
        }
        return;
    }
    const ulong base = ulong(index.z) * p.heads * 128;
    bf16_native_rope_body(input + base, output + base, status, p, index.xy, uint(position));
}
