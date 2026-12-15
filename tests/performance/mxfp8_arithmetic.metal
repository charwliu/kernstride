/** @file
 * @brief 同一实际MSL库中的MXFP8快速算术与旧整数IEEE路径逐项对照；不改变生产入口。
 */
#include "../../src/metal/matvec.metal"

// 仅属性测试保留的候选算术辅助函数；生产四行核不使用它们。
/** @brief 无软件IEEE代码的尝试乘法；不可证明正常舍入时标记整次投影重放。
 * @param a 左位。 @param b 右位。 @param replay 粘滞重放标记。 @return 暂存结果，仅无重放时可发布。
 */
uint mxfp8_native_multiply(uint a, uint b, thread bool& replay) {
    if (replay) {
        return 0;
    }
    const uint ea = (a >> 23) & 255u, eb = (b >> 23) & 255u;
    if (ea == 255 || eb == 255) {
        replay = true;
        return 0;
    }
    if (!(a & 0x7fffffffu) || !(b & 0x7fffffffu)) {
        return (a ^ b) & 0x80000000u;
    }
    const uint sum = ea + eb;
    if (ea && eb && sum >= 128 && sum <= 380) {
        return as_type<uint>(fma(as_type<float>(a), as_type<float>(b), 0.0f));
    }
    replay = true;
    return 0;
}
/** @brief 无软件IEEE代码的尝试加法，零和精确取消保持原位模式。
 * @param a 左位。 @param b 右位。 @param replay 粘滞重放标记。 @return 暂存结果，仅无重放时可发布。
 */
uint mxfp8_native_add(uint a, uint b, thread bool& replay) {
    if (replay) {
        return 0;
    }
    const uint ea = (a >> 23) & 255u, eb = (b >> 23) & 255u;
    if (ea == 255 || eb == 255) {
        replay = true;
        return 0;
    }
    const uint ma = a & 0x7fffffffu, mb = b & 0x7fffffffu;
    if (!ma && !mb) {
        return (a & b) & 0x80000000u;
    }
    if (!ma) {
        return b;
    }
    if (!mb) {
        return a;
    }
    if (ea >= 25 && ea <= 253 && eb >= 25 && eb <= 253) {
        const uint result = as_type<uint>(fma(as_type<float>(a), 1.0f, as_type<float>(b)));
        if (rms_finite(result)) {
            return result;
        }
    }
    replay = true;
    return 0;
}
/** @brief 每线程处理一对原始F32位；输入/输出均用标量uint，避免uint3的16字节对齐。
 * @param input 每行三个uint：a、b、initial_valid，后者只能为0或1。
 * @param output 每行十个uint：fastAdd、fastMul、oldAdd、oldMul、fastFlags、oldFlags、
 * nativeAdd、nativeMul、flagsReplay、decode(a&255)。
 * @param count 完整行数。 @param index 当前行。
 * @note flags的bit0为加法有效，bit1为乘法有效；两种exact运算各自继承initial_valid。
 * native无valid参数，各自以replay=false开始；flagsReplay的bit0/1表示加法/乘法暂存不能发布。
 */
kernel void
engine_mxfp8_arithmetic_property_v1(const device uint* input [[buffer(0)]], device uint* output [[buffer(1)]],
                                    constant uint& count [[buffer(2)]], uint index [[thread_position_in_grid]]) {
    if (index >= count) {
        return;
    }
    const uint a = input[ulong(index) * 3], b = input[ulong(index) * 3 + 1];
    const bool initial = input[ulong(index) * 3 + 2] != 0;
    bool fast_add_valid = initial, fast_mul_valid = initial;
    bool old_add_valid = initial, old_mul_valid = initial;
    bool native_add_replay = false, native_mul_replay = false;
    const ulong base = ulong(index) * 10;
    output[base] = mxfp8_add(a, b, fast_add_valid);
    output[base + 1] = mxfp8_multiply(a, b, fast_mul_valid);
    output[base + 2] = rms_add(a, b, old_add_valid);
    output[base + 3] = rms_multiply(a, b, old_mul_valid);
    output[base + 4] = uint(fast_add_valid) | (uint(fast_mul_valid) << 1);
    output[base + 5] = uint(old_add_valid) | (uint(old_mul_valid) << 1);
    output[base + 6] = mxfp8_native_add(a, b, native_add_replay);
    output[base + 7] = mxfp8_native_multiply(a, b, native_mul_replay);
    output[base + 8] = uint(native_add_replay) | (uint(native_mul_replay) << 1);
    output[base + 9] = mxfp8_unscaled_bits(a & 255u);
}
