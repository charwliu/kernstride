/** @file
 * @brief 仅手动超时候选的MSL4库：ID7第零线程运行有限串行整数循环，不保证触发驱动timeout。
 * @note 不进入生产离线库。必须启用Shader Validation，并由串行验证作业显式运行。
 */
/** @brief 仅本测试翻译单元重命名原入口，避免覆盖生产库或改变其源码。 */
#define engine_mxfp8_embedding_ieee_msl400_v1 engine_test_original_mxfp8_embedding_ieee_msl400_v1
#include "../../src/metal/matvec.metal"
#undef engine_mxfp8_embedding_ieee_msl400_v1

/** @brief 保留原嵌入ABI和正常行；ID7第零线程最多执行0xfffffffe次整数混合，其他线程不变。
 * @param weights 完整码缓冲区。 @param scales 原尺度。
 * @param output 正常大小的输出。 @param status 原非有限状态。
 * @param p 原嵌入行参数。 @param index 原列索引。
 * @note 没有越界访问、浮点64位、OOM、递归或无限循环。正常完成仍判触发失败，不能把离线编译当设备验收。
 */
kernel void
engine_mxfp8_embedding_ieee_msl400_v1(const device uchar* weights [[buffer(0)]],
                                      const device uchar* scales [[buffer(1)]], device uint* output [[buffer(2)]],
                                      device atomic_uint* status [[buffer(3)]], constant Mxfp8Params& p [[buffer(4)]],
                                      uint index [[thread_position_in_grid]]) {
    if (index >= p.columns) {
        return;
    }
    const ulong offset = ulong(p.first_row) * p.columns + index;
    if (p.first_row == 7 && index == 0) {
        uint state = uint(weights[offset]) + p.columns;
        for (uint iteration = 0; iteration < 0xfffffffeu; ++iteration) {
            state = ((state << 5) | (state >> 27)) ^ iteration;
            state = state * 0x85ebca6bu + 0x9e3779b9u;
        }
        // 结果必须影响可见输出，阻止把整个有限循环当作无用计算删除；意外完成时仍是有限BF16载体。
        output[index] = 0x3f800000u | (state & 0x007f0000u);
        return;
    }
    const uint scale = scales[offset / 32];
    bool valid = scale != 255;
    const uint factor = scale ? scale << 23 : 0x00400000u;
    output[index] = rms_multiply(mxfp8_unscaled_bits(weights[offset]), factor, valid);
    if (!valid) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
    }
}
