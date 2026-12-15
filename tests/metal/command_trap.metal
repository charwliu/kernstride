/** @file
 * @brief 仅手动trap探针链接的MSL4库：正常行保留原算术，ID7仅一线程触发trap。
 * @note 不进入生产离线库。必须启用Shader Validation，并由串行验证作业显式运行。
 */
/** @brief 仅本测试翻译单元重命名原入口，避免覆盖生产库或改变其源码。 */
#define engine_mxfp8_embedding_ieee_msl400_v1 engine_test_original_mxfp8_embedding_ieee_msl400_v1
#include "../../src/metal/matvec.metal"
#undef engine_mxfp8_embedding_ieee_msl400_v1

/** @brief 保留原嵌入ABI和正常数学；ID7的第零线程仅执行一次trap，没有非法内存访问。
 * @param weights 完整码缓冲区。 @param scales 原尺度。
 * @param output 正常大小的输出。 @param status 原非有限状态。
 * @param p 原嵌入行参数。 @param index 原列索引。
 * @note trap是否使命令报错必须由原生结果确认；离线编译不能证明设备支持或恢复通过。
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
        __builtin_trap();
    }
    const uint scale = scales[offset / 32];
    bool valid = scale != 255;
    const uint factor = scale ? scale << 23 : 0x00400000u;
    output[index] = rms_multiply(mxfp8_unscaled_bits(weights[offset]), factor, valid);
    if (!valid) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
    }
}
