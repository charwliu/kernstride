/** @file
 * @brief 仅组件使用的PRIVATE读回及合成消费故障；包含父冻结MSL，不替换任何数学体。
 * @details 编译器必须显式-I指向父冻结src/metal；禁止链接生产或certified division候选。
 */
#include "matvec.metal"

/** @brief 完整字节读回；共享输出只有这个probe写入。
 * @param source PRIVATE有效区域或含canary的完整allocation。 @param output 完整共享目标。
 * @param count 原长度。 @param i 字节编号。
 */
kernel void private_moe_pipeline_readback(const device uchar* source [[buffer(0)]], device uchar* output [[buffer(1)]],
                                          constant uint& count [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < count) {
        output[i] = source[i];
    }
}

/** @brief 合成消费测试：只污染slot0末行，证明sum0先于未来gate1发布。
 * @param scaled 完整八槽缩放结果。 @param i 单线程。
 * @note 不属于真实SDK故障或模型产生的非有限值。
 */
kernel void private_moe_pipeline_sum_failure(device uint* scaled [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (!i) {
        scaled[2047] = 0x7fc12345u;
    }
}
