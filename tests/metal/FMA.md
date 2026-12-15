# 常驻F32融合乘加

`MetalMatvec::fused_multiply_add(left, right, addend)`读取三个等长、同上下文的常驻F32向量，
返回独立常驻输出。输入可使用同一个只读句柄，要求主机最近偶数舍入配置。
`has_fma_kernel()`只查询离线库能力，不表示上下文健康。

着色器保留48位精确乘积，将乘积和加数对齐到61位有效区间，以粘滞位记录更小的尾部，
合并后统一最近偶数舍入。包含正常数/次正规数、有符号零、精确抵消、舍入中点及进位，
支持乘积单独超出F32范围而融合结果仍有限。实现使用64位整数，不使用原生FP64。

输出计入`4 * count`常驻逻辑字节，单次调用额外占4字节完成状态；提交前核对两者预算。
参数、所有权、舍入、能力和预算拒绝保持健康；提交后设备错误或非有限融合结果隔离整个上下文，
归还失败输出的预算。调用同步等待，只回读4字节状态；输入数据不回传主机。

```sh
python3 tests/metal/verify_fma_output_v1.py ACTUAL_GPU_CAPTURE
python3 tests/metal/test_fma_output_v1.py ACTUAL_GPU_CAPTURE
```
