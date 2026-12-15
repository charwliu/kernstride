# F16 单次舍入融合乘加原语

`MetalMatvec::half_fused_multiply_add` 在 GPU 将三个 F32 输入分别舍入 F16，
计算融合乘加，再直接舍入一次 F16，以精确 F32 值返回独立设备向量。
固定 ARM F16 点积与注意力共用这一舍入路径。

F32 FMA 后再转换 F16 会发生双重舍入。例如输入
`(1.0009765625, 1.5, -2^-24)` 的正确 F16 结果与该近似路径不同。
两个有限 F16 数的乘积可由 F32 精确表示。FastTwoSum 保留加法残差，先向奇数舍入，再按最近偶数舍入到 F16。测试须覆盖残差改变中点舍入方向的情形。
输入、结果转换均拒绝无穷，不静默饱和，保留次正规、有符号零及精确抵消。

输入必须为同上下文的等长非空向量，要求主机最近偶数模式。
输出常驻预算 `4*N`，另需4字节状态空间；只回读状态，不下载输入或计算回退CPU。
参数、预算、舍入与旧库能力拒绝保持健康；已提交后的转换/结果非有限或设备错误隔离执行器。
新能力探测不改变既有 F32 FMA 重载或旧库行为，状态析构归还全部持久预算。

```sh
env MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 \
  BUILD/ks_metal_half_fma_tests BUILD/matvec.metallib OLD/matvec.metallib NEW_CAPTURE
python3 tests/metal/verify_half_fma_payload_v1.py NEW_CAPTURE
```
