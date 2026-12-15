# RMSNorm 与递归 Q/K 归一化

`cpu::rms_norm` 保留默认的 `RmsReduction::f32` 诊断配置，新增 `f64_sum`：先计算并舍入每个 F32 平方，再转 F64 顺序累加；除以元素数后将均值舍入至 F32，后续加 epsilon、平方根、倒数和增益运算均保持 F32 边界。它不是把整个归一化提升为 F64。

`gdn_l2_norm(..., f64_sum)` 使用固定参考模型的真实分解：`RMSNorm(x, epsilon/head_dim)` 后再乘 `1/sqrt(head_dim)`，保留两次乘法的中间舍入。旧配置仍使用合并公式。无效枚举、非有限输入、F32 平方或分母溢出均拒绝；F64 累加避免仅平方和超出 F32 范围但均值仍可表示时的伪溢出。

可选参考测试：

```sh
cmake -S . -B build-norm -DCMAKE_BUILD_TYPE=Release \
  -DENGINE_NORM_REFERENCE_FIXTURE=/path/to/RMSREF01.bin
cmake --build build-norm
ctest --test-dir build-norm -R norm --output-on-failure
```

## 四通道分组 F32 RMS

`RmsReduction::arm_cascade_f32` 显式执行四通道四级分组平方和、F32 均值和普通 RMS 缩放；平方与加法不融合，要求最近偶数舍入。它与旧顺序 F32、F64 平方和是不同数值配置，不改变两者；GDN 不接受此新增枚举。它描述单行归约，不能外推为任意多线程分区的同一结果。

`ks_rms_cascade_tests` 检查参数、非有限值、平方和分母溢出以及舍入拒绝。设置 `ENGINE_RMS_CASCADE_REFERENCE_FIXTURE` 可增加固定外部参考测试。
