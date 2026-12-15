# 常驻残差、逐项乘法与缩放

`MetalMatvec::binary(left, right, operation)` 支持等长F32向量的逐项加法和乘法；
`MetalMatvec::scale(input, factor)` 支持有限F32标量缩放。它们返回独立的
`MetalVector`，可以接收投影/RMS输出，再交给后续投影/RMS或逐项算子。
`has_pointwise_kernel()` 查询离线库能力，不表示上下文健康。

```cpp
auto residual = device.binary(x, projected, engine::gpu::MetalBinaryOperation::add);
// 检查Result后再串接；示例省略应用的错误传播分支。
auto weighted = device.scale(*residual, .25f);
auto product = device.binary(*weighted, x, engine::gpu::MetalBinaryOperation::multiply);
```

算子在同一上下文内读取常驻输入，不上传/下载中间F32，只同步读取4字节状态。
当前每次调用都会提交并等待一个命令；尚未实现异步批处理。输入允许是同一个只读
句柄，例如 `x*x`；输出独立分配，不提供原地写入。

## 数值与资源约束

- 使用MSL4.0及已有整数IEEE辅助函数执行F32最近偶数加法/乘法，覆盖非正规数和
  有符号零。缩放与后续加法分别舍入，不融合为FMA；要求主机FE_TONEAREST配置。
  `ulong`用于整数计算，不是原生GPU FP64。
- 输入必须是本上下文的有效非空F32向量；二元输入等长。错误枚举、跨上下文、移动后
  对象、非有限缩放因子和预算拒绝保持上下文健康。
- 工作区预算为新输出字节数加4字节状态；输出生命周期内计入常驻逻辑预算，销毁后
  归还。这个预算不等于物理峰值内存。
- 提交后设备错误或非有限结果隔离整个上下文，释放失败调用的新输出；已有输入
  句柄保留所有权，但失败上下文拒绝继续读取/执行。更高层会话须按自己的reset协议重建。
- 旧库缺少新入口时返回unsupported，保留健康上下文和既有输入；不会回退到CPU。

## 验证范围

`ks_metal_pointwise_tests LIBRARY [LEGACY_LIBRARY]` 用独立ARM浮点指令比较
加法/乘法各100,003项、8组各20,003项缩放及9种额外分派宽度，检查输入不变、
别名/移动、舍入、预算和三种溢出隔离。另验证
`RMS→投影→残差加法→缩放→逐项乘法→RMS`，只在最后下载F32并归还全部预算。

独立Python夹具使用不同的计算实现，不调用MSL移位/粘滞位代码。34个案例包含
437,870个输出、13种分派宽度；C++同时与本机ARM参考和全部GPU位比较并导出结果，
Python审计器再重算每个参考值并核对完整输出及文件尾。

```sh
python3 tests/metal/pointwise_reference_v1.py NEW_REFERENCE.bin
ks_metal_pointwise_tests LIBRARY --reference REFERENCE.bin NEW_GPU_OUTPUT.bin
python3 tests/metal/pointwise_reference_v1.py REFERENCE.bin --output GPU_OUTPUT.bin
python3 tests/metal/verify_pointwise_v3.py FIXTURE_GUARD_REPLAY_ROOT
```
