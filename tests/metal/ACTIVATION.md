# MSL4 临时激活量化

`MetalMatvec` 新增 `quantize_activation_gpu` 和显式选择 `MetalActivationSource::gpu_ieee_bits` 的 `evaluate_packed`。前者导出完整 Q8_0/Q8_K 临时块，后者在同一命令缓冲中先量化、再执行 packed 投影；两个串行 compute encoder 使用 Shared/Tracked 缓冲区建立依赖，等待完成后读取结果。

着色器以整数位运算实现 F32 最近偶数除法、乘法、整数量化及 F16 尺度转换，保留首个带符号绝对极值、码值和分组和。这样可以验证 GPU 临时布局与已有 CPU 路径，而不依赖 GPU 浮点除法近似或非正规数算术。输入仍在主机检查有限性和 FE_TONEAREST；此路径不调用 CPU 激活量化器。

默认三参数 `evaluate_packed` 和整模型后端的原配置保持 CPU 激活量化。Qwen 新增显式 GPU 激活配置，以独立 profile 接线和验收；组件数值通过不提升模型默认配置，也不证明 GPU packed 投影的后续 F32 算术在非正规数域与 CPU 一致。

明确的输入尺度/码范围拒绝只涉及临时缓冲区，不使设备上下文失效；设备错误、非有限投影输出和未知状态隔离上下文。常驻权重只读。主机返回向量在提交前分配；缓冲区保持到命令完成。实际驱动/分配故障注入、异步调度和整模型新路径仍须另外验证。

构建通用 Metal 模块后可执行：

```sh
ctest --test-dir BUILD -R 'metal-activation|metal-quantized-gpu-activation' --output-on-failure
BUILD/ks_metal_activation_tests BUILD/matvec.metallib NEW_OUTPUT /tmp/muser-activation-reference-a.bin
BUILD/ks_metal_quantized_gpu_activation_tests BUILD/matvec.metallib \
  --reference /tmp/muser-packed-k-a.bin /tmp/muser-packed-q8-a.bin NEW_PACKED_OUTPUT
```

`NEW_OUTPUT` 和 `NEW_PACKED_OUTPUT` 必须不存在。外部夹具缺失时不能将其标记为通过。CTest 中新增两个自包含测试；完整外部夹具和真实完整词表由冻结采集器单独运行，不能仅从 CTest 数量推断这些覆盖。

性能结果尚未验收；整数模拟是当前数值基线。后续优化需比较量化加投影的总成本、缓冲区复用和整模型状态结果，不能据组件执行成功宣布提速。
