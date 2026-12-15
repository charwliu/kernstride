# 常驻半区配对 RoPE

`MetalMatvec::rope_half_split(input, phases, head_dim, rotary, position)` 使用同上下文的
F32 输入与相位表，返回独立常驻输出。`has_rope_kernel()` 只查询离线库能力。

相位表每行包含 `rotary/2` 个 cosine，紧接 `rotary/2` 个 sine；各行按零基绝对位置
排列。输入长度为正头宽的倍数，旋转宽度为不超过头宽的正偶数；表长度须为旋转宽度
的倍数，位置不得越界。每个头内按两个半区配对，未旋转尾部逐位保留。

每个输出执行两次独立 F32 乘法及一次加法，不融合为 FMA。MSL 4.0 使用已经验证的
整数 IEEE 辅助运算保留次正规数和有符号零；未使用原生 FP64。输入、相位表和输出
均保留在 GPU，只同步读取 4 字节状态；当前仍逐次提交并等待。

## 系数来源属于数值配置

本接口只执行旋转算术，不生成或近似三角函数。调用方预先上传有限的 F32 系数，并
单独绑定生成算法、底数、维度、位置范围及来源身份。

- CPU/SDK 单位对照采用已有 `independent_rope_phase`，验证独立 F32 频率和角度。
- 外部参考验证直接使用固定 Transformers/PyTorch 采集的完整相位表。
- 这两种系数在部分位置存在 F32 舍入差异。外部系数下输出逐位一致，不表示 SDK
  系数也与外部系数逐位相同。比较两次执行时必须使用相同的系数表。

## 拒绝与所有权

输入及系数只读，可复用相位表或只读别名。跨上下文、移动后句柄、非法形状/位置、
非最近偶数环境、旧库缺少入口及预算拒绝保持上下文健康。一次调用需要新输出字节数
加 4 字节状态的可用预算，失败输出不遗留预算；该逻辑预算不表示物理内存峰值。

提交后的设备或非有限结果错误隔离整个上下文，已有句柄保留所有权但不能继续执行。
本执行器不自动回退 CPU；恢复由调用方显式重建健康执行器并重新准备数据。

## 验证入口

```sh
ks_metal_rope_tests LIBRARY LEGACY_LIBRARY
ks_metal_rope_tests LIBRARY --reference REFERENCE.bin NEW_GPU_OUTPUT.bin
python3 tests/metal/verify_rope_output_v1.py REFERENCE.bin GPU_OUTPUT.bin
```
