# 文本 RoPE 验证

`RopeMath::arm_recurrent_f32` 使用 F32 `pow` 求频率比率，按位置起始逐次乘比率，调用 macOS SDK 的成对 `__sincosf`，并显式执行两次 FMA。独立 `sinf`/`cosf` 在部分输入上与成对函数不同，不能互换。只依赖 LLVM 标准库与 SDK，没有调用参考库。

通用 `rope_half_split` 默认仍为 `direct_f64`。Qwen 默认使用新配置；新配置拒绝非最近偶数环境、超过 INT32_MAX 的位置、F32 不能表示的频率底数及非法枚举。半区配对和不旋转尾部位模式保持不变。仅支持所有位置轴相同的文本，不声明视觉多轴、YaRN 或其他缩放支持。

```sh
cmake -S . -B build-rope -DENGINE_ROPE_REFERENCE_FIXTURE=/path/to/muser-rope-a.bin
cmake --build build-rope
ctest --test-dir build-rope -R 'rope-' --output-on-failure
```

单位测试检查参数、有限性、默认行为和舍入环境；参考入口先验证完整文件 SHA-256，损坏文件必须失败。


## 独立 F32 频率与角度

`RopeMath::independent_f32` 使用 F32 正幂的倒数计算每个频率，再以 F32 位置计算角度，调用 SDK `sinf/cosf` 并分步乘加。它与既有 F64 直接频率、Qwen 的 F32 递推/FMA 配置分别保留。要求最近偶数舍入、正有限的 F32 底数及位置/维度不超过 INT32_MAX；未旋转通道逐字节保留，非有限相位/输出拒绝。

`ks_rope_independent_tests` 可通过 `ENGINE_ROPE_INDEPENDENT_REFERENCE_FIXTURE` 使用独立的 F32 相位夹具。
