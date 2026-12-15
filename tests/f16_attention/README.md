# 固定 ARM F16 完整注意力

`AttentionMath::arm_f16` 将 Q/K 和概率/V 转为 IEEE F16，采用冻结 ARM 参考的 32 通道半精度 FMA 及半精度归约；不足 32 项的点积尾部以 F64 累加。每次半精度乘加先用 F64 精确计算相关范围内的结果，再通过 LLVM `_Float16` 一次舍入，避免先舍入 F32 的双重舍入。此路径模拟明确的算术顺序，不声明 SIMD 加速。

完整历史按 256 向上补齐；额外分数屏蔽为负无穷，概率为零。softmax 使用冻结 ARM 四通道指数、F32 分组和与 F64 总和，倒数转为 F32 后相乘。返回的概率是转 F16 前的 F32。通用 API 默认仍为 `sequential_f32`；Qwen 会话默认改用新路径。该配置只支持从位置零开始的完整历史和最近偶数舍入，缓存必须为 F16；不声明滑窗、多查询矩阵分派或融合注意力等价。

单位测试覆盖未知配置、不支持的存储/窗口/位置、转换与半精度累加溢出、舍入环境改变、失败时完整物理缓存不变和重置。数据入口校验整个文件 SHA-256，拒绝损坏文件。

```sh
cmake -S . -B build-f16-attention -DENGINE_F16_ATTENTION_REFERENCE_FIXTURE=/path/to/muser-f16-attention-v2-a.bin
cmake --build build-f16-attention
ctest --test-dir build-f16-attention -R 'f16-attention-' --output-on-failure
```
