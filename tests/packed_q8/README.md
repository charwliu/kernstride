# Q8_0 packed 单列算术

`cpu::Q8Reduction::block_fma` 对每个 32 元素块先计算精确整数积和，再将两个 F16 尺度相乘，按块序执行一次 F32 `std::fma`。它直接读取原始 GGUF 行字节，复现固定 ARM `q8_0_4x4` 单列核每个输出的算术顺序；没有引入外部库，也不声明已实现打包存储或 SIMD 加速。

`matvec_q8` 默认仍为 `vector_dot`，保留旧诊断路径。`block_fma` 只接受 Q8_0，传入 K 型权重会拒绝。`QwenProjection::q8_0_block_fma` 保留该阶段配置；当前 Qwen 默认已扩展为 `packed_integer`，K 型也使用冻结 packed 单列算术，见 [K 型测试](../packed_k/README.md)。

## 验证

夹具 2,156,620 字节，SHA-256：

```text
3904fe7ef70db2a1ace859076bd5810f08a92df9ff832897195a074d41b7caad
```

逐位比较 864 个矩阵输出。测试额外检查未对齐字节输入、1/3 行子集、非法枚举、错误类型/形状、非有限尺度/输入以及损坏夹具的 SHA-256 拒绝。子集行数无需为四的倍数，因为自有实现按输出独立计算。

在主构建参数中增加：

```sh
-DENGINE_PACKED_Q8_REFERENCE_FIXTURE=/path/to/fixture.bin
```

然后执行 `cmake --build BUILD` 和 `ctest --test-dir BUILD --output-on-failure`。

范围仅限冻结 ARM 单列路径，不能推导 K 型 packed 专家、多列批处理、跨后端或 Metal 的数值兼容性。
