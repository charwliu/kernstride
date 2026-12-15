# K 型 packed 单列算术

`Q8Reduction::packed` 使用原始 GGUF 行字节，复现冻结 ARM CPU_REPACK 核的每输出算术顺序：

- Q4_K/Q5_K：每 64 项合并整数积和，依次执行四次 F32 FMA，再以 FMA 扣除整个 256 项块的偏置。
- Q6_K：整个块的带符号整数积和乘尺度，乘积先舍入到 F32，再单独加到累计值；不能替换成 FMA。
- Q8_0：沿用已验证的逐块整数求和及 FMA。

普通 `vector_dot` 和仅作用于 Q8_0 的 `block_fma` 均保留。Qwen 默认改为 `QwenProjection::packed_integer`。这里实现的是算术顺序，没有物理重排权重或声明 SIMD 性能收益，也没有链接外部参考库。

重放入口：

```sh
ks_qwen_projection_head MODEL_GGUF INPUT_F32 EXPECTED_LOGITS_F32 NEW_OUTPUT_DIR
python3 tests/packed_k/collect_head_v1.py NEW_ARTIFACT_DIR --current-build BUILD_DIR --baseline-build BASELINE_BUILD_DIR
python3 tests/packed_k/collect_prefix_v1.py NEW_PREFIX_DIR --binary BUILD_DIR/ks_qwen_localize
```

为基线和待测版本准备独立的 Release 构建目录。重放还需要匹配的 GGUF、输入向量和完整参考 logits。

## 验证

120 例覆盖三种类型、256/512/768/2048/4096 输入宽度、每例 16 行及八类输入模式。逐位比较全部 1,920 个输出。自有测试额外检查未对齐权重、1/3 行子集、空行、错误存储长度、非有限尺度；损坏夹具必须被 SHA-256 校验拒绝。

夹具 2,781,612 字节，SHA-256：

```text
0e7545a6197cd4ee49e0538cbe28b0e8d4cfcdadafc3550d22490d5d7023048d
```

在主 CMake 参数中增加 `-DENGINE_PACKED_K_REFERENCE_FIXTURE=/path/to/fixture.bin` 后构建并运行 CTest。
