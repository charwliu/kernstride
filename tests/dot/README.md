# F32 点积与递归融合更新

`DotReduction::arm_fma16` 显式实现冻结 LLVM 23 ARM CPU 单列点积的计算顺序：16 个交错 F32 FMA 累加器，按四个四通道组执行固定树形归约。它不是平台无关的“更高精度求和”。默认公共算子仍保留 `sequential_f32`；Qwen 默认会话采用新配置。

尾部由实际二进制确定：每四项先计算 F32 乘积，再顺序加入 F32 累加值；最后 0–3 项使用 FMA。

`cpu::dot_f32` 用于已解码向量，`matvec(..., arm_fma16)` 仅接受 F32 权重，按行解码并支持未对齐字节。`gated_delta(..., arm_fma16)` 复用同一点积核心，并将秩一状态更新改为显式 FMA。旧配置仍保留原运算顺序。

```sh
cmake -S . -B build-dot -DCMAKE_BUILD_TYPE=Release \
  -DENGINE_DOT_REFERENCE_FIXTURE=/path/to/DOTREF01.bin \
  -DENGINE_RECURRENT_REFERENCE_FIXTURE=/path/to/GDNREF01.bin
cmake --build build-dot
ctest --test-dir build-dot -R 'dot|recurrent' --output-on-failure
```

## Tiny 的 F32/BF16 投影配置

`DotReduction::arm_fma64_unblocked` 使用 64 个 F32 FMA 累加器，按 32/16/8/4 路对半合并，再顺序相加最后四路；尾部顺序 FMA。`arm_fma64` 每 2048 项形成上述部分和，再顺序合并。`arm_matrix_fma64` 仅用于 `matvec`：原始矩阵元素数达到 `2^21` 时使用面板，否则不分块。此分派对应当前固定 SDK/参考及已测形状，不是通用 BLAS 调度规范。三个配置均要求最近偶数舍入，仅支持 F32/BF16 矩阵；上下文不足的 `dot_f32(..., arm_matrix_fma64)` 和 GDN 均拒绝。

```sh
cmake -S . -B build-dot64 -DCMAKE_BUILD_TYPE=Release \
  -DENGINE_PROJECTION_F32_REFERENCE_FIXTURE=/path/to/projection.bin
cmake --build build-dot64
ctest --test-dir build-dot64 -R dot64 --output-on-failure
```
