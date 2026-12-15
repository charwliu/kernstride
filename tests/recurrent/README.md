# Qwen 递归 CPU 组件

`gated_delta.hpp` 提供因果深度卷积及 SiLU、带 epsilon 的 Q/K L2 归一化、门控参数变换、单序列 GatedDeltaNet。接口只读取输入状态并返回新状态；调用方可在整个层或会话成功后提交。当前是 F32 标量诊断配置，不含输入/输出投影、输出门控 RMSNorm、MoE 或整模型执行。

递归头映射为 `value_head % key_heads`；状态为 `[value_head, value_coordinate, key_coordinate]`，最后一轴连续。每步先衰减状态，再以衰减后的状态预测 V 残差，执行秩一更新，最后用更新后的状态投影 Q 并乘 `1/sqrt(head_dim)`。卷积历史按 `[channels, kernel_size-1]` 保存，时间从旧到新；卷积核最后一项对应当前词元。GGUF `ssm_a` 已保存负的 `exp(A_log)`，不可重复变换。

## 复现

从 engine 仓库根目录运行。基础单元测试不需要外部数据；外部参考比较需要显式指定夹具，缺失或 SHA-256 不符会失败。

```sh
cmake -S tests/recurrent -B build-recurrent -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE="$PWD/cmake/llvm23-macos.cmake" \
  -DKS_LLVM_ROOT=/opt/llvm/23.1.5 \
  -DCMAKE_OSX_SYSROOT="$(xcrun --sdk macosx --show-sdk-path)" \
  -DCMAKE_BUILD_TYPE=Release \
  -DRECURRENT_REFERENCE_FIXTURE="$PWD/../.reference-artifacts/sha256/628b46d6767f72627b6fac2bf0d79e873fd759ff288d39df5e989d0fbe22c1cb"
cmake --build build-recurrent
ctest --test-dir build-recurrent --output-on-failure
```

新目录加 `-DRECURRENT_SANITIZERS=ON -DCMAKE_BUILD_TYPE=Debug` 检查 ASan/UBSan；另一个新目录加 `-DKS_ENABLE_LIBCXX_EXPERIMENTAL=ON` 检查 experimental 链接配置。本组件不使用 experimental API。顶层测试已纳入 `recurrent-unit`；顶层外部数据选项为 `ENGINE_RECURRENT_REFERENCE_FIXTURE`。

手算测试覆盖非对称状态、先衰减再更新、模运算头映射、当前词元输出、非零卷积历史续接、核宽 1/4、通道与历史轴、L2 epsilon 位置、极大正负门控以及形状、范围、NaN/Inf、算术溢出拒绝。
