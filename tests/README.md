# KernStride 测试

从仓库根目录执行以下命令。先按[构建说明](../README.md#构建)配置 Release 目录，并在配置时加上 `-DBUILD_TESTING=ON`。完整的 Metal 测试需要可用的 Apple GPU。

## 运行 CTest

部分已注册的测试程序不随默认目标构建。使用 Ninja 时可一次构建全部所需目标。

```sh
cmake --build build --target all ks_metal_sdk_tls_probe ks_metal_graph_execution_tests \
  ks_command_timing_sdk_tests ks_graph_stage_failure_tests ks_sdk_hook_scope_tests
ctest --test-dir build --output-on-failure --no-tests=error
```

仅检查 F16 融合乘加、行点积和注意力时，可单独构建并运行这三个测试。

```sh
cmake --build build --target ks_metal_half_fma_tests ks_metal_half_dot_tests ks_metal_f16_attention_tests
ctest --test-dir build -R '^metal-(half-fma|half-dot|f16-attention)-unit$' --output-on-failure --no-tests=error
```

## 按测试范围查找

| 范围 | 入口 | 额外输入 |
| --- | --- | --- |
| 生成控制 | [设备 ID 与停止条件](generation-selected.md) | 合成后端，无需模型 |
| Metal | [投影与张量](metal/README.md) | 同一构建生成的离线库 |
| Qwen4 | [逐词生成与推测解码](generation/README.md) | 模型、[预分词提示](assets/emerson/README.md)和匹配的参考 logits |
| 性能 | [独立组件测试](performance/README.md) | 各组件指定的构建目录、权重或采集文件 |
| 多模态 | [视觉、图像生成与语音](../docs/design.md#多模态验收) | 对应模型和媒体样本 |

## 测试数据与输出

`fixtures/` 和 `generation/fixtures/` 中的参考值用于判断数值回归。需要外部数据的测试见[外部测试数据](../docs/design.md#外部测试数据)。缺少输入时，单独说明未执行的检查。

将新生成的报告和采集数据写入仓库根目录下的 `artifacts/` 或构建目录。要求独占创建的命令需指定尚不存在的输出路径。
