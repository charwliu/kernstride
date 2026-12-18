# Qwen4 生成测试

详见[数值与性能对照](../../docs/design.md#qwen4-数值与性能对照)。

## MTP 与逐词解码

将 `MODEL` 设为带 MTP 权重的 oQ4e 或 8bit 快照路径，分别测试两种权重。工具先保存 Native 的 128 行完整 FP32 logits，释放模型后加载 MTP，使用 BF16 KV 重新生成。检查每个已提交词元及整行 logits，遇到差异时报告首个位置并失败。工具还会重置会话，将全部候选设为结束词元，验证只提交锚点，再恢复正常验证并逐位检查后续 logits。

支持设备端 MTP 树的 Metal 路径用一次草稿投影生成两个同层候选。若历史续写与首选吻合，可将第三行用于验证下一层。审计检查接受路径的父节点与词元，输出同层分支轮数和第二候选命中次数。同层两个候选各计一次提议，逻辑深度为 1。比较不同树形时，同时报告接受数占提议数的比例，以及至少命中一次的验证轮数占比。逐词收尾不计入验证轮数。

```sh
cmake --build build-release --target ks_qwen4_prefix_audit
for n in 1024 2052; do
  build-release/ks_qwen4_prefix_audit "$MODEL" --mtp-parity "tests/assets/emerson/$n.ids" --require-sibling || exit 1
done
build-release/ks_qwen4_prefix_audit "$MODEL" --mtp-parity tests/assets/mtp-lookup.ids --require-lookup
```

- `--require-sibling` 要求至少命中一次第二候选，且至少一次两个兄弟均被拒绝后继续核对两个位置。
- `--require-lookup` 要求至少一次沿父子路径接受两个 Lookup 词元。[专用输入](../assets/mtp-lookup.ids)将英译中提示中从第 21 个词元开始的 8 个 ID 连续重复 8 次，仅用于触发历史续写，不计入吞吐基准。
- 两个选项互斥，未覆盖指定路径时返回失败。任意提示可省略覆盖选项，仅检查逐位一致性、接受路径和停止恢复。参见[设备端 MTP 设计](../../docs/design.md#qwen4-mtp)。

## Splash 逐词基准与 DFlash2

[英译中基准提示](../assets/emerson/README.md) 提供 1,024 和 2,052 词元的完整文本及预分词输入。每条提示需配套使用对应的参考 logits。

```sh
cmake --build build-release --target ks_qwen4_prefix_audit
build-release/ks_qwen4_prefix_audit MODEL --reference tests/assets/emerson/1024.ids S1.f32
```

使用含 `dflash2` 子目录的模型，KV 固定为 BF16。示例中的 `1024.ids` 包含空白分隔的十进制提示词元 ID。
`S1.f32` 必须来自相同模型、提示和 KV 设置下的 Splash 逐词贪心生成，包含从首词开始的
128 行原始 FP32 logits，每行 248320 个值，无文件头。保留模型快照、提示摘要和 Splash 版本以便复核。

工具逐行输入参考 argmax，报告固定前缀的 top-1 差异、逐位相等元素数、最大绝对误差和 RMSE。
随后重置会话，分别执行本机逐词生成与八行 DFlash2，检查全部 128 个词元和 logits，末尾只剩一词时逐词收尾。
跨引擎误差作为诊断输出。本机两条路径不一致时命令失败。

## Qwen4 oQ4e 与 oMLX

用本地模型和 oMLX 自带的 Python 运行审计。两端消费相同的词元 ID，每个固定位置独立比较 top‑1，自由生成另记首个分叉位置。oMLX 参考关闭 MTP 和 KV 压缩。

```sh
cmake --build build-release --target ks_qwen4_prefix_audit
/path/to/omlx-python tests/generation/compare_qwen4_prefix.py /path/to/Qwen4-oQ4e \
  --native build-release/ks_qwen4_prefix_audit --output /tmp/qwen4-prefix-audit \
  --corpus /path/to/corpus.json
```

`corpus.json` 是记录列表，每项包含 `id`、`genre`（`code`、`dialogue` 或 `prose`）、相对清单的 UTF‑8 `path`、起始前缀长度 `prefill` 和评分位置数 `positions`。三类合计至少 16,384 个评分位置。换用 `--regression-only` 可独立运行随仓库保存的第 69 步用例，检查固定回放和自由生成中的 MTP 是否与原生逐词解码一致。

可离线运行 `ctest --test-dir build-release -R 'qwen4-audit-unit|comparison-fixture-unit|comparison-run-unit'` 和 `python3 tests/generation/qwen4_comparison_test.py`。Python 用例需要 NumPy。测试覆盖词元输入、完整词表行、原生 trace 配置和词元计数、MTP 批次、视觉审计环境隔离及服务检查点覆盖。

运行 `python3 tests/generation/trace_state_test.py` 和 `python3 tests/generation/verification_test.py build-release` 可离线验证状态与日志校验、验证树接受路径及提交后 logits。后者需要先构建 `ks_compare`。真实短上下文对照使用 `python3 tests/generation/trace_state.py build-release "$MODEL"`。该用例固定容量为 256，核对每个选择点的完整词表和全部主干状态。两种模式分别检查物理 bank 与 MTP 专用数据的格式和取值，只对共同的逻辑状态做逐位比较。
