# Qwen4 生成测试

详见[数值与性能对照](../../docs/design.md#qwen4-数值与性能对照)。

## 真实模型测试互斥

同一 macOS 用户的各个 Codex 会话、工作树和构建目录共用 `/private/tmp/kernstride-real-model-<uid>.lock`。模型审计程序、真实模型脚本和启用 `BUILD_TESTING` 的 `kernstride bench` 会等待独占锁。测试驱动负责覆盖整轮服务及其 worker，单个测试内部的多会话验证仍可执行。无权重单元测试、参数检查和合成夹具保持并行。

锁由内核管理，最后一个持锁描述符关闭时自动释放。文件会保留，请勿删除。切换工作树后要重新构建旧的测试二进制。直接启动的日常 `kernstride serve` 和 `run` 不会主动加锁。临时编写的真实模型测试若尚未接入锁，可用以下方式启动。

```sh
python3 tests/generation/model_lock.py /path/to/custom-model-test "$MODEL"
```

每条调用链只由一层负责加锁。请勿用上述命令再次包裹已加锁的测试。Python 对照脚本在启动自行加锁的原生审计前先释放参考模型阶段的锁。

以下回归无需模型权重，会实际占用全局锁，请单独运行。

```sh
cmake --build build --target ks_server_audit ks_qwen4_prefix_audit ks_inference_audit
python3 tests/generation/model_lock_test.py build -v
```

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
随后用独立会话分别执行本机逐词生成与 DFlash2，检查全部 128 个词元和 logits，末尾只剩一词时逐词收尾。
可在参考文件后指定 4、8 或 16 行，默认 8 行。没有 Splash 文件时可单独核对本机路径。

```sh
for width in 4 8 16; do
  build-release/ks_qwen4_prefix_audit "$MODEL" --dflash-parity tests/assets/emerson/1024.ids "$width" || exit 1
done
```

已计数的验证轮必须有完整轨迹。同一父行不能重复提议同一词元。实时审计只在剩余步数足够且未选中结束词元时要求继续接受匹配的子行。离线 v1 样本没有这两项信息，只核对已接受路径。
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

## 视觉验收指标

`ks_server_audit EXE MODEL_DIR --matrix A.png B.png C.png abc.mp4` 分列候选接受率、验证轮命中率、worker 首词毫秒数、验证 GPU 纳秒数、首词后吞吐和 worker 设备内存峰值。GPU 时间累计验证调用内完成的 Metal 命令耗时，可能包含重叠和预取，不代表端到端耗时。峰值是 worker 启动后的分配高水位。分母为零或计时不可用时输出 `N/A`。开启审计会增加读回开销。`--matrix-full` 还用禁用 RAM 缓存的服务检查 SSD 前缀回放，再移除测试目录中的前缀快照，单独检查图像与视频的 SSD 特征命中。

## 第 69 步样本的三处数值分叉

用本地 oQ4e 快照 `4fa350607f3bea79553540af93b0dae05d09a00d`、BF16 KV 和 [step69 固定历史](fixtures/qwen4_oq4e_step69.json) 做教师强制回放。位置从 1 起算，分差为原生首选与样本词元的原始 logit 之差。两种预填充方式下样本词元都排第二。

| 步 | 样本 ID | 原生 ID | 整段预填充分差 | 逐词预填充分差 | MLX 整段 / 逐词首选 |
|---|---:|---:|---:|---:|---:|
| 62 | 16 | 17 | 0.440882 | 0.366858 | 16 / 17 |
| 92 | 318 | 9609 | 0.492196 | 0.317267 | 9609 / 9609 |
| 93 | 2896 | 4211 | 0.225487 | 0.094402 | 2896（与 4211 同分） / 2896 |

本次临时插桩记录了输入嵌入、40 层残差输出和词表头输入。将原生词表头输入转换为 BF16，单独交给 MLX 的 `lm_head`，六组首选均保持原生结果。整条路径对照时，嵌入一致，第 0 层输出相对 L2 差为 0.46% 至 0.65%。整段预填充时三个位置的相对差增幅最大处分别在第 17、17、16 层，逐词时在第 17、17、9 层，层号从 0 开始。

这里直接调用 oMLX 随附的 MLX-VLM Qwen4 实现，加载时将模型类型别名从 `qwen4_moe` 映射到 `qwen4_exp`。兼容补丁注册返回 false，加载器提示 RMSNorm 权重中心不明确并保留原值。此对照无法复现历史 oMLX 服务的完整执行环境，不能用来替换参考 ID 或放宽逐位验收。


### 第 0 层的首个算子差异

使用同一个快照，单独加载第 0 层 `attn_hyper_connection` 的仿射量化权重，将相同的原生残差分别送入原生解码图和 oMLX 随附的 `hc_fused.fused_forward`。临时探针读取归一化后的 BF16 输入、低秩降维与 SiLU 的融合输出、注入系数和混合输出。两种预填充方式在下表中得到相同计数。每格为与原生输出不相等的元素数。

| 步 | 归一化 / 8192 | 注入 / 4 | 降维及 SiLU / 256 | 在 MLX 降维后增加 BF16 舍入 / 256 | 混合 / 2048 |
|---|---:|---:|---:|---:|---:|
| 62 | 0 | 4 | 184 | 2 | 276 |
| 92 | 0 | 4 | 179 | 2 | 94 |
| 93 | 0 | 4 | 176 | 2 | 109 |

首个观测到差异的操作位于第 0 层注意力超连接的两个并行投影。原生 [注入投影](../../src/metal/tensor_graph_ops.metal) 使用归一化过程中的 FP32 值做点积，同时将 BF16 副本交给后续降维。MLX 融合核从 BF16 输入计算注入，输出系数也舍入到 BF16。用相同权重在 CPU 重算注入，FP32 输入与原生系数的最大绝对误差为 3.88e−7，改用已采集的 BF16 输入后为 9.37e−5。

原生 [降维投影](../../src/metal/tensor_tiled_affine.metal) 的 `EpHyperLow` 在乘 0.25 并计算 SiLU 前先舍入至 BF16。MLX 融合核直接对 FP32 归约结果做缩放与 SiLU。单独补入这次舍入能解释绝大部分低秩差异，但仍有每步两个元素不同。该实验针对指定融合核，无法确定历史服务是否采用相同分派，也不足以归因最终词元变化。保留原生数学路径和原始参考样本。

### 剩余两个降维通道

对齐 SiLU 指数函数后，差异仍存在。使用同一 BF16 输入，将第 0 层 Q8 权重按组解码为 `code × scale + bias`，分别保留 FP32 与先舍入到 FP16，在 CPU 用双精度重算点积。两路均在除以 4 前及 SiLU 后舍入至 BF16。前者复现补入 BF16 舍入的 MLX，后者复现[原生列投影](../../src/metal/kernels/gguf_column_tile.h)的半精度解码权重。两种预填充方式及三个步骤的各 256 个输出均匹配各自对照。

| 步 | 差异通道（从 0 起） | 仿射点积 | 权重先舍入至 FP16 的点积 |
|---|---|---|---|
| 62 | 7、55 | −6.798543、−19.811254 | −6.796419、−19.813135 |
| 92 | 163、186 | −10.219024、−17.562238 | −10.218173、−17.563739 |
| 93 | 12、135 | −26.063948、−17.561877 | −26.061648、−17.563188 |

六个点积均跨过 BF16 舍入中点。回归测试固定这些点积及两侧的激活结果，覆盖舍入边界。该结论只解释降维输出，未证明最终 top‑1 的唯一原因。

## 视觉状态与恢复回归

```sh
for width in 2 4 8 16; do
  build-release/ks_qwen4_prefix_audit "$MODEL" --visual-state "$width" || exit 1
done
for mode in mtp dflash2; do
  build-release/ks_qwen4_prefix_audit "$MODEL" --checkpoint "$mode" --short || exit 1
done
build-release/ks_metal_tensor_tests build-release/matvec.metallib
```

`--visual-state` 使用 5 个文本词元后的 2×3 合并网格与合成视觉特征。宽度 2 使用 MTP，其余宽度使用 DFlash2。连续运行 8 轮，至少一轮拒绝候选，再推进两步。重置后按相同树宽回放，检查所有候选、父节点、接受路径、完整 logits 和状态摘要。再按已提交历史逐词回放，逐位置检查完整 FP32 logits，在每轮边界检查主干 KV、卷积、活动递归状态、PLE 和 MTP 前一残差。DFlash2 另检查每次提交范围外的草稿 K/V 槽保持不变。同宽恢复要求完整草稿缓存逐位一致。树验证提交的 FC 与 K/V 投影采用和逐词消费一致的 BF16 MMA 归约，逐词回放也要求草稿缓存逐位一致。只替换其中一个投影时，4 行样本仍有 80/80 个块次不同。两处同时替换后，4、8、16 行分别为 0/80。

`--checkpoint` 在原有两步逐词恢复对照之外，于仍有生成空间的边界各执行一次恢复前后验证，要求所有候选的完整 logits 和树结构逐位一致。`ks_metal_tensor_tests` 直接向接受核输入不同兄弟顺序、拒绝及部分接受的树，同时核对输出、提交路径、未使用行和 GDN 掩码。

完整视觉矩阵还会在图像 Responses 端点运行流式对照，在 Chat 端点验证非零温度逐词采样，取消后重新请求同一图像并比较冷算。采样词元可不同于完整 FP32 行的 argmax。日志中的 `media_ms` 合计两阶段媒体解析与解码预处理调用，包含缓存查询，`vit_ms` 是视觉编码调用的墙钟时间，`suffix_prefill_ms` 只计尚需填充的后缀。各阶段可能包含在首词延迟中，不能重复相加。

## 视觉内容、处理器与语言参考

`--matrix-full` 额外启动一次未指定 `--verify-rows` 的 DFlash2 服务，检查默认 8 行。追加和分叉沿用本轮基准生成的助手正文，核对原图的 P−1 快照。各请求报告实际采样帧数、视觉词元数、总输入、验证宽度、KV、预填充及缓存配置。阶段未执行显示 `N/A`，应有计时记录缺失则失败。跨宽度报告相同历史上的完整 FP32 误差和 top‑1 命中数，贪心一致性检查覆盖 ID、正文和停止原因。同配置回放仍要求所有位相同。

`--matrix-long` 让 16K 分别落在段首、内部和段末，保留至少 2048 个后续词元以触发周期发布。长矩阵为测试服务设置 20 GiB 单请求写入预算和 24 GiB 前缀磁盘配额，使 128K 的周期快照与最终快照可以同时落盘。聊天模板通常在媒体之后添加文本，因此 P−1 的三个位置由 `--visual-state` 直接构造，验证安全边界、禁止段内保存、恢复后末行只消费一次及完整 logits。损坏位置偏移、网格或草稿块布局后要求拒绝，再用完好快照恢复。

### 视觉状态、分派与数值诊断

使用 `sh tests/generation/visual_profiles.sh BUILD OQ4E_MODEL EIGHT_BIT_MODEL ABC_DIR OUTPUT` 分别运行两种语言权重和两种 KV 格式的完整短、长矩阵。每个组合还会导出单图、多图、两种视频和重复图像，串行执行宽度 2、4、8、16 的固定历史测试。输出目录须不存在。脚本按语言张量对应的量化描述检查路由专家、共享专家、N-gram、词表头和其余投影的实际位宽、分组与 affine 模式，分开保存各组合的日志，任何组合失败均返回非零。单次运行可设 `KS_MATRIX_KV=int8`，默认 BF16。各宽度重新建立同权重、同 KV 的 Native 对照。请在整个测试期间保持可执行文件不变，其哈希参与缓存身份。

- `--matrix-full` 区分无缓存、部分特征命中、全部特征命中和语言状态命中。多图、重复、混合、追加及分叉另起关闭两级缓存的服务独立重算。历史助手头无法区分当时使用了哪种推理设置。视觉预填充在 `<think>` 和 `</think>` 之前都保留分块边界，以便分别复现 medium 和 none 的 P−1。INT8 追加样本修复前与冷算的最大绝对误差为 5.16576，分块对齐后为 0。
- `--matrix-long` 在同一目录混合写入两组快照，重启前检查各位置的文件数。也可单独使用 `--matrix-16k` 和 `--matrix-128k`。后者在 131069 个输入词元后请求 3 个输出，再对照预算为 2 的单步路径。16K 各样本完成 SSD 命中后截断最终快照，要求精确回退至对应周期边界。128K 样本同时截短 131068 和 114688 两个快照的负载，要求从 98304 恢复且所有生成行逐位相同。故障注入仅操作测试私有目录。
- `KS_VISUAL_WRAP=1` 将 DFlash2 的 `--visual-state` 初始历史改为 2046，跨越 2048 槽后保存、恢复并继续推进。环外写入检查同时覆盖 K 和 V 的不同布局。该测试也会在 4096 容量的会话中预填充到 4094，检查 MTP 或 DFlash2 只用两行验证、提交结果与逐词计算逐位一致、剩余位置不足时拒绝再次验证。
- `ks_qwen4_prefix_audit MODEL --visual-fixed WIDTH CASE_DIR` 读取下文导出的一组输入，例如 `ABC/native/video`。按导出的 `prefill_ends` 重建分块，旧清单仍使用单段 P−1。先用 Native 逐位复验导出的全部 FP32 行，再分别以宽度 2、4、8、16 运行。每个验证锚点前恢复同一快照并强制消费给定历史，分叉后继续比较。跨宽度分别报告逐位元素计数、top‑1、最大绝对误差及 RMSE。固定历史不替代自然生成。
- `visual_cli.py` 在媒体解析、视觉编码和长预填充阶段断开连接，检查许可释放及后续执行。另用 medium 追加、分叉请求对比 RAM 命中和关闭缓存时的完整行摘要。
- CLI 和 Swift 检查运动方向、首末半开区间及两段视频交换顺序后的答案。用 `PYTHONPATH=tests/generation python3 -c 'from visual_cli import motion_clip, Path; motion_clip(Path("motion.mp4")); motion_clip(Path("reverse.mp4"), reverse=True)'` 生成夹具。Swift 实机测试的 `KS_TEST_MOTION_VIDEO` 和 `KS_TEST_REVERSE_VIDEO` 分别指定这两个文件。

视频回归保留 MP4 的前置索引，分别截去约 90%、50%、10% 的媒体数据。探测和解码都应在写入 patch 前报告 `media_invalid`。单槽 HTTP 测试要求在接纳前返回 400 并能继续处理正常视频。单次媒体工作进程的 45 秒上限与请求服务时限取较早者。10 秒门限只用于预览排队。

### 视觉分层对照记录

以下为官方 BF16 视觉塔和 oQ4e 原生路径的 ABC 样本诊断值。采用相同源帧、原始图像尺寸和显式关闭推理指令。图片预处理在转换为 BF16 后逐位一致。视频使用 AVFoundation 解码并绘制到 sRGB 缓冲，三帧与 FFmpeg 参考的最大通道差均为 12。原生 patch 反算的字节与前者完全一致，偏差在进入 Metal patch 归一化之前已经存在。

以相同 BF16 patch 输入两个视觉塔，在投影后、位置相加后以及 27 层的 norm1 与残差输出处读回。第三张图片的 patch 投影有 5 个 BF16 元素不同，最大绝对误差 0.001953125。三张图合并后的位置相加输出有 160 个不同元素。第 0、6、12、18、24、26 层残差输出 RMSE 分别为 0.000987、0.003084、0.016425、0.021817、0.028806、3.517795。不同层尺度不同，不能直接用这些值设置验收阈值。

单独输入 ABC 第一张图片，插桩版与常规构建的最终视觉特征逐位一致。逐算子向上游重放相同的原生 BF16 输入，patch 投影有 2 个元素不同，最大绝对误差为 2.38419×10⁻⁷。以 FP64 点积加偏置再转 BF16 为参照，上游有 2 个元素不同，原生有 4 个。第 26 层输入相同的整块对照最大绝对误差为 64。分别固定子算子输入后，norm1、QKV、旋转位置编码、注意力、输出投影含残差、norm2、第一层含激活、第二层含残差的最大绝对误差依次为 0.015625、0.03125、0.015625、0.0625、0.015625、0.0625、0.5、0.5。将末次投影与残差改用 FP32 相加后再舍入的模拟对照反而相差 64。这些测量值不作为验收阈值。

ABC 的 YUV420p 两个色度平面均为 128。按有限范围解码亮度后，对比原生 paired 两个时间组的前三个有效平面，最大灰阶差为 11。再按 1.96 次幂近似线性化并编码成 sRGB 后降至 3。该实验只估计颜色转换的影响。

固定解码样本后，AVAssetImageGenerator 在原轨道和组合轨道上给出的源灰阶都是 128。Core Graphics 绘制到 sRGB 后，BT.709、显式 sRGB 和线性传递函数分别得到 139、128 和 188。原生 patch 审计现在用 `video_profiles.swift` 逐个读取固定 OCR 呈现时刻的源 ICC 配置，由 Pillow ImageCms 将独立核验过的 RGB 转为 sRGB。辅助脚本不输出视频像素。在本机同一批 ABC、AABBCC 导出上，仅做 ICC 校正后最大通道差从 12 降为 3，逐帧平均绝对误差从 0.043–0.062 降为 0.0036–0.0053。仍按原阈值验收，差异包括两个解码器的取整和色彩转换实现。原生视频矩阵审计需要 macOS、Swift 和带 LittleCMS 的 Pillow。上游处理器继续使用原始 PNG。

对于 8 位有限范围 YUV420，FFmpeg 和 VideoToolbox 对中性灰的取整也有差异。例如 Y=153、Cb=Cr=128 时，本机两者分别产生 (160,160,160) 和 (159,160,159)。当白底灰阶为 253 时，KS1 的文字和视频绑定均正确，但仅做 ICC 校正的平均绝对误差为 0.644。平均绝对误差仍要求严格小于 0.25，最大通道差不超过 16。

参考端先用 FFmpeg 独立核对 PNG，再按同一组源帧编号读取原始 YUV 平面。8 位、10 位 YUV420、422、444 分别使用 3×3、1×3、1×1 的 Cb 和 Cr 邻域。按编码画幅计算色度平面，奇数尺寸按采样间隔向上取整。只在编码画幅边缘复制边界值，裁剪边界保留实际相邻色度。不支持的像素格式或所选源帧的格式、色彩声明和色度位置不一致时保留 ICC 比较。

按夹具的位深、全范围或有限范围、色度采样格式和位置（`chroma_location`）、矩阵、传递函数和原色生成独立的 448×192 色块视频。每个 8×8 色块表示一种亮度和色度邻域组合。每帧容纳 1344 个色块，组合更多时按需增加帧数。每个色块读取中心采样格的四个亮度位置，按原始编码坐标选取对应结果。先查表还原 sRGB，再执行亚像素裁剪、像素宽高比校正和轨道仿射变换，避免插值查找表下标。缩放、剪切和非直角旋转沿用相同的色彩校准。每段最多处理 131072 个源像素，先在段内去重，再合并各段和各帧的色块。分段边界沿用完整编码画幅中的邻域。缩放系数相差一个 16.16 定点单位就可能改变平台滤波。原生 patch 参考将这些仿射变换交给 Core Graphics，输入仅含校准后的 sRGB 像素和独立计算的几何参数。先缩放再转色在本机对照中产生最大 13 级通道差。单位正交变换和独立 PNG 绑定仍沿用 Pillow。8 位全范围 MJPEG 使用独立的 JPEG 校准帧。4:2:0 保留原色度，4:2:2 对相邻两行取均值，4:4:4 对 2×2 色度格取均值。均值半值向上取整，奇数边缘重复最后一个样本。按编码坐标计算后再裁剪。混合采样时按 FFprobe 原始样本位置和长度选取 JPEG，防止 FFmpeg 重建滤镜时重置帧号。按采样格式分组解码原始分量，按呈现顺序复用校准结果。其余色彩声明须一致。将校准色度格按最近邻展开为 YCbCr 分量，以质量 100 和 4:2:0 编码并直接封装，避免用 AVC 的颜色转换结果代替 JPEG。其他 8 位视频使用 libx264，10 位需要 libx265。Swift 通过组合轨道读取合成视频，macOS 15 及以上对 HDR 强制转换到 SDR，其余匹配源，再绘制到 sRGB。直接读取原轨道或缩小校准画面会改变部分 HLG 样本的取整。仅合成视频提供查找表，原夹具提供 ICC 配置。校准不读取原生导出值，也不改变上游处理器输入。

在独立诊断构建中，替换整套视觉特征为上游结果，保留原有模板、输入 ID、语言权重和贪心解码。ABC、AABBCC 各四个用例仍全部未通过 OCR，单图和多图回答出现大小写变化。该对照排除了仅替换视觉特征即可恢复这组 OCR 的假设。

使用固定版本的官方 BF16 语言模型和视觉塔，ABC 单图贪心输出为 `Kx1`，未读出 `KS1`。说明这一样本在没有原生算子及语言量化时也会失败。此单图结论不能外推到其余样本。统一推理分块前后，oQ4e 同一单图回答从 `kx1` 变为 `Kc1`，其余四个导出样本的生成序列也有变化。分块对齐保证同一配置下缓存与冷算一致，跨版本不保证逐位相同。

### 离线与实机步骤

需要 NumPy、Pillow 11 以上和带 libx264 的 FFmpeg 和 ffprobe。用实际展示时间戳和显示像素预算独立计算采样和补帧，避免把任意视频按固定帧率解释。使用新目录以避免复用残留产物。导出目录包含原始输入和模型结果，仅对测试夹具使用。为对齐固定处理器，导出请求显式加入关闭推理的系统指令，图像使用原始尺寸。常规缓存矩阵仍采用默认请求。

```sh
T=tests/generation
B=build-release
python3 "$T/visual_reference_test.py"
python3 "$T/visual_reference.py" "$WORK/ocr"
python3 "$T/visual_cli.py" "$B/kernstride" "$MODEL" "$WORK/ocr/ABC"
for sample in ABC AABBCC; do
  f="$WORK/ocr/$sample"
  n=2
  k=3
  if [ "$sample" = AABBCC ]; then n=3; k=5; fi
  KS_MATRIX_EXPORT="$f/native" "$B/ks_server_audit" "$B/kernstride" "$MODEL" --matrix-export \
    "$f/1.png" "$f/$n.png" "$f/$k.png" "$f/clip.mp4" || exit 1
  python3 "$T/visual_reference.py" "$f/native" --expected "$f/expected.json" --check-matrix || exit 1
  python3 "$T/visual_reference.py" "$f/native" --expected "$f/expected.json"
done
```

导出目录保留一份模型根目录的 `tiktoken.model`。旧导出或其他模型布局可给 `visual_reference.py` 传入 `--tokenizer /path/to/tiktoken.model`。审计只使用与固定 Qwen4 参考词表 SHA-256 一致的文件，无需加载模型或执行分词器代码。按逐行 logits 的贪心 ID 还原回答，并与清单正文逐字核对。两个结束 ID 为 248046 和 248044，只能出现在末尾。第 32 步产生结束 ID 仍计为 `stop`，没有结束 ID 时必须用完 32 步并标记为 `length`。

`--check-matrix` 检查同一次固定配置的五个原生导出，包括 `duplicate` 中的两份首图。对相同网格和相同 patch 逐位核对视觉特征。该项只检查导出一致性，不为 OCR 计分。四个内容用例单独验收，官方参考也只覆盖这四项。跨模型的特征按参考误差阈值验收。

独立内容审计检查四个用例来自同一套冷启动 Native 导出、缓存关闭、KV 格式和基座分片清单一致。允许 BF16 和 INT8 KV。固定导出器使用 `rows=8 prefill=2048 overlap=0`，对应服务启动默认值。逐项检查文件大小、摘要格式与跨用例一致性。只有完整验收要求与参考基座的权重摘要一致。按固定处理器的完整模板核对系统指令、角色、每段媒体及时间标记、用户问题和助手提示。时间标记取每对时间槽的中点，尾帧单独成组时重复末槽。视频重新逐帧解码，与处理器使用的 PNG 逐像素比对。文字夹具检查 PNG 签名、8 位 RGB 头、单帧和无透明度。拒绝未知关键块、APNG、XMP 元数据、非默认 EXIF 方向以及 `tRNS`、`iCCP`、`gAMA`、`cHRM` 和 HDR 等额外色彩声明。固定夹具即使嵌入等效 ICC 配置也会被拒绝。普通文本注释和方向 1 可以保留。可选的 PLTE 只能在 IDAT 之前出现一次，须含 1 至 256 个三字节表项。允许连续分块的 IDAT 和 Adam7 交错，按扫描行长度限制解压输出，检查滤波类型、压缩流结束位置与校验和。此约束只适用于 OCR 参考夹具。

原始文件字节数必须精确匹配，NPZ 按验收范围检查数组集合、重名和每个 NPY 载荷的结束位置。清单中的计数、网格、时间槽、时间戳、位置偏移和分块边界均为整数。若提供 `prefill_ends`，必须为严格递增的正整数序列，终点为 P−1。Python 检查分块记录结构，C++ 固定历史回放负责按记录执行并逐位验证。

每秒一帧。审计按预期文字重新绘制源图，与解码 PNG 的逐通道差最多为 4。生成与复核应使用相同的 Pillow 默认字体。原生 BF16 patch 必须能由 8 位通道归一化得到。图片反算字节须与 PNG 相同。视频允许 AVFoundation 与 FFmpeg 存在解码差异，逐通道最大差为 16，平均绝对差小于 0.25。同一源帧在两种视频模式、重叠时间槽和尾帧补齐中的数据须逐位一致。

视频参考遍历所选轨道的全部视频样本描述，不按编码标签筛选。按 `clap` 有理数计算有效画幅，在 FFprobe 提供整数裁剪边距时避免重复扣减。容器 `pasp` 两个无符号间距均非零时直接按分数计算，否则按解码后端回退。对于 H.263（含 H.263+）、MPEG-4 Part 2、MJPEG、MPEG-1/2 视频、DV、DPX、TIFF 和 PNG 视频，FFprobe 可能从编码流读出非方形比例，但平台格式描述缺少像素间距。macOS 上使用 Swift 脚本 `video_aspect.swift` 按轨道 ID 读取全部格式描述，仅返回像素间距，缺失时按 1:1 处理，拒绝比例不一致。非 macOS 离线测试对这些编码采用实测默认值 1:1。其他编码沿用 FFprobe 的回退值。即使显示矩阵为单位矩阵，FFprobe 也可能从 `tkhd` 显示宽高推导比例。使用 FFprobe 回退时若存在显示矩阵，或轨道显示宽高按原始 16.16 精度与编码尺寸不符，则在临时副本中将电影和所选轨道矩阵置为单位矩阵、将所选轨道显示宽高置零，仅重查像素比例。时间、裁剪和轨道变换均取自原文件。要求所有样本描述的声明尺寸一致，按裁剪、像素宽高比、轨道变换的顺序计算显示尺寸。只读取所选轨道 `tkhd` 的线性部分，避免 FFprobe 的合成矩阵额外引入电影头 `mvhd` 的变换。对精确分数和最终舍入的整数尺寸分别检查大小与长宽比，再计算采样预算。用 FFprobe 读取忽略编辑列表的原始呈现时钟，再按轨道 ID 读取 MOV/MP4 的 `elst`。先按源呈现顺序编号，再映射到电影时间轴，保留空编辑和重复引用，最后舍入到微秒并按半开区间筛选。分片含负合成偏移时，参考脚本独立按 `tfdt`、逐样本时长和 `trun` 的有符号偏移重建呈现时钟。混合分片还按 `stts` 和 `ctts` 重建初始样本的呈现时钟。初始样本数与所选轨道全部 `trun` 样本数之和必须同时等于读包数和解码帧数，此时允许 `nb_frames` 仅报告初始样本数。没有编辑列表时以最后呈现样本的终点计算混合分片时长。按解码顺序标记初始样本与分片样本，再按呈现时间合并，允许 B 帧跨越分片边界。只有帧数相等且两组样本各自与 FFprobe 的时间差恒定时才使用原始时钟，保留真实的首段偏移和段间空隙。原始呈现时钟必须严格递增，舍入后的微秒时间戳允许相等。分片视频的开放式末尾编辑按源样本终点和声明速率计算总时长。原生计划报告源帧编号。生成和核验 PNG 时让 FFmpeg 忽略编辑列表，按完整参考时钟指定的源编号解码，再按呈现顺序重排或重复取图。即使轨道矩阵为单位矩阵，FFmpeg 也使用 `-apply_cropping codec -noautorotate` 保留容器裁剪和旋转前的画面。参考计划按声明尺寸计算。像素审计按源编号核对 FFprobe 的逐帧尺寸，并以 `-noautoscale` 禁止 PNG 编码器自动缩放。FFmpeg 实际解码尺寸不符时，像素核验失败，不据此推断 VideoToolbox 的支持范围。透明像素先在白底上合成，再按有效画幅、像素宽高比和轨道变换生成显示图。独立审计逐像素核对可见 RGB，完整矩阵另按原有误差阈值核对原生 patch。逐像素核验时保留已有 PNG 的原始尺寸，不缩放到模型网格。测试覆盖整帧与非整帧截取、前导间隙、分片视频和尾帧补齐。非空编辑只支持正播放速率，空编辑不读取源帧。`video_worker.py` 需要 NumPy 和 Pillow 来验证变速视频的参考像素。

视频 worker 回归分别核对探测和解码。即使平台不能解码，参考端也要按所选轨道的格式描述核对尺寸和采样计划。对于 DPX、TIFF、H.263+、PNG 视频、MPEG-1 以及 MOV 和 MP4 内的 MJPEG 4:2:0、4:2:2、4:4:4，`video_decode_support.swift` 在原始资产上直接检查两个呈现时刻。平台可解码时要求 worker 解码计划与探测一致。平台无法解码这些夹具时要求返回 `media_invalid`，不留下 patch 文件。

回滚测试在多个成功分组之后插入平台不能解码的渐进式 JPEG，并验证 MOV、MP4 在两种时间模式下均无残留。另用已有输出文件触发独占创建失败，用子进程文件大小限制触发映射准备失败，核对错误分类、已有内容和清理后的重试。

MJPEG 回归用恒灰基线 JPEG 隔离帧头采样因子。同一色度采样比例下，保持熵编码数据不变，只改亮度和色度的水平、垂直因子。覆盖 4:2:0、4:2:2、4:4:4、4:4:0 和 4:1:1，其中 4:2:2 有两种布局，4:4:4 有三种。另用 Pillow 为 4:2:0、4:2:2、4:4:4 各生成解码像素一致的基线式和渐进式 JPEG。所有组合分别封装到 MOV 和 MP4，解封装后逐字节检查原始 JPEG。平台支持情况由直接解码结果确定，不能只按色度采样比例推断。

可解码的基线式 4:2:2 和 4:4:4 另与 4:2:0 一起做 OCR 像素审计。每段包含按秒排列的 KS1、KS2、KS3。视频 worker 测试独立核对文字、PNG、采样时钟和 BF16 patch，跨 `paired` 和 `auto` 检查重复帧与尾帧补齐。轻微色偏样本固定 Cb 为 128，逐帧将 Cr 设为 127、128、129，仍按相同的文字与像素误差阈值验收。另测三帧间正反向切换采样比例，以及 4:4:4 的水平和 4:2:2 的垂直交替色度。该测试不加载模型，文字识别准确率另行评估。运行真实模型矩阵时，夹具仍沿用 `clip.mp4` 文件名。`ks_server_audit` 根据 `ftyp` 主品牌为 QuickTime 视频设置 `video/quicktime`，MP4 使用 `video/mp4`。

`sample` 和 `interval` 只计算时间槽。`probe` 另按单轨夹具的尺寸及像素宽高比、600 秒时长和 72000 帧上限检查接纳条件。从所选轨道的 `tkhd` 线性变换计算四角的包围尺寸。即使进程正常退出，错误日志中有截断或解码错误也拒绝残缺时钟。单边最多 8192，面积最多 16777216，长短边比最多 64。时间分组后含尾帧补齐的总像素最多 67108864。超出资源上限报 `media_limit`，无效宽高比报 `media_invalid`。

三张图取各文字首次出现的帧。视频按完整源帧序列判分，重复帧也必须读出。逐项列出漏读、额外读出和错序。优先匹配完全一致的项，剩余项中仅大小写不同的配对记入 `case_errors`。整段代码序列只差大小写时标记 `case_only`，仍判识别失败。独立运行 `video_worker.py` 验证 4×4 patch 网格的成对、重叠和仅改变时间戳的输入。

使用 [固定版本](fixtures/qwen4_visual_versions.json) 的官方 BF16 快照、Transformers 5.27.1、PyTorch、torchvision 和 tiktoken。只从本机快照加载已核对哈希的处理器代码。独立视觉塔读取索引内所有分片头，核对视觉张量的唯一归属和完整性，只加载视觉张量。所有参考模式在类型转换前检查视觉张量均为 BF16。下例仅测量视觉阶段，输出误差不具有阈值验收结论。检查输入词元、时间槽、时间戳、网格、三轴位置及偏移。原生三轴值由已校验的网格重建，设备实际输入由图内审计另外检查。

```sh
for f in "$WORK/ocr/ABC" "$WORK/ocr/AABBCC"; do
  python3 "$T/visual_upstream.py" "$BF16" "$f" "$f/vision" --vision-only || exit 1
  python3 "$T/visual_reference.py" "$f/native" --expected "$f/expected.json" \
    --reference "$f/vision" --measure-vision --pins "$T/fixtures/qwen4_visual_versions.json"
done
```

用 `visual_upstream.py BF16 FIXTURE OUT --ocr-case image` 可单独检查官方模型的贪心回答，其他可选项为 `frames`、`video`、`paired`。只生成 `ocr.json`。与原生审计共用字节词表及结束条件，拒绝回答内部的控制词元。识别结果与仅输出代码的要求分开计分，两者都满足才通过。这项诊断不生成数值验收清单。

完整参考使用 `visual_upstream.py BF16 FIXTURE OUT --native NATIVE --limits LIMITS.json`，再运行上述比较器并去掉 `--measure-vision`。先单独贪心生成，再用固定的原生续写历史计算提示末行及后续完整 logits。要求基座权重文件 SHA-256 一致。新参考还保存并比对基座分片字节数，旧参考仍按摘要验收。量化语言模型导出不可代替同权重 BF16 对照。阈值文件按 `image`、`video`、`paired`、`frames` 分组，每组为 `patches`、`features`、`logits` 分别给出 `max_abs` 和 `rmse` 的有限非负数值上限。缺失阈值、非有限值、离散项不一致均拒绝。不得据被测结果反推阈值。
