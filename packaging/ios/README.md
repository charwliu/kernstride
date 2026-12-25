# iPad 进程内 Qwen3-TTS

使用 Xcode 的 iphoneos SDK、Metal 4 工具链和 arm64 iPadOS 27 真机。先按主 README 配置 macOS CMake 构建以准备 metal-cpp。默认从 `cmake-build-release/dependencies/metal-cpp-nil-safe` 读取头文件，可用 `KS_METAL_CPP_ROOT` 指定已准备好的目录。

在仓库根目录运行以下命令。产物默认写入 `build-ipad`，可用 `KS_IOS_BUILD` 指定绝对路径。

```sh
bash packaging/ios/build.sh
bash packaging/ios/probe.sh
xcrun clang++ -std=c++23 -O2 -Wall -Wextra -Werror tests/ios/packing.cpp -o build-ipad/packing
build-ipad/packing
```

Swift 客户端将 `packaging/ios` 加到模块搜索路径，链接 `libKernStrideTTS.a`、libc++、Metal 和 Foundation，并用链接器参数 `-sectcreate __TEXT __muser_metal <tts.metallib 的绝对路径>` 嵌入同一次构建的着色器。参见 probe.sh 和 [C 接口](../../include/kernstride/tts.h)。同一会话串行合成，允许其他线程取消，等待合成返回后再关闭。回调返回前复制需要保留的单声道 24 kHz Float32 音频。

连续朗读调用 `ks_tts_speak_paragraph`，从 1 开始递增段落编号。每次最多传入 8192 个 UTF-8 字节，
回调包含段落编号及该段内从零开始的 PCM 帧位置。相邻段落使用同一音色和语言时复用 Talker 缓存。
合成时保留完整的上下文，在注意力中降低旧段的权重，避免之前的文字或结束标记干扰当前段。
跨段缓存预算为 4096 个位置。iPad Talker 将旋转后的 K 和 V 存为 FP16，注意力点积和归约仍使用 FP32。
按预算分配时，28 层 KV 共占 448 MiB。KernStride 为下一段预留空间，预算不足时在段落边界重置。
请求结束后可调用 `ks_tts_get_context_info` 读取当前位置、预算和本次重置次数。停止朗读后，在合成线程调用
`ks_tts_reset_context` 可释放上下文并保留已加载的模型。

构建 `bash packaging/ios/probe.sh tests/ios/ParagraphProbe.swift`，将
`tests/generation/speech_paragraphs_zh.txt` 放入 Probe.app 后签名安装。
传入 `--batch --rollover` 来逐段合成并观察三次自然重置，核对重置后仍能复用上下文。
段落编号、缓存位置、合成耗时、供音延迟以及采样得到的 Metal 和进程内存峰值
记录在 `Documents/paragraph-rollover/progress.jsonl`，
同目录包含逐段音频。省略 `--rollover` 时运行短段编号、PCM 和复位回归。
Mac 用同一文本运行 `tests/generation/speech_paragraphs.py` 的 `--rollover` 模式。

## BF16 多行预填充

iPad 进程内的 Talker BF16 投影在输入达到 32 行时，每个 SIMD group 为同一输出通道计算四行，复用 BF16 权重读取。每行保持原有 FP32 累加和 SIMD 归约顺序。最后一组不足四行时，仅写回有效行。

在 iPad Pro 13 英寸（M5）的独立测试版上，使用同一份 Qwen3-TTS 1.7B Base BF16、24.35 秒中文参考音频和完整逐字稿，将《禁闭岛》三段版 EPUB 以 1× 从头播完。段间隔取自播放器变速节点输出的 24 kHz PCM，以连续三个 10 毫秒窗口的 RMS 达到 0.0032（满幅为 1）定位收声和起声。英文段第一次 Talker 前向从 6.77 秒降到 1.72 秒，从进入本地推理到首个 PCM 回调的时间从 7.34 秒降到 2.30 秒。

| 段间 | 优化前 | 优化后 |
| --- | ---: | ---: |
| 中文 → 英文 | 5.48 秒 | 0.98 秒 |
| 英文 → 新增中文 | 4.64 秒 | 0.33 秒 |

逐段使用 `cmp` 对照合成回调输出的单声道 Float32 PCM，三段均逐字节一致。中文、英文和新增中文分别为 468,480、629,760 和 873,600 帧。两轮播放的段内缓冲耗尽均为 0 次。

## 预量化 INT8

在 Mac 上用安装了 NumPy 的 Python 3 将官方 Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice 快照转到一个新目录。源目录保持不变。

```sh
python3 packaging/ios/pack_tts.py /path/to/official-snapshot /path/to/CustomVoice-INT8
```

将整个 CustomVoice-INT8 目录传到 iPad。目录包含 model.int8.safetensors、config.json、vocab.json 和 speech_tokenizer。投影权重按每 128 个元素对称量化，用 U8 保存有符号字节，每组一个 FP32 缩放因子。嵌入和偏置保留 BF16，语音解码器保留 FP32。Metal 直接映射权重和缩放因子。无需复制原始主模型。此格式与 MLX 预量化快照不兼容。

BF16 模式使用原快照中的 model.safetensors。要在同一目录测试两种模式，可额外放入此文件。仅使用 C 接口时，如果目录缺少 INT8 文件，KS_TTS_INT8 仍兼容原有的 BF16 运行时量化。

使用本机开发证书和匹配的描述文件签署 Probe.app，安装后把快照放入测试应用的 Documents/model。启动时传入 `--batch`，可分别附加 `--bf16` 和 `--long`。测试按顺序执行中文合成、英文首块取消、中文重播并比较 PCM。结果写入 Documents/result.txt。first 为合成到首次回调的时间，load 单列。lag 表示从首块立即播放时后续块的最大供音延迟估计，单位为秒。测试未使用扬声器播放。
