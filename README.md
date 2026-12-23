# KernStride

KernStride 是面向 Apple Silicon 的 C++23 本地推理引擎。可以直接在终端运行模型，启动兼容 OpenAI API 的本地服务，或通过 C++ 和 Swift 在应用中使用同一套推理运行时。

[构建](#构建) · [本地对话](#本地对话) · [图像生成与编辑](#图像生成与编辑) · [语音](#离线语音识别与合成) · [服务与 Codex](#本地推理服务与-codex) · [iPad 语音](packaging/ios/README.md) · [性能实测](#性能实测) · [测试](#测试与验证)

| 任务 | 模型或后端 | 输入与运行方式 |
| --- | --- | --- |
| 文本生成、图像与视频理解 | [Qwen4-35B-A3B](docs/design.md#qwen4-35b-a3b) | oQ4e、AF8 Safetensors 使用 Metal 整图。官方 BF16 Safetensors 和 GGUF 可使用 CPU 或 Metal 投影。视觉输入需要完整视觉塔和处理器配置。 |
| 文生图、多图编辑 | [Qwen-Image 2.1](docs/design.md#qwen-image-21) | 官方 BF16、MLX 4bit 和本地校准的混合精度快照。使用 Metal 推理和 FP32 VAE 解码。 |
| 离线转写、语音合成 | macOS 本机语音 | 使用已安装的识别资源和音色。 |
| 预设音色、声音克隆 | [Qwen3-TTS](docs/design.md#qwen3-tts-预设音色与声音克隆) | 12Hz 1.7B CustomVoice（BF16 或预量化 INT8）和 Base（BF16），输出 24 kHz 单声道音频。 |

## 构建

默认构建面向 arm64 macOS 27.2 及以上版本。需要 CMake 3.30+、Ninja、支持 MSL 4.0 的 Xcode 和 Metal 工具链，以及 Xcode 的 `swiftc`。

- `KS_LLVM_ROOT` 指向 LLVM 23 安装目录，需包含 Clang、libc++、libc++abi 和 libunwind。目录布局见[工具链配置](cmake/llvm23-macos.cmake)。
- 服务前端依赖 Boost.JSON、Boost.Beast 头文件和系统 libcurl。若未自动找到 Boost，可加 `-DKS_BOOST_INCLUDE=/path/to/boost/include`。
- 离线构建时用 `KS_METAL_CPP_ROOT` 指向包含 `Metal/Metal.hpp` 的固定版本 metal-cpp 目录。省略这一行时，CMake 会下载[项目指定的版本](CMakeLists.txt)。

```sh
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DKS_LLVM_ROOT=/path/to/llvm23 \
  -DKS_METAL_CPP_ROOT=/path/to/metal-cpp \
  -DENGINE_ENABLE_METAL_MATVEC=ON -DBUILD_TESTING=ON
cmake --build build
build/kernstride --capabilities
```

最后一条命令无需模型即可查看后端和权重格式。要在其他机器上运行，请参阅[可搬移命令行安装包](docs/design.md#可搬移命令行安装包)。

## 本地对话

`run MODEL` 支持已登记的别名、本机缓存的 Hugging Face 仓库名、快照目录和 GGUF 文件。可以直接开始对话，也可以附上提示词。

```sh
MODEL=Synomancer/Qwen4-35B-A3B-oQ4e-mtp-bf16
build/kernstride run "$MODEL"
build/kernstride run "$MODEL" "你好"
printf '2 + 3' | build/kernstride run "$MODEL" "计算下面的式子"
build/kernstride run "$MODEL" --mtp
```

终端中省略提示词即可逐行对话。输入 `/reset` 开始新对话，输入 `/exit` 或按 Ctrl-D 退出。位置提示词和管道正文用换行连接，合为一次请求。提示词以 `--` 开头时，先给出独立的 `--`。

- 别名和仓库名优先使用正在运行的本机服务。服务未启动时，直接加载登记的路径或本机缓存。鉴权、超时、加载或生成失败会直接报错。
- 指定快照路径、GGUF 文件或执行选项（如 `--backend`、`--capacity`、`--max-tokens`、`--kv-format`、`--mtp`、`--draft-model`）会在当前进程加载模型，服务已启动时也一样。
- 图像和视频输入需要已启动的服务。使用别名或仓库名，按顺序传入 `--text`、`--image` 和 `--video`。

### 从本地 Hugging Face 缓存加载模型

已有本地路径优先。仓库名通过 `$HF_HOME/hub/models--组织名--模型名/refs/main` 定位快照。设置 `HF_HUB_CACHE` 时直接使用该缓存目录。未设置这两个变量时使用 `$XDG_CACHE_HOME/huggingface/hub` 或 `~/.cache/huggingface/hub`。缺少引用或对应快照时返回错误，不联网下载。要固定旧版，可直接传入快照目录。

### 单次生成和解码选项

```sh
build/kernstride bench "$MODEL" --input-mode chat --prompt "你好" \
  --max-tokens 128 --metrics --output reply
```

输出目录须不存在。单次生成默认为原文输入，使用 `--input-mode chat` 应用聊天模板。`--metrics` 记录计时与内存指标，`--trace` 导出执行轨迹。默认使用内置着色器库的 Metal 后端。对支持 CPU 的模型可显式指定 `--backend cpu`。

| 选项 | 适用条件 |
| --- | --- |
| `--kv-format int8` | 量化 Qwen4 Metal 整图默认使用 BF16 KV。INT8 为每个词元的每个 KV 头保存独立的 FP32 缩放因子，GDN 递推状态仍为 FP32。 |
| `--mtp` | 快照须包含 MTP 权重。支持的 Apple9 设备上，Q6／Q8 G64 词表头和兼容的 N-gram 权重可启用 GPU 草稿交接。自适应解码按近期词元缩小草稿词表，主模型始终验证完整词表。 |
| `--draft-model DIR` | 使用本地 BF16 DFlash2 草稿快照，可加 `--verify-rows 4`、`8` 或 `16`。草稿 KV 保持 BF16。 |

`--mtp` 和 `--draft-model` 二选一。量化模型的预填充按最多 2,048 个词元分块。详见[Metal 整图](docs/design.md#qwen4-metal-整图)和[推测解码](docs/design.md#qwen4-dflash2)。

## 图像生成与编辑

```sh
QWEN_IMAGE=Synomancer/Qwen-Image-2.1-KS-Q4
build/kernstride image generate "$QWEN_IMAGE" \
  --prompt "窗台上的橘猫" --width 512 --height 512 --seed 42 --output cat

build/kernstride image edit "$QWEN_IMAGE" \
  --image cat/image.png --image room.png \
  --prompt "把第一张图的橘猫放在第二张图的窗台上" --output edited
```

编辑示例需要另备 `room.png`。可按顺序传入 1–8 张参考图。生成和编辑都使用新输出目录，宽高须为 32 的倍数。默认运行 40 步。更多参数见[图像模型与量化](docs/design.md#qwen-image-21)。

## 离线语音识别与合成

构建时使用 Xcode 的 `swiftc`。运行时让 `ks_speech_worker` 与 `kernstride` 位于同一目录，并在 macOS 安装对应的本地音色和离线识别资源。默认语言为 `zh-CN`。

```sh
build/kernstride speech synthesize --text "你好，欢迎使用语音识别。" --output hello.wav
build/kernstride speech transcribe --input hello.wav --locale zh-CN
build/kernstride speech synthesize --locale en-US --speed 1.1 --text "Good morning."
```

识别逐行返回带微秒时间戳的 JSON 分段及最终文本。合成可用 `--voice` 指定音色，省略 `--output` 时输出包含 Base64 PCM 的 JSON 流。已有文件不会被覆盖。详见[语音接口](docs/design.md#本机语音识别与合成)。

### Qwen3-TTS 预设音色与声音克隆

Metal 构建内置 Qwen3-TTS。C++ 通过 Metal Tensor 执行模型，Swift 负责音频读取、重采样和可选的离线转写。将变量设为实际的模型快照目录，目录中须有 `speech_tokenizer/`。

```sh
cmake --build build --target kernstride ks_inference
build/kernstride speech synthesize --model "$CUSTOM_VOICE" --voice vivian \
  --text "你好，欢迎使用语音识别。" --output reference.wav
build/kernstride speech synthesize --model "$BASE" --reference-audio reference.wav \
  --reference-text "你好，欢迎使用语音识别。" --text "今天的天气很好，我们一起去公园。" \
  --output cloned.wav
```

`CUSTOM_VOICE` 和 `BASE` 分别指向 `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` 与 `Qwen/Qwen3-TTS-12Hz-1.7B-Base` 的 BF16 快照。仅使用有权使用的参考声音。建议提供准确逐字稿。省略逐字稿时优先用指定语言的本机离线转录，无对应识别资源时只提取说话人特征。详情见[模型、接口与验收](docs/design.md#qwen3-tts-预设音色与声音克隆)。

预量化 INT8 CustomVoice 可以直接使用 [iPad 打包工具](packaging/ios/README.md#预量化-int8) 生成的同一个目录。在该目录中保留 `model.int8.safetensors` 作为唯一的主模型权重文件。CLI 通过 `--model` 传入目录，服务通过 `--tts-model` 登记目录。服务模型描述中的 `precision` 为 `int8` 或 `bf16`。

## 本地推理服务与 Codex

### 启动服务

在第一个终端启动服务。默认仅监听 `127.0.0.1:11435`，可以通过 `KERNSTRIDE_HOST` 更改本机端口。若设置了 `KERNSTRIDE_API_KEY`，客户端和服务需使用相同密钥。

```sh
build/kernstride serve
```

在第二个终端运行下列命令。省略提示词可进入交互对话。

```sh
MODEL=Synomancer/Qwen4-35B-A3B-oQ4e-mtp-bf16
build/kernstride run "$MODEL" "你好"
build/kernstride ps --json
```

服务模式下，`run`、`load` 和 `launch codex --model` 首次使用仓库名时会登记本地 Qwen4 快照，默认上下文为 65,536 个词元，最大 131,072，实际容量受内存限制。后续沿用已登记版本。切换到新的 `refs/main` 时先用 `rm` 解除登记，本地缓存文件会保留。

### 模型别名与 Codex

如需自定义别名或上下文容量，可在 Modelfile 中使用仓库名或本地路径。

```sh
cat >Modelfile <<'EOF'
FROM Synomancer/Qwen4-35B-A3B-oQ4e-mtp-bf16
PARAMETER num_ctx 131072
EOF
build/kernstride create qwen4:oq4e -f Modelfile
```

服务运行时，使用别名对话或生成 Codex 配置。

```sh
build/kernstride list
build/kernstride run qwen4:oq4e "你好"
build/kernstride ps
build/kernstride launch codex --model qwen4:oq4e --config
codex --profile kernstride exec "解释这个仓库的用途"
```

安装 Codex CLI 后，去掉 `--config` 可直接启动 Codex。也可用 `build/kernstride launch codex --model qwen4:oq4e -- exec "概括本仓库"` 传入 Codex 子命令。生成的 `kernstride.config.toml` 和模型目录位于 `CODEX_HOME`（默认 `~/.codex`）。

用 `build/kernstride stop qwen4:oq4e` 卸载模型，`rm` 只移除标签。模型登记在 `KERNSTRIDE_HOME`（默认 `~/.kernstride`）。`pull` 读取该目录下的 `sources.json`，按标签查找 `repo`、40 位 `revision` 和 `files`（文件名到 SHA-256 的映射）。下载使用系统 libcurl。

在线启动 Codex 时，KernStride 使用模拟工具结果验证实际调用和结果续写，未通过单调用验证时停止启动。并行、强制、指定函数分别探测。Swift 的 `.toolCalling` 也根据当前模型的探测结果启用。探测不执行宿主工具。对具备视觉能力的模型，服务还会用本地图片探测 Responses。离线生成的目录只声明文本输入。

### HTTP 接口

OpenAI SDK 的基础地址为 `http://127.0.0.1:11435/v1`。支持模型查询、Responses、Chat Completions、SSE 与函数调用。以下示例沿用上面登记的别名，假设未启用鉴权。启用后需添加 `-H "Authorization: Bearer $KERNSTRIDE_API_KEY"`。

```sh
curl -fsS http://127.0.0.1:11435/v1/responses \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4:oq4e","input":"用一句话解释什么是 KV 缓存。","max_output_tokens":128}'
```

Responses 使用 `reasoning.effort`，Chat Completions 使用 `reasoning_effort`，可选 `none` 或 `medium`。推理段仅报告词元数。客户端负责执行工具，并在下一次请求带回完整历史。接口范围见[服务契约](docs/design.md#本地-server-模式)。

### 解码与缓存

默认逐词解码。贪心请求可用 `serve --dflash2` 或 `serve --mtp` 启用推测解码，前者需要模型目录下的 `dflash2/`，后者需要内置 MTP 权重。非零温度使用逐词采样。

常驻文本服务支持 `kernstride serve --kv-format int8`，默认 BF16。INT8 需要量化 Metal 整图，与 BF16 使用独立的前缀缓存。通过 `kernstride ps --json` 查看 `kv_format`。

RAM 快照默认 512 MiB，SSD 默认关闭。持久快照含未加密的 token 历史，默认按服务启动目录隔离，可用 `--cache-scope` 指定作用域。运行 `kernstride clear-cache` 清空本服务的所有作用域快照。详见[服务契约](docs/design.md#本地-server-模式)。

### 并发与内存预算

`kernstride serve --sessions 2 --memory-mib 98304` 最多使用两个独立 worker，合计接纳预算为 96 GiB。默认会话数为 2，可选 1–8。省略内存参数时使用物理内存的 75%。冷启动按模型与上下文估算，运行时按 Metal 分配量和主机侧预留计算，共享 RAM 池只计一次。第二个会话首次使用时也要装载模型。只需单会话时可指定 `--sessions 1`。用 `kernstride ps --json` 查看排队数、预算、各槽位的模型身份、阶段、代际和已提交位置。

携带相同 `X-KernStride-Session` 头的同模型请求串行取得写许可。客户端仍须发送完整历史。同一服务的 worker 共享语言 RAM 快照，视觉特征 RAM 仍按 worker 独立，SSD 缓存在相同身份和作用域内复用。注册时 `create` 会读取完整模型并固定文件摘要。旧标签缺少清单或模型文件有意更新时，核对来源后重新执行 `create`。

`serve --device-memory-mib 65536` 可将所有 worker 的 Metal 分配合计限制在 64 GiB。`ps --json` 分别列出设备分配与总预留。使用 BF16 KV 时，`serve --dflash2 --capture-verification ./captures --capture-round 3` 可在每次贪心请求的第三轮验证导出比较样本，也可换用 `--mtp`。目录仅限本人访问，样本包含未加密的输入词元和模型状态，请按需开启并及时删除。

`ks_compare REFERENCE.json ACTUAL.json` 比较两份已捕获的固定样本。只有所有必检项都通过才返回 0。检查点格式见[固定比较样本前端](docs/design.md#固定比较样本前端)。

服务可用 `--warmup` 预热前缀、解码和验证图，`--warmup-all` 还会预编译语言 worker 的全部 Metal 入口。`--compile-memory-mib 256` 按峰值 RSS 增量调整编译并行度。`--overlap` 让 CPU 提前准备下一批多模态输入。`--dispatch-log DIR` 在私有目录保存 Metal 选核记录。以上选项默认关闭。

### 按需加载专家权重

内存受限时，Qwen4 oQ4e 可用 `serve --expert-cache-mib 432`，8bit 可用 `serve --expert-cache-mib 816`。同一服务的语言 worker 共享专家池，按单个专家分配，上述预算分别容纳 256 个专家。槽位跨层按 LRU 复用。少于 256 槽时会限制预填充块宽，做逐位对照时用 `--prefill-rows` 让全驻留使用相同块宽。加 `--overlap` 可在读取缺失权重时运行命中专家和共享专家。按需读取会增加 I/O 和同步开销。默认全驻留。

`--expert-pipeline` 让下一批专家读取与当前批重排并行。可选的预排文件需要私有目录，oQ4e 约占 17 GiB，8bit 约占 32 GiB。以下命令可提前生成，服务也能在首次请求时按需补齐。原模型仍须保留。

```sh
build/kernstride pack-experts Synomancer/Qwen4-35B-A3B-oQ4e-mtp-bf16 --output "$HOME/.kernstride/expert-packs"
build/kernstride serve --expert-cache-mib 864 --overlap --expert-pipeline \
  --expert-pack-dir "$HOME/.kernstride/expert-packs"
```

### 语音和图像接口

以下选项可以单独开启。若已有服务占用默认端口，先停止该服务，再按需添加启动参数。`QWEN3_TTS` 和 `QWEN_IMAGE` 分别指定本地语音和图像模型快照。可重复传入 `--tts-model clone=PATH` 或 `--image-model ID=PATH` 登记其他快照，用 `kernstride load ID` 和 `kernstride stop ID` 管理。用 `GET /v1/models` 查询启用的模型，默认图像返回 Base64 PNG，合成返回 WAV。传 `stream=true` 可接收 SSE 识别分段、PCM 音频或出图进度。启用鉴权时给每个请求添加 Bearer 凭据。

```sh
build/kernstride serve --speech --tts-model "$QWEN3_TTS" --image-model "$QWEN_IMAGE"
# 在另一终端调用
api=http://127.0.0.1:11435/v1
curl -fsS "$api/audio/speech" -H 'Content-Type: application/json' \
  -d '{"model":"apple-speech","input":"你好，欢迎使用本地语音。"}' -o hello.wav
curl -fsS "$api/audio/transcriptions" -F model=apple-speech -F file=@hello.wav
curl -fsS "$api/images/generations" -H 'Content-Type: application/json' \
  -d '{"model":"qwen-image-2.1","prompt":"一艘蓝色帆船","size":"1024x1024","steps":20}'
```

### Qwen4 图像与视频

使用带完整 BF16 视觉塔和两份处理器配置的模型目录。服务端启用原生视频后，在另一个终端运行客户端。单图、多图和视频段按参数顺序处理。

```sh
build/kernstride serve --video --dflash2 --cache-ssd-mib 4096
# 在另一终端调用
build/kernstride run qwen4:oq4e --image a.png --text "和" --image b.jpg --text "有什么不同？"
build/kernstride run qwen4:oq4e --video clip.mp4 --text "按时间描述画面"
# 紧随视频指定微秒区间，含起点、不含终点。
build/kernstride run qwen4:oq4e --video clip.mp4 --video-range-us 1000000 3000000 --text "这两秒发生了什么？"
build/kernstride launch codex --model qwen4:oq4e -- exec --image a.png "读出图中文字"
```

Responses 用 `input_image.image_url`，Chat 用 `image_url.url`，只接受 PNG、JPEG、WebP 的内联 Base64 data URL。原生 MP4 和 MOV 走 `POST /kernstride/v1/responses` 的 `input_video.video_data`，可附带整数微秒区间 `[start_us,end_us)`。服务按时间采样至多 16 帧。原生视频的 `temporal_mode` 默认 `auto`，对短小、低帧率片段可采用重叠时间组，保留中间帧细节。重叠分组超出预算时，服务先尝试标准配对，再决定是否拒绝请求。指定 `paired` 使用上游非重叠双帧分组，奇数末帧复制。最多 16 个媒体项、4096 个视觉词元。Codex 只声明图像和文本输入。

启用 SSD 缓存后，`--cache-global-mib` 限制缓存总占用（默认 32768 MiB），`--cache-write-mib` 限制每个请求累计写入的字节数（默认 8192 MiB）。语言快照和视觉特征共用写入预算，包含文件头和失败前已写入的数据。设为 0 可停止写入新条目，仍可读取已有缓存。

视觉特征缓存独立设置 `--feature-ram-mib` 和 `--feature-ssd-mib`，默认 128 和 1024 MiB。启用 SSD 前缀缓存后才写入磁盘，媒体特征也未加密。只在相同模型和执行配置下比较缓存恢复的逐位一致性。跨解码模式的逐位一致性尚未全面验证。小字图片可能误读，标准配对模式在相邻画面文字不同的视频上可能漏读第二个时间槽。

```sh
cmake --build build --target ks_server_audit
build/ks_server_audit build/kernstride /path/to/model dflash2 a.png b.png clip.mp4 8
```

验收程序需要两张不同的等尺寸文字图片和一段含三组文字的视频。它在独立临时目录启动服务，重启后分别检查 SSD 语言快照和视觉特征，逐行比对完整 FP32 logits 的哈希，并检查损坏回退和清空。最后一个参数可用 `4`、`8` 或 `16` 选择 DFlash2 验证宽度。

## 本机 C++ 与 Swift

C++ 和 Swift 使用结构化 `ChatRequest` 提交有序消息、媒体和工具。打开量化文本模型时，C++ 可传入 `KVFormat::int8`，Swift 可指定 `kv: .int8`。

`ks_inference` 共用 Server 的模型检查、会话接纳和缓存，直接启动本机 worker，无需运行 HTTP 服务。C++ 使用 [inference.hpp](include/kernstride/inference.hpp)。Swift 使用 [Inference.swift](swift/Inference.swift) 与 [Image.swift](swift/Image.swift) 拉取对话和图像事件，或在 macOS 27.2 上接入 [Foundation Models](swift/LanguageModel.swift)。同一宿主进程使用同一 worker 可执行文件与解码模式。

```sh
cmake --build build --target ks_inference ks_inference_audit
build/ks_inference_audit
swiftc -whole-module-optimization -swift-version 6 -target arm64-apple-macos27.2 -I swift \
  swift/Inference.swift swift/Image.swift swift/ToolLedger.swift swift/LanguageModel.swift \
  tests/generation/inference.swift -Lbuild -lks_inference \
  -Xlinker -rpath -Xlinker "$PWD/build" -o build/swiftaudit
build/swiftaudit
```

图像模型使用 `Model::open(executable, checkpoint)`，上下文取 0。C++ 传入 `ImageGenerationRequest` 或 `ImageEditingRequest`，Swift 传入 `.generate(request)` 或 `.edit(request)`。图像任务省略会话 ID，按顺序拉取 `image.progress` 和 `image.completed`。同一模型句柄可复用已打开的权重和 DiT 计划。可参考 [C++ 混合任务验收](tests/generation/multimodal.cpp) 与 [Swift 图像示例](tests/generation/image21.swift)。

上面的命令不需要模型权重。使用本地 Qwen4 快照时，以下命令分别验证 C++ 流式生成和 Swift 工具回填。接口细节见[运行时与工具边界](docs/design.md#swift-接入设计)。

```sh
build/ks_inference_audit build/kernstride "$MODEL" native
build/swiftaudit build/kernstride "$MODEL" native
```

## 性能实测

Apple M4 Max（40 核 GPU、128 GiB 统一内存），macOS 27.3，LLVM 23.1.8，Release 构建。

### Qwen4-35B-A3B 文本生成

#### MTP 解码性能

在 [1,024 词元提示](tests/assets/emerson/1024.txt)上，MTP 解码速度达到 **121.5 词元/秒（oQ4e）** 和 **109.2 词元/秒（8bit）**。在 [2,052 词元提示](tests/assets/emerson/2052.txt)上，两种权重分别达到 **119.5** 和 **104.2 词元/秒**。

| 权重 | 提示词元数 | 优化前 `866bbc67`（词元/秒） | 优化后 `8d78dfbd`（词元/秒） | 提升 | 优化后解码耗时（ms） |
| --- | ---: | ---: | ---: | ---: | ---: |
| oQ4e | 1,024 | 113.3 | 121.5 | 7.2% | 1,045.4 |
| oQ4e | 2,052 | 112.1 | 119.5 | 6.6% | 1,062.6 |
| 8bit | 1,024 | 103.7 | 109.2 | 5.3% | 1,162.8 |
| 8bit | 2,052 | 99.1 | 104.2 | 5.1% | 1,218.4 |

三行验证时复用列权重，并将 Q8 专家计算串联调度后，四组测试的解码速度提升了 5.1%–7.2%。每组接受的草稿词元数保持不变。

两版均使用 Metal 整图、BF16 KV 和 4,096 词元的上下文容量。按优化前、优化后、优化后、优化前的顺序运行，每次加载模型后交替测试两种提示长度，各预热一次、计时三次。表中取每版每种提示的六次中位数，提升幅度按未舍入的速度计算。每次贪心生成 128 个词元，仅计首词之后 127 个词元的解码时间。

四组测试中，优化前后的输出词元 ID 均一致。另用[数值审计](tests/generation/README.md#mtp-与逐词解码)逐行比较 MTP 和同权重逐词解码的结果，四组的 128 行完整 FP32 logits 均逐位一致。

#### 逐词与 DFlash2 解码性能

以下数据来自独立进程测试，不能直接用于计算上表 MTP 的加速比。DFlash2 相对逐词模式的解码速度提升约 **36%（oQ4e）** 和 **26%（8bit）**。

使用[英译中提示](tests/assets/emerson/1024.txt)，输入 1,024 个词元，贪心生成 128 个词元。Metal 整图使用 BF16 KV，上下文容量为 4,096。每种配置预跑一次后测三轮，每次启动独立进程，未控制系统文件缓存。表中为三轮中位数，括号内为解码速度的最小值和最大值。

| 权重 | 解码方式 | 至首词（ms） | 预填充（词元/秒） | 解码（词元/秒） | 生成总耗时（秒） | 与同权重逐词输出对比 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| oQ4e | 逐词 | 549.5 | 1,864 | 80.9（80.4–81.6） | 2.117 | 基线 |
| oQ4e | DFlash2（8 行） | 561.7 | 1,823 | 110.2（107.9–111.5） | 1.714 | 三轮均一致 |
| 8bit | 逐词 | 558.2 | 1,834 | 74.7（73.3–74.8） | 2.257 | 基线 |
| 8bit | DFlash2（8 行） | 577.9 | 1,772 | 94.3（82.0–97.3） | 1.925 | 三轮均一致 |

首词时间从开始消费提示算起。首词计入预填充，解码速度按剩余 127 个词元计算。计时均不含加载模型和分词。三轮均比较输出词元 ID，测速时未读回完整 logits。推测解码的收益会随提示和候选接受率变化。

<details>
<summary>复现逐词与 DFlash2 独立进程测试</summary>

使用 `Synomancer/Qwen4-35B-A3B-oQ4e-mtp-bf16`（`4fa35060`）和 `Synomancer/Qwen4-35B-A3B-8bit-mtp-bf16`（`8937a164`）。将 `MODEL` 设为对应的本地快照目录。提示文件已含聊天模板，下面演示一轮正序测试，先取出用户消息，再由 CLI 套用一次模板。预跑用正序，正式测试依次用反序、正序、反序。

```sh
prompt=$(sed '1d; /<|im_end|>$/s/<|im_end|>$//; /<|im_start|>assistant/,$d' tests/assets/emerson/1024.txt)
out=$(mktemp -d)
(
  for mode in native dflash2; do
    case "$mode" in
      native)  set -- ;;
      dflash2) set -- --draft-model "$MODEL/dflash2" --verify-rows 8 ;;
    esac
    build/kernstride bench "$MODEL" --input-mode chat --prompt "$prompt" --capacity 4096 \
      --kv-format bf16 --max-tokens 128 --metrics --output "$out/$mode" "$@"
  done
)
```

核对各目录 `manifest.json` 的 `prompt_ids` 与 [1024.ids](tests/assets/emerson/1024.ids)，再比较 `selected_ids`。计时取自 `performance` 中的 `prefill_until_first_selection_ns`、`decode_wall_ns` 和 `generation_wall_ns`。详见[计时边界](docs/design.md#时间边界与分母)。

</details>

### Qwen-Image 2.1 文生图

使用 `Synomancer/Qwen-Image-2.1-KS-BF16-MMA`（`5ea60677`）生成一张 **512×512** 图像，40 步全程耗时 **75.46 秒**。这是一次独立进程的实测，包含模型加载、条件准备、去噪、解码和 PNG 写入。文件缓存状态未控制。

| 模型加载 | 条件准备 | DiT 去噪合计 | 第 1 步 | 第 2–40 步中位数 | VAE 解码 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 19.79 秒 | 2.34 秒 | 52.43 秒 | 1.16 秒 | 1.35 秒 | 0.69 秒 |

单步时间已包含在去噪合计中。全程耗时取 `time` 的 `real`，各阶段取输出目录下 `manifest.json` 的 `seconds` 和 `step_seconds`。

```sh
/usr/bin/time -p build/kernstride image generate Synomancer/Qwen-Image-2.1-KS-BF16-MMA \
  --prompt "A single bright red apple on a white table, studio photograph." \
  --width 512 --height 512 --steps 40 --seed 42 --guidance 1 --output apple-512
```

<details>
<summary>DiT 注意力 GPU 耗时</summary>

固定 32 个头、每头 128 维和 21 个前缀词元。两条路径各运行 5 次，取 Metal 命令缓冲区的 GPU 耗时中位数。优化路径包含 KV 重排，三组输出均与基线逐位一致。加速比仅适用于该算子。

| 图像词元 | 有序长序列基线 | 优化路径 | 加速比 |
| ---: | ---: | ---: | ---: |
| 256 | 0.821 ms | 0.324 ms | 2.54× |
| 1,024 | 12.597 ms | 3.792 ms | 3.32× |
| 4,096 | 245.726 ms | 78.541 ms | 3.13× |

```sh
cmake --build build --target ks_image_tensor_tests
build/ks_image_tensor_tests --ordered-dit
```

</details>

## 测试与验证

以下命令无需模型权重，覆盖生成控制、服务协议和本机推理接口。

```sh
cmake --build build --target ks_generation_selected_tests ks_server_protocol ks_inference_audit
ctest --test-dir build --output-on-failure --no-tests=error \
  -R '^(generation-selected-unit|server-protocol-unit|inference-api-unit)$'
```

[测试指南](tests/README.md)列出了全量 CTest 所需的额外构建目标、Metal 数值检查和外部输入。模型级验证见 [Qwen4 生成测试](tests/generation/README.md)、[oMLX 对照方法](docs/design.md#qwen4-oq4e-兼容性基准)与[多模态验收](docs/design.md#多模态验收)。生成的报告可存入 `artifacts/`。
