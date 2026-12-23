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

## 预量化 INT8

在 Mac 上用安装了 NumPy 的 Python 3 将官方 Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice 快照转到一个新目录。源目录保持不变。

```sh
python3 packaging/ios/pack_tts.py /path/to/official-snapshot /path/to/CustomVoice-INT8
```

将整个 CustomVoice-INT8 目录传到 iPad。目录包含 model.int8.safetensors、config.json、vocab.json 和 speech_tokenizer。投影权重按每 128 个元素对称量化，用 U8 保存有符号字节，每组一个 FP32 缩放因子。嵌入和偏置保留 BF16，语音解码器保留 FP32。Metal 直接映射权重和缩放因子。无需复制原始主模型。此格式与 MLX 预量化快照不兼容。

BF16 模式使用原快照中的 model.safetensors。要在同一目录测试两种模式，可额外放入此文件。仅使用 C 接口时，如果目录缺少 INT8 文件，KS_TTS_INT8 仍兼容原有的 BF16 运行时量化。

使用本机开发证书和匹配的描述文件签署 Probe.app，安装后把快照放入测试应用的 Documents/model。启动时传入 `--batch`，可分别附加 `--bf16` 和 `--long`。测试按顺序执行中文合成、英文首块取消、中文重播并比较 PCM。结果写入 Documents/result.txt。first 为合成到首次回调的时间，load 单列。lag 表示从首块立即播放时后续块的最大供音延迟估计，单位为秒。测试未使用扬声器播放。
