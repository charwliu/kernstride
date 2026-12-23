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

两种精度共用官方 Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice 快照，保留 config.json、vocab.json、BF16 model.safetensors 和 speech_tokenizer 子目录的配置与 FP32 权重。默认 INT8 首次使用时在内存按 128 个元素一组量化投影权重，BF16 直接映射权重。两者磁盘占用相同。当前不支持预量化 MLX 快照、0.6B 或音色克隆。

使用本机开发证书和匹配的描述文件签署 Probe.app，安装后把快照放入测试应用的 Documents/model。启动时传入 `--batch`，可分别附加 `--bf16` 和 `--long`。测试按顺序执行中文合成、英文首块取消、中文重播并比较 PCM。结果写入 Documents/result.txt。first 为合成到首次回调的时间，load 单列。lag 表示从首块立即播放时后续块的最大供音延迟估计，单位为秒。测试未使用扬声器播放。
