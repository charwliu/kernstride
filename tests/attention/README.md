# CPU 因果/GQA 注意力与 KV 状态

接口位于 `include/kernstride/attention.hpp`，实现位于 `src/cpu/attention.cpp`。只使用 C++23 标准库及现有自有基础设施；真实数据测试用 macOS SDK 校验 SHA-256。此子目录可独立构建，本轮不修改主构建入口。

`causal_gqa` 支持连续绝对位置、多查询词元、因果掩码、滑窗掩码和连续分组 GQA；输入为 `[token,head,dim]`。查询头 `h` 读取 KV 头 `h/(query_heads/kv_heads)`。窗口宽度包含当前词元，零表示完整历史。返回 F32 输出，可选导出完整概率矩阵，所有屏蔽位置为零。所有实际 Q/K/V 必须有限，无可见 KV 的查询明确失败。

`AttentionCache` 是单层、不可复制、可移动的 CPU 状态。缓存容量是允许消费的词元总数，滑窗只限制保留的 KV，不隐式扩展容量或移动上下文。状态记录下一位置、逻辑起点、物理起点、有效长度和槽数；提供原始 BF16 或 F32 的逻辑/物理快照。BF16 使用真实 `uint16_t` 存储，新 K/V 在本次计算前完成 round-to-nearest-even；不是用 F32 容器模拟内存大小。有限 F32 舍入成 BF16 无穷会被拒绝。

每步先计算旧历史与本词元的注意力，成功后才写环槽并推进位置；形状、容量、NaN/Inf、舍入和计算失败均不修改本层 KV。此保证只适用于本对象，不是完整多层会话的事务保证。重置会清零当前 CPU 分配和元数据；被移动对象的有状态操作会被拒绝。


## 独立构建

从 **engine 根目录**执行，工具链与格式配置均属于独立引擎仓库：

```sh
muser_attention_sdk="$(xcrun --sdk macosx --show-sdk-path)"
cmake -S tests/attention -B build-attention -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE="$PWD/cmake/llvm23-macos.cmake" \
  -DKS_LLVM_ROOT=/opt/llvm/23.1 \
  -DCMAKE_OSX_SYSROOT="$muser_attention_sdk" \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build-attention
ctest --test-dir build-attention --output-on-failure
```

可选真实输入测试另外传 `-DATTENTION_BASELINES_DIR=/path/to/book/docs/baselines`。该路径的 Qwen 清单引用已持久化的完整数组；测试直接用 C++ 读取并核验每个物理切片哈希，不需要 Python、MLX、llama.cpp 或权重文件。数据缺失或哈希不符时失败，不静默跳过。未设置路径时只注册自包含计算/状态测试和 LLVM 符号绑定测试，不能报告真实输入检查通过。

ASan/UBSan 使用新构建目录及 `-DATTENTION_SANITIZERS=ON -DCMAKE_BUILD_TYPE=Debug`；experimental 链接模式使用新目录及 `-DKS_ENABLE_LIBCXX_EXPERIMENTAL=ON`。模块没有采用 experimental API，因此不据此增加已支持 API 清单。

## 固定128维 SDK F32 配置

`AttentionMath::sdk_f32_128` 已接入 `causal_gqa` 和 `AttentionCache`，仅接受128维、标准 `1.f/sqrt(128.f)` 缩放、从0起的完整历史、最多4096个KV词元、最近偶数舍入；缓存必须为F32。实际QK按除以F32 `sqrt(128)` 的顺序缩放。每个查询独立计算，支持连续GQA分组；不声明批量GEMM调度与逐词元调度逐位相同。旧配置值及结构布局保留。

QK历史数1..3顺序FMA；4..31使用四路FMA累加前124维，最后四项单独乘法、加法。成对输出行相邻归约，最后单个输出行交叉归约；32及以上使用64路归约。PV在历史数32以下顺序FMA，之后使用四路FMA、尾项先进入通道、再交叉归约。softmax复用已验证的SDK四路配置。引擎不链接BLAS或PyTorch。

```sh
cmake -S . -B build-attention-sdk128 -DCMAKE_BUILD_TYPE=Release \
  -DENGINE_ATTENTION_SDK128_REFERENCE_FIXTURE=/path/to/attention.bin
cmake --build build-attention-sdk128
ctest --test-dir build-attention-sdk128 -R attention-sdk128 --output-on-failure
```
