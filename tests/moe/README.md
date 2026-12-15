# MoE CPU 算子验证

`engine::moe` 提供归一化 softmax top-k 路由、已计算专家输出的加权求和、独立共享专家 sigmoid 门控。它使用公共 `engine::Result`，仅依赖 C++23 标准库；测试的运行时绑定检查使用 macOS SDK。当前实现分配临时向量，作为 CPU 正确性路径，尚未优化工作区或向量化。

组件自身不执行专家 gate/up/down 矩阵、模型层、tokenizer 或Metal。路由限定最多256专家。通用四参数入口保持精确平局小ID优先；五参数入口增加 `ExpertOrder::llvm23_reference_argsort`，复现固定LLVM23 libc++完整降序 `std::sort`、仅比较概率的ARGSORT顺序。Qwen ARM会话显式选该兼容策略；Tiny仍使用通用规则。初始短参考未出现top-8边界精确平局，后续真实383样本发现选中集合内部完全同分换序，不能把集合相同当作F32聚合逐位相同。

## 复现

从 engine 仓库根目录执行；输出 fixture 必须是新文件。Python 仅是外部测试数据提取工具，不是引擎依赖。提取器读取已经归档的外部参考，核验物理和逻辑 SHA-256，按 GGML `ne`/`nb` 去除 padding，不调用待测代码生成期望值。

```sh
python3 -B tests/moe/extract_reference.py \
  ../docs/baselines/qwen-whole-model-numerics.json /tmp/moe-reference.bin
cmake -S tests/moe -B /tmp/moe-build -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE="$PWD/cmake/llvm23-macos.cmake" \
  -DKS_LLVM_ROOT=/opt/llvm/23.1.5 \
  -DCMAKE_OSX_SYSROOT=/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX27.0.sdk \
  -DCMAKE_BUILD_TYPE=Release \
  -DMOE_REFERENCE_FIXTURE=/tmp/moe-reference.bin
cmake --build /tmp/moe-build
ctest --test-dir /tmp/moe-build --output-on-failure
```

单独的新构建目录加 `-DMOE_SANITIZERS=ON -DCMAKE_BUILD_TYPE=Debug` 可执行 ASan/UBSan；加 `-DKS_ENABLE_LIBCXX_EXPERIMENTAL=ON` 验证 experimental 链接模式兼容性。该模块不使用任何 experimental API，所以此结果不代表 experimental API 清单全部通过。未指定 fixture 时只运行手算单元测试，不能报告真实参考通过。

比较采用按数值规模计算的逐元素 F32 误差界，`eps=2^-23`：softmax `16 eps * p`，选择权重 `36 eps * w`，聚合 `24 eps * sum(abs(w*x))`，路由接聚合 `64 eps * sum(abs(w*x))`，sigmoid `8 eps * sigmoid`，共享输出 `12 eps * abs(y)`。概率和共享项以 `1e-30` 作为下限；这组短参考的相关数值远大于该下限。系数覆盖两个 F32 计算路径的 exp、归一化和最多 8 项乘加误差，分别隔离并串联验证路由误差；没有将整模型顺序/批处理差异用作容差。这些仅是此组件和此配置的误差界，整模型数值验收门槛仍未冻结。

手算用例覆盖精确平局、已知权重、top-1/top-all、极大有限 logits、正负饱和门控、非法维度、尺寸溢出、非法权重、NaN/Inf。真实数据测试要求精确行数、有限值、完整文件和 EOF；缺失数据会失败，不会跳过。

## 冻结 ARM 路由算术

新增 `RoutingMath::arm_vector`，以 F32 做差，四元素组使用与 SiLU 共享的指数近似；组内相邻项按 F32 求和，再以 F64 累加，F64 倒数转 F32 后逐项相乘。选中概率先以 F64 求和再转 F32，随后执行 F32 除法。该配置要求最近偶数舍入；通用 `route` 默认保留旧 `stable`，Qwen 默认选择新配置。

顶层构建启用 `ENGINE_MOE_REFERENCE_FIXTURE` 和 `ENGINE_ROUTER_REFERENCE_FIXTURE`，独立入口对应 `MOE_REFERENCE_FIXTURE` 和 `MOE_ROUTER_REFERENCE_FIXTURE`。边界夹具身份为 `6ee747bb562f2ed2863b06431393a1e24b5b3d293f16979ee8f3a93034b33ac0`（86,140 字节）。两种夹具损坏均会被拒绝。

## 真实383平局回归

`qwen_tie_383.hpp`保存完整真实路由输入/概率位模式、参考ID/权重和一个真实专家聚合坐标。测试分别核对概率位、选中专家 ID、权重与聚合结果，并检查并列时的顺序。

该参考顺序绑定固定libc++实现，不能宣称跨版本平局顺序相同。
