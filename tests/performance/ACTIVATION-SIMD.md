# 显式 Q8 块内 SIMD 量化

新增 `MetalMatvec::enable_activation_simd()` 和 `MetalQwenStateBackend::create_with_simd_activation()`。后者在证书 RMS＋输入投影分组配置上启用块内协作；默认工厂保持。

## 执行与数学合同

新入口 `engine_activation_q8_simd32_ieee_msl400_v1` 使用64线程、两个 SIMD32，各处理一个 Q8_0 或 Q8_K 块。`activation_groups()` 统一独立量化、MoE 图及输入投影组的派发几何：标量每组64块，新模式每组2块。原守卫和检查点顺序保持。

整数极值归约先找最大绝对值，再取最小原索引，保留 Q8_K 首极值符号。尺度、倒数、F32乘法及逐码舍入沿用原精确实现。16项整数和位于[-2048,2032]，并行归约保持原 short 结果；不移动浮点舍入边界。任何输入、尺度或码拒绝仍将整个块清零、原 status OR2，其他块保留独立结果。SIMD device barrier 分别保护初始清零和拒绝清零，尾部缺失块不经过 threadgroup barrier。

仅常驻费用等于工作区预留的空闲健康上下文可显式启用；新 PSO 创建及 SIMD32／64线程能力检查成功后才改变配置，SDK创建错误保留原错误。与前序守卫融合模式双向互斥；缺入口不静默启用候选。公共Qwen健康 reset 保持配置；失败重建传回模式标志。参见[工作区约束](ACTIVATION-SIMD-WORKSPACE.md)。
