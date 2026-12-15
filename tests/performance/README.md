# 性能与数值测试

先用相同输入核对结果，再计时。记录模型和精度、硬件、构建选项、预热次数、样本数和计时边界。组件耗时与整模型吞吐量分别报告。

| 测试 | 检查重点 |
| --- | --- |
| [ARM16 行投影](ARM16-NATIVE.md) · [Packed 投影](PACKED-NATIVE.md) | 原生算术的适用范围、归约顺序与精确回退 |
| [MXFP8](MXFP8.md) | 解码、投影、BF16 批次与拒绝条件 |
| [SIMD 激活量化](ACTIVATION-SIMD.md) · [工作区预留](ACTIVATION-SIMD-WORKSPACE.md) | 量化次序、空闲工作区和活跃资源 |
| [工作区池](WORKSPACE-POOL-BOUNDS.md) | 复用、容量上限与预算拒绝 |
| [RMS 归一化](RMS-CERTIFIED.md) | 并行区间计算与顺序舍入结果 |

独立组件使用各子目录的 `CMakeLists.txt`。需要外部归档时，参见[工作区配置](../../docs/design.md#外部测试数据)。生成阶段的计时口径见[时间边界与分母](../../docs/design.md#时间边界与分母)。
