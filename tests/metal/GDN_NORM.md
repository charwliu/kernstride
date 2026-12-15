# GDN逐头Q/K归一化与QKV分离

`MetalMatvec::gdn_qkv_norm128`接受只读常驻混合向量，返回三个独立设备向量。
`MetalDeltaShape`沿用递推的1..4096词元、正Q/K头数及V头为Q/K头整数倍的约束。
每头固定128维；每词元依次存放全部Q头、全部K头、全部V头。

| 数据 | 形状 | 运算 |
|---|---|---|
| mixed | `[tokens,2*key_heads+value_heads,128]` | 只读混合输入 |
| query | `[tokens,key_heads,128]` | 逐头归一化 |
| key | 同query | 逐头归一化 |
| value | `[tokens,value_heads,128]` | 原始位复制 |

调用方显式选择`cpu::RmsReduction::f32`或`f64_sum`，两者身份和计算顺序分别固定：

- `msl400-gdn-qkv-norm128-sequential-f32-v1`：逐项F32平方，顺序F32相加，
  加原始epsilon，F32开方/倒数后乘输入。
- `msl400-gdn-qkv-norm128-software-f64-rms-f32-v1`：先逐项F32平方，顺序软件F64求和，
  在F64中除128后窄化到F32，加单独F32舍入的epsilon/128，再F32开方/倒数；
  先乘输入，再乘F32的1/sqrt(128)（`0x3db504f3`），保留两次乘法舍入。

软件F64使用`ulong`整数表示和运算，不使用原生GPU FP64。平方和可超过F32范围，
只要每个F32平方、最终F32均值和后续运算有限，F64配置仍可成功，不能先将和窄化再除128。
输入epsilon必须正有限；F64配置另要求epsilon/128仍为正，与CPU RMS前提一致。最近偶数下原始正位模式1..64缩放为零，提交前拒绝且上下文保持健康，位模式65允许。
V不归一化，保留符号零、次正规及全部有限原始位。输入只读；运行不执行CPU归一化或隐式张量下载。

令N=tokens*(2*key_heads+value_heads)*128，持久输出共4*N字节，工作空间再加4字节状态。
已持有输入计入原常驻预算，SDK/驱动/线程私有存储另计；所有元素偏移须由U32表示。
要求同上下文、精确形状、最近偶数舍入。参数/能力/预算拒绝保持健康；提交后算术或设备错误隔离上下文，
释放未发布输出。旧库能力为false、数值身份为空，不自动CPU回退，不提交模型状态或承诺物理驱动回滚。

十二个合成案例覆盖1/7/129词元的两种归约、Qwen16/32头形状、3/6头非二次幂布局、
4096词元的小头数分块、Q/K符号零与次正规、V最大有限值逐位保持，以及F32和溢出但F64均值有限的样本；另含F32 epsilon最小正值和F64缩放epsilon位65的有效边界。
全部Q/K/V与既有CPU实现逐位比较，批次/逐词元/分块结果相同，输入不变；另验证精确预算/差一字节、
空句柄/跨上下文/移动/非法epsilon及归约/舍入、四类提交后数值隔离、新上下文恢复与旧库拒绝。

独立审计器重新生成所有输入，以整数实现F32乘法/加法/除法/开方，
用逐项53位最近偶数舍入表示正F64平方和，不使用主机浮点开方或除法来生成预期结果。
17个固定IEEE位案例检验开方、除法和53位半途舍入；19类文件/元数据反例及7类来源反例检查拒绝行为。
采集保留十二例的input/query/key/value，共48份小端F32原始数组及严格清单。

组件串接测试先在GPU执行卷积、稳定SiLU、QKV分离/归一化和Delta递推，
链完成后才下载中间量及结果作同输入对照；Q/K/V及递推输出和状态逐位相同。
衰减与beta仍由测试预备，样本为2词元、2/4头，不能视为真实Qwen整模型或完整门控链验收。

从仓库根目录运行：

```sh
env MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 BUILD/ks_metal_gdn_norm_tests \
  BUILD/matvec.metallib OLD/matvec.metallib NEW_CAPTURE
python3 tests/metal/verify_gdn_norm_payload_v1.py NEW_CAPTURE
python3 tests/metal/test_gdn_norm_sources_v1.py SOURCE_ARCHIVE --profile release
```
