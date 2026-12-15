# 单层常驻GDN与延迟状态提交

`MetalMatvec::prepare_gdn`接收已投影的QKV、Z、alpha、beta_logits以及卷积/门控/归一化参数，
在设备上串接门控与指数、四抽头因果卷积、稳定SiLU、Q/K归一化与V分离、Delta递推、
逐头RMSNorm和SiLU(Z)逐项乘法。首版每次处理一个词元；全部张量中间结果保留在GPU，
各组件同步等待并仅回读状态标志。没有CPU门控、卷积、归一化或状态影子。

## 形状与算术

固定头宽128。令Hk为Q/K头数、Hv为值头数，C=(2*Hk+Hv)*128，O=Hv*128。
Hk/Hv均为正，Hv须为Hk整数倍；值头按h%Hk读取Q/K。缓存容量1..4096，元素索引须能以U32表示。

| 输入 | F32元素/布局 |
| --- | --- |
| mixed | C，按Q、K、V排列 |
| z | O |
| alpha / beta_logits / dt_bias / negative_a | 各Hv |
| conv_kernel | [C,4]，最旧抽头到当前 |
| norm_gain | [128]，全部值头按坐标广播 |
| 卷积历史 | [C,3]，最旧到最新 |
| 递推状态 | [Hv,值坐标128,键坐标128] |

GGUF A已经是-exp(A_log)，须严格负有限，不能再次指数化。
门控采用[固定GPU稳定配置](GDN_GATES.md)，递推采用[固定ARM16 FMA树](DELTA.md)，
Q/K采用[GDN的直接式或软件F64分步式](GDN_NORM.md)。不承诺GPU超越函数与CPU
stable/arm_vector逐位兼容。软件F64只使用整数实现，没有原生GPU FP64。

新增`head_rms_norm128`单独支持[tokens,heads,128]与128项广播增益：
先F32平方，以顺序F32或逐次软件F64求和，除128后窄化为F32，再加**原始epsilon**，
求F32平方根和倒数，最后执行`(x*inverse)*gain`两次独立F32乘法。
这与Q/K L2的epsilon/128及末端1/sqrt(128)不同；头RMS允许最小正F32 epsilon。
完整GDN仍须满足Q/K前提：软件F64模式下原始epsilon位1..64缩放为零，提交前拒绝；位65允许。

## 状态协议

```mermaid
flowchart LR
  A[旧GPU历史与递推状态] --> B[prepare_gdn]
  B --> C[pending: 新状态与门控输出]
  C --> D[调用方执行输出投影及后续计算]
  D --> E[commit_gdn 校验身份和位置]
  E --> F[替换状态并推进一个位置]
  C --> G[丢弃 pending 释放新缓冲区]
```

prepare成功也不修改缓存；调用方可先使用`pending.output()`执行输出投影或其他计算，
全部所需操作成功后才提交。commit不执行GPU命令，只校验同一上下文、缓存身份、原位置和容量，
再以不抛出的移动替换新历史/状态。成功后pending.ready()==false，输出仍由pending持有。
丢弃pending会归还新状态预算。已有新词元提交后，旧位置的pending拒绝，缓存不变。

reset先另行分配全零设备状态，成功后替换缓存及身份；预算不足保留原缓存。
身份采用共享寿命的独立token，reset即使回到位置0也拒绝旧pending；移动缓存保留身份。
同位置的跨缓存/跨执行器pending也拒绝。API、句柄和析构须串行使用。
`valid()`与`ready()`只说明句柄状态，不表示执行器健康。

参数/所有权/能力/预算错误不使上下文失效，设备确认非法A域也按既有门控规则健康拒绝。
合法域下数值溢出、命令失败或未知状态隔离整个执行器，禁止提交此前准备的pending、下载或reset；
需重建执行器。prepare失败不发布新状态；这不是对真实驱动故障的物理内存回滚保证。
缓存本身持久预算为4*(3*C+Hv*128*128)字节，与容量无关；输入、pending和prepare临时数组另计。
reset为保留失败原状态需要同时容纳旧、新缓存。逻辑缓冲区预算不等于物理峰值内存限制。
`snapshot_gdn`是显式诊断下载，计算路径不自动调用。

## 完整数据与回归入口

头RMS原生测试有12例，包括1/7/129/4096词元、非对称头、负/零广播增益、次正规、
超大平方和、极大epsilon及两个模式的最小正epsilon；全部输出与既有CPU rms_norm逐位比较。
另验证四类数值故障隔离、所有权/舍入/移动、精确预算/差一字节及旧库拒绝。

缓存原生测试以1/2头、容量2的确定性合成链完整比较CPU结果和每次状态，覆盖prepare丢弃、
提交前实际GPU输出投影、两次提交、过期/重复/跨缓存/跨执行器拒绝、容量边界、reset身份和移动重放。
八个输入各自形状拒绝、非法A后的健康恢复、预算不足的prepare/reset，以及早期门控和末端增益溢出隔离。
输入取SiLU正尾部>=32、alpha=-104、beta_logits=0，门控恰为decay=1、beta=.5，
避免把CPU超越函数差异混入整链位比较。任意门控/SiLU区域的局部数学界见各自组件证据。

独立Python整数审计重建全部输入/方程，复核头RMS的1,590,016个输出；缓存导出六份完整快照，
共9,216个历史值、196,608个递推值、768个输出值及2个下游投影值。它不借用GPU中间结果构造参考。
数据反例含19类头RMS篡改、32类缓存篡改（覆盖全部16个数组末项），源码有9类篡改拒绝。

```sh
env MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 BUILD/ks_metal_head_norm_tests \
  BUILD/matvec.metallib OLD/matvec.metallib NEW_HEAD_CAPTURE
env MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 BUILD/ks_metal_gdn_cache_tests \
  BUILD/matvec.metallib OLD/matvec.metallib NEW_CACHE_CAPTURE
python3 tests/metal/verify_head_norm_payload_v1.py NEW_HEAD_CAPTURE
python3 tests/metal/verify_gdn_cache_payload_v1.py NEW_CACHE_CAPTURE
python3 tests/metal/test_head_norm_sources_v1.py SOURCE_ARCHIVE --profile release
```
