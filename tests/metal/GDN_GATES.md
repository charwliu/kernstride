# GDN常驻门控与衰减指数

`MetalMatvec::gdn_gates`将原始alpha、beta_logits及每头dt_bias、negative_a变换为
独立的`log_decay`、`beta`、`decay`设备向量，形状均为[tokens,heads]。
`MetalGdnGateShape`支持1..4096词元及正头数，元素索引须由U32表示；bias和A按头复用。
GGUF的A已经是`-exp(A_log)`，须有限且严格负，不能再次指数化，正负零均拒绝。

数值身份为`msl400-range-exp-atanh19-gdn-gates-f32-v1`：

1. 先以F32最近偶数加法计算x=alpha+dt_bias。
2. 用既有GPU范围归约指数求e=exp(-abs(x))。
3. 对log1p(e)令t=e/(2+e)，按固定F32系数、Horner/FMA计算
   `2*t*(1+t²/3+...+t^18/19)`；e<=2^-24时直接返回e，保留微小量和次正规。
4. softplus=max(x,0)+log1p(e)，与A单独F32相乘得到有限非正log_decay。
5. beta按稳定sigmoid分支计算；对实际log_decay执行范围归约指数得到decay，直接连接delta_recur128。

全部张量处理留在GPU，只隐式回读4字节状态。输入只读，无CPU门控/指数回退，不使用原生GPU FP64。
此配置不承诺与CPU stable/arm_vector、SDK expf/log1pf逐位相同；原CPU和模型入口保持原行为。

令N=tokens*heads，持久输出12*N字节，调用工作空间再加4字节状态；原有输入另计，
SDK/驱动/线程私有存储不属于逻辑缓冲区预算。要求同上下文、精确形状和主机最近偶数舍入。
参数/能力/预算拒绝保持健康。提交后设备确认A非法时释放未发布输出，返回invalid_argument并保持健康，
优先于同批算术拒绝，与CPU先检查A域的次序一致。合法A域下偏置加法或门控乘积非有限则隔离上下文。
命令/未知状态错误也隔离，不保证真实驱动错误时的物理回滚，不提交模型状态。

## 固定数值验收规则

以下局部界在首次GPU采集前固定，没有根据观测结果放宽。u=2^-23，s=2^-149，x为同一次F32加法结果。
以F64稳定公式计算S=max(x,0)+log1p(exp(-abs(x)))、L=A*S和B=sigmoid(beta_logits)。
令l为实际GPU log_decay，D=exp(l)，必须满足有限/域约束及：

- |l-L| <= 64*u*|L| + 64*s*(|A|+|L|+1)，右侧记为E_L。
- |beta-B| <= 32*u*B + 32*s。
- |decay-D| <= 16*u*D + 16*s*(|l|+1)，右侧记为E_D。
- 整体衰减还必须位于`[exp(min(0,L-E_L))-E_D, exp(min(0,L+E_L))+E_D]`。

A乘微小softplus会放大F32下溢误差，不能省略s*|A|项；这些局部界不作为整模型统一atol/rtol。
独立审计器重建全部输入，以整数F32加法获得相同x，再使用F64稳定公式重算全部结果。
额外要求精确区域：x>=32的log为单次F32 A*x；x<=-104的log为负零；beta_logits=0时beta=.5；
beta_logits>=104/<=-104时beta=1/+0；log为零时decay=1，log<=-104时decay=+0。
精确区域的单比特篡改拒绝；非精确区界内1ULP变化允许，不偷换成CPU逐位要求。

八个案例包含完整有序65,280个有限BF16和63,488个有限F16、131,072行有限F32采样、
129词元/32头、4096词元、bias跨头复用及极端A放大下溢。它们不是全部有限F32域的穷举，
也不是外部框架或真实模型门控参考。采集保留alpha/logits/bias/A/log/beta/decay，共56份小端F32数组。
原生另检查只读、预算差一字节/精确预算、跨上下文/空句柄/移动/舍入、A域健康拒绝、
A域拒绝优先级、两类合法域数值隔离、新上下文恢复及旧库拒绝。

合成2词元、2/4头的设备链实际串接GPU门控与卷积、稳定SiLU、QKV归一化和Delta递推。
链完成后才下载中间量，对实际GPU Q/K/V/decay/beta执行CPU分步递推，完整输出和状态逐位核对。
CPU对照不再次计算exp，因此不将GPU/CPU指数误差混入递推算术验证；这不等于整链CPU模型兼容。

```sh
env MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 BUILD/ks_metal_gdn_gates_tests \
  BUILD/matvec.metallib OLD/matvec.metallib NEW_CAPTURE
python3 tests/metal/verify_gdn_gates_payload_v1.py NEW_CAPTURE
python3 tests/metal/test_gdn_gates_sources_v1.py SOURCE_ARCHIVE --profile release
```

输出广播 RMS、Z 门控和延迟提交由[单层 GDN 测试](GDN_CACHE.md)覆盖。
