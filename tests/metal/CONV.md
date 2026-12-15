# 四抽头常驻因果卷积

`MetalMatvec::causal_conv4`实现固定四抽头、单序列、每次1..4096词元的GPU卷积。
身份为`msl400-conv4-separate-f32-v1`，参数使用同一上下文的三个常驻F32向量：

| 数组 | 布局 | 顺序 |
|---|---|---|
| input | `[tokens,channels]` | 词元优先 |
| kernel | `[channels,4]` | 每通道最旧抽头到当前抽头 |
| initial | `[channels,3]` | 每通道最旧到最新的历史 |
| 返回raw | `[tokens,channels]` | 不含激活 |
| 返回history | `[channels,3]` | 独立的新历史 |

每个通道从正零开始，按四个抽头依序进行F32乘法、F32加法，各自最近偶数舍入；
不融合FMA。整数IEEE F32运算保留次正规和符号零，不使用GPU FP64。
一次调用处理全部词元，每步仅更新线程私有历史；初始历史只读，结果历史在GPU独立分配。
调用方成功后决定提交，并可直接将设备历史传给下一批次，无CPU历史影子。
API只隐式回读4字节状态码；`raw`可直接串接已有`MetalMatvec::silu_stable`。

令`N=tokens*channels`、`H=3*channels`，持久输出预算为`4*(N+H)`字节，
调用工作空间再加4字节状态码。输入已计入原常驻预算；SDK/驱动/线程私有存储不计入逻辑缓冲区预算。
所有输入元素数及4*channels须能由U32表示，且须同上下文、形状精确、主机最近偶数舍入。
形状/所有权/能力/预算拒绝保持健康；提交后的非有限乘积/累加和或设备失败隔离上下文，
释放未发布输出。新建执行器可恢复，旧离线库显式报告缺少能力，不自动回退CPU。
不承诺真实驱动故障的物理回滚或异步安全。

原生测试包含手工通道/历史布局、可区分FMA的相消样本、符号零、最小正负F32次正规、
有限最大值的相消、非整组通道、129*8192和4096*3完整执行。
短批次逐词元传递GPU历史，4096长批次按可变块续接；只下载输出和最终历史作核验。
另检查输入保持不变、精确预算/差一字节、跨上下文、空句柄、舍入、移动、旧库拒绝、
乘法/加法溢出隔离及新上下文恢复。

独立数据审计器重新生成全部确定性输入，使用Python任意精度整数实现IEEE F32乘法/加法与最近偶数舍入，
逐位核对每个卷积输出和全部最终历史；14个固定IEEE边界案例检查其半途舍入、符号零、次正规及溢出。
SiLU按既定F64误差界检查，不声称与Qwen的CPU arm_vector激活逐位相同。
采集保留真实GPU下载的raw/history/SiLU和三个只读输入，共十个案例、60份小端F32数组及严格清单。

从仓库根目录运行：

```sh
env MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 BUILD/ks_metal_conv_tests \
  BUILD/matvec.metallib OLD/matvec.metallib NEW_CAPTURE
python3 tests/metal/verify_conv_payload_v1.py NEW_CAPTURE
python3 tests/metal/test_conv_sources_v1.py SOURCE_ARCHIVE --profile release
```
