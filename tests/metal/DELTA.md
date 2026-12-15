# 常驻128维GDN状态递推

`MetalMatvec::delta_recur128`新增固定128维、单序列的GPU状态递推，身份为
`msl400-decay-input-fma16-delta128-f32-v1`。Qwen的16个Q/K头、32个V头按
`value_head % key_heads`复用Q/K；状态布局为`[value_head,value_coordinate,key_coordinate]`。
也支持其他正整数倍头数，每次1..4096词元，所有元素索引须可由U32表示。

输入为同上下文的六个常驻F32向量：Q/K、V、**已计算的`exp(log_decay)`**、beta及初始状态。
Q/K归一化由调用方负责；衰减与beta均须在[0,1]，允许符号零。API不执行exp、卷积、门控变换、
输出门控归一化/投影，也未接入Qwen会话。既有模型入口保持原行为，不隐式回退CPU。

每步先单独舍入`S*=decay`，用16路FMA及固定树计算`S*k`，单独减法/乘beta形成残差，
按FMA更新`S+=k*delta`，再用更新后的状态投影Q并乘F32的`1/sqrt(128)`（位`0x3db504f3`）。
MSL4核复用整数IEEE F32运算，保留次正规数和符号零，不依赖原生GPU FP64。

初始状态只读，返回独立的常驻`values`和`state`，调用方在成功后决定是否提交状态。
每次只隐式回读4字节状态码；逐词元续接直接传递设备状态句柄，无CPU状态影子。
前置形状/所有权/舍入/能力/预算拒绝保持健康，提交后的门控越界、非有限算术或设备失败隔离上下文。
旧库能力查询为false，身份为空；必须显式创建新上下文恢复，不承诺真实驱动故障时物理回滚。

令`V=T*Hv*128`、`S=Hv*128*128`，输出持久预算为`4*(V+S)`字节，调用工作空间再加4字节状态。
已持有输入计入原常驻预算；SDK元数据、隐式线程私有存储与驱动分配不计入逻辑缓冲区预算。

从仓库根目录运行已构建测试：

```sh
env MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 BUILD/ks_metal_delta_tests \
  BUILD/matvec.metallib GDNREF01.bin OLD/matvec.metallib
```

## 完整原始数组与隔离源码冻结入口

测试程序增加显式的第五个位置参数`CAPTURE`，将实际GPU下载结果写入全新目录；已有目录拒绝。
输出包含`manifest.json`及1/7/129词元各自的`values-*.f32`、`state-*.f32`、`decay-*.f32`，
均为小端F32。前两项来自GPU批次结果；最后一项仅记录CPU准备的衰减输入。
清单在所有参考、GPU续接与文件写入检查成功后写入；完整执行仍必须以进程成功及冻结记录为准。

独立数据审计器严格核对目录完整性、JSON类型/重复键、固定夹具整文件SHA、全部GPU结果位和
CPU expf输入位。它不依赖原生程序的PASS文本，也不将CPU expf验证当作GPU指数验证。
数据反例覆盖单比特修改、非有限状态、截断、缺失/多余文件、软链接和伪造来源/验收范围；
源码反例另覆盖继承文件、覆盖文件、文件清单及CAS身份。

```sh
python3 tests/metal/test_delta_sources_v1.py SOURCE_ARCHIVE --profile release
python3 tests/metal/verify_delta_payload_v1.py CAPTURE GDNREF01.bin
```
