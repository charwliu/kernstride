# 常驻GPU注意力与KV

`MetalMatvec::create_attention_cache` / `append_attention`提供固定128维、完整历史的F32 GQA。
查询头数须为KV头数的正整数倍，容量1..4096。公共接口只使用标准C++类型，
数值身份为`msl400-sdk128-qk-pv-range-exp-four-lane-f32-v1`。

QK遵守已核验的SDK128分派：1..3顺序FMA，4..31四路FMA及最后四项独立乘加，
32以上64路FMA/树归约及从正零累加面板。缩放除以F32 sqrt(128)。
PV在32以下顺序FMA，其他长度四路FMA及交叉归约。
这些运算复用整数IEEE舍入，保留次正规数、有符号零和融合抵消，不使用原生FP64。

softmax在GPU取最大值、减最大值，用拆分ln2的两次融合乘加归约指数范围，
只在[-ln2/2,ln2/2]调用MSL precise配置的`exp`，再以整数缩放保留次正规结果。
指数值四路求和、最近偶数求倒数与乘法归一化。GPU指数独立于SDK `expf`，
概率和完整PV按明确误差界验收，不承诺与CPU模型逐位相同。

每次append在同一命令缓冲内依次执行QK、softmax和PV。计算只读旧KV及当前K/V，
只回读4字节状态。计算成功后另一个GPU复制命令提交K和V，完成后才推进位置。
预检拒绝保持物理槽、位置及健康状态；提交后任何设备或数值失败隔离整个上下文，
禁止继续计算、reset及导出。真实驱动错误时不承诺两份物理缓存的原子回滚。

KV布局为位置、KV头、128维，初始及reset均GPU清零全部物理槽。
`load_attention_prefix`仅向空缓存复制已计算好的设备历史前缀；调用方仍须保证来源相位/模型语义。
`snapshot_attention`显式下载有效前缀或完整物理槽，仅供诊断，计算路径没有主机KV影子。
输出包含独立常驻values、scores、probabilities，调用方可及时释放后两项。
设备值、缓存和执行器可移动并共享上下文寿命，要求调用与析构串行。

逻辑缓存预算为`8 * capacity * kv_heads * 128`字节，append另检查
`4 * (query_heads * 128 + 2 * query_heads * visible_tokens) + 4`字节。
不包括驱动/SDK元数据和显式主机诊断副本。测试覆盖3083字节预算拒绝、3084字节预算成功的
单头单位置边界；完整KV预算不足在任何清零提交前拒绝。

测试同时覆盖GQA33步、全物理KV/零尾槽、容量拒绝、reset=fresh、所有权/移动/舍入、
六种有符号零/下溢分派边界、十种至4096长度的极端概率历史、次正规概率乘大V产生正常输出、
实际GPU数值溢出隔离和旧库能力拒绝。

```sh
python3 tests/metal/verify_attention_output_v1.py CAPTURE FIXTURE
```
