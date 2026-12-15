# 256维 F16 完整注意力与延迟状态提交

新接口 `create_f16_attention_cache` / `prepare_f16_attention` / `commit_f16_attention` 使用真实16位KV，
布局为位置、KV头、256维，完整历史从0开始，容量1至4096，GQA按连续查询头分组，固定缩放1/16。
它与既有Tiny128维F32接口具有不同的算术身份，不自动替换旧入口。

`prepare` 在同一GPU命令缓冲区内编码三次F32到F16转换、QK、softmax及PV，
只等待一次并回读4字节状态。Q/K/V、概率、输出和历史均在设备缓冲区；不下载KV或回退CPU计算。
实际KV及未提交当前K/V各元素2字节，没有用F32向量伪装F16物理存储或保留主机影子。
当前仍有提交完成等待；这不等同于异步整模型图或消除所有CPU/GPU往返。

算术身份为 `msl400-arm-f16-d256-vector-exp-f64-softmax-v1`：

- QK使用固定32路F16单次舍入融合累加和半精度归约，以F32树收尾，再乘1/16。
- softmax按256填充，固定ARM向量exp，四项先作F32加法再逐组加入软件F64总和，
  F64倒数转F32后形成概率；屏蔽尾部是精确零。
- PV将概率舍入F16，直接以原始F16 KV执行固定32路点积，无主机转置。
- 全部GPU F64语义使用整数软件位运算，没有原生GPU FP64。

准备结果持有独立的当前F16 K/V及输出，原缓存的逻辑和物理历史均保持不变。
丢弃结果自动归还预算；缓存移动保留身份，reset生成新身份，旧结果不能再次提交或命中新缓存地址。
单层或多层F16提交在全量预检后，以一次设备内Blit复制当前KV，成功后一起推进位置。
提交后结果不再ready，常驻输出仍保留。参数/所有权/形状/能力/容量/预算/舍入拒绝保持上下文健康；
实际提交后的转换、数值或设备失败使整个上下文不可用，禁止继续导出或复用缓存。

`commit_qwen_state_batch` 对同一词元的GDN与F16两类状态统一预检身份、容量、位置及重复对象；
先完成设备KV复制，再作无抛出GDN状态移动，全部层一起前进。
此为事务原语，尚未接入真实40层Qwen会话；并未用2+2合成层测试代替整模型事务验收。

```sh
env MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 \
  BUILD/ks_metal_f16_attention_tests BUILD/matvec.metallib OLD/matvec.metallib NEW_CAPTURE
python3 tests/metal/verify_f16_attention_payload_v1.py NEW_CAPTURE
python3 tests/metal/test_f16_attention_payload_v1.py NEW_CAPTURE
python3 tests/metal/run_f16_attention_frozen_v1.py NEW_FROZEN_ROOT
python3 tests/metal/verify_f16_attention_frozen_v1.py NEW_FROZEN_ROOT
```
