# 固定 ARM F16 行点积

`MetalMatvec::half_dot_rows(matrix, vector, rows)` 接受同一上下文的常驻 F32 行矩阵与向量，
在 GPU 将输入各自舍入到 F16，按 CPU `detail::dot_f16_unchecked` 的固定顺序计算，
返回独立常驻 F32 向量。只回读4字节状态；仍有一次命令提交及完成等待，尚未实现整图批量提交。

每32项分别在32路 F16 累加器执行单次舍入融合乘加；先以 F16 合并0/16、8/24、0/8，
再按固定 F32 加法树收尾。不足32项的余数先算 F32 乘积，再逐项加入软件 F64 总和，最后转 F32。
半精度乘加采用[单次舍入](HALF-FMA.md)，无需原生 GPU FP64。健康状态的每一步加法按独立语句顺序执行。
身份为 `msl400-arm-f16-dot32-f32-tree-f64-tail-v1`，不等同于完整注意力身份。

接口要求最近偶数舍入、正行数及矩阵长度等于行数乘向量长度。
输出预算为 `rows*4`，临时状态4字节；输入只读，输出析构归还持久预算。
形状/所有权/能力/预算/舍入拒绝保持健康；提交后转换、融合累加、半精度归约或设备失败隔离上下文。
原始非有限输入已由上传接口拒绝，GPU也独立检查输入和中间阶段。

```sh
env MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 \
  BUILD/ks_metal_half_dot_tests BUILD/matvec.metallib OLD/matvec.metallib NEW_CAPTURE
python3 tests/metal/verify_half_dot_payload_v1.py NEW_CAPTURE
python3 tests/metal/test_half_dot_payload_v1.py NEW_CAPTURE
```

验证覆盖24种宽度1至4096（含256、1024、2048和非整32余数）、每种67行，全部1608个输出逐位比较；
输入包含负零和最小F16次正规，并从固定LCG重建完整矩阵与向量。
独立Python整数算法重算 F16 融合及归约、F32加法树和F64余数，不使用浮点点积。
另检查F32双重舍入反例、尾部结果超出F16范围但在F32范围、输入只读、持久生命周期、
263/264字节预算边界、旧离线库缺少新入口、舍入拒绝，以及四种提交后数值故障。
十个固定整数边界与九类私有副本篡改（含CPU/GPU共同修改和最后输出字）用于检查独立审计器。
