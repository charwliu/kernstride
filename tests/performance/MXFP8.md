# MXFP8 投影优化与验收

生产入口在离线库包含 `engine_mxfp8_simd32_native4_guarded_msl400_v1` 时使用四行 SIMD32 核，
缺少该入口的旧库继续使用原投影核。每个 lane 仍按连续8项累加，逐256列分块、乘独立尺度，
最后按1/2/4/8/16归约；共享四行输入不改变行内运算顺序。

快速核只接受零或 BF16 carrier（F32低16位为零），非零输入的偏置指数为64..190；
尺度为96..160，列数不超过65536。FP8有效数至多4位，乘 BF16 后至多12位，
乘积可精确表示；尺度是二的幂，乘法同样精确。中间值保守保持在 `2^-110` 格点、
绝对值小于 `2^123`，因此非零取消结果仍是正常数。显式 FP32 FMA 保持原分离乘加结果，
没有使用原生 FP64 或修改全局 fast-math 配置。全部256个 FP8码仍为有限值，含符号零。

任一 lane、行分量或尾行不满足数值域时，状态2要求整次投影在原核重放。
主机先严格检查 SDK 命令完成、NSError及函数日志，只有成功且状态恰为2才重放；
SDK错误不触发重放；提交后失败隔离上下文，提交前资源拒绝保持原有健康语义。
两次提交复用暂存输出和状态预算，
最终状态0之前不会发布输出。

原核及嵌入解码也在可证明正常且有限的范围内使用 FP32 FMA；其他数值沿用原整数IEEE实现，
包括非正规数、溢出和粘滞失败状态。候选算术辅助函数仅存在于属性测试shader。

## FP8解码

未缩放码的低7位左移7形成正值half载体，显式转换为F32。通用解码再以F32 FMA精确乘256；
快速投影直接用2^-8载体，在每块的正尺度中补回256。
符号最后按整数位合并，独立保留负零；所有256码保持有限，0x7f/0xff仍为±480。
最小非零载体2^-17先转为正常F32，缩放结果2^-9；不做可能影响half次正规数的half算术。
在目标 GPU 上逐一检查全部 256 个码的转换结果。
参考来源和MIT许可见[src/metal/NOTICE.MLX](../../src/metal/NOTICE.MLX)，不链接MLX。

native4内，BF16输入最小格点2^-70、载体最小格点2^-17，因此每8项partial非零值至少2^-87、
绝对值小于2^68；原partial和载体partial均保持正常有限，逐步RNE与2^8精确缩放交换。
末尾改用指数 `scale+8`，FMA的精确实数操作数与原路径相同，累加器及归约顺序保持。
该证明只适用原guard的BF16/尺度/列数范围；域外仍按原整数核重放，不放宽接受域。

## 投影与BF16批次

`project_mxfp8_bf16` 及 `project_mxfp8_bf16_batch` 复用上述算术，将投影与BF16阶段回写编码为
同一命令的两个encoder。批次支持1..64个共用输入、独立矩阵及行区间的请求；
先检查全部请求和合计预算，整个批次成功后才按顺序返回独立输出。
## 验证命令

```sh
cmake --build BUILD --target ks_mxfp8_arithmetic_tests ks_mxfp8_projection_tests ks_mxfp8_batch_tests \
  ks_mxfp8_profile
BUILD/ks_mxfp8_arithmetic_tests BUILD/mxfp8-arithmetic.metallib NEW_ARITHMETIC
python3 tests/performance/verify_mxfp8_arithmetic.py --root NEW_ARITHMETIC --output NEW_REVIEW
BUILD/ks_mxfp8_projection_tests BUILD/matvec.metallib NEW_PROJECTION
BUILD/ks_mxfp8_batch_tests BUILD/matvec.metallib NEW_BATCH
BUILD/ks_mxfp8_batch_tests BUILD/matvec.metallib NEW_HEAP --sdk-resource-control
BUILD/ks_mxfp8_batch_tests BUILD/matvec.metallib NEW_DRIVER --sdk-driver-control
```
