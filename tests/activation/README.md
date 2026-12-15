# 临时 Q8 激活与整数投影

`activation_quant.hpp` 提供 Q8_0/Q8_K 临时激活量化和 Q8_0/Q4_K/Q5_K/Q6_K 权重的整数投影；不链接 ggml。Q8_0 采用最近偶数舍入，数据码使用原始 F32 尺度，保存 F16 尺度。Q8_K 由首个绝对值最大元素决定带符号尺度，保存连续 16 元素的整数和；全零块的尺度、码和分组和均清零。输入必须有限且当前舍入模式为 FE_TONEAREST；无法表示的尺度或倒数返回错误。

整数投影按冻结 ARM 单列路径分组，显式使用 `std::fma` 保留融合边界；Q8_0 使用两组交错四通道累加及配对归约。没有将解量化权重先乘 F32 激活再求和冒充整数点积。未对齐的权重输入通过字节读取处理。

基础测试覆盖零值、正负并列极值、最近偶数中点、非有限值、尺度/倒数溢出、错误舍入环境、形状与字节长度拒绝。可选外部参考测试先核验完整 SHA-256，再比较全部尺度、激活码、Q8_K 分组和及输出位模式：

```sh
cmake -S . -B build-q8 -DCMAKE_BUILD_TYPE=Release \
  -DENGINE_ACTIVATION_REFERENCE_FIXTURE=/path/to/Q8ACT001.bin
cmake --build build-q8
ctest --test-dir build-q8 -R activation --output-on-failure
```
