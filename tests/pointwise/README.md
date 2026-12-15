# SiLU、sigmoid 与 softplus

`cpu::activate` 提供两种独立数值配置。`stable` 保留旧诊断公式；`arm_vector` 按冻结 ARM CPU 算术执行：SiLU 每四项使用带显式 FMA 的指数近似，最后 0–3 项使用标量 exp 和除法；sigmoid 使用 `1/(1+exp(-x))`；softplus 在 x>20 时返回 x，否则使用 `log(1+exp(x))`。这些公式在实数上可等价，但 F32 中的舍入与旧稳定形式不同。

实现仅使用 C++23 标准库，不包含参考库或 SIMD 头。指数近似采用 ln2 范围缩减、五阶多项式和分拆指数缩放；有限极值允许中间 exp 产生无穷，只要最终激活有限。拒绝空输入、非有限输入、非法枚举及参考配置下非最近偶数舍入环境。SiLU 的四元素分组从每次调用首元素开始；因果卷积按各词元的通道行分别调用，避免跨行改变尾部。

```sh
cmake -S . -B build-pointwise -DCMAKE_BUILD_TYPE=Release \
  -DENGINE_POINTWISE_REFERENCE_FIXTURE=/path/to/PTWREF01.bin
cmake --build build-pointwise
ctest --test-dir build-pointwise -R pointwise --output-on-failure
```
