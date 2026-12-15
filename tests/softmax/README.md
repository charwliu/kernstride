# SDK F32 指数与四路 softmax

`SoftmaxMath::four_lane_sdk_f32` 显式使用 F32 减最大值、SDK `expf`、四路顺序累加、`(lane0+lane2)+(lane1+lane3)` 和乘 F32 倒数。尾项先进入对应通道，长度不足四时顺序累加。要求最近偶数舍入；允许负无穷掩码，拒绝空输入、NaN、正无穷和全掩码。

原有单参数 `softmax(x)` 的符号和顺序求和/逐项除法保留。新配置没有接入模型默认路径，也不依赖外部数学库。固定 PyTorch 的减最大值、指数、归约、乘倒数流程可参见 [v2.6.0 源码](https://github.com/pytorch/pytorch/blob/v2.6.0/aten/src/ATen/native/cpu/SoftMaxKernel.cpp)；SDK 指数与参考数学库并不逐位等价。

```sh
cmake -S . -B build-softmax -DCMAKE_BUILD_TYPE=Release \
  -DENGINE_SOFTMAX_REFERENCE_FIXTURE=/path/to/softmax.bin
cmake --build build-softmax
ctest --test-dir build-softmax -R softmax --output-on-failure
```
