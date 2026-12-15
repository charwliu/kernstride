# 常驻稳定SiLU

`MetalMatvec::silu_stable`读取本上下文非空有限F32设备向量，返回独立设备向量，只回读4字节状态。
`has_stable_silu_kernel()`查询库能力，`stable_silu_math_profile()`返回
`msl400-range-exp-stable-silu-f32-v1`；缺少入口时返回空身份并拒绝执行。
公共头只使用标准C++类型，运行时仍只依赖LLVM23自有标准库、macOS SDK及固定metal-cpp。

GPU复用已验证的非正范围归约指数，计算`e=exp(-abs(x))`，再按符号计算
`x*(1/(1+e))`或`x*(e/(1+e))`。加、除、乘采用整数IEEE F32最近偶数算术，
保留次正规数与有符号零，不使用原生GPU FP64。此指数具有独立身份，不承诺与SDK `expf`
逐位一致，也不替代Qwen的ARM向量SiLU配置。

原局部误差界在执行前固定为
`16*float_epsilon*abs(reference)+16*min_f32_subnormal*(abs(input)+1)`。
`abs(x)<2^-25`时本GPU指数明确返回1，输出须逐位等于IEEE `x/2`；
`x>=104`逐位返回x，`x<=-104`逐位返回负零。所有零输出须保留输入符号。

```cpp
auto input = executor.upload_vector(values);
auto active = executor.silu_stable(*input);
// active可继续连接设备逐项乘法或投影；诊断时再显式download。
```

执行要求主机最近偶数舍入、输入所有权和健康上下文。预算统一预检独立输出的`4*N`字节
及临时状态的4字节；输入和输出的常驻逻辑字节独立计费。参数、能力或预算拒绝保持状态；
提交后设备或数值失败隔离上下文。此处的缓冲区计费不是全局物理峰值。
