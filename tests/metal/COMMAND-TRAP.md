# 小缓冲区命令trap探针

本探针使用 8×256 的 MXFP8 矩阵，独立检查命令失败与 Shader Validation 日志。
应分别检查 `__builtin_trap()` 的离线编译、设备管线创建和命令执行状态。

## 独立目标与实际范围

`ks_metal_command_trap_probe`与`ks_metal_command_trap_shaders`均为手动目标，
不加入默认GPU CTest、不安装，不改变生产C++/MSL或原故障尝试记录。
测试库`metal-command-trap.metallib`保留正常嵌入算术及ABI，仅ID7第零线程执行一次trap。
没有非法地址访问、越界写、循环、OOM或超时注入；不能把可编译当作命令错误已触发。

每个上下文只用2048字节零码、64字节尺度127及256项输出，逻辑缓冲预算1MiB；该预算不代表驱动物理峰值。
不需要模型、tokenizer或外部整模型数值参考。

```sh
cmake --build BUILD --target ks_metal_command_trap_probe
export MTL_DEBUG_LAYER=1
export MTL_DEBUG_LAYER_ERROR_MODE=assert
export MTL_SHADER_VALIDATION=1
export MTL_SHADER_VALIDATION_DEFAULT_STATE=all
export MTL_SHADER_VALIDATION_GLOBAL_MEMORY=1
export MTL_SHADER_VALIDATION_FAIL_MODE=zerofill
export MTL_SHADER_VALIDATION_ENABLE_ERROR_REPORTING=1
export MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1
export MTL_SHADER_VALIDATION_ABORT_ON_FAULT=0
export MTL_SHADER_VALIDATION_DISABLE_PIPELINES=
BUILD/ks_metal_command_trap_probe BUILD/matvec.metallib \
  BUILD/metal-command-trap.metallib NEW_OUTPUT
```

该探针不需要允许非法内存访问，因此明确使用`FAIL_MODE=zerofill`。
实际运行须由唯一GPU验证作业串行执行，保存所有失败，不在长模型作业期间并发试验。

## 成功合同

1. GPU创建前检查十项环境、实际LLVM提供者，完整SHA两份不超过16MiB的离线库并要求不同。
   缺失库或同一库在GPU创建前拒绝，不预留输出目录。
2. 正常库执行row0并保存完整256项F32，要求每项正零，再释放正常上下文。
3. trap库执行row0，保存并完整验证正控制，再执行合法row7请求。
4. 保存原始命令结果和实际健康/预算后，严格要求`io`、指定嵌入命令`status=5`、执行器失效，
   失败输出预算归还。校验日志、管线创建失败、数值错误、意外成功或进程终止均不算通过。
5. 失效上下文拒绝嵌入、旧向量下载与GPU zeros，类别均为`invalid_argument`，预算不变。
6. 保留两个小句柄，释放原执行器外壳后新建正常执行器；新上下文拒绝旧矩阵和旧向量，
   自身保持健康且预算为零。随后释放旧句柄，测试其允许晚于原外壳析构的资源寿命。
7. 新上下文重新上传同一小矩阵，保存并验证完整row0正零；再次打开两库核对完整SHA，最后发布成功清单。

外部运行器须预绑定源码、程序、两库、SDK/工具及运行库的SHA并执行前后守卫，
独立复读三份完整F32数组、实际命令结果、失败状态/预算和五项拒绝结果，保存原生/读者/外层实际退出。
新上下文是新执行器身份；保留小句柄时旧失效上下文由共享所有权维持，不能宣称它已完全析构。

本探针只证明特定组件路径。即使通过，完整模型会话的失败隔离与显式工厂重建仍须另行验收；
自然硬件故障、所有SDK错误类别、设备撤销、磁盘故障、整模型兼容和性能均不由此关闭。
