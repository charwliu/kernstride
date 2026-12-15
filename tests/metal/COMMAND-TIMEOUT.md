# 有限循环命令超时候选

Apple将[timeout](https://developer.apple.com/documentation/metal/mtlcommandbuffererror-swift.struct/timeout)
定义为命令执行超过系统允许时长；本机macOS27 SDK的传统MTLCommandBufferErrorTimeout为2。
本探针不假设固定秒数，也不保证有限工作量一定触发驱动超时；编译/CPU通过仅表示准备就绪。

手动目标`ks_metal_command_timeout_probe`和`ks_metal_command_timeout_shaders`不进入默认all、GPU CTest或安装。
CPU目标`ks_metal_timeout_contract_tests`仅检查错误分类，不调用Metal或模型。
正常生产C++/MSL不改；新测试库保留正常嵌入ABI/算术，只在合法row7第零线程执行4294967294次串行32位整数混合。
计数不绕回、无递归/无限循环、无非法地址/OOM；循环结果影响可见的有限BF16载体，不能按无用计算删除。
每个上下文仅8x256零码、64B尺度和256项输出，逻辑预算1MiB，不代表物理峰值或运行时长上限。

`--preflight GOOD_LIB TEST_TIMEOUT_LIB NEW_OUTPUT`在参数、环境、实际LLVM提供者与两库SHA检查后直接返回，
既不预留输出目录，也不创建GPU；离线正反例必须使用此模式，不能靠“预期参数错误”阻止意外落入GPU分支。

## 显式单次执行

仅在当前唯一GPU验证队列空闲之后执行。必须与整模型/CLI矩阵串行，禁止自动重试或递增循环试探；
SDK另有AccessRevoked类别，不能把它与timeout或成功恢复混为一谈。
此候选可能使提交等待很久；外层观察超时不等于实际命令退出，保留同一进程和wait句柄直到真实终态。

```sh
cmake --build BUILD --target ks_metal_command_timeout_probe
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
BUILD/ks_metal_command_timeout_probe --single-timeout \
  BUILD/matvec.metallib BUILD/metal-command-timeout.metallib NEW_OUTPUT
```

先保存环境/两库SHA/候选策略；分别完整验证正常库row0和候选库row0。
只尝试一次row7，先保存原API结果、健康和预算，再严格要求生产执行器返回io、embedding command status5、
`MTLCommandBufferErrorDomain`及code2；Metal4队列域/码、主机wait超时、日志、其他SDK错误、数值错误或意外成功均不接受。
随后要求失败上下文拒绝三API且预算保持，旧两句柄存活时新建正常上下文并拒绝跨上下文使用，
释放旧句柄后完整验证fresh256项正零。重新打开两库SHA保持后才发布成功清单。

外层仍需预绑定源码/工具/程序/两库/运行库，完整前后守卫，独立读取三份完整F32及原生/读者/外层真实退出。
没有实际GPU证据时不关闭任何故障恢复门槛；即使组件通过，完整模型失败会话的显式工厂重建、
自然驱动故障分类、其他错误、真实CLI故障和整模型数值仍须单独验收。
