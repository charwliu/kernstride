# 真实统一CLI的独占小卷ENOSPC验证

手动开发流程，不进入默认CTest或C++运行依赖。只接受冻结8a4b Release统一入口、F7正常离线库，
以及已验收的Release ENOSPC C++ guard；程序、两库/辅助库均按固定完整SHA核对。
先检查实际模型/探针进程空闲，再完整核对固定22GB GGUF及原词片参考。

每次只创建自己的新映像：HFS固定16MiB或APFS固定64MiB，唯一nonce目录权限0700。
挂载设备、卷UUID、实际容量、APFS physical store/backing链及原C++只读guard全部通过后，按顺序执行：

1. 同卷正常统一CLI生成，13个提示词元、一个选择，完整正文/清单/计数复用严格参考读取。
2. 两输出文件已打开、仍为空且没有数据块时，两个预打开FD有界填满同卷；两者一字节写入和独立第三FD一字节写入均须实际ENOSPC。
3. 等原CLI真实终态。必须退出1、记录流错误、两输出为空、stdout为空且没有成功/临时清单。
4. 关闭并删除本控制器拥有的填充文件，启动预声明的新恢复进程；要求退出0并与本轮正常案例完整逐字节一致。

所有日志和捕获副本在卷外；填充数据不会写入主机卷。两填充FD成功字节合计不超过固定映像容量，
SDK调用次数也有固定上限；非ENOSPC、零进展、窗口错过或异常成功均使本轮失败。
原观察超时和日志写入失败都先回收同一原子进程句柄，不重启进程。全部FD关闭后仅正常卸载自己的卷，不force。
attach后没有挂载点但设备清理无法确认时，明确记录清理未验证，不能把无挂载点当作设备已释放。

显式执行示例（与其他GPU/模型验证串行）：

```sh
workspace="${KS_REFERENCE_WORKSPACE:-$PWD}"
artifacts="$workspace/.reference-artifacts"
python3 -B tests/generation/run_cli_enospc.py \
  --binary "$artifacts/unified-cli-main-build-v1/release/build/engine-generate" \
  --library "$artifacts/unified-cli-main-build-v1/release/build/matvec.metallib" \
  --guard-binary "$artifacts/output-apfs-final-v1/release/build/engine-generation-enospc-probe" \
  --workspace "$workspace" \
  --output "$artifacts/cli-enospc-real-v1/hfs" \
  --filesystem hfs
```

APFS使用新的输出目录并显式指定`--filesystem apfs`。首个实际异常后停止调度后续案例，保留原进程/日志/返回码。
最终FINAL还要求同一程序/源/运行库/词片及完整GGUF前后SHA保持，并确认卷正常卸载。
辅助C++ guard的自有interpose库只在guard进程内；实际CLI没有DYLD注入，也不修改生产程序、权重或文件大小限制。

验收范围仅为上述固定Release输入下的实际满卷I/O和释放空间后的新进程恢复。
CLI内部fwrite/close的errno未插桩；独立POSIX一字节写入提供真实ENOSPC观测，流异常文本另经原LLVM23 CPU校准。
同一会话reset、GPU驱动/分配故障、其他模型/配置和长4096仍须分别验收。
