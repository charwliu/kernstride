# 生产输出助手的真实磁盘满验收

手动目标`ks_generation_enospc_probe`及私有测试库`ks_enospc_injection`均为
`EXCLUDE_FROM_ALL`，不注册CTest、不安装、不链接到生产工具。只使用标准库和macOS SDK。
测试覆盖`tools/generation_output.hpp`的真实文件流及发布助手，不加载模型、不创建GPU。

先显式构建并确认无填充自检：

```sh
cmake --build BUILD --target ks_generation_enospc_probe
BUILD/ks_generation_enospc_probe --hook-self-check
```

自检只创建并删除自己的四字节文件，须观察一次真实独占打开、真实写入及成功关闭。
随后用Python标准库控制器运行；`SOURCE`必须是该程序实际构建源码，`NEW-RECEIPT`必须尚不存在：

```sh
python3 SOURCE/tests/generation/run_enospc.py \
  --source-root SOURCE \
  --binary BUILD/ks_generation_enospc_probe \
  --output NEW-RECEIPT
```

控制器仅新建随机标记、模式0700的`/private/tmp/muser-output-enospc-NONCE`根和16MiB HFS映像，
经实际attach输出与`diskutil info -plist`核对Virtual/HFS/容量/挂载点/设备后运行探针。
原生还要求随机路径无别名、挂载根/设备/fsid匹配、容量4–32MiB、标记相同、非只读、
不同于宿主根文件系统且RLIMIT_FSIZE不会先触发。拒绝发生在创建填充文件之前。
控制器独占挂载点整个寿命；本工具不防御另一个同权限进程并发替换它。
无论成功或失败，控制器只正常弹出本次新建的挂载点，不强制卸载，不接受现有设备为写入目标。
每条子命令有45秒超时，成功写入有卷总容量上限。分离后的16MiB映像保留供审计。

两种实际CLI临时名`manifest.pending`/`manifest.json.pending`各四例：

1. 先打开真实生产流，再填满卷，64KiB写入实际抛出`ios_base::failure`且errno=ENOSPC。
2. 先打开流并填满，单字节缓冲写成功，实际close抛出同类ENOSPC。
3. 调用完整生产清单助手，成功独占打开临时文件后耗尽卷，真实SDK大写短写并返回ENOSPC。
4. 同助手的三字节小清单，实际SDK写入全部成功，真实fclose返回EOF/ENOSPC。

填充必须实际出现一字节SDK write失败/ENOSPC且可用块为零；不以大块写入失败推断已耗尽。
每例均在严格断言前刷出原始attempt；不允许最终清单发布，保留原sentinel。
关闭填充描述符后删除自己的填充文件，再调用同一生产助手成功发布，逐字节读取恢复清单。
父控制器独立重读八个attempt、八个case_passed和完整complete；任一阶段、SDK结果或恢复不符即失败。

清单助手自己打开临时文件，因此测试私有dylib使用Apple
[dyld interpose节格式](https://github.com/apple-oss-distributions/dyld/blob/main/include/mach-o/dyld-interposing.h)
在原fopen成功后，仅对已武装的精确路径执行有界填充。实际FILE*、模式、返回值及errno保持；
fwrite/fclose包装仅观察真实SDK结果。没有设置DYLD注入环境变量，也不影响其他进程。
每次调用的RAII状态作用域在借用路径/描述符销毁前解除武装并清空句柄；无分配填充函数不抛异常。
生产助手、模型算术和生产着色器均不修改。

上述HFS流程不等于真实模型CLI运行期间故障、stdio故障、其他文件系统、GPU分配/驱动故障或整模型恢复；APFS另见下节。
历史RLIMIT_FSIZE的EFBIG与本项ENOSPC分别保留，不互相替代。

## 显式APFS分支

使用相同控制器加`--filesystem apfs`，只新建本次独占的64MiB RAW APFS映像；
原生探针必须显式传`--apfs`，默认仍只接受4–32MiB HFS。
APFS原生容量上限128MiB，控制器固定64MiB；不接受现有卷作为目标。
控制器根据实际attach输出、APFS唯一physical store、其backing whole disk的Virtual/Disk Image身份和64MiB容量
核对新建映像，记录卷、store和backing三份完整元数据；合成APFS卷不假定具有HFS的VirtualOrPhysical字段。

实际探查发现第一填充文件的一字节ENOSPC不足以保证其他小文件也不能写入。
因此APFS预先打开第二个独占填充文件，核对两个fd的fsid和文件系统，
依次填充，两文件成功字节合计仍严格不超过单卷容量；第二文件也必须实际出现一字节SDK ENOSPC。
两填充文件均关闭并删除后，才验证同一生产助手恢复发布。
hook仅在成功独占打开真实临时文件后执行这一步；原FILE*、SDK结果与errno保持。

保留原始块计数，即使 `f_bavail` 非零也检查实际写入错误。
APFS以第二文件一字节拒绝及实际输出助手ENOSPC为必需事实，不用零可用块替代真实错误。
HFS仍必须零可用块。两分支均保留大写、缓冲关闭、大清单和三字节清单fclose失败的原始载荷与严格断言，
任何小写入/关闭意外成功仍判失败，不因文件系统不同而接受。
