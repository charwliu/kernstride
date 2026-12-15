# metal-cpp SharedPtr 空值安全覆层

输入仍为已固定的 Apple metal-cpp `27c4382b7151d55a51692cdcb27aaa98752240de`，原始Foundation／Metal总指纹、许可证及SharedPtr API单独核验。`NSSharedPtr.hpp` 保留原Apache许可证及API／单指针布局，在本构建副本中替换相同相对路径，不写入输入SDK、LLVM安装或旧构建。

本轮真实ASan／UBSan采集在设备首次赋值时停止：旧SharedPtr对空旧对象调用 `release()`，由 `NSObject.hpp:112` 报告空指针成员调用；两个原进程退出86，尚未计算数值。这是UBSan首错，不能仅凭86认定LSan复现。

覆层为retain／release添加非空检查，保留普通非空复制的引用计数次序；reset先清空再释放，重复reset不发送空消息。自复制仍为一次retain、一次release；自移动明确保持原值。两个owner指向同一对象时，移动只释放被替换owner的一份引用。可转换类型保留原SDK转换及所有权协议。

覆层移除了原SharedPtr中的 `no_sanitize("undefined")`，不安装ignorelist、不关闭null或其他UBSan检查。`-fno-delete-null-pointer-checks`仍作为SDK原有宿主兼容策略保留，不能替代sanitizer验证。该文件已用clang-format格式化。

CMake分别记录原SDK清单、覆层SHA和构建副本的完整文件／SHA清单。重复配置只核验，不重写已匹配的副本；输入、覆层、清单或副本改变则拒绝复用，要求新构建目录。CPU引用计数测试及真实模型数值／sanitizer重验完成前，不计此故障已解决，不继承旧吞吐结论。

已完成本轮组件验证：ASan／UBSan构建的15个Boost.UT用例／192断言，以及诊断库身份两项CTest通过；SDK副本重复配置保留inode／mtime／ctime／SHA，损坏副本及三个悬空链接控制均被拒绝。原SDK文件SHA保持。整模型重采仍待进行，不能由这些组件结果宣称原故障或LSan门已关闭。
