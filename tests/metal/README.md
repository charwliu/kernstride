# 通用 Metal 投影与 Tensor 测试

在已配置的 Release 构建目录中，使用同一次构建的离线着色器库运行测试。

```sh
cmake --build build-release --target ks_metal_matvec_tests ks_metal_tensor_tests ks_metal_shaders
build-release/ks_metal_matvec_tests build-release/matvec.metallib
build-release/ks_metal_tensor_tests build-release/matvec.metallib
```

矩阵向量测试覆盖 F32/BF16、尾行、子视图、预算和错误隔离。可选的独立投影参考通过
`ks_metal_matvec_tests LIBRARY --reference FIXTURE NEW_OUTPUT` 执行。

模型级回归见 [Qwen4 生成测试](../generation/README.md)。

## 外部采集数据

在仓库根目录复核已采集的 RMS 和恢复测试时，用 `--auditors` 指定原审计模块目录。
RMS 的 `--fixtures` 指向以 SHA-256 命名的原始夹具目录。缺少外部输入时只能验证本地合成用例。

```sh
python3 tests/metal/test_rms_auditor_v1.py CAPTURE --auditors AUDITORS --fixtures SHA256_DIR
python3 tests/metal/test_recovery_auditor_v1.py CAPTURE --auditors AUDITORS
```
