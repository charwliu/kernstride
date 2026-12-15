# 设备ID生成控制验证

`generate_greedy_selected`接收后端的贪心ID与下一位置，不要求或构造完整词表。
它复用GenerationConfig/GenerationResult语义，使用独立无logits观察类型；原生成器文件保持原样。
数值贪心正确性由后端负责，控制层验证位置和ID范围，不以一个伪造最大值数组冒充设备结果。

CPU 契约测试覆盖以下场景。

- 288个正常场景与原generate_greedy逐字段比较选择、输出、消费顺序、观察和停止原因。
- 9项第一次后端调用前拒绝，覆盖配置、提示ID、EOG集合等。
- 18类后端/观察器失败和位置错误，检查立即停止、没有额外消费、错误分类。
- EOG优先于选择数上限、再优先于容量，最终选择不回写。

测试只使用合成后端，旧接口对照的合成词表不传入新接口；不运行GPU或真实模型。
报告可省略；指定NEW_REPORT时在测试开始前以C++23 noreplace独占创建，不能覆盖旧证据。

```sh
cmake --build BUILD --target ks_generation_selected_tests
ctest --test-dir BUILD -R '^generation-selected-unit$' --output-on-failure
# 可选完整报告，输出必须不存在。
BUILD/ks_generation_selected_tests NEW_REPORT
```
