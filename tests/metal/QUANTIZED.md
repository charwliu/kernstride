# MSL 4.0 packed量化投影

新增[GPU激活量化组件](ACTIVATION.md)显式选择入口，默认入口和整模型后端保持CPU激活量化；新组件的来源和验收范围单独记录。

`MetalMatvec::upload`支持F32/BF16及Q8_0、Q4_K、Q5_K、Q6_K原始行字节；`evaluate`仅执行浮点权重，`evaluate_packed`仅执行四种量化权重。

当前执行链为：主机验证输入和舍入环境，CPU生成临时Q8激活，复制到Shared/Tracked缓冲区，MSL4整数解码与点积，按明确F32顺序累加，等待命令完成，读取完整F32结果。激活量化、模型控制、注意力及KV仍在CPU；这是GPU量化投影组件，尚非完整GPU模型。

## 算术与布局

- Q8_0每32项先求精确整数和，再按原块序逐次FMA。
- Q4_K/Q5_K每64项合并整数点积，依序执行四次FMA，再以FMA扣除整块偏置。
- Q6_K每256项求精确整数和，乘块尺度后先舍入F32，再单独相加，不能收缩为FMA。

一个输出行使用64线程。整数归约次序可变，因为所有中间量在I32范围内；最宽的Q6_K绝对界为2^27。F32块序和显式FMA保持冻结CPU_REPACK单列参考的算术语义。这里的packed表示算术配置，GPU仍直接解码原始GGUF行，没有复用第三方打包布局或内核。

Q8_0临时激活块为34字节，Q8_K为292字节；C++及MSL均检查结构大小，C++额外检查字段偏移。F16尺度通过整数位操作展开为F32，避免先做GPU半精度运算而清零F16非正规尺度。该处理已穷尽63,488种有限F16位模式；它不保证全部F32非正规中间值与CPU逐位相同。

GGUF第0轴连续。调用者须显式传入`rows=shape[1]`、`columns=shape[0]`；三维专家权重还须正确选择专家行区间或连续字节视图。接口不会自动转置或解释模型结构。

## 所有权和错误

权重上传复制并独立持有上下文；同一上下文的调用和析构须串行。`MetalQuantizedRange`指定首行及行数，零行数表示到矩阵末尾。量化列数须为32或256的倍数。权重的全部尺度以及输入均检查有限性；CPU激活量化要求`FE_TONEAREST`。

参数、格式、预算、激活量化和管线创建失败发生在提交前，保持上下文可用；提交后设备或非有限输出错误隔离整个共享上下文，浮点入口也随之拒绝。所有命令等待完成后才归还工作缓冲区。量化管线延迟创建，旧浮点入口不要求新量化函数存在，不自动回退CPU。

预算包括常驻权重和单次输入、输出及状态缓冲区的逻辑字节，不是物理内存上限；不含CPU激活/返回向量、SDK和驱动开销。当前每次调用分配工作区和量化激活，尚无跨专家复用、异步流水或吞吐保证。

## 构建与验证

使用独立构建目录、项目LLVM23工具链和固定metal-cpp。例：

```sh
cmake -S engine -B /tmp/engine-metal-quant -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DKS_LLVM_ROOT=/opt/llvm/23.1.5 \
  -DENGINE_ENABLE_METAL_MATVEC=ON \
  -DKS_METAL_CPP_ROOT=/tmp/muser-metal-review/metal-cpp-27c4382 \
  -DENGINE_PACKED_K_REFERENCE_FIXTURE=/tmp/muser-packed-k-a.bin \
  -DENGINE_PACKED_Q8_REFERENCE_FIXTURE=/tmp/muser-packed-q8-a.bin
cmake --build /tmp/engine-metal-quant
ctest --test-dir /tmp/engine-metal-quant --output-on-failure
```

两个量化夹具同时提供时启用`metal-quantized-reference`。该项及`metal-quantized-validation`启用Metal API/Shader Validation；夹具SHA-256必须匹配。120个K型案例/1,920值和72个Q8_0案例/864值均逐位比较，另核验行区间、未对齐上传、复制所有权、预算、舍入环境和共享故障状态。

保存完整实际输出与真实Qwen词表：

```sh
ks_metal_quantized_tests LIBRARY --reference K_FIXTURE Q8_FIXTURE NEW_OUTPUT
ks_metal_quantized_tests LIBRARY --head QWEN_GGUF INPUT_F32 EXPECTED_LOGITS_F32 NEW_OUTPUT
```

第二种入口验证真实2048输入宽度、248,320行、417,177,600字节Q6_K矩阵，保存四次完整输出。
