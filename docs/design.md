# KernStride 统一设计

KernStride 是面向 Apple Silicon 的 C++23 本地推理引擎。**当前文本推理只支持 Qwen4-35B-A3B。** Metal Server 已接入 Qwen4 图像与原生视频理解。Qwen-Image 2.1 已支持图像生成与编辑。语音识别使用 macOS 本机语音资源，语音合成支持系统音色和本地 Qwen3-TTS。CPU 和 Metal 后端共享模型、张量和资源管理，执行契约按任务定义。本文覆盖运行时结构、多模态接口、各模型的执行路径、Swift 接入、验证与安装。功能状态只使用**已实现**和**待实现**。尚未完整实现的功能以本文的合同和验收条件一次交付。

- [运行时架构](#运行时架构)
- [生成与模型](#生成与模型) · [Qwen4](#qwen4-35b-a3b) · [MTP](#qwen4-mtp) · [DFlash2](#qwen4-dflash2) · [推测解码计量](#推测解码计量)
- [多模态任务与接口](#多模态任务与接口) · [Qwen4 图像与视频理解](#qwen4-图像与视频理解) · [Qwen-Image 2.1](#qwen-image-21)
- [常驻推理运行时](#常驻推理运行时) · [Streamed Experts](#streamed-experts) · [前缀复用](#前缀复用与状态发布) · [SSD 持久缓存](#ssd-持久缓存)
- [本地 Server 模式](#本地-server-模式) · [OpenAI API](#openai-api-兼容范围) · [Codex 接入](#codex-本地模型接入)
- [Swift 接入设计](#swift-接入设计)
- [诊断、数值验证与测试](#诊断数值验证与测试)
- [构建与分发](#构建与分发)

## 运行时架构

模型加载层识别 checkpoint 并管理权重。CPU 算子和 Metal Tensor 图负责执行。文本生成控制器消费输入、选词并应用停止规则。多模态接口由任务执行器管理各自的工作状态、进度和产物，并复用同一套模型装载、请求接纳和设备资源管理。CLI 和 Swift 使用对应的任务入口。

### C++ 公共接口

- `engine::inspect_model()` 校验模型结构，`engine::Model` 持有张量和映射。文件轴序由 `engine::Tensor::shape` 保留。GGUF 第 0 轴连续，Safetensors 最后一轴连续。`engine::verify_weight_identity()` 比对权重文件清单，完整产物身份的校验范围见[运行时完整产物身份](#运行时完整产物身份)。
- `engine::cpu` 提供标量解码和诊断算子。`engine::moe` 提供归一化路由、专家输出聚合和独立的共享专家门控。组件容差和整模型验收分别依据各自的参考定义。
- `engine::Result` 表达成功值或结构化错误，直接访问器可能抛出 `engine::Failure`。借用视图的生命周期受底层存储约束。故障后是否可继续使用状态，遵循对应接口的合同。

公开 C++ 接口用中文记录参数、结果及约束，关键内部算法注明计算顺序和不变量。在仓库根目录运行 `doxygen Doxyfile` 生成接口文档。文档告警会导致非零退出。

### Metal Tensor API 设计

**后端约束。** 所有 GPU 推理计算统一采用纯 Metal。使用 metal-cpp 管理 `MTLTensor`、底层存储与命令编码，使用自定义 MSL kernel 完成矩阵乘、归一化、位置编码、注意力、激活和融合。禁止链接或调用 MPS、MPSGraph，禁止在不支持的形状上回退到这些框架。此约束覆盖视觉塔、文本主干、草稿模型和新接入的模型。已存在的缓冲区内核可继续使用 `MTLBuffer`，张量视图和底层缓冲区共享存储，显式校验类型、形状、步长、偏移和生命周期。媒体解码与文件 I/O 位于计算层之外。

纯 Metal 后端允许自定义 MSL 内核使用 Metal Performance Primitives（MPP）。MPP 的 `mpp::tensor_ops::matmul2d` 在着色器内执行，无需链接 Metal Performance Shaders（MPS）或 MPSGraph。ViT 投影使用 BF16 激活和权重、FP32 累加，选核和验收见 [ViT 与 Metal Tensor 通用算子](#vit-与-metal-tensor-通用算子)。

KernStride 的张量层用 C++23 描述形状、存储和算子，Metal 后端将这些语义转换为资源绑定、核函数和派发。公开声明位于 [`kernstride/tensor.hpp`](../include/kernstride/tensor.hpp) 和 [`kernstride/metal_tensor.hpp`](../include/kernstride/metal_tensor.hpp)。宿主代码链接 CMake 目标 `ks_metal`，Metal SDK 类型留在实现层。

```text
模型执行或调用方
  → tensor::Graph
  → Metal 资源绑定与算子选择
  → graph::Description / graph::Plan
  → 直接编码 Metal 命令
```

#### 布局与算子

`tensor::Layout` 保存数据类型、轴、尺寸、步长和字节范围。`TensorId` 属于创建它的图。模型容器提供物理张量与映射租约。`import_weight` 验证原始区间并保留租约，量化权重继续按原块存储。切片、变形和转置保留底层资源。量化轴的切片须按块对齐，重塑要求连续物理布局。

- `matmul` 以 `[T, K]` 激活和 `[N, K]` 权重产生 `[T, N]` 输出。`matmul_id` 显式接收设备专家编号。`matmul_mxfp8` 分别接收权重编码和尺度。
- 图还表达嵌入、逐元素运算、激活量化、RMS、RoPE、因果注意力、卷积、GDN、路由和 argmax。
- 投影、归约和激活的数学选项控制累加、舍入和融合边界。Metal 按权重格式、输入精度和布局选择模板特化。
- `output` 按调用顺序标记可发布的结果。图内借用视图的寿命取决于图及其后续修改。

#### 计划与执行

`MetalTensorDevice::compile` 在执行前校验图、确定内核、分配或复用 arena、分析读写区间依赖并绑定资源。计划持有执行所需的资源和权重映射。编译选项包含 arena 预算以及是否为后续计划保留同一文件区间的 NoCopy 映射。

`MetalTensorPlan::execute` 按声明顺序接收未绑定的主机输入并按输出顺序回读。
`execute_resident` 同步执行并发布设备结果。`output(index)` 可用来连接同一设备的下游计划，读取消费须等待上游成功发布。设备调用和资源释放由调用方串行执行。

提交后的命令或数值检查失败会使设备执行上下文失效。模型会话使用各自的状态提交和重置语义。见[命令完成及故障隔离](#metal-命令完成与故障隔离)和 [Qwen4 Metal 整图](#qwen4-metal-整图)。

#### 内核选择与预热

**已实现。** [Metal 选核策略](../src/metal/dispatch_policy.hpp)集中选择短行 Register、Register 和 Column 的 split-K、分段 Q8 投影、宽行预填充 tile 和 QSA 稀疏边界。具体量化布局及绑定合法性由 Tensor 算子检查。`serve --dispatch-log DIR` 在私有目录按进程记录 TSV。每个 plan 记录设备、核数、执行配置、数学配置和容量，随后列出内核名、网格、线程组和间接派发方式。use 行记录图名、历史长度、物理行数和有效行数。采集会增加文件 I/O，不用于计时。

**已实现。** `serve --warmup` 用正常执行路径预热容量允许的 8 行、128 行和当前最大前缀批宽、逐词解码以及所选推测模式的一轮验证。每次预热后重置会话。管理通道报告 warming_prefill、warming_decode、warming_verify。日志分别给出 warmup_ms 和 worker_first_token_ms，后者从 worker 确认输入开始计时，不含排队和模型装载。未覆盖的形状首次使用时建图。

**已实现。** `serve --overlap` 对需要主机准备的多模态前缀启用单块前瞻。当前批在 GPU 计算时，CPU 按前一批的末尾词元准备下一批嵌入和 PLE 行。两批各自拥有存储，前瞻任务只读权重和视觉特征。单次最多合并两个批次，在快照边界前截断。设备直接查表的纯文本路径保持原计划。两个开关均默认关闭。

**已实现。** `serve --warmup-all` 枚举语言 worker 当前 Metal 库的全部函数，按入口去重并创建计算 pipeline，图编译直接复用同一设备上下文中的对象。当前库没有需要额外枚举的函数常量变体。随后按 `--warmup` 运行真实执行图。编译期间状态为 `compiling`，日志记录入口数、并行度和编译耗时。`--compile-memory-mib` 可单独开启全量预热，取值 64–4096，默认全量预热预算 256 MiB。先串行编译三个入口，再按进程峰值 RSS 增量及每个任务至少 8 MiB 的估计值调整每批并行度，范围为 1–8。预算计入主机预留。日志记录预算和峰值 RSS 增量，用于调整并发，无法硬性限制驱动瞬时占用。验收约束如下。

- 将 GPU 型号及核数、请求阶段、实际行数、历史长度、权重布局和数学配置作为明确的选择条件。每个分派结果可查询，并用固定样本覆盖阈值两侧。对 Qwen4 分别验证单行解码、短验证窗口、宽 prefill、长历史注意力，以及 MoE 的部分有效 tile。
- 预热复用正常请求的建图入口。覆盖已选配置能够到达的 pipeline 和函数常量组合，按内存预算限制并行编译数。进度按已完成阶段报告，允许调用方查询正在装载、编译或等待设备资源。诊断区分首次编译、热启动和首条请求的首词延迟。
- 将 CPU 查表、权重整理等工作按数据依赖放入执行计划。可并行的典型候选是 PLE 数据准备与其前方的无依赖 GPU 工作。只有确认读写区域独立、提交后的资源寿命受控，且 A/B 测得端到端收益，才启用重叠。载入时重排权重也要同时核对量化码、系数、额外驻留内存和热态收益。

**预热与交接。** 同一个 Metal 函数使用不同函数常量时会生成不同的 pipeline。预热清单按函数和常量组合去重，短验证窗口与宽 prefill 分别覆盖。测试时记录首个真实请求新增的 pipeline 及编译耗时，避免把首次编译算入稳态内核耗时。若宿主步骤依赖 GPU 输出，先等生产命令成功，再读取结果、写回后续输入，最后放行依赖该输入的派发。生产命令失败时跳过宿主步骤，宿主失败时取消依赖它的工作。无依赖的读盘可以与 GPU 计算并行〔1〕。

### Metal 命令完成与故障隔离

同步入口在等待命令后检查实际状态与 SDK 错误。成功要求命令状态为 `Completed` 且没有 SDK 错误。接入函数日志检查的入口还检查日志容器，验证日志或不可识别的条目作为 I/O 错误返回。成功检查不构造错误消息。

失败诊断保留操作名、实际命令状态、SDK 错误域、错误码和可用的本地化说明。SDK 字符串通过 CoreFoundation 转为拥有型 UTF-8，保留完整字节。相关实现见 [`sdk_command_completion.hpp`](../src/metal/sdk_command_completion.hpp)。

提交后失败由 [`SubmissionIsolation`](../src/metal/submission_isolation.hpp) 隔离上下文。上层会话须遵循其重置合同，之后才可继续执行。命令隔离不回滚设备已经写入的物理字节。模型状态发布和输出文件发布各自有明确的完成点。

已拥有的 [`Error`](../include/kernstride/error.hpp) 可用 `fail_owned(std::move(error))` 转入异常，保留类别及完整消息字节。成功路径绕过诊断分配；诊断存储分配失败仍按资源错误处理。

## 生成与模型

### 统一生成命令

**已实现。** `kernstride run MODEL [PROMPT]` 统一处理交互对话和单次问答。`bench` 显式指定模型、提示和新的输出目录。

1. 已有路径优先。显式模型路径或任一进程内执行选项直接选择当前进程，包括显式指定默认值。执行选项包括 `--backend`、`--capacity`、`--max-tokens`、`--kv-format`、`--mtp`、`--draft-model`、`--verify-rows` 和 `--learn-lookup`。
2. 对别名或仓库名，若 `KERNSTRIDE_HOME` 下存在对应端口的控制套接字，先向本机服务请求 `GET /v1/models/{id}`，按配置携带密钥。控制套接字缺失或路径本身是符号链接时只匿名探测 `GET /v1/models`，不向该服务发送推理请求。CLI 记录控制套接字的设备号和 inode，在收到模型查询响应后、Hub 登记复查前和每轮发送生成请求前核对。套接字消失或被替换时终止本次运行，避免向重启后的服务发送既有会话历史。单模型查询须返回 HTTP 200 和键唯一的 JSON 模型对象，ID 与请求一致，且无错误或独立媒体端点。仅当仓库名首次查询返回 404 `model_not_found` 时才尝试从本机缓存登记，再查询一次。别名未找到、登记后复查失败或响应不匹配时，不发送提示词或媒体。只有初次连接明确被拒绝时才直接打开登记路径或缓存快照。别名进入进程内模式时，先核对登记路径、文件清单、SHA-256 和模型描述。缺少清单或产物已变更时拒绝加载，需重新登记。鉴权、超时、模型加载、内存接纳及请求执行失败均直接返回错误，不重放请求。
3. 媒体输入沿用[本地 Server](#本地-server-模式)的有序内容接口，要求服务可用。单独的文本输入支持位置参数和管道，管道内容保留内部换行，和位置提示合并为一轮。每轮提示文本合计最多 16 MiB，包含位置参数之间的空格及拼接管道输入时添加的换行。每个 `--text` 段须独立满足 UTF-8 编码要求，与媒体交错时也累计文本字节。单次输入不合法时在查找模型前报错。交互输入不合法时仅丢弃该轮并重新提示，不写入对话历史。

| 入口 | 草稿模型与验证宽度 | 输入与诊断 |
| --- | --- | --- |
| `run` 进程内 | `--mtp` 或 `--draft-model DIR`，二者互斥 | 使用对话模板。显式本地执行选项不能与图像、视频混用 |
| `run` 经服务 | 采用服务启动配置 | 支持有序媒体输入。客户端不设置草稿和验证宽度 |
| `bench` | 同进程内 `run`。DFlash2 要求 Metal，且与 `--trace` 互斥 | 必填 `--prompt` 和 `--output`。仅此入口接受 `--input-mode`、`--trace` 和 `--metrics` |
| `serve` | `--mtp` 或 `--dflash2`，二者互斥。后者读取模型目录下的 `dflash2/` | 默认逐词。非零温度逐词采样。验证图导出要求推测模式和 BF16 KV |

`--verify-rows 4|8|16` 仅设置 DFlash2 含锚点的验证行数，默认 8。进程内 `run` 和 `bench` 的 `--learn-lookup` 也要求 `--draft-model`。MTP 的树宽由执行路径和剩余预算决定。参数校验见[生成请求](../tools/generation_request.cpp)和[服务启动](../tools/server/cli.cpp)。

#### 终端聊天

```sh
kernstride run /path/to/model.gguf
```

终端未提供提示词时每行是一条用户消息。助手回复实时写入 stdout，交互提示写入 stderr。每个非空文本增量和轮末换行都须成功写入并刷新。若输出管道关闭或写入失败，CLI 在 stderr 报告 `Chat output failed` 并以非零状态退出。服务模式下立即中断传输，不重试，也不将该轮回复追加到后续历史。进程内模式复用模型、分词器和会话，服务模式逐轮提交对话历史。CLI 的文本对话未声明工具，收到非空的 `delta.tool_calls` 或 `delta.function_call` 字段时报告协议错误。CLI 收到 SSE 事件末尾的空行后才处理数据，逐帧核对 Chat 块和 Responses 响应对象的类型与请求模型。Chat 和 Responses 的响应 ID 以及 Responses 的输出项 ID 不得为空、仅含空格或含 ASCII 控制字符。Responses 事件中的响应对象不得混入 Chat 的 `choices` 或事件层的 `type`、`sequence_number`、`response`。消息输出项和正文段在添加与完成时均不得携带非空的 `error` 或 `incomplete_details`。CLI 未请求计量，拒绝 Chat 的独立计量块和非空 `usage`。CLI 分别校验 Chat 的助手角色、结束原因与 `[DONE]`，以及 Responses 的事件顺序、响应 ID 和终态。终态缺失、协议混用或终态后仍有数据时，本轮不写入历史。接纳前的 JSON 错误在 stderr 显示 HTTP 状态、错误码、参数路径和原因。交互期间 Ctrl-C 取消本轮并返回提示符。服务模式断开本次请求并移除未完成的消息。进程内模式在执行边界取消，重置会话后在下一轮重放已完成轮次的词元。`/reset` 清空上下文，`/exit`、`/quit` 或 EOF 退出。

进程内模式默认使用 Metal、4096 词元总容量、每轮最多 256 次选择。可用 `--backend`、`--capacity` 和 `--max-tokens` 调整。在上下文不足时，当前输入保持未消费，可用 `/reset` 开始新的对话。聊天无需输出目录。

#### 单次生成

```sh
kernstride --capabilities
kernstride bench /path/to/model.gguf --output /path/to/new-output \
  --prompt "你好" --input-mode chat
```

默认值为 `--input-mode raw --backend metal --capacity 4096 --max-tokens 32`。容量是提示和后续实际消费共用的上下文上限。`--max-tokens` 限制选择次数，包含 EOG，最后一次选择不继续消费。CPU 执行由 `--backend cpu` 显式选择。Metal 构建使用可执行文件内置的着色器库。`--capabilities` 按实际编译选项报告可用模式，查询时不打开模型或创建设备。

#### 模型与后端

| 模型 | Metal 入口 | 文本约束 |
| --- | --- | --- |
| Qwen4-35B-A3B | oQ4e 和 8bit 共用量化 Metal 整图。官方 BF16 和 GGUF 使用 GPU 投影。 | Safetensors 快照、Hugging Face 缓存根目录或单文件 GGUF。含草稿头的 Safetensors 支持 `--mtp`。 |

C++ 模型工厂提供完整词表、设备选词及仅消费前缀的执行接口。公开 CLI 选择设备后端时，主机负责文本编码、停止、命令提交和等待。

### 模型描述与装载

**已实现。** [模型检查入口](../src/model/inspect.cpp) 只接受 Safetensors 的 `model_type=qwen4_moe` 和 GGUF 的 `general.architecture=qwen4exp`，随后校验 Qwen4-35B-A3B 的配置和张量。其他架构返回不支持。模型目录名不参与架构判定。

**已实现。** `describe_model` 从已绑定的张量提取结构、权重格式、默认量化位宽和组大小、Metal 整图及草稿能力。检查、会话创建和服务登记共用描述。混合量化仍按每个张量的实际格式选核。外置草稿的存在与身份另行核验，见[运行时完整产物身份](#运行时完整产物身份)。

| 装载阶段 | 合同 |
| --- | --- |
| 预检 | 先验证配置、GGUF 头或可用的 Safetensors 索引，核对 Qwen4 架构、文本模式、量化配置与候选草稿。完整形状、类型和字节区间等需要权重文件的检查留给载入阶段。 |
| 锁定产物 | 记录解析后的快照与权重、tokenizer、聊天模板、量化配置及外置草稿的身份。可用时复用现有完整产物校验；只有结构检查时单列其结果。一个已打开的模型持有对应文件引用，显式更新后原子切换新会话的默认模型。 |
| 载入与就绪 | 根据实际工厂建立执行计划并预热，发布生效的后端、上下文容量、KV 格式和推测能力。MTP 与 DFlash2 分别验证主模型和草稿的兼容关系，草稿选择留在模型执行层。 |

量化方式、位宽与分组按实际张量解释，保留格式要求的尺度和偏置。模型格式专用的读入或重排留在装载层，调度层使用装载后报告的资源需求与能力。分词器及模板从锁定的同一份产物解析。选择能力以可验证的模型文件和配置为依据。

**版本与分词边界。** 以登记的本地产物为准。即使别名不变，替换主模型、草稿、分词器或模板后也要重新核对身份与兼容性，不能直接复用旧计划和快照。Safetensors 使用与权重配套的一套分词文件，避免混用根目录与 `tokenizer-compat/` 的词表和特殊词元。GGUF 从文件元数据读取词表与编码信息。验收同一段对话时，先核对模板生成的文本、特殊词元 ID、分词结果和停止条件，再比较 logits〔2〕〔3〕。

### Qwen4-35B-A3B
```sh
kernstride bench /path/to/Qwen4-35B-A3B --backend metal --mtp \
  --output /path/to/new-qwen4-output --prompt "你好" --input-mode chat
kernstride run /path/to/models--Qwen--Qwen4-35B-A3B --backend metal --mtp
```

Safetensors 目录包含 `config.json`、权重索引和分片，以及 `tiktoken.model` 与 `tokenizer_config.json`。已有的 `tokenizer-compat/tokenizer.json` 目录布局也可加载。运行时直接映射分片并按需访问 N-gram 表。单文件 GGUF 也可作为模型路径。 [Qwen 官方快照](https://huggingface.co/Qwen/Qwen4-35B-A3B)

#### Qwen4 Metal 整图

**已实现。** [会话入口](../tools/qwen4_generate.cpp) 对含量化配置的 Safetensors 使用同一套 [Qwen4 整图](../src/metal/qwen/qwen4_graph.cpp)。官方 BF16 Safetensors 和单文件 GGUF 可用 CPU 或 Metal 投影。量化整图由 CPU 通过串行 compute encoder 编码，MoE 和 QSA 可由 GPU 写入间接派发参数。

下表列出两份量化快照中主模型的权重。AF 表示 affine 量化，G 后的数字表示每组权重数。分组和位宽按张量读取，不能从模型目录名推断。

| 权重 | oQ4e | 8bit | 执行时表示 |
| --- | --- | --- | --- |
| 路由专家 gate、up、down | AF4G64 | AF8G64 | 量化码及 BF16 尺度、偏置 |
| 共享专家 gate、up、down | AF8G128 | AF8G128 | 量化码及 BF16 尺度、偏置 |
| 独立共享门控、HC 注入 | AF8G64 | AF8G64 | 建图时按组用 FP32 FMA 展开并复用 |
| HC 上下投影、GDN、QSA、PLE 主投影 | AF8G64 | AF8G64 | 按投影内核重排量化权重 |
| 词表头 | AF6G64 | AF8G64 | 按位宽选择内核 |

`--kv-format bf16|int8` 仅适用于量化 Metal 整图，默认 BF16。INT8 KV 为 K、V 分别保存尺度。主模型权重位宽、KV 精度和草稿格式独立选择，GDN 递推状态使用 FP32。CLI 默认容量为 4,096 词元，配置上限为 131,072 词元。CPU 按需读取嵌入和 N-gram 命中行。批量 prefill 每块最多 2,048 个词元，支持末块选词时在最后一块执行词表头与首词选择。普通生成无需回读完整词表，`--trace` 导出每次选择的完整 FP32 logits。

[Metal Tensor 建图层](../src/metal/tensor_graph_builder.hpp) 管理权重重排、临时缓冲、投影和派发。模型层负责层次顺序、路由参数、历史位置和提交边界。

- **密集投影。** Apple9 的通用 `tiled_project_q8` 按实际行数选核。1～2 行使用 Column，3～32 行使用 Register，33～128 行使用 Staged，超过 128 行使用 Prefill。HC 的融合上投影与四路混合另有专用路径。
- **MoE。** Router 单独计算 FP32 分数。下一次派发合并 Top‑K、选中项 softmax 和共享门控点积。两种量化在 1～4 行使用短批内核，Apple9 将范围扩大到 8 行。DFlash2 验证树的 4、8、16 行均使用短批路径。其余批次分组后按有效 tile 数间接派发 gate/up＋SwiGLU 和 down。分组路径的 down 先写路由行，再写共享行。归并内核按偏移直接读取共享行，按原路由槽顺序累加，省去共享输出复制。
- **QSA。** 每个物理 KV 页含 32 个词元，每个索引块含 4 个词元。超过 512 个完整块后启用稀疏选择。[准备内核](../src/metal/tensor_tiled_affine.metal) 以 8 行为一个查询 tile。单 tile 根据可见页数与每行最多 512 个选中块加当前块的预算确定分片数。多 tile 使用 `max(1, 32 / tiles)` 的整数结果。注意力和归约读取同一份 GPU 计划，工作区预留上限不代表实际派发数。
- **GDN。** [验证内核](../src/metal/tensor_graph_ops.metal) 根据祖先掩码识别单链。每行都包含自身和之前全部行时，按时间顺序推进局部递推状态。存在分叉时，先将上一轮已接受的更新折入 FP32 状态。根节点从该状态开始，子节点从父节点的更新结果开始，各自更新后再与查询做点积。验证完成后只提交接受路径的状态。

#### Qwen4 MTP

`--mtp` 要求 Safetensors 快照含内置草稿头。贪心解码时，草稿只提供候选，最终选词由主模型在完整词表上完成。设主模型已消费 C 个词元，上一轮选出但尚未消费的词元为锚点。每轮先验证锚点，再沿主模型选中的分支前进。

**设备端草稿。** [Metal 整图](../src/metal/qwen/qwen4_graph.cpp) 在容量大于 1、支持保留 GDN 状态、N-gram 布局可在设备端读取且词表头兼容时启用设备端 MTP。词表头要求 Q6 或 Q8、组长 64、BF16 尺度和偏置，词表行数为 64 的倍数，输入维度为 256 的倍数。主机传入锚点、前两个已消费词元、结束词元集合和历史续写候选。GPU 读取嵌入、执行一次草稿投影、选出候选并准备验证输入，无需主机逐个读回草稿再上传对应嵌入。

[会话](../src/model/qwen4.cpp) 根据锚点和此前最多 63 个已提交词元选择草稿词表。始终保留 ID 从 248,000 开始的尾段。其余近期 ID 全部小于 95,744 时选择前 95,744 项，否则尝试前 148,288 项，仍有未覆盖 ID 时使用全词表。阈值见[词表分段定义](../include/kernstride/qwen4_model.hpp)。缩小草稿词表可能改变命中率，主模型的验证范围保持不变。

**候选树。** [选择内核](../src/metal/qwen/qwen4_graph.metal) 合并各分片的 Top‑16，按分数降序、同分时按词元 ID 升序选择，跳过结束词元。[Lookup 索引](../src/model/qwen4_lookup.hpp) 在包含锚点的历史中匹配长度为 3～64 的重复后缀，提供此前匹配位置之后的词元。

| 有效行 | 父行关系 | 逻辑深度 | 选择条件 |
| --- | --- | ---: | --- |
| 锚点、候选甲、候选乙 | 甲、乙均为锚点的子节点 | 1 | 两个可用候选，甲没有可延伸的历史匹配 |
| 锚点、候选甲、续词 | 甲属于锚点，续词属于甲 | 2 | 甲等于 Lookup 首词且有合法的第二个历史词元 |
| 锚点、至多一个候选 | 候选属于锚点 | 0 或 1 | 预算或候选不足，或续词为结束词元 |

物理行数最多为 3，还受剩余选择次数与 KV 可用位置限制。填充行不参与匹配。只剩一次选择时逐词收尾。设备端树不可用时，支持自适应验证的路径按接受情况与耗时调整线性草稿深度。在线性路径中，深度为 1、仅支持成对验证或使用 `bench --trace` 时，MTP 走双位置验证。树路径不使用线性深度调节器。

**提交与恢复。** 同层兄弟共享逻辑位置 C+1，各行只看已提交前缀、自身和祖先。验证从第 0 行开始，在当前行的直接子节点中查找与主模型选词相同的候选。找不到、达到预算或到达叶节点时停止。若接受 k 个候选，本轮消费锚点和这 k 个候选，位置推进到 C+1+k。最后选出的词元尚未消费。全部拒绝时依然消费锚点。

例如第二候选命中时，物理路径为 `[0, 2]`。整图按该顺序收集残差和嵌入，保留锚点已写的草稿 KV，用验证后的主干隐状态重建后续草稿 KV。GDN 按接受掩码保留递推更新，主模型 KV、PLE 前驱和 Lookup 历史按逻辑顺序推进。未接受的兄弟不能影响下一轮。停止后恢复时，须用下一轮的完整 logits 检查是否有未提交状态泄漏。

**三行 Metal 内核。** [建图层](../src/metal/tensor_graph_builder.hpp) 对满足布局约束的独立 Q8 投影、HC 和词表投影采用三行 Column 专用路径。同一列权重服务三行，各行保持独立累加。短批 MoE 在串行数学路径下，若 gate、up、down 均为 Q8，三行且 Apple9 的 `hidden / 64 ≤ 64` 时可串联专家派发。其他布局沿用各自的分派规则。验证专用路径与上文通用 `tiled_project_q8` 的行数阈值分别判定。

#### Qwen4 DFlash2

`--draft-model DIR` 使用本地 Qwen4-35B-A3B DFlash2 BF16 Safetensors 目录，例如 `incoai/Qwen4-35B-A3B-DFlash2`〔2〕。主模型使用 MLX affine Safetensors。DFlash2 与 `--mtp`、`--trace` 互斥。

```sh
kernstride bench /path/to/Qwen4-35B-A3B-oQ4e \
  --draft-model /path/to/Qwen4-35B-A3B-DFlash2 \
  --prompt "Write a Python function to merge two sorted lists." \
  --max-tokens 128 --metrics --output /path/to/output
```

草稿投影加载时转成每 64 个权重一组的 4 位 affine，草稿 KV、归一化权重、卷积基础核和选择器码本使用 BF16。草稿复用主模型词元嵌入和词表投影。每轮并行预测 7 个位置，按各位置 Top‑16 候选和相邻打分构建提案。Apple M4 的验证树默认使用 8 行，可用 `--verify-rows 4|8|16` 指定含锚点的行数上限。剩余生成预算和 KV 空间会限制实际行数。16 行可容纳更多兄弟分支，也可通过提示词 Lookup 将单链延长到 15 个候选。主模型只提交匹配路径。

默认使用固定的 Lookup 接受率先验。`--learn-lookup` 开启会话内在线学习，按历史匹配长度、候选深度和草稿一致性分桶。每轮只统计入树且经过验证的连续命中和首次拒绝。先验权重相当于 4 个样本，历史计数每 4,096 个标签减半。草稿覆盖范围外使用未知桶。重置会话会清除学习记录。运行清单中的 `lookup_accepted` 和 `lookup_verified` 分别统计命中数和已验证数。[草稿选择实现](../src/metal/qwen/qwen4_dflash2.metal)

#### 推测解码计量

`bench` 在清单的 `mtp` 或 `dflash2` 对象中记录[会话累计值](../tools/qwen4_generate.cpp)。比较树形时区分以下口径。

| 指标 | 计算方法 | 解释 |
| --- | --- | --- |
| 候选接受率 | `accepted / proposed` | 只计实际提议的候选。两个兄弟各算一个提议，同一轮最多接受其中一个 |
| 验证轮命中率 | 至少接受一个候选的轮数除以 `verification_batches` | 从逐轮记录统计。一轮接受多个候选仍只计一次命中 |
| 平均每轮提交量 | `verified_tokens / verification_batches` | 计入每轮的锚点，排除逐词收尾。设备端 MTP 树满足 `verified_tokens = verification_batches + accepted` |
| 最大草稿深度 | `max_draft_depth` | MTP 树按候选的最大逻辑深度计，两个兄弟只算一层 |
| 解码吞吐 | 首词之后的选择次数除以解码墙钟秒数 | 计入逐词收尾，计时边界见[时间边界与分母](#时间边界与分母) |

**实际行数。** 服务能力中的 `verify_rows` 和 `visual_verify_rows` 表示文本验证树与视觉验证的行数上限。设备端 MTP 文本树最多 3 行，视觉 MTP 采用双位置验证。DFlash2 按配置选择树宽。无相应能力时为 0。每个请求分别统计实际物理行数峰值 `max_physical_rows`、有效行数峰值 `max_valid_rows` 和逻辑深度峰值 `max_draft_depth`。前两项含锚点，有效行排除填充，逻辑深度排除锚点。三项峰值可以来自不同轮次。worker 日志的 `tree_rows` 取实际物理行数峰值。未进入验证时三项均为 0。

**请求计数。** Responses 和 Swift 原始终态事件使用 `usage.output_tokens_details`，Chat Completions 使用 `usage.completion_tokens_details`。其中 `draft_tokens`、`accepted_draft_tokens`、`rejected_draft_tokens` 分别对应验证轮内的提议数、接受数、两者之差。未选中的兄弟候选也计入差额。另报 `verification_batches` 和上述三项峰值。逐词收尾与非零温度采样不增加验证计数，候选不计入输出用量。Foundation Models 标准用量通道仅映射框架支持的字段。支持验证的 `bench` 在模式对象中按相同口径记录 `proposed`、`accepted`、`rejected`。无验证能力的后端保留单步草稿对照计数。

双位置回退按草稿 ID 与主模型选词相等计一次接受。若匹配的是结束词元，仍只提交锚点，因此应直接读取 `verified_tokens`。分母为零时标为无样本。常规清单没有逐轮命中数，不能从接受总数推算多层树的命中率。例如每轮两个兄弟且总能接受一个时，候选接受率为 50%，验证轮命中率为 100%，平均每轮提交两个词元。

设同一前缀下逐词耗时为 t，验证轮平均墙钟耗时为 T，平均提交量为 c。忽略收尾时，只有 T/c 小于 t 才能加速。T 包含起草、验证、提交和主机等待，重叠的时间只计一次。最终以整段解码墙钟为准。若还需比较端到端延迟，应另计预填充和首词开销。

#### Qwen4 数值与性能对照

oQ4e 与 8bit 各自锁定同一快照、草稿和分词结果，按 BF16 KV 与 INT8 KV 分组。每种配置使用相同的 1,024 和 2,052 词元提示。每组分别记录以下结果。

1. **算子。** 固定激活、权重、初始状态与路由表。核对展开权重、投影输出、GDN 单链和分叉树的输出及提交状态、MoE 专家 ID 和门控、down 与归并结果。QSA 同时核对所选块、实际分片数和归约输出，覆盖短历史与稀疏选择边界。
2. **整图。** 以逐词解码为基线，分别核对 MTP 和 DFlash2 的输出。固定前缀重放 128 个位置，按[逐位一致的验收口径](#逐位一致的验收口径)记录完整 FP32 logits 的相同位模式元素数、总数、最大绝对误差、RMSE 和 top‑1 命中数。另跑自然贪心生成，记录从 1 开始的首处分叉及停止原因。单算子通过或 top‑1 全部相同均不足以证明整图逐位一致。
3. **性能。** 预热后正反序交替运行。统一从提示消费到首词选择的 prefill 边界，按实际验证宽度分别比较每轮和每个已提交词元的耗时。分别记录 GPU 时间、墙钟时间、计算派发和复制次数。分段诊断注明末词、词表头和选词归属，避免重复计时。

**MTP 逐位验收。** [审计工具](../tests/generation/qwen4_prefix_audit.cpp) 的 `--mtp-parity` 使用 BF16 KV，先保存逐词路径的 128 行完整 FP32 logits，释放模型后重新加载 MTP。沿实际贪心路径逐行核对词元 ID、全部 248,320 个分量的位模式以及接受路径的父子关系。再重置会话并把所有词元标为结束词元，要求只提交锚点，恢复后继续与逐词结果对照。此项不覆盖 INT8 KV、外部引擎或任意长度的续写。

对支持设备端 MTP 树的 oQ4e 和 8bit 快照分别执行[分支覆盖命令](../tests/generation/README.md#mtp-与逐词解码)。两条英译中提示各自要求第二候选命中，且至少有一轮两个候选均被拒绝、随后仍有两个位置可验证。另用[重复片段](../tests/assets/mtp-lookup.ids)要求至少一次接受完整的两词 Lookup 链。只有输出一致且满足指定覆盖条件时，分支验收才通过。普通提示可单独做逐位对照，无需强制产生特定树形。

**同进程复测与独立进程测速。** [README 性能表](../README.md#性能实测)采用两种采样方式。比较 MTP 实现时，A 为基线，B 为待测版本。每种权重按 A、B、B、A 顺序启动四个进程，每个进程加载一次模型，交替运行两种提示长度。每条提示重置会话，先预热一次，再测三次。每版每种长度共六次，分别取吞吐和耗时中位数。速度提升按两版未舍入的吞吐中位数之比减一计算。

独立进程测试每轮重新启动 `bench`，注明预热次数、运行次序和文件缓存条件。两种方法都固定快照、提示 ID、容量、KV 格式和生成预算。生成 128 个词元且未提前停止时，首词计入预填充，解码吞吐按余下的 127 个词元计算。关闭完整 logits 读回、`--trace` 和验证图导出。跨采样方式的数据不能直接计算加速比。分阶段 GPU 诊断另行采集，注明是否排除短轮与收尾。

#### Qwen4 oQ4e 兼容性基准

使用 [oMLX 对照脚本](../tests/generation/compare_qwen4_oq4e.py) 时，两端读取同一 UTF-8 提示，关闭 MTP，oMLX 关闭 KV 压缩，KernStride 使用 BF16 KV。

```sh
/path/to/omlx-python tests/generation/compare_qwen4_oq4e.py \
  /path/to/Qwen4-35B-A3B-oQ4e-mtp --kernstride build-release/kernstride \
  --prompt-file /path/to/pp1024.txt --output /path/to/new-compatibility-run
```

`comparison.json` 记录版本、模型摘要、提示词元、生成分叉及停止原因。全词表比较由 oMLX 重放 KernStride 的续写前缀。脚本退出码 0 表示提示编码、生成序列和停止条件匹配。

#### Qwen4 图像与视频理解

**已实现。** `Qwen/Qwen4-35B-A3B` 以同一个模型接收文本、图像和视频帧，输出文本。原生 Server 在 8bit、oQ4e 文本骨干上装载 BF16 视觉塔。`kernstride run MODEL` 通过本地服务提交 `--image` 或 `--video`，视频需要在服务端启用 `serve --video`。 [Qwen4 官方模型卡](https://huggingface.co/Qwen/Qwen4-35B-A3B) · [模型配置](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json) · [参考处理器](https://huggingface.co/huggingface/Qwen4-35B-A3B-processor)

**已实现。** Server 和本地库共用请求准备、预算接纳与模型执行。现有 Server 的复用边界见[多模态快照边界与身份](#多模态快照边界与身份)。

1. **准备。** `ChatRequest` 保留文本、图像和视频在消息中的顺序。`prepare` 用有界主机工作区探测格式、尺寸、时长和帧索引，按处理器规则确定采样清单、时间标记、时间分组和补帧，计算预计网格、占位范围及确切输入词元数。准备结果持有不可变的媒体输入租约，绑定实际内容摘要及处理参数。正式解码、缩放和归一化在接纳后执行，消费与许可一致的媒体内容，校验实际帧、时间戳与网格。媒体或计划不符时返回明确错误并释放本轮预留，语言状态保持原样。视频理解消费视觉帧及时间信息，音轨按独立的音频任务处理。
2. **视觉编码。** 根据 `vision_config` 绑定 ViT 与空间合并投影权重。按参考的 patch 布局和时间分组执行视觉注意力与空间合并，输出与语言骨干维度相符的视觉特征。图像与视频复用视觉塔和通用的 Metal Tensor 投影、注意力与归约。按占位范围把视觉特征写入对应的语言输入嵌入，并在推进语言状态前校验每段类型、顺序和行数。PLE 的 N-gram 查表保留上游处理器产生的原始 token ID 序列。 [视觉架构](https://huggingface.co/blog/qwen4#what-is-new-with-qwen4) · [Transformers 视觉输入与 PLE](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py)
3. **语言推理。** 从网格、模态和时间标记生成三轴 M-RoPE 位置与后续解码偏移。逻辑 token 序列位置继续用于提交、缓存地址和因果边界，旋转位置按上游规则分别供注意力及 QSA 路径使用。prefill 消费混合嵌入，后续沿用同一个 Qwen4 会话输出文本。推测解码按通过混合前缀、草稿接受与拒绝验证的配置声明能力。 [Transformers Qwen4 MoE 接口](https://huggingface.co/docs/transformers/main/model_doc/qwen4_moe)
4. **接纳与缓存。** 按采样后的帧数、patch 网格、合并后的视觉词元、文本与输出预算预留 ViT 工作区和语言状态。缓存以媒体内容、顺序、处理器版本、图像网格及视频采样帧与时间戳确认输入身份。视觉特征缓存另绑定视觉权重与数学配置。含媒体的前缀按 [状态发布规则](#前缀复用与状态发布) 恢复，M-RoPE 解码偏移随同一提交位置保存或重建。超出媒体或总上下文预算时，准备阶段给出实际用量与上限。

##### ViT 与 Metal Tensor 通用算子

**已实现。** [Metal Tensor 通用视觉编码器](../src/metal/tensor_vit.hpp)统一执行 patch 投影、位置插值、27 层 ViT、可选的 DeepStack 与最终空间合并。每张图或时间组独立计算位置与注意力，每个查询头只保留一行注意力分数。BF16 的 QKV、前馈展开和合并中间结果复用同一块工作区。输出第 0 项是最终特征，后续各项按配置的层索引顺序保存，缓存身份仍绑定各自的模型权重。

| 调用方 | Patch 权重与输入轴序（省略输出轴） | DeepStack 层索引 | 合并输出 |
| --- | --- | --- | --- |
| [Qwen4](../src/metal/qwen/vision.cpp) | 官方 CTHW 在装载时转为 THWC，MLX 直接使用 THWC，输入为映射的 THWC patch | 无 | 2048 |
| [Qwen-Image 2.1](../src/metal/qwen/image21.cpp) | BF16 与 MLX 图像条件编码均按 CTHW 输入，支持量化位置表与 Q4 投影 | 8、16、24 | 4096 |

最终合并先对每行 1152 维特征做 LayerNorm，再拼接 2×2 空间邻域。DeepStack 先拼接，再对 4608 维做 LayerNorm。两者使用独立权重。Qwen-Image 的三个中间输出分别加到语言模型前三层的对应视觉行。

构建 `ks_vision_audit` 后运行 `ks_vision_audit --vit`，无需下载模型即可检查 patch 轴序、输出宽度、DeepStack 取层和各输出的独立性。实权重回归按同一模型、同一量化、同一网格分别对比最终特征与每个中间输出的原始字节。

视觉投影为输入、权重和输出建立 BF16 `MTLTensor` 视图。维度按 Metal 顺序为 `[列数, 行数]`，步长为 `[1, 列数]`。编码器校验底层缓冲区身份与视图起点。分段 patch 投影按行偏移写入同一激活缓冲区。自定义 `dense_bf16` 内核每个 SIMD 组计算 16×16 输出块，沿 K 维每次推进 8 个元素，使用 FP32 累加。尾行补零并屏蔽越界写入。K 须为 8 的倍数，输出列数须为 16 的倍数，其他形状在派发前拒绝。内核离线编译并嵌入可执行文件，部署测试校验嵌入库内容，并检查可执行文件是否直接链接 MPS 或 MPSGraph。

**已实现。** ViT 的 MPP 投影在 Metal Tensor 通用层沿用 [BF16 矩阵乘](../src/metal/tensor_bf16_batch_mma.metal) 的 `bf_native_tensor_dense` 实现方式，覆盖 patch、QKV、注意力输出、前馈和空间合并投影。CPU 顺序编码命令。主机端的 `MTL::Tensor` 描述存储布局，着色器通过 `metal::tensor` 的 `tensor_inline` 视图直接读取同一份 BF16 数据。对激活 `X[M,K]` 和权重 `W[N,K]`，由 `matmul2d` 计算 `X × Wᵀ`，通过转置参数解释权重，避免逐次复制或转置。

ViT 实例化 K 为 1536、1152、4304 和 4608 的投影。每个线程组的四个 SIMD 组合作计算 32×32 输出。短 M 和 4304 列末尾的 16 列由同一派发中的 SIMD 子块处理，不越界读取。默认在 M ≥ 128 的注意力、前馈和 4608→4608 合并投影上使用 MPP，其他形状使用 SIMD。审计时用 `KS_VISION_MPP=0` 固定 SIMD，`=1` 启用所有满足分块条件的实例。

MPP 投影在 FP32 cooperative tensor 中累加。在同一内核内加偏置，按现有规则舍入到 BF16，再按投影类型执行激活和残差相加，最终写回 BF16。MPP 无法安全覆盖的形状或对齐方式继续使用通过校验的 `dense_bf16`，两条路径均不支持时在派发前拒绝。

**切换验收。** 在同一设备上固定输入、权重、网格与分段，逐种形状对照 MPP 和现有 SIMD 内核。FP32 累加顺序可能不同，需检查各投影输出和最终视觉特征的逐位一致率、首个差异和最大绝对误差。分别记录投影与整塔 GPU 时间、墙钟时间和峰值内存，核对实际派发入口及最终二进制的直接依赖。仅对满足数值要求且有稳定收益的形状启用 MPP。

[ks_vision_audit](../tests/generation/vision_audit.cpp) 无参数时对照投影和尾块。传入模型目录及 28×12 网格的 AB、BC、CC 三份 patch 文件后，另测串行与合批、混合网格、重复段和跨批切分。位置插值按段派发，网格宽高保留为常量参数，避免逐行读取除数改变插值舍入。对照旧版时还要检查完整 logits，单独比较新版的两条投影路径无法发现两者共有的预处理或位置误差。

**已实现。** RAM 与 SSD 均未命中的视觉段按首次出现顺序去重，每批最多 4096 个原始 patch，仅在完整段之间切分。每个 patch 对应一条 `[段起点, 段长度, 网格宽, 网格高]` 记录。位置插值和旋转使用段内坐标，注意力仅访问本段 K/V，分数暂存按最长段分配。网格宽高均为偶数，确保 2×2 合并不会跨段。整批成功后按请求顺序回填特征，包括重复段。多段合批时，Qwen4 适配器读取模型配置、权重、处理器和模板，生成网格、分段偏移、位置与占位映射。Metal Tensor 接受显式形状、步长、分段表和精度参数，负责以下通用计算。模型文件名、特殊词元和视频采样规则留在适配器。

| 通用算子 | Qwen4-35B-A3B 的绑定与约束 |
| --- | --- |
| 三维 patch 投影 | 两帧、16×16 像素、RGB。可用无重叠的三维卷积或按相同顺序展开后做带偏置矩阵乘。每个 patch 输出 1152 维。 |
| 网格位置插值与旋转 | 将 2304×1152 的学习位置表按 48×48 网格插值到目标网格，按合并顺序重排。视觉 Q、K 使用二维空间旋转，逐项校验网格位置、插值坐标和舍入结果。 |
| 分段双向注意力 | 27 层，每层融合 QKV 投影 1152→3456，16 头，每头 72 维，输出投影 1152→1152。用累计行偏移限定每个图像或时间组的注意力范围，段内双向可见，段间隔离。分块计算避免分配整批平方大小的分数矩阵。 |
| 归一化、前馈与残差 | 带仿射参数的 LayerNorm、带偏置投影、GELU 的 tanh 近似和残差加法。前馈宽度 1152→4304→1152。 |
| 空间合并与行写入 | 每行先做 1152 维 LayerNorm，同组 2×2 邻域按处理器顺序拼为 4608 维，再做 4608→4608、精确 GELU（erf 形式）、4608→2048。按有序范围写入语言嵌入，禁止跨图或跨时间组合并。 |

本机官方 BF16、Synomancer 8bit 与 oQ4e 样本各有 333 个 BF16 视觉张量。官方 `model.visual.patch_embed.proj.weight` 为 `[out,C,T,H,W]`，后两者的 `vision_tower.patch_embed.proj.weight` 为 `[out,T,H,W,C]`。绑定时按来源验证各轴、偏置和投影宽度，用步长视图或一次性转置统一到与输入一致的次序。用通道与时间槽各异的夹具验证轴序。逐张量检查名称、形状和类型，不用张量数量或语言量化位宽推断能力。

基准路径用 BF16 权重与层间激活，矩阵乘累加、LayerNorm 统计和 softmax 归约用 FP32。按 [Transformers 视觉实现](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py) 在 FP32 中旋转视觉 Q、K，再转回输入类型。合并层 LayerNorm 的 epsilon 为 1e−6。清单逐算子固定转换边界、归约顺序、GELU 变体及 epsilon。融合、分块和批量路径分别对照未融合路径与锁定的上游参考，记录误差与峰值空间。

##### 媒体预处理与设备调度

**已实现。** 独立进程使用 ImageIO 与 AVFoundation 解码，按显示方向生成有界的 sRGB BGRA 帧对。Metal 完成缩放、归一化与 patch 排列。

**已实现。** 解码进程把按显示方向处理的图像画入 IOSurface 支持的 sRGB BGRA `CVPixelBuffer`，通过 `CVMetalTextureCache` 直接映射给 Metal 的 patch 内核。零拷贝范围为该缓冲区到 GPU 纹理，AVFoundation 和 ImageIO 的解码、色彩转换仍有成本。相邻时间组复用同一帧。纹理映射失败时按实际行距上传一次，`KS_VISION_FORCE_UPLOAD=1` 可强制验证回退。缓冲和纹理保留至命令完成。`KS_VISION_AUDIT=1` 记录上传字节、分批规模和 GPU 时间。

解码进程将 BF16 patch 写入页对齐的私有临时文件映射。常驻进程直接绑定该映射，特征键包含有效 patch 字节的 SHA-256、源尺寸、网格、模态和补帧标记，排除末页填充。视觉输出按段转成 FP32 供语言输入及特征缓存使用。

Metal Tensor 提供平面转换、缩放、归一化和 patch 排列，允许融合，明确插值、抗锯齿、边缘处理与舍入。多图和视频时间组可合批，按分段表还原输入顺序。超过工作区预算时按完整组分批，单组无法接纳则报错。最后一个消费者完成后才把临时空间交给语言 prefill，仍被特征缓存引用的内存单独计费。取消后停止提交并等待在途任务，禁止发布半段特征。

验收用同一批非方形图像、带旋转的双平面视频和奇数尾帧，交叉运行映射与上传、融合与分步、单段与合批路径。对照归一化像素、patch 行序、每层输出和合并特征。改变一个段时，其余段在固定分派下须逐位不变。记录上传字节数与峰值，注入映射失败、工作区不足和在途取消，核对回退结果、资源归还及下一请求可用性。

##### 混合嵌入与三轴位置

**已实现。** Server 准备阶段输出原始词元、视觉行映射和可按区间展开的位置计划。语言整图同时接受以下信息，逐词、整批、分块与验证图共享同一位置合同。

- `logical_position` 是已消费序列的零基下标，用于因果边界、KV 地址、QSA 索引、GDN 与 PLE 的推进。PLE 和 Lookup 使用原始词元，视觉行只替换对应的语言嵌入。
- `position_ids[3,N]` 按时间、高度、宽度排列。语言 Q、K 的旋转与 QSA 中需要旋转的分支按模型配置取相位。当前样本使用交错的 `mrope_section=[11,11,10]`，共 32 对旋转通道。纯文本三轴相等，保留原有标量快速路径并验证逐位一致。
- 每个图像或拆分后的视频组以当前坐标 b 为起点。空间合并后的网格为 h×w，行列从零起，按行优先生成 `(b, b+row, b+col)`，下一段从 `b+max(h,w)` 开始。时间标记和视觉边界标记按普通文本各轴同步递增。排除填充行，逐段核对模态类型、网格数量与占位长度，禁止由文本中的同名字符串推断模态。
- `rope_delta(C)` 为提交位置 C 处的有符号偏移。空前缀取零，非空前缀取已消费三轴最大值加一减 C。后续纯文本行的三轴均取逻辑位置加该偏移。跨块切入视觉段时按完整网格切片，不能从块首重置坐标。追加媒体按新计划计算后缀。
- MTP 与 DFlash2 仅在主模型完成混合输入后起草文本。根锚点位于 C，候选按祖先深度 d 取逻辑位置 C+d，同深度兄弟共享旋转位置，按树掩码隔离状态。草稿自身的位置按其模型合同生成。混合 prefill 仍须按实际视觉嵌入产生的主模型状态初始化 MTP 前一残差及所需的草稿 KV，或填充 DFlash2 所需的逐层特征和历史。仅提交已消费的接受路径，未消费的下一词保持待处理。拒绝、取消或回退时连同 KV、递推和草稿状态恢复相应的逻辑位置与偏移。

##### 视觉输入准备与校验

图片按请求中的内容段顺序展开，`input_image` 和 `image_url` 共用解码及预算校验。单图上限为 1,024 个视觉词元，整次请求的媒体上限为 4,096 个。无法解码、占位不匹配或超预算时拒绝请求〔4〕。

- **产物预检。** Safetensors 检查 `model.visual.*` 或 `vision_tower.*`，支持视觉的 GGUF 配置还需绑定已验证的 `mmproj`。比对 patch、空间合并、时间分组、投影宽度以及处理器参数，能力报告以实际绑定的权重和通过验收的模态为准〔2〕。
- **图像准备与占位。** 先检查源尺寸、宽高比和像素上限，再按显示方向、色彩和透明度规则转换 RGB，并在像素预算内把尺寸对齐到空间合并网格。Qwen4 官方配置用 16 像素 patch，每 2×2 个空间 patch 合并为一个视觉词元。模板渲染时跟踪由结构化媒体输入产生的占位位置，按实际合并行数展开；在分配和扩展前检查占位数、总上下文和解码缓冲预算。视觉编码可用独立的 Metal 命令并单独计时，成功后将设备上的特征写入对应语言输入范围〔5〕。 [Qwen4 视觉架构](https://huggingface.co/blog/qwen4#what-is-new-with-qwen4)
- **视频探测与解码。** 将呈现帧与关键帧探测、按采样清单解码分开。macOS 媒体后端用 AVFoundation 和 VideoToolbox，按源呈现时间戳与编辑列表对齐帧，处理显示旋转和像素宽高比。在有时限与输出上限的媒体工作进程内解码，按关键帧范围读取所需帧。抽帧率、帧数上下限、每帧与整段像素预算以及补帧遵循锁定的 Qwen4 处理器和已接纳计划。HDR 色调映射作为单独的预处理配置验收，并计入缓存身份。
- **共用视觉输入。** 图像和视频都向视觉塔提交有序视觉段。每段记录模态、输入范围、网格、实际帧数、帧顺序和内容摘要，视频段还包含时间标记与补帧信息。Metal Tensor 共用按网格分块、归一化和 patch 投影算子。单张图像的两个时间槽读同一帧，视频段的时间槽按计划读成对帧。语言模型按视觉段的模态、位置和长度注入特征〔5〕〔6〕。

##### 原生视频与客户端抽帧多图

| 合同 | 原生视频 | 客户端抽帧多图 |
| --- | --- | --- |
| 请求 | 一个视频引用与可选时间区间。运行时生成采样清单、帧顺序及时间标记。 | 按请求顺序传入多张图片。可附时间说明，作为普通文本处理。 |
| 视觉编码 | 相邻采样帧在同一时间 patch 的两个槽内共同投影。末组缺帧按模型规则补齐。 | 每张图片独立编码，同一帧填入各自 patch 的两个时间槽。 |
| 语言输入 | 每个帧组有一段时间标记和一个视频占位范围，按拆分后的网格计算 M-RoPE。 | 每张图有自己的图像占位范围和视觉网格。用户附加的时间说明跟随普通文本的位置规则。 |
| 预算 | 每个时间 patch 组计一个合并后的空间网格，另计时间标记和模板词元。 | 每张图各计一个合并后的空间网格，另计附加文本和模板词元。 |

**时间 patch 与位置。** 在 `paired` 模式下，按官方 Qwen4 的两个时间槽，连续采样帧 `A, B, C` 构成 `[A,B]`、`[C,C]`。同样三帧作为图像输入时构成三个独立的 `[A,A]`、`[B,B]`、`[C,C]`。原生视频的 ViT 输入保留完整 `(T,H,W)` 网格，其中 `T` 是补帧后的组数。构造语言侧 M-RoPE 时按帧组拆为 `T` 个 `(1,H,W)` 网格，每组前的时间标记占普通文本位置。源呈现时间戳用于帧定位，每组时间标记取两个时间槽对应帧的呈现时间中点。验收时分别核对采样帧、时间戳和标记 token。prefill 结束时，以三轴位置最大值加一减去有效输入词元数得到解码偏移，后续文本位置使用该偏移。 [Qwen4 M-RoPE 实现](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py) · [Transformers 视频标记规则](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_vl/processing_qwen3_vl.py)

**已实现。** 原生视频保留整段的视觉起止标记，内部每组另有时间标记和独立的视觉起止标记。默认 `auto` 在区间内所有源帧均入选、共 2–8 帧、相邻间隔都大于 500 毫秒且单段光栅预算足够时，使用步长为一帧的时间窗口。三帧示例按 `[A,B] [B,C] [C,C]` 编码，每帧至少作为首槽出现一次。复用相邻组共享的解码帧，时间标记取各组实际呈现时间的中点。其他情况使用标准配对。对 n 帧，重叠分组将视觉网格数从 ⌈n/2⌉ 增至 n。每组的视觉词元数为 h×w，M-RoPE 偏移增量为 max(h,w)−h×w，时间标记和内外层分隔符按文本计数。

如果累计视觉词元、解码字节或上下文预算不足，服务在解码前将已规划的重叠视频改为标准配对，重建时间标记、占位和缓存身份，重新检查预算。上下文检查保留请求的输出额度。标准配对仍超限时明确拒绝。视觉特征按实际帧对复用，语言前缀按最终展开的微秒时间槽序列匹配。

两种模式分别声明能力、计量和验收。同一组采样帧走两条路径时，分别用匹配的 Transformers 输入作为参考。视觉特征缓存和语言前缀缓存均包含模态身份，分别保存两条路径的结果。

**预算示例。** 两帧使用相同的合并后网格 `h×w` 时，原生视频按 `paired` 编码一个帧组，消耗 `h×w` 个视觉词元。客户端抽帧后提交两张图片，消耗 `2×h×w` 个视觉词元。两种请求分别计入实际展开的模板和时间标记词元〔7〕。

## 多模态任务与接口

模型描述按 checkpoint 和后端声明已验证的任务、输入输出类型、允许混合的模态组合和资源上限。处理过视觉权重或识别媒体控制词元的文本路径仍按其实际执行能力报告。公共请求以 `InferenceRequest` 选择一种请求类型，沿用 `Model::prepare → Runtime::admit → Runtime::begin`。文本、图像理解和视频理解共用 `ChatRequest`，一次对话请求可按模型声明混合这些输入。

| 任务 | 请求与结果 | 状态 |
| --- | --- | --- |
| 文本推理 | 文本消息输入，流式文本与终态 | 已实现 |
| 图像理解 | `ChatRequest` 中有序的文本和图像引用，输出文本 | 已实现 CLI、Server 和 Swift |
| 视频理解 | `ChatRequest` 中有序的文本和视频引用，可指定时间区间，输出文本 | 已实现 CLI、Server 和 Swift 原生事件接口 |
| 图像生成与编辑 | `ImageGenerationRequest` 接收提示和生成参数，`ImageEditingRequest` 另接收有序的条件图像，输出图像产物 | 已实现 Qwen-Image 2.1 的 C++、CLI 和 Swift 入口 |
| 语音识别 | `SpeechRecognitionRequest` 接收音频，输出转录文本与可用的时间戳 | 已实现 CLI、C++ 和 Swift |
| 语音合成 | `SpeechSynthesisRequest` 接收文本与模型支持的语音参数，输出音频流或文件 | 已实现 CLI、C++ 和 Swift |

### 媒体输入与事件

- 图像、视频与音频使用拥有明确寿命的本地媒体引用。视频区间以源视频呈现起点为基准，单位为整数微秒，采用半开区间 `[start, end)`，省略时取整段。准备结果锁定内容和处理参数，带出图像尺寸、通道和色彩格式，视频时间区间、采样帧的时间戳和有效网格，或音频采样率、声道和帧数。解码、缩放、视频抽帧和音频重采样由模型处理器按任务合同执行。CLI 和 Swift 明确传入媒体与提示的顺序，由模型适配器构造对齐的视图、标记或条件张量。
- 同一请求事件流可发布文本、工具事件、图像去噪进度、媒体产物或音频块，各任务只发布其实际支持的事件。进度以已完成的工作单元为准。音频块声明固定格式和起始帧，按顺序交付，消费方落后时通过有界缓冲暂停生产。图像完成编码后原子发布文件或拥有型产物句柄。请求只发布一个终态，失败或取消时清理未发布的产物，并按 Metal 完成边界回收资源。
- `prepare` 生成与任务匹配的资源描述。文本计编码词元、输出预算和状态空间。视觉理解计输入像素、视频采样帧、视觉网格、展开后的总词元数和视觉工作区。图像生成与编辑计条件序列、潜变量、实际去噪步数和峰值工作区。音频计时长、帧数及前后处理工作区。接纳时按会同时存活的编码器、主模型、解码器和暂存分配计峰值，之后才创建设备执行。可复用的媒体条件特征以处理后的输入身份、模型、布局、数值配置和权限范围为键。

**准备结果查询。** 保留按值返回的 `KSResources` 布局。C 接口另提供 `ks_chat_resources` 与按输入顺序、从零编号的 `ks_media_resources`。C++ 在 `PreparedRequest` 上调用 `chatResources()` 和 `mediaResources(index)`，Swift 读取 `chatResources` 和 `mediaResources` 数组。非聊天任务及越界索引返回零值。输出预算取显式值，省略时取 4096 与剩余窗口的较小值。状态估算和媒体工作区已计入总预留，不能再次累加。

媒体明细报告定向后的源尺寸、合并后网格、源采样帧数、时间组数和视觉词元数。C ABI 新增 `ks_media_format` 和 `ks_media_timestamp_us`，保留原资源结构布局。C++ 通过 `mediaFormat` 和 `mediaTimestampUs` 查询，Swift 通过 `mediaFormats` 读取。格式描述实际解码后的四通道 BGRA8-sRGB 光栅。视频报告解析后的半开区间和源呈现时间戳，单位为微秒，排除窗口重叠和补帧。输入像素按每次媒体出现的源采样帧计，重叠窗口和末尾补帧不增加该项。解码字节预算按每个时间组两个光栅槽计。给 Swift 推理验收设置 `KS_TEST_RESOURCE_VIDEO` 指向 64×64、每秒一帧、共三帧的 MP4，可核对图片与重叠视频的合并预算。

### 本机语音识别与合成

**已实现。** C++ 以 `Model::openSpeech(executable)` 打开本地语音后端，传入 KernStride 可执行文件的路径。同目录的 `ks_speech_worker` 是独立的 Swift 进程，使用 Speech 和 AVFoundation，不请求麦克风权限，不下载语音资源。语言用 BCP 47 标记，默认 `zh-CN`。Apple 合成、离线识别与 Qwen3-TTS 克隆的参考音频自动转录匹配语言标签时忽略大小写，指定音色的名称和 ID 仍精确匹配。缺少对应资源或指定音色时返回错误。HTTP 服务须显式开启语音端点，文件由服务接收后写入私有临时目录。

- **准备与接纳。** 识别将输入复制到请求私有目录，限制为 128 MiB、10 分钟、8–96 kHz、单声道或双声道。准备时探测格式和帧数。C++ 和 Swift 通过 `audioFormat` 查询识别输入的采样率、声道和帧数，`resources` 报告内存估算。合成时固定音色标识。执行时复核准备结果。一次性许可不使用会话 ID，进程内只接纳一个执行中的语音任务。共享账本预留 256 MiB 宿主工作区，识别另按源帧数计入各声道 FP32 和每帧 8 字节暂存。系统服务管理模型内存，预留值是估算，完成事件的 `worker_peak_rss_bytes` 仅计工作进程。
- **识别。** `SpeechTranscriber` 使用本机已安装的语言资源，`SpeechAnalyzer` 消费音频文件。每个最终分段发布 `speech.segment`，含 `text`、`start_us`、`end_us`，以音频起点为零。按顺序拼接各段得到 `speech.completed.text`。无语音时允许返回空转录。
- **合成。** `AVSpeechSynthesizer` 接受最多 8192 字节的 UTF-8 文本，按名称或标识选择本地音色，语速取系统默认值的 0.5–2 倍。每个 `speech.audio` 事件含单声道 `pcm_s16le` 的 Base64 数据 `audio`、`sample_rate`、`channels`、从零开始的 `start_frame` 和 `frames`，每块最多 4096 帧。系统合成采样率取决于音色，范围为 8–96 kHz，段内保持不变。流式返回与 WAV 写入前均校验格式、声道、采样率、连续帧号和 Base64 数据，每帧须对应两个字节。异常音频报告 `invalid_speech_audio`，丢弃该块并释放预留。指定文件时由 C++ 逐块写入目标目录下的临时 WAV，校验总帧数、回填头部并独占发布，调用方只收到包含 `wav` 路径的完成事件。
- **背压与取消。** C++ 按 `next()` 拉取事件，工作进程通过有界本地套接字写入。消费暂停时写入端受缓冲容量限制。取消或销毁未完成任务时结束工作进程，清理未发布文件并归还预留。成功只发布一次 `speech.completed`。

#### Qwen3-TTS 预设音色与声音克隆

**已实现。** 选择本地 Qwen3-TTS 12Hz 1.7B 快照时，C++ 通过 `Model::open(executable, checkpoint)` 打开模型，Swift 使用 `KernstrideRuntime(executable:checkpoint:)`。模型描述列出变体、音色和克隆模式。主模型 BF16，内置 `speech_tokenizer/` 编解码器 FP32。校验两组 Safetensors 的张量、位宽和组件清单，并行计算摘要，按主模型、编解码器的固定次序绑定身份。准备、启动和完成时复核文件身份。CustomVoice 由 C++ 直接校验语言和音色并启动模型进程。只有 Base 克隆额外依赖 Swift 音频工作进程。缺少所需组件时明确失败。

| 任务 | 调用方式 | 处理流程 |
| --- | --- | --- |
| CustomVoice | `--voice`、C++ 的 `voice` 或 Swift 的 `.synthesize` | 从配置读取预设音色，默认 `vivian`。按生成进度解码并连续输出 PCM。 |
| Base 克隆 | `--reference-audio`、C++ 的 `referenceAudio` 或 Swift 的 `.cloneVoice` | 在私有目录固定 1–30 秒参考音频，读取为 24 kHz 单声道浮点样本。拒绝无效、静音和非有限输入。预设音色与声音克隆互斥。 |
| 指定参考逐字稿 | `--reference-text` 或 `referenceText` | `icl` 使用参考音频的说话人嵌入、声学编码和逐字稿作为条件。解码后移除参考部分，只发布目标语音。跨语言合成时建议显式提供参考原文。 |
| 省略逐字稿 | 只提供参考音频 | 若本机装有目标语言对应的离线识别资源，先在工作进程内转录，再执行 `icl-auto`，参考转录不对外发布。无对应资源时使用 `x-vector`，只注入说话人嵌入。完成事件返回实际模式。 |

所有模式以原生语速输出 24 kHz 单声道 PCM 或独占发布 WAV。首批解码 4 个声学帧，之后每批最多 8 帧，解码器按请求保留 Transformer 全前缀 KV，前置卷积保留最近 2 帧，波形卷积保留最近 16 帧。每帧对应 1,920 个采样点。仅发布新增部分，结束时交付剩余帧。按主模型及声码器张量的实际布局、展开类型、分配页和各层 KV 宽度估算设备预留。另计 512 MiB 音频分配器缓存和 256 MiB 工作区，按设备实测复核。同一模型在语音槽内复用独立进程和权重，每次重建请求状态并重置随机数种子。空闲时按设备实测量和 256 MiB 主机预留计费。切换模型或切到系统语音时回收空闲进程，取消和失败也回收进程。参考音频和声纹限于当前准备对象。

**执行。** Metal 构建将音频内核编入统一的 Metal 库。Swift 工作进程只做格式检查、参考音频重采样和可选的离线识别。C++ 加载本地词表与权重，组织文本、音色和声学码本嵌入，在 CPU 侧采样。Metal Tensor 以 BF16 矩阵视图执行 Talker 和 Code Predictor 投影，使用 FP32 激活和归约。Talker 逐帧保留 KV，Code Predictor 在每帧开头重置位置，依次预测其余 15 个码本。Base 通过频谱、梅尔滤波、ECAPA 说话人编码器和可选的 Mimi 编码器生成参考条件。音频卷积、归一化、因果注意力、统计池化和残差向量量化使用通用 MSL 内核。运行时描述的后端标识为 `metal-tensor`。

**验收。** 运行 `sh tests/generation/speech.sh BUILD_DIR CUSTOM_VOICE_DIR BASE_DIR`。用合成语音作参考，检查音色选择、跨模型拒绝、参考元数据、音频帧连续性、显式和自动逐字稿的回读。另用两个不同参考声音合成相同内容，将说话人嵌入余弦相似度与交叉配对结果比较。该指标仅作模型内部诊断，转录一致性单独验收。

**离线逐层验收。** `ks_tts_audit` 单独构建。可选的 Swift 参考工具在独立目录中插入采集点，需要本地 Qwen3TTS 源码及其 Xcode Release 依赖。以下变量使用绝对路径，`AUDIT` 指向尚未创建的私有目录。目录内包含语音和声纹数据，测试后清理。

```sh
cmake --build "$BUILD" --target ks_tts_audit
bash tests/generation/tts_reference.sh "$TTS_SOURCE" "$DERIVED_DATA" "$CHECKOUTS" "$AUDIT"
(cd "$AUDIT" && ./reference "$MODEL" "$WAV" && "$BUILD/ks_tts_audit" "$MODEL")
```

两端使用相同权重、固定嵌入、参考 PCM 和码本，分别比较预填充、带缓存的单步预测、声纹、声学编码和波形。参考工具默认按 12Hz 快照设置解码 RMSNorm 的 ε 为 `1e-5`，按实际宽度 2 处理前两次步幅 2 的转置卷积。另在新目录以 `TTS_CHECKPOINT_CONFIG=0` 构建原始参考，运行审计时追加 `--raw` 可报告共同前缀误差。长度不符时返回失败。完整验收要求码本逐项相同，浮点余弦相似度大于 0.99999，相对 L2 误差上限分别为文本投影 0.004、梅尔频谱与声纹 0.001、其余 0.0002。分块 PCM 与整段参考的最大绝对误差须小于 0.0002。

数值采集和性能测量分开。各阶段单独预热后统计五次同步墙钟中位数，单位为毫秒。逐层计时在采集点同步，首层包含上一个采集点之后的准备工作，不能将各层计时相加作为端到端延迟。

### Qwen-Image 2.1

**已实现常驻模型与单次图像任务。** 使用本地 `Qwen/Qwen-Image-2.1` 或 `mlx-community/Qwen-Image-2.1-MLX-4bit` 快照，覆盖文生图、基于有序条件图像的编辑，以及模型支持的 RGB/RGBA 图像输出。运行时使用 C++ 与纯 Metal。工作区的 Diffusers 管线仅作独立的外部验收参考。模型权重由调用方提供本地快照，分发包仅包含引擎。 [官方模型卡](https://huggingface.co/Qwen/Qwen-Image-2.1) · [官方组件索引](https://huggingface.co/Qwen/Qwen-Image-2.1/raw/main/model_index.json) · [Diffusers 管线](https://huggingface.co/docs/diffusers/main/api/pipelines/qwenimage21)

1. **装载。** 读取 Diffusers 组件索引，校验 Qwen3-VL 编码器与处理器、单流 DiT、VAE、FlowMatch Euler 调度器及其权重分片。以组件类型、配置和张量形状匹配实现。整套组件的快照身份进入图计划键、缓存键和验收清单。
2. **条件编码。** Qwen3-VL 处理器将提示与可选的条件图像转换为联合条件序列，编码器生成条件特征。编辑路径使用 VAE 编码条件图像并构造条件潜变量。校验图像顺序、色彩和 alpha 处理、条件位置与注意力掩码，适配器报告实际处理后的输入及输出尺寸。
3. **去噪。** DiT 用分块因果注意力更新目标潜变量，FlowMatch Euler 按生效的 sigma 序列迭代。步序由显式日程、模型日程和请求步数按此顺序决出。每个生效的形状和数值配置编译一次 Metal 计划，步间复用缓冲，潜变量留在设备，按已提交步报告进度和检查取消。条件 KV 若满足当前模型规定的跨步不变条件，可在该次生成中复用。记录实际缓存模式，正负条件分支分别持有各自的缓存。
4. **产物。** VAE 解码潜变量，按输出合同转换并编码 RGB 或 RGBA PNG，随完成结果报告实际尺寸、色彩与 alpha 类型、种子、sigma 日程、后端和执行配置。

通用 Metal Tensor 层复用矩阵乘、张量视图和已有归约，补齐分块注意力、轴位置编码、归一化与条件调制、VAE 所需的卷积与上下采样。Qwen3-VL 的处理规则、组件映射、噪声调度和模型拓扑由模型执行器负责。量化或切片等执行配置分别声明精度和内存合同。

CLI 的文生图和编辑入口使用同一套执行链路，编辑按出现顺序读取可重复的 `--image`。

```sh
kernstride image generate /path/to/Qwen-Image-2.1 \
  --prompt "夜雨中的霓虹招牌" --width 1024 --height 1024 \
  --steps 40 --seed 42 --output /path/to/new-image-output

kernstride image edit /path/to/Qwen-Image-2.1 \
  --image first.png --image second.png --reference-resolution 512 \
  --prompt "把第二张图的花放进第一张图的花瓶里" \
  --width 768 --height 1024 --steps 40 --seed 42 --rgba --output /path/to/new-edit-output
```

- 根据组件配置自动识别官方 BF16 或 MLX 4bit 权重。输出宽高需要是 32 的倍数，单边不超过 4096，输出潜变量网格最多 16384 个位置（例如 2048×2048）。调度器仍按模型配置的 8192 个位置标定平移系数，更大的网格沿用同一公式外推。每次编辑接收 1 到 8 张参考图，按纵横比和参考面积缩放，边长取最接近的 32 倍数。默认参考面积为 1024²。视觉编码使用白底合成，VAE 读取 RGBA。缩放使用 Core Graphics 高质量插值，完全透明位置的隐藏 RGB 会丢失。
- 生成和编辑统一使用有序 FP32 Metal VAE 解码，清单的 `vae_backend` 为 `Metal-ordered`。参考图编码仍使用打包卷积及融合归一化。正式生成只读取最终图像，不保存 VAE 中间张量。
- 输出面积超过 512² 像素时自动分块解码。中间层注意力保留全图键值，分数超出线程组容量时按 256 行查询复用设备缓冲。前两个上采样块保持整图计算。其余三块从四分之一分辨率读取 128×128 的核心区，每边最多多读 16 个位置，按真实图像边界裁剪。每块只写回中心区域，末行和末列按实际尺寸写回。清单中的 `vae_tiles` 为分块数，整图路径记为 0。`vae_metal_sampled_peak_bytes` 是 VAE 阶段各批提交前采样的 Metal 已分配字节峰值，包含当时仍驻留的其他资源。
- 默认 40 步、种子 0、无引导。用 `--guidance 4 --negative-prompt "模糊"` 启用独立负条件，未传负提示时使用空串。默认日程依照官方调度器的动态平移及终点拉伸。单步采用 [1, 0]。`--sigmas 1,0.5,0` 直接指定生效日程，含末尾零，覆盖步数。跨引擎比较用 `--noise-f32 FILE` 提供小端 FP32 连续的 [H/16,W/16,64] 初始噪声，上传前舍入到 BF16。默认随机数生成器与 PyTorch 不同。
- 输出目录必须尚不存在，父目录须可写。`image.png` 为 sRGB RGB8，`--rgba` 保留模型生成的非预乘透明通道。原子发布的 `manifest.json` 记录快照内容身份、参考尺寸、条件长度、实际日程、耗时及内存估计。打开模型时按相对路径、文件长度与 SHA-256 建立组件清单，覆盖处理器、编码器、调度器、DiT 和 VAE。准备、接纳、执行和发布时复核文件身份，变化后拒绝使用旧句柄。转换后的权重拥有独立身份。
- [C++ 入口](../include/kernstride/inference.hpp) 使用 `InferenceRequest`，图像请求类型见 [image.hpp](../include/kernstride/image.hpp)。[Swift 请求](../swift/Image.swift) 和 [事件流](../swift/Inference.swift) 一起编译，链接自带 Metal 库的 `ks_inference`。图像模型上下文为 0，原生推理不使用聊天会话 ID。模型持有检查点与分词器，`prepare` 固定条件图、噪声、日程、词元和输出尺寸。`resources()` 返回输入词元数、估计峰值字节、去噪步数、潜变量词元数和参考图数。许可持有预算，过期或重复使用被拒绝。
- `Generation::next()` 与 Swift 的 `events` 按需拉取事件。`image.progress` 含 completed 和 total。生产者在去噪步完成后等待下一次拉取，等待期间让出设备。取消或释放未完成的流会排空执行。成功时唯一终态 `image.completed` 给出 png、manifest、width、height、rgba 和 input_tokens。CLI 仍支持 Ctrl-C。
- [Metal Tensor 派发计划](../src/metal/tensor_dispatch_plan.hpp) 复用通用图执行器的连续槽位绑定。首步记录内核、参数、线程布局和资源偏移，后续步更新时刻嵌入和 Euler 参数，用一个计算编码器重放。每个常驻模型缓存最近一个计划。新请求逐项核对内核与形状，重新绑定私有缓冲区和条件 KV。形状或参数变化时更新计划，跨请求不保留上一请求的激活。清单以 `dit_plan_hit` 和 `dit_replays` 区分跨请求复用与请求内重放。校准或设置 `KS_IMAGE_DIRECT=1` 时逐项直接编码。
- [图像执行器](../src/metal/qwen/image21.cpp) 负责权重、模板、轴坐标、日程与模型拓扑。[Metal Tensor](../src/metal/tensor_image.hpp) 复用已有 BF16 投影和视觉算子，补充带前缀的分块注意力、归一化和调制、旋转、残差重采样、FP32 二维卷积与空间注意力。正负条件各自只预填充一次，去噪步之间保留设备上的潜变量和条件 KV。
- 条件预填充在最后一层写完 KV 后结束。每个去噪步只计算一次时间步调制，CFG 正负分支共享调制向量，各自更新隐藏状态。默认 BF16 投影路径下，行数为 256 的倍数时，DiT 将注意力和 MLP 的输出投影分别与门控残差相加融合，保留投影、门值和乘积的 BF16 舍入。其余行数沿用分步计算。

#### MLX 4bit 与本地校准量化

将上述命令的模型目录换成 MLX 快照即可。三个组件的 `mlx_format` 必须一致。文本、视觉与 DiT 的量化矩阵使用每组 64 个值的仿射格式，每个 U32 从低位起存 8 个权重，组尺度与偏置为 BF16。Metal 内核在线程组内解码权重块，以 BF16 做矩阵乘法、FP32 累加。词嵌入只解码请求用到的行。未量化投影沿用 BF16 路径。VAE 保持 FP32，卷积支持 MLX 的 OHWI 布局。清单中的 `precision` 表示激活精度，`weight_format`、`bits`、`group_size` 标识量化格式。

对于输入和输出宽度为 4096 或 12288、行数至少 1024 且是 512 倍数的无偏置投影，默认路径使用 128×32 的输出块，沿输入通道每次解码 128 个值，分别应用两个 64 元素组的尺度和偏置。每个线程组在 128 行之间复用解码后的权重，每 4 个行块共享同一组列。门控残差在投影写回时相加，SwiGLU 的第二次投影直接更新第一次投影的结果。保留投影、门值和乘积的 BF16 舍入。不能覆盖完整分块时沿用 SIMD 路径。

可选的 C++ 转换器 `ks_pack_image21 SOURCE NEW_DIRECTORY` 在离线阶段为 32 层 DiT 生成 `panel32-v1` 快照。输出目录必须不存在。新目录保存完整的 transformer，其他推理组件通过绝对符号链接复用源快照，使用期间需保留源目录。生成或编辑时直接传入新目录。运行时校验布局标记、形状、类型及原权重是否已替换，生成清单记录 `mlp_layout`。

BF16 的 Gate、Up、Down 按 `[N/32,K,32]` 存储。Q4 G64 仅转换 Gate 和 Up，按 `[N/32,K/128,64,9]` 存储 U32，每组前 8 个字保存原始编码，末字低、高半字分别保存 BF16 尺度和偏置。Down 保持原布局。两种快照都不增加权重字节数。短前缀和非整块输入从相同的权重面板加载，完整块由 MPP 计算，无需常驻另一份权重。

DiT 去噪的默认密集注意力内核 `dense4` 每组处理 4 条查询，按原顺序成对读取键和值。若这两行都没有提高任何一条查询的最大分数，就跳过对旧结果的缩放。若最大值改变或前缀末尾只剩一行，则逐行更新。查询投影读取完归一化输入后，旋转位置编码可以复用这块暂存空间。

仅在显式设置 `KS_IMAGE_MMA=1` 且密集查询行数为 32 的倍数时，实验路径使用 Metal Performance Primitives（MPP）矩阵乘。每个线程组内的 4 个 SIMD 组各处理 8 行查询，按 32 行一块先计算条件 KV，再计算图像 KV。完整块直接按行跨度读取设备缓冲区，只有不足 32 行的条件尾块才暂存到线程组内存并掩掉无效行。QK 用 BF16 输入和 FP32 累加，PV 直接使用 FP32 概率和 BF16 的 V，以 FP32 累加，最终写回 BF16。QK 累加和分块 softmax 的归约顺序与 `dense4` 不同，不能用这条路径替代默认路径做逐位回归。

[离线量化工具](../tools/quantize_image21.py) 从官方 BF16 分片生成混合精度快照。先用真实文生图和编辑请求采集输入通道平方和。至少包含一次编辑以覆盖视觉编码器。下例假设 `MODEL` 是官方模型目录，输出目录均不存在。量化工具依赖 Python、PyTorch、NumPy 和 safetensors，推理本身不需要这些依赖。

```sh
KS_IMAGE_CALIBRATE=1 kernstride image generate "$MODEL" --prompt "窗台上的橘猫" \
  --width 512 --height 512 --steps 5 --guidance 4 --output cal-gen
KS_IMAGE_CALIBRATE=1 kernstride image edit "$MODEL" --image cal-gen/image.png \
  --prompt "把背景改为夜晚的城市" --reference-resolution 256 \
  --width 256 --height 256 --steps 3 --output cal-edit
repo="$HF_HOME/hub/models--Synomancer--Qwen-Image-2.1-KS-Q4"
revision=$(uuidgen | shasum | cut -d ' ' -f 1)
snapshot="$repo/snapshots/$revision"
python3 tools/quantize_image21.py "$MODEL" "$snapshot" cal-gen/moments.tsv cal-edit/moments.tsv &&
  mkdir -p "$repo/refs" &&
  printf '%s' "$revision" > "$repo/refs/main" &&
  hf cache list --revisions
```

该示例为新模型创建本地快照，生成的版本号只用于本机。已有缓存可向 `kernstride image generate` 或 `kernstride image edit` 直接传入 `Synomancer/Qwen-Image-2.1-KS-Q4`。指定历史版本时传入完整快照目录。

工具用输入通道均方根加权，按采样相对误差排序。文本编码器和 DiT 分别预留最多 1% 的可量化参数保留 BF16。其余组从最小值和最大值初始化，进行两轮加权最小二乘拟合，选择误差最小的候选。嵌入按均匀权重处理。`quantization_report.json` 记录保留矩阵、量化数量、张量字节数及拟合前后的组误差总和。该误差只衡量权重重建。实际画质需要用独立提示词和编辑输入验证。

## 常驻推理运行时

**已实现。** Server 在主机端分词和检查容量，按会话轮转申请独占槽位，接纳时将已编码输入交给 worker 选择快照，原子消费许可后开始恢复与生成。每个进程独立持有权重映射、设备会话、可写状态和视觉特征 RAM 缓存。语言前缀快照由同一服务的 worker 共享。单个 worker 失效不影响其他 worker。默认上限为 2 个会话，`--sessions` 可设 1–8。接纳等待上限为 120 秒。可选的 `X-KernStride-Session` 头用于同模型写请求互斥和槽位选择，缓存复用仍须完整匹配实际历史。通过 `ps --json` 查看队列、内存预留和会话状态。 HTTP 语言、图像和语音请求共用接纳队列。槽位占用时允许其他可运行任务先行，资源释放时通知等待者。断连或超过排队时限时移除请求。服务执行时限和排队时限分开计算。

**已实现。** `--memory-mib` 指定服务总接纳预算，默认取物理内存的 75%。共享快照池只计一次。若申请的 RAM 快照池加共享头部达到或超过总预算，则禁用该池。模型准入、worker 和 `ps` 均以映射后的实际容量为准。冷启动按模型、KV、索引、恢复副本、视觉缓存和推测解码配置预留。首个请求完成后用 Metal 设备分配实测值替代设备预估，主机侧仍按估值预留。单会话超预算返回 503，多个请求合计超预算时回收空闲槽或等待。预留值不能用作实际峰值测量。

**已实现。** `--device-memory-mib` 设置所有 worker 的 Metal 分配合计上限，默认等于总预算，不能超过总预算。在跨进程锁内按申请字节预检缓冲区，分配后用 `currentAllocatedSize` 复核，设备预算预检失败和分配后复核超限均返回 503 `device_memory_limit`，复核失败立即释放分配。语言和 Qwen3-TTS worker 主动报告失败或断开时，若对应槽的账本记录了设备拒绝，服务返回 503 `device_memory_limit`。媒体 HTTP 接口保留运行时的结构化错误码。`ps --json` 的 `device_bytes` 为最近采样的分配量，`device_peak_bytes` 为各槽位采样峰值，`denied_bytes` 为被拒分配大小。语言槽在模型驻留期间读取当前 worker 的拒绝记录，失败关闭后保留关闭前的值，复用槽位时不继承旧值。采样点包括缓冲区分配、就绪和请求完成，不覆盖驱动内部瞬时峰值，也不等同于系统物理驻留量。

**已实现。** 本地运行时的 8 个语言槽、1 个图像槽和 1 个语音槽共用内存账本，图像和语音任务各自一次只接纳一个。图像接纳同时核对总预算、设备预算和已有任务预留。GPU 资源按实际分配复核。各进程通过区间锁在视觉编码、prefill 块、decode 或推测验证轮、图像编码批次、去噪步和 Qwen3-TTS Metal 命令批次边界交接设备，等待事件消费时不持锁。范围限于同一个宿主及其 worker，独立启动的 CLI 进程各有自己的预算。

**已实现。会话接纳轮转。** Server 和本地语言运行时按模型摘要与会话标识分组，组内按入队顺序处理。每接纳一个请求，将该组其余等待者按原顺序移到队尾。若上次接纳的命名会话又有新请求，优先让其他可运行的会话获得一轮。跳过正在写入的会话和已到期的请求，允许其他会话使用空闲槽位。匿名 HTTP 请求各自占一轮。轮转发生在请求接纳边界，不抢占在途计算，也不绕过内存预算。取消或断连只移除对应等待项。`ps --json` 的 `admission_policy` 为 `session_round_robin`。

内存预留暂时失败时，该请求让其他会话或模态尝试接纳。释放预览工作区、卸载驻留语言模型或回收空闲 Qwen3-TTS 进程时立即结束内存退避并唤醒等待者。按标签卸载、空闲到期、会话重置和内存回收均遵循此规则。未释放资源的无关操作不提前结束退避。内存预留失败后最多等待 100 毫秒再试，期间无关通知不延后原重试时间，剩余等待仍计入内存等待。同一命名会话的后续请求不能越过它。等待期间若已有三次其他请求获准，该请求在槽位可用时获得优先权，直至成功、取消或超时。单请求超出硬预算时直接拒绝。

**已实现。HTTP 请求时限。** Responses、Chat、原生视频及独立图像和语音请求可分别指定以下请求头。值为十进制整数毫秒，重复、为空、越界或带单位均返回 400，`error.param` 指明对应的请求头。模型解析、分词和媒体预检在入队前完成。

| 请求头 | 范围及默认行为 | 到期处理 |
| --- | --- | --- |
| `X-KernStride-Queue-Ms` | 1–120000，默认 120000，从申请接纳起算 | 返回 429 `queue_timeout`，不占用执行许可 |
| `X-KernStride-Service-Ms` | 1–3600000，默认不另设整次执行时限，从接纳成功起算 | 在启动和 worker 通信边界检查剩余时间。超时返回 504 `service_timeout`，已开始的 SSE 发送协议错误。已启动的执行失败后丢弃该 worker 的可写状态，释放预留 |

服务时限覆盖装载、预热、前缀处理和生成。预填充重试沿用首次接纳的服务截止时间。重新排队时由先到的截止时间决定错误类别，服务时限先到或同时到返回 504，队列时限先到返回 429。同步文件操作和向客户端写出数据可能推迟超时报告，客户端连接仍有独立的 I/O 超时。验收使用两个槽位，同时提交同一会话的写请求与另一会话的请求，核对后者能独立接纳、前者排队超时、执行超时后可以重新申请并正常生成。

### 生命周期与恢复

通过 `sh tests/generation/management.sh build "$QWEN4_OQ4E"` 在隔离目录检查模型登记冲突、编码标签、离线配置、超时诊断、状态查询和按标签卸载。单独构建 `ks_runtime_release` 后运行 `build/ks_runtime_release "$QWEN4_OQ4E"`，使用模型分词器和模拟的设备拒绝记录，检查槽位释放后的内存重试和诊断值。可追加 CustomVoice 快照目录作为第二个参数，使用实际语音计划模拟任务完成，检查在途保护、空闲回收和最后一个模型引用释放后的重试。该测试还会注入设备拒绝与异常音频回执、模拟启动失败并检查停机边界，不执行语音合成。

运行时公开 `loading → warming → ready` 的状态与阶段进度，按需进入 `idle`、`recovering` 或 `failed`。新请求可以触发装载，只有 `ready` 才为生成分配执行资源。状态包含已生效模型身份、能力、实际容量和最近失败阶段。失败槽释放资源后保留模型名、身份、容量和失败阶段，直到槽位再次接纳请求。空闲释放先确认无在途命令，再释放可重建计划和空闲状态。

| 故障 | 处理 |
| --- | --- |
| 请求格式、能力或上下文校验失败 | 在占用会话资源前返回对应错误。 |
| 单请求数值异常 | 若后端可以证明异常只影响该会话，丢弃本步候选状态并使该会话失效，保留已确认的其它会话。 |
| Metal 命令失败或共享状态不可信 | 沿用[命令完成及故障隔离](#metal-命令完成与故障隔离)，回收受影响执行上下文，再重建并复验就绪状态。 |
| 暂时内存不足 | 报告等待原因和资源估计，按预算等待或拒绝。 |

**已实现。** 语言 worker 的启动、编译或预热遇到进程退出、启动不可用或传输超时，先回收旧进程并清除失效的设备计量，保留接纳预留。最多额外尝试两次，分别等待 100 和 200 毫秒，受请求服务时限约束。`ps --json` 提供 `recovery_attempts`、`recovery_stage` 和 `recovery_reason`。启动重试耗尽后，响应及槽位的 `failure_code` 均报告 `worker_recovery_exhausted`，`recovery_reason` 保留触发重试的原因。模型身份变化、配置或预算错误直接失败。HTTP 纯文本贪心请求在固定前缀后、收到第一个生成结果前遇到 worker 读端断开时，可在原服务时限内重新接纳一次。重试须复核产物身份，禁用于媒体、采样、验证采集及完整 logits 审计。显式执行错误、超时和取消不重放。首个正文或推理事件对外发布、工具调用交给执行方或派发结果变成未知，任一条件成立即停止自动重放整次请求。已经发布部分内容的请求以明确的流错误结束。工具执行及续生成按[工具重试边界](#工具重试边界)处理。停止服务时先关闭接纳，语言、图像和语音在途请求共享 5 秒排空期，到期后取消剩余请求并报告 `shutdown`。客户端断连和更早到期的服务时限仍生效。默认诊断记录请求 ID、阶段和资源数据。HTTP 在 `X-Request-ID` 返回服务端生成的标识。语言请求的接纳、前缀查找与恢复、首词、解码、重试和执行耗时日志沿用同一个 `request_id`，完成日志另列协议的 `response_id`。含正文的复现材料由调用方明确开启并限制留存。

**就绪与恢复判定。** 进程存活、端口可连接和模型就绪是三个独立条件。恢复期间状态查询应能返回失败阶段和恢复进度，生成请求在重新就绪前返回 503。模型文件损坏、配置不支持等确定性错误直接进入 `failed`。可恢复故障先隔离旧执行上下文，再按有上限的退避策略重建，超过重试预算后停止。语言 worker 通过共享内存同步执行命令和批宽。失败时日志和 `ps --json` 的 `sessions` 保留模型身份 `identity`、阶段 `failure`、命令 `command`、批宽 `batch_width` 和错误类别 `failure_code`。非批处理的缓存操作批宽为 0。恢复服务与重放用户请求分别判断〔1〕〔3〕。

### 内存接纳与 prefill 调度

1. **准备。** `Model::prepare(request)` 使用已解析的模型配置、模板和 tokenizer 生成不可变的 `PreparedRequest`，计算实际输入词元数。它可以在没有推理会话时执行，且只使用主机侧请求准备所需资源。此阶段校验角色、能力、模板和请求上限。
2. **接纳并预留。** `Runtime::admit(prepared, target)` 为目标分配独占的可写会话租约，记录现有会话的 ID、代际与已提交位置，或为新会话分配逻辑 ID 和初始代际。运行时在同一次接纳中锁定模型身份、生效配置、恢复位置和所需快照租约，按实际分配粒度预留只读权重、固定工作区、KV 与递推状态、验证暂存和恢复工作区，已有资源只计一次。执行许可持有准备结果的身份、会话租约、快照和预算。目标会话已有未消费许可或在途生成时，其他请求等待并在取得租约后重新计算可复用前缀。容量不符、队列取消或预留失败时释放临时租约，已提交状态保持原样。
3. **执行。** `Runtime::begin(prepared, permit)` 复核许可的身份、会话代际、已提交位置与有效期，原子消费这份一次性许可，将租约转交给生成操作，再通知已接纳的 worker 消费同一份已编码输入。许可绑定的目标变化、快照失效或预算改变时重新接纳。取消、创建失败或许可到期时归还未使用的预留，在途资源在命令完成后回收。有界并发按模型支持的批宽切分长 prefill，在安全批次边界与 decode 轮转。

内存压力下优先回收空闲工作区和未被引用的缓存。数学配置和 KV 格式由调用方选择，调度器使用队列和内存预算控制接纳。语言槽在 `ps --json` 分别报告 `queue_ms`、`memory_wait_ms` 和从激活到结束的 `execution_ms`。等待许可消费的时间不计入执行。

语言许可在接纳时启动或复用 worker，固定 live、RAM、SSD 或 cold 恢复点。在复制 RAM 快照或读取 SSD 快照正文前，按候选长度预留超过基础恢复预算的字节。同时持有的候选合并计费，预算不足时跳过候选，保留有效缓存。管理通道记录 `pinned_source`、`pinned_position` 和 `pinned_bytes`。仅状态格式不兼容时允许重新申请严格更短的前缀，禁止静默替换已批准的恢复点。未激活的许可取消、到期或关闭时通知 worker 释放副本。默认有效期 60 秒，`ks_admit_for` 可指定 1–60000 毫秒。并发调用 `ks_begin` 只允许一次成功。Swift 任务取消在排队和激活期间调用 `ks_cancel_prepared`，取得生成句柄后调用 `ks_cancel`。

单次图像或语音任务使用请求级的可写执行资源，沿用一次性许可的获取、消费和释放规则。任务按去噪步、解码块或模型定义的安全边界让出设备，文本会话原有的状态位置和复用规则继续适用。

**调度示例。** 长提示按已接纳的块执行，在块边界让等待中的解码继续。对可提前提交草稿的 DFlash2 轮次，先写完两段共享的宿主输入，再提交草稿。GPU 执行草稿时，CPU 可编码验证段，但不得改写 GPU 正在读取的输入。验证段构建失败时等待已提交的草稿完成，丢弃本轮候选并释放租约。整轮计时从草稿开始到验证提交完成，重叠区间只计一次〔1〕。

### Streamed Experts

**已实现。** Qwen4 Metal oQ4e 和 8bit 可显式启用固定预算的专家槽池，从 checkpoint 按需读取路由专家权重，覆盖普通生成、MTP 和 DFlash2 的主模型执行。两种推测解码分别使用各自已有的草稿与验证合同。共享专家和非专家权重保持常驻，默认使用全驻留路径。本节管理不可变的模型权重，KV 和递推状态按 [SSD 持久缓存](#ssd-持久缓存) 的合同管理。

路由专家要求 40 层、每层 256 个专家且同一矩阵各平面位于同一分片。`serve --expert-cache-mib` 按单个专家向下取整，最多 10,240 槽。每 256 槽占用 oQ4e Q4 G64 的 432 MiB 或 8bit Q8 G64 的 816 MiB。所有层和语言 worker 共用一个 LRU 目录。先保留本层命中，再为缺失专家选择空闲槽或最久未使用的槽。各 worker 直接映射同一组 gate、up 和 down 缓冲区。跨进程设备锁覆盖路由、槽位更新及 GPU 消费。写入前使目录失效，三路读取与重排全部成功后发布。身份变化或进程在写入时中断会使下一请求重建目录。每个语言 worker 默认另预留 4 MiB 读盘暂存，启用 `--expert-pipeline` 后预留 26 MiB。默认串行装载，加 `--overlap` 时将完整 tile 按命中状态分组，先提交共享与命中计算，在缺失组首次派发前等待装载完成。

每行最多路由到 8 个专家。Native 至少需要 8 槽，MTP 预留 72 槽，DFlash2 至少需要验证行数的 8 倍。少于 256 槽时，预填充块宽不超过槽数除以 8 的整数部分。`--prefill-rows` 可显式限制预填充宽度。有效宽度参与缓存身份，逐位对照须让全驻留与流式执行采用相同分块。

语言槽统计命中、跨进程命中、缺失、逐出、成功读取的逻辑字节、装载耗时与等待装载完成的耗时。装载与等待可重叠，逻辑字节包含文件系统缓存命中。共享区以 `shared_expert_bytes` 单独报告。 `expert_worker_disk_bytes` 记录装载区间内 worker 进程的磁盘读取增量，不能据此推断物理 SSD 流量。`expert_overlap_ns` 取独立 GPU 命令与宿主读取及重排区间的交集。采样失败时分别累计 `expert_disk_unavailable` 和 `expert_gpu_unavailable`。`expert_staging_bound` 是暂存上界。

#### Metal 图资源绑定

流式执行计划只向路由专家算子绑定槽池缓冲区和本次派发的槽表。完整专家张量在装载层只保留分片索引与只读文件引用，构图和预热都走同一槽池装载路径。模型内存预留以槽池、槽表、读盘暂存及重排工作区的实际分配为准，计入同时在途的峰值。流式请求的故障恢复保持原预算，预算不足时按接纳策略等待或返回错误。切换全驻留须由调用方显式选择并重新接纳。

#### 槽位、读取与逐出

- **槽位。** 模型装载层按模型产物身份、层号、专家 ID 建立到 checkpoint 分片区间的索引。gate、up、down 的量化码、尺度和偏置组成一个完整的专家槽，按位宽、分组和物理布局划分可互换的槽池。槽表记录物理槽号与代际，提交给 GPU 的表在其消费者完成前保持不可变。槽池、读盘暂存、槽表和图工作区按实际分配粒度计入内存接纳，模型级分配只计一次。每种布局的槽池须容纳已启用批宽下单层可能同时选中的全部不同专家，读入暂存按有界分批预留。低于下限的配置在预检时报错。调度器一次预留本层全部命中与缺失所需的槽位，数量不足时整层等待，避免多个会话各占一部分槽位后相互等待。
- **按需读取。** GPU 完成路由后，宿主读取专家 ID 并去重。命中槽取得租约，缺失专家占用空槽或可逐出的槽。仅从只读 checkpoint 读取缺失专家的区间到有界暂存；校验产物身份、区间和读入长度，按全驻留路径的布局重排，保持量化码和系数的位模式。只有读取与重排成功、对应 Metal 写入完成后，槽才进入可复用状态。取消或失败的半成品不得命中；已经提交的命令和读盘任务排空后才释放资源，失败步骤不发布 logits 或推进会话位置。
- **逐出。** 优先使用空槽，固定预算用完后，从没有待写入或在途 GPU 读租约的槽中逐出最久未使用的槽。重用前取消旧映射并推进代际，旧指令和异步完成回调只能访问各自代际。槽内权重来自只读产物，逐出无需回写。正在加载和本步仍需消费的槽保留到各自最后一个消费者完成。

#### 与 GPU 计算重叠

路由结果发布后，GPU 用冻结的命中槽表计算同层已驻留专家和共享专家，SSD 读取缺失专家到独立暂存。槽表与权重写入区域须和并行 GPU 访问区域隔离，共享缓冲区按缓存行隔离。缺失专家用独立的槽表，在读盘和写入对应槽的重排完成后执行。资源寿命由命令完成事件约束，最终合并等待命中、缺失和共享专家的输出。命中与缺失分批派发时，保留每个专家的 tile 形状、归约与舍入顺序，输出回填原逻辑路由槽，由原内核按原路由槽顺序合并。串行流式对照使用同一计划，把命中计算排在读盘和重排之后，以单独测量重叠的影响。

**分批装载。** 一次读取放不下所有缺失专家时，保留整层槽位预留，按暂存容量分批读取和重排。前一批的重排与后一批的读取只有在暂存区域独立时才能重叠。暂存只有一份时须等前一批消费完成〔1〕〔3〕。

**已实现。** `--expert-pipeline` 在 gate、up、down 三个投影上各使用两块独立暂存，每块最多容纳四个专家。缺失数超过四时，下一批读取可与当前批重排并行。任一投影失败时，等待在途任务结束，整份槽位目录保持无效。`--overlap` 单独控制主机装载与已命中专家的 GPU 计算重叠。

**预排文件。** `kernstride pack-experts MODEL --output DIR` 在私有目录按模型产物清单摘要、布局版本、层、投影、量化位宽和单专家长度生成 120 个文件。每个文件包含 256 个专家的校验表和预排数据。`serve --expert-pack-dir DIR` 也能按需填充，首轮有额外写入成本。源权重保持只读。冷读核对记录身份及 SHA-256。缺失、短读或摘要不符时从源权重重建，先写数据再写摘要。同一进程内，校验过的记录在设备号、文件号、长度、修改及状态时间均未改变时可直接读入槽位。直读后再核对文件，变化时中止提交。`expert_packed_planes` 按投影计数，三个平面全部命中对应一次专家装载。预排文件由使用者管理，独立于前缀缓存配额和 `clear-cache`。

### 前缀复用与状态发布

**已实现。** Metal 文本 Server 在槽位内复用活跃前缀，跨槽位共享不可变 RAM 快照。共享区仅由本次服务继承的描述符访问。写入前使覆盖范围内的旧记录失效，写完才发布长度。读取时持有跨进程锁，校验身份、媒体与词元前缀，将命中内容复制到私有内存后释放锁，再恢复设备状态。`shared_ram_bytes` 表示池容量，`ram_hits` 统计共享池命中。末词之前有至少 16 个词元时，保留这段前缀的不可变快照。长输入每到 16K 边界且后续仍有至少 2K 词元时，也尝试保存快照。恢复时在活跃状态、RAM 与 SSD 中选择最长的完整匹配，重新消费剩余输入。内存按字节和最多 32 条双重限制逐出。快照包含有效的 QSA KV 与索引、GDN、PLE 和所选草稿状态，恢复后从前缀重建 N-gram 和 Lookup 历史。

**已实现。** 独立并发会话持有独占写租约。同一授权范围内的会话可以从身份相符的不可变 SSD 快照恢复，各会话持有独立的可写状态。历史回退、分叉和磁盘恢复共用下述位置规则。

混合视觉前缀按有序 token 与媒体段共同匹配。每个图像或视频帧组段绑定其实际视觉输入、占位范围、网格和三轴位置。原始文件摘要继续绑定输入租约，视频采样清单保存在处理计划中以供复现。媒体替换、重排或采样策略变化时，复用上限是首个不匹配 token 或视觉段的起点，以较早者为准。追加媒体时按新请求的完整序列推导三轴位置，核对可复用范围内的实际位置。只在位置、token 和媒体段身份一致时复用已提交状态，再按新计划处理后缀。恢复位置的偏移须与保存状态一致，新的解码偏移随新状态提交。

将视觉特征和语言前缀分别缓存。视觉特征键绑定模态、处理后的像素、实际网格、时间槽顺序与补帧、视觉塔身份及影响视觉计算的处理和数值配置。语言前缀再绑定每次媒体出现的占位范围、生成的时间标记及实际三轴位置。若只有时间标记变化，实际视觉输入和视觉配置相同时仍可命中特征缓存，语言前缀只可复用到首个变化的标记之前。该规则也用于 SSD 恢复。重复引用同一图像可命中视觉特征，每处仍计入其完整的视觉词元和语言状态预算。

#### 多模态快照边界与身份

**已实现。** 接纳时保守预留媒体解码和特征工作区。服务按模型身份、原始内容 SHA-256、模态、采样计划和目标网格，在进程内保存最多 4096 份经过验证的 patch 摘要映射。命中后先匹配语言快照和视觉特征。缺失特征时只对涉及的媒体文件补解码，核对完整计划和各组有效 BF16 字节摘要，排除 NoCopy 文件的页尾填充。不一致时移除映射并终止本次恢复。语言前缀同时匹配实际词元和有序媒体段。视频段另绑定请求区间、完整采样时间戳序列（整数微秒）和帧组序号，避免只依赖模板中舍入到十分之一秒的时间标记。采样计划变化时，语言前缀最迟在该视频首组起点停止复用。已恢复的前缀覆盖的媒体无需再跑视觉塔。其余媒体依次查找 RAM 与 SSD 视觉特征，未命中时才编码。

**已实现。** [媒体租约](../tools/server/media.cpp)在接纳后固定请求的采样计划和已验证摘要副本，在推进会话前再次核对作用域、源文件和摘要。映射被逐出时，已取得的副本仍有效。RAM 快照在共享锁内核对清单与块摘要并复制到请求私有内存，SSD 在目录锁内读取。两者均在恢复前检查媒体边界、网格、游标和位置偏移。混合快照使用 `media-v3`，从实际输入特征计算每段的 FP32 摘要，按消费顺序绑定到媒体身份。恢复时逐段核对位置清单中的摘要，无需读取已覆盖的视觉特征文件。旧版混合快照按未命中处理。损坏的候选不阻止查找更短的有效前缀。若设备在写入前拒绝快照布局，重试时保留已核对的活跃位置，只查找比它更长、比被拒绝快照更短的候选。设备状态已被改写时禁止回用旧游标。周期快照写盘尚未结束时，末尾快照等待前一次写入，避免丢失 P−1。

1. 准备阶段用原始内容摘要、流与采样帧索引、方向、补帧、解码及预处理配置查找已验证的像素摘要映射。接纳前只读元数据，按未命中的峰值或锁定的有效租约预留。映射缺失或解码环境变化时，接纳后重新解码并核对规范化像素摘要，再确定实际命中。映射键保留实际采样时间和源帧索引，排除仅影响语言模板的请求区间边界。语言前缀仍绑定完整计划。预留不足时释放并重新接纳，禁止按暂估命中推进状态。
2. 视觉特征按图像或独立时间组缓存，语言快照保存有序段清单。清单逐段记录模态、特征身份、占位半开区间、网格、时间标记词元和位置计划摘要。键同时绑定授权范围、执行身份、实际前缀词元和已消费段清单。只纳入提交点之前的内容，避免追加媒体使早期快照失效。
3. 16K 周期点或 P−1 落在视觉占位段内部时，选择不超过段起点的最近已提交安全边界。调度器须在经过边界时保存，错过则跳过该点，禁止把后续状态标成较早位置。执行分块可以切段，公开快照只在段外发布。末词为视觉行时从安全边界重放至末行，按[完全命中的首词](#完全命中的首词)运行词表头。
4. 媒体快照使用独立版本，保存 C、`rope_delta(C)`、段清单和草稿配置。除主模型状态外，MTP 校验前一残差和草稿层状态，DFlash2 校验特征环、有效范围及重建的 Lookup 历史。恢复前从新请求重建前缀并核对上述字段及状态块摘要。缺少媒体身份的旧文本条目不得覆盖视觉段。校验失败时尝试更早的安全快照或冷算，禁止只凭相同占位 ID 命中。
5. 视觉特征与语言快照分别设置 RAM、SSD 配额和逐出顺序，共用全局预算。可独立逐出，特征缺失时按需从固定媒体重建。恢复完整的语言前缀无需重新编码已覆盖的图像。清空、权限隔离和损坏回退覆盖两类条目。视觉特征发布和恢复均要求所有数值有限。

#### 提交位置与恢复

设 `P` 为本次完整提示的 token 数（编码后至少一个），`C` 为状态实际消费并成功提交的 token 数。状态 `C` 对应半开区间 `[0, C)`。已选中但尚未消费的最后一个 token 单独处理，只有它被实际消费并成功提交后才推进 `C`。命中还需匹配模型产物、tokenizer、模板、数值执行配置和状态布局版本。

- **同会话追加。** 若 `C < P` 且请求的前 `C` 个位置通过前缀匹配，从位置 `C` 消费后缀，保留最后一个输入 token 给正常 LM head 和首词选择。混合视觉前缀同时核对媒体身份与三轴位置。
- **历史变短或分叉。** 设 `L` 为最长匹配前缀长度，选择实际可恢复且 `R ≤ L` 的最近快照，从其提交位置 `R` 重放后缀。找不到身份相符的快照时，从位置零开始。
- **状态提交。** 快照里的 KV 与模型附加状态必须属于同一提交位置。Qwen4 包含 GDN 递推、卷积、PLE 历史、N-gram 查表所需的前序词元和当前路径所需的 QSA 索引。可以从已提交 token ID 无歧义重建的字段须在消费下一词元前恢复。推测路径的草稿状态须与同一确认前缀对应，或由已确认前缀重建。只有整个提交单元的算子与数值检查成功后，才同步发布新位置、状态和对应输出。草稿拒绝分支与失败暂存不参与复用。

#### GPU 步骤失败与恢复

后端为每个提交单元声明可写状态及其恢复方式。取消与发布在同一提交边界排序，最后发布的位置作为恢复目标。候选写入在独立暂存中，或后端能证明写入未覆盖已提交状态时，失败后丢弃候选并保留已确认的位置。失败、取消或读盘中断发生在原地写入后，而且无法证明旧状态完整时，立即将该设备会话代际标为无效。该代际停止生成和导出快照。排空命令后，重建执行上下文，从最近的可信已提交快照恢复，或按原数值配置重放已确认的 token 和对应媒体。缺少重放所需的媒体或已验证的视觉特征时向调用方报告输入不可用。命令上下文本身失效时，即使旧状态字节完整，也须按 Metal 故障隔离规则重建。恢复期间遵循请求的透明重试边界。

#### 完全命中的首词

当 `C == P` 时，可复用最近一次末行选词结果，前提是它确实对应状态 `P`，且本轮使用相同的贪心选择和约束。该记录给出**提示后的下一词**，提交位置仍为 `P`。要求返回完整 logits 时须有对应的词表结果。当前驻留记录只保存贪心选词，因此启用 `KS_VISION_AUDIT` 时，完全命中也按下述规则重新生成末行。采样请求在温度缩放和 top-p 筛选前逐行记录完整 FP32 logits。即使未设置 `KS_VISION_AUDIT_DIR`，审计也会计算摘要并禁用透明重放。

缺少合格的末行结果时，从可用的 `P-1` 状态正常消费最后一个输入 token 并运行 LM head。更早且身份相符的快照可先重放到 `P-1`。混合前缀的重放从原不可变媒体或身份相符的视觉特征重建同一混合嵌入和位置计划。只有驻留的 `P` 状态时，重置并按常规路径重算。始终以消费位置为准，避免在状态 `P` 上重复消费末词。

**逻辑命中与设备驻留。** 共享前缀只允许读取已提交的范围。即使底层 KV 缓冲区仍有后续字节，分叉请求也只能从匹配边界取得有效 KV、递推和草稿状态。若词元匹配到第 1,024 个，但最近的完整状态只到第 768 个，就从第 769 个重新消费，不能把第 768 个位置的 GDN 状态与第 1,024 个位置的 KV 拼接。恢复后各会话分别追加，旧快照在最后一个读者完成前保持不可变〔1〕。

### SSD 持久缓存

**已实现。** Metal Server 的 SSD 缓存分别保存语言前缀快照（`.ksp`）和视觉特征（`.ksv`）。默认关闭，开启后以用户与工作区等授权范围划分缓存命名空间。工具执行记录和采样器状态由各自的请求或会话管理。

| 环节 | 设计合同 |
| --- | --- |
| 身份与格式 | 清单记录格式与状态布局版本、模型产物与 tokenizer/template 摘要、数值配置、KV 格式、所需草稿身份、已提交位置、实际 token ID 前缀及其摘要。混合前缀另记录有序媒体段、处理器身份、位置计划摘要和提交位置的 M-RoPE 偏移。每个状态片段记录种类、形状、长度和内容摘要。按前缀摘要定位条目，恢复前按同一内存快照规则校验完整前缀身份。 |
| 写入与发布 | 从已提交的不可变快照异步导出，读取期间持有资源租约。写入前预留磁盘空间，在同一卷写临时数据，完成长度和摘要校验，按持久性要求同步后原子发布。索引只指向完整条目，重启时清理未发布的临时文件。 |
| 恢复与回退 | 选取不超过匹配前缀的最新快照，预检身份、目录归属、版本、形状和声明长度。接纳时锁定快照租约，按解码及上传的峰值预留资源，再在有界暂存内读取、校验实际长度和摘要并装载。所有必需状态校验成功后才切换会话位置。旧格式和确认损坏的条目视为未命中并淘汰。临时读取失败或暂存预算不足时保留原文件。重新发布时，只允许原子替换当前用户所有、单硬链接且权限过宽的普通文件。若摘要正确但恢复时发现状态布局不兼容，在原缓存锁内核对清单摘要，只淘汰被拒绝的版本。恢复失败时保留仍有效的会话状态，排空在途工作并归还恢复专用资源，用同一 `PreparedRequest` 针对较早快照或冷 prefill 重新接纳，按同一末词合同完成首词选择。 |
| 配额与回收 | 设置命名空间及全局字节配额、卷剩余空间下限和写入预算。写入预算按请求累计语言和视觉实际写入字节，含文件头及失败前已写入的部分。先按局部配额选取最久未使用的无租约条目，再按全局缺口补选。临时文件占用额外空间，在持锁发布成功后才执行逐出。读取前按当前局部和全局配额检查单个文件大小。扫描过程中只保留最佳候选和正在检查的清单，预留解析树、清单和词元副本空间。装载失败时重新查找更短前缀。磁盘紧张、无法取得预留或缓存被关闭时跳过写入。为用户提供清空缓存入口。 |
| 性能与数值 | 分别记录命中的 token 数、读写字节、校验与上传耗时、后缀 prefill 和首词延迟。视觉 SSD 的读取字节、读取耗时和校验耗时单独计量。用代表性的长会话与重访负载比较冷跑、内存命中、SSD 命中。只有恢复端到端更快并通过承诺的数值验收时，才启用相应恢复路径。 |

**恢复计时。** `restore_ms` 从查找快照到准备好后缀输入，累计每次候选查找和恢复，扣除等待宿主激活租约的时间。`pin_ms` 包含查找、读取和校验，`ssd_read_bytes` 与 `ssd_read_ms` 统计清单、词元及状态块的逻辑读取，`ssd_verify_ms` 统计清单与状态块的摘要计算。`upload_ms` 为会话恢复调用的耗时，含状态校验和上传。上述子项已计入恢复总时长。`suffix_prefill_ms` 和 `selection_ms` 分别记录后缀处理和末行选词，`worker_first_token_ms` 覆盖从查找到选出首词的工作时间。

**跨重启复用。** 按完整快照恢复语言前缀，视觉特征独立查找。即使模型别名相同，KV 精度变化也会使旧语言快照失效。若只改动视频时间标记，采样帧和网格保持不变，且授权范围、执行身份和视觉特征键全部匹配，则可复用视觉特征，从首个变化的标记重算语言状态。磁盘命中仍要计入校验、暂存、上传和剩余输入的计算成本〔1〕〔3〕。

## 本地 Server 模式

**已实现。多模态 HTTP 接口。** 在 `GET /v1/models` 及单模型查询中，独立语音和图像模型的 `endpoints` 数组列出当前可用的 POST 路径。查询未登记的模型返回 404 `model_not_found`，关闭的端点返回 404。各端点共用鉴权和 32 MiB 请求体上限。接受 JSON 对象或带边界的 multipart 表单。媒体类型、头名和参数名忽略大小写，允许分号后省略空格、带引号的参数值及边界后的其他参数。边界长 1–70 字节，允许内部空格，不能以空格结尾。分段头名须为合法的 HTTP token，参数须完整，同一头内重复的 `boundary` 或 `name` 参数、未闭合的引号均返回 400。含方括号或非 ASCII 字符的字段名需加双引号，例如 `name="image[]"`。JSON 文件字段传 Base64，末组未使用的位须为零。表单字段名和文本值采用 UTF-8，文件字段传原始字节。忽略上传文件名，服务负责创建与回收私有文件。客户端断连触发取消。默认一次返回完整结果，`stream=true` 使用 SSE。`ps --json` 的 `media` 分列图像和语音的设备占用、峰值与预留。

| 开关和模型 ID | POST 端点 | 输入与结果 |
| --- | --- | --- |
| `--speech` · `apple-speech` | `/v1/audio/transcriptions` | `file` 和可选 `language`，返回含 `text` 的 JSON |
| `--speech` · `apple-speech` | `/v1/audio/speech` | `input`、可选 `voice`、`language` 和 `speed`，返回 WAV |
| `--tts-model [ID=]PATH` · `qwen3-tts` | `/v1/audio/speech` | 可重复注册 CustomVoice 和 Base 快照。前者用 `voice`，后者用 `reference_audio` 和可选 `reference_text`，语速固定为 1，返回 WAV |
| `--image-model [ID=]PATH` · `qwen-image-2.1` | `/v1/images/generations`、`/v1/images/edits` | `prompt` 及可选 `size`、`steps`、`guidance`、`seed`。编辑支持 1–8 张参考图。JSON 使用 `image` 字符串或数组，multipart 按上传顺序接收重复的 `image` 或 `image[]` 文件字段。两种写法不能混用。单个 `image` 按单图处理，`image[]` 即使只有一张也按数组处理。其他表单字段不允许重复。只接受 `n=1` 和 `response_format=b64_json`。类型、范围或图片解码错误返回具体字段名，单图定位到 `image`，数组元素定位到 `image[i]`。响应为 `data[0].b64_json` 中的 PNG |

图像和 TTS 参数可重复使用，模型 ID 必须唯一。同一登记目录中的服务在运行期间持有媒体 ID 的共享文件锁。语言模型的创建、重新登记和移除均持有同名独占锁，冲突时拒绝操作，其他标签不受影响。移除后保留锁文件，锁文件须为普通文件，不能是符号链接。首次自动登记 Hub 模型时，在获得独占锁后再次检查，保留其他进程已写入的记录。`kernstride stop ID` 释放空闲模型，`kernstride load ID` 或后续请求重新加载，`ps --json` 的 `media_models` 显示加载与占用状态。媒体端点沿用排队和服务时限。回收空闲资源后，语言、图像和语音任务在写入预留账本前复核连接、停机状态和截止时间。媒体排队计时包含接纳期间的资源回收耗时。识别发送 `speech.segment`，合成发送 `speech.audio`（Base64 PCM，流式 `response_format=pcm`），终止事件为 `speech.completed`。图像发送 `image.progress`，最终由 `image.completed` 返回 PNG。开始流式响应后的错误发送 `error`，不重放任务。

**已实现。** `kernstride serve` 在本机常驻，CLI、OpenAI SDK 和 Codex 通过同一服务使用 Qwen4。HTTP 层只负责鉴权、协议转换、流控和取消。服务前端、工具协议、模型登记、媒体计划和 Codex 启动器统一使用原生 C++23，运行时不依赖 Python 解释器。原生 worker 持有一个独占 Qwen4 会话和一份提交前缀。模型、分词、Metal 推理与 CLI 共用 C++ 实现。

**已实现。** 服务进程默认逐词解码。启动时可选 `--dflash2`（模型目录下的 `dflash2/`）或 `--mtp`（模型内置权重）。两者互斥，缺少指定草稿时加载失败。仅 `--dflash2` 可指定 `--verify-rows 4|8|16`，默认 8 行。贪心生成按剩余输出预算验证并提交，非零温度用逐词采样。接纳时优先复用同一登记模型的空闲槽位，其中会话匹配的槽位优先。其次使用空槽，最后才替换其他模型的空闲槽位。预算允许时多个模型可同时驻留。回收槽位会释放对应的活跃状态，身份匹配的共享 RAM 或 SSD 快照仍可用于恢复。

`--cache-ram-mib` 默认 512，`--cache-ssd-mib` 默认 0，`--cache-global-mib` 默认 32768。单张快照上限 4 GiB，卷上至少保留 1 GiB。RAM 与 SSD 可分别设为 0，活跃会话仍能追加。SSD 目录为 `$KERNSTRIDE_HOME/prefix-v1`，按用户、密钥摘要、`--cache-scope`（默认启动目录）、可执行文件、模型与草稿文件摘要、上下文容量和执行模式隔离。首次建立摘要需要读取全部权重。单个后台写任务忙时跳过新的持久化。快照包含原始 token，使用私有目录权限保护，未加密。`kernstride clear-cache` 关闭当前 worker 并清除该服务目录所有作用域的快照。

开启 SSD 缓存后，worker 按发起写入的 `request_id` 汇总前缀和视觉特征的写入。最后一个异步写任务与该请求都结束后输出统计。`ssd_write_bytes` 累计实际写入字节，包含文件头和失败前已写入的部分。`ssd_write_ms` 累计发布耗时，包括校验摘要、等待文件锁、同步和重命名。`ssd_write_success`、`ssd_write_failed` 和 `ssd_write_skipped` 分别统计成功、失败和跳过次数。条目已存在、后台忙或配额不足时计为跳过。

视觉特征的 `--feature-ram-mib` 默认 128，`--feature-ssd-mib` 默认 1024。只有 `--cache-ssd-mib` 大于 0 时才启用 SSD 目录，单独设置视觉特征磁盘预算不会开启持久化。`clear-cache` 同时清除两类条目。

**已实现。** `clear-cache` 同时清空解码摘要映射。服务重启后首次访问媒体需要重新解码验证，仍可复用 SSD 状态与视觉特征。

### Ollama 风格命令行

**本地仓库名解析。** CLI 和嵌入式模型入口先检查现有路径。两段式仓库名在 `HF_HUB_CACHE` 或 `$HF_HOME/hub` 下映射到 `models--组织名--模型名`，校验 `refs/main` 的 40 位小写十六进制版本号后进入对应快照，沿用模型结构和文件身份校验。缺失或损坏时离线报错。语言模型的 `run`、`load` 和 `launch codex --model` 可在本机首次登记仓库名，固定快照路径和默认上下文。登记文件名使用仓库名的 SHA-256，HTTP 请求只能选择已登记模型。`--image-model` 和 `--tts-model` 在服务启动时解析快照。

**登记记录校验。** 按名称查询、装载和运行模型时只读取对应的登记文件。文件必须是普通文件，JSON 各层的键必须唯一，内部 `id` 必须与标签文件名或仓库名摘要对应。完整列表发现错配时报告错误，避免把错放的记录显示为其他模型。HTTP 单项查询对缺失模型返回 404 和 `model_not_found`，对损坏的登记记录返回 503 和 `invalid_registration`。使用 `python3 tests/generation/registry.py build` 可在隔离目录验证这些行为，无需模型权重。

沿用 [Ollama CLI](https://docs.ollama.com/cli) 的命令名和参数顺序，程序名为 `kernstride`。以下命令展示目标用法。第一个终端运行服务，其余命令在另一个终端执行。

```sh
kernstride serve
```

```sh
kernstride create qwen4:oq4e -f Modelfile
kernstride list
kernstride show qwen4:oq4e
kernstride run qwen4:oq4e
kernstride run qwen4:oq4e "解释这个函数"
git diff | kernstride run qwen4:oq4e "检查这份变更"
kernstride launch codex --model qwen4:oq4e
kernstride ps
kernstride stop qwen4:oq4e
```

| 命令 | 合同 |
| --- | --- |
| `serve` | 前台监听 `127.0.0.1:11435`，以便与 Ollama 共存。`KERNSTRIDE_HOST` 统一指定客户端和服务端地址。端口冲突直接报错。 |
| `create <name:tag> -f Modelfile` | 必须有且仅有一条 `FROM`，接受本地路径或 `Synomancer/模型名`，含空格的路径用单引号或双引号包围。`PARAMETER num_ctx` 最多出现一次，取值为 1–131072 的无符号十进制整数，默认 65536。指令名忽略大小写，支持空行和以 `#` 开始的注释。文件含 NUL、读取失败、引号未闭合或指令参数无效时，在查找模型前拒绝登记。`~/` 展开要求 `HOME` 非空。相对路径以 Modelfile 所在目录为基准。该位置不存在同名文件或链接时，两段式仓库名仅从 Hub 缓存解析，不再搜索当前工作目录。校验本地快照或 GGUF 后原子登记引用。未知指令报错。 |
| `pull <name:tag>`、`rm <name:tag>` | 从配置的模型目录清单解析仓库、修订和校验值，复用本地完整分片。缺失文件按 `https://huggingface.co/{repo}/resolve/{revision}/{file}` 下载。来源清单 `sources.json` 须解析到非空且不超过 64 MiB 的普通文件，列出每个参与加载的文件及其 SHA-256。除顶层文件外，允许使用 `dflash2/` 和 `tokenizer-compat/` 下的单层相对路径。下载前校验仓库名、修订、文件路径、摘要和可选的整数 `context`（1–131072，默认 65536）。下载前检查受管的 `snapshots/`、快照目录、参与加载的子目录和目标文件，拒绝符号链接、未列出的模型文件和嵌套的 `refs/main` 重定向。外部 Hub 缓存仍允许引用共享 blob 的链接。缓存中多出的模型文件、缺失分片、分词器无效或摘要不符均阻止登记。移除只删除普通文件形式的本地标签记录，拒绝目录和符号链接，保留外部文件和共享快照。 |
| `list` / `ls`、`show <model>`、`ps` | 保留名称、量化、上下文和路径四列。输出前校验全部选中记录，量化须为正整数或 `GGUF`，上下文须为 1–131072 的整数，路径须为非空且不含 NUL 的字符串。含 ASCII 控制字符（0–31）的路径按 JSON 字符串输出，保留单行四列结构。`show` 追加视觉能力和对象形式的模型描述。字段无效时报告错误，标准输出保持为空。`ps` 文本输出校验槽号（0–7，无前导零）和模型 ID，预留与设备字节数须为非负整数，距离空闲卸载的秒数为 0–300 的整数。装载、编译、预热和执行期间显示 `busy`（JSON 为 `null`）。管理响应中的槽记录缺失字段或取值无效时，整次查询报 `invalid model status`，不输出部分结果。只读查询独立于装载和卸载命令。 |
| `run <model> [prompt]` | 交互终端无提示时进入多轮对话。管道输入与提示合成一次请求，逐块写 stdout，诊断写 stderr。Ctrl-C 取消本轮。 |
| `stop <model>` | 语言模型按标签暂停接纳，排空该标签的在途工作后卸载，保留标签和服务进程。排队请求保留原时限，其他标签和媒体任务仍可接纳。 |
| `launch codex [--model <model>] [--config]` | 选择通过工具调用验收的模型。默认启动 Codex，`--config` 只生成配置。 |

本地管理套接字须由当前用户拥有，客户端和服务端均核对连接对端的用户身份。客户端拒绝符号链接，在发送管理请求前和收到响应后核对套接字的设备号和 inode。启动服务时，只有旧套接字明确拒绝连接且身份未变时才清理它。退出时仅清理仍与启动时身份一致的套接字，保留替换后的路径。

本地管理套接字每次连接处理一行 JSON 请求，含换行最多 64 KiB。请求为两个字符串组成的数组 `[操作, 模型名]`。`ps`、`runtime`、`clear` 要求模型名为空，`load`、`stop`、`capabilities` 要求模型名非空且不含 NUL。服务在派发前拒绝未知操作及格式错误的请求。客户端接收的响应正文上限为 64 MiB，拒绝重复 JSON 键。`ps --json` 要求 `sessions` 是最多 8 项的数组，`media` 与 `media_models` 均为对象。语言槽号须在 0 至 7 之间且不重复，模型名和上下文容量须合法。忙碌或失败时 `idle_unload_seconds` 为 `null`，其余情况下为 0 至 300 的整数。语言槽及 `media.image`、`media.speech` 的预留、设备用量、峰值和拒绝字节数均须为非负整数，排队和内存等待耗时以及语言槽执行耗时均须为有限非负数。

媒体状态记录须包含非空字符串 `architecture` 和布尔值 `loaded`、`busy`。媒体模型可以命名为 `error` 或 `id`，客户端按字段类型区分状态记录与管理错误。

客户端核对 `load` 和 `stop` 的回执。语言模型加载须返回目标 ID 和对象形式的文件清单，语言模型卸载与清理缓存成功时返回 `null`。媒体回执须包含目标模型，且 `loaded` 与操作一致。服务在持锁时记录目标模型的卸载结果，后续请求重新加载该模型不会改变本次回执。`ps --json` 仍报告查询时的状态。

标签如 `qwen4:oq4e`、`qwen4:8bit` 分别绑定实际模型产物，不能通过改名改变精度。请求接纳时固定修订和量化身份，重绑标签不改变在途请求。登记、下载、卸载走当前用户专属的本地管理通道，HTTP 请求只能引用已登记模型名。`kernstride bench` 使用固定输入在进程内生成，输出目录、执行轨迹和性能指标只用于该命令。

使用 `python3 tests/generation/chat_stream.py build` 验证交互中断及两种 SSE 错误。CLI 保留已输出正文，在 stderr 报告流中的错误码和消息，并以非零状态退出。

### OpenAI API 兼容范围

客户端设置 `base_url=http://127.0.0.1:11435/v1`。只声明下表中的能力，按 OpenAI 的对象类型、字段和事件序列做合同测试。

| 接口 | 请求和结果 |
| --- | --- |
| [GET /v1/models](https://platform.openai.com/docs/api-reference/models/list)、`GET /v1/models/{id}` | 返回授权可见的已登记模型列表或单个模型对象。ID 与 CLI 标签一致。单模型查询在去除查询串后只解码一次百分号编码，允许编码的冒号和仓库名分隔符。百分号编码不完整、解码后含控制字符或不是有效 UTF-8 时返回 400。查询不触发权重装载。 |
| [POST /v1/chat/completions](https://platform.openai.com/docs/api-reference/chat/create) | 接受 `model`、`messages`、`max_completion_tokens`、`stream`、`stream_options.include_usage`。返回 `chat.completion` 或 `chat.completion.chunk`。支持单个 choice。 |
| [POST /v1/responses](https://platform.openai.com/docs/api-reference/responses/create) | 接受 `model`、`instructions`、字符串或有序条目数组 `input`、`max_output_tokens`、`stream`。返回含 `id`、`status`、`output` 和 `usage` 的 Response 或具名 SSE 事件。Codex 使用此接口。 |

**常驻 KV 配置。** `kernstride serve --kv-format bf16|int8` 默认使用 BF16。INT8 要求量化 Metal 整图，接纳时按每层每词元 2 组 K/V、每组 2 个头、每头 256 字节和 4 字节尺度计费，10 层共 10,400 字节。索引、递推状态和草稿另计。服务能力、`ps --json`、嵌入式描述符、前缀快照身份和验证性能记录均包含实际格式。改变格式须重启服务或嵌入进程。验证图导出当前只接受 BF16 KV，INT8 组合在启动时拒绝。用 `sh tests/generation/kv_format.sh build` 验证跨格式隔离和 INT8 重启恢复的逐位一致性。

**推理段。** Responses 使用 `reasoning.effort`，Chat Completions 使用 `reasoning_effort`。仅支持默认的 `none` 和开启独立推理段的 `medium`。流解析器跨分片识别起止标记，推理段不进入正文和工具派发。生成达到上限时丢弃尚未闭合的推理段并报告截断，正常停止时未闭合则报告模型输出错误。按 Qwen4 的控制词元统计段内生成词元，排除分隔标记，在对应的 usage 明细和 Swift 通道报告。

两种生成协议都支持文本、`temperature`、`top_p`、`tools`、`tool_choice` 和 `parallel_tool_calls`。适配器将 system、developer、user、assistant 和工具结果按顺序转换为 `ChatRequest`，保留指令优先级。由模型执行一次模板渲染。只提供无状态请求，默认 `store=false`，客户端随下一轮重传历史。拒绝 `store=true`、`previous_response_id`、后台任务、托管工具及未验收的媒体类型。未知且影响行为的参数返回带参数路径的错误。嵌套选项、消息、正文段和工具历史逐层校验。未知行为字段返回 HTTP 400，`error.param` 标出对应字段，包含原始请求中的数组下标，例如 `input[0].content[1].detail`、`messages[0].content[0].image_url.detail` 和 `tools[0].parameters.properties.when.format`。

#### Qwen4 媒体输入协议

**已实现。** Server 和 CLI 保留用户各段顺序，由模型适配器展开占位并生成位置计划。原生视频需要 `serve --video`。本地 Swift 事件接口沿用同一媒体协议。

| 入口 | 输入约定 |
| --- | --- |
| [Responses](https://developers.openai.com/api/docs/guides/images-vision) | 用户 `content` 交错使用 `input_text` 与 `input_image`，图像地址放在字符串 `image_url`。 |
| [Chat Completions](https://platform.openai.com/docs/api-reference/chat/create) | 用户 `content` 交错使用 `text` 与 `image_url`，图像地址放在对象字段 `image_url.url`。 |
| KernStride 原生视频扩展 | 仅在显式启用的 `POST /kernstride/v1/responses` 接收有序 `input[].content` 中的 `input_video`，使用 `video_data` 内联媒体、可选的 `temporal_mode`（`auto` 或 `paired`）及可选的成对整数 `start_us`、`end_us`。区间沿用[媒体输入与事件](#媒体输入与事件)。文本与图像沿用 Responses 的段格式，输出、SSE、用量和错误沿用 Responses。两个 OpenAI 兼容端点拒绝该扩展。 |
| CLI 与 Swift | `kernstride run MODEL` 按出现顺序接收可重复的 `--text`、`--image`、`--video`。本地路径由 CLI 在调用者权限下读取。发送前核对选项、扩展名和文件签名，图像支持 JPEG、PNG、WebP，视频支持 MP4、MOV。图像和视频合计最多 16 项，文本段不计入。CLI 先累计 Base64 长度，再核对完整 JSON 请求体是否超过 32 MiB。格式或大小检查失败时不发送生成请求。实际解码仍由服务端完成。仅含图像与文本时发送 Responses，请求中含视频时发送原生扩展。扩展未启用时明确失败，禁止自动转为多图。Swift 传入有序、持有租约的媒体引用。客户端抽帧后提交的图片始终按多图处理。 |

**图像细节与网格。** Responses 使用 `input_image.detail`，Chat Completions 使用 `image_url.detail`。每个视觉词元对应 32×32 像素。按显示方向取最近的原图网格，越过预算时按原宽高比缩放并将两个轴对齐到整数网格。预算按实际网格面积计入上下文，单图最多 1024 个词元，单请求媒体最多 4096 个。超出总预算时拒绝请求，不静默降低图片精度。原生视频的采样与空间预算独立。

| `detail` | 策略 | 单图视觉词元 |
| --- | --- | --- |
| `low` | 优先性能，固定预算范围 | 64–256 |
| `auto`（默认） | 根据内容、尺寸、宽高比和模型配置自适应 | 简单图标或纯色 64–128，普通照片 128–512，文字小图按模型配置，文档或截图至少 512，密集文字或图表 960–1024 |
| `high` | 跳过内容分析，对所有图片使用模型的文字下限 | 文字下限至 1024 |
| `original` | 只做网格对齐，不给小图设置放大下限，源图超过 1048576 像素返回 413 | 1–1024 |

HTTP 和内嵌调用从模型描述的 `bits` 选择 `VisionProfile`，不从模型别名推断。位宽指语言主干的量化配置，两者共享 BF16 视觉塔。文档与截图取 512 和文字下限中的较大值作为下限。显式 `low`、`original` 和原生视频独立于量化配置。

| Qwen4 配置 | `auto` 文字小图 | `high` | 448×192 文字图对齐后的网格 |
| --- | --- | --- | --- |
| 8bit | 460–512 | 460–1024 | 33×15，495 个视觉词元 |
| oQ4e 及其他默认配置 | 336–512 | 336–1024 | 28×12，336 个视觉词元 |

下限用于选网格，实际开销按对齐后的面积计算。校准时用同一组图片、固定解码参数和多种中英文提示比较大小写精确匹配率。同分时优先选择实际词元较少且执行较快的网格。该下限是样本上的经验值，不能保证增加词元一定能提高识别率。

仅 `auto` 请求分析最长边不超过 1024 像素的定向预览图。Metal Tensor 在亮度通道统计局部对比度、强边缘、拉普拉斯高频响应和平坦区域的像素计数。Qwen4 预处理根据这些比例选择预算，强边缘占比用于区分笔画与自然纹理。这是启发式分类，不执行 OCR，也不额外运行 ViT。冷请求可能额外解码预览图，预览只用于选网格，正式 patch 从原图生成。显式模式跳过预览。

预览缓存键包含原图摘要、解码环境和网格策略版本。每个服务进程同时只执行一次预览，等待超过 10 秒返回 429。等待预览时每隔至多 100 毫秒检查取消信号，并遵守更早的请求截止时间。命中预览或像素摘要缓存时也要检查取消和超时。未命中时先读取元数据，在共享内存账本中按每个源像素 8 字节加 8 MiB 预留主机空间，另预留 16 MiB 设备空间。预算不足返回 503。预览结束即释放，命中缓存时跳过预览分配。语言请求在选择槽位和最终预留时都计入预览占用。并发预留导致可用预算暂时不足时，释放账本锁，沿用原截止时间排队。patch 映射、视觉特征和语言前缀还绑定最终网格。相同处理结果允许跨模式复用，网格变化或策略升级使旧结果失效。验收覆盖纯色、文字、自然照片、密集图表、极端宽高比、GPU 统计耗时和同图切换模式后的缓存行为。OCR 按字符及大小写精确匹配，单列数字正确但大小写错误的样例。

HTTP 媒体只允许受支持 MIME 的 Base64 data URL。省略 `detail` 或 `temporal_mode` 时使用默认值，显式传入 `null` 返回字段错误。拒绝无法兑现的精度选项、远程地址、服务器文件路径、`file_id` 和客户端伪造的媒体控制词元。按请求体字节、解码字节、媒体数量、像素、时长、帧数和处理时限设硬上限。解码前检查编码长度，解码后核对文件签名与声明类型。日志和错误不回显媒体、密钥或本地路径。格式或能力错误返回 400 并标明段路径，大小超限返回 413，运行时接纳失败返回 503。

协议验收用同一图文序列核对两个端点生成的有序段、占位与词元。原生扩展另测图文视频交错和指定区间。覆盖错误的字段层级、非法 Base64、伪造 MIME、超限输入、越界区间、远程地址和扩展关闭。进入推理前拒绝的请求不得发出成功 SSE、创建语言快照或改变活跃前缀。

每轮重传完整媒体历史，模板只渲染一次。上下文计入展开的视觉词元、时间标记和工具历史，超出窗口按 `context_length_exceeded` 拒绝。视觉特征命中单独计量，只有省去语言 prefill 的输入才计入 `cached_tokens`。图片内容、位置或工具定义变化时按[多模态快照边界与身份](#多模态快照边界与身份)重新匹配。

#### Responses 历史与上下文复用

1. **还原请求。** 字符串输入等价于一条用户消息。启用图像能力后，用户内容还可包含[媒体输入协议](#qwen4-媒体输入协议)定义的图像段。数组按原顺序接收 `message`、`function_call` 和 `function_call_output`。支持字符串正文、`input_text` 段和服务上一轮返回的助手 `output_text` 段。`output_text` 仅用于助手历史，指令和工具结果的文本段使用 `input_text` 或 `text`。允许将完整的 `response.output` 原样追加到下一轮输入。每次请求重新提供本轮 `instructions`、工具和完整历史。仅引用服务端条目 ID 的 `item_reference` 无法独立恢复，返回 400。
2. **确定可复用位置。** 先用当前指令、工具定义、历史和生成提示编码完整输入，再按[提交位置与恢复](#提交位置与恢复)查找同一授权范围的不可变快照。`prompt_cache_key` 只作为查找提示。重新渲染工具调用、修改工具 schema、压缩历史或切换模型后，逐词元核对实际前缀，在首个不匹配位置之前恢复。禁止直接拼接上一轮原始生成与新工具结果。没有快照时从零执行，完全命中遵循[首词规则](#完全命中的首词)。
3. **交接快照。** 在释放写租约前保留可恢复的已提交前缀，供后续请求独立恢复。并发分支分别写入私有状态。缓存逐出、服务重启或 `store=false` 下不保存响应对象都不影响客户端凭完整历史续算。公开的 `response.id` 不授予缓存访问权。无鉴权时只在单用户本机信任域内复用，多用户接入必须由服务验证并区分主体。
4. **核算预算。** 以完整编码长度和本轮输出上限检查有效窗口，命中部分仍占上下文。省略上限时取服务默认值与剩余容量的较小值，至少保留一个输出位置。显式预算为正整数且超过剩余窗口或全局上限时，统一返回 400 和 `context_length_exceeded`，`error.param` 保留调用方使用的 `max_output_tokens`、`max_completion_tokens` 或 `max_tokens`。非正整数或类型不符返回 `invalid_request`。Chat 同时提供两个非空输出上限时以 `max_tokens` 为冲突字段返回 400。Responses 在 `usage.input_tokens_details.cached_tokens` 报告实际免重算的输入长度，回退重放部分不算命中。

#### 流式输出与工具调用

CLI 仅在 HTTP 200 且媒体类型为 `text/event-stream` 时解析事件。媒体类型忽略大小写，允许附带参数。接受 LF 和 CRLF，拒绝孤立的 CR，只有空行才能结束事件。单行最多 64 MiB，不计行尾的 LF 或 CRLF。事件及 HTTP 错误正文的 JSON 各层键必须唯一。HTTP 错误正文无效、传输中断或超过 64 KiB 时仅报告 HTTP 状态。Chat 块和错误帧不能夹带 Responses 事件类型、响应对象或序号，Responses 事件不能夹带 Chat 的 `choices` 或顶层错误。只有起始和终态事件携带 `response` 对象。

CLI 核对 Responses 的正文增量和完成事件。无正文时输出数组为空。有正文时，完成的消息必须保留已确认的完整内容段。失败时，已显示的文本应原样包含在同一条 `incomplete` 助手消息中。若失败响应与已显示内容不一致，CLI 在原错误详情后追加提示。

- **Chat Completions。** SSE 先发角色，再发 `delta.content` 或带稳定索引的 `delta.tool_calls`。正常结束给出 `stop`、`length` 或 `tool_calls`。没有工具调用且没有可见正文时，助手消息返回空字符串，也接受旧版返回的显式 `content: null`。助手历史省略 `content` 时须提供非空的 `tool_calls` 数组。请求计量时在结束标记前追加 `choices=[]` 的 usage 块，最后发送 `data: [DONE]`。
- **Responses。** SSE 的 `event` 与 JSON 的 `type` 一致，`sequence_number` 递增。先发 `response.created`、`response.in_progress`。CLI 要求两个起始帧均为 `in_progress`，输出为空且无错误或截断详情。终态与响应 ID、输出项状态一致，仅截断时允许 `incomplete_details`。每项从 `response.output_item.added` 到 `response.output_item.done`，保持 `item_id` 和 `output_index`。消息段依次发送 `response.content_part.added`、`response.output_text.delta`、`response.output_text.done` 和 `response.content_part.done`，保持 `content_index`。函数项发送 `response.function_call_arguments.delta` 和对应 done。正常结束含工具调用的响应也发 `response.completed`。超限发 `response.incomplete` 并设置 `incomplete_details.reason=max_output_tokens`，执行失败发 `response.failed`，沿用响应 ID、模型和递增序号，携带错误和已发出的可见文本。可写连接上只发送一个终态，包含完整响应。断流缺失终态视为结果未确认。
- **工具声明。** 声明阶段拒绝不含整数的纯整数区间、与其余约束冲突的 `const` 及没有可用值的 `enum`。校验 `const` 和 `enum` 时还要检查候选值能否按工具标记格式渲染，包括直接参数名和参数值中的结束标签。枚举至少保留一个同时满足约束且可渲染的候选值。schema 的 `title` 和 `description` 必须是字符串，`examples` 必须是数组。按 [OpenAI 函数调用协议](https://developers.openai.com/api/docs/guides/function-calling/) 将 Responses 的扁平函数定义和 Chat 的嵌套 `function` 定义映射到同一份 schema。支持 `none`、`auto`、`required` 和指定函数，按协议解析指定名称。拒绝空函数名（包括命名空间内的子函数）、重名、未声明的指定函数和不支持的 schema。显式 `strict=false` 支持可选字段，Responses 省略时按严格规则规范化，Chat 省略时按非严格处理。严格模式检查对象封闭性和必需字段。模型输出不满足约束时终止并报告错误。 参数 schema 支持类型、枚举、常量、对象字段、必需字段、额外字段策略、数组元素、数组长度上下限、数值上下限和 `anyOf`。准备时拒绝 `format`、无效类型、空分支及矛盾范围。逐条检查 `anyOf` 分支与外层的类型、数值区间、数组长度、枚举及常量约束。公共属性与分支属性或数组元素各自带有 `anyOf` 时，至少要有一组兼容的选择。整型边界保留 64 位精度。`integer` 接受没有小数部分的数值，`enum` 和 `const` 对嵌套数组和对象也按数值比较，`1`、`1.0` 和 `1e0` 等价。参数允许字符串时优先保留原文。需要转换时按显式属性或 `additionalProperties` 指定的类型解析，`anyOf` 按完整对象尝试各分支。Responses 省略严格选项时，若 `anyOf` 各分支均为对象（包括 `type: ["object"]` 写法），每个分支要求公共字段和本分支字段同时存在，并拒绝其余字段。公共字段仍受外层类型和取值约束。直接写入 `<parameter=…>` 的参数名不能为空，也不能包含尖括号或控制字符。嵌套 JSON 对象的键不受该标记格式限制。工具历史的 `arguments` 和模型生成的结构化 JSON 参数在解析时拒绝任意层级的重复键，整组校验通过后才发布工具事件。
- **工具交接。** 复用[统一文本流](#统一文本流与-tool-calling)解析器。参数转换先保留符合约束的字符串。每个参数最多解码一层 JSON，嵌套的 `anyOf` 分支不得再次解码。多个候选对象都合法时，优先保留更多未经转换的原始字段。完整对象的 `const` 或 `enum` 要求其他类型时，按候选对象逐字段解析并校验整组参数。历史和新生成的参数值若渲染出 `</parameter>`、`</function>` 或工具调用起止标签，拒绝该调用。在发布首个工具项前校验整组调用的名称、JSON 参数、schema 和数量，`parallel_tool_calls=false` 最多一个。截断或无效时整组不派发。每个调用分配独立 `call_id`，与输出项 `id` 分离，`arguments` 是 JSON 字符串。Chat 将 `tool_calls[].id` 与后续 `tool_call_id` 配对。Responses 历史中的 `function_call` 和 `function_call_output` 可省略 `status`，显式提供时只接受 `completed`。续轮按 `call_id` 匹配 `function_call_output`，接受字符串或文本段数组。并行结果允许乱序返回，按输入顺序渲染。通过调用 ID 找到原调用在该组中的序号，在并行结果前标明该序号（从 1 开始）。单调用保持原正文，随机调用 ID 不写入模型输入。新一轮生成前拒绝重复、缺失或无对应调用的结果。缺少多个结果时，`error.param` 按输入顺序指向首个尚未返回结果的调用 ID 字段。历史调用不授予当前轮工具权限。
- **执行边界。** 每次 HTTP 生成在交出整组调用后结束。执行、授权、幂等和结果回填由客户端负责。服务不执行命令，也不自动重试外部工具。首个工具项对外发布后禁止透明重放。若客户端已在条目完成时开始执行，随后断连须先核对调用记录，不能依赖重发请求获得相同调用 ID。缓存恢复不恢复工具执行记录。
- **计量。** 非流式响应由同一事件序列聚合。输入计入模板和命中的前缀，缓存命中数作为输入子集单列。输出按已确认的生成词元计量，包含工具参数，排除拒绝的草稿和重放。两个端点分别映射到 `prompt_tokens/completion_tokens` 和 `input_tokens/output_tokens`。
- **结束记录校验。** HTTP 和嵌入式接口在生成前核对缓存命中数不超过输入长度。工作进程返回的输出计数包含最后一次选择。最后一个词元未被会话消费，因此提交位置必须等于输入长度加输出计数减一。输出计数至少为一且不能超过准备时的预算，未遇到结束词元时必须用尽预算。结束词元计入输出总数，不能计入推理词元数。接受与拒绝的草稿数之和必须等于提议数。发布成功终态前校验这些计数和验证批次的行数、深度。记录不一致时报告 `invalid_model_output`，不更新会话提交位置。

#### 接纳与故障边界

默认仅允许回环地址，禁用跨域访问。配置密钥时校验 Bearer token，密钥和请求正文不写入默认日志。远程接入须经启用 TLS 和鉴权的代理。每个请求独立分配请求 ID 和可写会话。缓存按授权范围和[前缀身份](#前缀复用与状态发布)隔离，默认关闭 HTTP 请求的 SSD 持久化。不得将连接、模型标签或客户端提供的缓存键单独用作会话身份。

请求须提供唯一的本机 `Host`，接受 `127.0.0.1` 和不区分大小写的 `localhost`，可附加 1–65535 的十进制端口。缺失、重复或格式无效时返回 403。启用鉴权时须提供唯一的 `Authorization`，重复时返回 401。文本和媒体 POST 请求先确认端点可用，再检查请求时限，关闭的端点返回 404。语言请求的 `X-KernStride-Session` 只能出现一次，长度上限为 128 字节。重复或超长时在读取正文前返回 400，`error.param` 指明该请求头。模型列表、单模型查询和 POST 端点均拒绝重复的 `Content-Type`（400）及重复或不支持的 `Expect`（417）。单个 `Expect: 100-continue` 忽略大小写。GET 查询直接返回最终响应，POST 通过头部检查后返回临时响应 100。临时响应只表示可以上传正文，模型接纳仍须等待正文校验。

限制请求体、队列长度、等待时间和每条流的待发送字节数。依次执行鉴权与格式检查、模型解析、`prepare`、`admit`、`begin`，接纳前不发送 SSE 成功响应。文本请求先检查采样选项、工具、历史和全部媒体段的格式，再按模型能力探测媒体和选择网格。HTTP 和内嵌请求在启动媒体探测前检查视觉能力，不支持时返回首个媒体段的 `type` 路径。语音参数错误返回 400，`error.param` 指向 `voice`、`language`、`file` 或 `reference_audio` 等原字段。HTTP 响应不转发语音工作进程的底层诊断。错误使用 `error.message/type/param/code`，格式或上下文错误返回 400，鉴权失败 401，模型不存在 404，请求体过大 413，队列满 429，运行时暂不可用 503。流已开始后按对应协议发送错误并关闭，禁止伪造正常完成或重放已发布内容。断连、取消和慢客户端超时统一停止后续派发，等待在途 Ticket 完成后释放资源，只发布已确认的缓存状态。

### Codex 本地模型接入

参照 [Ollama 的 Codex 启动方式](https://docs.ollama.com/integrations/codex)生成独立的 `kernstride` profile 和模型目录。使用 [Codex 自定义提供方](https://developers.openai.com/codex/config-reference/)的 Responses HTTP/SSE 传输。[Codex 的 --oss](https://developers.openai.com/codex/cli/reference/) 内置选择仅覆盖 Ollama 和 LM Studio，KernStride 直接使用自己的提供方 ID，无需安装 Ollama。

以下是 `kernstride launch codex --model qwen4:oq4e --config` 生成的配置示例。按 [Codex 独立配置文件规则](https://developers.openai.com/codex/config-advanced/) 写入 `$CODEX_HOME/kernstride.config.toml`，未指定目录时使用 `~/.codex`。只有运行时已验证并能接纳 65536 词元时才写入示例容量。

```toml
model_provider = "kernstride"
model = "qwen4:oq4e"
model_context_window = 65536
web_search = "disabled"

[model_providers.kernstride]
name = "KernStride"
base_url = "http://127.0.0.1:11435/v1"
wire_api = "responses"
requires_openai_auth = false
supports_websockets = false
```

启动器在首次查询时记录控制套接字的设备号和 inode，拒绝符号链接。在线探测前，启动器依据登记记录和本机引擎身份重建能力报告，校验推测模式、KV 格式、文本和视觉验证行数、图像与视频开关的组合及媒体上限，按服务端字段顺序重算 SHA-256 配置摘要。报告不匹配时不发送探测请求。探测结束后复查完整报告，发生变化时不发布目录或配置。仅当控制套接字路径不存在且指定 `--config` 时才使用离线模式。启动器在每次图像和工具探测前后、最终能力复查、写入配置前和启动 Codex 前核对套接字。服务退出或套接字被替换时停止探测和启动。发布模型目录和 profile 时持有该模型的共享登记锁，获得锁后重新读取登记，拒绝使用已变化的记录。能力探测期间不持有登记锁。

启动器检查服务、模型、工具能力及有效上下文，按本机 Codex 支持的目录格式生成 `model_catalog_json` 并将绝对路径写入该 profile。只公开已验证的文本、函数工具和上下文能力，使用 Codex 实际声明的函数和命名空间工具，关闭未实现的服务端搜索和远端压缩。若启用鉴权，提供方设置 `env_key = "KERNSTRIDE_API_KEY"`，密钥通过环境传入。原子更新受管配置，保留用户默认提供方、凭据和其他 profile，遇到同名非受管配置报冲突。启动等价于 `codex --profile kernstride`。服务不可用时明确报错，禁止自动转发到云端。

显式指定 `--model` 时必须提供非空模型名，`--model` 和 `--config` 各限一次。`--config` 仅生成文件，不接受 `--` 后的启动参数。`CODEX_HOME` 为空时使用 `$HOME/.codex`。启动器在模型登记和能力探测前检查现有 profile，拒绝非受管文件、符号链接和管道。已有模型目录文件必须是内容相同的普通文件。多个启动器在写入前对配置目录加互斥锁，冲突时返回 `Codex profile busy`。首次写入使用排他式原子重命名，更新前复核受管 profile 在探测期间是否发生变化。登记窗口必须是 1–131072 的整数。使用 Python 3.11 或更高版本运行 `python3 tests/generation/codex_config.py build` 可离线检查配置、目录和冲突处理。`python3 tests/generation/codex_online.py build` 使用本机模拟服务检查多轮探测和配置发布，不启动 Codex。

以 [Codex 实际请求](https://github.com/openai/codex/blob/main/codex-rs/core/src/client.rs) 和本机版本录制的脱敏样本验证兼容性。接收 `store=false`、空 `include`、普通文本格式和非语义的客户端元数据。非空值按本地接口限制校验。`metadata` 和 Responses 的 `client_metadata` 最多含 16 个字符串键值对，键为 1–64 字节，值最多 512 字节。`prompt_cache_key`、`user` 为最多 512 字节的字符串。以上字符串不允许 NUL，元数据不进入提示。请求 `reasoning.encrypted_content` 时返回 400，`error.param` 为 `include`。模型目录禁用加密推理历史、自由格式工具与服务端工具，禁止将无法解析的历史项丢弃后继续推理。若客户端仍发送不支持的必需字段，验收失败并记录字段路径。配置生成成功和模型列表可见均不足以判定可用。

当前服务默认 64K，支持配置到 128K。Codex 配置取登记窗口，按模型、KV 格式、设备预算和实际验证结果决定可用窗口。启动前核实容量，预留输出和工具历史空间，超限明确报错，禁止静默裁剪系统指令、工具定义或仓库上下文。

#### Codex 图像能力

**已实现。** 启动器检查本地登记目录、视觉配置、两份处理器和 333 个视觉张量的名称、形状、类型及文件区间，并从管理通道读取当前加载的模型身份、修订号、上下文容量、推测模式、媒体上限和配置摘要。

**已实现。** 启动器向同一服务的 `/v1/responses` 发送本地生成的纯红色 PNG 和颜色问题。仅在响应及唯一助手消息均正常完成、输入词元数为大于 64 的整数、模型名匹配且探测前后配置一致时，才检查答案。唯一正文段必须是英文单词 `red`，忽略大小写、首尾空白和可选的末尾句号或感叹号。否定、混合答案和截断响应均不授予图像能力。离线 `--config` 或图像探测未通过时只声明文本。离线配置省略 profile 中的上下文窗口、自动压缩阈值和模型目录中的上下文窗口。在线验证后重新生成配置才写入这些值。目录名绑定配置摘要。模型身份或版本变化会中止本次启动。Codex 不声明原生视频能力。

验收使用本机 Codex 附加一张含随机标识的截图，提示中不泄露标识。确认请求确实包含 `input_image`，核对识别结果、工具调用、回填后的流式续答和实际复用位置。替换同尺寸图片再试，答案须随内容改变。另测纯文本目录拒绝图片、超预算与断连，保留脱敏事件及计量。

## Swift 接入设计
**已实现。** [C++ 入口](../include/kernstride/inference.hpp)与 [Swift 事件接口](../swift/Inference.swift)通过同一个本地动态库调用。库内使用常驻 worker，不监听 HTTP 端口。一个宿主进程固定一种解码模式和一个 worker 可执行文件。App 负责传入对应的可执行文件和 checkpoint 路径，运行环境须允许启动子进程。

```text
Swift App / Agent Harness
  ├─ 对话 → LanguageModelSession → KernstrideLanguageModel / LanguageModelExecutor
  └─ 媒体任务 → Swift 推理接口
两条入口 → Kernstride C++ 模型、请求与运行时
  → 任务执行器与 CPU / Metal 后端
```

### 进程内聊天

[ks_chat_run_v1](../tools/local_chat.cpp) 由 `libks_chat` 提供。宿主串行使用同一会话句柄，传入空请求释放句柄。请求包含 `path`、`messages`、`temperature`、`topP`、`limit`、`mtp`、`reuse` 和 `reasoning`。消息使用 `system`、`user` 或 `assistant` 角色和字符串 `content`。每条用户消息可带一张本地图片 `image`，每轮最多 8 张、4096 个视觉词元。此接口不接受工具声明和工具历史。需要工具调用时使用 `ks_inference`。

每轮复用前解析实际模型路径，检查文件清单、设备号、文件号、长度、修改时间与状态变更时间。模型、分词器或模板变化时重新准备会话，加载完成后复核清单再替换句柄。准备失败保留原会话，后续请求仍需通过身份检查。

完整输入加显式输出上限不得超过 65536 个词元。准备失败保留已提交的会话。图片补丁保存在请求私有临时目录，完成、取消或异常时清理。回调只交付确认的正文，隐藏推理段时仍推进词元计数并检查取消。视觉 MTP 使用双位置验证。运行 `python3 tests/generation/local_chat.py BUILD_DIR MODEL_DIR` 比较图片请求的逐词和 MTP 输出、停止状态及每个位置完整 FP32 logits 的摘要。

### C++ 模型与会话接口

从现有统一生成入口复用 checkpoint 识别和后端选择。C++ 使用 RAII 句柄，Swift 经 Clang module map 导入窄 C ABI，避免在不同的 C++ 标准库间传递容器。推理后端、Metal 类型和错误转换留在 C++ 实现中。Swift 调用拿到有明确所有权的对象和事件，C++ 异常在接口边界转换为错误码和说明。Foundation Models 自定义后端使用 macOS 27.2 的 `LanguageModel` 和 `LanguageModelExecutor`。[Swift C++ 互操作](https://www.swift.org/documentation/cxx-interop/) · [Apple 模型执行器](https://developer.apple.com/documentation/foundationmodels/languagemodelexecutor)

API 变更一次完成。C++ 公开头、Clang module map、Swift 适配器、受影响的 CLI 与内部调用方、测试和文档在同一变更中切换到下表接口。同步删除被替代的签名、转发包装、旧实现和废弃测试。每项 API 只维护一套生效的合同与实现。

| 目标接口 | 语义 |
| --- | --- |
| `ModelDescriptor` | 给出 checkpoint 身份、架构、可用后端、已验证的任务与输入输出类型，以及任务资源上限。 |
| `Model::open` | 打开并校验本地 checkpoint，持有模型产物和对应的 tokenizer、处理器或调度配置。 |
| `Model::prepare(request)` | 校验 `InferenceRequest` 的任务和输入，锁定编码或媒体处理参数，返回不透明的 `PreparedRequest` 和任务资源描述。 |
| `Runtime::admit(prepared, target)` | 接受现有会话 ID、新会话配置或单次任务目标。文本请求省略会话 ID 时自动分配独立的匿名会话。需要按名称查询或重置时传入显式 ID。返回可移交、一次性消费的执行许可，持有目标、预算和所需租约。丢弃许可时归还未使用的资源。 |
| `Runtime::begin(prepared, permit)` | 消费许可，创建或租用绑定的会话或单次执行资源，返回与该目标绑定的 `Generation`。图像许可与请求匹配后即消费，激活时若产物复核失败，立即释放图像槽，原许可不能重试。各执行任务可复用只读权重。 |
| `Runtime::contextLimit(target)` / `Runtime::reset(sessionID)` | C++ 用 `contextLimit(model)` 查询配置容量，用 `contextLimit(model, session)` 查询驻留会话。Swift 对应 `contextLimit` 和 `contextLimit(session:)`。查询不创建会话，尚未接纳、已重置或已逐出的会话返回 404。重置推进会话代际、作废旧许可并在安全边界释放租约。排队、启动或前缀固定期间重置时，旧申请返回 409，容量查询立即隐藏旧代际，归还槽位时丢弃其状态。即使调用方仍持有失效许可，未取消的 C++ 准备请求也可重新接纳。旧许可析构不会释放新租约。 |
| `Generation::next()` / `Generation::cancel()` | 拉取任务支持的文本、工具、进度、媒体或终态事件。取消可与推进并发请求且可重复，在下个安全提交边界生效。文本、语音和图像生成取消时主动归还执行席位。持有取消后的句柄无需再调用 `next()`，继续拉取返回 499。图像任务暂停在进度回调时，取消会唤醒并等待工作线程退出。语音任务取消时终止未完成的工作进程并清理未发布的 WAV。失败通过错误结果返回。 |

C++ 文本生成在终态、失败或取消时解除准备请求的租约。保留旧生成句柄不会阻止再次接纳，也不会释放后续租约。Swift 的准备请求仍只能消费一次。Swift 的可执行文件、快照、识别音频、克隆参考音频和 WAV 输出 URL 必须指向本地文件系统，主机名只允许为空或 `localhost`，字符串形式的本地 Hub ID 仍由原生解析器处理。`KernstrideLanguageModel` 在工具探测前核对聊天任务、文本输入输出和有效上下文，拒绝语音或图像生成后端。

嵌入式聊天描述的 `input_combinations` 列出可混合的输入类型。具备视觉能力时还提供每个请求的 `max_media_items`、`max_visual_tokens`、`max_media_bytes`，单图、视频时间组的视觉预算，以及源尺寸、帧数、采样帧数和时长上限。每次请求还须通过实际上下文与内存检查。

每个文本会话独立持有 KV、递推状态和增量解码状态。文字、图像和视频理解共用 `ChatRequest`，Swift 保留消息中媒体引用和文本的顺序。Foundation Models 适配器将框架已公开且模型已验收的媒体输入映射到请求，Swift 推理接口可直接提交图像与视频理解、文生图和图像编辑。Swift 使用 `KernstrideRuntime(speechExecutable:)` 提交 `.recognize(audio:locale:)` 和 `.synthesize(text:locale:voice:speed:output:)`。C++ 运行时按[前缀复用合同](#前缀复用与状态发布)续算或恢复匹配的状态。Harness 在授权后可将任务注册为工具，返回文本结果或受控的媒体产物引用。

### Tokenizer 与上下文预算

C++ 通过 `Model::open(exe, checkpoint, context, mode, KVFormat::int8)` 选择 KV 格式。Swift 使用 `KernstrideRuntime(executable:checkpoint:context:mode:kv:)`，其中 `kv` 默认是 `.bf16`。两端的 `ChatRequest.input` 是有序的消息、函数调用与调用结果。用户消息内容可交错包含文本、图像和视频 data URL，视频区间以微秒计，按左闭右开解释。工具字段保留嵌套对象、数组和 64 位整数。生成选项包括最大输出、温度、top-p、推理开关、并行开关和工具选择。应用通过类型化请求调用，C ABI 内部传递 Responses JSON，进入同一套协议校验和模板处理。

App 的主要接口是结构化 `ChatRequest`，包含角色消息、工具定义、工具结果和生成选项。模板渲染、控制标记编码、tokenizer 和跨词元 UTF-8 解码由模型适配器管理。协议分隔符与用户正文分别编码，正文里的标记字样按正文处理。

- `prepare` 统计实际送进模型的完整输入，包括系统指令、对话历史、工具定义和工具结果。仅查询预算的调用方可通过同一条准备路径获得 `countInputTokens`。
- 接纳检查实际容量和输出预算，`begin` 校验执行许可并使用 `prepare` 生成的同一份编码。已准备请求绑定模型产物、模板版本和生效的请求参数。调用 Swift 的 `let prepared = try runtime.prepare(.chat(request))` 后，可重复读取 `prepared.countInputTokens` 和 `prepared.resources`，再用 `prepared.events(session: id)` 消费同一份编码。首次拉取时独占该准备结果，重复消费返回错误。分别调用 `runtime.countInputTokens(request)` 和 `runtime.events(request, session: id)` 仍会独立准备两次。
- 终态事件的 `response.usage` 返回输入、输出和复用的上下文词元数。复用量计入输入总数，推测解码的拒绝候选见[请求计数](#推测解码计量)。
- 原始 `encode`、`decode` 和 token ID 可作为诊断接口，用于模板回归、词元重放和跨引擎数值对照。诊断结果应标明所用 tokenizer 或 checkpoint。

### 统一文本流与 Tool Calling

Qwen4 适配器负责聊天模板、停止词元和输出协议。`.toolCalling` 由通过工具声明、调用标记、`tool` 角色与工具结果续生成验收的 checkpoint 声明。

**能力探测。** `ks_model_probe_tools`、C++ `Model::probeTools` 和 Swift `probeTools` 可分别探测自动单调用、并行双调用、强制调用和指定函数。指定函数测试会加入另一个候选。两轮探测均要求响应来自指定模型，响应和输出项都已完成。工具和图像探测共用响应校验。响应、输出项及正文段均不得带有非空的 `error` 或 `incomplete_details`。完整响应的顶层不得混入 Chat 的 `choices` 或流式事件的 `type`、`sequence_number`、`response`。响应 ID、输出项 ID 和调用 ID 不得为空、仅含空格或包含 ASCII 控制字符。两轮响应 ID 必须不同。首轮核对工具名、命名空间、调用次数和任务参数，拒绝重复 JSON 键。输出项 ID 和调用 ID 在同一响应中不得重复。续轮保留工具调用前的助手正文，回填模拟结果后，要求唯一助手正文段包含每个完整的随机状态值，较长标识符中的子串不算命中。探测不执行外部工具。在线 Codex 仅在自动单调用成功后启动，记录其他三项的独立结果，仅双调用通过才声明并行能力。Swift Foundation Models 按自动单调用声明工具能力，未通过并行探测时限制每轮一次调用，未通过强制探测时拒绝框架的 required 请求。原生接口可单独查询并选择指定函数。实际生成仍须在派发前逐次校验。

[KernstrideExecutor](../swift/LanguageModel.swift) 将 transcript 转为 Responses 请求，保留图文顺序和函数调用 ID。工具定义移除显示顺序和宿主凭据，参数由 C++ schema 解析器校验后，仅从完整函数事件向框架交付。使用 [KernstrideToolLedger](../swift/ToolLedger.swift) 时，App 以同一会话 UUID 构造模型和工具包装器，在逻辑请求期间配对调用 start 和 finish。账本目录须为本地文件 URL。构造账本时通过 `targets` 登记工具名到稳定执行目标 ID 的映射。构造 `KernstrideTool`、直接调用 `dispatch` 或 `resume` 时传入同一 `target`。凭据绑定请求、工具、执行目标、授权范围及规范化参数。缺少目标的旧记录不能直接重放，其他请求仍可使用同一目录。Foundation Models 的 `GeneratedContent` 可能舍入大整数。包装器和历史回填先核对框架表示，再从原记录取出精确参数，保留嵌套的 64 位整数。并发重入共享执行任务，失败后不自动重发。Swift 在构造参数字典前调用严格 JSON 解析器，授权、派发及恢复均拒绝任意层级的重复键。记录包含未加密参数与结果，须由宿主管理私有目录与保存期限。跨进程故障后的回执核对由 Harness 负责。

Swift 执行器从 Foundation Models 读取 transcript 和本轮允许的工具定义。C++ 解析器跨 token 缓存工具标记，在收到完整调用后按参数 schema 生成结构化事件。Swift 复核工具名与参数，再通过生成事件通道交给 `LanguageModelSession` 调用已注册的 Swift `Tool` 包装器。工具结果进入 transcript，下一次执行器调用按相同调用 ID 渲染工具消息并继续生成。截断或无效调用返回明确错误。[Apple 生成事件通道](https://developer.apple.com/documentation/foundationmodels/languagemodelexecutorgenerationchannel) · [Apple 工具执行流程](https://developer.apple.com/documentation/foundationmodels/expanding-generation-with-tool-calling)

CLI、Foundation Models 和[本地 Server](#本地-server-模式)共用[语言模型的输出解析器](../tools/output_parser.hpp)。本地 CLI 仅显示确认的正文，未声明工具时收到工具调用会报错，取消后清空本轮解析状态。流式客户端收到已确认的事件，完整响应聚合同一事件序列。一次用户请求可以包含多次 Executor 生成，依序发布事件并最终只产生一个请求终态。协议差异由接入层转换。工具调用闭合且通过校验后才发布可执行事件，正文、推理段和工具参数各自保留解析状态。能力查询使用实际装载结果，请求准备时拒绝当前任务未声明的输入类型〔1〕〔2〕。

**Qwen4 输出示例。** 模型适配器识别推理段、正文和工具段。典型的 `<tool_call>` 内含 `<function=read>`，参数段 `<parameter=n>3</parameter>` 按函数声明转换类型。若 `n` 声明为整数，完整调用闭合并通过校验后才发布 `read` 和 `{"n":3}`。标记跨词元或跨流分片时保留未完成部分，不能把半个标记当正文发送。达到生成上限时，已识别的工具起始标记前缀按调用截断处理，推理标记残片和孤立的 `<` 不输出。正常结束时保留单独的 `<`，能明确判定为普通正文的尖括号按原文交付。HTTP 与 Swift 分别将同一调用包装成协议事件和本地工具调用，复用相同的调用 ID 进行结果配对〔1〕〔2〕。

#### 工具重试边界

**已实现。** Swift 宿主以原会话、请求 UUID 和授权范围重新调用 `start`。用 `unresolved()` 非阻塞检查凭据锁，跳过仍在执行的派发并在锁内复核中断状态，用 `reconcile(callID:query:)` 查询目标回执。已完成时保存结果，未知时拒绝重试。仅在确认未执行或目标支持沿用原幂等键时重新授权。调用 `resume(callID:target:operation:)` 复用原参数和调用 ID，已完成时直接返回结果。每个凭据的文件锁覆盖执行与结果落盘，独立调用可并发执行。

生成轮次发出经校验的工具调用后转入等待工具结果，释放本轮 GPU 执行席位，保留会话的逻辑请求归属。工具结果回填后，同一请求才接纳下一轮生成。取消请求可以停止后续生成，工具是否已执行由调用记录确认。

- **调用标识。** Harness 在用户请求开始时分配逻辑请求 ID，在确认每个独立的工具调用时分配并持久记录调用 ID。各轮 Executor 通过 App 请求上下文取得同一逻辑请求 ID。重放已记录的调用沿用其 ID，正文相同或参数相同的新调用仍分配独立 ID。调用记录绑定规范化的工具名、参数、目标和授权范围，键相同但绑定不同则报冲突。
- **实际执行入口。** App 为每个 `LanguageModelSession` 串行登记当前逻辑请求，登记持续到请求终止，期间该请求内的工具仍可并发执行。Swift 适配器校验完整的模型参数后，在交给 Foundation Models 的参数中附加仅供宿主使用的不透明派发凭据。注册的 `Tool.call(arguments:)` 包装器接受该宿主字段，从凭据解析调用记录，并用 App 独立登记的会话和当前请求 ID 校验记录归属，再复核授权、目标与参数。实际工具调用统一经 Harness 派发器。模型只接触公开工具 schema 和业务参数，从 transcript 回填模型时剥离宿主字段。缺少、伪造或跨请求使用凭据时返回错误。 [Apple Tool.call 参数与并发语义](https://developer.apple.com/documentation/foundationmodels/tool/call%28arguments%3A%29) · [Apple 会话并发约束](https://developer.apple.com/documentation/foundationmodels/languagemodelsession/isresponding)
- **执行与重试。** 有副作用的工具由派发器在实际调用前以持久事务认领调用，原子写入 `dispatching`。并发重复进入同一调用时共享正在执行的结果或等待持久记录，已完成调用复用保存的结果。重启发现 `dispatching` 时按结果未知处理，先用原调用 ID 或外部回执查询。只有确认尚未执行，或目标支持同一幂等键的安全重试，才可重发。无法确认时向调用方报告待核对状态。
- 在工具交接后遇到模型或连接故障时，从已确认的工具结果续生成，或结束请求并报告当前断点。缓存命中与恢复只恢复推理状态，工具派发以 Harness 的调用记录为准。

### Harness 职责与验收

Harness 持有任务状态、工具授权和验收条件。研究、实现和验证各用独立模型会话，通过证据、补丁和报告交接。Swift 工具注册表按角色授予查询、编辑和执行权限。构建和测试交给独立沙箱，验证报告绑定仓库基线、补丁摘要和验收计划。验证失败时，补丁错误回到实现，证据或前提失效回到研究。

验收覆盖以下场景。

- 构建受影响的 C++ 与 Swift 调用方和 CLI，核对公开声明、模块导出和调用点，确认被替代的 API 与实现已移除。
- 用 Qwen4 验证中文流式输出、模型输出协议和追加复用，核对多会话及不同量化快照之间的状态隔离。
- 对有对话历史和工具定义的请求，核对 `prepare` 计数与实际 prefill 输入一致。验证发生在接纳前的容量错误、预留失败或取消都不会创建设备会话或改变已提交状态。
- 通过 `LanguageModelSession` 用 Qwen4 调用本地只读工具 `readTaskStatus`，核对凭据从生成通道传到包装器、调用 ID、等待与终态，以及结果回填后继续回答。用带执行计数的测试工具验证同一调用并发重复进入、同参的两个独立调用、无效凭据、同一会话跨请求重放旧凭据，以及派发前、执行后和结果回填前的故障。未知工具、参数错误和工具标记被截断时，验证执行器正确报错。
- 用干净沙箱验证补丁并保存复现记录，确认变更补丁后会重新验收。

## 诊断、数值验证与测试

### 输出与诊断
请求独占创建输出目录，依次写入数据并关闭文件，最后以不覆盖的方式发布成功清单。失败时已写入的部分输出可能保留。成功清单记录输入、选择与停止信息，并按模型记录实际后端与数学配置。协议标识 `engine-generate-v1` 用于读取既有清单。

- `--trace` 在每个选择点写入 `step-N/logits.f32`、`state.bin` 和 `state.json`。N 从零开始。`position` 是该次选择前已消费的词元数，`arrays` 逐项给出名称、数据类型、字节偏移和字节长度。状态包括适用的 GDN 卷积和递推数组、PLE 环形缓冲、QSA 键值缓存与索引，以及 INT8 KV 尺度。只导出有效位置和每个头生效的递推状态。诊断数据包含提示信息，空间开销随上下文和选择次数增加。
- MTP 双位置验证保留首行的独立状态。接受草稿时分别导出首行与第二行，拒绝时只导出已提交的首行。普通生成不分配诊断副本。使用 `python3 tests/generation/trace_state.py build "$QWEN4_OQ4E"` 对比逐词和 MTP 的各层状态。
- 成功清单的 `math_profile` 标识数学配置，`gdn_state_dtype` 记录递推精度。Metal 整图还记录 `kv_format`，CPU 和 Metal 投影路径另列 FP16 投影与注意力点积的归约方式。
- `--metrics` 在成功清单中加入[主机时间与进程内存指标](#可选生成计量)。

### 可选生成计量

`kernstride bench --metrics` 在成功清单中增加 `performance` 对象。默认不创建计量器、不读取计量时钟或进程账本，也不新增该对象。计量围绕生成控制器和公开输出边界采样。

```sh
kernstride bench /path/to/model --output /path/to/new-output --prompt "你好" \
  --backend metal --metrics
```

各模型模板/BOS/容量要求不因计量改变。
`--metrics --trace`允许，但诊断的下载/序列化/文件写入会影响时间，不能当正常生成吞吐。

#### 时间边界与分母

报告schema为 `engine-generation-metrics-v1`，使用主机 `std::chrono::steady_clock` 整数纳秒。
起点为统一参数解析成功后、架构检查/模型初始化之前；不包含进程启动和参数解析。
结束为生成正常返回、显示解码尾部写入且raw/text两输出成功关闭之后，早于最终清单序列化/发布。
任一后端、观察、输出或发布失败均不发布成功清单；已经产生的模型/输出副作用不回滚。

| 字段 | 含义 |
| --- | --- |
| `setup_ns` | 请求起点到调用生成控制器；包含结构检查、tokenizer/模板、模型加载、上传及缓存初始化 |
| `prefill_until_first_selection_ns` | 生成开始到首个选择通知，包含完整提示消费及最终提示的输出头/选择 |
| `request_to_first_selection_ns` | 从请求起点到首个选择；首选可能是 EOG |
| `request_to_first_visible_bytes_ns` | 首次非空可见UTF-8文本成功写入且stdout刷出后的时间；无可见输出则null，解码尾部可能晚于生成返回 |
| `generation_wall_ns` | 整个控制器的墙钟时间，包含后端、贪心控制、文本、观察及trace |
| `decode_wall_ns` | 首个选择通知到控制器返回；包含首个及后续观察，不包含生成后的UTF-8尾部/关闭 |
| `request_to_outputs_closed_ns` | 请求起点到raw/text输出关闭 |
| `prefill_backend_ns` / `decode_backend_ns` | 成功消费回调的耗时之和，按实际提示长度划分；不是纯GPU内核时间 |
| `observer_ns` | 全部选择观察回调耗时之和，包含文本、文件、stdout/stderr及显式trace |

`prompt_tokens`使用实际BOS/模板之后的ID数；`decode_consumed_tokens`为提示之后真正消费的数量。
`selected_tokens_including_EOG`包括最终选择和EOG；`emitted_tokens_excluding_EOG`是非EOG选择数，
不等于可见字符数。最终选择不回写，所以正常情况下 `decode_consumed_tokens = selected_count - 1`。

`prefill_backend_tokens_per_second`与`decode_backend_tokens_per_second`分别使用实际提示/解码消费数，
分母为对应后端回调纳秒。`decode_wall_consumed_tokens_per_second`使用真实解码消费数和`decode_wall_ns`。
计数或时间为零则吞吐null，不除零、不把最后一个未消费选择或EOG当成解码消费吞吐。
计量开关本身增加主机回调/读钟开销，没有扣除或声称零开销。
记录器只执行一次生成，回调重入导致失效后停止继续消费；非零可见通知/时钟失败后禁止正常报告。
finish在调用任何外部读取器之前占用关闭状态，读取器同步重入不能发布第二份报告或再次采样。

#### 内存指标

输出关闭时只读取一次macOS `TASK_VM_INFO`，报告原始内核返回码和实际返回长度；
按返回结构长度逐字段读取resident峰值、physical footprint峰值与当前值。
峰值是**当前进程生命周期**的内核账本，包含前期加载/初始化，不能等同GPU驱动总峰值、
单个生成区间增量或统一内存总占用。内核未提供、读取失败或负的峰值字段为null。

`cache_state=not_controlled`、`performance_acceptance=unverified`固定表明本次普通运行未控制冷/热条件。

### Server 与 Codex 验收

- **命令和模型。** 用临时模型目录及独立端口运行 `serve`，分别登记 oQ4e 和 8bit。用 `sh tests/generation/run.sh build` 验证服务开关、自动登记、管道、显式执行选项和错误响应。另验证 `list/show/ps`、交互 `run`、`stop` 后重载、标签重绑、下载中断及移除标签后原始权重仍可用。验证 `bench` 保留固定输入与诊断能力。
- **OpenAI 客户端。** 用官方 Python 和 JavaScript SDK 指向本地 `/v1`，覆盖模型查询、Chat Completions 和 Responses 的流式与非流式请求。固定模型、模板、历史和贪心参数，对照进程内生成的词元、停止原因和计量。检查任意 UTF-8 分块、工具参数跨块、并行调用、截断、唯一终态及 SSE 聚合结果。
- **Codex 实机。** 在隔离的 `CODEX_HOME` 执行 `launch codex --config`，检查重复执行、配置冲突和原默认提供方不变。运行 `codex --profile kernstride exec` 和交互式 `launch codex`，用临时仓库完成读取文件、按授权修改、运行测试和汇报结果。核对实际 Responses 请求字段、工具调用 ID、结果回填、取消和后续多轮。记录 Codex 版本及脱敏协议样本，验证模型请求只到本地地址，断开服务时不会切换提供方。
- **上下文与资源。** 两种量化都测试 64K 窗口内含工具历史的长请求和超限一词元的拒绝行为。覆盖并发排队、鉴权失败、慢读、首块前后断连、GPU 失败与停服排空。核对无遗留租约、无跨授权缓存命中、无重复工具派发。分别记录排队、首词、解码速度和缓存命中，分开统计 HTTP 与 GPU 耗时。

- **无状态工具续轮与复用。** 保存首轮两个函数项，原样重传输出并逆序回填结果，核对只执行一次且续轮正文正确。分别注入缺失、重复、未知 ID、串行限制、工具参数截断及工具项完成后断流。用同一历史对比冷启动、部分命中、完全命中、快照逐出和并发分叉，按[逐位一致的验收口径](#逐位一致的验收口径)核对首词、完整 logits、生成序列与实际命中计数。更改指令、工具定义或压缩历史后检查恢复位置，跨主体使用相同 `prompt_cache_key` 必须零命中。

### 常驻运行时验收

| 变更 | 对照方式 |
| --- | --- |
| 装载与预热 | 使用固定快照，检查不兼容格式在预检阶段返回可定位的错误。分别记录冷启动、热启动、就绪时间和首词时间，枚举正常请求可达的内核分派，检查预热覆盖。 |
| 推测解码 | 同一主模型、提示、KV 格式和数值配置下，比较原生解码、MTP 和 DFlash2。按原有数学合同校验已提交序列，分别记录草稿、验证、提交时间以及每轮实际提交词元数。用每个已提交词元的耗时判断推测收益。 |
| 分块与接纳 | 核对 `prepare` 到设备状态提交的顺序，覆盖容量不足、取消、内存预留失败和有输出后失败。并发使用同一许可时只允许一次成功。两个请求同时接纳同一会话时，后到请求得到租约后按最新提交位置计算可复用前缀。验证会话重置后的旧许可、过期许可和快照逐出与接纳竞争。运行短 decode 与长 prefill 并发负载，记录 P50/P95 首词时间、词元间隔、吞吐、资源等待和峰值内存。 |
| 前缀恢复 | 按下文逐位一致口径，覆盖同会话追加、跨会话恢复、完全命中有或缺少末行结果、历史变短和分叉、跨批宽阈值，以及已选中但未消费的尾词。验证模型或 KV 格式变化、损坏条目、中断写入和资源不足时的回退。覆盖恢复许可与冷跑预算不同的情况，确认回退使用新许可。 |
| Streamed Experts | 覆盖空池、全命中、混合命中、逐出后重载、槽位重排和最小合法预算。注入短读、产物身份变化、取消和 Metal 失败，检查未成功装载的槽不可命中。注入前层已原地写入、后层读盘失败，核对会话代际失效且拒绝导出快照，恢复后与无故障运行逐位匹配。在全驻留超出预算、槽池可接纳的配置上，验证构图、预热和生成成功，记录实际绑定资源及峰值内存。 |

#### 逐位一致的验收口径

固定 checkpoint、输入 token ID、后端及数值配置、KV/状态格式、采样和停止规则。记录实际批宽与内核分派。比较同一绝对位置的完整有限 FP32 logits 的原始位模式，首个比较点为提示末词产生的 logits，后续用相同的固定 token 序列重放。另跑贪心生成，比较首词、生成 token ID 和停止原因。

1. **隔离状态复用的影响。** 缓存关闭的对照按相同批次边界和分派重建前缀，再执行相同的后缀。缓存命中与对照必须逐位一致。
2. **核查默认路径。** 比较关闭缓存时正常的全量 prefill 和开启缓存时的实际续算，包括 W1023、较小分块及末词调用。若分派变化导致位差，承诺逐位一致的模式回退到已验证等价的路径或冷算。仅承诺数值接近的路径另列误差与首个分叉位置。
3. **单独评估延迟。** 记录命中 token 数、实际计算 token 数、恢复开销和首词延迟。首词计时分别记录 prefill 主块、最后一个输入 token 的 LM head 与首词选择。

#### Streamed Experts 验收

分别以 `"$QWEN4_OQ4E"` 和 `"$QWEN4_8BIT"` 为第二个参数运行 `sh tests/generation/streamed_experts.sh build "$QWEN4_OQ4E"`。指定的快照须含 MTP 和 DFlash2，环境变量 `TMPDIR` 指向可写的私有测试目录。`KS_TEST_PORT` 指定本机测试端口，默认 31489。默认使用 1,024 词元输入和 12 词元输出。`KS_TEST_TOKENS` 可选 1024、2052、131060，最后一项连输出共 128K。`KS_TEST_MODES="native mtp dflash2"` 选择执行路径，`KS_TEST_ROWS="4 8 16"` 覆盖 DFlash2 验证宽度。`KS_TEST_POOL_MIB` 指定槽池预算。每个配置重启服务，连续执行冷、热两次，检查无前缀命中，比较同模式同宽度下的词元、位置、响应状态和完整 FP32 logits。`KS_TEST_REVERSE=1` 增加反序测试。`execution_ms` 包括恢复、预填充和生成。 始终先采集同一分块下的全驻留 Native 基线。每次运行均与此基线及本模式全驻留结果逐位比较，推测模式还须实际执行验证。默认覆盖 DFlash2 的 4、8、16 行。`KS_TEST_PIPELINE=1` 和 `KS_TEST_PACK_DIR` 分别启用双缓冲及预排文件。

`ks_server_protocol` 检查专家分片短读、文件变化和已固定的 RAM 快照跨逐出存活。`sh tests/generation/worker_recovery.sh build "$QWEN4_OQ4E"` 在独立服务上分别中断预填充和已发布事件的请求，检查恢复次数、请求 ID、失败事件序号、响应身份和已发布文本。给该命令加上 `KS_VISION_AUDIT=1` 则单独检查无审计目录时预填充失败仍禁止重放。`sh tests/generation/prefix_audit.sh build "$QWEN4_OQ4E"` 对比普通完整命中、审计冷跑、RAM 与 SSD 恢复，逐位核对审计首行，并注入摘要正确但状态布局不兼容的 SSD 快照，验证回退、重新发布与再次命中。`sh tests/generation/media_server.sh build "$CUSTOM_VOICE" "$BASE" "$QWEN_IMAGE"` 使用系统合成的语音做识别和克隆，核对 SSE 事件、模型卸载与重载、排队和服务时限。独立构建启用 `-DKS_TEST_EXPERT_IO=ON` 后，运行 `sh tests/generation/expert_recovery.sh build "$QWEN4_OQ4E"` 在第 20 层写入 gate、up 后注入 down 短读，检查代际失效、无损坏前缀命中和恢复后的完整 logits。

`sh tests/generation/expert_sessions.sh build "$QWEN4_OQ4E"` 同时请求两个语言槽，要求存在跨会话专家命中，并比较两个槽独立采集的完整 FP32 logits 和返回文本。`ks_graph_stage_failure_tests --run` 用独立小图检查 Metal 命令超时、失败上下文隔离和新上下文恢复。

以同一 Kernstride checkpoint 的全驻留路径为基线，固定输入、路由权重、批宽、KV 与数学配置。算子 A/B 注入相同激活及 Top‑K ID 和系数，依序比对槽内量化码及系数、gate/up 与 SwiGLU 中间输出、down 输出和按原路由槽合并后的输出，各自比较实际存储类型的原始位模式。整模型 A/B 比较全驻留、串行流式和重叠流式，使用相同提示与固定续写逐位比对每个对应位置的完整 FP32 logits，并另跑贪心生成核对首词、序列和停止原因。

验收从正常生成所用的图采集已有输出，诊断仅在生产分派锁定后保全并读取对应的 logits，记录批宽、有效行、内核和数学配置。`bench --trace` 会改变 MTP 验证批宽。服务端设置 `KS_VISION_AUDIT` 时沿用正常验证分派，从图中读回 logits。设备端三行 MTP 测试还要核对实际物理行、有效行、父节点、逻辑深度和接受路径。覆盖 1K 提示的主块、最后一个输入 token、单 token 解码，以及 MTP 和 DFlash2 各自支持的生产验证宽度。推测验证 A/B 固定候选序列、实际验证行、批宽和提交边界，分别比较 logits、接受序列和提交位置。各路径另跑正常自适应调度，记录实际分派、已提交序列、停止原因和耗时。缺少生产路径的完整 logits 或出现位差时，该配置验收失败。诊断记录首个差异位置及可定位的层、专家、路由槽和内核。

用同一 1K 提示正反序测量冷、热槽池。报告命中率、逻辑读量、进程磁盘读量、槽池容量和暂存上界、宿主等待、独立 GPU 命令耗时、实际重叠时间、首词延迟和解码耗时。以串行流式与重叠流式的端到端差值衡量重叠收益。

**区分预热与槽池命中。** 先固定主模型、草稿、验证宽度和槽池预算，确认两条对照路径的 pipeline 都已预热。冷槽测试从空槽开始，热槽测试在同一查询预跑后保留槽内容，再用相同初始会话和路由重放。分别报告首次编译、实际槽容量、命中与缺失专家数。若热槽轮次仍触发编译，单列该轮，避免把编译差异当成 SSD 读取或计算重叠的收益〔1〕〔2〕。

### 多模态验收

#### 视觉推测解码与缓存验收

**已实现。** 原生 `ks_server_audit` 可用两张等尺寸 PNG 和一段 MP4 检查同一模型与同一解码模式下的缓存一致性。分别核对冷启动、RAM 快照、重启后 SSD 快照的恢复游标、输出文本和每行完整 FP32 logits 的 SHA-256。测试在独立临时目录内关闭内存缓存，移除语言快照后单独检查 SSD 视觉特征恢复，再损坏缓存并验证重新编码与清空。跨解码模式和上游模型的数值对照另行验收。

**已实现。** [视觉验收程序](../tests/generation/visual_matrix.hpp)通过 `ks_server_audit EXE MODEL_DIR --matrix A.png B.png C.png abc.mp4` 比对单图和原生视频的冷算与 RAM 恢复。`--matrix-full` 增加多图、重复、混合、追加、分叉、首段文本发出后断连和 SSD 重启。`--matrix-long` 单独检查跨 16K 的视觉段和 128K 窗口末端。默认依次运行 Native、MTP 和 DFlash2 的 4、8、16 行。`KS_MATRIX_WIDTH=0` 只运行 Native，设为 `2`、`4`、`8` 或 `16` 则同时运行指定的验证模式。逐行读取完整 FP32 数据，在历史相同的范围内计算误差，报告首次分叉，出现差异时返回失败。选择部分模式不代表整表通过。

对每个声明视觉能力的模型产物执行下表。官方 BF16 用于上游对照，8bit 与 oQ4e 各自建立相同权重、KV 精度和数学配置下的逐词基线。缺少配套草稿或不支持的组合须在接纳前拒绝，记录原因，不能计为通过。服务启动参数 `--mtp` 和 `--dflash2` 互斥。

| 输入和状态 | Native | MTP | DFlash2 |
| --- | --- | --- | --- |
| 单图、多图交错、同图重复 | 首词与完整续写 | 双位置验证 | 4、8、16 行验证 |
| 原生视频、同帧抽图、图文视频混合 | 分别建立基线 | 接受和拒绝 | 单链和兄弟分支 |
| 追加、分叉、RAM 恢复、SSD 重启 | 对照冷算 | 恢复主模型和 MTP 残差 | 恢复主模型、草稿缓存及 Lookup 历史 |
| 16K 切段、128K 窗口末端、EOG 与取消 | 核对实际消费位置 | 余量不足退回单步 | 按预算缩树及退回单步 |

- 固定历史逐位置采集主模型完整 FP32 logits、top‑1、逻辑位置、三轴位置、偏移和已提交状态。覆盖全接受、首个候选即拒绝、部分接受、拒绝后再推进两步及同深度兄弟换序。核对未选分支没有污染后续 KV、GDN、PLE 或草稿历史。MTP 核对前一残差，DFlash2 核对候选父索引、有效行和接受路径。4、8、16 行分别由验证程序强制覆盖，Server 另测实际默认行数。
- 同配置缓存恢复与冷算遵循[逐位一致的验收口径](#逐位一致的验收口径)。不同验证宽度或数学路径另报完整 logits 的最大绝对误差、RMSE、top‑1 分歧和自然生成首次分叉。逐词等价要求贪心输出及停止原因一致，发生分叉的组合不得声明等价。跨量化格式不共用数值基线。
- 经两个图像端点和原生视频扩展分别验证流式与非流式结果。足够长的贪心样本必须实际进入所选验证路径，验证轮数与参与验证的候选数均须大于零。分别记录包含锚点的实际行数、有效候选数及接受的候选数。接受率以接受的候选数除以有效候选数，排除锚点、填充和额外选出的下一词，分母为零时标为不适用。非零温度按当前服务合同检查逐词采样。分别报告冷算、特征命中、RAM 和 SSD 命中的首词延迟、验证 GPU 时间、解码吞吐与峰值内存。

#### Qwen4 图像与视频理解验收

- 分开报告缓存一致性与内容正确性。文字视频夹具需保存各源帧的预期文字与呈现顺序，分别测试每帧不同的 `A,B,C` 和相邻帧重复的 `A,A,B,B,C,C`。逐帧核对解码像素、时间槽和补帧，再按顺序核对回答中每段文字，记录漏读、重复和错序。缓存恢复与冷启动输出相同只能证明复现了同一结果。

- 使用同一份 Qwen4 BF16 快照、固定版本的 Transformers 和处理器。独立比较视频采样帧与时间戳、图像与视频的预处理张量和网格、媒体占位及 token ID、三轴位置和解码偏移。离散结果精确匹配。预处理浮点张量、视觉特征和完整 logits 按参考清单为各阶段记录的最大绝对误差和 RMSE 上限验收，拒绝非有限值和缺少阈值的用例。固定续写 token 对照 prefill 最后一个位置和后续 decode，另跑贪心生成核对生成序列与停止原因。声明推测解码的配置同时验收草稿接受、拒绝与提交位置。
- 通过 CLI 和 Swift 验证单图、多图和文本交错、图像与视频混用、视频动作顺序及指定区间问答。覆盖可变帧率、时间截取、尾帧补齐、无效文件、接纳失败、解码取消和占位不匹配。准备后替换同路径文件时，执行仍消费租约固定的内容，租约失效则在语言状态写入前退出。接纳失败后没有执行期的媒体缓冲和语言状态变更，媒体路径被拒绝时仍能运行应有的文本请求。
- 使用画面中带帧编号的短片〔6〕，覆盖关键帧间跳读、显示旋转和截断输入。用同一组像素可区分的 `A, B, C` 帧，精确核对两条路径的时间槽、模态占位、时间标记、三轴位置和续写偏移。用预处理后的 `H = W = 4` patch 网格夹具，预期原生视频 `paired` 两个时间组共 8 个视觉词元，低帧率重叠采样三个时间组共 12 个，抽帧多图三个图像共 12 个，模板和时间标记另计。交换帧顺序或改变补帧时，受影响组的视觉特征缓存须未命中，语言前缀从首个受影响段重算。仅改变时间标记的样本须命中视觉特征缓存，从首个变化的标记重算语言状态。两条路径各自与上游对照，分别报告准确性、耗时和内存。
- 位置夹具取前 5 个文本词元后紧接 2×3 合并网格。首行坐标为 `(5,5,5)`，末行为 `(5,6,7)`，此时 C=11、偏移为 −3，下一文本行三轴均为 8。分别让 16K 边界和 P−1 落在视觉段首、内部和末端，核对实际恢复点、重放范围、末行只消费一次和首词 logits。篡改偏移、段清单或草稿状态块必须触发安全回退。
- 对视觉特征缓存和混合前缀恢复分别做 A/B。覆盖同路径替换媒体且占位词元相同、媒体重排、同一视频改变采样区间、追加新媒体，以及完全命中后的首词和续算。分别验证同会话、跨会话内存快照和 SSD 重启恢复，核对复用位置和后续解码偏移。逐位对照固定 prefill 分块、内核分派和数学配置，缓存命中与重算必须一致。运行时默认路径仍按[逐位一致的验收口径](#逐位一致的验收口径)检查。
- 分开记录媒体解码及预处理、ViT、混合 prefill、首词延迟、文本解码和峰值内存。清单记录实际采样帧数、视觉词元数、总输入词元数和启用的数学与缓存配置。

#### Qwen-Image 验收

##### Qwen-Image 2.1 单图性能目标

下表列出优化目标，单位为秒。各项独立验收，首步计入 DiT 总时间。保留参考数据的原始取整，未提供的目标记为「—」。参考端未注明模型加载和条件准备的计时边界。

| 分辨率 | 图像词元 | 文本编码 | DiT 首步 | 后续每步 | DiT 40 步 | VAE |
|---|---:|---:|---:|---:|---:|---:|
| 256×256 | 256 | 1.15 | 32 | 0.34 | 45 | 0.16 |
| 512×512 | 1024 | 0.50 | 21 | 1.08 | 63 | 0.40 |
| 1024×1024 | 4096 | — | 4.77 | 4.757 | 190 | — |

使用相同的提示、种子、分辨率、步数和引导配置串行比较各条路径。分别记录权重加载、条件准备、DiT 首步、后续各步的中位数、全部去噪步骤、VAE 解码和含写入 PNG 的进程总耗时。短程估算和完整 40 步测量分开报告。

##### 逐层数值回归

[逐层回归](../tests/generation/image21_layers.sh) 对 BF16 和 Q4 分别指定原始模型和新目录。在 128×128 两步样本上启用 `KS_IMAGE_LAYER_AUDIT=1`，按执行顺序比较直接编码、计划重放与离线预排后的 234 个 SHA-256 检查点和完整 PNG。覆盖文本层、条件特征、前缀与去噪主干、逐步预测和潜变量、VAE 像素。审计附加缓冲上限 512 MiB，超出时拒绝。

默认只运行 128×128。指定 `--sizes 512 1024` 时，去噪分别处理 1024 和 4096 行，覆盖 Q4 大分块投影。1024×1024 每个块的注意力与 MLP 输出各占 32 MiB。为控制审计空间，大图按块号模 5 分组，使用 `KS_IMAGE_LAYER_AUDIT=shard0` 至 `shard4`，每组最多保存 7 个块的两份输出。每种尺寸串行生成 15 次，逐组核对重复检查点、PNG、快照身份和计划重放次数，再按原顺序合并为 `尺寸.sha256`。大图审计只用于数值回归，重复执行与中间复制会影响耗时。两个脚本使用 Python 3.10 或更新版本。

```sh
cmake --build build --target ks_inference ks_multimodal_audit ks_pack_image21
sh tests/generation/image21_layers.sh build "$MODEL" results-layers
sh tests/generation/image21_layers.sh build "$KSQ4" results-large --sizes 512 1024
build/ks_multimodal_audit build/kernstride "$MODEL" results-mixed "$QWEN4" request.json
```

最后两项参数可同时省略。传入时，使用包含内联图片的本地 Responses 请求与出图并发运行。

使用本地权重逐个运行。第一项使用 Python 标准库，分别传入官方 BF16 和 MLX 4bit 模型目录。第二项是只针对官方 BF16 快照的可选外部参考。第三项通过 Swift 验证进度、取消和再次生成。第四项使用离线量化环境验证打包顺序、常量组和校准加权误差。

```sh
python3 tests/generation/image21.py build/kernstride "$MODEL"
python3 tests/generation/image21_reference.py build/kernstride "$MODEL" --report reference.json
sh tests/generation/image21_swift.sh build "$MODEL"
python3 tests/generation/image21_quantization.py
```

[三模型基准](../tests/generation/image21_benchmark.py) 依次在独立进程运行 BF16、MLX-4bit 和 KS-Q4。模型参数接受快照目录或包含 `refs/main` 的本地 Hub 缓存目录。默认 1024×1024、20 步、种子 2026、引导强度 1，核对各次请求的参数和实际 sigma，保存命令、各阶段耗时、逐步时间、PNG 及进程统计。墙钟时间包含进程启动、模型装载、生成、写盘和退出。

```sh
python3 tests/generation/image21_benchmark.py build/kernstride "$BF16" "$MLX4" "$KSQ4" results-1024
```

只比较同一份 KS-Q4 快照上的两个版本时，用 `--ks-baseline` 指定旧版。脚本先运行旧版，再运行新版，并校验快照标识。可用 `--steps` 指定 1 至 1000 步。脚本默认的 20 步不改变生成命令默认的 40 步。

```sh
python3 tests/generation/image21_benchmark.py build/kernstride "$KSQ4" results-ks \
    --ks-baseline baseline/kernstride --steps 2
```

`process_footprint_peak_bytes` 和 `process_resident_peak_bytes` 来自 macOS 进程账本，分别记录写出 PNG 时进程生命期内的物理内存占用峰值与驻留集峰值，无法读取时为 `null`。文件映射可使两者相差较大。`metal_sampled_peak_bytes` 是每批 Metal 命令编码结束时采样的设备分配量最大值，可能遗漏批次内瞬时分配。`denoise_metal_sampled_peak_bytes` 只取去噪阶段的采样峰值，包含当时仍驻留的权重与条件 KV。统一内存中各项有重叠，不能相加。

同噪声小样本使用 128×128、两步、无引导。对照解码后原始 RGB 浮点值与原生 PNG 归一化值，要求实际 sigma 逐项一致，平均绝对误差小于 0.01，均方根误差小于 0.02。容差仅适用于这条固定样本。

[KS-Q4 独立参考](../tests/generation/image21_q4_reference.py) 使用同一个 128×128、两步、无 CFG 的固定样本。使用已安装本地 Diffusers、Transformers、PyTorch、safetensors 和 Pillow 的 Python 环境，并将环境变量 `TMPDIR` 指向空间足够的可写目录。

```sh
cmake --build build --target kernstride ks_image_tensor_tests
python3 tests/generation/image21_q4_reference.py build "$BF16" "$KS_Q4" q4-reference.json
```

A 为官方 BF16 Diffusers，B 复用其模型结构和处理器，严格替换全部组件权重。Python 独立解包 334 个文本及视觉矩阵和 225 个 DiT 矩阵，按 G64 做 FP32 仿射变换后舍入 BF16，逐矩阵对照 Metal 解码结果的 SHA-256。未量化张量和恢复为原布局的 VAE 权重须与 A 相同。B 组按 A 的实际步幅重建 OIHW 卷积权重。1×1 卷积的单元素维度可能让转置后的 OHWI 张量仍被视为连续，保留其步幅会改变 CPU 卷积的计算顺序。C 分别运行原生默认路径、设置 `KS_IMAGE_FAST_MPP=1` 的 MPP 对照路径和显式设置 `KS_IMAGE_DOT32=dit_reduce KS_IMAGE_BF16_EXP=1` 的有序路径。后者从 Q4 权重按需解码到 BF16，与 BF16 共用短投影的 32 路 FP32 点积和残差写回。仅 Python 参考端需要存储整套解码权重。

报告中 `quantization` 比较 B 与 A，`implementation` 比较 C 与 B，`combined` 比较 C 与 A。三者的 RMSE 不可直接相加。`same_input` 用 C 的激活在 B 中重放文本各层和部分 DiT 前缀算子。默认与有序路径的同输入投影和文本 Attention 须逐位一致。固定样本还要求这两条路径与 B 组的 693 个整图检查点及 PNG 的 RGB 字节逐位一致。有序路径另比对 107 个 VAE 检查点（含最终像素）。三种原生模式分别比较开启和关闭审计的输出。自然前向单独记录首处偏差及各阶段误差，RGB 使用裁剪至 [-1, 1] 后的三通道。固定文生图不执行视觉编码器，权重解包校验覆盖该组件。

默认非 Panel32 Q4 路径在未设置 `KS_IMAGE_DOT32` 时，对不超过 64 行的文本和条件前缀分别使用有序归约。去噪时对齐时间调制、输入输出投影、LayerNorm、Q/K RMSNorm、RoPE、门控残差乘积和 Euler 的舍入。目标和前缀都不超过 64 行时也复用短有序 SDPA。此时 `manifest.json` 中的 `dit_short_q4` 与 `dit_ordered` 均为真。长目标继续使用原有投影与快速注意力。校准小图时须另测大图的 MPP、长注意力和分块 VAE。

128×128 两步样本的 64 行目标投影默认每组计算 16 行、3 个输出通道，尾组只写回有效列，按 32 路 FP32 点积归约，Q/K/V 和 gate/up 各自复用重排后的输入。显式有序对照每组处理 8 行。`KS_IMAGE_FAST_MPP=1` 保留原有高速投影，使用 64×16×128 MPP 分块，每组 64 个线程，沿 K 连续累加。审计模式额外捕获两步去噪第 0 块的投影输入和输出。`same_input` 中的 `step.*` 项用实际 Metal 调制结果重放 Q/K/V，用实际 Metal SDPA 结果重放输出投影。整图检查点仍单独统计，以区分投影误差和上游误差。

在 Apple9 及后续兼容设备上，非 Panel32 Q4 文生图的目标为 64 行、每条条件至多 64 行且生成至少 10 步时，优先采用有序 MMA。仅在含权重展开的估算峰值不超过 Metal 推荐工作集一半时启用。每次生成在去噪重放前展开一次，按 32 条 K 子序列排布 BF16 激活和权重，16 个 SIMD 组共同计算 8×16 的输出块，按 16、8、4、1、2 的顺序归并 FP32 部分和。原生 BF16 矩阵和混合模型内未量化的矩阵按位重排，跳过 Q4 反量化，共用同一 MMA 内核。切换到 VAE 前释放展开的权重，额外预算上限为 13 GiB。

`KS_IMAGE_ORDERED_MMA=1` 可跳过步数门槛，`0` 则关闭。Q4 模型使用前请取消设置 `KS_IMAGE_DOT32` 和 `KS_IMAGE_FAST_MPP`。在上述参考命令末尾加 `--mma` 可强制检查 MMA 是否命中、693 个检查点和最终 RGB 是否一致。清单中的 `dit_ordered_mma` 表示选核结果，`mma_prepare_seconds` 包含在去噪总耗时中，单步耗时不含这笔一次性开销。

有序 MMA 在提交 DiT 权重重排后、等待该批完成前，使用独立的 Metal 驻留集合提前准备 VAE 解码器的映射权重。只选取至少 1 MiB 的可直接映射张量，受现有分配预算限制。解码时复用这些映射，未命中时仍按需加载。设置 `KS_IMAGE_VAE_PREFETCH=0` 可关闭提前准备。清单的 `vae_prefetched_weights` 为实际请求驻留的张量数，`vae_prepare_seconds` 是主机准备耗时，已包含在 `mma_prepare_seconds` 和去噪总耗时中。比较首次 VAE 时，每个样本应在新进程内完成生成，同时记录含加载的总时间、去噪总时间、单步 GPU 时间和首次解码墙钟时间。

官方 BF16 文生图使用 `KS_IMAGE_DOT32=dit_reduce KS_IMAGE_BF16_EXP=1` 对齐官方参考。单分支、64 行目标、至多 64 行前缀时，有序路径从两步起优先采用 MMA。选核仍要求 Apple9 及以上，含重排权重的估算峰值不得超过推荐工作集的一半。不满足条件时沿用有序点积。256×256 的自动选择见上方性能验收。下列命令同时核对生产与审计路径的选核、BF16 检查点、FP32 VAE 和 PNG。将 `--mma` 换成 `--no-mma` 可对照原有序点积。

```sh
python3 tests/generation/image21_reference.py build/kernstride "$BF16" --dot32 dit_reduce --bf16-exp --metal-vae --mma --report bf16-mma.json
```

可用 `ks_pack_image21 "$BF16" "$PACKED" --ordered-mma` 离线生成 BF16 有序 MMA 快照。目录创建与其他组件的符号链接规则同 Panel32。转换器将每块的 Q、K、V、输出和三个 MLP 矩阵替换为 `.dot32`，按 `[N/8, K/256, 32, 8, 8]` 存储原始 BF16 位型。共 224 个矩阵，重排不改变权重字节数。原目录和新目录同时保留时会额外占用约 13.25 GiB 磁盘空间。

直接传入新快照会自动选择有序计算。要求 Apple9 及以上、单分支文生图、条件至多 64 行、目标至多 4096 行。运行时校验 `kernstride_dit_layout`、全部矩阵形状和类型，并拒绝重复原权重。条件编码和去噪共用映射，非整八行的输入在打包时补零，输出只写有效行。VAE 提前准备与条件编码重叠，耗时计入 `condition`。清单应有 `dit_layout=dot32-mma-v1`、`dit_ordered_mma=true` 和 `mma_prepare_seconds=0`。在上方参考命令末尾添加 `--packed-model "$PACKED"`，保留原始 `"$BF16"` 供 Diffusers 独立加载。

同一 Q4 样本还对两步各 32 个块做 [MLP 重放](../tests/generation/image21_mlp.py)。报告的 `mlp.local` 用各算子的实际输入比较 LayerNorm 调制、gate、up、SwiGLU、down 和门控残差。MPP 路径的 `natural` 对比两条路径独立前向的中间张量。`propagation` 固定 MPP 路径的 MLP 输入、残差和调制，分别只保留 gate、up 或两者的投影偏差，再用参考 down 和门控残差测输出误差。`down_only` 固定实际 SwiGLU 结果，只切换 down。`total` 比较整个 MLP 和相同输入下的参考 MLP。各项经过 BF16 舍入，不能将其 RMSE 相加。

报告的 `attention_mlp` 只分析第一步第 0 块，第二步的输入已经受第一步影响。重放先核对输入、调制与前缀 KV 逐位一致，再组合 MPP 与有序路径的 RoPE 后 Q/K 和投影 V。变体名中的字母表示采用 MPP 路径的操作数，例如 `qv` 保留有序 K。`qkv_out` 还使用 MPP 路径实际捕获的输出投影。各变体都用参考 MLP，记录平方误差总和最大的通道中偏差最大的行、残差相加前的两个操作数、FP32 和及 BF16 写回值。行、通道均从 0 起算。

有序 DiT 去噪可用于 1024×1024 文生图。设置 `KS_IMAGE_DOT32=dit_reduce KS_IMAGE_BF16_EXP=1`，使用单分支、非 Panel32 模型，条件与目标各不超过 4096 行。生成后检查 `manifest.json` 的 `dit_ordered`，该字段只表示去噪主干实际采用有序计算。文本编码器的有序路径仍限 64 行。2048×2048 有 16384 个目标词元，超出当前范围。

长序列注意力将条件 KV 置于目标 KV 之前。物理宽度超过 128 时，每个 SIMD 按 512 键分块，跨块按新的行最大值重缩放 FP32 分母和 PV 累加值。块内保留 BF16 概率舍入和四路 PV 归约，每组只需 512 个 FP32 分数。1024×1024 仍使用分块 VAE。上述 693 项逐位验收仅覆盖 128×128 固定样本，大图可用 `KS_IMAGE_LAYER_AUDIT=shard0` 至 `shard4` 分片记录各层摘要。

[外部逐层对照](../tests/generation/image21_reference.py) 在这个样本上设置 `KS_IMAGE_LAYER_AUDIT=reference`，把词元、可见范围及原始张量写入临时生成目录。原始数据包含提示内容，脚本退出时删除该目录。先完成原生生成并退出进程，再在 CPU 加载同一份官方 BF16 快照。参考端首步联合计算前缀和目标，第二步复用条件 KV。按逻辑行分开比较，最后一层前缀只生成 KV，不比较该层的前缀残差。脚本核对输入、掩码、噪声与实际日程，记录软件版本、快照、234 个检查点和 RGB 的形状、MAE、RMSE、最大绝对差及首个不同的检查点。VAE 原始四通道在两端都取自裁剪前的解码器输出，另行比较限制到 `[-1, 1]` 后的 RGB 与 alpha。各阶段误差包含上游累计误差。可用 `--rmse-limits limits.json` 按检查点名称指定 RMSE 上限，报告首个超限位置并返回失败。未指定上限的中间层只报告误差。

外部对照在常规 234 个检查点之外，增加文本编码器第 0 层的 14 个中间检查点。报告中的 `stages` 比较两端独立前向结果，`same_input` 将 KernStride 的实际输入送入参考算子重放。注意力重放直接采用旋转后的 Q、K 和原始 V。输出投影与残差按融合边界比较。Q/K/V 投影校验权重摘要，对不同的元素以 FP64 重算点积，统计各端与高精度结果舍入到 BF16 后相同的数量。文本编码器的 RoPE 以 FP32 求幂再取倒数，在原旋转内核中将正余弦系数和各乘积分别舍入到 BF16，再加减并写回 BF16。DiT 继续使用原有 FP32 旋转。重放按相位来源和乘积舍入方式分别记录差异数，使用原生相位和 BF16 中间舍入的结果必须与原生旋转输出一致。

同一样本还记录 36 层注意力、注意力残差、SwiGLU 和层输出。报告的 `retained_rmse` 只计剔除系统前缀后传入 DiT 的行。审计在每层用同一份 Q/K/V 分别运行在线 FP32 和 BF16 指数权重路径，`text_layers` 以 Transformers 的 SDPA 为准。另用相同的参考输出投影和 MLP 计算只替换当前层注意力输出时的影响。该诊断不计入性能测试。

第 16、34 层的 `text_layers[i].channel_audit` 聚焦首个保留词元的第 2276 输出通道，行和通道均从零开始计数。先核对 gate、up、down 权重摘要，并验证额外采集的 down 投影与残差相加后复现融合输出。`same_input` 表示各算子使用相同原生输入时的差异。`fp64_by_replacement` 固定 down 权重并用 FP64 重算点积，按顺序替换进入 MLP 的残差、归一化、gate、up 和 SwiGLU。`upstream_split` 将上游输入变化经 gate 与 up 传播的贡献按两种替换顺序取平均。`output_by_replacement` 同时记录实际 BF16 投影及残差写回边界的结果。

第 0–15 层还记录输入归一化与 Q、K、V 投影。审计逐层核对三份权重的 SHA-256，用同一份原生 BF16 归一化结果重放参考投影，并只对有差异的元素做 FP64 点积。报告中 `text_layers[i].qkv` 隔离投影误差，`stages` 包含上游累积误差。

短文本官方 BF16 模型可用 `KS_IMAGE_DOT32=k` 或 `KS_IMAGE_DOT32=kq` 单独对照前 16 层 K 或 K/Q 投影。参考脚本对应 `--dot32 k` 和 `--dot32 kq`。`KS_IMAGE_DOT32=qkv`（参考脚本 `--dot32 qkv`）同时覆盖 V 投影和 Q/K 的 128 维 RMSNorm。归一化在同一次派发中按 8×4×4 的顺序累加平方和，分别舍入 FP32 平方根和倒数，归一化结果写为 BF16 后再乘增益。报告中 `q_norm` 和 `k_norm` 用各自原生投影输出重放。每个 SIMD 组同时处理同列四行，按 K 维交错累加 32 路 FP32 点积，再以 16、8、4、1、2 的距离合并，最后写 BF16。该顺序按本机 ARM PyTorch 的实际形状验证。默认路径和超过 64 行的投影仍使用原选核。

默认保留在线 FP32 归约。对不超过 64 行的文本编码，`KS_IMAGE_BF16_EXP=1` 可在原注意力派发内先归约行最大值，按 PyTorch ARM 的 `fexp_u20` 做范围缩减和三次多项式近似，以 FP32 累加指数之和，只对参与 V 加权的指数值舍入到 BF16。`cubic_numerator`、`cubic_denominator` 和 `cubic_both` 分别重放仅分子、仅分母和两者使用近似的情况。外部参考脚本用 `--bf16-exp` 测试该候选。更长的序列和 DiT 沿用原路径。

同时指定 `--dot32 qkv --bf16-exp` 时，前 16 层短文本 Attention 使用四路交错 QK 点积，按物理键宽度取完整的 8 列组，组内使用三次指数，尾列使用标量指数。分母按 8 路累加后以 4、2、1 合并，再加有效尾列。PV 按物理键宽度将完整的 4 列组交错累加，末尾不足 4 列的有效乘积依次加到第 0 路，最后从左到右合并四路。因果掩码只决定各列是否参与计算。可用 `text_layers[i].attention` 核对同输入误差，用 `stages` 核对自然传播误差。

`--dot32 qkvo --bf16-exp` 在上述路径上将前 16 层的输出投影也切换为 32 路交错点积。融合内核先将投影结果舍入到 BF16，再与输入残差相加并写回 BF16。只有审计模式额外运行无残差投影，核对权重摘要和融合结果。报告中 `text_layers[i].o_proj` 比较同一份注意力输出上的投影，`residual_add` 检查同一份投影值和残差的相加，`projection` 检查两步合计。

`--dot32 mlp0 --bf16-exp` 在 `qkvo` 基础上只将第 0 层 gate 和 up 改为 32 路交错点积，保留原 SwiGLU、down 投影和残差路径。脚本核对 gate、up 权重摘要，用同一份原生归一化输入重放投影。`same_input.swiglu` 用原生 gate 和 up 检查激活。其中 `gate_only` 和 `up_only` 分别只替换对应一支为参考投影，比较重放结果与完整参考 SwiGLU 的差异。

`--dot32 down0 --bf16-exp` 在 `mlp0` 基础上将第 0 层 12288→4096 的 down 投影接入同一交错点积内核，在寄存器中先舍入为 BF16，再加注意力残差并写回 BF16。仅在审计时额外采集独立投影。`same_input.down` 隔离 down 点积误差，`same_input.down_residual_add` 比较融合输出与独立投影加残差的结果，`same_input.output` 对照相同输入下的参考投影与残差之和。

`--dot32 mlp --bf16-exp` 将 `down0` 的 gate、up、down 投影及残差舍入方式扩展到文本编码器全部 36 层。该模式按需生成并复用 128 KiB 的 BF16 SiLU 表，先将 SiLU 舍入到 BF16，再乘 up 并写回 BF16，避免 Metal 倒数下溢。注意力的有序路径仍限前 16 层。审计模式检查每层 MLP 权重摘要及独立 down 投影与融合写回的一致性。第 0 层见 `same_input`，其余层见 `text_layers[i].channel_audit.same_input`。同输入投影一致并不保证跨层传播结果一致。

`--dot32 all --bf16-exp` 将 `mlp` 中的短文本 Attention 对齐路径扩展到全部 36 层，并对每层输入和 Attention 后的 4096 维 RMSNorm 使用有序 FP32 归约。每行分为 16 个 256 元素块，块内按 16 路交错累加，再按块顺序合并各路，最后按 4×4 顺序求和。审计中的 `text_layers[i].input_norm` 和 `post_norm` 用相同的原生输入重放归一化。该选项仅用于不超过 64 个词元的官方 BF16 文本编码器，默认路径和量化模型维持原有选核。

`--dot32 dit --bf16-exp` 从 `all` 的文本结果开始，单独检查官方 BF16 DiT 的短条件前缀（最多 64 行）。前缀使用有序 SDPA，Attention 与 MLP 残差在 tanh 和门控乘积后分别舍入到 BF16。`--dot32 dit_input --bf16-exp` 进一步对齐 `txt_in` 的两次投影与 tanh GELU。GELU 表按 ARM 向量运算的负饱和边界生成，避免用标量尾部近似作为整行参考。两种诊断模式均保留目标图像去噪和量化模型的原有选核。

固定文生图样本的 `stages` 记录从文本条件到最终 RGB 的自然误差传播。`prefix_same_input` 用原生操作数在 Diffusers 中逐项重放输入投影、首块调制归一化、Q/K/V、归一化与旋转、因果 SDPA、输出投影和门控残差。重放直接使用原生调制向量，向量本身的差异见 `stages.prefix.modulation`。`single_round_residual` 单独检查门控乘积与残差只在相加后舍入的结果。局部对齐不保证最终 RGB 通过，所有模式沿用相同的验收阈值。

`--dot32 dit_proj --bf16-exp` 在 `dit_input` 基础上对条件分支的时间嵌入、调制投影、各块 Q/K/V 和注意力输出投影使用同一交错点积。`--dot32 dit_mlp --bf16-exp` 还对该分支的 MLP 使用有序投影和 BF16 SiLU 表。两者均限官方 BF16 短前缀。时间投影的同输入检查将原生零时间步输入复制成两行以保持参考矩阵形状，仅比较最后一行。

第 5 块的 `prefix_same_input.mlp5.local` 比较原生输出与 Diffusers 使用同一原生残差和调制向量重算的结果。`mlp5.propagated` 比较该重算结果与 Diffusers 自然执行的输出，用于区分上游传播和本块计算误差。两项 RMSE 不能直接相加。

`--dot32 dit_reduce --bf16-exp` 在 `dit_mlp` 基础上对短条件前缀使用 4096 维分块 Welford LayerNorm，分别计算输入和均值的 FP32 缩放乘积后相减，归一化值和调制因子分别舍入为 BF16。Q/K 使用 128 维有序 RMSNorm，增益前后各舍入到 BF16。RoPE 使用固定轴频率、FP32 相位角和复数乘加顺序。短 SDPA 按 4 个元素划分向量指数和标量尾部，保留 FP32 分母与 BF16 的 PV 权重。标量尾项使用与有序 VAE 激活相同的指数实现，以免在 BF16 舍入中点产生不同权重。`prefix_same_input` 的 `q_norm`、`k_norm`、`phase` 和 `q_native_phase`、`k_native_phase` 分别检查归一化、相位及使用原生相位的旋转结果。单分支且前缀和图像各不超过 4096 行时，目标图像也使用有序路径。注意力按前缀、当前图像的次序读取 K/V，合计不超过 128 行时使用短内核，更长时按 512 键分块。每块的分母用两组四路累加，额外的完整四项先合入第一组，再合并两组并处理标量尾部。Euler 步长和与预测相乘的结果分别舍入到 BF16，再与 FP32 样本相加。

逐层报告的 `bf16_bit_differences` 直接比较 BF16 位型，包含正负零。使用 `--dot32 dit_reduce --bf16-exp` 时，任一 BF16 检查点出现位差会在写出报告后使测试失败。`png` 沿用原来的浮点参考误差，`png.uint8` 将参考 RGB 同样量化到 8 位后再比较。VAE 使用独立的 FP32 路径，误差与 DiT 分开记录。

在固定的官方 BF16 文生图样本上，可追加 `--ordered-vae` 单独核查 VAE。此选项只接受 `--dot32 dit_reduce --bf16-exp`，用原生两步去噪产生的 latent 驱动独立 CPU Accelerate 解码器。图像尺寸固定为 128×128。审计路径会额外写出逐层 FP32 数据，不用于性能测试。

```sh
python3 tests/generation/image21_reference.py build/kernstride "$BF16" \
  --dot32 dit_reduce --bf16-exp --ordered-vae --report vae-reference.json
```

将上述命令中的 `--ordered-vae` 换成 `--metal-vae` 可在 GPU 上运行相同的逐位核查。两种模式互斥，各自直接对照 Diffusers。Metal 保留 NHWC 激活，卷积按输入通道、核行和核列依次累加。适用的 3×3 卷积和上采样直接读取 OIHW 权重，分块展开输入并使用 FP32 MPP。归一化用余数修正平方根与除法，注意力分别控制 QK、softmax 分母和 PV 的累加顺序。报告以 `vae_backend` 区分执行路径。脚本还会独立调用一次未开启审计的正式生成，核对输出文件集合，并用 `production_rgb` 记录与 Diffusers 的逐字节差异。逐位一致的验证范围限于上述固定样本和相同的上游计算设置。仅更换 VAE 无法消除来自文本编码器、DiT 或不同初始噪声的差异。

审计解码器将 latent 反归一化的乘法和加法分别舍入，卷积按输入通道、核行、核列展开，用偏置初始化输出后调用 SGEMM。归一化沿通道顺序使用 FP32 融合乘加，依次执行除法、维度缩放和增益。SiLU 与空间注意力分别使用对应的指数近似。报告中的 `vae_checks` 包含反归一化、卷积、归一化、注意力、残差、上采样和最终四通道输出。任一 FP32 位型或 `png.uint8` 通道值不同均判失败。`png` 比较量化后的图像与浮点参考，包含 8 位舍入误差。

完整验收还需要以下检查。

- 用官方本地快照、固定的 Diffusers 和 Transformers 版本建立参考。使用 `QwenImage21Pipeline` 导出原生模型结果，比对前固定完整组件身份、输入媒体、有效尺寸、共同的初始噪声潜变量、实际 sigma 序列、CFG、精度和条件 KV 模式。本机性能对照在独立参考进程中运行，计量终点取 VAE 解码后的原图。
- 比较处理器输入及掩码、Qwen3-VL 条件特征、固定步的 DiT 预测、调度器输出潜变量和 VAE 像素，报告逐阶段误差及首个超出阈值的位置。形状、布局、掩码和步序精确匹配。跨实现浮点结果按固定参考样本的容差验收。同一 KernStride 数学路径的优化保留其约定的逐位口径。条件 KV 开关导致的执行布局变化单独建档。
- CLI 与 Swift 共用同一任务入口，分别验证中英文文生图、不同宽高比、带顺序的多参考图编辑、RGB/RGBA PNG、模型能力拒绝，以及接纳失败和去噪中途取消。检查最终图像的尺寸、通道与 alpha、单一终态及失败时的临时文件回收。
- 性能分别记录装载、条件编码、单步与总去噪、VAE 解码、PNG 写入和峰值统一内存。固定同一输出分辨率、步数和精度区分冷跑与热跑，并运行与文本 decode 竞争资源的任务验证接纳预算。

#### 语音验收

本机安装中文语音及 `zh-CN` 离线识别资源后，构建 `ks_speech_audit` 并传入 `kernstride` 的路径。检查错配及重复许可、取消前后资源归还、准备后替换输入、损坏音频、并发创建输出和临时文件回收。从仓库根目录执行 `sh tests/generation/speech.sh BUILD_DIR`。Swift 测试按固定文句合成，暂停消费再恢复，对照连续帧号、流式 PCM 与 WAV 数据区，回读 WAV 核对采样率、声道、帧数、分段时间和去除空白标点后的转录。记录系统版本、实际音色、音频时长、首块与首段延迟、总耗时及执行进程峰值 RSS。系统音色和识别资源更新后需要重新验收。

### 长上下文与缓存验收

**已实现。** `ks_qwen4_prefix_audit MODEL --checkpoint native|mtp|dflash2` 使用固定词元历史，在 1K、4K、16K、64K 和 128K 边界前两步导出快照。清空会话，检查错误布局被拒绝，再恢复并重放末两步。要求与未重置路径的两份完整 FP32 logits 均有限且逐位一致。此项验证同一后端的状态恢复，跨引擎验收另行对照独立参考。

服务审计程序不随默认目标构建。以下命令假定已在 `build` 配置 Metal 测试，`MODEL_DIR` 指向具备相应草稿的本地模型。

```sh
cmake --build build --target kernstride ks_server_protocol ks_server_audit
ctest --test-dir build -R '^(kernstride-embedded-metal|server-protocol-unit)$' --output-on-failure
build/ks_server_audit build/kernstride "$MODEL_DIR" mtp
build/ks_server_audit build/kernstride "$MODEL_DIR" dflash2
```

服务审计使用隔离的临时目录，核对交错请求的 RAM 命中、服务重启后的 SSD 命中、损坏回退、输出文本、实际验证计数及清空结果。

### 运行时完整产物身份

**已实现。** `verify_artifact_identity()` 按清单核对 Qwen4 GGUF 整文件，或核对 Safetensors 的配置、索引、全部分片及分词器。分词器清单包含 `tiktoken.model` 与 `tokenizer_config.json`，或兼容目录下的 `tokenizer.json`。

**已实现。** Server 在登记时固定模型、配置、分词器、模板及外置 DFlash2 的相对文件名、字节数和 SHA‑256，单独记录草稿目录。首次解析或文件标识变化时重新计算摘要，热请求核对设备号、inode、长度、修改和状态变更时间。启动 worker 前后复核文件，内置模板由可执行文件摘要绑定。清单缺失或校验失败时拒绝接纳。登记时的本机文件是信任起点，不认证上游发布者。

### 固定比较样本前端

**已实现。** `ks_compare REFERENCE.json ACTUAL.json` 对两份 `engine-comparison-fixture-v1` 样本核对模型、执行配置、容量、输入词元、分块边界和必检位置。只有参考侧指定门限。分块输入必须提供严格递增、以词元总数结束的 `chunk_ends`。逐词输入省略时每词一块。每项记录逻辑轴序、实际数据类型、形状、文件长度和 SHA‑256。

INT8 KV 使用 `I8` 有符号码，元数据包含每个位置两头的 `scales` 及每 32 行的物理 `pages`。层级 `ple` 保存 9×8192 环形历史、`cursor` 和最多三个 `previous_ids`。全局 `verification` 保存提交前各有效候选的完整 logits，元数据包含 `anchor`、`tokens`、`parents`、`valid_rows` 和 `accepted`。行号从零开始，根的父行为 null。锚点位置从 1 开始，提交末位置必须另有 logits 和状态检查点。

**已实现。** Metal Server 的 `--capture-verification DIR` 在每个贪心请求的指定验证轮自动导出 `verification-*/fixture.json` 和张量文件。`--capture-round` 从 1 起算，默认 1。配合 `--dflash2` 或 `--mtp` 使用，未进入目标轮时无样本。记录有效候选词元、父索引、接受路径、候选完整 FP32 logits 和最后提交行的 logits，以及提交后的 30 层 GDN 卷积和有效递归状态、10 层 QSA 有效 BF16 K/V 与 PLE 环。DFlash2 在独立副本中展开延迟状态。导出会增加显存和耗时，不用于性能测量。

用 `ks_compare REF/fixture.json ACTUAL/fixture.json` 核对同配置的 83 项检查点。本机可运行 `ks_server_audit EXE MODEL_DIR dflash2 --verification` 或将 `dflash2` 换为 `mtp`，在 8192 词元容量下重复两次冷前缀请求，检查第三轮样本和输出。样本仅覆盖指定轮及上述状态，不代表不同解码模式或其他中间算子已验证。采集目录须由当前用户独占，输入词元和状态未加密，样本不随前缀缓存逐出，需手动清理。

- 词表参考保存完整 FP32 logits。GDN 保存卷积历史与递推状态。QSA 按逻辑位置导出有效 KV，INT8 同时保存尺度和页映射。PLE 保存历史与 N-gram 前序词元。
- 推测验证还须绑定锚点、候选、祖先关系、有效行和接受路径。分别检查验证输出及提交后的下一步状态。
- 加载前检查路径边界、尺寸乘积、总字节预算及参考摘要。缺失必检项、形状或类型冲突、非有限值均不得通过。按[数值判定核心](#数值判定核心)逐项报告结果。

### 数值判定核心

`kernstride/comparison.hpp`提供后续固定样本比较工具共用的C++23数值判定。
该核心处理完整 F32 逻辑张量、log-softmax 和候选统计。由进程内比较接口调用。

```cpp
using namespace engine::validation;
const std::array actual{1.f, 2.f}, reference{1.f, 2.f};
const std::array<uint64_t, 1> shape{2};
const std::array<std::string_view, 1> axes{"hidden"};
const auto result = compare({actual, shape, axes}, {reference, shape, axes},
                            {Threshold{Mode::bitwise}, Infinity::reject});
```

双方各自的形状必须与完整元素数相符，轴名唯一、非空且顺序完全一致；rank0只允许单标量。
形状/轴或策略错误返回结构化输入错误，不能按数值通过或未验证处理。
本接口要求最近偶数舍入。它只处理F32，不能替代F16/BF16原始状态和head排列身份检查。

判定由调用方明确提供：

- `bitwise`比较所有原始位，正负零的位差也失败，`atol/rtol`必须为零。
- `absolute_relative`逐元素检查`abs(a-r)<=atol+rtol*abs(r)`；门限必须非负且有限，
  实际门限乘加溢出返回overflow，不能变成隐式无限容差。
- 缺少`threshold`时返回`unverified`，仍计算有限误差和非有限数量；此时失败计数零不表示已通过。
- NaN不通过。无穷默认不通过；只有显式`matching_masks`才允许双方位置和符号相同的无穷。

报告包含全部元素/有限对数、双方NaN和无穷数量、第一处位差、首个失败及原因、最大绝对误差位置、
最大相对误差和RMSE。误差统计仅包含双方均有限的元素；没有有限对时返回空统计，
避免计算`inf-inf`。相对误差分母为`max(abs(reference),最小正F32正规数)`，仅作诊断；
RMSE按固定顺序F64显式fma累计平方后开方，也不替代逐元素门限。

logprob使用完整词表的F64稳定log-softmax：先减最大值，单独保留一个最大值对应的精确项1，
其余全部指数项用Neumaier补偿求和，再计算`(logit-max)-log1p(tail)`。
这样既保留极端有限输入的低概率logprob，也避免微小尾质量先与1相加而舍入丢失。
例如 `[0,-40]` 的最高 logprob 约为 `-4.248e-18`。
负无穷掩码须显式允许，全掩码、NaN和正无穷拒绝。候选按原始logit降序、精确平局最小ID，
正负零视为平局；候选数不缩小归一化域。这是诊断算法，不改变任何模型原算术身份。
当前诊断数学身份由公共常量`log_softmax_math_profile`提供，值为
`cpu-f64-max-shift-neumaier-tail-log1p-v2`；词表报告使用同一常量。

### 外部测试数据

F16 注意力、SDK/TLS、SIMD 激活和工作区池验证脚本默认使用仓库根目录。若归档存放在其他位置，将环境变量 `KS_REFERENCE_WORKSPACE` 设为包含 `.reference-artifacts` 的目录。独立构建 `moe-pipeline-component` 或 `workspace-pool-bounds` 时，可向 CMake 传入 `-DKS_REFERENCE_WORKSPACE="$KS_REFERENCE_WORKSPACE"`。

### C++23 测试规范

完整构建命令、按组件运行的示例和外部输入要求见[测试指南](../tests/README.md)。

单元测试采用[Boost.UT v2.3.1](../tests/vendor/boost-ut/README.md)，由CTest注册和调度。它仅用于测试；引擎核心、命令行工具及发布包仍仅依赖标准库、macOS SDK和metal-cpp。源码自带固定头文件和许可证，构建离线进行。

#### 构建与运行

在引擎根目录运行以下CPU配置，不需要真实模型或Metal设备：

```sh
cmake -S . -B build-unit -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DKS_LLVM_ROOT=/path/to/llvm23 \
  -DBUILD_TESTING=ON \
  -DENGINE_ENABLE_METAL_MATVEC=OFF \
  -DENGINE_ENABLE_INSTALL=OFF
cmake --build build-unit --target ks_generation_selected_tests
ctest --test-dir build-unit -R '^generation-selected-unit$' --output-on-failure --no-tests=error
```

`BUILD_TESTING=OFF` 时不建立测试目标。CTest 注册完整可执行文件，Boost.UT 用例在进程内执行。

#### 无宏测试写法

测试代码使用lambda、`"..."_test`、`expect`和比较函数，不引入自有断言宏。新目标仅在 `if(BUILD_TESTING)` 内创建：

目标定义放入 `tests/CMakeLists.txt`，顶层在上述条件内使用 `add_subdirectory(tests)` 加载。测试源码路径相对 `tests/`，示例中的源码为 `example.cpp`。模块职责及路径约定见[构建配置组织](../cmake/README.md)。

```cmake
add_executable(engine-example-tests example.cpp)
target_link_libraries(engine-example-tests PRIVATE ks_core Boost::ut)
target_compile_options(engine-example-tests PRIVATE ${ENGINE_CXX_COMPILE_OPTIONS})
add_test(NAME example-unit COMMAND engine-example-tests)
set_tests_properties(example-unit PROPERTIES WORKING_DIRECTORY "${PROJECT_BINARY_DIR}")
```

对应源码示例：

```cpp
#include <boost/ut.hpp>
#include "kernstride/generation.hpp"

int main() {
    using namespace boost::ut;
    "positive count rejects zero"_test = [] {
        const auto result = engine::parse_positive_count("0");
        expect(not result.has_value());
    };
    return cfg<>.run();
}
```

显式返回 `cfg<>.run()`，失败时非零退出。需要立即中止当前用例时可以使用 `expect(condition) << fatal`，先验证expected、optional或指针有效，再解引用；普通expect不会阻止后续语句。

被测回调可能在控制器内捕获异常。断言失败应先交给 Boost.UT 记录，再按回调合同中止。故障注入须在断言或生成报告前撤销，避免测试框架的分配计入受测操作。

#### 测试边界

固定输入的数值比较由[样本及门限](#固定比较样本前端)定义。CPU、Metal 实际运行和整模型采集使用各自的测试入口。可选模型测试需要显式配置模型与固定参考。

## 构建与分发

基础构建命令见 [README](../README.md#构建)，CMake 模块的职责和路径约定见 [构建配置组织](../cmake/README.md)。

### 可搬移命令行安装包

安装功能由 `ENGINE_ENABLE_INSTALL=ON` 启用。需要与 LLVM 运行库匹配的源码许可证目录。启用 Metal 时，可显式传入本地 metal-cpp 头文件。

```sh
cmake -S . -B build-install -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DENGINE_ENABLE_INSTALL=ON \
  -DENGINE_ENABLE_METAL_MATVEC=ON \
  -DKS_LLVM_ROOT=/path/to/llvm23 \
  -DKS_LLVM_LICENSE_ROOT=/path/to/llvm-project \
  -DKS_METAL_CPP_ROOT=/path/to/metal-cpp
cmake --build build-install
cmake --install build-install --prefix /path/to/new-kernstride-package
/path/to/new-kernstride-package/bin/kernstride --capabilities
/path/to/new-kernstride-package/bin/ks_runtime_info --installed
```

安装目标须为新的或空的目录，不能通过叶路径符号链接指定。失败后可能留下部分文件，重试需使用新的目录。包内有命令行工具、LLVM 的 libc++、libc++abi 和 libunwind、对应许可证及内容摘要。RPATH 使用相对安装位置，以包内运行库为准。

Metal 生成与比较工具使用各自可执行文件的内置库。Metal 安装包也携带离线库及构建身份文件，供诊断使用。安装时核对绑定的运行库、许可证和 Metal 产物，再检查包内副本。启用 sanitizer 时，安装包包含配置绑定的 ASan 运行库及许可证。

`ks_runtime_info --build` 检查构建目录，`--installed` 检查安装包。工具报告实际运行库的符号来源和加载映像，无需模型或 Metal 设备。安装逻辑见 [`packaging/CMakeLists.txt`](../packaging/CMakeLists.txt)。

安装包附带本设计文档，使用原文档入口 `share/kernstride/install-bundle.md`。

## 参考文献

以下文献均出自 GitHub 仓库 `incoai/splash`。文献〔1〕至〔5〕按 Splash 1.8.0（2026-12-08，提交 `9075511356aaa9e16cd5efcc52b75aff50b16e06`）核对。实际性能与数值对照另行记录参测版本和模型快照。

〔1〕incoai. *Splash Internals*. `docs/internals.md`。执行计划与预热见 Warmup and pipelines、Host steps。运行时调度与恢复见 Admission and eviction、Prefill and decode scheduling、Residency and KV extents、Disk tier、Failures and crash traces。接口分层见 Code and API boundaries。

〔2〕incoai. *Splash Models*. `docs/models.md`。模型与草稿载入见 Upstream model loading、Drafts。视觉权重见 Vision。分词、模板和输出协议见 Tokenizer and chat templates、Chat formats。

〔3〕incoai. *Splash Server*. `docs/server.md`。版本与服务状态见 Revisions、Engine restarts and sleep、Serve record。专家流式读取和持久缓存见 Streamed experts、Persistent cache。

〔4〕incoai. *Splash API*. `docs/api.md`，Images and PDFs 节。图像输入与请求约束。

〔5〕incoai. *Splash* 视觉输入源码。图像预处理见 `server/images.py`，占位展开见 `server/frontend.py`，视觉分块见 `runtime/metal/kernels/shared/vision.metal`。

〔6〕Marian2110. *Serve video input for Qwen3-VL family models*. Pull Request #636，2026-10-30。参见视频解码、采样、时间标记、时间 patch 与 Flash-Next 实验记录。

〔7〕elias-fox. *Feature request: video input*. Issue #625，2026-10-29。Qwen4 抽帧多图的接口行为由 kiyomimimi 于 2026-12-05 记录。
