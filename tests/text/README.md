# 字节解码与增量文本输出

`QwenPieceDecoder` 从 Qwen4 分词元数据构造独立字节表，不持有权重映射。普通词条反转 GPT-2 ByteLevel 字母表；control 可明确选择原样显示或省略；unused 按固定参考返回空片段。类型、完整词表大小、重复词条、字母表、EOS/PAD 和 EOG 标记均检查。接口返回的片段可以包含 NUL 或不完整 UTF-8，不能直接当作合法文本。

`IncrementalUtf8` 缓冲最多三个不完整字节，按 maximal-subpart 规则将非法字节转换为 U+FFFD。分段 push 不丢失跨词元的中文、emoji 或组合字符；finish 刷新截断尾部且可重复调用，finish 后拒绝 push，reset 丢弃旧状态。为保持已固定增量参考的输出时机，非最终 `ED A0..BF` 两字节前缀会暂缓到后续字节或 finish 才判错；这项延迟不改变最终 maximal-subpart 文本。

## 检查范围

- `text-unit`：256 个字节映射、1,112,064 个有效 Unicode 标量（含非字符）、重置/结束行为，以及生成 EOS、输出上限、容量停止时的截断尾部与 EOG 排除。
- `text-utf8-reference`：142,853 个 Python 3.14.7 增量参考，包括全部单字节/双字节、三四字节边界、固定随机输入；比较逐字节输出时机、最终收尾及全部二分块位置。
- `text-retained-reference`：既有 18 个固定显示样本；其原始参考为 tokenizers 0.21.0 / Python 3.11.11，不将新的参考版本冒充旧版本。
- `ks_qwen_tokenizer_tests --qwen4 MODEL` 检查正文编码、显式控制标记、聊天模板、结束词元和全词表的两种显示规则。
- `python3 tests/tokenizer/registration.py BUILD QUANTIZED_SNAPSHOT OFFICIAL_SNAPSHOT` 使用 Qwen4 量化快照与官方兼容词表，在独立临时目录检查本地注册、失败后原记录保留及视觉能力展示。
- `text-qwen4-vocabulary` 使用独立的 QPIECE01 参考逐字节比较 248,320 个词元。配置 `ENGINE_QWEN4_PIECE_MODEL`、`ENGINE_QWEN4_PIECE_REFERENCE` 和独立取得的 `ENGINE_QWEN4_PIECE_SHA256` 后启用。仅检查显示规则无法替代这一比较。

可选的增量 UTF-8 参考及显示样本由 `ENGINE_UTF8_REFERENCE_FIXTURE` 和 `ENGINE_DETOKENIZER_CASES` 指定。
