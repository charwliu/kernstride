# 完整产物身份策略单测

`ks_artifact_identity_tests`只用已知SHA256的abc小文件和合成Model核验内容锁策略。
这些字节不是有效权重或配置，不作为结构或推理数值参考，也不重新散列真实大模型。

Qwen4 GGUF 按整文件验证。分片 Safetensors 核对所有分片、配置、索引以及实际采用的分词器文件。测试分别覆盖 `tiktoken.model` 配合 `tokenizer_config.json` 和 `tokenizer-compat/tokenizer.json`，并验证缺失、重复、路径越界及摘要错误会被拒绝。

```sh
ctest --test-dir BUILD -R '^artifact-identity-unit$' --output-on-failure
```

外置草稿模型的身份绑定见[统一设计](../docs/design.md#运行时完整产物身份)。
