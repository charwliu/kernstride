# 探针报告的独占创建

`ks_qwen_moe_observer_activity_probe MODEL LIB NEW_REPORT`与
`ks_qwen_resident_faults_probe MODEL LIB CPU_STATES NEW_REPORT`在参数数量检查之后、
模型/GPU访问之前，用C++23 `std::ios::noreplace`独占创建报告，并保持同一输出流直到写出。
已有普通文件、符号链接（含悬空链接）、目录、不可创建路径均立即返回错误，原报告不截断。
创建成功后若后续模型或GPU失败，保留已预留的空报告并返回非零；空文件不是成功验收结果。
