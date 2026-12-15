"""不依赖模型、GPU或工作区布局的来源字节清理规则。"""


def terminal_lf_cleanup(original, current):
    """仅允许移除恰好一个多余尾部LF，其他字节必须完全不变。"""
    return original.endswith(b'\n\n') and not original.endswith(b'\n\n\n') and current == original[:-1]
