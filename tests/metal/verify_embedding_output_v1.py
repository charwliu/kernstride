"""Verify the full BF16 and F32 embedding inventories."""
import struct
from pathlib import Path


def audit_output(folder):
    """只用整数构造期望，不使用CPU/GPU浮点转换或生产实现。"""
    folder = Path(folder)
    bf16 = [b << 16 for b in range(65536) if b & 0x7f80 != 0x7f80]
    bf16 = bf16[43520:] + bf16[:43520]  # 真实GPU以第2、0、1行依次输出。
    edges = [0, 0x80000000, 1, 0x80000001, 0x007fffff, 0x807fffff,
             0x00800000, 0x80800000, 0x3f800000, 0xbf800000, 0x3f7fffff, 0xbf7fffff,
             0x3f800001, 0xbf800001, 0x7f7fffff, 0xff7fffff, 0x33800000, 0xb3800000]
    f32 = [edges[(row * width + i + row) % len(edges)]
           for width in (1, 3, 31, 63, 64, 65, 128, 2560, 4097)
           for row in (6, 3, 0, 6) for i in range(width)]
    if (len(bf16), len(f32)) != (65280, 28048):
        raise ValueError('embedding independent inventory differs')
    if {p.name for p in folder.iterdir()} != {'bf16.f32', 'f32.f32'}:
        raise ValueError('embedding complete output inventory differs')
    for name, expected in [('bf16.f32', bf16), ('f32.f32', f32)]:
        if (folder / name).read_bytes() != struct.pack('<' + 'I' * len(expected), *expected):
            raise ValueError('embedding complete raw bits differ: ' + name)
    return {'finite_bf16_values': 65280, 'f32_edge_values': 28048, 'all_output_bits_equal': True}
