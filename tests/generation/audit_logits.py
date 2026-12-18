"""Verify raw Qwen4 FP32 audit rows against the worker's selection records."""
from collections import Counter
import hashlib
import math
from pathlib import Path
import re

from compare_qwen4_oq4e import VOCABULARY


def row_identity(raw):
    if len(raw) != VOCABULARY * 4:
        raise ValueError("Incomplete FP32 vocabulary")
    values = memoryview(raw).cast("f")
    if not all(map(math.isfinite, values)):
        raise ValueError("Non-finite FP32 logits")
    return hashlib.sha256(raw).hexdigest(), max(range(VOCABULARY), key=values.__getitem__)


def check_rows(log, paths, count, sampled=False):
    if count <= 0 or not paths:
        raise ValueError("Missing selections")
    recorded = [(digest, int(token)) for digest, token in
                re.findall(r"^fp32 ([0-9a-f]{64}) top1=([0-9]+)$", log, re.M)]
    tokens = [int(t) for t in re.findall(r"^audit token=([0-9]+) cursor=\d+ rope=-?\d+$", log, re.M)]
    rows = []
    for path in paths:
        with path.open("rb") as stream:
            for _ in range(count):
                rows.append(row_identity(stream.read(VOCABULARY * 4)))
            if stream.read(1):
                raise ValueError(f"Trailing logits in {path}")
    # Concurrent workers share stderr. The session test separately compares both
    # complete files in order. Sampling records logits before temperature/top-p.
    ordered = list if len(paths) == 1 else Counter
    if ordered(recorded) != ordered(rows):
        raise ValueError("FP32 audit digest or top-1 mismatch")
    if len(tokens) != len(rows) or any(t >= VOCABULARY for t in tokens):
        raise ValueError("Invalid audit token records")
    if not sampled and ordered(tokens) != ordered(t for _, t in rows):
        raise ValueError("Greedy selection differs from top-1")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sampled", action="store_true")
    parser.add_argument("log", type=Path)
    parser.add_argument("offset", type=int)
    parser.add_argument("count", type=int)
    parser.add_argument("paths", type=Path, nargs="+")
    args = parser.parse_args()
    with args.log.open("rb") as stream:
        stream.seek(args.offset)
        check_rows(stream.read().decode(errors="replace"), args.paths, args.count, args.sampled)
