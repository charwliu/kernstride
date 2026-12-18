"""Independent presentation-clock reference for single-track visual fixtures."""
from decimal import Decimal
from fractions import Fraction
import json
import subprocess


def sample(pts, duration, paired):
    if not pts or duration <= 0 or pts[0] < 0 or any(a >= b for a, b in zip(pts, pts[1:])):
        raise ValueError("invalid presentation clock")
    count = min(len(pts), max(4, min(16, duration // 500000)))
    indices = [round(Fraction(i*(len(pts)-1), max(count-1, 1))) for i in range(count)]
    if (not paired and count == len(pts) and 2 <= count <= 8 and
            all(b-a > 500000 for a, b in zip(pts, pts[1:]))):
        indices = [0] + [i for i in indices[1:] for _ in range(2)]
    return indices, [pts[i] for i in indices]


def probe(path, paired):
    raw = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
                                   "-show_entries", "frame=best_effort_timestamp_time:stream=duration",
                                   "-of", "json", path])
    data = json.loads(raw)
    pts = [int(Decimal(f["best_effort_timestamp_time"])*1000000) for f in data["frames"]]
    duration = int(Decimal(data["streams"][0]["duration"])*1000000)
    return sample(pts, duration, paired)
